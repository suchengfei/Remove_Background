#!/usr/bin/env python3
"""Train a 3-channel UNet from generated image/mask pairs.

Expected dataset layout under --dataset-root or --val-dataset-root:
    - images/*.npy
    - mask255_refined/*.png

If no explicit validation dataset is provided, --val-ratio controls whether the
training dataset is split into train/validation subsets. If --val-ratio is 0,
all samples are used for training.

CUDA_VISIBLE_DEVICES=0 python train_unet.py --channel-indices 1,2,3,4  --epochs 200 --batch-size 4 --rotate90-prob 0.7 --edge-aux-weight 0.4 --boundary-weight 4.0 --boundary-kernel-size 5 --hard-region-kernel-size 15 --foreground-weight 1.5 --background-negative-weight 2.0 --background-edge-threshold 0.2
python script_tester\train_unet.py --rotate90-prob 0.7
"""
# CUDA_VISIBLE_DEVICES=0 python train_unet.py --dataset-root ../unet_data_dense_diff --val-dataset-root ../val_data_dense_diff --output-dir ../unet_runs_dense --epochs 500 --batch-size 4
# python train_unet.py --channel-indices 1,3 --edge-aux-weight 0.4 --boundary-weight 4.0 --boundary-kernel-size 5 --hard-region-kernel-size 15
# python train_unet.py --channel-indices 1,3 --edge-aux-weight 0.4 --boundary-weight 4.0 --boundary-kernel-size 5 --hard-region-kernel-size 15 --foreground-weight 1.5 --background-negative-weight 2.0 --background-edge-threshold 0.2
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np

from unet_common import build_unet, hwc_to_chw, load_npy_image, parse_channel_indices, require_torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train UNet on generated .npy data")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(r"/home/cairongliang/docker/Unet_seg_background/train_data_4chanel/"),
        help="Dataset root containing images/ and mask255_refined/",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=None,
        help="Optional image directory, defaults to <dataset-root>/images",
    )
    parser.add_argument(
        "--mask-dir",
        type=Path,
        default=None,
        help="Optional mask directory, defaults to <dataset-root>/mask255_refined",
    )
    parser.add_argument(
        "--val-dataset-root",
        type=Path,
        default=Path(r"/home/cairongliang/docker/Unet_seg_background/test_data2/"),
        help="Optional validation dataset root containing images/ and mask255_refined/",
    )
    parser.add_argument(
        "--val-image-dir",
        type=Path,
        default=None,
        help="Optional validation image directory, defaults to <val-dataset-root>/images",
    )
    parser.add_argument(
        "--val-mask-dir",
        type=Path,
        default=None,
        help="Optional validation mask directory, defaults to <val-dataset-root>/mask255_refined",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(r"/home/cairongliang/docker/Unet_seg_background/unet_run_dense_diff/"),
        help="Directory for checkpoints and logs",
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument(
        "--channel-indices",
        type=str,
        default=None,
        help="Optional 1-based input channels, e.g. 1,3 uses background and depth-diff only",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.0)
    parser.add_argument(
        "--rotate90-prob",
        type=float,
        default=0.5,
        help="Probability of applying a random 90/180/270 degree rotation during training augmentation",
    )
    parser.add_argument("--device", type=str, default="auto", help="auto, cuda, cpu")
    parser.add_argument("--threshold", type=float, default=0.5, help="Threshold for validation metrics")
    parser.add_argument("--save-every", type=int, default=0, help="Save epoch checkpoints every N epochs, 0 disables")
    parser.add_argument(
        "--edge-aux-weight",
        type=float,
        default=0.25,
        help="Weight for the auxiliary boundary head loss, 0 disables the head",
    )
    parser.add_argument(
        "--boundary-weight",
        type=float,
        default=3.0,
        help="Extra pixel weight applied to the boundary band in segmentation BCE",
    )
    parser.add_argument(
        "--boundary-kernel-size",
        type=int,
        default=5,
        help="Odd kernel size used to derive a thin boundary target from masks",
    )
    parser.add_argument(
        "--hard-region-kernel-size",
        type=int,
        default=11,
        help="Odd kernel size used to derive a wider ambiguous band for loss reweighting",
    )
    parser.add_argument(
        "--foreground-weight",
        type=float,
        default=1.5,
        help="Extra pixel weight applied to foreground pixels to reduce hollow masks on thin parts",
    )
    parser.add_argument(
        "--background-negative-weight",
        type=float,
        default=2.0,
        help="Extra pixel weight applied to background-channel edge pixels outside the GT mask",
    )
    parser.add_argument(
        "--background-edge-threshold",
        type=float,
        default=0.2,
        help="Relative threshold for strong edges in the background channel, in [0, 1]",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch = require_torch()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str):
    torch = require_torch()
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def describe_device(device) -> str:
    torch = require_torch()
    cuda_available = torch.cuda.is_available()
    cuda_visible = "unknown"
    if hasattr(torch.cuda, "device_count"):
        cuda_visible = str(torch.cuda.device_count())

    if device.type == "cuda":
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(device_index)
        return (
            f"device={device} cuda_available={cuda_available} "
            f"visible_gpu_count={cuda_visible} gpu_name={device_name}"
        )

    return f"device={device} cuda_available={cuda_available} visible_gpu_count={cuda_visible}"


def collect_pairs(image_dir: Path, mask_dir: Path) -> List[Tuple[Path, Path]]:
    if not image_dir.exists():
        raise FileNotFoundError(f"Missing image directory: {image_dir}")
    if not mask_dir.exists():
        raise FileNotFoundError(f"Missing mask directory: {mask_dir}")

    pairs: List[Tuple[Path, Path]] = []
    for image_path in sorted(image_dir.glob("*.npy")):
        mask_path = mask_dir / f"{image_path.stem}.png"
        if mask_path.exists():
            pairs.append((image_path, mask_path))

    if not pairs:
        raise FileNotFoundError(f"No image/mask pairs found under {image_dir} and {mask_dir}")
    return pairs


def resolve_dataset_dirs(dataset_root: Path, image_dir: Path | None, mask_dir: Path | None) -> Tuple[Path, Path]:
    dataset_root = dataset_root.expanduser()
    resolved_image_dir = image_dir.expanduser() if image_dir else dataset_root / "images"
    resolved_mask_dir = mask_dir.expanduser() if mask_dir else dataset_root / "mask255_refined"
    return resolved_image_dir, resolved_mask_dir


def split_pairs(pairs: Sequence[Tuple[Path, Path]], val_ratio: float, seed: int):
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be in [0, 1)")
    pairs = list(pairs)
    rng = random.Random(seed)
    rng.shuffle(pairs)

    if val_ratio <= 0.0 or len(pairs) < 2:
        return pairs, []

    val_count = max(1, int(round(len(pairs) * val_ratio)))
    val_count = min(val_count, len(pairs) - 1)
    val_pairs = pairs[:val_count]
    train_pairs = pairs[val_count:]
    return train_pairs, val_pairs


class SegmentationDataset:
    def __init__(
        self,
        pairs: Sequence[Tuple[Path, Path]],
        augment: bool,
        channel_indices: Sequence[int] | None,
        rotate90_prob: float = 0.0,
    ) -> None:
        self.pairs = list(pairs)
        self.augment = augment
        self.channel_indices = tuple(channel_indices) if channel_indices is not None else None
        self.rotate90_prob = rotate90_prob

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        torch = require_torch()
        image_path, mask_path = self.pairs[index]
        image = load_npy_image(image_path, channel_indices=self.channel_indices)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Failed to read mask: {mask_path}")
        if mask.shape != image.shape[:2]:
            raise ValueError(f"Image/mask shape mismatch: {image_path} vs {mask_path}")

        mask = (mask > 0).astype(np.float32)

        if self.augment:
            if self.rotate90_prob > 0.0 and random.random() < self.rotate90_prob:
                k = random.choice((1, 2, 3))
                image = np.rot90(image, k=k, axes=(0, 1)).copy()
                mask = np.rot90(mask, k=k, axes=(0, 1)).copy()
            if random.random() < 0.5:
                image = np.flip(image, axis=1).copy()
                mask = np.flip(mask, axis=1).copy()
            if random.random() < 0.5:
                image = np.flip(image, axis=0).copy()
                mask = np.flip(mask, axis=0).copy()
            if random.random() < 0.5:
                image = np.transpose(image, (1, 0, 2)).copy()
                mask = np.transpose(mask, (1, 0)).copy()

        image_tensor = torch.from_numpy(hwc_to_chw(image))
        mask_tensor = torch.from_numpy(mask[None, ...])
        return image_tensor, mask_tensor, image_path.stem


def dice_loss_from_logits(logits, targets, eps: float = 1e-6):
    torch = require_torch()
    probs = torch.sigmoid(logits)
    probs = probs.flatten(1)
    targets = targets.flatten(1)
    intersection = (probs * targets).sum(dim=1)
    union = probs.sum(dim=1) + targets.sum(dim=1)
    dice = (2.0 * intersection + eps) / (union + eps)
    return 1.0 - dice.mean()


def extract_segmentation_logits(model_output):
    if isinstance(model_output, dict):
        return model_output["segmentation"]
    return model_output


def extract_edge_logits(model_output):
    if isinstance(model_output, dict):
        return model_output.get("edge")
    return None


def _require_odd_kernel_size(name: str, value: int) -> int:
    if value <= 1 or value % 2 == 0:
        raise ValueError(f"{name} must be an odd integer greater than 1")
    return value


def build_boundary_target(masks, kernel_size: int):
    torch = require_torch()
    padding = kernel_size // 2
    dilated = torch.nn.functional.max_pool2d(masks, kernel_size=kernel_size, stride=1, padding=padding)
    eroded = -torch.nn.functional.max_pool2d(-masks, kernel_size=kernel_size, stride=1, padding=padding)
    return (dilated - eroded > 0.0).float()


def weighted_bce_with_logits(logits, targets, pixel_weights):
    torch = require_torch()
    loss_map = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return (loss_map * pixel_weights).sum() / pixel_weights.sum().clamp_min(1e-6)


def compute_edge_strength(channel):
    torch = require_torch()
    kernel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=channel.dtype,
        device=channel.device,
    ).view(1, 1, 3, 3)
    kernel_y = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        dtype=channel.dtype,
        device=channel.device,
    ).view(1, 1, 3, 3)
    grad_x = torch.nn.functional.conv2d(channel, kernel_x, padding=1)
    grad_y = torch.nn.functional.conv2d(channel, kernel_y, padding=1)
    return torch.sqrt(grad_x.square() + grad_y.square() + 1e-6)


def build_background_hard_negative_target(
    images,
    masks,
    background_channel_index: int | None,
    threshold: float,
    dilation_kernel_size: int,
):
    torch = require_torch()
    if background_channel_index is None:
        return torch.zeros_like(masks)

    background_channel = images[:, background_channel_index : background_channel_index + 1]
    edge_strength = compute_edge_strength(background_channel)
    edge_strength = edge_strength / edge_strength.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    hard_negative = (edge_strength >= threshold).float() * (1.0 - masks)

    padding = dilation_kernel_size // 2
    hard_negative = torch.nn.functional.max_pool2d(
        hard_negative,
        kernel_size=dilation_kernel_size,
        stride=1,
        padding=padding,
    )
    return hard_negative * (1.0 - masks)


def compute_batch_metrics(logits, targets, threshold: float):
    torch = require_torch()
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).float()
    preds = preds.flatten(1)
    targets = targets.flatten(1)

    intersection = (preds * targets).sum(dim=1)
    pred_sum = preds.sum(dim=1)
    target_sum = targets.sum(dim=1)
    union = pred_sum + target_sum - intersection

    dice = ((2.0 * intersection + 1e-6) / (pred_sum + target_sum + 1e-6)).mean().item()
    iou = ((intersection + 1e-6) / (union + 1e-6)).mean().item()
    return dice, iou


def summarize_checkpoint_scores(train_metrics: dict, val_metrics: dict, has_validation: bool) -> dict:
    train_score = 0.5 * (train_metrics["dice"] + train_metrics["iou"])
    if has_validation:
        val_score = 0.5 * (val_metrics["dice"] + val_metrics["iou"])
        combined_score = 0.5 * (train_score + val_score)
    else:
        val_score = float("-inf")
        combined_score = train_score

    return {
        "train": train_score,
        "val": val_score,
        "combined": combined_score,
    }


def run_epoch(
    model,
    loader,
    optimizer,
    device,
    threshold: float,
    train: bool,
    boundary_kernel_size: int,
    hard_region_kernel_size: int,
    boundary_weight: float,
    foreground_weight: float,
    background_negative_weight: float,
    background_edge_threshold: float,
    background_channel_index: int | None,
    edge_aux_weight: float,
):
    torch = require_torch()

    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    sample_count = 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, masks, _ in loader:
            images = images.to(device=device, dtype=torch.float32)
            masks = masks.to(device=device, dtype=torch.float32)

            if train:
                optimizer.zero_grad(set_to_none=True)

            model_output = model(images)
            logits = extract_segmentation_logits(model_output)
            edge_logits = extract_edge_logits(model_output)

            boundary_target = build_boundary_target(masks, boundary_kernel_size)
            hard_region_target = build_boundary_target(masks, hard_region_kernel_size)
            background_hard_negative = build_background_hard_negative_target(
                images,
                masks,
                background_channel_index=background_channel_index,
                threshold=background_edge_threshold,
                dilation_kernel_size=hard_region_kernel_size,
            )
            pixel_weights = (
                1.0
                + boundary_weight * hard_region_target
                + foreground_weight * masks
                + background_negative_weight * background_hard_negative
            )

            segmentation_bce = weighted_bce_with_logits(logits, masks, pixel_weights)
            segmentation_dice = dice_loss_from_logits(logits, masks)
            loss = segmentation_bce + segmentation_dice

            if edge_logits is not None and edge_aux_weight > 0.0:
                edge_bce = weighted_bce_with_logits(edge_logits, boundary_target, pixel_weights)
                edge_dice = dice_loss_from_logits(edge_logits, boundary_target)
                loss = loss + edge_aux_weight * (edge_bce + edge_dice)

            if train:
                loss.backward()
                optimizer.step()

            batch_size = images.shape[0]
            dice, iou = compute_batch_metrics(logits, masks, threshold)
            total_loss += loss.item() * batch_size
            total_dice += dice * batch_size
            total_iou += iou * batch_size
            sample_count += batch_size

    return {
        "loss": total_loss / max(sample_count, 1),
        "dice": total_dice / max(sample_count, 1),
        "iou": total_iou / max(sample_count, 1),
    }


def save_checkpoint(
    path: Path,
    model,
    optimizer,
    epoch: int,
    args: argparse.Namespace,
    metrics: dict,
    in_channels: int,
    selected_channels: Sequence[int],
) -> None:
    torch = require_torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "metrics": metrics,
            "model_config": {
                "in_channels": in_channels,
                "out_channels": 1,
                "base_channels": args.base_channels,
                "selected_channels": [index + 1 for index in selected_channels],
                "edge_aux_head": args.edge_aux_weight > 0.0,
            },
            "train_args": vars(args),
        },
        str(path),
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    torch = require_torch()
    channel_indices = parse_channel_indices(args.channel_indices)
    effective_channel_indices = channel_indices if channel_indices is not None else (0, 1, 2)
    boundary_kernel_size = _require_odd_kernel_size("boundary-kernel-size", args.boundary_kernel_size)
    hard_region_kernel_size = _require_odd_kernel_size("hard-region-kernel-size", args.hard_region_kernel_size)
    use_edge_aux_head = args.edge_aux_weight > 0.0
    if not 0.0 <= args.background_edge_threshold <= 1.0:
        raise ValueError("background-edge-threshold must be in [0, 1]")
    if not 0.0 <= args.rotate90_prob <= 1.0:
        raise ValueError("rotate90-prob must be in [0, 1]")
    background_channel_index = effective_channel_indices.index(0) if 0 in effective_channel_indices else None

    image_dir, mask_dir = resolve_dataset_dirs(args.dataset_root, args.image_dir, args.mask_dir)

    pairs = collect_pairs(image_dir, mask_dir)
    has_explicit_val_dataset = any(
        value is not None for value in (args.val_dataset_root, args.val_image_dir, args.val_mask_dir)
    )
    if has_explicit_val_dataset:
        if args.val_dataset_root is None and (args.val_image_dir is None or args.val_mask_dir is None):
            raise ValueError(
                "Explicit validation data requires --val-dataset-root or both --val-image-dir and --val-mask-dir"
            )

        val_dataset_root = args.val_dataset_root if args.val_dataset_root else args.dataset_root
        val_image_dir, val_mask_dir = resolve_dataset_dirs(val_dataset_root, args.val_image_dir, args.val_mask_dir)
        train_pairs = pairs
        val_pairs = collect_pairs(val_image_dir, val_mask_dir)
    else:
        train_pairs, val_pairs = split_pairs(pairs, args.val_ratio, args.seed)

    run_name = time.strftime("run_%Y%m%d_%H%M%S")
    run_dir = args.output_dir.expanduser() / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "train_pairs.txt").write_text("\n".join(p[0].stem for p in train_pairs), encoding="utf-8")
    (run_dir / "val_pairs.txt").write_text("\n".join(p[0].stem for p in val_pairs), encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    train_dataset = SegmentationDataset(
        train_pairs,
        augment=True,
        channel_indices=channel_indices,
        rotate90_prob=args.rotate90_prob,
    )
    val_dataset = (
        SegmentationDataset(val_pairs, augment=False, channel_indices=channel_indices, rotate90_prob=0.0)
        if val_pairs
        else None
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = None
    if val_dataset is not None:
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    device = resolve_device(args.device)
    print(f"[INFO] {describe_device(device)}")
    if args.device == "auto" and device.type != "cuda":
        print("[WARN] CUDA is unavailable, training will run on CPU. Use --device cuda to fail fast when GPU is not ready.")
    print(f"[INFO] using input channels: {[index + 1 for index in effective_channel_indices]}")
    print(
        f"[INFO] boundary supervision: edge_aux_head={use_edge_aux_head} "
        f"boundary_kernel={boundary_kernel_size} hard_region_kernel={hard_region_kernel_size}"
    )
    print(
        f"[INFO] loss reweighting: foreground_weight={args.foreground_weight} "
        f"background_negative_weight={args.background_negative_weight} "
        f"background_edge_threshold={args.background_edge_threshold} "
        f"background_channel_index={background_channel_index}"
    )

    model = build_unet(
        in_channels=len(effective_channel_indices),
        out_channels=1,
        base_channels=args.base_channels,
        edge_aux_head=use_edge_aux_head,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_scores = {
        "train": float("-inf"),
        "val": float("-inf"),
        "combined": float("-inf"),
    }
    history_path = run_dir / "history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_loss",
                "train_dice",
                "train_iou",
                "val_loss",
                "val_dice",
                "val_iou",
                "train_score",
                "val_score",
                "combined_score",
            ],
        )
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            train_metrics = run_epoch(
                model,
                train_loader,
                optimizer,
                device,
                args.threshold,
                train=True,
                boundary_kernel_size=boundary_kernel_size,
                hard_region_kernel_size=hard_region_kernel_size,
                boundary_weight=args.boundary_weight,
                foreground_weight=args.foreground_weight,
                background_negative_weight=args.background_negative_weight,
                background_edge_threshold=args.background_edge_threshold,
                background_channel_index=background_channel_index,
                edge_aux_weight=args.edge_aux_weight,
            )
            if val_loader is not None:
                val_metrics = run_epoch(
                    model,
                    val_loader,
                    optimizer,
                    device,
                    args.threshold,
                    train=False,
                    boundary_kernel_size=boundary_kernel_size,
                    hard_region_kernel_size=hard_region_kernel_size,
                    boundary_weight=args.boundary_weight,
                    foreground_weight=args.foreground_weight,
                    background_negative_weight=args.background_negative_weight,
                    background_edge_threshold=args.background_edge_threshold,
                    background_channel_index=background_channel_index,
                    edge_aux_weight=args.edge_aux_weight,
                )
            else:
                val_metrics = {"loss": 0.0, "dice": 0.0, "iou": 0.0}

            selection_scores = summarize_checkpoint_scores(
                train_metrics,
                val_metrics,
                has_validation=val_loader is not None,
            )

            writer.writerow(
                {
                    "epoch": epoch,
                    "train_loss": train_metrics["loss"],
                    "train_dice": train_metrics["dice"],
                    "train_iou": train_metrics["iou"],
                    "val_loss": val_metrics["loss"],
                    "val_dice": val_metrics["dice"],
                    "val_iou": val_metrics["iou"],
                    "train_score": selection_scores["train"],
                    "val_score": "" if val_loader is None else selection_scores["val"],
                    "combined_score": selection_scores["combined"],
                }
            )
            f.flush()

            checkpoint_metrics = {"train": train_metrics, "val": val_metrics}
            save_checkpoint(
                run_dir / "last.pt",
                model,
                optimizer,
                epoch,
                args,
                checkpoint_metrics,
                in_channels=len(effective_channel_indices),
                selected_channels=effective_channel_indices,
            )
            if args.save_every > 0 and epoch % args.save_every == 0:
                save_checkpoint(
                    run_dir / f"epoch_{epoch:03d}.pt",
                    model,
                    optimizer,
                    epoch,
                    args,
                    checkpoint_metrics,
                    in_channels=len(effective_channel_indices),
                    selected_channels=effective_channel_indices,
                )
            if selection_scores["train"] > best_scores["train"]:
                best_scores["train"] = selection_scores["train"]
                save_checkpoint(
                    run_dir / "best_train.pt",
                    model,
                    optimizer,
                    epoch,
                    args,
                    checkpoint_metrics,
                    in_channels=len(effective_channel_indices),
                    selected_channels=effective_channel_indices,
                )
            if val_loader is not None and selection_scores["val"] > best_scores["val"]:
                best_scores["val"] = selection_scores["val"]
                save_checkpoint(
                    run_dir / "best_val.pt",
                    model,
                    optimizer,
                    epoch,
                    args,
                    checkpoint_metrics,
                    in_channels=len(effective_channel_indices),
                    selected_channels=effective_channel_indices,
                )
            if selection_scores["combined"] > best_scores["combined"]:
                best_scores["combined"] = selection_scores["combined"]
                save_checkpoint(
                    run_dir / "best_combined.pt",
                    model,
                    optimizer,
                    epoch,
                    args,
                    checkpoint_metrics,
                    in_channels=len(effective_channel_indices),
                    selected_channels=effective_channel_indices,
                )

            print(
                f"[Epoch {epoch:03d}] "
                f"train_loss={train_metrics['loss']:.4f} train_dice={train_metrics['dice']:.4f} "
                f"val_dice={val_metrics['dice']:.4f} "
                f"train_score={selection_scores['train']:.4f} "
                f"combined_score={selection_scores['combined']:.4f}"
            )

    print(f"[DONE] checkpoints and logs saved to: {run_dir}")


if __name__ == "__main__":
    main()
