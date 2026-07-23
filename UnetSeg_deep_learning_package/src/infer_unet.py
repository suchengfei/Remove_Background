#!/usr/bin/env python3
"""Run tiled UNet inference on n-channel .npy images.

Input can be:
  - a single .npy image file
  - a directory containing .npy files
  - a dataset root containing images/*.npy

Outputs:
  - <output-dir>/masks/*.png          binary mask
  - <output-dir>/probabilities/*.png  probability visualization
  - <output-dir>/probabilities_npy/*.npy full probability map
python infer_unet.py --checkpoint ../unet_runs_dense/run_20260618_152733/last.pt --input-path ../unet_data_dense_diff/ --channel-indices 1,3 --output-dir ../unet_data_dense_diff/resv2/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from unet_common import (
    build_unet,
    discover_npy_inputs,
    hwc_to_chw,
    load_npy_image,
    pad_to_min_size,
    parse_channel_indices,
    require_torch,
    sliding_window_starts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run UNet inference on generated .npy images")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to best.pt or last.pt")
    parser.add_argument("--input-path", type=Path, required=True, help=".npy file, directory, or dataset root")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(r"D:\Data\pointcloudreconstruction\data\unet_infer_output"),
        help="Directory for inference outputs",
    )
    parser.add_argument("--patch-size", type=int, default=1024)
    parser.add_argument("--overlap", type=int, default=256)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="auto", help="auto, cuda, cpu")
    parser.add_argument("--base-channels", type=int, default=None, help="Optional override if checkpoint lacks config")
    parser.add_argument(
        "--channel-indices",
        type=str,
        default=None,
        help="Optional 1-based input channels, e.g. 1,3 uses background and depth-diff only",
    )
    return parser.parse_args()


def resolve_device(device_arg: str):
    torch = require_torch()
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def load_model(checkpoint_path: Path, device, base_channels_override: int | None):
    torch = require_torch()
    checkpoint = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    model_config = checkpoint.get("model_config", {})
    base_channels = base_channels_override or model_config.get("base_channels", 32)
    in_channels = model_config.get("in_channels", 3)
    out_channels = model_config.get("out_channels", 1)
    edge_aux_head = model_config.get("edge_aux_head", False)

    model = build_unet(
        in_channels=in_channels,
        out_channels=out_channels,
        base_channels=base_channels,
        edge_aux_head=edge_aux_head,
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, checkpoint


def resolve_channel_indices(channel_spec: str | None, checkpoint: dict) -> tuple[int, ...] | None:
    parsed = parse_channel_indices(channel_spec)
    if parsed is not None:
        return parsed

    model_config = checkpoint.get("model_config", {})
    saved_channels = model_config.get("selected_channels")
    if saved_channels:
        return tuple(int(index) - 1 for index in saved_channels)
    return None


def predict_probability_map(model, image: np.ndarray, device, patch_size: int, overlap: int) -> np.ndarray:
    torch = require_torch()
    image, (pad_h, pad_w) = pad_to_min_size(image, patch_size, patch_size)
    padded_h, padded_w = image.shape[:2]

    prob_sum = np.zeros((padded_h, padded_w), dtype=np.float32)
    prob_count = np.zeros((padded_h, padded_w), dtype=np.float32)

    y_starts = sliding_window_starts(padded_h, patch_size, overlap)
    x_starts = sliding_window_starts(padded_w, patch_size, overlap)

    with torch.no_grad():
        for y0 in y_starts:
            for x0 in x_starts:
                tile = image[y0 : y0 + patch_size, x0 : x0 + patch_size]
                tile_tensor = torch.from_numpy(hwc_to_chw(tile)).unsqueeze(0).to(device=device, dtype=torch.float32)
                model_output = model(tile_tensor)
                logits = model_output["segmentation"] if isinstance(model_output, dict) else model_output
                probs = torch.sigmoid(logits)[0, 0].detach().cpu().numpy().astype(np.float32)

                prob_sum[y0 : y0 + patch_size, x0 : x0 + patch_size] += probs
                prob_count[y0 : y0 + patch_size, x0 : x0 + patch_size] += 1.0

    prob_map = prob_sum / np.maximum(prob_count, 1e-6)
    if pad_h > 0:
        prob_map = prob_map[:-pad_h, :]
    if pad_w > 0:
        prob_map = prob_map[:, :-pad_w]
    return prob_map


def save_outputs(output_dir: Path, sample_id: str, prob_map: np.ndarray, threshold: float) -> None:
    mask_dir = output_dir / "masks"
    prob_png_dir = output_dir / "probabilities"
    prob_npy_dir = output_dir / "probabilities_npy"
    mask_dir.mkdir(parents=True, exist_ok=True)
    prob_png_dir.mkdir(parents=True, exist_ok=True)
    prob_npy_dir.mkdir(parents=True, exist_ok=True)

    mask = (prob_map >= threshold).astype(np.uint8) * 255
    prob_u8 = np.clip(prob_map * 255.0, 0, 255).astype(np.uint8)

    cv2.imwrite(str(mask_dir / f"{sample_id}.png"), mask)
    cv2.imwrite(str(prob_png_dir / f"{sample_id}.png"), prob_u8)
    np.save(str(prob_npy_dir / f"{sample_id}.npy"), prob_map.astype(np.float32))


def main() -> None:
    args = parse_args()
    if args.patch_size <= 0:
        raise ValueError("patch-size must be > 0")
    if args.overlap >= args.patch_size:
        raise ValueError("overlap must be smaller than patch-size")

    device = resolve_device(args.device)
    model, checkpoint = load_model(args.checkpoint.expanduser(), device, args.base_channels)
    model_in_channels = checkpoint.get("model_config", {}).get("in_channels", 3)
    channel_indices = resolve_channel_indices(args.channel_indices, checkpoint)
    input_files = discover_npy_inputs(args.input_path.expanduser())
    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_epoch = checkpoint.get("epoch", "unknown")
    print(f"[INFO] loaded checkpoint epoch={checkpoint_epoch} from {args.checkpoint}")
    if channel_indices is None:
        print(f"[INFO] using all checkpoint input channels (expected={model_in_channels})")
    else:
        print(f"[INFO] using input channels: {[index + 1 for index in channel_indices]} (model expects {model_in_channels})")

    for image_path in input_files:
        image = load_npy_image(image_path, channel_indices=channel_indices, expected_channels=model_in_channels)
        prob_map = predict_probability_map(model, image, device, args.patch_size, args.overlap)
        save_outputs(output_dir, image_path.stem, prob_map, args.threshold)
        print(f"[OK] {image_path.stem}")

    print(f"[DONE] outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()