#!/usr/bin/env python3
"""Shared utilities for UNet training and inference."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np


def require_torch():
    try:
        return importlib.import_module("torch")
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "PyTorch is required. Please install torch manually, then rerun."
        ) from exc


def parse_channel_indices(channel_spec: str | None) -> Tuple[int, ...] | None:
    if channel_spec is None:
        return None

    parts = [part.strip() for part in channel_spec.split(",") if part.strip()]
    if not parts:
        raise ValueError("channel-indices must not be empty")

    indices: List[int] = []
    for part in parts:
        index = int(part)
        if index <= 0:
            raise ValueError("channel-indices must be 1-based positive integers")
        indices.append(index - 1)

    if len(set(indices)) != len(indices):
        raise ValueError("channel-indices must not contain duplicates")
    return tuple(indices)


def select_image_channels(
    image: np.ndarray,
    channel_indices: Sequence[int] | None = None,
    expected_channels: int | None = None,
) -> np.ndarray:
    if image.ndim != 3:
        raise ValueError(f"Expected HWC image with 3 dims, got {image.shape}")

    available_channels = image.shape[2]
    if channel_indices is None:
        channel_indices = tuple(range(available_channels))

    normalized_indices = tuple(int(index) for index in channel_indices)
    if not normalized_indices:
        raise ValueError("At least one input channel is required")

    for index in normalized_indices:
        if index < 0 or index >= available_channels:
            raise ValueError(
                f"Channel index {index + 1} out of range for image with {available_channels} channels"
            )

    selected = image[:, :, list(normalized_indices)]
    if expected_channels is None:
        return selected.astype(np.float32, copy=False)

    if selected.shape[2] == expected_channels:
        return selected.astype(np.float32, copy=False)

    if expected_channels == available_channels:
        expanded = np.zeros((image.shape[0], image.shape[1], expected_channels), dtype=np.float32)
        for index in normalized_indices:
            expanded[:, :, index] = image[:, :, index]
        return expanded

    raise ValueError(
        "Selected channels do not match the model input: "
        f"selected={len(normalized_indices)}, expected={expected_channels}, available={available_channels}"
    )


def load_npy_image(
    path: Path,
    channel_indices: Sequence[int] | None = None,
    expected_channels: int | None = None,
) -> np.ndarray:
    image = np.load(str(path)).astype(np.float32)
    try:
        return select_image_channels(image, channel_indices=channel_indices, expected_channels=expected_channels)
    except ValueError as exc:
        raise ValueError(f"{exc} from {path}") from exc


def hwc_to_chw(image: np.ndarray) -> np.ndarray:
    return np.transpose(image, (2, 0, 1)).astype(np.float32, copy=False)


def discover_npy_inputs(input_path: Path) -> List[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() != ".npy":
            raise ValueError(f"Expected a .npy file, got {input_path}")
        return [input_path]

    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    images_dir = input_path / "images"
    if images_dir.is_dir():
        input_path = images_dir

    files = sorted(input_path.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"No .npy files found under {input_path}")
    return files


def sliding_window_starts(length: int, window: int, overlap: int) -> List[int]:
    if window <= 0:
        raise ValueError("window must be > 0")
    if overlap >= window:
        raise ValueError("overlap must be smaller than window")

    if length <= window:
        return [0]

    stride = window - overlap
    starts = list(range(0, length - window + 1, stride))
    if starts[-1] != length - window:
        starts.append(length - window)
    return starts


def pad_to_min_size(image: np.ndarray, min_h: int, min_w: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    h, w = image.shape[:2]
    pad_h = max(0, min_h - h)
    pad_w = max(0, min_w - w)
    if pad_h == 0 and pad_w == 0:
        return image, (0, 0)

    if image.ndim == 3:
        padded = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    else:
        padded = np.pad(image, ((0, pad_h), (0, pad_w)), mode="reflect")
    return padded, (pad_h, pad_w)


def build_unet(
    in_channels: int = 3,
    out_channels: int = 1,
    base_channels: int = 32,
    edge_aux_head: bool = False,
):
    torch = require_torch()
    nn = torch.nn

    class DoubleConv(nn.Module):
        def __init__(self, in_ch: int, out_ch: int) -> None:
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.block(x)

    class Down(nn.Module):
        def __init__(self, in_ch: int, out_ch: int) -> None:
            super().__init__()
            self.block = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))

        def forward(self, x):
            return self.block(x)

    class Up(nn.Module):
        def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
            super().__init__()
            self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
            self.conv = DoubleConv(out_ch + skip_ch, out_ch)

        def forward(self, x, skip):
            x = self.up(x)
            diff_y = skip.shape[2] - x.shape[2]
            diff_x = skip.shape[3] - x.shape[3]
            if diff_y != 0 or diff_x != 0:
                x = torch.nn.functional.pad(
                    x,
                    [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2],
                )
            x = torch.cat([skip, x], dim=1)
            return self.conv(x)

    class UNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            c1 = base_channels
            c2 = base_channels * 2
            c3 = base_channels * 4
            c4 = base_channels * 8
            c5 = base_channels * 16

            self.inc = DoubleConv(in_channels, c1)
            self.down1 = Down(c1, c2)
            self.down2 = Down(c2, c3)
            self.down3 = Down(c3, c4)
            self.down4 = Down(c4, c5)
            self.up1 = Up(c5, c4, c4)
            self.up2 = Up(c4, c3, c3)
            self.up3 = Up(c3, c2, c2)
            self.up4 = Up(c2, c1, c1)
            self.outc = nn.Conv2d(c1, out_channels, kernel_size=1)
            self.edge_out = nn.Conv2d(c1, 1, kernel_size=1) if edge_aux_head else None

        def forward(self, x):
            x1 = self.inc(x)
            x2 = self.down1(x1)
            x3 = self.down2(x2)
            x4 = self.down3(x3)
            x5 = self.down4(x4)
            x = self.up1(x5, x4)
            x = self.up2(x, x3)
            x = self.up3(x, x2)
            x = self.up4(x, x1)
            segmentation_logits = self.outc(x)
            if self.edge_out is None:
                return segmentation_logits
            return {
                "segmentation": segmentation_logits,
                "edge": self.edge_out(x),
            }

    return UNet()