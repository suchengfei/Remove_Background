#!/usr/bin/env python3
"""Refine generated binary masks with napari.

Expected dataset layout under --dataset-root:
  - mask255/*.png
  - images_diff/*.png
  - images_background/*.png
  - images_workpiece/*.png

The script opens one sample at a time and overlays the editable mask on top of
the diff/background/workpiece views.

Shortcuts:
  - Right / Left: save current mask and move next / previous
  - Ctrl-S: save current mask
  - Home: jump to first sample
  - End: jump to last sample

Output masks are saved to --output-dir with the same file names as mask255.
Foreground is written as uint8 0/255.

Recommended start command:
    python script_tester/refine_masks_with_napari.py
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

try:
    import napari
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "napari is required. Install with: pip install napari[all]"
    ) from exc


@dataclass(frozen=True)
class SamplePaths:
    sample_id: str
    mask_path: Path
    diff_path: Path | None
    background_path: Path | None
    workpiece_path: Path | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refine pseudo masks with napari")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(r"D:\Data\pointcloudreconstruction\data_test\unet_data"),
        help="Dataset root produced by generate_unet_training_data.py",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for refined masks, defaults to <dataset-root>/mask255_refined",
    )
    parser.add_argument(
        "--start-id",
        type=str,
        default=None,
        help="Optional sample id to open first, such as r0000_c000",
    )
    return parser.parse_args()


def discover_samples(dataset_root: Path) -> List[SamplePaths]:
    mask_dir = dataset_root / "mask255"
    diff_dir = dataset_root / "images_diff"
    bg_dir = dataset_root / "images_background"
    wp_dir = dataset_root / "images_workpiece"

    if not mask_dir.exists():
        raise FileNotFoundError(f"Missing mask directory: {mask_dir}")

    sample_paths: List[SamplePaths] = []
    for mask_path in sorted(mask_dir.glob("*.png")):
        sample_id = mask_path.stem
        diff_path = diff_dir / f"{sample_id}.png"
        bg_path = bg_dir / f"{sample_id}.png"
        wp_path = wp_dir / f"{sample_id}.png"
        sample_paths.append(
            SamplePaths(
                sample_id=sample_id,
                mask_path=mask_path,
                diff_path=diff_path if diff_path.exists() else None,
                background_path=bg_path if bg_path.exists() else None,
                workpiece_path=wp_path if wp_path.exists() else None,
            )
        )

    if not sample_paths:
        raise FileNotFoundError(f"No mask files found in {mask_dir}")
    return sample_paths


def read_gray_image(path: Path | None, fallback_shape: tuple[int, int]) -> np.ndarray:
    if path is None:
        return np.zeros(fallback_shape, dtype=np.uint8)
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return np.zeros(fallback_shape, dtype=np.uint8)
    return image


def read_mask_labels(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Failed to read mask: {path}")
    return (image > 0).astype(np.uint8)


def write_mask(path: Path, labels: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask_u8 = (labels > 0).astype(np.uint8) * 255
    cv2.imwrite(str(path), mask_u8)


class MaskRefineSession:
    def __init__(self, samples: List[SamplePaths], output_dir: Path, start_id: str | None) -> None:
        self.samples = samples
        self.output_dir = output_dir
        self.index = self._resolve_start_index(start_id)

        first_mask = read_mask_labels(self.samples[self.index].mask_path)
        first_shape = first_mask.shape
        first_diff = read_gray_image(self.samples[self.index].diff_path, first_shape)
        first_bg = read_gray_image(self.samples[self.index].background_path, first_shape)
        first_wp = read_gray_image(self.samples[self.index].workpiece_path, first_shape)

        self.viewer = napari.Viewer(title="Mask Refiner")
        self.viewer.add_image(first_diff, name="diff", blending="additive", colormap="gray")
        self.viewer.add_image(first_bg, name="background", visible=False, blending="additive", colormap="gray")
        self.viewer.add_image(first_wp, name="workpiece", visible=False, blending="additive", colormap="gray")
        self.viewer.add_labels(first_mask, name="mask", opacity=0.45)
        self.viewer.text_overlay.visible = True

        self.diff_layer = self.viewer.layers["diff"]
        self.bg_layer = self.viewer.layers["background"]
        self.wp_layer = self.viewer.layers["workpiece"]
        self.mask_layer = self.viewer.layers["mask"]

        # Make empty masks editable immediately for from-scratch annotation.
        self.mask_layer.selected_label = 1
        self.mask_layer.mode = "paint"
        self.mask_layer.brush_size = 8
        self.mask_layer.opacity = 0.65
        self.mask_layer.contiguous = False

        self._refresh_view(reset_view=True)
        self._bind_keys()

    def _resolve_start_index(self, start_id: str | None) -> int:
        if not start_id:
            return 0
        for index, sample in enumerate(self.samples):
            if sample.sample_id == start_id:
                return index
        raise ValueError(f"start-id not found: {start_id}")

    def _current_sample(self) -> SamplePaths:
        return self.samples[self.index]

    def _output_path(self, sample: SamplePaths) -> Path:
        return self.output_dir / f"{sample.sample_id}.png"

    def _load_labels_for_sample(self, sample: SamplePaths) -> np.ndarray:
        refined_path = self._output_path(sample)
        if refined_path.exists():
            return read_mask_labels(refined_path)
        return read_mask_labels(sample.mask_path)

    def _refresh_view(self, reset_view: bool = False) -> None:
        sample = self._current_sample()
        labels = self._load_labels_for_sample(sample)
        shape = labels.shape

        self.diff_layer.data = read_gray_image(sample.diff_path, shape)
        self.bg_layer.data = read_gray_image(sample.background_path, shape)
        self.wp_layer.data = read_gray_image(sample.workpiece_path, shape)
        self.mask_layer.data = labels

        output_path = self._output_path(sample)
        status = "edited" if output_path.exists() else "new"
        self.viewer.text_overlay.text = (
            f"[{self.index + 1}/{len(self.samples)}] {sample.sample_id}\n"
            f"Paint thin parts: select layer 'mask' and drag left mouse\n"
            f"P: paint   E: erase   1/2/3: diff/background/workpiece   Ctrl-S: save\n"
            f"Right/Left: save and switch   [/]: smaller/larger brush\n"
            f"Output: {output_path}\n"
            f"State: {status}"
        )
        if reset_view:
            self.viewer.reset_view()

    def save_current(self) -> None:
        sample = self._current_sample()
        write_mask(self._output_path(sample), np.asarray(self.mask_layer.data))
        self._refresh_view(reset_view=False)
        print(f"[SAVE] {sample.sample_id}")

    def _move(self, step: int) -> None:
        self.save_current()
        new_index = min(max(self.index + step, 0), len(self.samples) - 1)
        if new_index == self.index:
            return
        self.index = new_index
        self._refresh_view(reset_view=False)

    def _jump(self, index: int) -> None:
        self.save_current()
        self.index = min(max(index, 0), len(self.samples) - 1)
        self._refresh_view(reset_view=False)

    def _bind_keys(self) -> None:
        @self.viewer.bind_key("Right")
        def _next(_viewer) -> None:
            self._move(1)

        @self.viewer.bind_key("Left")
        def _prev(_viewer) -> None:
            self._move(-1)

        @self.viewer.bind_key("Control-S")
        def _save(_viewer) -> None:
            self.save_current()

        @self.viewer.bind_key("P")
        def _paint(_viewer) -> None:
            self.mask_layer.mode = "paint"
            self.mask_layer.selected_label = 1

        @self.viewer.bind_key("E")
        def _erase(_viewer) -> None:
            self.mask_layer.mode = "erase"

        @self.viewer.bind_key("1")
        def _show_diff(_viewer) -> None:
            self.diff_layer.visible = True
            self.bg_layer.visible = False
            self.wp_layer.visible = False

        @self.viewer.bind_key("2")
        def _show_background(_viewer) -> None:
            self.diff_layer.visible = False
            self.bg_layer.visible = True
            self.wp_layer.visible = False

        @self.viewer.bind_key("3")
        def _show_workpiece(_viewer) -> None:
            self.diff_layer.visible = False
            self.bg_layer.visible = False
            self.wp_layer.visible = True

        @self.viewer.bind_key("[")
        def _smaller_brush(_viewer) -> None:
            self.mask_layer.brush_size = max(1, int(self.mask_layer.brush_size) - 1)

        @self.viewer.bind_key("]")
        def _larger_brush(_viewer) -> None:
            self.mask_layer.brush_size = int(self.mask_layer.brush_size) + 1

        @self.viewer.bind_key("Home")
        def _first(_viewer) -> None:
            self._jump(0)

        @self.viewer.bind_key("End")
        def _last(_viewer) -> None:
            self._jump(len(self.samples) - 1)


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.expanduser()
    output_dir = args.output_dir.expanduser() if args.output_dir else dataset_root / "mask255_refined"

    samples = discover_samples(dataset_root)
    session = MaskRefineSession(samples=samples, output_dir=output_dir, start_id=args.start_id)

    print(f"[INFO] loaded {len(samples)} samples")
    print(f"[INFO] refined masks will be written to: {output_dir}")
    napari.run()


if __name__ == "__main__":
    main()