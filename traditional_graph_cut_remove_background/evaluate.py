#!/usr/bin/env python3
"""Evaluate graph-cut masks against napari-refined GT masks.

Default pairing in each sample folder:
  - prediction: mask_diff_<N>.png
  - GT:         refine_mask_diff_<N>.png

Only recall, precision, and F1 are reported. Results are written to:
  results/<current_timestamp>/
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_BASE_PATH = PROJECT_ROOT / "point_cloud" / "train"


@dataclass(frozen=True)
class ImageMetrics:
    folder: str
    pred_file: str
    gt_file: str
    recall: float
    precision: float
    f1: float


@dataclass(frozen=True)
class CountMetrics:
    tp: int
    fp: int
    fn: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate mask_diff_*.png against refine_mask_diff_*.png."
    )
    parser.add_argument(
        "--base-path",
        type=Path,
        default=DEFAULT_BASE_PATH,
        help="Root containing sample folders. Default: point_cloud/train",
    )
    parser.add_argument(
        "--folders",
        nargs="*",
        default=None,
        help="Optional folder ids to evaluate, e.g. 1 2 16 or 1-5. Default: all.",
    )
    parser.add_argument(
        "--mask-prefix",
        default="mask_diff",
        help="Prediction mask prefix. Default: mask_diff",
    )
    parser.add_argument(
        "--gt-prefix",
        default="refine_mask_diff",
        help="GT mask prefix. Default: refine_mask_diff",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=127,
        help="Pixels greater than this value are treated as foreground. Default: 127",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=PROJECT_ROOT / "results",
        help="Root folder for timestamped result output. Default: results",
    )
    return parser.parse_args()


def numeric_sort_key(path: Path) -> Tuple[int, str]:
    return (int(path.name), path.name) if path.name.isdigit() else (10**9, path.name)


def expand_folders(folders: Optional[Iterable[str]], base_path: Path) -> List[Path]:
    if folders is None:
        return sorted([p for p in base_path.iterdir() if p.is_dir()], key=numeric_sort_key)

    expanded: List[str] = []
    for item in folders:
        if "-" in item:
            start, end = item.split("-", 1)
            expanded.extend(str(i) for i in range(int(start), int(end) + 1))
        else:
            expanded.append(item)
    return [base_path / folder for folder in expanded]


def read_binary_mask(path: Path, threshold: int) -> np.ndarray:
    image = np.asarray(Image.open(path).convert("L"))
    return image > threshold


def calculate_counts(pred_mask: np.ndarray, gt_mask: np.ndarray) -> CountMetrics:
    if pred_mask.shape != gt_mask.shape:
        raise ValueError(
            f"shape mismatch: prediction {pred_mask.shape}, GT {gt_mask.shape}"
        )

    tp = int(np.logical_and(pred_mask, gt_mask).sum())
    fp = int(np.logical_and(pred_mask, np.logical_not(gt_mask)).sum())
    fn = int(np.logical_and(np.logical_not(pred_mask), gt_mask).sum())
    return CountMetrics(tp=tp, fp=fp, fn=fn)


def rates_from_counts(counts: CountMetrics) -> Tuple[float, float, float]:
    recall = counts.tp / (counts.tp + counts.fn) if counts.tp + counts.fn else 0.0
    precision = counts.tp / (counts.tp + counts.fp) if counts.tp + counts.fp else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return recall, precision, f1


def evaluate_pair(
    pred_path: Path,
    gt_path: Path,
    folder_name: str,
    threshold: int,
) -> Tuple[ImageMetrics, CountMetrics]:
    pred_mask = read_binary_mask(pred_path, threshold)
    gt_mask = read_binary_mask(gt_path, threshold)
    counts = calculate_counts(pred_mask, gt_mask)
    recall, precision, f1 = rates_from_counts(counts)
    metrics = ImageMetrics(
        folder=folder_name,
        pred_file=pred_path.name,
        gt_file=gt_path.name,
        recall=recall,
        precision=precision,
        f1=f1,
    )
    return metrics, counts


def evaluate_folder(
    folder_path: Path,
    mask_prefix: str,
    gt_prefix: str,
    threshold: int,
) -> Tuple[List[ImageMetrics], List[CountMetrics], List[str]]:
    results: List[ImageMetrics] = []
    counts_list: List[CountMetrics] = []
    warnings: List[str] = []

    for pred_path in sorted(folder_path.glob(f"{mask_prefix}_*.png")):
        prefix = f"{mask_prefix}_"
        suffix = pred_path.name[len(prefix):]
        gt_path = folder_path / f"{gt_prefix}_{suffix}"
        if not gt_path.exists():
            warnings.append(f"[{folder_path.name}] missing GT for {pred_path.name}: {gt_path.name}")
            continue

        try:
            metrics, counts = evaluate_pair(
                pred_path=pred_path,
                gt_path=gt_path,
                folder_name=folder_path.name,
                threshold=threshold,
            )
        except Exception as exc:
            warnings.append(f"[{folder_path.name}] failed {pred_path.name}: {exc}")
            continue

        results.append(metrics)
        counts_list.append(counts)

    if not results:
        warnings.append(f"[{folder_path.name}] no valid {mask_prefix}_*.png / {gt_prefix}_*.png pairs")

    return results, counts_list, warnings


def summarize(
    metrics: List[ImageMetrics],
    counts: List[CountMetrics],
) -> Dict[str, Union[float, int]]:
    if not metrics:
        return {
            "image_count": 0,
            "macro_recall": 0.0,
            "macro_precision": 0.0,
            "macro_f1": 0.0,
            "micro_recall": 0.0,
            "micro_precision": 0.0,
            "micro_f1": 0.0,
        }

    total_counts = CountMetrics(
        tp=sum(c.tp for c in counts),
        fp=sum(c.fp for c in counts),
        fn=sum(c.fn for c in counts),
    )
    micro_recall, micro_precision, micro_f1 = rates_from_counts(total_counts)

    return {
        "image_count": len(metrics),
        "macro_recall": float(np.mean([m.recall for m in metrics])),
        "macro_precision": float(np.mean([m.precision for m in metrics])),
        "macro_f1": float(np.mean([m.f1 for m in metrics])),
        "micro_recall": micro_recall,
        "micro_precision": micro_precision,
        "micro_f1": micro_f1,
    }


def write_outputs(
    output_dir: Path,
    base_path: Path,
    metrics: List[ImageMetrics],
    counts: List[CountMetrics],
    warnings: List[str],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(metrics, counts)

    csv_path = output_dir / "per_image_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["folder", "pred_file", "gt_file", "recall", "precision", "f1"],
        )
        writer.writeheader()
        for item in metrics:
            writer.writerow(asdict(item))

    json_path = output_dir / "summary.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "base_path": str(base_path),
                "summary": summary,
                "warnings": warnings,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    report_path = output_dir / "report.txt"
    lines = [
        "Mask Evaluation Report",
        "=" * 80,
        f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Base path: {base_path}",
        f"Images evaluated: {summary['image_count']}",
        "",
        "Overall metrics",
        "-" * 80,
        f"Macro Recall:    {summary['macro_recall']:.6f}",
        f"Macro Precision: {summary['macro_precision']:.6f}",
        f"Macro F1:        {summary['macro_f1']:.6f}",
        f"Micro Recall:    {summary['micro_recall']:.6f}",
        f"Micro Precision: {summary['micro_precision']:.6f}",
        f"Micro F1:        {summary['micro_f1']:.6f}",
        "",
        "Per-image metrics",
        "-" * 80,
    ]

    for item in metrics:
        lines.append(
            f"{item.folder}/{item.pred_file} vs {item.gt_file}: "
            f"recall={item.recall:.6f}, precision={item.precision:.6f}, f1={item.f1:.6f}"
        )

    if warnings:
        lines.extend(["", "Warnings", "-" * 80])
        lines.extend(warnings)

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    base_path = args.base_path.expanduser()
    if not base_path.is_absolute():
        base_path = PROJECT_ROOT / base_path

    if not base_path.exists():
        raise SystemExit(f"Missing base path: {base_path}")

    all_metrics: List[ImageMetrics] = []
    all_counts: List[CountMetrics] = []
    all_warnings: List[str] = []

    for folder_path in expand_folders(args.folders, base_path):
        if not folder_path.is_dir():
            all_warnings.append(f"[{folder_path.name}] folder does not exist: {folder_path}")
            continue

        metrics, counts, warnings = evaluate_folder(
            folder_path=folder_path,
            mask_prefix=args.mask_prefix,
            gt_prefix=args.gt_prefix,
            threshold=args.threshold,
        )
        all_metrics.extend(metrics)
        all_counts.extend(counts)
        all_warnings.extend(warnings)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_root = args.results_root.expanduser()
    if not results_root.is_absolute():
        results_root = PROJECT_ROOT / results_root
    output_dir = results_root / timestamp

    write_outputs(
        output_dir=output_dir,
        base_path=base_path,
        metrics=all_metrics,
        counts=all_counts,
        warnings=all_warnings,
    )

    summary = summarize(all_metrics, all_counts)
    print(f"Results saved to: {output_dir}")
    print(f"Images evaluated: {summary['image_count']}")
    print(
        "Macro: "
        f"recall={summary['macro_recall']:.6f}, "
        f"precision={summary['macro_precision']:.6f}, "
        f"f1={summary['macro_f1']:.6f}"
    )
    print(
        "Micro: "
        f"recall={summary['micro_recall']:.6f}, "
        f"precision={summary['micro_precision']:.6f}, "
        f"f1={summary['micro_f1']:.6f}"
    )
    if all_warnings:
        print(f"Warnings: {len(all_warnings)}")


if __name__ == "__main__":
    main()
