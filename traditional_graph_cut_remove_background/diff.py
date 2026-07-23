## python diff.py --base point_cloud/test

from __future__ import annotations

import os
import re
import glob
import sys
import argparse

import numpy as np

# Pixel spacing in the XY plane (millimetres) — shared by all modules
PIXEL_SIZE: float = 5.0
DEFAULT_BASE_DIR = os.path.join("point_cloud", "train")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.io import read_pcd, save_pixel
from utils.depth import pointcloud_to_depth


def _build_lookup(depth_arr: np.ndarray) -> dict:
    """Build a ``{(x, y): depth}`` dict for fast pixel lookup."""
    lookup: dict = {}
    for i in range(len(depth_arr)):
        lookup[(depth_arr[i, 0], depth_arr[i, 1])] = depth_arr[i, 2]
    return lookup


def process_directory(dir_path: str) -> None:
    """Process one sample directory."""
    print(f"\n{'='*60}")
    print(f"Processing: {dir_path}")

    bg_path = os.path.join(dir_path, "background.pcd")
    if not os.path.isfile(bg_path):
        print(f"  [skip] no background.pcd")
        return

    # ── background depth ──────────────────────────────────────────────
    print(f"  Loading {os.path.basename(bg_path)} …")
    bg_depth = pointcloud_to_depth(read_pcd(bg_path), PIXEL_SIZE)
    bg_lookup = _build_lookup(bg_depth)
    bg_depth = None  # free memory
    n_bg = len(bg_lookup)
    print(f"  → {n_bg:,} pixels")

    # ── cloud files ──────────────────────────────────────────────────
    cloud_pattern = os.path.join(dir_path, "cloud_*.pcd")
    cloud_files = sorted(glob.glob(cloud_pattern))
    if not cloud_files:
        print(f"  [skip] no cloud_*.pcd files found")
        return

    for cloud_path in cloud_files:
        basename = os.path.basename(cloud_path)
        m = re.search(r"cloud_(\d+)", basename)
        if not m:
            continue
        num = m.group(1)

        print(f"\n  ── {basename} ──")

        # ── foreground depth ──────────────────────────────────────────
        cloud_depth = pointcloud_to_depth(read_pcd(cloud_path), PIXEL_SIZE)
        n_cloud = len(cloud_depth)
        print(f"  Pixels: cloud {n_cloud:,}, background {n_bg:,}")

        # ── compute difference on common pixels ──────────────────────
        diff_rows: list = []
        for i in range(len(cloud_depth)):
            xc, yc, dc = cloud_depth[i]
            key = (float(xc), float(yc))
            db = bg_lookup.get(key)
            if db is not None:
                diff_rows.append((xc, yc, dc - db))

        cloud_depth = None  # free memory

        diff_arr = np.array(diff_rows, dtype=np.float64)
        n_common = len(diff_arr)
        print(f"  Common pixels: {n_common:,} "
              f"({n_common/max(n_cloud,1)*100:.1f}% of cloud)")

        if n_common == 0:
            print(f"  [skip] no overlapping pixels")
            continue

        # diff statistics
        print(f"  Diff range: [{diff_arr[:, 2].min():.1f}, "
              f"{diff_arr[:, 2].max():.1f}]")

        # ── save outputs ─────────────────────────────────────────────
        npy_path = os.path.join(dir_path, f"diff_{num}.npy")
        np.save(npy_path, diff_arr)
        print(f"  Saved {npy_path}  ({diff_arr.nbytes/1024**2:.1f} MiB)")

        png_path = os.path.join(dir_path, f"diff_{num}.png")
        save_pixel(diff_arr, png_path, PIXEL_SIZE)
        png_size = os.path.getsize(png_path)
        print(f"  Saved {png_path}  ({png_size/1024:.1f} KiB)")


def get_directories_to_process(base_dir: str, specific_folders: list = None) -> list:
    """
    Get list of directories to process.
    
    Args:
        base_dir: Base directory containing subfolders
        specific_folders: List of specific folder names to process (or None for all)
    
    Returns:
        List of full directory paths to process
    """
    if not os.path.isdir(base_dir):
        print(f"Directory '{base_dir}' not found.")
        return []
    
    if specific_folders:
        # Process only specified folders
        dirs_to_process = []
        for folder in specific_folders:
            dir_path = os.path.join(base_dir, folder)
            if os.path.isdir(dir_path):
                dirs_to_process.append(dir_path)
            else:
                print(f"  [warning] '{dir_path}' not found, skipping")
        return sorted(dirs_to_process)
    else:
        # Process all subdirectories
        entries = sorted(os.listdir(base_dir))
        return [os.path.join(base_dir, entry) for entry in entries 
                if os.path.isdir(os.path.join(base_dir, entry))]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute depth differences between foreground clouds and background.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python diff.py                    # Process all folders in point_cloud/train/
  python diff.py 1                  # Process only point_cloud/train/1/
  python diff.py --base point_cloud/test  # Process the test split
  python diff.py --base custom_dir 1 2  # Process custom_dir/1/ and custom_dir/2/
        """
    )
    
    parser.add_argument(
        'folders',
        nargs='*',
        help='Specific folder names to process (e.g., 1 2 3)'
    )
    parser.add_argument(
        '--base', '-b',
        default=DEFAULT_BASE_DIR,
        help=f'Base directory containing sample folders (default: {DEFAULT_BASE_DIR})'
    )
    
    args = parser.parse_args()
    
    # Get directories to process
    directories = get_directories_to_process(args.base, args.folders if args.folders else None)
    
    if not directories:
        print(f"No directories found to process in '{args.base}'.")
        return
    
    print(f"Found {len(directories)} director{'y' if len(directories)==1 else 'ies'} to process:")
    for d in directories:
        print(f"  - {d}")
    
    # Process each directory
    for dir_path in directories:
        process_directory(dir_path)
    
    print(f"\n{'='*60}")
    print(f"Done! Processed {len(directories)} director{'y' if len(directories)==1 else 'ies'}.")


if __name__ == "__main__":
    main()
