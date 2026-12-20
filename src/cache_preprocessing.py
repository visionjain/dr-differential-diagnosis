"""Pre-cache Ben Graham + CLAHE preprocessing for all APTOS images.

Run once before training. Saves processed images to dataset/aptos/train_images_cached/
Training then loads from cache — no per-epoch preprocessing overhead.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np
from PIL import Image
from skimage.exposure import equalize_adapthist
from tqdm import tqdm


def process_one(args: tuple) -> str:
    src_path, dst_path = args
    if dst_path.exists():
        return "skip"
    img = cv2.imread(str(src_path))
    if img is None:
        return f"error:{src_path}"
    # Ben Graham
    img = cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0, 0), 10), -4, 128)
    # CLAHE on each channel
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img_clahe = equalize_adapthist(img_rgb, clip_limit=0.03)
    img_out = (img_clahe * 255).astype(np.uint8)
    Image.fromarray(img_out).save(dst_path, format="PNG", optimize=False)
    return "ok"


def cache_dataset(src_dir: str, dst_dir: str, workers: int = 6) -> None:
    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    images = sorted(src.glob("*.png")) + sorted(src.glob("*.jpg"))
    tasks = [(p, dst / (p.stem + ".png")) for p in images]

    print(f"Caching {len(tasks)} images → {dst}")
    ok = skip = errors = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(process_one, t): t for t in tasks}
        for fut in tqdm(as_completed(futs), total=len(tasks)):
            r = fut.result()
            if r == "ok": ok += 1
            elif r == "skip": skip += 1
            else: errors += 1; print(r)

    print(f"Done — {ok} processed, {skip} skipped, {errors} errors")
    print(f"Cache at: {dst}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="dataset/aptos/train_images")
    p.add_argument("--dst", default="dataset/aptos/train_images_cached")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    cache_dataset(args.src, args.dst, args.workers)
