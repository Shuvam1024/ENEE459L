"""Assignment 4: Otsu binarization with blur and morphological cleanup.

    python3 assignment4.py [input.jpg] [output.png]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def otsu_threshold(image: np.ndarray) -> int:
    """Return the 0–255 threshold that maximizes between-class variance."""
    if not isinstance(image, np.ndarray) or image.ndim != 2 or image.size == 0:
        raise ValueError(
            "otsu_threshold needs a non-empty 2-D grayscale image array."
        )
    flat = image.astype(np.float64).ravel()
    hist = np.bincount(flat.astype(np.int64).clip(0, 255), minlength=256).astype(
        np.float64
    )
    prob = hist / flat.size
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256, dtype=np.float64))
    mu_total = mu[-1]

    best_t = 0
    best_var = -1.0
    for t in range(256):
        w0 = omega[t]
        w1 = 1.0 - w0
        if w0 <= 0.0 or w1 <= 0.0:
            continue
        mu0 = mu[t] / w0
        mu1 = (mu_total - mu[t]) / w1
        var = w0 * w1 * (mu0 - mu1) ** 2
        if var > best_var:
            best_var = var
            best_t = t
    return int(best_t)


def binarize_image(
    input_path: str | Path,
    output_path: str | Path,
    smooth_sigma: float = 1.0,
    kernel_size: int = 3,
) -> int:
    """Grayscale → optional blur → Otsu → open/close cleanup → save 0/255 mask."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    bgr = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"could not read image: {input_path}")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.uint8)

    if smooth_sigma > 0.0:
        # OpenCV GaussianBlur uses ksize; derive odd size from sigma roughly
        k = max(3, int(2 * round(3 * float(smooth_sigma)) + 1) | 1)
        blurred = cv2.GaussianBlur(gray, (k, k), float(smooth_sigma))
        gray = np.clip(np.rint(blurred), 0, 255).astype(np.uint8)

    threshold = otsu_threshold(gray)
    mask = (gray > threshold).astype(np.uint8)

    k = int(kernel_size)
    if k < 1:
        raise ValueError(f"kernel_size is {kernel_size}; must be >= 1.")
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

    out = (cleaned * 255).astype(np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), out):
        raise ValueError(f"could not write image: {output_path}")
    return threshold


def main() -> int:
    parser = argparse.ArgumentParser(description="Otsu binarization pipeline.")
    parser.add_argument("input", nargs="?", default="face.jpg")
    parser.add_argument("output", nargs="?", default="otsu_binary.png")
    parser.add_argument("--sigma", type=float, default=1.0, help="Gaussian sigma")
    parser.add_argument("--kernel", type=int, default=3, help="Morphology kernel size")
    args = parser.parse_args()
    t = binarize_image(args.input, args.output, args.sigma, args.kernel)
    print(f"Otsu threshold={t}; wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
