"""
filters.py
==========
All the image filters of the web app, written from scratch with NumPy
(no ready-made cv2 / scipy filter functions).

Each filter receives an RGB image (H, W, 3) as a NumPy array and returns a
uint8 RGB image of the same size, so the results can be chained:

    result = apply_filter(img, "blur_gaussian", {"size": 5, "sigma": 1.5})
    result = apply_filter(result, "gamma", {"gamma": 1.8})

The only imports from ``segmentation.py`` are the low-level helpers that
module already implements by hand (convolution, Gaussian kernel, Sobel,
the two segmentation algorithms).
"""

from __future__ import annotations

import numpy as np

from segmentation import (
    sobel_magnitude,
    convolve2d,
    edge_based_segmentation,
    gaussian_kernel,
    knn_color_segmentation,
    to_gray,
)

# --------------------------------------------------------------------------- #
#  Small helpers
# --------------------------------------------------------------------------- #

def _uint8(img: np.ndarray) -> np.ndarray:
    """Round and clip to the valid uint8 range."""
    return np.clip(np.rint(np.asarray(img, dtype=np.float64)), 0, 255).astype(np.uint8)


def _as_rgb(img: np.ndarray) -> np.ndarray:
    """Make sure the image is an (H, W, 3) uint8 array."""
    img = np.asarray(img)
    if img.ndim == 2:
        return np.repeat(_uint8(img)[..., None], 3, axis=2)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
    return _uint8(img)


def _odd(value, minimum: int = 3) -> int:
    """Return the nearest odd integer >= minimum (used for kernel sizes)."""
    value = int(round(float(value)))
    value = max(minimum, value)
    if value % 2 == 0:
        value += 1
    return value


def _convolve_rgb(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply the same 2-D kernel to the three colour channels."""
    rgb = _as_rgb(img).astype(np.float64)
    out = np.stack([convolve2d(rgb[..., c], kernel) for c in range(3)], axis=-1)
    return _uint8(out)


# --------------------------------------------------------------------------- #
#  Basic point operations
# --------------------------------------------------------------------------- #

def grayscale(img: np.ndarray) -> np.ndarray:
    """RGB -> gray using 0.299R + 0.587G + 0.114B (returned as 3 channels)."""
    gray = _uint8(to_gray(img))
    return np.repeat(gray[..., None], 3, axis=2)


def binary_threshold(img: np.ndarray, threshold: float = 128) -> np.ndarray:
    """Black & white image: 255 where gray >= threshold, else 0."""
    gray = to_gray(img)
    out = (gray >= float(threshold)).astype(np.uint8) * 255
    return np.repeat(out[..., None], 3, axis=2)


def brightness(img: np.ndarray, bias: float = 30) -> np.ndarray:
    """Brighter / darker: add a bias to every pixel and clip to 0..255."""
    return _uint8(_as_rgb(img).astype(np.float64) + float(bias))


def gamma_correction(img: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Gamma correction: out = 255 * (in / 255) ** gamma.

    gamma < 1 brightens a dark image, gamma > 1 darkens a bright one.
    A 256-entry lookup table is built by hand and applied to every pixel.
    """
    gamma = min(max(float(gamma), 0.05), 10.0)
    lut = _uint8(((np.arange(256, dtype=np.float64) / 255.0) ** gamma) * 255.0)
    return lut[_as_rgb(img)]


# --------------------------------------------------------------------------- #
#  Smoothing / noise removal
# --------------------------------------------------------------------------- #

def average_filter(img: np.ndarray, size: int = 3) -> np.ndarray:
    """Box (average) filter - smooths the image and suppresses noise."""
    size = _odd(size, minimum=1)
    if size == 1:
        return _as_rgb(img)
    kernel = np.ones((size, size), dtype=np.float64) / (size * size)
    return _convolve_rgb(img, kernel)


def gaussian_blur(img: np.ndarray, size: int = 5, sigma: float = 0.0) -> np.ndarray:
    """Gaussian low-pass filter with a hand-built Gaussian kernel."""
    size = _odd(size, minimum=3)
    sigma = float(sigma)
    if sigma <= 0:
        sigma = 0.3 * ((size - 1) * 0.5 - 1) + 0.8
    return _convolve_rgb(img, gaussian_kernel(size, sigma))


def median_filter(img: np.ndarray, size: int = 3) -> np.ndarray:
    """Median filter - removes salt & pepper noise while keeping edges.

    Uses a sliding window over the numpy array and the median of every
    window (still implemented with NumPy only, no cv2.medianBlur).  Rows
    are processed in blocks so a big kernel on a big image does not need
    gigabytes of temporary memory.
    """
    rgb = _as_rgb(img)
    size = _odd(size, minimum=3)
    pad = size // 2
    padded = np.pad(rgb, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (size, size), axis=(0, 1))       # (H, W, 3, size, size)

    height, width = rgb.shape[:2]
    out = np.empty_like(rgb)
    block = max(1, 4_000_000 // (width * 3 * size * size))
    for start in range(0, height, block):
        stop = min(start + block, height)
        out[start:stop] = _uint8(np.median(windows[start:stop], axis=(-2, -1)))
    return out


def add_noise(img: np.ndarray, amount: float = 20,
              kind: str = "gaussian") -> np.ndarray:
    """Bonus: add noise so the noise-removal filters can be tested.

    kind="gaussian"     : amount is the noise standard deviation.
    kind="salt_pepper"  : amount is the percentage of corrupted pixels.
    """
    rgb = _as_rgb(img).astype(np.float64)
    rng = np.random.default_rng()

    if kind == "salt_pepper":
        fraction = min(max(float(amount) / 100.0, 0.0), 0.5)
        mask = rng.random(rgb.shape[:2])
        out = rgb.copy()
        out[mask < fraction / 2.0] = 0.0
        out[mask > 1.0 - fraction / 2.0] = 255.0
        return _uint8(out)

    noise = rng.normal(0.0, max(float(amount), 0.0), rgb.shape)
    return _uint8(rgb + noise)


# --------------------------------------------------------------------------- #
#  Edges
# --------------------------------------------------------------------------- #

def sobel_edges(img: np.ndarray, threshold: float = 15,
                smooth_sigma: float = 1.0) -> np.ndarray:
    """Edge detection with the Sobel operator.

    threshold is a percentage (0..100) of the normalised gradient magnitude.
    With threshold = 0 the gray magnitude image is shown instead of a
    binary edge map.
    """
    gray = to_gray(img)
    if smooth_sigma > 0:
        gray = convolve2d(gray, gaussian_kernel(5, float(smooth_sigma)))
    mag = sobel_magnitude(gray)

    if float(threshold) > 0:
        edges = (mag >= float(threshold) / 100.0).astype(np.uint8) * 255
    else:
        edges = _uint8(mag * 255.0)
    return np.repeat(edges[..., None], 3, axis=2)


# --------------------------------------------------------------------------- #
#  Segmentation (the last option of the project)
# --------------------------------------------------------------------------- #

def segment_edges(img: np.ndarray, threshold: float = 12,
                  min_area: float = 300, smooth_sigma: float = 1.2) -> np.ndarray:
    """Separate objects: edge-based segmentation + hole filling."""
    _, result = edge_based_segmentation(
        img,
        threshold=max(float(threshold), 0.0) / 100.0,
        min_area=int(min_area),
        smooth_sigma=float(smooth_sigma),
    )
    return result


def segment_knn_color(img: np.ndarray, k: int = 7, n_colors: int = 5,
                      min_area: float = 400) -> np.ndarray:
    """Separate objects: KNN colour segmentation."""
    _, result = knn_color_segmentation(
        img,
        k=int(k),
        n_colors=int(n_colors),
        min_area=int(min_area),
    )
    return result


# --------------------------------------------------------------------------- #
#  Dispatch (used by the FastAPI backend)
# --------------------------------------------------------------------------- #

def apply_filter(img: np.ndarray, name: str,
                 params: dict | None = None) -> np.ndarray:
    """Execute one filter by name; unknown parameter names are ignored."""
    params = params or {}

    if name == "grayscale":
        return grayscale(img)
    if name == "binary":
        return binary_threshold(img, threshold=params.get("threshold", 128))
    if name == "brightness":
        return brightness(img, bias=params.get("bias", 30))
    if name == "gamma":
        return gamma_correction(img, gamma=params.get("gamma", 1.0))
    if name == "blur_average":
        return average_filter(img, size=params.get("size", 3))
    if name == "blur_gaussian":
        return gaussian_blur(img, size=params.get("size", 5),
                             sigma=params.get("sigma", 0.0))
    if name == "median":
        return median_filter(img, size=params.get("size", 3))
    if name == "noise":
        return add_noise(img, amount=params.get("amount", 20),
                         kind=params.get("kind", "gaussian"))
    if name == "edges":
        return sobel_edges(img, threshold=params.get("threshold", 15),
                           smooth_sigma=params.get("smooth_sigma", 1.0))
    if name == "segment_edges":
        return segment_edges(img,
                             threshold=params.get("threshold", 12),
                             min_area=params.get("min_area", 300),
                             smooth_sigma=params.get("smooth_sigma", 1.2))
    if name == "segment_knn":
        return segment_knn_color(img,
                                 k=params.get("k", 7),
                                 n_colors=params.get("n_colors", 5),
                                 min_area=params.get("min_area", 400))
    raise ValueError(f"unknown filter: {name!r}")
