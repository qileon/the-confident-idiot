"""Procedural smooth pen-stroke scribbles in 28x28 uint8."""
import numpy as np

_GRID_Y, _GRID_X = np.mgrid[0:28, 0:28].astype(np.float32)
_T = np.linspace(0.0, 1.0, 40, dtype=np.float32)
_B0 = (1.0 - _T) ** 3
_B1 = 3.0 * ((1.0 - _T) ** 2) * _T
_B2 = 3.0 * (1.0 - _T) * (_T ** 2)
_B3 = _T ** 3


def _draw_chunk(rng: np.random.Generator, count: int) -> np.ndarray:
    canvas = np.zeros((count, 28, 28), dtype=np.float32)
    n_strokes = rng.integers(1, 4, size=count)
    widths = rng.uniform(1.15, 1.75, size=(count, 1, 1)).astype(np.float32)
    peaks = rng.uniform(0.85, 1.0, size=(count, 1, 1)).astype(np.float32)

    gx = _GRID_X[None, :, :, None]
    gy = _GRID_Y[None, :, :, None]

    for stroke_idx in range(3):
        active = n_strokes > stroke_idx
        if not np.any(active):
            continue
        k = int(active.sum())
        p0 = rng.uniform(4.5, 23.5, size=(k, 2)).astype(np.float32)
        p3 = rng.uniform(4.5, 23.5, size=(k, 2)).astype(np.float32)
        p1 = rng.uniform(2.0, 26.0, size=(k, 2)).astype(np.float32)
        p2 = rng.uniform(2.0, 26.0, size=(k, 2)).astype(np.float32)

        px = (
            p0[:, 0:1] * _B0
            + p1[:, 0:1] * _B1
            + p2[:, 0:1] * _B2
            + p3[:, 0:1] * _B3
        )
        py = (
            p0[:, 1:2] * _B0
            + p1[:, 1:2] * _B1
            + p2[:, 1:2] * _B2
            + p3[:, 1:2] * _B3
        )

        dx = gx - px[:, None, None, :]
        dy = gy - py[:, None, None, :]
        dist = np.sqrt(np.min(dx * dx + dy * dy, axis=-1))
        ink = np.clip((widths[active] - dist) / 0.85, 0.0, 1.0)
        canvas[active] = np.maximum(canvas[active], ink)

    img = np.rint(canvas * peaks * 255.0).clip(0.0, 255.0).astype(np.uint8)
    return img


def make_scribbles(n: int, seed: int) -> np.ndarray:
    """Return n deterministic 28x28 uint8 scribble images."""
    if n <= 0:
        return np.zeros((0, 28, 28), dtype=np.uint8)
    rng = np.random.default_rng(seed)
    chunk_size = 256
    parts = []
    remaining = n
    while remaining > 0:
        take = min(chunk_size, remaining)
        parts.append(_draw_chunk(rng, take))
        remaining -= take
    return np.concatenate(parts, axis=0)
