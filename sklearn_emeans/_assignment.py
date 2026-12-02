"""Nearest-centroid assignment backends (NumPy/BLAS and optional MLX Metal)."""

from __future__ import annotations

from typing import Literal

import numpy as np

BackendName = Literal["auto", "numpy", "mlx"]


def detect_backend(requested: BackendName = "auto") -> str:
    """Pick an assignment backend. Prefer MLX on Apple Silicon when available."""
    if requested == "numpy":
        return "numpy"
    if requested == "mlx":
        if _mlx_available():
            return "mlx"
        raise ImportError(
            "backend='mlx' requires the mlx package on Apple Silicon "
            "(pip install 'sklearn-emeans[mlx]')."
        )
    # auto
    if _mlx_available():
        return "mlx"
    return "numpy"


def _mlx_available() -> bool:
    try:
        import mlx.core as mx  # noqa: F401

        return True
    except Exception:
        return False


def knn_l2(
    x: np.ndarray,
    centroids: np.ndarray,
    k: int = 1,
    *,
    backend: str = "numpy",
    chunk_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (distances, labels) for the k nearest centroids under squared L2.

    Distances are squared Euclidean. Ties break toward the lower centroid id,
    matching FAISS knn behavior used by e-means.
    """
    if k not in (1, 2):
        raise ValueError("only k=1 or k=2 are supported")
    x = np.ascontiguousarray(x, dtype=np.float32)
    centroids = np.ascontiguousarray(centroids, dtype=np.float32)
    if x.ndim != 2 or centroids.ndim != 2:
        raise ValueError("x and centroids must be 2-D")
    if x.shape[1] != centroids.shape[1]:
        raise ValueError("x and centroids must share the same dimension")
    if len(centroids) == 0:
        raise ValueError("centroids must be non-empty")
    if len(x) == 0:
        shape = (0, k)
        return np.empty(shape, dtype=np.float32), np.empty(shape, dtype=np.int64)

    if backend == "mlx":
        return _knn_l2_mlx(x, centroids, k=k, chunk_size=chunk_size)
    return _knn_l2_numpy(x, centroids, k=k, chunk_size=chunk_size)


def knn_inner_product(
    x: np.ndarray,
    centroids: np.ndarray,
    k: int = 1,
    *,
    backend: str = "numpy",
    chunk_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (similarities, labels) for the k largest inner products."""
    if k not in (1, 2):
        raise ValueError("only k=1 or k=2 are supported")
    x = np.ascontiguousarray(x, dtype=np.float32)
    centroids = np.ascontiguousarray(centroids, dtype=np.float32)
    if len(x) == 0:
        shape = (0, k)
        return np.empty(shape, dtype=np.float32), np.empty(shape, dtype=np.int64)
    if backend == "mlx":
        return _knn_ip_mlx(x, centroids, k=k, chunk_size=chunk_size)
    return _knn_ip_numpy(x, centroids, k=k, chunk_size=chunk_size)


def _default_chunk(n_rows: int, d: int, n_centroids: int) -> int:
    # Keep the distance block under ~64 MiB of float32.
    bytes_per_row = max(1, n_centroids) * 4
    budget = 64 << 20
    return max(1, min(n_rows, budget // bytes_per_row, 65536))


def _knn_l2_numpy(
    x: np.ndarray,
    centroids: np.ndarray,
    k: int,
    chunk_size: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    n, d = x.shape
    chunk = chunk_size or _default_chunk(n, d, len(centroids))
    c2 = np.einsum("ij,ij->i", centroids, centroids, dtype=np.float32)
    distances = np.empty((n, k), dtype=np.float32)
    labels = np.empty((n, k), dtype=np.int64)
    for begin in range(0, n, chunk):
        end = min(begin + chunk, n)
        block = x[begin:end]
        # ||x-c||^2 = ||x||^2 + ||c||^2 - 2 x·c
        x2 = np.einsum("ij,ij->i", block, block, dtype=np.float32)[:, None]
        dots = block @ centroids.T
        dist = np.maximum(x2 + c2[None, :] - 2.0 * dots, 0.0)
        distances[begin:end], labels[begin:end] = _topk_smallest(dist, k)
    return distances, labels


def _knn_ip_numpy(
    x: np.ndarray,
    centroids: np.ndarray,
    k: int,
    chunk_size: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    n, d = x.shape
    chunk = chunk_size or _default_chunk(n, d, len(centroids))
    similarities = np.empty((n, k), dtype=np.float32)
    labels = np.empty((n, k), dtype=np.int64)
    for begin in range(0, n, chunk):
        end = min(begin + chunk, n)
        sims = x[begin:end] @ centroids.T
        similarities[begin:end], labels[begin:end] = _topk_largest(sims, k)
    return similarities, labels


def _topk_smallest(dist: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """k smallest values per row; ties prefer the lower column index."""
    n, m = dist.shape
    if k == 1 or m == 1:
        # argmin already prefers the first occurrence on ties.
        idx = np.argmin(dist, axis=1)
        vals = dist[np.arange(n), idx]
        return vals[:, None].astype(np.float32, copy=False), idx[:, None].astype(
            np.int64, copy=False
        )
    # For k=2, use partial sort then order by (value, index).
    idx = np.argpartition(dist, kth=k - 1, axis=1)[:, :k]
    vals = np.take_along_axis(dist, idx, axis=1)
    # Stable order: value ascending, then index ascending.
    order = np.lexsort((idx, vals), axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    vals = np.take_along_axis(vals, order, axis=1)
    return vals.astype(np.float32, copy=False), idx.astype(np.int64, copy=False)


def _topk_largest(sims: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    n, m = sims.shape
    if k == 1 or m == 1:
        idx = np.argmax(sims, axis=1)
        vals = sims[np.arange(n), idx]
        return vals[:, None].astype(np.float32, copy=False), idx[:, None].astype(
            np.int64, copy=False
        )
    idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
    vals = np.take_along_axis(sims, idx, axis=1)
    # Value descending, then index ascending on ties.
    order = np.lexsort((idx, -vals), axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    vals = np.take_along_axis(vals, order, axis=1)
    return vals.astype(np.float32, copy=False), idx.astype(np.int64, copy=False)


def _knn_l2_mlx(
    x: np.ndarray,
    centroids: np.ndarray,
    k: int,
    chunk_size: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    import mlx.core as mx

    n, d = x.shape
    chunk = chunk_size or _default_chunk(n, d, len(centroids))
    c = mx.array(centroids)
    c2 = mx.sum(c * c, axis=1)
    distances = np.empty((n, k), dtype=np.float32)
    labels = np.empty((n, k), dtype=np.int64)
    for begin in range(0, n, chunk):
        end = min(begin + chunk, n)
        block = mx.array(x[begin:end])
        x2 = mx.sum(block * block, axis=1, keepdims=True)
        dots = block @ c.T
        dist = mx.maximum(x2 + c2[None, :] - 2.0 * dots, 0.0)
        dist_np = np.asarray(dist, dtype=np.float32)
        distances[begin:end], labels[begin:end] = _topk_smallest(dist_np, k)
    return distances, labels


def _knn_ip_mlx(
    x: np.ndarray,
    centroids: np.ndarray,
    k: int,
    chunk_size: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    import mlx.core as mx

    n, d = x.shape
    chunk = chunk_size or _default_chunk(n, d, len(centroids))
    c = mx.array(centroids)
    similarities = np.empty((n, k), dtype=np.float32)
    labels = np.empty((n, k), dtype=np.int64)
    for begin in range(0, n, chunk):
        end = min(begin + chunk, n)
        sims = np.asarray(mx.array(x[begin:end]) @ c.T, dtype=np.float32)
        similarities[begin:end], labels[begin:end] = _topk_largest(sims, k)
    return similarities, labels
