# sklearn-emeans

[scikit-learn](https://scikit-learn.org/) interface for **e-means** — Meta FAIR’s mini-batch EMA clustering algorithm that typically matches or beats Lloyd k-means in about one-tenth the epochs ([arXiv:2611.09501](https://arxiv.org/abs/2611.09501)).

Built to run **fast on Apple Silicon** with **no CUDA / NVIDIA dependency**:

| Backend | Hardware | Notes |
|---|---|---|
| `numpy` (default fallback) | CPU | Uses NumPy BLAS — on macOS that is **Apple Accelerate** |
| `mlx` (optional) | Apple Silicon GPU | Metal via [MLX](https://github.com/ml-explore/mlx) for nearest-centroid GEMMs |
| `auto` (default) | — | Prefers MLX when installed, otherwise NumPy |

No FAISS install is required.

## Install

```bash
pip install sklearn-emeans

# Apple Silicon GPU acceleration (optional):
pip install "sklearn-emeans[mlx]"
```

## Quick start

```python
import numpy as np
from sklearn_emeans import EMeans

rng = np.random.default_rng(0)
X = rng.normal(size=(100_000, 64)).astype(np.float32)

model = EMeans(n_clusters=512, n_epochs=5, backend="auto", random_state=0)
labels = model.fit_predict(X)

print(model.cluster_centers_.shape)  # (512, 64)
print(model.inertia_)
print(model.recipe_["backend"], model.recipe_["batch_size"], model.recipe_["alpha0"])
```

Familiar scikit-learn methods: `fit`, `predict`, `fit_predict`, `transform`.

## Why e-means

e-means replaces Lloyd’s full-batch centroid update with an exponential moving average over mini-batches, plus:

- automatic batch size and step-size scaling laws (no hyperparameter sweep)
- cosine annealing of the step size
- dead-cluster revival (cost-based by default)

In the paper and FAISS benchmarks, it reaches Lloyd-quality loss in roughly 0.7–1.6 epochs instead of ~25.

## Apple Silicon tips

```python
# Explicit Metal path (requires mlx):
EMeans(n_clusters=1024, backend="mlx")

# CPU / Accelerate only:
EMeans(n_clusters=1024, backend="numpy")
```

For very large `n × k`, prefer `backend="mlx"` on Apple Silicon. For small problems, NumPy/Accelerate is often enough.

## Parameters worth knowing

| Parameter | Default | Meaning |
|---|---|---|
| `n_clusters` | `8` | Number of centroids |
| `n_epochs` | `5` | Passes over the data (fractional OK) |
| `batch_law` | `"auto"` | `"throughput"` / `"quality"` / `"auto"` |
| `batch_size` | law | Override batch size |
| `alpha0` | law | Override initial EMA step |
| `init` | `"k-means++"` | `"k-means++"`, `"random"`, or array |
| `backend` | `"auto"` | `"auto"`, `"numpy"`, `"mlx"` |
| `spherical` | `False` | Unit-sphere centroids (cosine geometry) |
| `unused_threshold` | `None` | `None` = cost-based revival; float = mass-based; `0` = off |

## Citation

If you use e-means, please cite the original authors:

```bibtex
@misc{bessa2026emeans,
  title  = {{e-means}: outperforming {k-means} (in one-tenth the epochs)},
  author = {Bessa, Swann and Mazar{\'e}, Pierre-Emmanuel and Szilvasy, Gergely and
            Touvron, Hugo and Picard, David and Douze, Matthijs and J{\'e}gou, Herv{\'e}},
  year   = {2026},
  note   = {Preprint},
  url    = {https://arxiv.org/abs/2611.09501}
}
```

This package reimplements the algorithm for a scikit-learn API and Apple Silicon runtimes. Algorithm constants and update rules follow Meta FAIR’s FAISS `contrib/e_means` (MIT).

## License

MIT
