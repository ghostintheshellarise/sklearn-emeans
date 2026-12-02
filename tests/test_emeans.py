"""Tests for sklearn-emeans."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn_emeans import EMeans
from sklearn_emeans._assignment import knn_l2
from sklearn_emeans._recipe import resolve_recipe, scheduled_alpha, step_law


def test_recipe_laws_match_published_constants():
    batch, alpha0 = resolve_recipe(
        n=200_000, k=500, nepochs=5, batch_law="throughput", batch_size=None, alpha0=None
    )
    assert batch >= 1
    assert 1e-4 <= alpha0 <= 1.0
    assert step_law(200_000, 500, 5, batch) == pytest.approx(alpha0)
    a0 = scheduled_alpha(0.1, 0, 100)
    a_mid = scheduled_alpha(0.1, 50, 100)
    a_end = scheduled_alpha(0.1, 100, 100)
    assert a0 == pytest.approx(0.1)
    assert a_end == pytest.approx(0.01)
    assert a0 > a_mid > a_end


def test_knn_l2_ties_prefer_lower_index():
    x = np.array([[0.0, 0.0]], dtype=np.float32)
    centroids = np.array([[1.0, 0.0], [1.0, 0.0], [2.0, 0.0]], dtype=np.float32)
    dist, labels = knn_l2(x, centroids, k=1)
    assert labels[0, 0] == 0
    dist2, labels2 = knn_l2(x, centroids, k=2)
    assert list(labels2[0]) == [0, 1]


def test_fit_predict_blobs_beats_random():
    X, y_true = make_blobs(
        n_samples=3000, centers=8, n_features=16, random_state=0
    )
    X = X.astype(np.float32)
    model = EMeans(n_clusters=8, n_epochs=5, random_state=0, backend="numpy")
    labels = model.fit_predict(X)
    assert labels.shape == (len(X),)
    assert model.cluster_centers_.shape == (8, 16)
    assert model.inertia_ is not None and model.inertia_ > 0
    assert model.recipe_["backend"] == "numpy"
    # Most points should land in a dominant true-label per cluster.
    purity = 0
    for c in range(8):
        mask = labels == c
        if not mask.any():
            continue
        counts = np.bincount(y_true[mask])
        purity += counts.max()
    assert purity / len(X) > 0.85


def test_predict_and_transform():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 8)).astype(np.float32)
    model = EMeans(n_clusters=10, n_epochs=2, random_state=1, backend="numpy")
    model.fit(X)
    pred = model.predict(X)
    assert pred.shape == (500,)
    dist = model.transform(X)
    assert dist.shape == (500, 10)
    assert np.all(dist >= 0)
    # Nearest column should match predict.
    assert np.array_equal(pred, dist.argmin(axis=1))


def test_kmeanspp_init_and_manual_batch():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(800, 12)).astype(np.float32)
    model = EMeans(
        n_clusters=16,
        n_epochs=2,
        init="k-means++",
        batch_size=128,
        random_state=2,
        backend="numpy",
    )
    model.fit(X)
    assert model.recipe_["batch_size"] == 128
    assert model.n_iter_ == 2


def test_mass_based_revival():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(1000, 20)).astype(np.float32)
    model = EMeans(
        n_clusters=32,
        n_epochs=3,
        unused_threshold=0.1,
        random_state=3,
        backend="numpy",
    )
    model.fit(X)
    assert model.cluster_centers_.shape == (32, 20)


def test_spherical_mode():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(400, 10)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    model = EMeans(
        n_clusters=12, n_epochs=2, spherical=True, random_state=4, backend="numpy"
    )
    model.fit(X)
    norms = np.linalg.norm(model.cluster_centers_, axis=1)
    assert np.allclose(norms[norms > 0], 1.0, atol=1e-5)


def test_competitive_with_converged_kmeans():
    X, _ = make_blobs(n_samples=4000, centers=20, n_features=32, random_state=5)
    X = X.astype(np.float32)
    em = EMeans(
        n_clusters=20, n_epochs=3, random_state=5, backend="numpy", init="k-means++"
    )
    em.fit(X)
    km = KMeans(
        n_clusters=20, n_init=1, max_iter=25, random_state=5, algorithm="lloyd"
    )
    km.fit(X)
    # With a shared k-means++ start, a few e-means epochs match Lloyd quality.
    assert em.inertia_ <= km.inertia_ * 1.05


def test_lloyd_parity_full_batch():
    X, _ = make_blobs(n_samples=1000, centers=8, n_features=16, random_state=7)
    X = X.astype(np.float32)
    rng = np.random.RandomState(7)
    init = X[rng.permutation(len(X))[:8]]
    em = EMeans(
        n_clusters=8,
        n_epochs=15,
        batch_size=1000,
        alpha0=1.0,
        unused_threshold=0,
        init=init,
        backend="numpy",
        random_state=7,
    )
    em.fit(X)
    km = KMeans(
        n_clusters=8, n_init=1, max_iter=15, init=init, random_state=7, algorithm="lloyd"
    )
    km.fit(X)
    # float32 assignment / mean accumulation can differ slightly from sklearn.
    assert em.inertia_ == pytest.approx(km.inertia_, rel=1e-3, abs=1.0)


def test_mlx_backend_requires_package_or_skips():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(200, 8)).astype(np.float32)
    try:
        import mlx.core  # noqa: F401
    except Exception:
        with pytest.raises(ImportError):
            EMeans(n_clusters=4, backend="mlx").fit(X)
        return
    model = EMeans(n_clusters=4, n_epochs=1, backend="mlx", random_state=6)
    model.fit(X)
    assert model.recipe_["backend"] == "mlx"


def test_sklearn_clone_and_get_params():
    from sklearn.base import clone

    model = EMeans(n_clusters=5, n_epochs=1, random_state=0, backend="numpy")
    params = model.get_params()
    assert params["n_clusters"] == 5
    cloned = clone(model)
    assert cloned.get_params()["n_clusters"] == 5
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 4)).astype(np.float32)
    cloned.fit(X)
    assert cloned.cluster_centers_.shape == (5, 4)
