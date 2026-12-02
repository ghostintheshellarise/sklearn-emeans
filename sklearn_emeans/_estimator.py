"""scikit-learn estimator wrapping e-means."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted

from ._core import EMeansEngine

BackendName = Literal["auto", "numpy", "mlx"]


class EMeans(ClusterMixin, TransformerMixin, BaseEstimator):
    """e-means clustering with a scikit-learn interface.

    e-means (Bessa et al., 2026) is a mini-batch EMA replacement for Lloyd
    k-means. It typically reaches equal or lower loss in far fewer epochs,
    with batch size and step size chosen by published scaling laws.

    This implementation runs on CPU NumPy (Apple Accelerate on macOS) and
    optionally on Apple Silicon GPUs via MLX Metal. It does not require
    FAISS, CUDA, or NVIDIA hardware.

    Parameters
    ----------
    n_clusters : int, default=8
        Number of clusters / centroids.
    n_epochs : float, default=5
        Training passes over the data. Fractional values are allowed.
        Five epochs is usually enough to beat converged Lloyd k-means.
    batch_size : int or None, default=None
        Mini-batch size. ``None`` uses the e-means batch scaling law.
    alpha0 : float or None, default=None
        Initial EMA step size. ``None`` uses the e-means step scaling law.
    batch_law : {'auto', 'throughput', 'quality'}, default='auto'
        How to choose ``batch_size`` when it is not set. ``auto`` picks
        ``quality`` for ``n_features <= 16`` and ``throughput`` otherwise.
    init : {'k-means++', 'random'} or ndarray of shape (n_clusters, n_features), \
            default='k-means++'
        Centroid initialization. ``k-means++`` is the scikit-learn default.
        ``random`` samples rows without replacement (FAISS e-means default).
    random_state : int, default=1234
        Seed for initialization, shuffling and revival.
    verbose : bool, default=False
        Print one line of progress per epoch.
    backend : {'auto', 'numpy', 'mlx'}, default='auto'
        Nearest-centroid assignment backend. ``auto`` prefers MLX on Apple
        Silicon when installed, otherwise NumPy/BLAS.
    spherical : bool, default=False
        Keep centroids on the unit sphere (cosine / inner-product geometry).
    unused_threshold : float or None, default=None
        Dead-cluster revival. ``None`` uses cost-based revival (FAISS
        default). A positive fraction uses mass-based revival; ``0``
        disables revival.
    max_points_per_centroid : int or None, default=None
        If set, train on at most this many points per centroid (FAISS-style
        subsampling). Remaining rows get label ``-1``.
    assignment_chunk_size : int or None, default=None
        Rows scored against centroids at once (memory / speed trade-off).

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_features)
        Final centroids.
    labels_ : ndarray of shape (n_samples,)
        Training labels from the last pass (or exact nearest after ``predict``).
    inertia_ : float
        Sum of squared distances to the final nearest centroids.
    n_features_in_ : int
        Number of features seen during ``fit``.
    n_iter_ : int
        Number of completed epochs.
    recipe_ : dict
        Resolved batch size, step size, backend and related run metadata.
    n_splits_ : int
        Number of dead clusters revived during training.
    obj_ : ndarray of shape (n_iter_,)
        Moving-pass objective recorded at the end of each epoch.

    Notes
    -----
    Cite the e-means paper if you use this algorithm::

        Bessa et al., "e-means: outperforming k-means (in one-tenth the epochs)",
        arXiv:2611.09501, 2026.

    Examples
    --------
    >>> import numpy as np
    >>> from sklearn_emeans import EMeans
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(2000, 16)).astype(np.float32)
    >>> model = EMeans(n_clusters=32, n_epochs=3, random_state=0)
    >>> labels = model.fit_predict(X)
    >>> labels.shape
    (2000,)
    """

    def __init__(
        self,
        n_clusters: int = 8,
        *,
        n_epochs: float = 5,
        batch_size: int | None = None,
        alpha0: float | None = None,
        batch_law: str = "auto",
        init: Any = "k-means++",
        random_state: int = 1234,
        verbose: bool = False,
        backend: BackendName = "auto",
        spherical: bool = False,
        unused_threshold: float | None = None,
        max_points_per_centroid: int | None = None,
        assignment_chunk_size: int | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.alpha0 = alpha0
        self.batch_law = batch_law
        self.init = init
        self.random_state = random_state
        self.verbose = verbose
        self.backend = backend
        self.spherical = spherical
        self.unused_threshold = unused_threshold
        self.max_points_per_centroid = max_points_per_centroid
        self.assignment_chunk_size = assignment_chunk_size

    def fit(self, X, y=None):
        """Fit e-means on ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training vectors.
        y : Ignored
            Not used; present for API consistency.

        Returns
        -------
        self : object
            Fitted estimator.
        """
        X = check_array(X, dtype=np.float32, order="C", ensure_min_samples=1)
        init_centroids = self._resolve_init(X)
        engine = EMeansEngine(
            n_clusters=self.n_clusters,
            n_epochs=self.n_epochs,
            batch_size=self.batch_size,
            alpha0=self.alpha0,
            batch_law=self.batch_law,
            random_state=int(self.random_state)
            if self.random_state is not None
            else 1234,
            verbose=self.verbose,
            assignment_chunk_size=self.assignment_chunk_size,
            capture_assignments=True,
            spherical=self.spherical,
            unused_threshold=self.unused_threshold,
            max_points_per_centroid=self.max_points_per_centroid,
            backend=self.backend,
        )
        engine.fit(X, init_centroids=init_centroids)
        self.cluster_centers_ = engine.cluster_centers_
        self.labels_ = engine.labels_
        self.inertia_ = engine.inertia_
        self.n_features_in_ = engine.n_features_in_
        self.n_iter_ = engine.n_iter_
        self.recipe_ = engine.recipe_
        self.n_splits_ = engine.n_splits_
        self.obj_ = engine.obj_
        self.iteration_stats_ = engine.iteration_stats_
        self._engine = engine
        return self

    def predict(self, X):
        """Predict the closest cluster for each sample in ``X``."""
        check_is_fitted(self, "cluster_centers_")
        X = check_array(X, dtype=np.float32, order="C")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but EMeans is expecting "
                f"{self.n_features_in_} features as input."
            )
        _, labels = self._engine.assign(X)
        return labels

    def transform(self, X):
        """Compute distances of each sample to every cluster center.

        For Euclidean mode this is squared L2. For ``spherical=True`` this
        is negative inner product (so smaller still means closer).
        """
        check_is_fitted(self, "cluster_centers_")
        X = check_array(X, dtype=np.float32, order="C")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but EMeans is expecting "
                f"{self.n_features_in_} features as input."
            )
        centers = self.cluster_centers_
        if self.spherical:
            # Broadcast negative similarities so sklearn's "closer = smaller" holds.
            sims = X @ centers.T
            return (-sims).astype(np.float32, copy=False)
        # Squared L2 to every center.
        x2 = np.einsum("ij,ij->i", X, X)[:, None]
        c2 = np.einsum("ij,ij->i", centers, centers)[None, :]
        dots = X @ centers.T
        return np.maximum(x2 + c2 - 2.0 * dots, 0.0).astype(np.float32, copy=False)

    def fit_predict(self, X, y=None):
        """Fit and return labels for ``X``."""
        return self.fit(X, y).labels_

    def _resolve_init(self, X: np.ndarray) -> np.ndarray | None:
        init = self.init
        if isinstance(init, str):
            if init == "random":
                return None
            if init == "k-means++":
                from sklearn.cluster import kmeans_plusplus

                centers, _ = kmeans_plusplus(
                    X,
                    n_clusters=self.n_clusters,
                    random_state=self.random_state,
                )
                return np.ascontiguousarray(centers, dtype=np.float32)
            raise ValueError(
                f"init={init!r} is not supported; use 'random', 'k-means++', "
                "or an array of shape (n_clusters, n_features)"
            )
        centers = check_array(init, dtype=np.float32, order="C", ensure_2d=True)
        if centers.shape != (self.n_clusters, X.shape[1]):
            raise ValueError(
                f"init array has shape {centers.shape}, expected "
                f"({self.n_clusters}, {X.shape[1]})"
            )
        return centers

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.pairwise = False
        return tags
