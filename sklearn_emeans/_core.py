"""NumPy e-means training loop without FAISS or CUDA.

Faithful to Algorithm 1 and the FAISS contrib/e_means NumPy reference
(Bessa et al., https://arxiv.org/abs/2611.09501; Meta FAIR, MIT license).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from . import _assignment as assignment
from . import _recipe as recipe

_HANDOVER_CHUNK = 1 << 16
_FLOAT32_COUNT_LIMIT = 2**24


def _compact_label_dtype(k: int) -> np.dtype:
    return np.int8 if k <= 127 else np.int16 if k <= 32767 else np.int32


def _add_rows_at(out: np.ndarray, labels: np.ndarray, rows: np.ndarray) -> None:
    """out[labels[i]] += rows[i] for every i."""
    if not np.can_cast(rows.dtype, out.dtype, "safe"):
        np.add.at(out, labels, rows)
        return
    try:
        import scipy.sparse
    except ImportError:
        np.add.at(out, labels, rows)
        return
    k, n = len(out), len(labels)
    touched = None
    if n < k:
        touched, labels = np.unique(labels, return_inverse=True)
        sums = out if touched is None else out[touched]
    else:
        sums = out
    m = len(sums)
    product = scipy.sparse.csr_matrix(
        (
            np.ones(m + n, dtype=out.dtype),
            (np.concatenate([np.arange(m), labels]), np.arange(m + n)),
        ),
        shape=(m, m + n),
    )
    result = product @ np.concatenate([sums, rows])
    if touched is None:
        out[...] = result
    else:
        out[touched] = result


def _separate_splits(donor: np.ndarray, child: np.ndarray) -> None:
    collapsed = (donor == child).all(axis=1)
    value = child[:, 0]
    with np.errstate(over="ignore"):
        neighbor = np.nextafter(value, np.float32(np.inf))
        neighbor = np.where(
            np.isfinite(neighbor),
            neighbor,
            np.nextafter(value, np.float32(-np.inf)),
        )
    child[:, 0] = np.where(collapsed, neighbor, value)


def normalize_into(source: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Project finite rows onto the unit sphere; zero maps to zero."""
    rows = max(1, (1 << 25) // (source.shape[1] * source.itemsize))
    for begin in range(0, len(source), rows):
        values = source[begin : begin + rows]
        target = out[begin : begin + rows]
        work = target if values.dtype == target.dtype else np.empty_like(values)
        maximum = np.max(np.abs(values), axis=1, keepdims=True)
        np.divide(values, np.where(maximum > 0, maximum, 1), out=work)
        norm = np.sqrt(np.einsum("ij,ij->i", work, work))[:, None]
        np.divide(work, np.where(norm > 0, norm, 1), out=work)
        if work is not target:
            np.copyto(target, work, casting="unsafe")
    return out


def accumulate_removal_stats(
    x: np.ndarray,
    labels: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    centroids: np.ndarray,
    axes: np.ndarray,
    stats: np.ndarray,
) -> None:
    """Accumulate [sum p*(x-c) | sum (d2-d1)] into stats (FAISS semantics)."""
    y = x - centroids[labels]
    p = np.einsum("ij,ij->i", y, axes[labels], dtype=np.float32)
    contrib = p[:, None] * y
    margin = d2 - d1
    margin = np.where(np.isfinite(margin), margin, 0.0).astype(np.float32, copy=False)
    _add_rows_at(stats[:, :-1], labels, contrib)
    np.add.at(stats[:, -1], labels, margin)


def update_removal_axes(
    ids: np.ndarray,
    weight: float,
    batch: np.ndarray,
    axis_stats: np.ndarray,
    axes: np.ndarray,
) -> None:
    """EMA-update U and refresh unit axes for touched centroids."""
    if len(ids) == 0:
        return
    d = axes.shape[1]
    u = axis_stats[ids, :d]
    b = batch[ids, :d]
    u += weight * b
    norms = np.linalg.norm(u.astype(np.float64), axis=1)
    valid = norms > 0
    if valid.any():
        axes[ids[valid]] = (u[valid] / norms[valid, None]).astype(np.float32)
    batch[ids] = 0


class EMeansEngine:
    """Low-level e-means trainer returning centroids and labels."""

    def __init__(
        self,
        n_clusters: int,
        *,
        n_epochs: float = 5,
        batch_size: int | None = None,
        alpha0: float | None = None,
        batch_law: str = "auto",
        random_state: int = 1234,
        verbose: bool = False,
        assignment_chunk_size: int | None = None,
        capture_assignments: bool = True,
        spherical: bool = False,
        unused_threshold: float | None = None,
        max_points_per_centroid: int | None = None,
        closing_handover: bool = True,
        backend: str = "auto",
    ) -> None:
        self.n_clusters = int(n_clusters)
        if self.n_clusters < 1:
            raise ValueError("n_clusters must be >= 1")
        n_epochs = float(n_epochs)
        if n_epochs <= 0:
            raise ValueError("n_epochs must be > 0")
        self.n_epochs = int(n_epochs) if n_epochs.is_integer() else n_epochs
        self.batch_size = batch_size
        self.alpha0 = alpha0
        self.batch_law = batch_law
        self.random_state = int(random_state)
        self.verbose = bool(verbose)
        self.assignment_chunk_size = (
            None if assignment_chunk_size is None else int(assignment_chunk_size)
        )
        self.capture_assignments = bool(capture_assignments)
        self.spherical = bool(spherical)
        self.unused_threshold = unused_threshold
        self.max_points_per_centroid = (
            None
            if max_points_per_centroid is None
            else int(max_points_per_centroid)
        )
        if self.max_points_per_centroid is not None and self.max_points_per_centroid < 1:
            raise ValueError("max_points_per_centroid must be >= 1 or None")
        self.closing_handover = bool(closing_handover)
        self.backend = assignment.detect_backend(backend)  # type: ignore[arg-type]

        self.n_features_in_: int | None = None
        self.cluster_centers_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float | None = None
        self.n_iter_: int | None = None
        self.obj_: np.ndarray | None = None
        self.iteration_stats_: list[dict[str, Any]] | None = None
        self.recipe_: dict[str, Any] | None = None
        self.n_splits_: int = 0

    # --- public API -----------------------------------------------------

    def fit(
        self,
        x: np.ndarray,
        init_centroids: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim != 2:
            raise ValueError("X must be 2-D")
        n, d = x.shape
        if n < self.n_clusters:
            raise ValueError(
                f"n_samples={n} must be >= n_clusters={self.n_clusters}"
            )
        self.n_features_in_ = d
        # Match FAISS NumpyEmeans: unused_threshold=None selects cost-based
        # revival when k > 1; a numeric value selects mass-based revival.
        if self.unused_threshold is None:
            self._unused_threshold = None if self.n_clusters > 1 else 0.0
        else:
            self._unused_threshold = recipe.resolve_unused_threshold(
                self.unused_threshold, d
            )

        keep = self._training_subset(n)
        if keep is None:
            centers, labels = self._train_rows(x, init_centroids)
        else:
            centers, sampled = self._train_rows(x[keep], init_centroids)
            labels = None
            if sampled is not None:
                labels = np.full(n, -1, dtype=sampled.dtype)
                labels[keep] = sampled
        self.cluster_centers_ = centers
        self.labels_ = labels
        self.obj_ = self._obj
        self.iteration_stats_ = self._iteration_stats
        self.recipe_ = self._recipe
        self.n_iter_ = len(self._iteration_stats or [])
        if labels is not None and centers is not None:
            # Final inertia under squared L2 of exact nearest centroids.
            dist, _ = self.assign(x)
            self.inertia_ = float(np.sum(dist, dtype=np.float64))
        return centers, labels

    def assign(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.cluster_centers_ is None:
            raise RuntimeError("call fit before assign")
        x = np.ascontiguousarray(x, dtype=np.float32)
        chunk = self.assignment_chunk_size or 65536
        n = len(x)
        distance = np.empty(n, dtype=np.float32)
        labels = np.empty(n, dtype=np.int64)
        for begin in range(0, n, chunk):
            end = min(begin + chunk, n)
            distance[begin:end], labels[begin:end] = self._assign_rows(
                x[begin:end], self.cluster_centers_
            )
        if self.spherical:
            distance *= -0.5
        return distance, labels

    # --- training -------------------------------------------------------

    def _training_subset(self, n: int) -> np.ndarray | None:
        if self.max_points_per_centroid is None:
            return None
        limit = self.max_points_per_centroid * self.n_clusters
        if n <= limit:
            return None
        rng = np.random.default_rng(self.random_state % 2**64)
        keep = rng.choice(n, limit, replace=False, shuffle=False)
        keep.sort()
        return keep

    def _train_rows(
        self,
        x: np.ndarray,
        init_centroids: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        start = time.perf_counter()
        n, d = x.shape
        k = self.n_clusters
        if init_centroids is None:
            if n == k:
                init_centroids = x
            else:
                init_centroids = x[
                    np.random.RandomState(self.random_state).permutation(n)[:k]
                ]
        self._begin(n, d, init_centroids)
        if self.verbose:
            self._report_header()
            print(
                f"  Preprocessing in {time.perf_counter() - start:.2f} s "
                f"(assignment: {self.backend})",
                flush=True,
            )

        assignments = None
        second_labels = None
        if self.capture_assignments:
            assignments = np.full(n, -1, dtype=np.int64)
            if (
                self._unused_threshold is None
                and self.closing_handover
            ):
                second_labels = np.full(n, -1, dtype=_compact_label_dtype(k))
                self._recipe["closing_handover"] = "second_nearest"
            else:
                self._recipe["closing_handover"] = None

        try:
            for epoch, rows in enumerate(self._recipe["epoch_rows"]):
                if second_labels is not None and epoch == len(self._recipe["epoch_rows"]) - 1:
                    self._handover = {
                        "labels": assignments,
                        "second": second_labels,
                        "x": x,
                        "done": 0,
                        "events": [],
                        "moved_at": np.full(k, -1, dtype=np.int64),
                    }
                order = np.random.RandomState(
                    recipe.epoch_seed(self.random_state, epoch)
                ).permutation(n)
                batch_size = self._recipe["batch_size"]
                for begin in range(0, rows, batch_size):
                    batch = order[begin : min(begin + batch_size, rows)]
                    if (
                        assignments is not None
                        and epoch == len(self._recipe["epoch_rows"]) - 1
                    ):
                        chunk_size = self._recipe["assignment_chunk_size"]
                        stats: dict[str, Any] | None = None
                        for offset in range(0, len(batch), chunk_size):
                            chunk = batch[offset : offset + chunk_size]
                            second = (
                                None
                                if second_labels is None
                                else np.empty(len(chunk), dtype=second_labels.dtype)
                            )
                            stats = self._accumulate(x, chunk, second_out=second)
                            assignments[chunk] = stats.pop("labels")
                            if second is not None:
                                second_labels[chunk] = second
                        if self._handover is not None:
                            self._handover["done"] += len(batch)
                        assert stats is not None
                        self._update(stats)
                    else:
                        self._update(self._accumulate(x, batch))
                self._end_epoch()
                if self._handover is not None:
                    self._handover_finish(order, self._recipe["epoch_rows"][-1])
            centers = self._finalize()
        except Exception:
            self._failed = True
            raise
        self.labels_ = assignments
        return centers, assignments

    def _begin(self, n: int, d: int, init_centroids: np.ndarray) -> None:
        k = self.n_clusters
        centroids = np.ascontiguousarray(init_centroids, dtype=np.float32)
        if centroids.shape != (k, d):
            raise ValueError(
                f"init_centroids shape {centroids.shape} != ({k}, {d})"
            )
        self._n = n
        self._d = d
        self._centroids = centroids.copy()
        if self.spherical:
            normalize_into(self._centroids, self._centroids)
        self._usage = np.full(k, recipe.INIT_USAGE, dtype=np.float32)
        self._batch_stats = np.empty((k, d + 1), dtype=np.float32)
        self._split_rng = np.random.RandomState(self.random_state)
        self._keeps_removal = self._unused_threshold is None or self._unused_threshold > 0
        self._removal_stats = None
        self._axes = None
        self._batch_removal = None
        self._axis_scale = 1.0
        if self._keeps_removal:
            self._removal_stats = np.zeros((k, d + 1), dtype=np.float32)
            self._batch_removal = np.zeros((k, d + 1), dtype=np.float32)
            axes = self._split_rng.standard_normal((k, d))
            self._axes = (axes / np.linalg.norm(axes, axis=1, keepdims=True)).astype(
                np.float32
            )

        batch_law, batch_law_reason = recipe.resolve_batch_law(self.batch_law, d)
        batch_size, alpha0 = recipe.resolve_recipe(
            n, k, self.n_epochs, batch_law, self.batch_size, self.alpha0
        )
        steps_per_pass = (n + batch_size - 1) // batch_size
        epoch_row_list = recipe.epoch_rows(n, self.n_epochs)
        epoch_steps = [(rows + batch_size - 1) // batch_size for rows in epoch_row_list]
        batch_given = self.batch_size is not None
        alpha_given = self.alpha0 is not None
        self._recipe = {
            "name": (
                ("manual" if alpha_given else "manual_batch")
                if batch_given
                else "canonical_v1"
            ),
            "batch_law": None if batch_given else batch_law,
            "batch_law_requested": None if batch_given else self.batch_law,
            "batch_law_reason": None if batch_given else batch_law_reason,
            "batch_size": batch_size,
            "alpha0": alpha0,
            "nepochs": self.n_epochs,
            "steps_per_pass": steps_per_pass,
            "total_steps": sum(epoch_steps),
            "epoch_rows": epoch_row_list,
            "epoch_steps": epoch_steps,
            "unused_threshold": self._unused_threshold,
            "seed": self.random_state,
            "backend": self.backend,
            "assignment_chunk_size": self.assignment_chunk_size or 65536,
            "spherical": self.spherical,
        }
        self._step = self._epoch = 0
        self._iteration_stats = []
        self._obj = None
        self.n_splits_ = 0
        self._handover = None
        self._failed = False
        self._pending_stats = None
        self._batch_accumulation = None
        self._batch_objective = None
        self._batch_centroids = None
        self._start_epoch()
        self._start_time = time.perf_counter()

    def _start_epoch(self) -> None:
        self._epoch_steps = self._epoch_rows = 0
        self._splits_before = self.n_splits_
        self._pass_counts = np.zeros(self.n_clusters, dtype=np.float64)
        self._objective = np.float64(0)
        self._pass_sums = (
            np.zeros_like(self._centroids)
            if self._epoch == len(self._recipe["epoch_rows"]) - 1
            else None
        )

    def _logical_batch_size(self) -> int:
        return min(
            self._recipe["batch_size"],
            self._recipe["epoch_rows"][self._epoch] - self._epoch_rows,
        )

    def _assign_rows(
        self,
        x: np.ndarray,
        centroids: np.ndarray,
        second_out: np.ndarray | None = None,
        second_labels_out: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        nearest = 1 if second_out is None else 2
        if self.spherical:
            similarity, labels = assignment.knn_inner_product(
                x,
                centroids,
                k=nearest,
                backend=self.backend,
                chunk_size=self._recipe.get("assignment_chunk_size")
                if self._recipe
                else self.assignment_chunk_size,
            )
            distance = -2 * similarity
        else:
            distance, labels = assignment.knn_l2(
                x,
                centroids,
                k=nearest,
                backend=self.backend,
                chunk_size=self._recipe.get("assignment_chunk_size")
                if self._recipe
                else self.assignment_chunk_size,
            )
        if second_out is not None:
            second_out[:] = distance[:, -1]
            tie = distance[:, 0] == distance[:, -1]
            if second_labels_out is not None:
                second_labels_out[:] = np.where(
                    tie, labels.max(axis=1), labels[:, -1]
                )
            return distance[:, 0], np.where(
                tie, labels.min(axis=1), labels[:, 0]
            )
        return distance[:, 0], labels[:, 0]

    def _accumulate(
        self,
        x: np.ndarray,
        index: np.ndarray | None = None,
        second_out: np.ndarray | None = None,
    ) -> dict[str, Any]:
        n = len(x) if index is None else len(index)
        pending_n = 0 if self._pending_stats is None else self._pending_stats["n"]
        target = self._logical_batch_size()
        wide = n > 0 and self._logical_batch_size() > _FLOAT32_COUNT_LIMIT
        if pending_n == 0:
            self._batch_stats.fill(0)
            accumulation = (
                np.zeros(self._batch_stats.shape, dtype=np.float64)
                if wide
                else self._batch_stats
            )
            self._batch_objective = np.float64(0)
            self._batch_centroids = self._centroids
            self._batch_accumulation = accumulation
            if self._batch_removal is not None:
                self._batch_removal.fill(0)

        accumulation = self._batch_accumulation
        objective = self._batch_objective
        centroids = self._batch_centroids
        sums, counts = accumulation[:, :-1], accumulation[:, -1]

        capture = (
            self.capture_assignments
            and self._epoch == len(self._recipe["epoch_rows"]) - 1
        )
        captured_labels = np.empty(n, dtype=np.int64) if capture else None
        chunk_size = self._recipe["assignment_chunk_size"]

        for begin in range(0, n, chunk_size):
            end = min(begin + chunk_size, n)
            rows = x[begin:end] if index is None else x[index[begin:end]]
            track = self._removal_stats is not None
            need_second = track and self._unused_threshold is None
            second = (
                np.empty(len(rows), dtype=np.float32) if need_second else None
            )
            second_labels = None
            if second_out is not None:
                second_labels = second_out[begin:end]
                if second is None:
                    second_labels[:] = -1
                    second_labels = None
            distance, labels = self._assign_rows(
                rows, centroids, second, second_labels
            )
            if track:
                accumulate_removal_stats(
                    rows,
                    labels,
                    distance,
                    distance if second is None else second,
                    centroids,
                    self._axes,
                    self._batch_removal,
                )
            if captured_labels is not None:
                captured_labels[begin:end] = labels
            if self.spherical:
                objective += 2 * len(rows)
            objective += float(distance.sum(dtype=np.float64))
            counts += np.bincount(labels, minlength=self.n_clusters).astype(
                counts.dtype, copy=False
            )
            _add_rows_at(sums, labels, rows)

        self._batch_objective = objective
        total_n = pending_n + n
        if total_n == target and accumulation is not self._batch_stats:
            self._batch_stats[...] = accumulation
            accumulation = self._batch_stats
            sums, counts = accumulation[:, :-1], accumulation[:, -1]
        complete = total_n == target or total_n == 0
        stats: dict[str, Any] = {
            "sums": sums if complete else None,
            "counts": counts if complete else None,
            "objective": objective,
            "n": total_n,
        }
        if self._removal_stats is not None:
            stats["removal"] = self._batch_removal
        if captured_labels is not None:
            stats["labels"] = captured_labels
        self._pending_stats = stats
        return stats

    def _update(self, stats: dict[str, Any]) -> None:
        expected_n = self._logical_batch_size()
        if stats["n"] != expected_n:
            # Partial accumulate; wait for the rest.
            if stats["sums"] is None:
                return
        sums, counts, objective = stats["sums"], stats["counts"], stats["objective"]
        alpha = recipe.scheduled_alpha(
            self._recipe["alpha0"], self._step, self._recipe["total_steps"]
        )
        decay = 1.0 - alpha
        self._apply_statistics(sums, counts, objective, alpha, decay, alpha == 1)
        if (self._step + 1) % recipe.CHECK_UNUSED_EVERY == 0:
            self._revive_unused()
        self._step += 1
        self._epoch_steps += 1
        self._epoch_rows += expected_n
        self._pending_stats = None
        self._batch_accumulation = self._batch_objective = None
        self._batch_centroids = None

    def _apply_statistics(
        self,
        sums: np.ndarray,
        counts: np.ndarray,
        objective: float,
        alpha: float,
        decay: float,
        replace_usage: bool,
    ) -> None:
        self._objective += objective
        if self._removal_stats is not None:
            stats, d = self._removal_stats, self._d
            stats[:, d] = decay * stats[:, d] + alpha * self._batch_removal[:, d]
            scale = self._axis_scale * decay
            if not scale > 2.0**-32:
                stats[:, :d] *= scale
                scale = 1.0
            self._axis_scale = scale
            touched = np.flatnonzero(counts)
            update_removal_axes(
                touched,
                alpha / scale,
                self._batch_removal,
                stats,
                self._axes,
            )

        self._pass_counts += counts
        if self._pass_sums is not None:
            self._pass_sums += sums

        if not replace_usage:
            self._usage *= decay
        touched = counts > 0
        selected = np.flatnonzero(touched)
        if len(selected) == 0:
            return
        retained = (
            self._usage[selected]
            if not replace_usage
            else np.zeros(len(selected), dtype=self._usage.dtype)
        )
        mass = retained + alpha * counts[selected]
        mean = sums[selected] / counts[selected, None]
        weight = alpha * counts[selected] / mass
        position = self._centroids[selected] + weight[:, None] * (
            mean - self._centroids[selected]
        )
        position[weight == 1] = mean[weight == 1]
        if self.spherical:
            normalize_into(position, position)
        self._centroids[selected] = position
        self._usage[selected] = mass

    def _revive_unused(self) -> int:
        source, target = self._choose_splits()
        if source is None:
            return 0
        return self._apply_splits(source, target)

    def _choose_splits(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        if self._unused_threshold is None:
            return self._choose_removal_splits()
        if self._unused_threshold <= 0:
            return None, None
        threshold = (
            self._usage.sum(dtype=np.float32)
            * np.float32(self._unused_threshold)
            / np.float32(self.n_clusters)
        )
        unused = self._usage < threshold
        donors = (~unused) & (self._usage > 0)
        nsplit = min(int(unused.sum()), int(donors.sum()))
        if nsplit == 0:
            return None, None
        uniform = np.maximum(
            self._split_rng.random_sample(self.n_clusters),
            np.finfo("float64").tiny,
        )
        keys = np.full(self.n_clusters, -np.inf)
        keys[donors] = np.log(self._usage[donors]) - np.log(-np.log(uniform[donors]))
        source = np.argsort(keys)[-nsplit:][::-1]
        target = np.flatnonzero(unused)[:nsplit]
        return source, target

    def _choose_removal_splits(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        assert self._removal_stats is not None
        d = self._d
        removal = self._removal_stats[:, d].astype(np.float64)
        usage = self._usage.astype(np.float64)
        axis_norm = self._axis_scale * np.linalg.norm(
            self._removal_stats[:, :d].astype(np.float64), axis=1
        )
        candidates = np.flatnonzero(
            (removal <= 0)
            | (removal < recipe.REMOVAL_THRESHOLD * np.median(removal))
        )
        if len(candidates) == 0:
            return None, None
        kept = candidates[np.argsort(removal[candidates], kind="stable")].astype(
            np.int64
        )
        donors_mask = usage > 0
        donors_mask[kept] = False
        donors = np.flatnonzero(donors_mask)
        donors = donors[
            np.argsort(-axis_norm[donors].astype(np.float32), kind="stable")
        ]
        n = min(len(kept), len(donors))
        donors, kept = donors[:n], kept[:n]
        gain = recipe.SPLIT_GAIN * axis_norm[donors].astype(np.float64)
        pays = (removal[kept] <= 0) | (gain > removal[kept])
        n = int(np.cumprod(pays).sum())
        return (donors[:n], kept[:n]) if n else (None, None)

    def _apply_splits(self, source: np.ndarray, target: np.ndarray) -> int:
        centroids = self._centroids[source].astype(np.float64)
        offset = 0.0
        if self._removal_stats is not None:
            norm = self._axis_scale * np.linalg.norm(
                self._removal_stats[source, :-1].astype(np.float64), axis=1
            )
            mass = self._usage[source].astype(np.float64)
            valid = (norm > 0) & (mass > 0) & np.isfinite(norm) & np.isfinite(mass)
            spread = np.sqrt(
                2.0
                * np.where(valid, norm / np.where(valid, mass, 1.0), 0.0)
                / np.pi
            )
            offset = spread[:, None] * self._axes[source].astype(np.float64)
        donor_centroids = (centroids - offset).astype(np.float32)
        child_centroids = (centroids + offset).astype(np.float32)
        _separate_splits(donor_centroids, child_centroids)
        if self.spherical:
            normalize_into(donor_centroids, donor_centroids)
            normalize_into(child_centroids, child_centroids)
        half_usage = self._usage[source] / 2.0
        self._usage[source] = half_usage
        self._centroids[source] = donor_centroids
        self._usage[target] = half_usage
        self._centroids[target] = child_centroids
        if self._removal_stats is not None:
            self._removal_stats[source] /= 2
            self._removal_stats[target] = self._removal_stats[source]
            self._axes[target] = self._axes[source]
        if (
            self._pass_sums is not None
            and self._unused_threshold is None
            and self._handover is None
        ):
            for v in (self._pass_sums, self._pass_counts):
                v[source] = v[target] = 0
        if self._handover is not None:
            self._handover["moved_at"][np.asarray(target)] = self._handover["done"]
            self._handover["events"].append(
                (np.asarray(target), np.asarray(source), self._handover["done"])
            )
        self.n_splits_ += len(source)
        return len(source)

    def _handover_finish(self, order: np.ndarray, rows: int) -> None:
        h, self._handover = self._handover, None
        labels, second, x, moved_at = (
            h["labels"],
            h["second"],
            h["x"],
            h["moved_at"],
        )
        handed, search = [], []
        if not (moved_at >= 0).any():
            rows = 0
        for begin in range(0, rows, _HANDOVER_CHUNK):
            index = order[begin : min(begin + _HANDOVER_CHUNK, rows)]
            rank = np.arange(begin, begin + len(index))
            stale = rank < moved_at[labels[index]]
            if not stale.any():
                continue
            nearest2 = second[index].astype(np.int64)
            usable = (
                stale
                & (nearest2 >= 0)
                & (moved_at[np.maximum(nearest2, 0)] <= rank)
            )
            labels[index[usable]] = nearest2[usable]
            handed.append(index[usable])
            search.append(index[stale & ~usable])
        handed = np.concatenate(handed) if handed else order[:0]
        search = np.concatenate(search) if search else order[:0]
        if len(search):
            chunk_size = self._recipe["assignment_chunk_size"]
            for begin in range(0, len(search), chunk_size):
                chunk = search[begin : begin + chunk_size]
                _, labels[chunk] = self._assign_rows(
                    np.ascontiguousarray(x[chunk]), self._centroids
                )
        self._close_split_centroids(
            order, rows, labels, x, moved_at, h["events"], np.concatenate((handed, search))
        )

    def _close_split_centroids(
        self,
        order: np.ndarray,
        rows: int,
        labels: np.ndarray,
        x: np.ndarray,
        moved_at: np.ndarray,
        events: list,
        stale_rows: np.ndarray,
    ) -> None:
        if not rows:
            return
        # Twin reassignment for donor/child pairs.
        target, source, born = (
            np.concatenate(v)
            for v in zip(
                *(
                    (t, s, np.full(len(t), b))
                    for t, s, b in [([0], [self.n_clusters], 0)] + events
                )
            )
        )
        span = rows + 1
        order = order[:rows]
        by_donor = np.argsort(source * span + born, kind="stable")
        target, source, born = target[by_donor], source[by_donor], born[by_donor]
        stale = np.zeros(len(labels), dtype=bool)
        rebuild = np.zeros(self.n_clusters + 1, dtype=bool)
        stale[stale_rows] = True
        key = source * span + born
        for begin in range(0, len(order), _HANDOVER_CHUNK):
            index = order[begin : begin + _HANDOVER_CHUNK]
            rank = np.arange(begin, begin + len(index))
            label = labels[index]
            split = np.minimum(
                np.searchsorted(key, label * span + rank, side="right"),
                len(key) - 1,
            )
            child = target[split]
            twin = (
                ~stale[index]
                & (source[split] == label)
                & (born[split] > rank)
                & (moved_at[child] == born[split])
            )
            own = label[twin]
            child_ids = child[twin]
            rows_idx = index[twin]
            row_vals = x[rows_idx]
            near_own = np.square(
                (row_vals - self._centroids[own]).astype(np.float64)
            ).sum(axis=1)
            near_child = np.square(
                (row_vals - self._centroids[child_ids]).astype(np.float64)
            ).sum(axis=1)
            labels[rows_idx] = np.where(
                (near_child < near_own)
                | ((near_child == near_own) & (child_ids < own)),
                child_ids,
                own,
            )
        rebuild[source] = rebuild[
            np.where(source < self.n_clusters, target, self.n_clusters)
        ] = rebuild[labels[stale_rows]] = True
        rebuild = rebuild[: self.n_clusters]
        self._pass_sums[rebuild] = 0
        self._pass_counts[rebuild] = 0
        index = order[rebuild[labels[order]]]
        chunk = self._recipe["assignment_chunk_size"]
        for begin in range(0, len(index), chunk):
            part = index[begin : begin + chunk]
            _add_rows_at(self._pass_sums, labels[part], x[part])
            self._pass_counts += np.bincount(
                labels[part], minlength=self.n_clusters
            ).astype(self._pass_counts.dtype)

    def _end_epoch(self) -> None:
        rows = self._recipe["epoch_rows"][self._epoch]
        count_square = float(np.dot(self._pass_counts, self._pass_counts))
        stat = {
            "obj": float(self._objective),
            "time": time.perf_counter() - self._start_time,
            "imbalance_factor": self.n_clusters * count_square / (rows * rows)
            if rows
            else 0.0,
            "nsplit": self.n_splits_ - self._splits_before,
        }
        self._iteration_stats.append(stat)
        if self.verbose:
            print(
                f"  Epoch {self._epoch + 1}/{len(self._recipe['epoch_rows'])}: "
                f"objective={stat['obj']:g} ({stat['time']:.2f} s, "
                f"splits={stat['nsplit']})",
                flush=True,
            )
        self._epoch += 1
        if self._epoch < len(self._recipe["epoch_rows"]):
            self._start_epoch()

    def _finalize(self) -> np.ndarray:
        nonempty = self._pass_counts > 0
        centroids = self._centroids.copy()
        if self.spherical:
            means = np.empty_like(centroids)
            for begin in range(0, self.n_clusters, 1024):
                end = min(begin + 1024, self.n_clusters)
                sums = self._pass_sums[begin:end]
                counts = self._pass_counts[begin:end]
                raw = self._centroids[begin:end]
                mean = sums / np.maximum(counts, 1)[:, None]
                mean = np.where((counts > 0)[:, None], mean, raw)
                normalize_into(mean, means[begin:end])
            centroids = means
        else:
            centroids[nonempty] = self._pass_sums[nonempty] / self._pass_counts[
                nonempty, None
            ].astype(np.float32)
        centers = np.ascontiguousarray(centroids, dtype=np.float32)
        self._obj = np.asarray(
            [s["obj"] for s in self._iteration_stats], dtype=np.float64
        )
        return centers

    def _report_header(self) -> None:
        r = self._recipe
        print(
            "This is e-means. If you use our work or find it useful, please cite "
            "Bessa et al., arXiv:2611.09501.",
            flush=True,
        )
        print(
            f"Clustering {self._n} points in {self._d}D to {self.n_clusters} "
            f"clusters, {self.n_epochs} epochs "
            f"(batch {r['batch_size']}, alpha0 {r['alpha0']:.3g}, "
            f"backend {self.backend})",
            flush=True,
        )
