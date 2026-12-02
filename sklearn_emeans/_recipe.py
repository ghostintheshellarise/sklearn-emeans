"""Scaling laws and schedules from Meta FAIR e-means (Bessa et al., 2026).

Constants and formulas match facebookresearch/faiss contrib/e_means (MIT).
Paper: https://arxiv.org/abs/2611.09501
"""

from __future__ import annotations

import math

# Cosine schedule floor: alpha_min = 0.1 * alpha0 (Equation 5).
ALPHA_MIN_FACTOR = 0.1

# Revival check every this many logical batch updates.
CHECK_UNUSED_EVERY = 5

# Initial EMA mass N_j (FAISS uses 2**-16; paper uses 1e-10).
INIT_USAGE = 2.0**-16

# Mass-based revival threshold tau: revive when N_j < tau * mean(N).
UNUSED_THRESHOLD = 0.1

# Cost-based revival: remove if R_j <= 0 or R_j < 0.3 * median(R).
REMOVAL_THRESHOLD = 0.3

# Oja split-gain factor (2/pi)|U_l| must exceed removal cost.
SPLIT_GAIN = 2.0 / math.pi

# At d <= 2, mass-based revival is off when unused_threshold is None.
NO_REVIVAL_MAX_D = 2

# batch_law="auto" picks quality for d <= 16, else throughput.
AUTO_QUALITY_MAX_D = 16

# B = C_B * k**b_k * n**b_n * T**b_T  (throughput / quality).
BATCH_LAWS = {
    "throughput": (0.035134, 0.134749, 0.876473, 0.813344),
    "quality": (0.00439175, 0.134749, 0.876473, 0.813344),
}

# alpha0 = C * k**a_k * B**a_B * n**a_n * T**a_T
ALPHA_LAW = (0.8244, -0.4617, 0.9003, -0.4498, -0.1057)


def round_power_of_two(value: float) -> int:
    """Round a positive value to the nearest power of two."""
    if value <= 1:
        return 1
    low = 2 ** int(math.floor(math.log2(value)))
    high = 2 * low
    return low if value / low < high / value else high


def step_law(n: int, k: int, nepochs: float, batch_size: int) -> float:
    """Initial EMA step from the fitted step law, clamped to [1e-4, 1]."""
    coefficient, k_exp, batch_exp, n_exp, iter_exp = ALPHA_LAW
    alpha0 = (
        coefficient
        * k**k_exp
        * batch_size**batch_exp
        * n**n_exp
        * nepochs**iter_exp
    )
    return min(max(float(alpha0), 1e-4), 1.0)


def resolve_batch_law(batch_law: str, d: int) -> tuple[str, str]:
    """Resolve ``batch_law='auto'`` to a fitted law and reason string."""
    if batch_law != "auto":
        return batch_law, "requested"
    if d <= AUTO_QUALITY_MAX_D:
        return "quality", f"d <= {AUTO_QUALITY_MAX_D}"
    return "throughput", f"d > {AUTO_QUALITY_MAX_D}"


def resolve_unused_threshold(unused_threshold: float | None, d: int) -> float | None:
    """Resolve mass threshold; ``None`` keeps cost-based revival (or off at low d)."""
    if unused_threshold is None:
        return 0.0 if d <= NO_REVIVAL_MAX_D else None
    unused_threshold = float(unused_threshold)
    if unused_threshold < 0:
        raise ValueError("unused_threshold must be >= 0 (0 disables revival)")
    return unused_threshold


def resolve_recipe(
    n: int,
    k: int,
    nepochs: float,
    batch_law: str,
    batch_size: int | None,
    alpha0: float | None,
) -> tuple[int, float]:
    """Resolve statistical batch size B and initial EMA step alpha0."""
    if batch_size is None:
        if batch_law not in BATCH_LAWS:
            raise ValueError(
                f"unknown batch_law={batch_law!r}; expected one of "
                f"{sorted(BATCH_LAWS)} or 'auto'"
            )
        coefficient, k_exp, n_exp, iter_exp = BATCH_LAWS[batch_law]
        raw_batch = coefficient * k**k_exp * n**n_exp * nepochs**iter_exp
        batch_size = round_power_of_two(raw_batch)
        if batch_law == "throughput":
            batch_size = min(batch_size, round_power_of_two(n / 2))
        else:
            batch_size = min(batch_size, n // 2)
        batch_size = max(1, min(batch_size, n))
    else:
        batch_size = max(1, min(int(batch_size), n))
    if alpha0 is None:
        alpha0 = step_law(n, k, nepochs, batch_size)
    return batch_size, float(alpha0)


def epoch_rows(n: int, nepochs: float) -> list[int]:
    """Rows per epoch: whole passes, optional fractional prefix, then closing."""
    whole = math.floor(nepochs)
    remainder = int(round((nepochs - whole) * n))
    if whole == 0:
        return [remainder]
    return [n] * (whole - 1) + ([remainder] if remainder else []) + [n]


def epoch_seed(seed: int, iteration: int) -> int:
    """Derive a reproducible permutation seed that avoids replaying init."""
    s = (seed * 1000003 + iteration) % 2**32
    if s == seed % 2**32:
        s = (s + 0x9E3779B9) % 2**32
    return int(s)


def scheduled_alpha(alpha0: float, step: int, total_steps: int) -> float:
    """Cosine-anneal the EMA step toward one tenth of its initial value."""
    fraction = min(step, total_steps) / max(1, total_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * fraction))
    return alpha0 * (ALPHA_MIN_FACTOR + (1.0 - ALPHA_MIN_FACTOR) * cosine)
