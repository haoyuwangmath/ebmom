"""Moment-estimation pipeline (Numba-accelerated).

This module estimates moments in a (possibly correlated) linear model using
Hermite-polynomial identities and dynamic-programming tensor sums.

The focus here is *cleanliness* while preserving the original behavior/perf.
"""

from __future__ import annotations

import os
import time
import warnings
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
import itertools

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.special import comb, factorial
from tqdm import tqdm


warnings.filterwarnings("ignore")


SAVE_DIR = "moment_results"
EPS = 1e-12


# -----------------------------------------------------------------------------
# Hermite polynomials
# -----------------------------------------------------------------------------

def hermite_probabilists_python(n: int, x: float) -> float:
    """Probabilists' Hermite polynomial He_n(x) (pure Python fallback)."""
    if n < 0:
        return 0.0
    if n == 0:
        return 1.0
    if n == 1:
        return float(x)

    he_nm2 = 1.0
    he_nm1 = float(x)
    for k in range(2, n + 1):
        he_n = x * he_nm1 - (k - 1) * he_nm2
        he_nm2, he_nm1 = he_nm1, he_n
    return he_nm1


@njit(fastmath=True)
def hermite_probabilists_numba(n: int, x: float) -> float:
    """Probabilists' Hermite polynomial He_n(x) (Numba)."""
    if n < 0:
        return 0.0
    if n == 0:
        return 1.0
    if n == 1:
        return x
    if n == 2:
        return x * x - 1.0
    if n == 3:
        return x * x * x - 3.0 * x
    if n == 4:
        return x**4 - 6.0 * x * x + 3.0
    if n == 5:
        return x**5 - 10.0 * x**3 + 15.0 * x
    if n == 6:
        return x**6 - 15.0 * x**4 + 45.0 * x**2 - 15.0

    he_nm2 = 1.0
    he_nm1 = x
    for k in range(2, n + 1):
        he_n = x * he_nm1 - (k - 1) * he_nm2
        he_nm2 = he_nm1
        he_nm1 = he_n
    return he_nm1


# -----------------------------------------------------------------------------
# Basic moment estimators
# -----------------------------------------------------------------------------


@njit(parallel=True, fastmath=True)
def m1_hat_basic_fast(X: np.ndarray, y: np.ndarray) -> float:
    """Estimate the mean (m1) via the same formula as the original script."""
    n, p = X.shape

    x_ones = np.zeros(n)
    for i in prange(n):
        s = 0.0
        for j in range(p):
            s += X[i, j]
        x_ones[i] = s

    num = 0.0
    den = 0.0
    for i in range(n):
        num += x_ones[i] * y[i, 0]
        den += x_ones[i] * x_ones[i]

    return num / den


@njit(parallel=True, fastmath=True)
def m2_hat_basic_fast(X: np.ndarray, y: np.ndarray) -> float:
    """(Optional) second moment estimator from the original code."""
    n, p = X.shape

    # Xt_y = X.T @ y
    xt_y = np.zeros(p)
    for j in prange(p):
        s = 0.0
        for i in range(n):
            s += X[i, j] * y[i, 0]
        xt_y[j] = s

    xt_y_norm_sq = 0.0
    for j in range(p):
        xt_y_norm_sq += xt_y[j] * xt_y[j]

    x_norm_sq = 0.0
    for i in prange(n):
        for j in range(p):
            x_norm_sq += X[i, j] * X[i, j]

    xtx_norm_sq = 0.0
    for i in prange(p):
        for j in range(p):
            dot = 0.0
            for k in range(n):
                dot += X[k, i] * X[k, j]
            xtx_norm_sq += dot * dot

    return (xt_y_norm_sq - x_norm_sq) / xtx_norm_sq


# -----------------------------------------------------------------------------
# F_k computations
# -----------------------------------------------------------------------------


def F_fallback(X: np.ndarray, y: np.ndarray, k: int) -> float:
    """Pure numpy fallback for F_k (useful for debugging)."""
    norms = np.linalg.norm(X, axis=0)
    xt_y = np.squeeze(X.T @ y)

    out = 0.0
    for j in range(len(norms)):
        if norms[j] > EPS:
            x_val = xt_y[j] / norms[j]
            out += (norms[j] ** k) * hermite_probabilists_python(k, x_val)
    return float(out)


@njit(parallel=True, fastmath=True)
def F_fast(X: np.ndarray, y: np.ndarray, k: int) -> float:
    """Compute F_k = sum_j ||X_j||^k He_k((X_j^T y)/||X_j||)."""
    n, p = X.shape
    out = 0.0

    for j in prange(p):
        norm_sq = 0.0
        dot = 0.0
        for i in range(n):
            xij = X[i, j]
            norm_sq += xij * xij
            dot += xij * y[i, 0]

        if norm_sq <= 1e-30:
            continue

        norm = np.sqrt(norm_sq)
        x_val = dot / norm
        out += (norm ** k) * hermite_probabilists_numba(k, x_val)

    return out


@njit(parallel=True, fastmath=True)
def F_fast_scaled(
    X: np.ndarray,
    y: np.ndarray,
    sigma: float,
    k: int,
    scale: float,
) -> float:
    """Scaled version used by the centered-moment estimator.

    Matches the original behavior:
      - x_val uses unscaled norm
      - norm factor uses (norm/scale)
      - Hermite evaluated at (x_val/sigma)
    """
    n, p = X.shape
    out = 0.0

    for j in prange(p):
        norm_sq = 0.0
        dot = 0.0
        for i in range(n):
            xij = X[i, j]
            norm_sq += xij * xij
            dot += xij * y[i, 0]

        if norm_sq <= 1e-30:
            continue

        norm = np.sqrt(norm_sq)
        scaled_norm = norm / scale
        x_val = dot / norm
        out += ((sigma * scaled_norm) ** k) * hermite_probabilists_numba(k, x_val / sigma)

    return out


# -----------------------------------------------------------------------------
# Tensor sums + cached combinatorics
# -----------------------------------------------------------------------------


@lru_cache(maxsize=None)
def multinomial_cached(degrees_tuple: tuple[int, ...]) -> int:
    """Multinomial coefficient with caching."""
    degrees = list(degrees_tuple)
    total = sum(degrees)
    if total == 0:
        return 1

    out = 1
    remaining = total
    for k in degrees:
        if k > 0:
            out *= comb(remaining, k, exact=True)
            remaining -= k
    return int(out)


@njit(fastmath=True)
def _poly_coeff_one_row(x_row: np.ndarray, d_array: np.ndarray) -> float:
    """DP coefficient for one row (Numba)."""
    t = len(d_array)
    num_states = 1 << t

    dp = np.zeros(num_states)
    dp[0] = 1.0

    p_len = len(x_row)
    for i in range(p_len):
        xi = x_row[i]
        new_dp = dp.copy()

        for state in range(num_states):
            v = dp[state]
            if v == 0.0:
                continue
            for j in range(t):
                if (state & (1 << j)) == 0:
                    new_state = state | (1 << j)
                    new_dp[new_state] += v * (xi ** d_array[j])

        dp = new_dp

    return dp[num_states - 1]


@njit(parallel=True, fastmath=True)
def _poly_coeff_all_rows(X: np.ndarray, d_array: np.ndarray) -> np.ndarray:
    out = np.zeros(X.shape[0])
    for i in prange(X.shape[0]):
        out[i] = _poly_coeff_one_row(X[i], d_array)
    return out


def tensor_sum_fast(H: np.ndarray, degrees: tuple[int, ...]) -> float:
    """Compute the tensor sum term for a given composition (unscaled)."""
    lead = multinomial_cached(degrees)

    # divide by factorials for repeated degrees
    deg_counts = Counter(degrees)
    norm = 1
    for c in deg_counts.values():
        norm *= factorial(c)
    lead = lead / norm

    d_array = np.asarray(degrees, dtype=np.float64)
    poly_vals = _poly_coeff_all_rows(H, d_array)
    return float(lead * np.sum(poly_vals))


def tensor_sum_fast_scaled(H: np.ndarray, degrees: tuple[int, ...], scale: float) -> float:
    """Compute the tensor sum term for a given composition (H scaled by `scale`)."""
    lead = multinomial_cached(degrees)

    deg_counts = Counter(degrees)
    norm = 1
    for c in deg_counts.values():
        norm *= factorial(c)
    lead = lead / norm

    d_array = np.asarray(degrees, dtype=np.float64)
    poly_vals = _poly_coeff_all_rows(H / scale, d_array)
    return float(lead * np.sum(poly_vals))


@lru_cache(maxsize=None)
def compositions_cached(k: int, t: int) -> list[tuple[int, ...]]:
    """All compositions of k into t positive parts, cached."""
    if t == 1:
        return [(k,)]

    out: list[tuple[int, ...]] = []
    for c in itertools.combinations(range(1, k), t - 1):
        d = [c[0]] + [c[i] - c[i - 1] for i in range(1, len(c))] + [k - c[-1]]
        out.append(tuple(d))
    return out


# -----------------------------------------------------------------------------
# Moment computation
# -----------------------------------------------------------------------------


def estimate_sigma(X: np.ndarray, y: np.ndarray) -> float:
    """Noise standard deviation estimator (kept as in the original code)."""
    n, _ = X.shape
    y_norm_sq = float(np.linalg.norm(y) ** 2)
    xt_y = X.T @ y
    xt_y_norm_sq = float(np.linalg.norm(xt_y) ** 2)

    xt_x = X.T @ X
    xt_x_fro_sq = float(np.linalg.norm(xt_x, "fro") ** 2)
    x_fro_sq = float(np.linalg.norm(X, "fro") ** 2)

    num = y_norm_sq * xt_x_fro_sq - xt_y_norm_sq * x_fro_sq
    den = n * xt_x_fro_sq - x_fro_sq**2
    sigma_sq = num / den
    if sigma_sq < 0:
        print("Warning: Estimated sigma^2 is negative, setting to 1e-6")
        sigma_sq = 1e-6
    return float(np.sqrt(sigma_sq))


def compute_moments_fast_scaled(
    X: np.ndarray,
    y: np.ndarray,
    max_k: int,
    oracle_sigma: float | None = None,
) -> dict[int, float]:
    """Compute centered moments up to `max_k` using the scaled recursion."""
    sigma = estimate_sigma(X, y) if oracle_sigma is None else float(oracle_sigma)
    print(f"Estimated Noise Variance: sigma^2 = {sigma**2:.6f}")

    H = X.T @ X
    scale = float(np.max(np.diag(H)))

    # original code sets centered m1 = 0 by construction
    moments: dict[int, float] = {1: 0.0}

    # Precompute scaled A_k terms.
    H_scaled = H / scale
    A_scaled = {k: float(np.sum(H_scaled**k)) for k in range(2, max_k + 1)}

    for k in range(2, max_k + 1):
        try:
            F_k = float(F_fast_scaled(X, y, sigma, k, scale))
        except Exception as e:
            print(f"Warning: F_fast_scaled failed, using fallback. Error: {e}")
            # fallback is unscaled; convert to scaled quantity in the same way
            F_k = float(F_fallback(X, y, k) / (scale**k))

        correction = 0.0
        for t in range(2, k + 1):
            for d in compositions_cached(k, t):
                prod = 1.0
                for dj in d:
                    prod *= moments[dj]
                correction += prod * tensor_sum_fast_scaled(H, d, scale)

        moments[k] = (F_k - correction) / A_scaled[k]

    return moments


def ebmom(
    X: np.ndarray,
    y: np.ndarray,
    max_k: int,
    oracle_sigma: float | None = None,
) -> tuple[float, dict[int, float]]:
    """Estimate mean + centered moments (the primary public API)."""
    mean_hat = float(m1_hat_basic_fast(X, y))
    y_centered = y - mean_hat * np.ones_like(y)
    centered = compute_moments_fast_scaled(X, y_centered, max_k, oracle_sigma=oracle_sigma)
    return mean_hat, centered


# -----------------------------------------------------------------------------
# Experiment driver
# -----------------------------------------------------------------------------


def _sample_beta(p: int, distribution: str) -> np.ndarray:
    """Sample beta according to a named prior distribution."""
    if distribution == "gaussian":
        return np.random.normal(loc=0.0, scale=1.0, size=(p, 1))
    if distribution == "bernoulli":
        return np.random.choice([-1, 1], size=(p, 1))
    if distribution == "uniform":
        return np.random.uniform(low=-1.0, high=1.0, size=(p, 1))
    if distribution == "bimodal":
        mix = np.random.choice([0, 1], size=(p, 1))
        return mix * np.random.normal(loc=1.5, scale=0.5, size=(p, 1)) + (1 - mix) * np.random.normal(
            loc=-1.5, scale=0.5, size=(p, 1)
        )
    raise ValueError(f"Unknown distribution: {distribution}")


def _sample_correlated_design(n: int, p: int, rho: float) -> np.ndarray:
    """Generate the block-correlated design used in the original script."""
    half = p // 2
    x1 = np.random.normal(size=(n, half)) / np.sqrt(p)
    xprime = np.random.normal(size=(n, half)) / np.sqrt(p)
    x2 = x1 * rho + xprime * np.sqrt(1.0 - rho**2)
    return np.hstack((x1, x2))


def run_experiment_fast(
    n: int,
    p: int,
    k: int,
    sigma: float,
    rho: float,
    T: int,
    distribution: str,
    oracle_sigma: float | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Run T trials; returns a DataFrame of estimated moments."""
    np.random.seed(seed)
    rows: list[dict[str, float]] = []

    for _ in tqdm(range(T), desc="Running trials"):
        X = _sample_correlated_design(n, p, rho)
        beta = _sample_beta(p, distribution)
        eps = np.random.normal(loc=0.0, scale=sigma, size=(n, 1))
        y = X @ beta + eps

        t0 = time.time()
        mean_hat, centered = ebmom(X, y, k, oracle_sigma=oracle_sigma)
        _ = time.time() - t0  # kept for easy debugging

        row = {"m1": float(mean_hat)}
        row.update({f"centered_m{j}": float(centered[j]) for j in range(1, k + 1)})
        rows.append(row)

    cols = ["m1"] + [f"centered_m{j}" for j in range(1, k + 1)]
    return pd.DataFrame(rows, columns=cols)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--n", type=int, default=2000, help="Number of samples")
    parser.add_argument("--p", type=int, default=2000, help="Number of features")
    parser.add_argument("--k", type=int, default=4, help="Moment order")
    parser.add_argument("--sigma", type=float, default=1.0, help="Std of noise")
    parser.add_argument("--rho", type=float, default=0.0, help="Block correlation in design")
    parser.add_argument("--T", type=int, default=100, help="Number of trials")
    parser.add_argument("--distribution", type=str, default="gaussian", help="prior distribution")
    parser.add_argument("--oracle_sigma", type=float, default=None, help="Oracle sigma (optional)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    args = parser.parse_args()

    os.makedirs(SAVE_DIR, exist_ok=True)

    print(
        f"Running m_{args.k} estimation for {args.distribution} with "
        f"n={args.n}, p={args.p}, sigma={args.sigma}, rho={args.rho}"
    )
    df = run_experiment_fast(
        n=args.n,
        p=args.p,
        k=args.k,
        sigma=args.sigma,
        rho=args.rho,
        T=args.T,
        distribution=args.distribution,
        oracle_sigma=args.oracle_sigma,
        seed=args.seed,
    )

    print(f"m1: mean={df['m1'].mean():.4f}, std={df['m1'].std():.4f}")
    for j in range(2, args.k + 1):
        print(
            f"centered_m{j}: mean={df[f'centered_m{j}'].mean():.4f}, "
            f"std={df[f'centered_m{j}'].std():.4f}"
        )

    print("summary statistics:")
    print(df.describe())

    save_path = os.path.join(
        SAVE_DIR,
        f"{args.distribution}_moments{args.k}_n{args.n}_p{args.p}_sigma{args.sigma}_rho{args.rho}_T{args.T}.csv",
    )
    df.to_csv(save_path, index=False)
    print(f"Results saved to {save_path}")


if __name__ == "__main__":
    main()
