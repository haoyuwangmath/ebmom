import numpy as np
from typing import Dict, Tuple, Optional, Callable
from tqdm import tqdm


def _clip_pos(x, lo=0.0, hi=1e12):
    return np.clip(x, lo, hi)


# -------------------------
# Prior validation
# -------------------------

def _validate_gmm_params(params: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not {"pi", "mu", "sigma2"} <= set(params):
        raise ValueError("GMM prior_params must contain keys {'pi','mu','sigma2'}")
    pi = np.asarray(params["pi"], float).ravel()
    mu = np.asarray(params["mu"], float).ravel()
    sigma2 = np.asarray(params["sigma2"], float).ravel()
    if not (pi.ndim == mu.ndim == sigma2.ndim == 1):
        raise ValueError("pi, mu, sigma2 must be 1-D arrays")
    K = pi.size
    if mu.size != K or sigma2.size != K:
        raise ValueError("pi, mu, sigma2 must have equal length")
    s = float(np.sum(pi))
    if s <= 0:
        raise ValueError("Sum of mixture weights must be positive")
    pi = pi / s
    sigma2 = _clip_pos(sigma2)
    return pi, mu, sigma2


def _validate_discrete_params(params: Dict) -> Tuple[np.ndarray, np.ndarray]:
    if not {"atoms", "weights"} <= set(params):
        raise ValueError("Discrete prior_params must contain {'atoms','weights'}")
    atoms = np.asarray(params["atoms"], float).ravel()
    weights = np.asarray(params["weights"], float).ravel()
    if atoms.ndim != 1 or weights.ndim != 1 or atoms.size != weights.size:
        raise ValueError("atoms and weights must be 1-D arrays of equal length")
    s = float(np.sum(weights))
    if s <= 0:
        raise ValueError("Sum of weights must be positive")
    weights = weights / s
    return atoms, weights


# -------------------------
# Denoisers
# Return: (xhat, avg_div, avg_var)
#   avg_div = mean(d xhat_i / d r_i) = mean(Var[X|r] / v)
#   avg_var = mean(Var[X|r])
# -------------------------

def denoiser_gmm(r: np.ndarray, v: float, params: Dict) -> Tuple[np.ndarray, float, float]:
    """
    Prior: X ~ sum_j pi_j N(mu_j, sigma2_j)
    Channel: R = X + sqrt(v) Z

    Returns:
      xhat    = E[X|R=r]
      avg_div = mean(Var[X|r]/v)
      avg_var = mean(Var[X|r])
    """
    r = np.asarray(r, float)
    pi, mu, sigma2 = _validate_gmm_params(params)

    v = float(max(v, 1e-300))
    s_j = sigma2 + v                      # (K,)
    inv_sj = 1.0 / s_j
    diff = r[:, None] - mu[None, :]       # (n, K)

    # responsibilities gamma_ij ∝ pi_j N(r_i | mu_j, s_j)
    log_resp = np.log(pi)[None, :] - 0.5*np.log(s_j)[None, :] - 0.5*(diff**2)*inv_sj[None, :]
    mmax = np.max(log_resp, axis=1, keepdims=True)
    W = np.exp(log_resp - mmax)
    Z = np.sum(W, axis=1, keepdims=True) + 1e-300
    gamma = W / Z

    # component posterior parameters
    v_j = (sigma2 * v) * inv_sj           # (K,)
    m_j = (sigma2[None, :]*r[:, None] + v*mu[None, :]) * inv_sj[None, :]  # (n, K)

    xhat = np.sum(gamma * m_j, axis=1)
    Ex2  = np.sum(gamma * (v_j[None, :] + m_j**2), axis=1)
    var_post = np.maximum(Ex2 - xhat**2, 0.0)

    avg_var = float(np.mean(var_post))
    avg_div = float(np.mean(var_post / v))
    return xhat, avg_div, avg_var


def denoiser_discrete(r: np.ndarray, v: float, params: Dict) -> Tuple[np.ndarray, float, float]:
    """
    Prior: P(X=a_j)=pi_j
    Channel: R = X + sqrt(v) Z

    Returns:
      xhat, avg_div=mean(Var[X|r]/v), avg_var=mean(Var[X|r])
    """
    r = np.asarray(r, float)
    atoms, weights = _validate_discrete_params(params)

    v = float(max(v, 1e-300))
    diff = (r[:, None] - atoms[None, :]) / np.sqrt(v)     # (n, K)

    logw = -0.5 * diff**2 + np.log(weights)[None, :]
    mmax = np.max(logw, axis=1, keepdims=True)
    W = np.exp(logw - mmax)
    Z = np.sum(W, axis=1, keepdims=True) + 1e-300
    gamma = W / Z

    xhat = (gamma @ atoms).ravel()
    Ex2 = (gamma @ (atoms**2)).ravel()
    var_post = np.maximum(Ex2 - xhat**2, 0.0)

    avg_var = float(np.mean(var_post))
    avg_div = float(np.mean(var_post / v))
    return xhat, avg_div, avg_var


# -------------------------
# AMP
# -------------------------

def bayesian_amp(
    A: np.ndarray,
    y: np.ndarray,
    prior_kind: str,
    prior_params: Dict,
    *,
    sigma2: Optional[float] = None,   # oracle noise variance (optional)
    max_iter: int = 500,
    tol: float = 1e-8,
    damping: float = 0.0,
    x_init: Optional[np.ndarray] = None,
    verbose: bool = False,
) -> Dict:
    """
    Bayes-AMP for linear model y = A x0 + w, with A in R^{m x n}.

    Reference-consistent recursion:
        r^t     = x^t + A^T z^t
        x^{t+1} = eta(r^t; v_t)                      (componentwise posterior mean)
        b_t     = (n/m) * <eta'(r^t)> = (n/m) * avg_div
        z^{t+1} = y - A x^{t+1} + b_t z^t

    Effective scalar-channel variance v_t:
      - if sigma2 is None: plug-in v_t = ||z^t||^2 / m
      - if sigma2 is given (oracle): use
            v_{t+1} = sigma2 + (1/delta) * avg_var_t
        where avg_var_t = mean(Var[X|r^t]) and delta = n/m.

    Gaussian prior is covered as a special case of GMM with K=1.
    """
    A = np.asarray(A, float)
    y = np.asarray(y, float).ravel()
    m, n = A.shape
    if y.size != m:
        raise ValueError("y must have length m = A.shape[0]")

    pk = prior_kind.lower()
    prior_params = dict(prior_params)

    if pk == "gmm":
        pi, mu, s2 = _validate_gmm_params(prior_params)
        prior_params.update({"pi": pi, "mu": mu, "sigma2": s2})
        denoiser: Callable = denoiser_gmm
    elif pk == "discrete":
        atoms, weights = _validate_discrete_params(prior_params)
        prior_params.update({"atoms": atoms, "weights": weights})
        denoiser = denoiser_discrete
    else:
        raise ValueError("prior_kind must be 'gmm' or 'discrete'.")

    delta = n / m  # IMPORTANT

    # init
    x = np.zeros(n) if x_init is None else np.asarray(x_init, float).copy()
    z = y - A @ x

    # init v
    v = float(z @ z) / m

    hist = {
        "v": [], "avg_div": [], "avg_var": [], "b": [],
        "res_norm": [], "rel_change": [],
    }

    for t in range(max_iter):
        # compute pseudo data
        r = x + A.T @ z

        # denoise with current v
        x_new, avg_div, avg_var = denoiser(r, v, prior_params)

        # AMP residual update
        b = delta * float(avg_div)
        z_new = y - A @ x_new + b * z

        # damping (after computing new iterates)
        if damping > 0.0:
            x_new = (1 - damping) * x_new + damping * x
            z_new = (1 - damping) * z_new + damping * z

        # update v
        if sigma2 is None:
            v_new = float(z_new @ z_new) / m
        else:
            # oracle sigma2 update using Bayes identity: MSE = E Var[X|r]
            v_new = float(sigma2) + (1.0 / delta) * float(avg_var)
            v_new = float(max(v_new, 1e-300))

        # diagnostics
        rel = float(np.linalg.norm(x_new - x) / (np.linalg.norm(x) + 1e-12))
        hist["v"].append(float(v))
        hist["avg_div"].append(float(avg_div))
        hist["avg_var"].append(float(avg_var))
        hist["b"].append(float(b))
        hist["res_norm"].append(float(np.linalg.norm(z_new)))
        hist["rel_change"].append(rel)

        if verbose and (t % 10 == 0 or t == max_iter - 1):
            print(f"iter {t:4d} | v={v:.4g} b={b:.4g} res={hist['res_norm'][-1]:.4g} relΔx={rel:.2e}")

        x, z, v = x_new, z_new, v_new

        if rel < tol:
            break

    return {"x": x, "history": hist, "prior_params": prior_params}


# -------------------------
# Ridge helper (for Gaussian=K=1 GMM sanity check)
# -------------------------

def ridge_closed_form(A: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    A = np.asarray(A, float)
    y = np.asarray(y, float).ravel()
    n = A.shape[1]
    return np.linalg.solve(A.T @ A + lam * np.eye(n), A.T @ y)


if __name__ == "__main__":
    # Simple demo comparing Bayes-AMP with Gaussian prior to ridge regression



    rng = np.random.default_rng(42)
    m, n = 5000, 2000
    sigma2 = 1.0
    tau2 = 4.0

    A = rng.normal(0.0, 1.0/np.sqrt(m), size=(m, n))   # AMP scaling
    x0 = rng.normal(0.0, np.sqrt(tau2), size=n)
    y = A @ x0 + rng.normal(0.0, np.sqrt(sigma2), size=m)

    # Gaussian prior as GMM with K=1
    prior_params = {"pi": np.array([1.0]), "mu": np.array([0.0]), "sigma2": np.array([tau2])}

    out = bayesian_amp(A, y, "gmm", prior_params, sigma2=None, verbose=False)
    x_amp = out["x"]

    x_ridge = ridge_closed_form(A, y, sigma2/tau2)

    print("relative difference:", np.linalg.norm(x_amp - x_ridge) / (np.linalg.norm(x_ridge) + 1e-12))

    T = 50 # number of trials
    rel_diffs = []
    for _ in tqdm(range(T), desc="Ridge vs Bayes-AMP tests"):
        A = rng.normal(0.0, 1.0/np.sqrt(m), size=(m, n))   # AMP scaling
        x0 = rng.normal(0.0, np.sqrt(tau2), size=n)
        y = A @ x0 + rng.normal(0.0, np.sqrt(sigma2), size=m)

        out = bayesian_amp(A, y, "gmm", prior_params, sigma2=None, verbose=False)
        x_amp = out["x"]

        x_ridge = ridge_closed_form(A, y, sigma2/tau2)

        rel_diff = np.linalg.norm(x_amp - x_ridge) / (np.linalg.norm(x_ridge) + 1e-12)
        rel_diffs.append(rel_diff)
    print(f"Average relative difference over {T} trials: {np.mean(rel_diffs):.6f} ± {np.std(rel_diffs):.6f}")
