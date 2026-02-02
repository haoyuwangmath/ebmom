import numpy as np

def ridge_closed_form(X, y, lam):
    p = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(p), X.T @ y)

def alpha_from_lambda_delta(lam, delta):
    """
    Solve for alpha in (0,1) from the fixed-point relation:
        lam = (1-alpha)(1-alpha*delta)/alpha
    => delta*alpha^2 - (1+delta+lam)*alpha + 1 = 0
    Choose the root in (0,1).
    """
    a = delta
    b = -(1.0 + delta + lam)
    c = 1.0
    disc = b*b - 4*a*c
    if disc < 0:
        raise ValueError("No real alpha; check lam, delta.")
    sqrt_disc = np.sqrt(disc)
    r1 = (-b + sqrt_disc) / (2*a)
    r2 = (-b - sqrt_disc) / (2*a)
    # pick alpha in (0,1)
    for r in (r1, r2):
        if 0.0 < r < 1.0:
            return float(r)
    raise ValueError(f"Could not find alpha in (0,1). Roots: {r1}, {r2}")

def amp_gaussian_prior(X, y, tau2, sigma2=None, max_iter=1000, tol=1e-10, damping=0.0, verbose=False):
    """
    Gaussian-prior AMP with a clean rule:

    - If sigma2 is None (unknown): use plug-in v_t = ||z^t||^2/n and alpha_t = tau2/(tau2+v_t)
    - If sigma2 is given (known): target ridge with lambda=sigma2/tau2, compute constant alpha from (lambda, delta),
      and run linear AMP with that fixed alpha. This should converge to ridge much more reliably than forcing SE v_t.

    Assumes AMP scaling: X_ij ~ N(0, 1/n).
    """
    n, p = X.shape
    delta = p / n

    beta = np.zeros(p)
    z = y.copy()

    if sigma2 is not None:
        lam = sigma2 / tau2
        alpha = alpha_from_lambda_delta(lam, delta)
        b = alpha * delta  # constant Onsager
    else:
        alpha = None
        b = None

    for t in range(max_iter):
        if sigma2 is None:
            v = float(z @ z) / n
            alpha_t = tau2 / (tau2 + v)
            b_t = alpha_t * delta
        else:
            alpha_t = alpha
            b_t = b

        r = beta + X.T @ z
        beta_new = alpha_t * r
        z_new = y - X @ beta_new + b_t * z

        if damping > 0.0:
            beta_new = (1 - damping) * beta_new + damping * beta
            z_new = (1 - damping) * z_new + damping * z

        db = np.linalg.norm(beta_new - beta)
        if verbose and (t % 10 == 0 or t == max_iter - 1):
            msg = f"t={t:4d} alpha={alpha_t:.6g} b={b_t:.6g} ||Δβ||={db:.3e}"
            if sigma2 is None:
                msg += f" v={float(z_new @ z_new)/n:.6g}"
            print(msg)

        beta, z = beta_new, z_new
        if db < tol * (1.0 + np.linalg.norm(beta)):
            break

    return beta

def demo(seed=42, n=6000, p=3000, tau2=1.0, sigma2=0.5):
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0/np.sqrt(p), size=(n, p))  # AMP scaling
    beta0 = rng.normal(0.0, np.sqrt(tau2), size=p)
    y = X @ beta0 + rng.normal(0.0, np.sqrt(sigma2), size=n)

    lam = sigma2 / tau2
    beta_ridge = ridge_closed_form(X, y, lam)

    beta_amp_plugin = amp_gaussian_prior(X, y, tau2, sigma2=None)
    beta_amp_oracle = amp_gaussian_prior(X, y, tau2, sigma2=sigma2)

    def rel(a, b):
        return np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12)

    print(f"n={n}, p={p}, delta={p/n:.3f}, lambda={lam:.6g}")
    print(f"AMP(plugin) vs ridge: {rel(beta_amp_plugin, beta_ridge):.3e}")
    print(f"AMP(oracle) vs ridge: {rel(beta_amp_oracle, beta_ridge):.3e}")

if __name__ == "__main__":
    demo()
