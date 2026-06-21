"""
anchored_ci_gaussian.py

Algorithm 1 from Saeed et al., "Anchored Causal Inference in the Presence of
Measurement Error" for the additive Gaussian noise setting, using causaldag
for CI testing and the PC algorithm.

Measurement model:
    X_i = Z_i + eps_i,   eps_i ~ N(0, sigma_eps_i^2),  eps_i indep of Z_i

Noise variance identification via known-variance interventions:
    Under a hard intervention on node i with known variance sigma_int_i^2:
        Var(X_i^int) = sigma_int_i^2 + sigma_eps_i^2
    =>  sigma_eps_i^2 = Var(X_i^int) - sigma_int_i^2

Install:
    pip install numpy causaldag
"""

import numpy as np
from causaldag import partial_correlation_test, MemoizedCI_Tester, pcalg


# ─────────────────────────────────────────────────────────────────────────────
# Step 1: Estimate measurement noise variances from interventional data
# ─────────────────────────────────────────────────────────────────────────────

def estimate_noise_variances(
    interventional_data: dict[int, np.ndarray],
    intervention_variances: dict[int, float],
    d: int,
) -> np.ndarray:
    """
    Estimate sigma_eps_i^2 for each node i.

    For each intervened node i:
        sigma_eps_i^2 = Var(X_i^int) - sigma_int_i^2

    Parameters
    ----------
    interventional_data : dict mapping node index -> (n_i, d) array of
        samples collected under a hard intervention on that node.
    intervention_variances : dict mapping node index -> known intervention
        variance sigma_int_i^2.
    d : number of nodes.

    Returns
    -------
    noise_vars : (d,) array of estimated sigma_eps_i^2.
        Nodes without an intervention entry are set to 0.
    """
    noise_vars = np.zeros(d)
    for node, samples in interventional_data.items():
        obs_var = np.var(samples[:, node], ddof=1)
        est = obs_var - intervention_variances[node]
        noise_vars[node] = max(est, 0.0)   # clamp against numerical negatives
    return noise_vars


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: Recover latent covariance Sigma_Z from observed Sigma_X
# ─────────────────────────────────────────────────────────────────────────────

def correct_covariance(
    obs_samples: np.ndarray,
    noise_vars: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Subtract measurement noise from the diagonal of the observed covariance.

    Since X_i = Z_i + eps_i with eps_i independent across nodes:
        Cov(X_i, X_j) = Cov(Z_i, Z_j) + delta_ij * sigma_eps_i^2
    =>  Sigma_Z = Sigma_X - diag(noise_vars)

    If the result is not PSD (can happen in finite samples), shrink toward
    Sigma_X using the minimum alpha that restores PSD (eq. 7, Saeed et al.):
        Lambda = (1 - alpha) * Sigma_Z + alpha * Sigma_X

    Parameters
    ----------
    obs_samples : (n, d) observational samples of X.
    noise_vars  : (d,) estimated sigma_eps_i^2.

    Returns
    -------
    sigma_z : (d, d) corrected covariance of Z.
    sigma_x : (d, d) raw sample covariance of X.
    """
    sigma_x = np.cov(obs_samples, rowvar=False)
    sigma_z = sigma_x - np.diag(noise_vars)

    min_eig = np.linalg.eigvalsh(sigma_z).min()
    if min_eig < 0:
        sigma_z = _shrink_to_psd(sigma_z, sigma_x)

    return sigma_z, sigma_x


def _shrink_to_psd(
    sigma_z: np.ndarray,
    sigma_x: np.ndarray,
    tol: float = 1e-10,
) -> np.ndarray:
    """Binary-search for the smallest alpha that makes (1-alpha)*Sigma_Z + alpha*Sigma_X PSD."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        candidate = (1 - mid) * sigma_z + mid * sigma_x
        if np.linalg.eigvalsh(candidate).min() >= -tol:
            hi = mid
        else:
            lo = mid
    return (1 - hi) * sigma_z + hi * sigma_x


# ─────────────────────────────────────────────────────────────────────────────
# Step 3: Build sufficient statistic for causaldag
# ─────────────────────────────────────────────────────────────────────────────

def build_suffstat(sigma_z: np.ndarray, n: int) -> dict:
    """
    Convert Sigma_Z into the sufficient statistic dict expected by
    causaldag's partial_correlation_test: {'C': corr_matrix, 'n': n}.

    Parameters
    ----------
    sigma_z : (d, d) corrected latent covariance.
    n       : observational sample size.

    Returns
    -------
    suffstat dict with keys 'C' (correlation matrix) and 'n'.
    """
    std = np.sqrt(np.diag(sigma_z))
    std = np.where(std < 1e-10, 1.0, std)        # guard zero-variance nodes
    corr_z = sigma_z / np.outer(std, std)
    corr_z = np.clip(corr_z, -1.0, 1.0)
    np.fill_diagonal(corr_z, 1.0)
    return {'C': corr_z, 'n': n}


# ─────────────────────────────────────────────────────────────────────────────
# Top-level: Algorithm 1 for additive Gaussian noise
# ─────────────────────────────────────────────────────────────────────────────

def anchored_causal_inference_gaussian(
    obs_samples: np.ndarray,
    interventional_data: dict[int, np.ndarray],
    intervention_variances: dict[int, float],
    alpha: float = 0.05,
    verbose: bool = False,
) -> dict:
    """
    Algorithm 1 from Saeed et al. for the additive Gaussian noise setting.

    Steps
    -----
    1. Estimate sigma_eps_i^2 from interventional data.
    2. Correct Sigma_X -> Sigma_Z by subtracting noise from diagonal.
    3. Build sufficient statistic from Sigma_Z.
    4. Run partial_correlation_test (Fisher z) for CI testing.        [causaldag]
    5. Run PC algorithm on CI relations to recover CPDAG of Z.        [causaldag]

    Parameters
    ----------
    obs_samples : (n_obs, d) observational samples of X.
    interventional_data : dict {node_i: (n_i, d) interventional samples}.
        Each entry should come from a hard intervention on node_i
        (incoming edges severed), so X_i^int ~ N(mu_int, sigma_int^2 + sigma_eps_i^2).
    intervention_variances : dict {node_i: sigma_int_i^2}.
        Known variance of the intervention distribution on each node.
    alpha : significance level for CI tests.
    verbose : print progress if True.

    Returns
    -------
    dict with keys:
        'noise_vars' : (d,) estimated measurement noise variances
        'sigma_z'    : (d, d) corrected latent covariance
        'sigma_x'    : (d, d) raw observed covariance
        'cpdag'      : causaldag PDAG object representing the estimated CPDAG of Z
    """
    n_obs, d = obs_samples.shape
    nodes = set(range(d))

    # Step 1
    if verbose:
        print("Step 1: Estimating measurement noise variances...")
    noise_vars = estimate_noise_variances(interventional_data, intervention_variances, d)
    if verbose:
        print(f"  sigma_eps^2 = {np.round(noise_vars, 4)}")

    # Step 2
    if verbose:
        print("Step 2: Correcting observed covariance...")
    sigma_z, sigma_x = correct_covariance(obs_samples, noise_vars)
    if verbose:
        min_eig = np.linalg.eigvalsh(sigma_z).min()
        print(f"  min eigenvalue of Sigma_Z = {min_eig:.6f}")

    # Step 3
    suffstat = build_suffstat(sigma_z, n_obs)

    # Steps 4-5: CI testing + PC algorithm via causaldag
    if verbose:
        print("Steps 4-5: Running PC algorithm (causaldag)...")
    ci_tester = MemoizedCI_Tester(partial_correlation_test, suffstat, alpha=alpha)
    cpdag = pcalg(nodes, ci_tester)
    if verbose:
        print(f"  Estimated CPDAG: {cpdag}")

    return {
        'noise_vars': noise_vars,
        'sigma_z':    sigma_z,
        'sigma_x':    sigma_x,
        'cpdag':      cpdag,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    d       = 4
    n_obs   = 2000
    n_int   = 500

    # True DAG: Z0->Z1, Z0->Z2, Z1->Z3, Z2->Z3  (diamond)
    B = np.zeros((d, d))
    B[0, 1] = 0.8
    B[0, 2] = 0.6
    B[1, 3] = 0.7
    B[2, 3] = 0.5

    def sample_z(n, B, rng):
        """Sample from linear Gaussian SCM assuming topological order 0..d-1."""
        Z = np.zeros((n, d))
        for i in range(d):
            Z[:, i] = Z @ B[:, i] + rng.normal(size=n)
        return Z

    true_noise_vars  = np.array([0.3, 0.2, 0.4, 0.1])
    sigma_int_sq     = {i: 1.0 for i in range(d)}   # intervention variance

    # Observational data: X = Z + eps
    X_obs = sample_z(n_obs, B, rng) + rng.normal(
        scale=np.sqrt(true_noise_vars), size=(n_obs, d)
    )

    # Interventional data: hard intervention on each node in turn
    int_data = {}
    for target in range(d):
        B_int = B.copy()
        B_int[:, target] = 0.0                          # sever incoming edges
        Z_int = sample_z(n_int, B_int, rng)
        Z_int[:, target] = rng.normal(                  # replace with intervention
            scale=np.sqrt(sigma_int_sq[target]), size=n_int
        )
        int_data[target] = Z_int + rng.normal(
            scale=np.sqrt(true_noise_vars), size=(n_int, d)
        )

    result = anchored_causal_inference_gaussian(
        X_obs, int_data, sigma_int_sq, alpha=0.01, verbose=True
    )

    print("\nTrue  noise vars:", true_noise_vars)
    print("Est.  noise vars:", np.round(result['noise_vars'], 4))
    print("\nTrue edges: (0->1), (0->2), (1->3), (2->3)")
    print("Estimated CPDAG:", result['cpdag'])