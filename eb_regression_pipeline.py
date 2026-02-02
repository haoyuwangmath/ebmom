import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge, Lasso
from sklearn.linear_model import RidgeCV, LassoCV

from tqdm import tqdm

import mom_pipeline_revised
import moment_to_distribution
import bayesian_amp_updated


def eb_regression(X, y, order=4, M=3, method='dmm', oracle_sigma=None, beta_true=None, damping=0.0):
    interval = [-M, M]
    # estimated_moments = mom_pipeline_revised.compute_moments_fast_scaled(X, y, order)
    estimated_mean, estimated_center_moments = mom_pipeline_revised.ebmom(X, y, order, oracle_sigma=oracle_sigma)

    if method == 'dmm':
        # estimated_moments = np.array(list(estimated_moments.values())).reshape(-1, 1)
        estimated_moments = np.array(list(estimated_center_moments.values())).reshape(-1, 1)
        dmm = moment_to_distribution.DMM(k=2, interval=interval)
        estimated_prior = dmm.estimate(estimated_moments)

        estimated_gmm = {
            "pi": estimated_prior.weights,
            "mu": estimated_mean + estimated_prior.centers,
            "sigma2": estimated_prior.sigma**2
        }

        print("Estimated GMM parameters (DMM):")
        print(f"  Weights: {estimated_gmm['pi']}")
        print(f"  Means: {estimated_gmm['mu']}")
        print(f"  Variances: {estimated_gmm['sigma2']}")

        eb_estimation = bayesian_amp_updated.bayesian_amp(
            X, y,
            prior_kind="gmm",
            prior_params=estimated_gmm,
            max_iter=200, tol=1e-7, damping=damping,
            verbose=False
        )

        estimated_beta = eb_estimation["x"]
        if beta_true is not None:
            mse = np.mean((estimated_beta - beta_true.flatten())**2)
            print(f"EB Regression (DMM) MSE: {mse}")

    elif method == 'spline':
        # estimated_moments = np.array(list(estimated_moments.values()))[:order]
        estimated_moments = np.array(list(estimated_center_moments.values()))[:order]
        projected_moments = moment_to_distribution.projection(estimated_moments, interval=interval)
        estimated_prior, _ = moment_to_distribution.spline_regularization(M=M, n=201, k=order, moments=projected_moments)
        
        if estimated_prior is None:
            return None

        estimated_discrete = {
            "atoms": estimated_mean + np.linspace(-M, M, 201),
            "weights": estimated_prior
        }

        eb_estimation = bayesian_amp_updated.bayesian_amp(
            X, y,
            prior_kind="discrete",
            prior_params=estimated_discrete,
            max_iter=200, tol=1e-7, damping=damping,
            verbose=False
        )
        estimated_beta = eb_estimation["x"]
        if beta_true is not None:
            mse = np.mean((estimated_beta - beta_true.flatten())**2)
            print(f"EB Regression (Spline) MSE: {mse}")


    elif method == 'binary':
        estimated_moments = np.array(list(estimated_center_moments.values()))[:3]
        estimated_rv = moment_to_distribution.estimate_from_moments(estimated_moments)
        estimated_discrete = {
            "atoms": estimated_mean + estimated_rv.atoms,
            "weights": estimated_rv.weights
        }
        eb_estimation = bayesian_amp_updated.bayesian_amp(
            X, y,
            prior_kind="discrete",
            prior_params=estimated_discrete,
            max_iter=200, tol=1e-7, damping=damping,
            verbose=False
        )
        estimated_beta = eb_estimation["x"]
        if beta_true is not None:
            mse = np.mean((estimated_beta - beta_true.flatten())**2)
            print(f"EB Regression (Binary) MSE: {mse}")


    return estimated_beta







# Ridge regression with optimal alpha via cross-validation
def tuned_ridge_regression(X, y):
    alphas = np.logspace(-4, 4, 50)
    ridge_cv = RidgeCV(alphas=alphas, store_cv_values=True, fit_intercept=False).fit(X, y)
    print(f"[Optimal alpha for Ridge: {ridge_cv.alpha_}]")
    return ridge_cv.coef_.flatten()

# Lasso regression with optimal alpha via cross-validation
def tuned_lasso_regression(X, y):
    alphas = np.logspace(-4, 4, 50)
    lasso_cv = LassoCV(alphas=alphas, cv=5, max_iter=10000, fit_intercept=False).fit(X, y)
    print(f"[Optimal alpha for Lasso: {lasso_cv.alpha_}]")
    return lasso_cv.coef_.flatten()




if __name__ == "__main__":
    np.random.seed(42)
    n = 1800
    p = 2000

    T = 30

    #----- Gaussian Prior -----#
    # results = []
    # for t in tqdm(range(T)):
    #     X = np.random.randn(n, p) / np.sqrt(p)
    #     beta = np.random.normal(loc=0, scale=np.sqrt(1), size=(p, 1))
    #     eps = np.random.normal(loc=0, scale=np.sqrt(1), size=(n, 1))
    #     y = X @ beta + eps

    #     print("\n")

    #     ridge_beta = tuned_ridge_regression(X, y)
    #     ridge_mse = np.mean((ridge_beta - beta.flatten())**2)
    #     print(f"Ridge Regression MSE: {ridge_mse}")


    #     lasso_beta = tuned_lasso_regression(X, y)
    #     lasso_mse = np.mean((lasso_beta - beta.flatten())**2)
    #     print(f"Lasso Regression MSE: {lasso_mse}")

    #     ols = LinearRegression().fit(X, y)
    #     ols_beta = ols.coef_.flatten()
    #     ols_mse = np.mean((ols_beta - beta.flatten())**2)
    #     print(f"OLS Regression MSE: {ols_mse}")

    #     # Oracle Bayes Regression
    #     true_prior = {
    #         "pi": np.array([0.9, 0.1]),
    #         "mu": np.array([0.0, 1.0]),
    #         "sigma2": np.array([1.0, 0.0])
    #     }
    #     oracle_bayes_estimation = bayesian_amp.bayesian_amp(
    #         X, y,
    #         prior_kind="gmm",
    #         prior_params=true_prior,
    #         max_iter=200, tol=1e-7, damping=0.1,
    #         verbose=False
    #     )
    #     oracle_estimated_beta = oracle_bayes_estimation["x"]
    #     oracle_mse = np.mean((oracle_estimated_beta - beta.flatten())**2)
    #     print(f"Oracle Bayes Regression MSE: {oracle_mse}")


    #     eb_dmm_beta = eb_regression(X, y, order=4, M=3, method='dmm')
    #     eb_spline_beta = eb_regression(X, y, order=4, M=3, method='spline')

    #     eb_dmm_mse = np.mean((eb_dmm_beta - beta.flatten())**2)
    #     eb_spline_mse = np.mean((eb_spline_beta - beta.flatten())**2)
        
    #     row = {
    #         "ridge_mse": ridge_mse,
    #         "lasso_mse": lasso_mse,
    #         "ols_mse": ols_mse,
    #         "oracle_bayes_mse": oracle_mse,
    #         "eb_dmm_mse": eb_dmm_mse,
    #         "eb_spline_mse": eb_spline_mse
    #     }
    #     results.append(row)

    # results_df = pd.DataFrame(results)
    # print("Average Results over {} trials:".format(T))
    # print(results_df.mean())

    # print("Descriptive Statistics:")
    # print(results_df.describe())



    #----- Sparse Prior, 3-atomic -----#
    # results = []
    # for t in tqdm(range(T)):
    #     X = np.random.randn(n, p) / np.sqrt(p)
    #     beta = np.random.choice([0.0, 2.0, -2.0], size=(p, 1), p=[0.98, 0.01, 0.01])
    #     eps = np.random.normal(loc=0, scale=np.sqrt(1), size=(n, 1))
    #     y = X @ beta + eps

    #     print("\n")

    #     ridge_beta = tuned_ridge_regression(X, y)
    #     ridge_mse = np.mean((ridge_beta - beta.flatten())**2)
    #     print(f"Ridge Regression MSE: {ridge_mse}")


    #     lasso_beta = tuned_lasso_regression(X, y)
    #     lasso_mse = np.mean((lasso_beta - beta.flatten())**2)
    #     print(f"Lasso Regression MSE: {lasso_mse}")

    #     ols = LinearRegression().fit(X, y)
    #     ols_beta = ols.coef_.flatten()
    #     ols_mse = np.mean((ols_beta - beta.flatten())**2)
    #     print(f"OLS Regression MSE: {ols_mse}")

    #     # Oracle Bayes Regression
    #     true_prior = {
    #         "atoms": np.array([0.0, 2.0, -1.0]),
    #         "weights": np.array([0.98, 0.01, 0.01])
    #     }
    #     oracle_bayes_estimation = bayesian_amp.bayesian_amp(
    #         X, y,
    #         prior_kind="discrete",
    #         prior_params=true_prior,
    #         max_iter=200, tol=1e-7, damping=0.1,
    #         verbose=False
    #     )
    #     oracle_estimated_beta = oracle_bayes_estimation["x"]
    #     oracle_mse = np.mean((oracle_estimated_beta - beta.flatten())**2)
    #     print(f"Oracle Bayes Regression MSE: {oracle_mse}")


    #     eb_dmm_beta = eb_regression(X, y, order=4, M=3, method='dmm')
    #     eb_spline_beta = eb_regression(X, y, order=4, M=3, method='spline')

    #     eb_dmm_mse = np.mean((eb_dmm_beta - beta.flatten())**2) if eb_dmm_beta is not None else np.nan
    #     eb_spline_mse = np.mean((eb_spline_beta - beta.flatten())**2) if eb_spline_beta is not None else np.nan

    #     row = {
    #         "ridge_mse": ridge_mse,
    #         "lasso_mse": lasso_mse,
    #         "ols_mse": ols_mse,
    #         "oracle_bayes_mse": oracle_mse,
    #         "eb_dmm_mse": eb_dmm_mse,
    #         "eb_spline_mse": eb_spline_mse
    #     }
    #     results.append(row)

    # results_df = pd.DataFrame(results)
    # print("Average Results over {} trials:".format(T))
    # print(results_df.mean())
    # print("Descriptive Statistics:")
    # print(results_df.describe())

    # print("\n\n")
    # print(results_df)




    # ----- Sparse Prior, binary -----#
    # results = []
    # for t in tqdm(range(T)):
    #     X = np.random.randn(n, p) / np.sqrt(p)
    #     beta = np.random.choice([0.0, 2.0], size=(p, 1), p=[0.95, 0.05])
    #     eps = np.random.normal(loc=0, scale=np.sqrt(1), size=(n, 1))
    #     y = X @ beta + eps

    #     print("\n")

    #     ridge_beta = tuned_ridge_regression(X, y)
    #     ridge_mse = np.mean((ridge_beta - beta.flatten())**2)
    #     print(f"Ridge Regression MSE: {ridge_mse}")


    #     lasso_beta = tuned_lasso_regression(X, y)
    #     lasso_mse = np.mean((lasso_beta - beta.flatten())**2)
    #     print(f"Lasso Regression MSE: {lasso_mse}")

    #     ols = LinearRegression().fit(X, y)
    #     ols_beta = ols.coef_.flatten()
    #     ols_mse = np.mean((ols_beta - beta.flatten())**2)
    #     print(f"OLS Regression MSE: {ols_mse}")

    #     # Oracle Bayes Regression
    #     true_prior = {
    #         "atoms": np.array([0.0, 2.0]),
    #         "weights": np.array([0.95, 0.05])
    #     }
    #     oracle_bayes_estimation = bayesian_amp.bayesian_amp(
    #         X, y,
    #         prior_kind="discrete",
    #         prior_params=true_prior,
    #         max_iter=200, tol=1e-7, damping=0.1,
    #         verbose=False
    #     )
    #     oracle_estimated_beta = oracle_bayes_estimation["x"]
    #     oracle_mse = np.mean((oracle_estimated_beta - beta.flatten())**2)
    #     print(f"Oracle Bayes Regression MSE: {oracle_mse}")


    #     eb_dmm_beta = eb_regression(X, y, order=4, M=3, method='dmm')
    #     eb_spline_beta = eb_regression(X, y, order=3, M=3, method='spline')
    #     eb_binary_beta = eb_regression(X, y, order=3, M=3, method='binary')

    #     eb_dmm_mse = np.mean((eb_dmm_beta - beta.flatten())**2) if eb_dmm_beta is not None else np.nan
    #     eb_spline_mse = np.mean((eb_spline_beta - beta.flatten())**2) if eb_spline_beta is not None else np.nan
    #     eb_binary_mse = np.mean((eb_binary_beta - beta.flatten())**2) if eb_binary_beta is not None else np.nan

    #     row = {
    #         "ridge_mse": ridge_mse,
    #         "lasso_mse": lasso_mse,
    #         "ols_mse": ols_mse,
    #         "oracle_bayes_mse": oracle_mse,
    #         "eb_dmm_mse": eb_dmm_mse,
    #         "eb_spline_mse": eb_spline_mse,
    #         "eb_binary_mse": eb_binary_mse
    #     }
    #     results.append(row)
        
    # results_df = pd.DataFrame(results)
    # print("Average Results over {} trials:".format(T))
    # print(results_df.mean())
    # print("Descriptive Statistics:")
    # print(results_df.describe())

    # # print("\n\n")
    # # print(results_df)
    


    # ----- spike and slab (gaussian) -----#
    def sample_spike_slab(shape,slab_mean, slab_sigma, slab_weight):
        slab_mask = np.random.binomial(1, slab_weight, size=shape)
        slab_values = np.random.normal(slab_mean, slab_sigma, size=shape)
        return slab_mask * slab_values

    slab_mean = 1.0
    slab_sigma = 1.0
    slab_weight = 0.1

    results = []
    for t in tqdm(range(T)):
        X = np.random.randn(n, p) / np.sqrt(p)
        beta = sample_spike_slab((p, 1), slab_mean, slab_sigma, slab_weight)
        eps = np.random.normal(loc=0, scale=np.sqrt(1), size=(n, 1))
        y = X @ beta + eps

        print("\n")

        ridge_beta = tuned_ridge_regression(X, y)
        ridge_mse = np.mean((ridge_beta - beta.flatten())**2)
        print(f"Ridge Regression MSE: {ridge_mse}")


        lasso_beta = tuned_lasso_regression(X, y)
        lasso_mse = np.mean((lasso_beta - beta.flatten())**2)
        print(f"Lasso Regression MSE: {lasso_mse}")

        ols = LinearRegression().fit(X, y)
        ols_beta = ols.coef_.flatten()
        ols_mse = np.mean((ols_beta - beta.flatten())**2)
        print(f"OLS Regression MSE: {ols_mse}")

        # Oracle Bayes Regression
        true_prior = {
            "pi": np.array([1-slab_weight, slab_weight]),
            "mu": np.array([0.0, slab_mean]),
            "sigma2": np.array([1e-8, slab_sigma**2])
        }
        oracle_bayes_estimation = bayesian_amp_updated.bayesian_amp(
            X, y,
            prior_kind="gmm",
            prior_params=true_prior,
            max_iter=200, tol=1e-7, damping=0.1,
            verbose=False
        )
        oracle_estimated_beta = oracle_bayes_estimation["x"]
        oracle_mse = np.mean((oracle_estimated_beta - beta.flatten())**2)
        print(f"Oracle Bayes Regression MSE: {oracle_mse}")


        eb_dmm_beta = eb_regression(X, y, order=4, M=3, method='dmm')
        eb_spline_beta = eb_regression(X, y, order=4, M=3, method='spline')

        eb_dmm_mse = np.mean((eb_dmm_beta - beta.flatten())**2)
        eb_spline_mse = np.mean((eb_spline_beta - beta.flatten())**2) if eb_spline_beta is not None else np.nan
        
        row = {
            "ridge_mse": ridge_mse,
            "lasso_mse": lasso_mse,
            "ols_mse": ols_mse,
            "oracle_bayes_mse": oracle_mse,
            "eb_dmm_mse": eb_dmm_mse,
            "eb_spline_mse": eb_spline_mse
        }
        results.append(row)

    results_df = pd.DataFrame(results)
    print("Average Results over {} trials:".format(T))
    print(results_df.mean())

    print("Descriptive Statistics:")
    print(results_df.describe())