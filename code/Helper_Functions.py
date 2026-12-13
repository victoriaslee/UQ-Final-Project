"""Functions shared by Base_Surrogate, Train_Surrogate and Surrogate_Sensitivity.

Import them in a notebook with, for example:
    from Helper_Functions import load_data, year_sample, make_kernels, fit_and_score

Contents
- load_data:               load electricity_merged.parquet and build the GP inputs and target
- year_sample:             plain random sample of one year's rows (Base_Surrogate)
- stratified_year_sample:  sample of one year's rows, stratified by building type and month (Train_Surrogate)
- lml_and_grad, kernel_kind, tune_kernel:  memory-light kernel tuning (replaces scikit-learn's optimizer)
- make_kernels:            the three candidate kernels
- gp_scores:               RMSE, R2, 95% coverage and interval width of a prediction
- fit_and_score:           tune a kernel, fit the GP and score it on test rows
"""
import time
import numpy as np
import pandas as pd
import scipy.optimize
from scipy.linalg import cholesky, cho_solve, lapack
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, Matern, WhiteKernel
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_data(path="../data/processed/electricity_merged.parquet"):
    """Load the merged electricity data and build the GP inputs and target.

    Returns df, weather_inputs, time_inputs, type_inputs, profile_inputs, features.
    """
    data = pd.read_parquet(path)
    df = data[(data["meter_reading"] > 0) & (data["sqm"] > 0)].copy()
    del data

    # remove meter glitches: readings below 5% or above 20x the building's median (about 2.7% of rows)
    # Heo & Zavala cited most kaggle users of the data also pre-processed and removed certain meter readings
    ratio = df["meter_reading"] / df.groupby("building_id", observed=True)["meter_reading"].transform("median")
    df = df[ratio.between(0.05, 20)]

    # develop inputs
    df["dew_gap"] = df["airTemperature"] - df["dewTemperature"]
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["weekend"] = (df["weekday"] >= 5).astype(int)

    # building type: 4 largest types + "Other" (about 81% of rows are in the top 4), one-hot, rest are grouped as others.
    # based on primary usage space, which is slightly different than the categories the original Kaggle competition used (which were
    # array(['other', 'Food sales and service', 'Healthcare', 'Utility']

    #change: need to have residential as well, also confirm why primaryspace is the deliminator
    #need to get the unique values of all primaryspaeusage
    top_types = df["primaryspaceusage"].value_counts().index[:4]
    df["usage"] = df["primaryspaceusage"].astype(str).where(df["primaryspaceusage"].isin(top_types), "Other")
    usage_cols = pd.get_dummies(df["usage"], prefix="is", dtype=int)
    df = pd.concat([df, usage_cols], axis=1)

    weather_inputs = ["airTemperature", "dew_gap", "windSpeed", "windDirection"]
    time_inputs = ["hour_sin", "hour_cos", "weekend"]
    type_inputs = list(usage_cols.columns)
    # building profile (made in Data_Prep from 2016 only): this building's typical relative load at this hour, weekday or weekend
    #each building's typical deviation at this hour, on a weekday or weekend. In other words, "this office normally runs +0.4 at 2 PM on weekdays." It gives the GP the building's own daily shape.
    #Note: need to incude both base and profile in the features, because the base is used to compute the target variable y. The profile is used as an input feature to help the GP model learn the building's typical load pattern deviation from the baseline.
    profile_inputs = ["profile"]
    features = weather_inputs + time_inputs + type_inputs + profile_inputs

    # output training or test mesurement with some modifications: log(electricity per m2), relative to each building's 2016 average or base (2016 only = no test leakage)
    # rows missing any input are dropped, including the few building/hours with no 2016 profile
    df["y"] = np.log(df["meter_reading"] / df["sqm"])
    base = df[df["timestamp"].dt.year == 2016].groupby("building_id", observed=True)["y"].mean().rename("base")
    df = df.join(base, on="building_id").dropna(subset=features + ["y", "base"])
    df["y"] = df["y"] - df["base"]
    return df, weather_inputs, time_inputs, type_inputs, profile_inputs, features


def year_sample(frame, year, n, seed):
    """Plain random sample of n rows from one year (no stratification: this is the base model)."""
    return frame[frame["timestamp"].dt.year == year].sample(n, random_state=seed)


def stratified_year_sample(frame, year, n, seed, strata_cols=("usage", "month")):
    """Sample n rows from one year, stratified by usage and month."""
    cols = list(strata_cols)
    pool = frame.loc[frame["timestamp"].dt.year == year, cols]
    # one integer label per usage/month combination, computed for all rows at once (a row-by-row text label
    # like "Office|7" took minutes on a full year). Labels are numbered in the order of those text labels,
    # so the rows sampled are the same as with the text version.
    groups = pool.groupby(cols, sort=True, dropna=False, observed=True)
    group_id = groups.ngroup().to_numpy()
    text = np.array(["|".join(map(str, k)) for k in groups.size().index])
    label = np.argsort(np.argsort(text))[group_id]
    keep = np.bincount(label)[label] >= 2                       # drop combinations with a single row
    if keep.sum() < n:
        raise ValueError(f"only {keep.sum()} stratified rows available for {year}, need {n}")
    idx, _ = train_test_split(pool.index[keep], train_size=n, stratify=label[keep], random_state=seed)
    return frame.loc[idx]


# ---------------------------------------------------------------------------
# Memory-light kernel tuning
# ---------------------------------------------------------------------------
def lml_and_grad(theta, X, y, kind, jitter=1e-10):
    # LML and gradient of c * k(r) + noise, kind = "rbf" or "matern52"; theta = log([c, length scale(s), noise])
    # one length scale per input (ARD) or a single shared one; the gradient is built one setting at a time
    c, ls, noise = np.exp(theta[0]), np.exp(theta[1:-1]), np.exp(theta[-1])
    n, d = X.shape
    ard = ls.size > 1
    Z = X / ls
    r2 = np.zeros((n, n))
    for j in range(d):                                                    # squared scaled distances, one input at a time
        r2 += (Z[:, j][:, None] - Z[:, j][None, :]) ** 2
    if kind == "rbf":
        K = c * np.exp(-0.5 * r2)
        F = K.copy()                                                      # dK/dlog(l_d) = F * scaled diff_d^2
    else:
        r = np.sqrt(r2)
        e = np.exp(-np.sqrt(5) * r)
        K = c * (1 + np.sqrt(5) * r + 5 / 3 * r2) * e
        F = c * 5 / 3 * (1 + np.sqrt(5) * r) * e
        del r, e
    dK_c = K.copy()                                                       # dK/dlog(c) = c * k(r)
    K[np.diag_indices(n)] += noise + jitter
    try:
        L = cholesky(K, lower=True, overwrite_a=True, check_finite=False) # K is overwritten by L
    except np.linalg.LinAlgError:
        return -np.inf, np.zeros_like(theta)
    alpha = cho_solve((L, True), y, check_finite=False)
    lml = -0.5 * y @ alpha - np.log(np.diag(L)).sum() - 0.5 * n * np.log(2 * np.pi)

    W, info = lapack.dpotri(L, lower=1, overwrite_c=1)                    # K^-1 from L, in place (lower triangle)
    del L
    W = np.tril(W)
    W += np.tril(W, -1).T                                                 # full symmetric K^-1
    np.subtract(np.outer(alpha, alpha), W, out=W)                         # W = alpha alpha^T - K^-1

    grad = np.empty_like(theta)
    grad[0] = 0.5 * np.einsum("ij,ij->", W, dK_c)
    del dK_c
    WF = W * F
    del F
    if ard:
        for j in range(d):                                                # one n x n matrix per length scale
            grad[1 + j] = 0.5 * np.einsum("ij,ij->", WF, (Z[:, j][:, None] - Z[:, j][None, :]) ** 2)
    else:
        grad[1] = 0.5 * np.einsum("ij,ij->", WF, r2)                      # shared length scale
    grad[-1] = 0.5 * noise * np.trace(W)                                  # dK/dlog(noise) = noise * I
    return lml, grad


def kernel_kind(kernel):
    # "rbf" / "matern52" for ConstantKernel * (RBF or Matern nu=2.5) + WhiteKernel, else None
    try:
        base = kernel.k1.k2
        if isinstance(kernel.k2, WhiteKernel) and isinstance(kernel.k1.k1, ConstantKernel):
            if isinstance(base, Matern) and base.nu == 2.5:
                return "matern52"
            if type(base) is RBF:
                return "rbf"
    except AttributeError:
        pass
    return None


def tune_kernel(kernel, X, y, n_restarts=3, seed=0):
    # maximize the LML like GaussianProcessRegressor(normalize_y=True, n_restarts_optimizer=n_restarts, random_state=seed)
    kind = kernel_kind(kernel)
    if kind is None:                                                      # other kernels: scikit-learn's own optimizer
        return GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=n_restarts,
                                        random_state=seed).fit(X, y).kernel_
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    y = (y - y.mean()) / y.std()
    bounds = kernel.bounds
    obj = lambda th: tuple(-v for v in lml_and_grad(th, X, y, kind))
    rng = np.random.RandomState(seed)
    starts = [kernel.theta] + [rng.uniform(bounds[:, 0], bounds[:, 1]) for _ in range(n_restarts)]
    best_run = min((scipy.optimize.minimize(obj, th0, method="L-BFGS-B", jac=True, bounds=bounds) for th0 in starts),
                   key=lambda res: res.fun)
    return kernel.clone_with_theta(best_run.x)


# ---------------------------------------------------------------------------
# Kernels, scoring, tuning + fitting
# ---------------------------------------------------------------------------
# RBF (shared length scale), RBF + ARD, and Matérn 5/2 + ARD
# each tuned by maximizing the log marginal likelihood. Prints RMSE, R², coverage and LML.
def make_kernels(d): #initial guess
    return {
        "RBF (Heo & Zavala)": ConstantKernel() * RBF(length_scale=1.0) + WhiteKernel(),
        "RBF + ARD":          ConstantKernel() * RBF(length_scale=[1.0] * d) + WhiteKernel(),
        "Matern 5/2 + ARD":   ConstantKernel() * Matern(length_scale=[1.0] * d, nu=2.5) + WhiteKernel(),
    }


def gp_scores(y, mean, std):
    """Grade predictions: RMSE, R2, 95% coverage (want about 0.95) and mean 95% interval width."""
    err = y - mean
    return {"RMSE (log)": np.sqrt(np.mean(err ** 2)),
            "R2": 1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2),
            "95% coverage": np.mean(np.abs(err) <= 1.96 * std),
            "mean 95% width": np.mean(2 * 1.96 * std)}


#gp.fit finds the optimal hyperparameters and makes an initial guess, as well as the noise value in WhiteKernel()
# minimize the hyperparameter log marginal likelihood (LML) to find the best kernel parameters in gp.fit(). The LML is a measure of how well the model fits the data, with higher values indicating a better fit.
# The GP regressor uses this information to make predictions on new data points.
#uses optimizer (L-BFGS-B) to solve the LML maximization problem
def fit_and_score(kernel, Xtr, ytr, Xte, yte, seed=0):
    start = time.time()
    tuned = tune_kernel(kernel, Xtr, ytr, n_restarts=3, seed=seed)   # memory-light tuning (replaces sklearn's optimizer)
    gp = GaussianProcessRegressor(kernel=tuned, optimizer=None, normalize_y=True)   # tuned settings fixed: one solve
    gp.fit(Xtr, ytr)
    mean, std = gp.predict(Xte, return_std=True) #posterior mean and std for test rows
    scores = {**gp_scores(yte, mean, std),
              "log marginal likelihood": gp.log_marginal_likelihood_value_,   # higher is better
              "fit seconds": time.time() - start}
    return gp, scores
