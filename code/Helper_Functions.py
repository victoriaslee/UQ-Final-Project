"""Functions shared by Base_Surrogate, Train_Surrogate, Surrogate_Sensitivity, Surrogate_UQ
and model_improvements.

Import them in a notebook with, for example:
    from Helper_Functions import load_data, year_sample, make_kernels, fit_and_score

Contents
- load_data:               load electricity_merged.parquet and build the GP inputs and target
- year_sample:             plain random sample of one year's rows (Base_Surrogate)
- stratified_year_sample:  sample of one year's rows, stratified by building type and month (Train_Surrogate)
- importance_year_sample:  tilt the 2016/2017 draw toward high-load rows (Surrogate_UQ)
- sa_inputs_frame, build_sa_lookup, sa_to_features:  sensitivity / UQ input maps (8 independent dims)
- tilted_unit_cube, importance_sampling_estimate:    IS proposal and self-normalized estimators
- features_reduced_by_sensitivity: drop inputs with Sobol' S_Ti below a threshold
- lml_and_grad, kernel_kind, tune_kernel:  memory-light kernel tuning (replaces scikit-learn's optimizer)
- peak_weights, weighted_lml_and_grad, tune_kernel_weighted, fit_weighted_gp:  weighted-LML GP (model_improvements)
- make_kernels:            the three candidate kernels
- gp_scores, tail_scores, eval_report:  overall and high-load evaluation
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
from scipy import stats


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


def importance_year_sample(
    frame,
    year,
    n,
    seed,
    *,
    weight_col="y",
    beta=1.0,
    mix_uniform=0.5,
    strata_cols=("usage", "month"),
):
    """Importance-weighted sample: favor rows with large ``weight_col`` (high load deviation).

    Defaults are mild (``beta=1``, half stratified) so the GP still sees ordinary loads.
    Stronger tilt (``beta>=2``, ``mix_uniform`` small) overfits peaks and hurts overall R².

    ``mix_uniform`` fraction is drawn with ``stratified_year_sample``; the remainder is
    importance-weighted with weights ``exp(beta * (weight_col - median))``.
    If ``n_strat`` is smaller than the number of usage×month strata, the stratified slice is skipped.
    """
    rng = np.random.default_rng(seed)
    pool_check = frame.loc[frame["timestamp"].dt.year == year, list(strata_cols)].copy()
    groups = pool_check.groupby(list(strata_cols), sort=True, dropna=False, observed=True)
    n_classes = int((groups.size() >= 2).sum())
    n_strat = min(n, int(round(mix_uniform * n))) if mix_uniform > 0 else 0
    if n_strat > 0 and n_strat < max(n_classes, 2):
        n_strat = 0
    n_imp = n - n_strat
    parts = []
    if n_strat > 0:
        parts.append(stratified_year_sample(frame, year, n_strat, seed, strata_cols=strata_cols))
    if n_imp > 0:
        pool = frame[frame["timestamp"].dt.year == year].copy()
        if parts:
            pool = pool.drop(index=parts[0].index, errors="ignore")
        if len(pool) < n_imp:
            raise ValueError(f"only {len(pool)} rows left for importance draw in {year}, need {n_imp}")
        centered = pool[weight_col].to_numpy() - np.median(pool[weight_col].to_numpy())
        w = np.exp(beta * centered)
        w = np.clip(w, 1e-12, None)
        w /= w.sum()
        idx = rng.choice(pool.index.to_numpy(), size=n_imp, replace=False, p=w)
        parts.append(pool.loc[idx])
    out = pd.concat(parts)
    return out.sample(frac=1.0, random_state=seed)


# ---------------------------------------------------------------------------
# Sensitivity / UQ input maps (8 independent SA dimensions behind the GP features)
# ---------------------------------------------------------------------------
def sa_inputs_frame(frame, weather_inputs, type_inputs, usage_levels):
    """Map meter rows to the independent inputs used in Sobol' / IS (d = 8)."""
    out = {c: frame[c].to_numpy(dtype=float) for c in weather_inputs}
    out["hour"] = frame["hour"].to_numpy(dtype=float)
    out["weekend"] = frame["weekend"].to_numpy(dtype=float)
    out["building type"] = pd.Categorical(frame["usage"], categories=usage_levels).codes.astype(float)
    out["profile"] = frame["profile"].to_numpy(dtype=float)
    return pd.DataFrame(out)


def build_sa_lookup(pool_2016, weather_inputs, type_inputs, usage_levels):
    """Sorted empirical values per SA input (2016 only) for inverse-CDF sampling."""
    sa = sa_inputs_frame(pool_2016, weather_inputs, type_inputs, usage_levels)
    sorted_vals = {name: np.sort(col.to_numpy()) for name, col in sa.items()}
    return sa.columns.tolist(), sorted_vals


def inverse_cdf_from_sorted(U, sorted_vals, sa_names):
    """Unit cube (n, d) -> SA input arrays via piecewise uniform empirical inverse CDF."""
    out = {}
    for j, name in enumerate(sa_names):
        vals = sorted_vals[name]
        idx = np.clip(np.ceil(U[:, j] * len(vals)).astype(int) - 1, 0, len(vals) - 1)
        out[name] = vals[idx]
    return pd.DataFrame(out)


def sa_to_features(F, weather_inputs, features, type_inputs, usage_levels, scaler):
    """SA inputs -> scaled GP feature matrix (matches Base_Surrogate's scaler)."""
    X = F[weather_inputs].copy()
    X["hour_sin"] = np.sin(2 * np.pi * F["hour"] / 24)
    X["hour_cos"] = np.cos(2 * np.pi * F["hour"] / 24)
    X["weekend"] = F["weekend"]
    for code, level in enumerate(usage_levels):
        X["is_" + level] = (F["building type"] == code).astype(int)
    X["profile"] = F["profile"]
    return pd.DataFrame(scaler.transform(X[features]), columns=features)


def features_reduced_by_sensitivity(
    features,
    weather_inputs,
    *,
    sensitive=("profile", "airTemperature"),
    drop_wind=True,
    sobol_total=None,
    threshold=0.05,
):
    """Return a feature list guided by Sobol' screening (drop wind; keep profile + weather core)."""
    keep_weather = [c for c in weather_inputs if (not drop_wind or c not in ("windSpeed", "windDirection"))]
    if sobol_total is not None:
        keep_weather = [c for c in keep_weather if sobol_total.get(c, 0.0) >= threshold or c in sensitive]
    reduced = []
    for c in features:
        if c in keep_weather or c in sensitive:
            reduced.append(c)
        elif c in weather_inputs:
            continue
        else:
            reduced.append(c)
    seen = set()
    out = []
    for c in reduced:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def tilted_unit_cube(rng, n, d, tilt_dims, strength=4.0):
    """Draw n points on [0,1]^d with Beta(1+strength, 1) on ``tilt_dims`` (upper-tail bias)."""
    U = rng.random((n, d))
    a, b = 1.0 + strength, 1.0
    for j in tilt_dims:
        U[:, j] = rng.beta(a, b, size=n)
    return U


def importance_sampling_weights(U, tilt_dims, strength=4.0):
    """Ratio p/q for proposal ``tilted_unit_cube`` vs uniform on the cube (p = 1)."""
    a, b = 1.0 + strength, 1.0
    w = np.ones(U.shape[0], dtype=float)
    for j in tilt_dims:
        w /= stats.beta.pdf(U[:, j], a, b)
    return w


def importance_sampling_estimate(values, weights, indicator=None):
    """Self-normalized IS estimate of E[indicator(values)] or E[values] if indicator is None."""
    weights = np.asarray(weights, dtype=float)
    weights = np.clip(weights, 1e-300, None)
    if indicator is None:
        num = np.sum(values * weights)
    else:
        num = np.sum(indicator(values) * weights)
    return num / np.sum(weights)


def bootstrap_is_ci(values, weights, indicator, n_boot=400, alpha=0.05, seed=0):
    """Percentile bootstrap CI for a self-normalized IS probability estimate."""
    rng = np.random.default_rng(seed)
    n = len(values)
    est = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        est.append(importance_sampling_estimate(values[idx], weights[idx], indicator=indicator))
    lo, hi = np.quantile(est, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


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
# Weighted log marginal likelihood (heteroscedastic noise σ² / w_i)
# ---------------------------------------------------------------------------
def peak_weights(y, beta=1.0):
    """Positive weights that mildly emphasize high ``y`` (mean weight = 1).

    ``w_i ∝ exp(beta * (y_i - median(y)))``. Larger ``beta`` trusts peak rows more
    (smaller effective noise). Keep ``beta`` modest (≈0.5–1) so overall fit is not wrecked.
    """
    y = np.asarray(y, dtype=float)
    w = np.exp(beta * (y - np.median(y)))
    w = np.clip(w, 1e-6, None)
    return w / w.mean()


def weighted_lml_and_grad(theta, X, y, w, kind, jitter=1e-10):
    """LML and gradient with diagonal noise ``noise / w_i`` (higher weight → tighter fit)."""
    c, ls, noise = np.exp(theta[0]), np.exp(theta[1:-1]), np.exp(theta[-1])
    n, d = X.shape
    ard = ls.size > 1
    w = np.asarray(w, dtype=float)
    Z = X / ls
    r2 = np.zeros((n, n))
    for j in range(d):
        r2 += (Z[:, j][:, None] - Z[:, j][None, :]) ** 2
    if kind == "rbf":
        K = c * np.exp(-0.5 * r2)
        F = K.copy()
    else:
        r = np.sqrt(r2)
        e = np.exp(-np.sqrt(5) * r)
        K = c * (1 + np.sqrt(5) * r + 5 / 3 * r2) * e
        F = c * 5 / 3 * (1 + np.sqrt(5) * r) * e
        del r, e
    dK_c = K.copy()
    diag_noise = noise / w
    K[np.diag_indices(n)] += diag_noise + jitter
    try:
        L = cholesky(K, lower=True, overwrite_a=True, check_finite=False)
    except np.linalg.LinAlgError:
        return -np.inf, np.zeros_like(theta)
    alpha = cho_solve((L, True), y, check_finite=False)
    lml = -0.5 * y @ alpha - np.log(np.diag(L)).sum() - 0.5 * n * np.log(2 * np.pi)

    Wmat, info = lapack.dpotri(L, lower=1, overwrite_c=1)
    del L
    Wmat = np.tril(Wmat)
    Wmat += np.tril(Wmat, -1).T
    np.subtract(np.outer(alpha, alpha), Wmat, out=Wmat)

    grad = np.empty_like(theta)
    grad[0] = 0.5 * np.einsum("ij,ij->", Wmat, dK_c)
    del dK_c
    WF = Wmat * F
    del F
    if ard:
        for j in range(d):
            grad[1 + j] = 0.5 * np.einsum("ij,ij->", WF, (Z[:, j][:, None] - Z[:, j][None, :]) ** 2)
    else:
        grad[1] = 0.5 * np.einsum("ij,ij->", WF, r2)
    # dK / d log(noise) = diag(noise / w)
    grad[-1] = 0.5 * np.dot(np.diag(Wmat), diag_noise)
    return lml, grad


def tune_kernel_weighted(kernel, X, y, w, n_restarts=3, seed=0):
    """Maximize weighted LML; returns a ``ConstantKernel * (RBF|Matern) + WhiteKernel`` with tuned θ."""
    kind = kernel_kind(kernel)
    if kind is None:
        raise ValueError("tune_kernel_weighted expects ConstantKernel * (RBF|Matern) + WhiteKernel")
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    y = (y - y.mean()) / y.std()
    bounds = kernel.bounds
    obj = lambda th: tuple(-v for v in weighted_lml_and_grad(th, X, y, w, kind))
    rng = np.random.RandomState(seed)
    starts = [kernel.theta] + [rng.uniform(bounds[:, 0], bounds[:, 1]) for _ in range(n_restarts)]
    best_run = min(
        (scipy.optimize.minimize(obj, th0, method="L-BFGS-B", jac=True, bounds=bounds) for th0 in starts),
        key=lambda res: res.fun,
    )
    return kernel.clone_with_theta(best_run.x), float(-best_run.fun)


def fit_weighted_gp(kernel, X, y, w, n_restarts=3, seed=0):
    """Tune with weighted LML, then fit sklearn GPR with per-point noise ``alpha = σ² / w``.

    The WhiteKernel is removed from the predictive kernel; heteroscedastic noise goes in ``alpha``.
    """
    tuned, wlml = tune_kernel_weighted(kernel, X, y, w, n_restarts=n_restarts, seed=seed)
    noise = float(tuned.k2.noise_level)
    signal = tuned.k1  # ConstantKernel * (RBF or Matern)
    alpha = noise / np.asarray(w, dtype=float)
    gp = GaussianProcessRegressor(kernel=signal, alpha=alpha, optimizer=None, normalize_y=True)
    gp.fit(X, y)
    gp.weighted_lml_ = wlml
    gp.noise_level_ = noise
    gp.weights_ = np.asarray(w, dtype=float)
    return gp, tuned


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


def tail_scores(y, mean, std, quantile=0.9):
    """Scores on the top ``quantile`` fraction of ``y`` (high-load rows)."""
    cutoff = np.quantile(y, quantile)
    mask = y >= cutoff
    if mask.sum() < 5:
        return {}
    return gp_scores(y[mask], mean[mask], std[mask])


def eval_report(gp, X_test, y_test, label="model", quantile=0.9):
    """Overall + top-decile scores in one row (for side-by-side model tables)."""
    mean, std = gp.predict(X_test, return_std=True)
    s_all = gp_scores(y_test, mean, std)
    s_tail = tail_scores(y_test, mean, std, quantile=quantile)
    row = {"model": label, **s_all}
    row.update({f"tail {k}": v for k, v in s_tail.items()})
    return row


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
