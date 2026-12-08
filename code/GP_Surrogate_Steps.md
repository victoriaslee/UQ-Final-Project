# GP Surrogate Model: Steps and Kernel Choice

Plan for the nonparametric Gaussian process (GP) surrogate of building electricity use (BDGP2 data, electricity meter only, all buildings).

## Kernel choice

There are two separate choices: the kernel's **shape** and whether to use **ARD**. ARD is not an alternative to the exponential kernel. It is a setting that can be turned on for almost any kernel, the exponential kernel included.

### 1. Shape: how smooth the fitted function is

| Kernel | Smoothness | When to use it |
|---|---|---|
| Exponential (Matérn ν = ½) | Very rough, jagged | Data that really is jumpy |
| Matérn ν = 3/2 | Somewhat smooth | Moderate wiggles |
| **Matérn ν = 5/2** | Smooth, but not perfectly | **Common default for physical data** |
| RBF (squared exponential) | Extremely smooth | | RBF (squared exponential) | Extremely smooth | Used by Heo & Zavala (2012); can be too smooth for noisy data|

**Choice:** compare RBF (squared exponential, as in Heo & Zavala 2012, Eq. 3.11) with Matérn 5/2. Heo & Zavala used RBF with a single length scale; we test it as written, with ARD added, and against Matérn 5/2, selecting by test error, 95% interval coverage, and log marginal likelihood.


### 2. ARD: one length scale per input

A **length scale** is how far you can move along an input before the output changes noticeably.

- Without ARD, all inputs share one length scale. That makes no sense when temperature is in °C and hour is in hours.
- With ARD, each input gets its own length scale, learned from the data.
  - A short length scale means electricity changes quickly with that input, so it matters.
  - A very long length scale means the model is essentially ignoring it.
- This is different than an exogenous scaling of min-max along [0,1] because that scaling makes the units comparable, so temperature and wind speed differences would be the same "scale." On the other hand, ARD learns what the right scaling is. 

**Choice: use ARD.** It also gives a built-in test of which inputs matter, which helps settle whether wind speed belongs. In code, pass a list of length scales (one per input) instead of a single number.

## Steps

1. **Output:** log(electricity per m²). Dividing by floor area makes buildings comparable. The log tames the long right tail and keeps predictions positive once converted back.

2. **Inputs and encoding**

   | Input | Encoding | Why |
   |---|---|---|
   | `airTemperature` | as is | main weather driver |
   | `dew_gap` (air − dew temperature) | as is | humidity |
   | `windSpeed` | as is, in one model version only | the with/without test |
   | `hour` | `sin(2π·hour/24)`, `cos(2π·hour/24)` | 23:00 and 00:00 should count as close together |
   | `weekday` | weekend = 1, weekday = 0 | the main schedule effect |
   | `primaryspaceusage` | one-hot (one 0/1 column per type), or a separate GP per type | building types behave differently |

   Leave out `month`, which largely repeats temperature.

3. **Split by year:** train on 2016, test on 2017. This is the same split as `11_Models.ipynb`, so the comparison is fair.

4. **Subsample the training data.** An exact GP's cost grows with the cube of the number of rows. scikit-learn manages about 2,000–5,000 rows. Draw a random sample across all buildings. For more data, switch to a sparse GP library such as GPyTorch, after getting it working small first.

5. **Standardize inputs** with `StandardScaler`, fitted on the 2016 training data only, then applied to 2017. Fitting on all the data would leak test information into training. One-hot columns can stay as 0/1. ARD still benefits from scaling: it gives every length scale a sensible starting value (1 standard deviation) and makes the fitted length scales directly comparable.
   ```python
   from sklearn.preprocessing import StandardScaler
   scaler = StandardScaler().fit(X_train)
   X_train_s = scaler.transform(X_train)
   X_test_s = scaler.transform(X_test)
   ```

6. **Candidate kernels.** Compare three kernels, all with a `WhiteKernel` for noise:
   ```python
   from sklearn.gaussian_process.kernels import ConstantKernel, RBF, Matern, WhiteKernel
   d = X_train_s.shape[1]                     # number of input columns

   kernels = {
       "RBF (Heo & Zavala)": ConstantKernel() * RBF(length_scale=1.0) + WhiteKernel(),                 # paper as written
       "RBF + ARD":          ConstantKernel() * RBF(length_scale=[1.0] * d) + WhiteKernel(),           # paper + ARD
       "Matern 5/2 + ARD":   ConstantKernel() * Matern(length_scale=[1.0] * d, nu=2.5) + WhiteKernel() # alternative
   }
   ```
   - `ConstantKernel` sets the overall height of the variation.
   - A single `length_scale` number means one shared length scale (no ARD). A list means ARD.
   - `WhiteKernel` absorbs noise. Without it, the GP tries to pass through every point.

7. **Fit and compare kernels** on the same training sample, with all candidate inputs:
   ```python
   from sklearn.gaussian_process import GaussianProcessRegressor
   import numpy as np

   results = {}
   for name, kernel in kernels.items():
       gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=3)
       gp.fit(X_train_s, y_train)
       mean, std = gp.predict(X_test_s, return_std=True)
       results[name] = {
           "RMSE": np.sqrt(np.mean((y_test - mean) ** 2)),
           "95% coverage": np.mean(np.abs(y_test - mean) <= 1.96 * std),   # want about 0.95
           "log marginal likelihood": gp.log_marginal_likelihood_value_,   # higher is better
           "fitted kernel": gp.kernel_,
       }
   pd.DataFrame(results).T
   ```
   - Fitting chooses the length scales and noise level that best explain the training data. The restarts help avoid settling on a poor solution (Heo & Zavala, Table 2).
   - Start with about 1,000–2,000 training rows with a fixed random seed. Each fit can take minutes. Increase the sample once it runs.

8. **Choose the kernel** using the 2017 test results:
   - **RMSE** (lower is better) is the main accuracy measure. Convert back from log to compare with 11_Models in its units.
   - **95% coverage** should be close to 0.95. Far lower means overconfident, far higher means overcautious.
   - **Log marginal likelihood** (higher is better) is the tie-breaker.
   - If two kernels are nearly tied, keep the simpler one (RBF, matching Heo & Zavala 2012).

9. **Read the length scales** of the chosen kernel with `gp.kernel_`. Short ones mark inputs that matter, long ones inputs that are being ignored.

10. **With/without input comparisons,** using the chosen kernel, refit on the same sample:
    - temperature only
    - temperature + `dew_gap`
    - temperature + `dew_gap` + `windSpeed`

    Compare RMSE, 95% coverage, and interval width. Heo & Zavala found that adding humidity initially widened their intervals when training data was limited (Table 1), so check width as well as error.

## Caveat: all-buildings model

Buildings differ far more from each other than any weather effect does. Expect a large `WhiteKernel` noise level and wide uncertainty bands. That is honest uncertainty, not a failure, but it can hide weather effects. One-hot building type helps, and so does a separate GP for each of the main building types.

## Link to importance sampling

The fitted GP is the cheap function to sample through: draw weather inputs (temperature, `dew_gap`) from distributions, call `gp.predict(...)`, and estimate quantities such as the probability that load exceeds a threshold, with both naive Monte Carlo and importance sampling.
