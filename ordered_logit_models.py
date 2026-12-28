"""
Ordered logit models: NEISS-only, CPSRMS-only, and joint Ben-Akiva/Morikawa pooled model.

Joint model keeps native severity scales (3 hospital, 7 police) with source-specific
thresholds and a police variance-scale parameter sigma:

  Hospital: P(Y <= j) = Lambda(tau_h,j - x'beta)
  Police:   P(Y <= j) = Lambda((tau_p,j - x'beta) / sigma)

sigma > 1 means police outcomes are noisier (weaker covariate signal); sigma is
fixed to 1 for hospital (Ben-Akiva & Morikawa, 1990).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import expit, logsumexp
from statsmodels.miscmodels.ordinal_model import OrderedModel


@dataclass
class ModelResult:
    name: str
    variables: list[str]
    n_obs: int
    log_likelihood: float
    aic: float
    bic: float
    params: pd.Series
    pvalues: pd.Series
    converged: bool
    extra: dict | None = None


def _pack_thresholds(raw: np.ndarray) -> np.ndarray:
    return np.cumsum(np.concatenate([[raw[0]], np.exp(raw[1:])]))


def _threshold_start_values(th0: np.ndarray) -> np.ndarray:
    th0 = np.asarray(th0, dtype=float)
    if len(th0) == 1:
        return np.array([th0[0]])
    increments = np.maximum(np.diff(th0), 0.5)
    return np.concatenate([[th0[0]], np.log(increments)])


def _ordered_logit_loglik_vec(
    y: np.ndarray,
    eta: np.ndarray,
    thresholds: np.ndarray,
    sigma: float = 1.0,
) -> float:
    """Vectorized ordered-logit log-likelihood; sigma scales police latent noise."""
    bounds = np.concatenate([[-np.inf], thresholds, [np.inf]])
    scaled = (bounds[:, np.newaxis] - eta[np.newaxis, :]) / sigma
    cdf = expit(scaled)
    probs = np.diff(cdf, axis=0)
    idx = y.astype(int) - 1
    selected = probs[idx, np.arange(len(y))]
    selected = np.clip(selected, 1e-12, 1.0)
    return float(np.sum(np.log(selected)))


def _nonconstant_vars(df: pd.DataFrame, vars_: list[str]) -> list[str]:
    keep = []
    for v in vars_:
        if v not in df.columns:
            continue
        s = df[v].dropna()
        if len(s) > 0 and s.nunique() > 1:
            keep.append(v)
    return keep


def fit_ordered_logit(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    name: str = "ordered_logit",
) -> ModelResult:
    work = df[[y_col] + x_cols].dropna().copy()
    y = work[y_col].astype(int).to_numpy()
    n = len(y)
    j_max = int(y.max())
    n_th = j_max - 1

    if not x_cols:
        def neg_ll(raw: np.ndarray) -> float:
            th = _pack_thresholds(raw)
            eta = np.zeros(n)
            return -_ordered_logit_loglik_vec(y, eta, th, sigma=1.0)

        theta0 = np.array([0.0, *np.zeros(max(n_th - 1, 0))])
        opt = optimize.minimize(neg_ll, theta0, method="L-BFGS-B")
        th_hat = _pack_thresholds(opt.x)
        ll = -float(opt.fun)
        params = pd.Series({f"cut_{i+1}": th_hat[i] for i in range(n_th)})
        pvalues = pd.Series({k: np.nan for k in params.index})
        converged = bool(opt.success)
    else:
        x = work[x_cols].astype(float)
        model = OrderedModel(y, x, distr="logit")
        res = model.fit(method="bfgs", disp=False, maxiter=500)
        ll = float(res.llf)
        params = res.params
        pvalues = res.pvalues
        converged = bool(res.mle_retvals.get("converged", True))

    k = len(params)
    return ModelResult(
        name=name,
        variables=x_cols,
        n_obs=n,
        log_likelihood=ll,
        aic=-2 * ll + 2 * k,
        bic=-2 * ll + k * np.log(n),
        params=params,
        pvalues=pvalues,
        converged=converged,
    )


def _init_joint_theta(
    h: pd.DataFrame,
    p: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    n_th_h: int,
    n_th_p: int,
) -> np.ndarray:
    base_h = fit_ordered_logit(h, y_col, x_cols, name="init_hospital")
    base_p = fit_ordered_logit(p, y_col, x_cols, name="init_police")
    beta0 = 0.5 * (base_h.params[x_cols].to_numpy() + base_p.params[x_cols].to_numpy()) if x_cols else np.array([])

    th_h0 = base_h.params.filter(like="cut_").to_numpy()
    th_p0 = base_p.params.filter(like="cut_").to_numpy()
    if len(th_h0) != n_th_h:
        th_h0 = np.linspace(-1, 1, n_th_h)
    if len(th_p0) != n_th_p:
        th_p0 = np.linspace(-2, 2, n_th_p)

    # sigma init: ratio of coefficient magnitudes (clipped to sensible range)
    if x_cols:
        bh = np.abs(base_h.params[x_cols].to_numpy())
        bp = np.abs(base_p.params[x_cols].to_numpy())
        ratios = bp / np.maximum(bh, 1e-6)
        sigma0 = float(np.clip(np.median(ratios[np.isfinite(ratios)]), 0.7, 1.5))
    else:
        sigma0 = 1.0

    return np.concatenate(
        [
            beta0,
            _threshold_start_values(th_h0),
            [np.log(sigma0)],
            _threshold_start_values(th_p0),
        ]
    )


def fit_joint_bm_ordered_logit(
    hospital_df: pd.DataFrame,
    police_df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
) -> ModelResult:
    """
    Joint ordered logit with shared beta, separate thresholds (3 vs 7 levels),
    and police variance scale sigma (hospital sigma = 1).
    """
    h = hospital_df[[y_col] + x_cols].dropna().copy()
    p = police_df[[y_col] + x_cols].dropna().copy()
    y_h = h[y_col].astype(int).to_numpy()
    y_p = p[y_col].astype(int).to_numpy()
    x_h = h[x_cols].astype(float).to_numpy() if x_cols else np.zeros((len(y_h), 0))
    x_p = p[x_cols].astype(float).to_numpy() if x_cols else np.zeros((len(y_p), 0))

    j_h = int(y_h.max())
    j_p = int(y_p.max())
    k_beta = x_h.shape[1]
    n_th_h = j_h - 1
    n_th_p = j_p - 1

    def neg_ll(theta: np.ndarray) -> float:
        beta = theta[:k_beta]
        th_h = _pack_thresholds(theta[k_beta : k_beta + n_th_h])
        sigma = np.exp(theta[k_beta + n_th_h])
        th_p = _pack_thresholds(theta[k_beta + n_th_h + 1 :])
        eta_h = x_h @ beta if k_beta else np.zeros(len(y_h))
        eta_p = x_p @ beta if k_beta else np.zeros(len(y_p))
        ll_h = _ordered_logit_loglik_vec(y_h, eta_h, th_h, sigma=1.0)
        ll_p = _ordered_logit_loglik_vec(y_p, eta_p, th_p, sigma=sigma)
        return -(ll_h + ll_p)

    theta0 = _init_joint_theta(h, p, y_col, x_cols, n_th_h, n_th_p)
    bounds = [(None, None)] * len(theta0[:k_beta])
    bounds += [(None, None)] * n_th_h
    bounds += [(-0.7, 0.7)]  # sigma in ~[0.5, 2.0]
    bounds += [(None, None)] * n_th_p

    best_opt = None
    best_fun = np.inf
    starts = [theta0]
    if k_beta:
        starts.append(theta0 * np.array([1.0] * k_beta + [1.0] * n_th_h + [1.0] + [1.0] * n_th_p))
        starts.append(
            np.concatenate(
                [
                    theta0[:k_beta] * 0.5,
                    theta0[k_beta : k_beta + n_th_h],
                    [0.0],
                    theta0[k_beta + n_th_h + 1 :],
                ]
            )
        )

    for start in starts:
        opt = optimize.minimize(neg_ll, start, method="L-BFGS-B", bounds=bounds)
        if opt.fun < best_fun:
            best_fun = opt.fun
            best_opt = opt

    opt = best_opt
    beta_hat = opt.x[:k_beta]
    th_h_hat = _pack_thresholds(opt.x[k_beta : k_beta + n_th_h])
    sigma_hat = float(np.exp(opt.x[k_beta + n_th_h]))
    th_p_hat = _pack_thresholds(opt.x[k_beta + n_th_h + 1 :])
    ll = -float(opt.fun)
    k = k_beta + n_th_h + n_th_p + 1
    n = len(y_h) + len(y_p)

    params = pd.Series(
        {
            **{v: beta_hat[i] for i, v in enumerate(x_cols)},
            **{f"hospital_cut_{i+1}": th_h_hat[i] for i in range(n_th_h)},
            "police_scale_sigma": sigma_hat,
            **{f"police_cut_{i+1}": th_p_hat[i] for i in range(n_th_p)},
        }
    )

    pvalues = pd.Series({key: np.nan for key in params.index})
    if opt.success and len(opt.x) <= 25:
        eps = 1e-4

        def ll_only(theta: np.ndarray) -> float:
            return -neg_ll(theta)

        npar = len(opt.x)
        hess = np.zeros((npar, npar))
        f0 = ll_only(opt.x)
        for i in range(npar):
            tp = opt.x.copy()
            tm = opt.x.copy()
            tp[i] += eps
            tm[i] -= eps
            hess[i, i] = (ll_only(tp) - 2 * f0 + ll_only(tm)) / (eps**2)
        try:
            cov = np.linalg.pinv(-hess)
            se = np.sqrt(np.maximum(np.diag(cov), 1e-12))
            z = opt.x / se
            pv = 2 * (1 - stats.norm.cdf(np.abs(z)))
            for i, v in enumerate(x_cols):
                pvalues[v] = pv[i]
            pvalues["police_scale_sigma"] = pv[k_beta + n_th_h]
        except np.linalg.LinAlgError:
            pass

    return ModelResult(
        name="joint_bm_ordered_logit",
        variables=x_cols,
        n_obs=n,
        log_likelihood=ll,
        aic=-2 * ll + 2 * k,
        bic=-2 * ll + k * np.log(n),
        params=params,
        pvalues=pvalues,
        converged=bool(opt.success),
        extra={
            "police_scale_sigma": sigma_hat,
            "hospital_thresholds": th_h_hat.tolist(),
            "police_thresholds": th_p_hat.tolist(),
        },
    )


def lrt_pvalue(ll_full: float, ll_reduced: float, df: int = 1) -> float:
    stat = max(2.0 * (ll_full - ll_reduced), 0.0)
    return float(1.0 - stats.chi2.cdf(stat, df))


def stepwise_build(
    df: pd.DataFrame,
    y_col: str,
    candidate_vars: list[str],
    model_name: str,
    fit_fn=fit_ordered_logit,
    hospital_df: pd.DataFrame | None = None,
    police_df: pd.DataFrame | None = None,
    alpha: float = 0.05,
    criterion: str = "aic",
    use_lrt: bool = True,
) -> list[ModelResult]:
    candidates = _nonconstant_vars(df, candidate_vars)
    selected: list[str] = []
    history: list[ModelResult] = []

    if fit_fn is fit_joint_bm_ordered_logit:
        null = fit_fn(hospital_df, police_df, y_col, [])
    else:
        null = fit_fn(df, y_col, [], name=f"{model_name}_null")
    history.append(null)
    best = null

    while candidates:
        trials: list[tuple[ModelResult, float]] = []
        for var in candidates:
            try:
                if fit_fn is fit_joint_bm_ordered_logit:
                    trial = fit_fn(hospital_df, police_df, y_col, selected + [var])
                else:
                    trial = fit_fn(df, y_col, selected + [var], name=f"{model_name}_+{var}")
            except (ValueError, np.linalg.LinAlgError):
                continue

            if use_lrt:
                p_lrt = lrt_pvalue(trial.log_likelihood, best.log_likelihood, df=1)
                sig = p_lrt < alpha
            else:
                p_lrt = trial.pvalues.get(var, np.nan)
                sig = bool(np.isnan(p_lrt) or p_lrt < alpha)

            improves = getattr(trial, criterion) < getattr(best, criterion) - 1e-6
            if sig and improves:
                trials.append((trial, p_lrt))

        if not trials:
            break
        trials.sort(key=lambda t: getattr(t[0], criterion))
        best, p_lrt = trials[0]
        added = [v for v in best.variables if v not in selected][0]
        selected.append(added)
        candidates.remove(added)
        best.extra = best.extra or {}
        best.extra["last_lrt_p"] = p_lrt
        history.append(best)

    return history
