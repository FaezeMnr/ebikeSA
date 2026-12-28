"""
Ordered logit models in Biogeme: NEISS and CPSRMS each use 3 ordered severity levels
(CPSRMS original 7 police codes collapsed via Scheme A).
and a joint Ben-Akiva / Morikawa model with **separate β per source** plus a
police variance-scale parameter σ.

Joint likelihood (disjoint samples):
  Hospital: P(Y≤j) = Λ(τ_h,j − x′β_NEISS)                    with σ_h = 1 (fixed)
  Police:   P(Y≤j) = Λ(τ_p,j − x′β_CPSRMS · k)               with k = exp(LOG_MORIKAWA_RATIO)

  Equivalent to dividing police utility by σ with σ = 1/k. Estimating log(k) keeps the
  scale factor positive when police severity is coarser than hospital (k > 1).
"""

from __future__ import annotations

import signal
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import biogeme.biogeme as bio
import biogeme.database as db
import biogeme.models as models
import numpy as np
import pandas as pd
from biogeme.expressions import Beta, Variable, exp, log
from scipy import stats

warnings.filterwarnings("ignore", category=DeprecationWarning)

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "Data"
MASTER_CSV = DATA_DIR / "combined_modeling.csv"
RESULTS_DIR = HERE / "Results"
TOML = HERE / "biogeme.toml"

NEISS_CATS = [1, 2, 3]
CPSRMS_CATS = [1, 2, 3]

PARAM_LABELS: dict[str, str] = {
    "LOG_MORIKAWA_RATIO": (
        "log(k) — police severity scale factor relative to hospital (σ_h = 1); "
        "k = exp(log) > 1 ⇒ coarser / noisier police severity coding"
    ),
    "LOG_SIGMA_NEISS": (
        "log(σ) — hospital variance scale relative to police (σ_p = 1); "
        "σ > 1 ⇒ finer / less noisy hospital severity coding than police"
    ),
    "LOG_SIGMA_CPSRMS": (
        "log(σ) — police variance scale relative to hospital (σ_h = 1); "
        "σ < 1 ⇒ coarser / noisier police severity coding"
    ),
    "LOG_MU_CPSRMS": "log(μ) — Morikawa scale on police utility (hospital μ = 1)",
}

# Morikawa scale: hospital fixed at 1; police utility multiplied by k = exp(LOG).
SCALE_PARAM = "LOG_MORIKAWA_RATIO"

BETA_PREFIX = "B_"
NEISS_SUFFIX = "_NEISS"
CPSRMS_SUFFIX = "_CPSRMS"


@dataclass
class OrderedSpec:
    """Predictor columns with Biogeme coefficient names (single-source models)."""

    predictors: list[tuple[str, str]] = field(default_factory=list)

    def cols(self) -> list[str]:
        return [c for c, _ in self.predictors]

    def label(self) -> str:
        return "; ".join(PARAM_LABELS.get(b, b) for _, b in self.predictors)


@dataclass
class JointOrderedSpec:
    """Joint model: separate β per source; optional unified β for identification."""

    predictors: list[str] = field(default_factory=list)
    unify_cols: frozenset[str] = field(default_factory=frozenset)

    def cols(self) -> list[str]:
        return list(self.predictors)

    def beta_neiss(self, col: str) -> str:
        return f"{BETA_PREFIX}{col.upper()}{NEISS_SUFFIX}"

    def beta_cpsrms(self, col: str) -> str:
        return f"{BETA_PREFIX}{col.upper()}{CPSRMS_SUFFIX}"

    def beta_unified(self, col: str) -> str:
        return beta_name(col)


# Morikawa scale: k = exp(log k).
# By default we do NOT bound log(k) (matches the crosswalk B–A–M implementation).
LOG_SIGMA_LO = None
LOG_SIGMA_HI = None
# Pool human_related across sources so σ is identified (same role as partial unify in mixed logit)
SIGMA_ANCHOR_COL = "human_related"
MAX_PREDICTOR_CORR = 0.65
# Minimum count of "1" events per source for binary dummies in stepwise pools.
MIN_POSITIVE_EVENTS = 10
# Filled with 0 on the other source so joint models keep full N
SOURCE_SPECIFIC_COLS = frozenset()


def default_param_label(col: str) -> str:
    return col.replace("_dummy", "").replace("_", " ").title()


def beta_name(col: str) -> str:
    return f"{BETA_PREFIX}{col.upper()}"


def register_joint_labels(col: str, label: str | None = None) -> None:
    """Register human-readable labels for separate NEISS / CPSRMS coefficients."""
    base = label or default_param_label(col)
    PARAM_LABELS.setdefault(beta_name(col), f"{base} (unified)")
    PARAM_LABELS.setdefault(f"{beta_name(col)}{NEISS_SUFFIX}", f"{base} (NEISS)")
    PARAM_LABELS.setdefault(f"{beta_name(col)}{CPSRMS_SUFFIX}", f"{base} (CPSRMS)")


def candidate_correlation_matrix(df: pd.DataFrame, candidates: list[str]) -> pd.DataFrame:
    cols = [c for c in candidates if c in df.columns]
    return df[cols].corr()


def _too_correlated(df: pd.DataFrame, selected: list[str], candidate: str) -> bool:
    if not selected:
        return False
    for s in selected:
        r = df[[candidate, s]].dropna().corr().iloc[0, 1]
        if abs(r) > MAX_PREDICTOR_CORR:
            return True
    return False


def _unify_for_cols(cols: list[str], unify_anchor: str | None) -> frozenset[str]:
    if unify_anchor and unify_anchor in cols:
        return frozenset({unify_anchor})
    return frozenset()


def _default_unify(cols: list[str]) -> frozenset[str]:
    """Anchor variable pooled across sources so Morikawa σ is identified."""
    return _unify_for_cols(cols, SIGMA_ANCHOR_COL)


def _build_joint_utilities(spec: JointOrderedSpec):
    uh = up = 0
    for col in spec.predictors:
        x = Variable(col)
        if col in spec.unify_cols:
            b = Beta(spec.beta_unified(col), 0, None, None, 0)
            uh = uh + b * x
            up = up + b * x
        else:
            uh = uh + Beta(spec.beta_neiss(col), 0, None, None, 0) * x
            up = up + Beta(spec.beta_cpsrms(col), 0, None, None, 0) * x
    return uh, up


def _as_biogeme_numeric(series: pd.Series) -> pd.Series:
    """Biogeme cannot read pandas nullable Int64; coerce to float64."""
    return pd.to_numeric(series, errors="coerce").astype(float)


def prepare_joint_frame(df: pd.DataFrame, spec: JointOrderedSpec) -> pd.DataFrame:
    out = df.copy()
    for col in spec.cols():
        if col in out.columns:
            out[col] = _as_biogeme_numeric(out[col])
        if col in SOURCE_SPECIFIC_COLS:
            out[col] = out[col].fillna(0)
    out["IS_CPSRMS"] = (out["dataset_origin"] == "CPSRMS").astype(int)
    out["Y_NEISS"] = np.where(out["IS_CPSRMS"] == 0, out["severity_level"], 1)
    out["Y_CPSRMS"] = np.where(out["IS_CPSRMS"] == 1, out["severity_level"], 1)
    need = ["severity_level", "IS_CPSRMS", "Y_NEISS", "Y_CPSRMS"] + spec.cols()
    return out[need].dropna().copy()


def _numeric_db(df: pd.DataFrame, cols: list[str], model_name: str) -> db.Database:
    sub = df[cols].copy()
    for col in sub.columns:
        sub[col] = _as_biogeme_numeric(sub[col])
    sub = sub.dropna()
    return db.Database(model_name, sub)


def _build_utility(spec: OrderedSpec):
    u = 0
    for col, bname in spec.predictors:
        u = u + Beta(bname, 0, None, None, 0) * Variable(col)
    return u


def _build_utility_neiss(spec: JointOrderedSpec):
    uh, _ = _build_joint_utilities(spec)
    return uh


def _build_utility_cpsrms(spec: JointOrderedSpec):
    _, up = _build_joint_utilities(spec)
    return up


def _build_utility_pooled(spec: OrderedSpec):
    return _build_utility(spec)


def _ordered_logit(
    utility: object,
    categories: list[int],
    tau: Beta,
    *,
    scale: object = 1.0,
):
    """Biogeme 3.2 vs 3.3+ ordered_logit API."""
    try:
        if scale != 1.0:
            return models.ordered_logit(utility / scale, categories, tau)  # 3.2.x
        return models.ordered_logit(utility, categories, tau)
    except TypeError:
        return models.ordered_logit(utility, scale, categories, tau)  # 3.3+


def build_joint_separate_loglike(
    spec: JointOrderedSpec,
    *,
    with_scale: bool = True,
    fix_scale_at: float | None = None,
):
    """
    Separate β_NEISS / β_CPSRMS per predictor.
    Morikawa scale: η_h = x'β_NEISS; η_p = x'β_CPSRMS · k with k = exp(LOG_MORIKAWA_RATIO).

    fix_scale_at: if set (e.g. 0.0 for k=1), include LOG_MORIKAWA_RATIO as a fixed Biogeme
    parameter so it appears in HTML/CSV reports without being estimated.
    """
    is_cpsrms = Variable("IS_CPSRMS")
    utility_h = _build_utility_neiss(spec)
    utility_p = _build_utility_cpsrms(spec)

    if fix_scale_at is not None:
        log_k = Beta(SCALE_PARAM, fix_scale_at, None, None, 1)
        utility_p = utility_p * exp(log_k)
    elif with_scale:
        # Unbounded Morikawa scale (no cap)
        log_k = Beta(SCALE_PARAM, 0, None, None, 0)
        utility_p = utility_p * exp(log_k)

    tau_h = Beta("TAU_H", 1, None, None, 0)
    probs_h = _ordered_logit(utility_h, NEISS_CATS, tau_h)
    log_ph = models.loglogit(
        {k: log(probs_h[k]) for k in NEISS_CATS},
        {k: 1 for k in NEISS_CATS},
        Variable("Y_NEISS"),
    )

    tau_p = Beta("TAU_P", -1, None, None, 0)
    probs_p = _ordered_logit(utility_p, CPSRMS_CATS, tau_p)
    log_pp = models.loglogit(
        {k: log(probs_p[k]) for k in CPSRMS_CATS},
        {k: 1 for k in CPSRMS_CATS},
        Variable("Y_CPSRMS"),
    )

    return (1 - is_cpsrms) * log_ph + is_cpsrms * log_pp


def build_joint_pooled_loglike(spec: OrderedSpec, *, with_scale: bool = True):
    """
    Pooled β across sources. Morikawa scale: hospital σ = 1; police utility × k.
    """
    is_cpsrms = Variable("IS_CPSRMS")
    utility = _build_utility_pooled(spec)
    utility_p = utility

    if with_scale:
        # Unbounded Morikawa scale (no cap)
        log_k = Beta(SCALE_PARAM, 0, None, None, 0)
        utility_p = utility * exp(log_k)

    tau_h = Beta("TAU_H", 1, None, None, 0)
    probs_h = _ordered_logit(utility, NEISS_CATS, tau_h)
    log_ph = models.loglogit(
        {k: log(probs_h[k]) for k in NEISS_CATS},
        {k: 1 for k in NEISS_CATS},
        Variable("Y_NEISS"),
    )

    tau_p = Beta("TAU_P", -1, None, None, 0)
    probs_p = _ordered_logit(utility_p, CPSRMS_CATS, tau_p)
    log_pp = models.loglogit(
        {k: log(probs_p[k]) for k in CPSRMS_CATS},
        {k: 1 for k in CPSRMS_CATS},
        Variable("Y_CPSRMS"),
    )

    return (1 - is_cpsrms) * log_ph + is_cpsrms * log_pp


def build_neiss_loglike(spec: OrderedSpec):
    utility = _build_utility(spec)
    tau = Beta("TAU_NEISS", 1, None, None, 0)
    probs = _ordered_logit(utility, NEISS_CATS, tau)
    v = {k: log(probs[k]) for k in NEISS_CATS}
    return models.loglogit(v, {k: 1 for k in NEISS_CATS}, Variable("severity_level"))


def build_cpsrms_loglike(spec: OrderedSpec):
    utility = _build_utility(spec)
    tau = Beta("TAU_CPSRMS", -1, None, None, 0)
    probs = _ordered_logit(utility, CPSRMS_CATS, tau)
    v = {k: log(probs[k]) for k in CPSRMS_CATS}
    return models.loglogit(v, {k: 1 for k in CPSRMS_CATS}, Variable("severity_level"))


def _general_stat(results, key: str) -> float:
    return float(results.getGeneralStatistics()[key].value)


_STEPWISE_FIT_TIMEOUT_S = 90


def _estimate_with_optional_timeout(bg: bio.BIOGEME, *, timeout_s: int | None):
    if timeout_s is None:
        return bg.estimate()

    def _on_alarm(signum, frame):  # noqa: ARG001
        raise TimeoutError(f"Biogeme timed out after {timeout_s}s")

    previous = signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(timeout_s)
    try:
        return bg.estimate()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def estimate_biogeme(
    database: db.Database,
    loglike,
    model_name: str,
    *,
    save_html: bool = False,
    out_dir: Path = RESULTS_DIR,
) -> tuple[object, pd.DataFrame]:
    """Estimate with fallback algorithms; optionally write Biogeme HTML to out_dir."""
    iter_path = HERE / f"__{model_name}.iter"
    if iter_path.is_file():
        iter_path.unlink()
    algorithms = ["simple_bounds"] if model_name.startswith("_") else ["simple_bounds", "scipy"]
    last_exc: Exception | None = None
    results = None

    timeout_s = _STEPWISE_FIT_TIMEOUT_S if model_name.startswith("_") else None

    for algo in algorithms:
        try:
            bg = bio.BIOGEME(
                database,
                loglike,
                parameters=str(TOML) if TOML.is_file() else None,
            )
            bg.modelName = model_name
            bg.generate_html = save_html
            if hasattr(bg, "optimization_algorithm"):
                bg.optimization_algorithm = algo
            if hasattr(bg, "saveIterations"):
                bg.saveIterations = not model_name.startswith("_")
            results = _estimate_with_optional_timeout(bg, timeout_s=timeout_s)
            break
        except Exception as exc:  # noqa: BLE001
            last_exc = exc

    if results is None:
        raise RuntimeError(f"Biogeme failed for {model_name}") from last_exc

    est = results.getEstimatedParameters()
    if save_html:
        results.writeHtml()
        _relocate_biogeme_outputs(model_name, out_dir)
    return results, est


def _relocate_biogeme_outputs(model_name: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in (".html",):
        src = HERE / f"{model_name}{suffix}"
        if src.is_file():
            src.replace(out_dir / src.name)
    iter_src = HERE / f"__{model_name}.iter"
    if iter_src.is_file():
        iter_src.unlink()


def lrt_pvalue(ll_full: float, ll_reduced: float, df: int = 1) -> float:
    stat = max(2.0 * (ll_full - ll_reduced), 0.0)
    return float(1.0 - stats.chi2.cdf(stat, df))


def spec_from_cols(cols: list[str]) -> OrderedSpec:
    for col in cols:
        PARAM_LABELS.setdefault(beta_name(col), default_param_label(col))
    return OrderedSpec(predictors=[(c, beta_name(c)) for c in cols])


def joint_spec_from_cols(
    cols: list[str],
    *,
    unify_cols: frozenset[str] | None = None,
    partial_unify: bool = False,
) -> JointOrderedSpec:
    if unify_cols is not None:
        unify = unify_cols
    elif partial_unify:
        unify = _default_unify(cols)
    else:
        unify = frozenset()
    for col in cols:
        register_joint_labels(col)
    return JointOrderedSpec(predictors=list(cols), unify_cols=unify)


def sigma_diagnostics(est: pd.DataFrame, ll_with: float, ll_without: float) -> dict[str, float]:
    pcol = "Rob. p-value" if "Rob. p-value" in est.columns else est.columns[-1]
    if SCALE_PARAM not in est.index:
        return {"sigma": 1.0, "log_sigma": 0.0, "p_wald": 1.0, "p_lrt": 1.0, "on_bound": 0.0}
    r = est.loc[SCALE_PARAM]
    return {
        "log_sigma": float(r["Value"]),
        "sigma": float(np.exp(r["Value"])),
        "p_wald": float(r[pcol]),
        "p_lrt": lrt_pvalue(ll_with, ll_without, df=1),
        "on_bound": float(r.get("Active bound", 0)),
    }


def append_fixed_morikawa_scale(
    est: pd.DataFrame,
    *,
    log_k: float = 0.0,
    note: str = "fixed (normalized)",
) -> pd.DataFrame:
    """Add LOG_MORIKAWA_RATIO row when k is fixed at exp(log_k) and not estimated."""
    if SCALE_PARAM in est.index:
        return est
    row = {col: np.nan for col in est.columns}
    row["Value"] = log_k
    if "Rob. Std err" in est.columns:
        row["Rob. Std err"] = 0.0
    pcol = "Rob. p-value" if "Rob. p-value" in est.columns else est.columns[-1]
    row[pcol] = np.nan
    out = pd.concat([est, pd.DataFrame([row], index=[SCALE_PARAM])])
    out.attrs["scale_fixed"] = note
    return out


def patch_biogeme_html_fixed_scale(
    html_path: Path,
    *,
    log_k: float = 0.0,
) -> None:
    """Insert fixed Morikawa scale into Biogeme HTML (fixed params are omitted by default)."""
    if not html_path.is_file():
        return
    text = html_path.read_text(encoding="utf-8")
    if SCALE_PARAM in text:
        return
    k = float(np.exp(log_k))
    row = (
        f'<tr class=biostyle><td>{SCALE_PARAM}</td>'
        f"<td>{log_k:.3g}</td><td>0</td><td>—</td><td>—</td></tr>\n"
        f'<tr class=biostyle><td colspan=5><i>Fixed: k = {k:.3g} (normalized); '
        f"not estimated (separate β specification).</i></td></tr>\n"
    )
    marker = "<tr class=biostyle><td>TAU_H</td>"
    if marker not in text:
        marker = "</table>\n<h2>Correlation"
        if marker in text:
            text = text.replace(marker, row + marker, 1)
        else:
            return
    else:
        text = text.replace(marker, row + marker, 1)
    html_path.write_text(text, encoding="utf-8")


def fit_neiss(
    df: pd.DataFrame,
    spec: OrderedSpec,
    *,
    model_name: str = "NEISS_ordered_logit",
    save: bool = False,
) -> tuple[object, pd.DataFrame]:
    cols = ["severity_level"] + spec.cols()
    database = _numeric_db(df, cols, model_name)
    loglike = build_neiss_loglike(spec)
    return estimate_biogeme(database, loglike, model_name, save_html=save)


def fit_cpsrms(
    df: pd.DataFrame,
    spec: OrderedSpec,
    *,
    model_name: str = "CPSRMS_ordered_logit",
    save: bool = False,
) -> tuple[object, pd.DataFrame]:
    cols = ["severity_level"] + spec.cols()
    database = _numeric_db(df, cols, model_name)
    loglike = build_cpsrms_loglike(spec)
    return estimate_biogeme(database, loglike, model_name, save_html=save)


def fit_joint(
    df: pd.DataFrame,
    spec: JointOrderedSpec,
    *,
    model_name: str = "Joint_BM_ordered_logit",
    with_scale: bool = True,
    fix_scale_at: float | None = None,
    save: bool = False,
) -> tuple[object, pd.DataFrame]:
    """Joint model: separate β per source + Morikawa σ on police utility."""
    sub = prepare_joint_frame(df, spec)
    database = db.Database(model_name, sub)
    loglike = build_joint_separate_loglike(
        spec, with_scale=with_scale, fix_scale_at=fix_scale_at
    )
    results, est = estimate_biogeme(database, loglike, model_name, save_html=save)
    if fix_scale_at is not None:
        est = append_fixed_morikawa_scale(est, log_k=fix_scale_at)
        if save:
            patch_biogeme_html_fixed_scale(
                RESULTS_DIR / f"{model_name}.html", log_k=fix_scale_at
            )
    return results, est


def fit_joint_pooled(
    df: pd.DataFrame,
    cols: list[str],
    *,
    model_name: str = "Joint_BM_scale_ordered_logit",
    with_scale: bool = True,
    save: bool = False,
) -> tuple[object, pd.DataFrame]:
    """Pooled β + Morikawa μ on police utility (scale identified when β is shared)."""
    spec = spec_from_cols(cols)
    sub = prepare_joint_frame(df, joint_spec_from_cols(cols))
    database = db.Database(model_name, sub)
    loglike = build_joint_pooled_loglike(spec, with_scale=with_scale)
    return estimate_biogeme(database, loglike, model_name, save_html=save)


def scale_lrt_separate_vs_free(
    df: pd.DataFrame,
    cols: list[str],
) -> dict[str, float]:
    """
    Test whether a free Morikawa scale improves fit when β is separate per source.
    Expected: no improvement (p ≈ 1) because μ is not identified.
    """
    spec = joint_spec_from_cols(cols)
    res_fix, _ = fit_joint(df, spec, model_name="_scale_lrt_fix")
    res_free, _ = fit_joint_pooled(df, cols, model_name="_scale_lrt_free", with_scale=True)
    ll_fix = _general_stat(res_fix, "Final log likelihood")
    ll_free = _general_stat(res_free, "Final log likelihood")
    return {
        "ll_separate": ll_fix,
        "ll_pooled_with_mu": ll_free,
        "lrt_p_separate_vs_pooled": lrt_pvalue(ll_free, ll_fix, df=len(cols)),
    }


def save_outputs(model_name: str, results, est: pd.DataFrame, *, notes: str = "") -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pcol = "Rob. p-value" if "Rob. p-value" in est.columns else est.columns[-1]
    n_sig = int((est[pcol] < 0.05).sum())
    est.to_csv(RESULTS_DIR / f"{model_name}_parameters.csv")
    conv = "converged" if results.algorithm_has_converged() else "not converged"
    body = (
        f"Model: {model_name}\n"
        f"N = {int(_general_stat(results, 'Sample size'))}\n"
        f"Parameters = {int(_general_stat(results, 'Number of estimated parameters'))}\n"
        f"Significant at 5% = {n_sig} / {len(est)}\n"
        f"Log-likelihood = {_general_stat(results, 'Final log likelihood'):.6f}\n"
        f"AIC = {_general_stat(results, 'Akaike Information Criterion'):.6f}\n"
        f"BIC = {_general_stat(results, 'Bayesian Information Criterion'):.6f}\n"
        f"Optimization: {conv}\n"
    )
    if notes:
        body += f"\n{notes}\n"
    (RESULTS_DIR / f"{model_name}_fit_summary.txt").write_text(body, encoding="utf-8")


def sig_stars(p: float) -> str:
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def build_joint_pub_table(est: pd.DataFrame, spec: JointOrderedSpec) -> pd.DataFrame:
    """Publication table with separate NEISS and CPSRMS coefficients."""
    pcol = "Rob. p-value" if "Rob. p-value" in est.columns else est.columns[-1]
    lookup = est
    rows: list[dict] = []

    rows.append(
        {
            "Variable": "— Predictors (separate β per source) —",
            "NEISS Coef.": "",
            "NEISS Sig.": "",
            "CPSRMS Coef.": "",
            "CPSRMS Sig.": "",
        }
    )
    for col in spec.predictors:
        label = PARAM_LABELS.get(spec.beta_unified(col), default_param_label(col)).replace(
            " (unified)", ""
        )
        if col in spec.unify_cols:
            r = lookup.loc[spec.beta_unified(col)]
            rows.append(
                {
                    "Variable": f"{label} (unified)",
                    "NEISS Coef.": f"{float(r['Value']):.3f}",
                    "NEISS Sig.": sig_stars(float(r[pcol])),
                    "CPSRMS Coef.": "(same)",
                    "CPSRMS Sig.": "",
                }
            )
        else:
            b_n, b_c = spec.beta_neiss(col), spec.beta_cpsrms(col)
            r_n, r_c = lookup.loc[b_n], lookup.loc[b_c]
            rows.append(
                {
                    "Variable": label,
                    "NEISS Coef.": f"{float(r_n['Value']):.3f}",
                    "NEISS Sig.": sig_stars(float(r_n[pcol])),
                    "CPSRMS Coef.": f"{float(r_c['Value']):.3f}",
                    "CPSRMS Sig.": sig_stars(float(r_c[pcol])),
                }
            )

    if SCALE_PARAM in lookup.index:
        r = lookup.loc[SCALE_PARAM]
        k = float(np.exp(r["Value"]))
        se = float(r.get("Rob. Std err", np.nan))
        is_fixed = se == 0.0 or pd.isna(float(r[pcol]))
        if is_fixed:
            rows.append(
                {
                    "Variable": "— Morikawa variance scale —",
                    "NEISS Coef.": "σ = 1 (fixed)",
                    "NEISS Sig.": "",
                    "CPSRMS Coef.": "log k = 0 (k = 1, normalized)",
                    "CPSRMS Sig.": "",
                }
            )
        else:
            bound = float(r.get("Active bound", 0))
            bound_note = " (on upper bound)" if bound == 1.0 else ""
            rows.append(
                {
                    "Variable": "— Morikawa variance scale —",
                    "NEISS Coef.": "σ = 1 (fixed)",
                    "NEISS Sig.": "",
                    "CPSRMS Coef.": f"log k = {float(r['Value']):.3f} (k = {k:.3f}){bound_note}",
                    "CPSRMS Sig.": sig_stars(float(r[pcol])),
                }
            )
    else:
        rows.append(
            {
                "Variable": "— Morikawa variance scale —",
                "NEISS Coef.": "σ = 1 (fixed)",
                "NEISS Sig.": "",
                "CPSRMS Coef.": "log k = 0 (k = 1, normalized)",
                "CPSRMS Sig.": "",
            }
        )

    th_h = [i for i in lookup.index if str(i).startswith("TAU_H")]
    th_p = [i for i in lookup.index if str(i).startswith("TAU_P")]
    if th_h:
        rows.append(
            {
                "Variable": "— NEISS thresholds —",
                "NEISS Coef.": "",
                "NEISS Sig.": "",
                "CPSRMS Coef.": "",
                "CPSRMS Sig.": "",
            }
        )
        for idx in th_h:
            r = lookup.loc[idx]
            rows.append(
                {
                    "Variable": idx,
                    "NEISS Coef.": f"{float(r['Value']):.3f}",
                    "NEISS Sig.": sig_stars(float(r[pcol])),
                    "CPSRMS Coef.": "",
                    "CPSRMS Sig.": "",
                }
            )
    if th_p:
        rows.append(
            {
                "Variable": "— CPSRMS thresholds —",
                "NEISS Coef.": "",
                "NEISS Sig.": "",
                "CPSRMS Coef.": "",
                "CPSRMS Sig.": "",
            }
        )
        for idx in th_p:
            r = lookup.loc[idx]
            rows.append(
                {
                    "Variable": idx,
                    "NEISS Coef.": "",
                    "NEISS Sig.": "",
                    "CPSRMS Coef.": f"{float(r['Value']):.3f}",
                    "CPSRMS Sig.": sig_stars(float(r[pcol])),
                }
            )
    return pd.DataFrame(rows)


def build_pooled_pub_table(est: pd.DataFrame, spec: OrderedSpec) -> pd.DataFrame:
    """Publication table for pooled-β joint model with Morikawa μ."""
    pcol = "Rob. p-value" if "Rob. p-value" in est.columns else est.columns[-1]
    rows: list[dict] = [{"Variable": "— Pooled predictors —", "Coef.": "", "Sig.": ""}]
    for _, bname in spec.predictors:
        r = est.loc[bname]
        rows.append(
            {
                "Variable": PARAM_LABELS.get(bname, bname),
                "Coef.": f"{float(r['Value']):.3f}",
                "Sig.": sig_stars(float(r[pcol])),
            }
        )
    if SCALE_PARAM in est.index:
        r = est.loc[SCALE_PARAM]
        rows.append({"Variable": "— Morikawa variance scale —", "Coef.": "", "Sig.": ""})
        rows.append(
            {
                "Variable": PARAM_LABELS[SCALE_PARAM],
                "Coef.": f"log k = {float(r['Value']):.3f} (k = {float(np.exp(r['Value'])):.3f})",
                "Sig.": sig_stars(float(r[pcol])),
            }
        )
    for idx in est.index:
        if str(idx).startswith("TAU"):
            r = est.loc[idx]
            rows.append(
                {
                    "Variable": idx,
                    "Coef.": f"{float(r['Value']):.3f}",
                    "Sig.": sig_stars(float(r[pcol])),
                }
            )
    return pd.DataFrame(rows)


def build_heterogeneity_table(
    est_sep: pd.DataFrame,
    spec: JointOrderedSpec,
    est_pool: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compare separate NEISS / CPSRMS β; optional pooled β + μ from scale model."""
    pcol = "Rob. p-value" if "Rob. p-value" in est_sep.columns else est_sep.columns[-1]
    rows: list[dict] = []
    for col in spec.predictors:
        b_n, b_c = spec.beta_neiss(col), spec.beta_cpsrms(col)
        label = PARAM_LABELS.get(b_n, col).replace(" (NEISS)", "")
        r_n, r_c = est_sep.loc[b_n], est_sep.loc[b_c]
        row = {
            "Variable": label,
            "NEISS β": f"{float(r_n['Value']):.3f}",
            "NEISS p": f"{float(r_n[pcol]):.4g}",
            "CPSRMS β": f"{float(r_c['Value']):.3f}",
            "CPSRMS p": f"{float(r_c[pcol]):.4g}",
            "Pooled β (BM)": "",
            "Morikawa σ (BM)": "",
        }
        if est_pool is not None:
            b_pool = beta_name(col)
            if b_pool in est_pool.index:
                row["Pooled β (BM)"] = f"{float(est_pool.loc[b_pool, 'Value']):.3f}"
        rows.append(row)
    if est_pool is not None and SCALE_PARAM in est_pool.index:
        k = float(np.exp(est_pool.loc[SCALE_PARAM, "Value"]))
        p_sig = float(est_pool.loc[SCALE_PARAM, pcol])
        rows.append(
            {
                "Variable": "Morikawa scale (pooled-β model)",
                "NEISS β": "σ = 1",
                "NEISS p": "",
                "CPSRMS β": f"k = {k:.3f}",
                "CPSRMS p": f"{p_sig:.4g}",
                "Pooled β (BM)": "",
                "Morikawa σ (BM)": f"k = {k:.3f}",
            }
        )
    return pd.DataFrame(rows)


def build_pub_table(est: pd.DataFrame, spec: OrderedSpec) -> pd.DataFrame:
    pcol = "Rob. p-value" if "Rob. p-value" in est.columns else est.columns[-1]
    lookup = est
    rows: list[dict] = []

    rows.append({"Variable": "— Predictors —", "Coef.": "", "Sig.": ""})
    for _, bname in spec.predictors:
        r = lookup.loc[bname]
        rows.append(
            {
                "Variable": PARAM_LABELS.get(bname, bname),
                "Coef.": f"{float(r['Value']):.3f}",
                "Sig.": sig_stars(float(r[pcol])),
            }
        )

    th_rows = [idx for idx in lookup.index if str(idx).startswith("TAU")]
    if th_rows:
        rows.append({"Variable": "— Thresholds —", "Coef.": "", "Sig.": ""})
        for idx in th_rows:
            r = lookup.loc[idx]
            rows.append(
                {
                    "Variable": idx,
                    "Coef.": f"{float(r['Value']):.3f}",
                    "Sig.": sig_stars(float(r[pcol])),
                }
            )
    return pd.DataFrame(rows)


def stepwise_joint(
    df: pd.DataFrame,
    candidates: list[str],
    *,
    alpha: float = 0.05,
    sigma_alpha: float = 0.05,
    unify_anchor: str | None = SIGMA_ANCHOR_COL,
    require_sigma: bool | None = None,
) -> tuple[list[str], frozenset[str], list[dict]]:
    """
    Forward stepwise joint model from ASC-only null.

    unify_anchor=None → fully separate β_NEISS / β_CPSRMS (joint separate model).
    unify_anchor='human_related' → partial unify for Morikawa σ identification.

    When require_sigma is True, each step must pass σ LRT and Wald tests.
    Defaults to True for partial unify, False for fully separate.
    """
    if require_sigma is None:
        require_sigma = unify_anchor is not None

    pool = [c for c in candidates if c in df.columns and df[c].dropna().nunique() > 1]
    selected: list[str] = []
    unify: frozenset[str] = frozenset()
    history: list[dict] = []

    null_spec = joint_spec_from_cols([], unify_cols=frozenset())
    null_res, _ = fit_joint(df, null_spec, model_name="_stepwise_null")
    best_ll = _general_stat(null_res, "Final log likelihood")

    history.append(
        {
            "step": 0,
            "added": "",
            "variables": "",
            "unified": "",
            "ll": best_ll,
            "aic": _general_stat(null_res, "Akaike Information Criterion"),
            "lrt_p": np.nan,
            "sigma_p_lrt": np.nan,
            "sigma": np.nan,
        }
    )

    while pool:
        trials: list[tuple[str, float, float, dict]] = []
        for var in pool:
            if _too_correlated(df, selected, var):
                continue
            trial_cols = selected + [var]
            trial_unify = _unify_for_cols(trial_cols, unify_anchor)
            trial_spec = joint_spec_from_cols(trial_cols, unify_cols=trial_unify)
            name = f"_step_{len(trial_cols)}_{var}"
            try:
                res_s, est_s = fit_joint(df, trial_spec, model_name=name, with_scale=True)
                res_0, _ = fit_joint(
                    df, trial_spec, model_name=f"{name}_nosig", with_scale=False
                )
            except Exception:  # noqa: BLE001
                continue

            ll = _general_stat(res_s, "Final log likelihood")
            ll0 = _general_stat(res_0, "Final log likelihood")
            n_new = 1 if var in trial_unify else 2
            p_var = lrt_pvalue(ll, best_ll, df=n_new)
            sig = sigma_diagnostics(est_s, ll, ll0)
            sigma_ok = (
                not require_sigma
                or (sig["p_lrt"] < sigma_alpha and sig["p_wald"] < sigma_alpha)
            )
            if p_var < alpha and sigma_ok:
                trials.append(
                    (
                        var,
                        _general_stat(res_s, "Akaike Information Criterion"),
                        ll,
                        {**sig, "lrt_p": p_var, "unify": trial_unify},
                    )
                )

        if not trials:
            break
        trials.sort(key=lambda t: t[1])
        var, aic, ll, info = trials[0]
        selected.append(var)
        pool.remove(var)
        unify = info["unify"]
        best_ll = ll
        history.append(
            {
                "step": len(selected),
                "added": var,
                "variables": ",".join(selected),
                "unified": ",".join(sorted(unify)),
                "ll": ll,
                "aic": aic,
                "lrt_p": info["lrt_p"],
                "sigma_p_lrt": info["p_lrt"],
                "sigma_p_wald": info["p_wald"],
                "sigma": info["sigma"],
                "sigma_on_bound": info["on_bound"],
            }
        )

    return selected, unify, history


def stepwise_joint_forward(
    df: pd.DataFrame,
    candidates: list[str],
    *,
    alpha: float = 0.05,
    unify_anchor: str | None = None,
    require_sigma: bool = False,
) -> tuple[list[str], frozenset[str], list[dict]]:
    """
    Forward stepwise joint model trying candidates **in listed order**.

    Adds the next variable only if its LRT p-value is below alpha (one-by-one).
    """
    pool = [c for c in candidates if c in df.columns and df[c].dropna().nunique() > 1]
    selected: list[str] = []
    unify: frozenset[str] = frozenset()
    history: list[dict] = []

    null_spec = joint_spec_from_cols([], unify_cols=frozenset())
    null_res, _ = fit_joint(df, null_spec, model_name="_stepwise_null")
    best_ll = _general_stat(null_res, "Final log likelihood")

    history.append(
        {
            "step": 0,
            "added": "",
            "variables": "",
            "unified": "",
            "ll": best_ll,
            "aic": _general_stat(null_res, "Akaike Information Criterion"),
            "lrt_p": np.nan,
            "sigma_p_lrt": np.nan,
            "sigma": np.nan,
        }
    )

    for var in pool:
        if _too_correlated(df, selected, var):
            history.append(
                {
                    "step": len(selected) + 1,
                    "added": var,
                    "variables": ",".join(selected),
                    "unified": ",".join(sorted(unify)),
                    "ll": best_ll,
                    "lrt_p": np.nan,
                    "note": "skipped_correlation",
                }
            )
            continue

        trial_cols = selected + [var]
        trial_unify = _unify_for_cols(trial_cols, unify_anchor)
        trial_spec = joint_spec_from_cols(trial_cols, unify_cols=trial_unify)
        name = f"_step_{len(trial_cols)}_{var}"
        try:
            res_s, est_s = fit_joint(df, trial_spec, model_name=name, with_scale=True)
            res_0, _ = fit_joint(df, trial_spec, model_name=f"{name}_nosig", with_scale=False)
        except Exception as exc:  # noqa: BLE001
            history.append(
                {
                    "step": len(selected) + 1,
                    "added": var,
                    "variables": ",".join(selected),
                    "unified": ",".join(sorted(unify)),
                    "ll": best_ll,
                    "lrt_p": np.nan,
                    "note": f"fit_failed: {exc}",
                }
            )
            continue

        ll = _general_stat(res_s, "Final log likelihood")
        ll0 = _general_stat(res_0, "Final log likelihood")
        n_new = 1 if var in trial_unify else 2
        p_var = lrt_pvalue(ll, best_ll, df=n_new)
        sig = sigma_diagnostics(est_s, ll, ll0)
        sigma_ok = (
            not require_sigma
            or (sig["p_lrt"] < alpha and sig["p_wald"] < alpha)
        )

        if p_var < alpha and sigma_ok:
            selected.append(var)
            unify = trial_unify
            best_ll = ll
            history.append(
                {
                    "step": len(selected),
                    "added": var,
                    "variables": ",".join(selected),
                    "unified": ",".join(sorted(unify)),
                    "ll": ll,
                    "aic": _general_stat(res_s, "Akaike Information Criterion"),
                    "lrt_p": p_var,
                    "sigma_p_lrt": sig["p_lrt"],
                    "sigma_p_wald": sig["p_wald"],
                    "sigma": sig["sigma"],
                    "sigma_on_bound": sig["on_bound"],
                }
            )
        else:
            history.append(
                {
                    "step": len(selected) + 1,
                    "added": var,
                    "variables": ",".join(selected),
                    "unified": ",".join(sorted(unify)),
                    "ll": best_ll,
                    "lrt_p": p_var,
                    "sigma_p_lrt": sig["p_lrt"],
                    "sigma": sig["sigma"],
                    "note": "not_significant",
                }
            )

    return selected, unify, history


def augment_joint_forward(
    df: pd.DataFrame,
    selected: list[str],
    candidates: list[str],
    *,
    alpha: float = 0.05,
    unify_anchor: str | None = None,
) -> tuple[list[str], frozenset[str], list[dict]]:
    """
    Greedy rounds: add any remaining candidate that significantly improves fit.

    Unlike fixed-order forward stepwise, each round picks the best LRT among leftovers.
    """
    chosen = list(selected)
    unify = _unify_for_cols(chosen, unify_anchor)
    pool = [
        c
        for c in candidates
        if c not in chosen and c in df.columns and df[c].dropna().nunique() > 1
    ]
    history: list[dict] = []

    while pool:
        base_spec = joint_spec_from_cols(chosen, unify_cols=unify)
        try:
            res_base, _ = fit_joint(df, base_spec, model_name="_aug_base", with_scale=False)
        except Exception:  # noqa: BLE001
            break
        ll_base = _general_stat(res_base, "Final log likelihood")

        best: tuple[str, float, float, frozenset[str]] | None = None
        for var in pool:
            if _too_correlated(df, chosen, var):
                continue
            trial_cols = chosen + [var]
            trial_unify = _unify_for_cols(trial_cols, unify_anchor)
            name = f"_aug_{var}"
            try:
                res_t, _ = fit_joint(
                    df,
                    joint_spec_from_cols(trial_cols, unify_cols=trial_unify),
                    model_name=name,
                    with_scale=False,
                )
            except Exception:  # noqa: BLE001
                continue
            ll = _general_stat(res_t, "Final log likelihood")
            n_new = 1 if var in trial_unify else 2
            p_var = lrt_pvalue(ll, ll_base, df=n_new)
            if p_var < alpha and (best is None or ll > best[1]):
                best = (var, ll, p_var, trial_unify)

        if best is None:
            break
        var, ll, p_var, trial_unify = best
        chosen.append(var)
        unify = trial_unify
        pool.remove(var)
        history.append(
            {
                "step": len(chosen),
                "added": var,
                "variables": ",".join(chosen),
                "unified": ",".join(sorted(unify)),
                "ll": ll,
                "lrt_p": p_var,
                "note": "augment",
            }
        )

    return chosen, unify, history


def high_correlation_pairs(
    df: pd.DataFrame, candidates: list[str], *, threshold: float = MAX_PREDICTOR_CORR
) -> pd.DataFrame:
    cols = [c for c in candidates if c in df.columns]
    rows: list[dict] = []
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            sub = df[[a, b]].dropna()
            if len(sub) < 10:
                continue
            r = float(sub.corr().iloc[0, 1])
            if abs(r) >= threshold:
                rows.append({"var_a": a, "var_b": b, "r": r, "n": len(sub)})
    if not rows:
        return pd.DataFrame(columns=["var_a", "var_b", "r", "n"])
    return pd.DataFrame(rows).sort_values("r", key=abs, ascending=False)


def stepwise_single_forward(
    df: pd.DataFrame,
    candidates: list[str],
    *,
    source: str,
    alpha: float = 0.05,
) -> tuple[list[str], list[dict]]:
    """Forward stepwise in listed order (one candidate at a time)."""
    fit_fn = fit_neiss if source == "NEISS" else fit_cpsrms
    pool = [c for c in candidates if c in df.columns and df[c].dropna().nunique() > 1]
    selected: list[str] = []
    history: list[dict] = []

    null_spec = spec_from_cols([])
    null_res, _ = fit_fn(df, null_spec, model_name=f"_{source}_null")
    best_ll = _general_stat(null_res, "Final log likelihood")
    history.append({"step": 0, "added": "", "variables": "", "ll": best_ll, "lrt_p": np.nan})

    for var in pool:
        if _too_correlated(df, selected, var):
            history.append(
                {
                    "step": len(selected) + 1,
                    "added": var,
                    "variables": ",".join(selected),
                    "ll": best_ll,
                    "lrt_p": np.nan,
                    "note": "skipped_correlation",
                }
            )
            continue
        trial_spec = spec_from_cols(selected + [var])
        try:
            res, _ = fit_fn(df, trial_spec, model_name=f"_{source}_step_{var}")
        except Exception as exc:  # noqa: BLE001
            history.append(
                {
                    "step": len(selected) + 1,
                    "added": var,
                    "variables": ",".join(selected),
                    "ll": best_ll,
                    "lrt_p": np.nan,
                    "note": f"fit_failed: {exc}",
                }
            )
            continue
        ll = _general_stat(res, "Final log likelihood")
        p_lrt = lrt_pvalue(ll, best_ll, df=1)
        if p_lrt < alpha:
            selected.append(var)
            best_ll = ll
            history.append(
                {
                    "step": len(selected),
                    "added": var,
                    "variables": ",".join(selected),
                    "ll": ll,
                    "lrt_p": p_lrt,
                }
            )
        else:
            history.append(
                {
                    "step": len(selected) + 1,
                    "added": var,
                    "variables": ",".join(selected),
                    "ll": best_ll,
                    "lrt_p": p_lrt,
                    "note": "not_significant",
                }
            )

    return selected, history


def stepwise_single(
    df: pd.DataFrame,
    candidates: list[str],
    *,
    source: str,
    alpha: float = 0.05,
) -> tuple[list[str], list[dict]]:
    """Greedy stepwise: each round adds the best-AIC significant candidate."""
    fit_fn = fit_neiss if source == "NEISS" else fit_cpsrms
    pool = [c for c in candidates if c in df.columns and df[c].dropna().nunique() > 1]
    selected: list[str] = []
    history: list[dict] = []

    null_spec = spec_from_cols([])
    null_res, _ = fit_fn(df, null_spec, model_name=f"_{source}_null")
    best_ll = _general_stat(null_res, "Final log likelihood")
    history.append({"step": 0, "added": "", "variables": "", "ll": best_ll, "lrt_p": np.nan})

    while pool:
        trials: list[tuple[str, float, float]] = []
        for var in pool:
            if _too_correlated(df, selected, var):
                continue
            trial_spec = spec_from_cols(selected + [var])
            try:
                res, _ = fit_fn(df, trial_spec, model_name=f"_{source}_step_{var}")
            except Exception:  # noqa: BLE001
                continue
            ll = _general_stat(res, "Final log likelihood")
            p_lrt = lrt_pvalue(ll, best_ll, df=1)
            aic = _general_stat(res, "Akaike Information Criterion")
            if p_lrt < alpha:
                trials.append((var, ll, aic))

        if not trials:
            break
        trials.sort(key=lambda t: t[2])
        var, ll, _ = trials[0]
        p_lrt = lrt_pvalue(ll, best_ll, df=1)
        selected.append(var)
        pool.remove(var)
        best_ll = ll
        history.append(
            {
                "step": len(selected),
                "added": var,
                "variables": ",".join(selected),
                "ll": ll,
                "lrt_p": p_lrt,
            }
        )

    return selected, history


def positive_event_count(df: pd.DataFrame, col: str, source: str | None = None) -> int:
    """For binary dummies: count of 1s; for other variables: non-null count."""
    sub = df.loc[df["dataset_origin"] == source] if source else df
    series = sub[col].dropna()
    if series.empty:
        return 0
    values = set(series.unique())
    if values.issubset({0, 1}):
        return int((series == 1).sum())
    return len(series)


def filter_sparse_candidates(
    df: pd.DataFrame,
    candidates: list[str],
    *,
    sources: tuple[str, ...] = ("NEISS", "CPSRMS"),
    min_positive: int = MIN_POSITIVE_EVENTS,
) -> tuple[list[str], list[dict]]:
    """Drop binary dummies with too few positive events in any listed source."""
    kept: list[str] = []
    excluded: list[dict] = []
    for col in candidates:
        if col not in df.columns or df[col].dropna().nunique() <= 1:
            excluded.append({"variable": col, "reason": "no_variation"})
            continue
        reasons: list[str] = []
        for src in sources:
            sub = df.loc[df["dataset_origin"] == src, col].dropna()
            if sub.empty:
                reasons.append(f"{src}: no non-missing values")
                continue
            if set(sub.unique()).issubset({0, 1}):
                n_pos = int((sub == 1).sum())
                if n_pos < min_positive:
                    reasons.append(f"{src}: n1={n_pos}<{min_positive}")
        if reasons:
            excluded.append({"variable": col, "reason": "; ".join(reasons)})
        else:
            kept.append(col)
    return kept, excluded


def backward_elimination_single(
    df: pd.DataFrame,
    selected: list[str],
    *,
    source: str,
    alpha: float = 0.05,
) -> tuple[list[str], list[dict]]:
    """Drop predictors whose removal does not significantly worsen fit (LRT p > alpha)."""
    fit_fn = fit_neiss if source == "NEISS" else fit_cpsrms
    chosen = list(selected)
    history: list[dict] = []

    while chosen:
        full_spec = spec_from_cols(chosen)
        full_res, _ = fit_fn(df, full_spec, model_name=f"_{source}_back_full")
        full_ll = _general_stat(full_res, "Final log likelihood")

        drops: list[tuple[str, float, float]] = []
        for var in chosen:
            reduced = [v for v in chosen if v != var]
            red_spec = spec_from_cols(reduced)
            red_res, _ = fit_fn(df, red_spec, model_name=f"_{source}_back_drop_{var}")
            red_ll = _general_stat(red_res, "Final log likelihood")
            p_remove = lrt_pvalue(full_ll, red_ll, df=1)
            drops.append((var, p_remove, red_ll))

        var, p_remove, red_ll = max(drops, key=lambda t: t[1])
        if p_remove <= alpha:
            break

        chosen.remove(var)
        history.append(
            {
                "phase": "backward",
                "dropped": var,
                "variables": ",".join(chosen),
                "ll": red_ll,
                "lrt_p_remove": p_remove,
            }
        )

    return chosen, history


def backward_elimination_joint(
    df: pd.DataFrame,
    selected: list[str],
    *,
    unify_cols: frozenset[str] = frozenset(),
    alpha: float = 0.05,
) -> tuple[list[str], frozenset[str], list[dict]]:
    """Backward LRT trim for joint models with separate betas per source."""
    chosen = list(selected)
    unify = unify_cols
    history: list[dict] = []

    while chosen:
        full_spec = joint_spec_from_cols(chosen, unify_cols=unify)
        full_res, _ = fit_joint(df, full_spec, model_name="_joint_back_full", with_scale=True)
        full_ll = _general_stat(full_res, "Final log likelihood")

        drops: list[tuple[str, float, float]] = []
        for var in chosen:
            reduced = [v for v in chosen if v != var]
            red_spec = joint_spec_from_cols(reduced, unify_cols=unify)
            red_res, _ = fit_joint(
                df, red_spec, model_name=f"_joint_back_drop_{var}", with_scale=True
            )
            red_ll = _general_stat(red_res, "Final log likelihood")
            n_df = 1 if var in unify else 2
            p_remove = lrt_pvalue(full_ll, red_ll, df=n_df)
            drops.append((var, p_remove, red_ll))

        var, p_remove, red_ll = max(drops, key=lambda t: t[1])
        if p_remove <= alpha:
            break

        chosen.remove(var)
        history.append(
            {
                "phase": "backward",
                "dropped": var,
                "variables": ",".join(chosen),
                "ll": red_ll,
                "lrt_p_remove": p_remove,
            }
        )

    return chosen, unify, history


def stepwise_single_pipeline(
    df: pd.DataFrame,
    candidates: list[str],
    *,
    source: str,
    alpha: float = 0.05,
    min_positive: int = MIN_POSITIVE_EVENTS,
) -> tuple[list[str], list[dict], list[dict], list[dict]]:
    """
    Greedy forward stepwise (best AIC each round) then backward LRT elimination.
    Returns (final_predictors, forward_history, backward_history, excluded_candidates).
    """
    pool, excluded = filter_sparse_candidates(
        df, candidates, sources=(source,), min_positive=min_positive
    )
    selected, fwd_hist = stepwise_single(df, pool, source=source, alpha=alpha)
    final, back_hist = backward_elimination_single(df, selected, source=source, alpha=alpha)
    return final, fwd_hist, back_hist, excluded


def stepwise_joint_pipeline(
    df: pd.DataFrame,
    candidates: list[str],
    *,
    alpha: float = 0.05,
    unify_anchor: str | None = None,
    require_sigma: bool = False,
    min_positive: int = MIN_POSITIVE_EVENTS,
) -> tuple[list[str], frozenset[str], list[dict], list[dict], list[dict]]:
    """
    Greedy forward joint stepwise then backward LRT elimination.
    Returns (final_predictors, unify_cols, forward_history, backward_history, excluded).
    """
    pool, excluded = filter_sparse_candidates(
        df, candidates, sources=("NEISS", "CPSRMS"), min_positive=min_positive
    )
    selected, unify, fwd_hist = stepwise_joint(
        df,
        pool,
        alpha=alpha,
        unify_anchor=unify_anchor,
        require_sigma=require_sigma,
    )
    final, unify, back_hist = backward_elimination_joint(
        df, selected, unify_cols=unify, alpha=alpha
    )
    return final, unify, fwd_hist, back_hist, excluded

