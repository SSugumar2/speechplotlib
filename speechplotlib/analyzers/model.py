"""Model charts: elbow method, PCA explained variance, feature importance, ROC curve, residual plot."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from .. import rules
from .. import speech as sp
from ..config import config
from ..result import build


def _maybe_plot(res, plot, kind, **kw):
    if plot:
        from ..plotting import draw

        res.figure = draw(kind, res.title, **kw)
    return res


def _need_sklearn(what: str):
    try:
        import sklearn  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise ImportError(f"{what} needs scikit-learn: pip install speechplotlib[ml]") from exc


def kneedle_scores(xs, ys):
    """Kneedle difference curve (Satopaa and others, 2011): how far each point is from the
    straight line joining the ends, with both axes scaled to 0 to 1. Higher is more knee-like."""
    x = np.asarray(xs, float)
    y = np.asarray(ys, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    xn = (x - x.min()) / np.ptp(x)
    yn = (y - y.min()) / np.ptp(y)
    if y[0] > y[-1]:  # falling curve: compare with the line from (0, 1) to (1, 0)
        return (1 - yn) - xn
    return yn - xn  # rising curve, as for cumulative variance


def kneedle(xs, ys) -> int | None:
    """Index of the knee of a falling, flattening curve, or None when there is none."""
    diff = kneedle_scores(xs, ys)
    if diff is None:
        return None
    i = int(np.argmax(diff))
    return i if diff[i] > 0 else None


def _knee_tie(xs, ys, knee, share=0.95):
    """Other points whose knee score is within 5% of the best: the elbow is not clear-cut."""
    diff = kneedle_scores(xs, ys)
    if diff is None or knee is None:
        return []
    return [i for i in range(len(diff)) if i != knee and diff[i] >= share * diff[knee]]


# ----- elbow ---------------------------------------------------------------------------

def elbow(X=None, *, k=range(1, 11), inertias=None, random_state=0, level=None, plot=False):
    """Describe an elbow plot for choosing the number of clusters.

    Give data ``X`` to fit k-means for each k, or give the ``inertias`` you already have,
    as a list matching ``k`` or a dict of k to inertia.
    """
    if inertias is None:
        if X is None:
            raise ValueError("Give data X, or inertias=[...] with one value per k.")
        _need_sklearn("elbow with data")
        from sklearn.cluster import KMeans

        ks = list(k)
        inertias = [float(KMeans(n_clusters=kk, n_init=10, random_state=random_state).fit(X).inertia_) for kk in ks]
    elif isinstance(inertias, dict):
        ks = list(inertias.keys())
        inertias = [float(v) for v in inertias.values()]
    else:
        ks = list(k)[: len(inertias)]
        inertias = [float(v) for v in inertias]
        if len(ks) != len(inertias):
            raise ValueError("inertias needs one value per k.")
    ks, vals = np.asarray(ks), np.asarray(inertias)
    knee = kneedle(ks, vals)
    drops = -np.diff(vals)
    L = [("brief", f"Elbow plot, k from {ks[0]} to {ks[-1]}.")]
    if knee is None:
        L.append(("brief", f"Inertia goes from {sp.num(vals[0])} at k {ks[0]} to {sp.num(vals[-1])} at k {ks[-1]} with no clear elbow."))
    else:
        kk = ks[knee]
        L.append(("brief", f"Inertia falls from {sp.num(vals[0])} at k {ks[0]} to {sp.num(vals[knee])} at k {kk}, then levels off."))
        shown = [f"{sp.num(drops[i])} from k {ks[i]} to {ks[i + 1]}" for i in range(min(knee, 3))]
        after = drops[knee:]
        text = f"Drop at each step: {sp.join(shown)}"
        if len(after):
            text += f", then {sp.num(after.max())} or less per step"
        L.append(("brief", text + "."))
        ties = _knee_tie(ks, vals, knee)
        if ties:
            both = sorted([knee] + ties)
            L.append(("brief", f"The elbow is not clear-cut: k {sp.join([str(ks[i]) for i in both], 'or')} fit about equally "
                               f"by the Kneedle method, with k {kk} slightly ahead."))
        else:
            L.append(("brief", f"Elbow at k {kk}, by the Kneedle method."))
        total = vals[0] - vals.min()
        if total > 0:
            L.append(("standard", f"By k {kk}, {sp.pct((vals[0] - vals[knee]) / total)} of the total drop is done."))
    L.append(("standard", "Every drop: " + "; ".join(f"k {ks[i]} to {ks[i + 1]}, {sp.num(d)}" for i, d in enumerate(drops)) + "."))
    if np.any(drops < 0):
        L.append(("standard", "Inertia rises at some steps, which k-means randomness can cause; try more starts, n_init."))
    L = [(lv, t) for lv, t in L if t]
    ties = _knee_tie(ks, vals, knee) if knee is not None else []
    facts = {"k": ks.tolist(), "inertia": vals.tolist(), "drops": drops.tolist(),
             "elbow_k": int(ks[knee]) if knee is not None else None,
             "elbow_candidates": sorted(int(ks[i]) for i in ([knee] + ties)) if knee is not None else []}
    gloss = {"inertia": "Inertia is the total squared distance from each point to its cluster centre. It always falls as k grows.",
             "elbow": ("The elbow is where adding clusters stops paying off: before it inertia drops fast, after it slowly. "
                       "The Kneedle method finds it as the point furthest below the straight line joining the ends of the "
                       "curve, with both axes scaled to 0 to 1."),
             "kneedle": ("Kneedle scales both axes to 0 to 1 and picks the k furthest below the straight line joining the "
                         "first and last points. When another k scores within 5% of it, both are named. The result can "
                         "shift with the range of k tried, so try k up to about 10."),
             "largest drop": ("The largest drop is usually the very first step, from 1 to 2 clusters, so it does not mark "
                              "the elbow. The elbow is where the drops level off.")}
    advice = ["Confirm the elbow with silhouette scores, and check the clusters make sense for the problem.",
              "Scale features first, for example with StandardScaler, or the widest-range feature decides the clusters."]
    res = build("elbow", "k-means", facts, L, title="Elbow plot", level=level, glossary=gloss, advice=advice)
    return _maybe_plot(res, plot, "elbow", k=ks, inertia=vals, knee=knee)


# ----- PCA -----------------------------------------------------------------------------

def pca(model=None, *, explained=None, level=None, plot=False):
    """Describe PCA explained variance from a fitted scikit-learn PCA or a list of variance shares."""
    if explained is None:
        if model is None:
            raise ValueError("Give a fitted PCA model, or explained=[...] with each component's share of variance.")
        if not hasattr(model, "explained_variance_ratio_"):
            raise TypeError("The model has no explained_variance_ratio_; fit it first, or pass explained=[...].")
        ratios = np.asarray(model.explained_variance_ratio_, float)
    else:
        ratios = np.asarray(explained, float)
        if ratios.sum() > 1.0001:
            ratios = ratios / ratios.sum()  # variances, not shares
    n = len(ratios)
    cum = np.cumsum(ratios)
    targets = config.thresholds["pca_targets"]
    reach = {}
    for tgt in targets:
        hit = np.where(cum >= tgt - 1e-12)[0]
        reach[tgt] = int(hit[0] + 1) if len(hit) else None
    L = [("brief", f"PCA, {sp.plural(n, 'component')}.")]
    first = f"First component explains {sp.pct(ratios[0])}"
    if n > 1:
        first += f", first two {sp.pct(cum[1])}"
    L.append(("brief", first + "."))
    # Group the targets reached by the same number of components: "2 components reach 80%, 90% and 95%".
    by_count: dict = {}
    for tgt, c in reach.items():
        if c:
            by_count.setdefault(c, []).append(sp.pct(tgt))
    parts = [f"{sp.plural(c, 'component')} {'reaches' if c == 1 else 'reach'} {sp.join(tgts)}" for c, tgts in by_count.items()]
    if parts:
        L.append(("brief", sp.sentence("; ".join(parts))))
    unreached = [sp.pct(tgt) for tgt, c in reach.items() if c is None]
    if unreached:
        L.append(("brief", f"These components together explain {sp.pct(cum[-1])}, short of {sp.join(unreached)}."))
    knee = kneedle(np.arange(1, n + 1), ratios) if n >= 3 else None
    if knee is not None:
        L.append(("standard", f"Scree elbow at component {knee + 1}: after it each component adds little."))
    L.append(("standard", "Each component: " + "; ".join(f"{i + 1}, {sp.pct(r)}" for i, r in enumerate(ratios[:12]))
              + ("." if n <= 12 else f"; and {n - 12} more.")))
    L = [(lv, t) for lv, t in L if t]
    facts = {"n_components": n, "explained": ratios.tolist(), "cumulative": cum.tolist(),
             "components_for": {f"{int(k * 100)}%": v for k, v in reach.items()},
             "scree_elbow": knee + 1 if knee is not None else None}
    advice = []
    if ratios[0] >= 0.9:
        advice.append("One component explains almost everything. If features were not scaled, it may only follow the "
                      "feature with the largest numbers; refit after StandardScaler to check.")
    if reach.get(0.9):
        advice.append(f"Keeping {reach[0.9]} components keeps 90% of the variance; check model accuracy with that number before going lower.")
    gloss = {"explained variance": ("Each principal component's explained variance is the share of the total spread in the "
                                    "data that it captures. They add up to 100% over all components."),
             "cumulative": "Cumulative variance is the running total: how much the first n components explain together.",
             "scree elbow": "The scree elbow is where the share per component stops falling fast, found with the Kneedle method."}
    res = build("pca", "explained variance", facts, L, title="PCA explained variance", level=level,
                glossary=gloss, advice=advice or ["Nothing here needs fixing."])
    return _maybe_plot(res, plot, "pca", ratios=ratios, cum=cum)


# ----- feature importance --------------------------------------------------------------

def importance(model=None, feature_names=None, *, values=None, level=None, plot=False):
    """Describe feature importance from a fitted model, or from ``values``.

    Uses ``feature_importances_`` (tree models) or ``coef_`` (linear models). ``values`` can
    be a dict, a Series with feature names as index, or a list with ``feature_names``.
    """
    source = "values"
    signed = None
    model_name = None
    if values is None:
        if model is None:
            raise ValueError("Give a fitted model, or values=... with one importance per feature.")
        model_name = type(model).__name__
        if hasattr(model, "feature_importances_"):
            raw = np.asarray(model.feature_importances_, float)
            source = "importance"
        elif hasattr(model, "coef_"):
            coef = np.asarray(model.coef_, float)
            if coef.ndim == 2 and coef.shape[0] > 1:
                raw = np.abs(coef).mean(axis=0)
                source = "mean absolute coefficient over classes"
            else:
                signed = coef.ravel()
                raw = np.abs(signed)
                source = "coefficient"
        else:
            raise TypeError(f"{model_name} has neither feature_importances_ nor coef_. Pass values=... instead, "
                            "for example from sklearn.inspection.permutation_importance.")
        if feature_names is None:
            feature_names = getattr(model, "feature_names_in_", None)
        if feature_names is None:
            feature_names = [f"feature {i}" for i in range(len(raw))]
        s = pd.Series(raw, index=[str(f) for f in feature_names])
    else:
        if isinstance(values, dict):
            s = pd.Series(values, dtype=float)
        elif isinstance(values, pd.Series):
            s = values.astype(float)
        else:
            if feature_names is None:
                raise ValueError("Give feature_names with a list of values.")
            s = pd.Series(np.asarray(values, float), index=[str(f) for f in feature_names])
        if (s < 0).any():
            signed = s.to_numpy()
            s = s.abs()
            source = "absolute value"
    if len(s) == 0:
        raise ValueError("No features to describe.")
    sign_map = dict(zip(s.index, signed)) if signed is not None else None
    s = s.sort_values(ascending=False, kind="mergesort")
    total = float(s.sum())
    shares = s / total if total > 0 else s * 0
    cum = shares.cumsum()
    t = config.thresholds
    n80 = int(np.searchsorted(cum.to_numpy(), t["importance_cumulative"] - 1e-12) + 1)
    near_zero = list(shares.index[shares < t["importance_near_zero"]])

    def item(k):
        if sign_map is not None:
            return f"{k} {sp.num(sign_map[k])}"
        return f"{k} {sp.num(s[k])}"

    what = "Coefficients" if source in ("coefficient",) else "Feature importance"
    origin = f" from {model_name}" if model_name else ""
    L = [("brief", f"{what}{origin}, {sp.plural(len(s), 'feature')}.")]
    top = list(s.index[: config.max_items])
    if source == "coefficient":
        L.append(("brief", f"Largest in size: {sp.join([item(k) for k in top])}."))
    else:
        L.append(("brief", f"Top {len(top)}: {sp.join([item(k) for k in top])}, together {sp.pct(shares.iloc[:len(top)].sum())}."))
    if len(s) > 1:
        L.append(("brief", f"{sp.plural(n80, 'feature')} {'makes' if n80 == 1 else 'make'} up {sp.pct(t['importance_cumulative'])} of the total."))
        L.append(("brief", f"Lowest: {item(s.index[-1])}."))
    if near_zero:
        L.append(("standard", f"{sp.plural(len(near_zero), 'feature')} near zero, under {sp.pct(t['importance_near_zero'])} of the total: "
                              f"{sp.capped(near_zero, where='.table')}."))
    if source == "coefficient":
        pos = [k for k in s.index if sign_map[k] > 0]
        neg = [k for k in s.index if sign_map[k] < 0]
        L.append(("standard", f"Positive, pushing the prediction up: {sp.capped(pos) or 'none'}. Negative: {sp.capped(neg) or 'none'}."))
        L.append(("standard", "Coefficient size depends on each feature's units; compare them only if features were scaled."))
    L.append(("standard", "All, largest first: " + "; ".join(f"{k} {sp.pct(v)}" for k, v in shares.head(15).items())
              + ("." if len(s) <= 15 else f"; and {len(s) - 15} more, see .table.")))
    L.append(("full", f"Source: {source}."))
    facts = {"n_features": len(s), "source": source, "model": model_name, "top": top,
             "features_for_80pct": n80, "near_zero": near_zero,
             "importance": {k: float(v) for k, v in s.items()}, "shares": {k: float(v) for k, v in shares.items()}}
    advice = []
    if near_zero:
        advice.append("Near-zero features can usually be dropped; confirm the score does not fall without them.")
    if source == "importance":
        advice.append("Tree importance favours features with many distinct values and splits credit between correlated "
                      "features; permutation importance on held-out data is a fairer check.")
    gloss = {"importance": ("Importance shows how much a model relied on each feature. For tree models it is the total "
                            "reduction in impurity from splits on that feature, scaled to add up to 1."),
             "share": "A feature's share is its importance divided by the total of all features."}
    res = build("importance", model_name or "features", facts, L, title=f"{what}{origin}", level=level,
                glossary=gloss, advice=advice or ["Nothing here needs fixing."], extras={"table": s})
    return _maybe_plot(res, plot, "importance", names=list(s.index), values=s.to_numpy())


# ----- ROC -----------------------------------------------------------------------------

def roc_points(y_true, y_score, pos_label=None):
    """False and true positive rates at every threshold, highest threshold first."""
    y = np.asarray(y_true)
    score = np.asarray(y_score, float)
    if y.shape[0] != score.shape[0]:
        raise ValueError("y_true and y_score need the same length.")
    if score.ndim != 1:
        raise ValueError("y_score needs one score per case: the probability of the positive class, "
                         "for example model.predict_proba(X)[:, 1].")
    labels = np.unique(y[~pd.isna(y)])
    if len(labels) != 2:
        raise ValueError(f"ROC needs exactly two classes; found {len(labels)}. For more classes, describe one class against the rest.")
    if pos_label is None:
        pos_label = labels.max()
    pos = (y == pos_label)
    order = np.argsort(-score, kind="mergesort")
    s_sorted, p_sorted = score[order], pos[order]
    distinct = np.where(np.diff(s_sorted))[0]
    idx = np.r_[distinct, len(s_sorted) - 1]
    tps = np.cumsum(p_sorted)[idx]
    fps = (idx + 1) - tps
    P, N = pos.sum(), (~pos).sum()
    tpr = np.r_[0, tps / P]
    fpr = np.r_[0, fps / N]
    thr = np.r_[np.inf, s_sorted[idx]]
    return fpr, tpr, thr, int(P), int(N), pos_label


def roc(y_true, y_score, *, pos_label=None, level=None, plot=False):
    """Describe a ROC curve for a binary classifier from true labels and scores."""
    fpr, tpr, thr, P, N, pos_label = roc_points(y_true, y_score, pos_label)
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    j = tpr - fpr
    best = int(np.argmax(j))
    band = rules.auc_band(auc)
    L = [("brief", f"ROC curve, {sp.plural(P + N, 'case')}, {sp.integer(P)} positive, class {pos_label}."),
         ("brief", f"AUC {sp.num(auc)}, {band}.")]
    if auc < 0.5:
        L.append(("brief", "Below chance: the scores may be reversed, with high scores meaning the other class."))
    L.append(("brief", f"Best threshold by Youden's J: {sp.num(thr[best])}, true positive rate {sp.num(tpr[best])} "
                       f"at false positive rate {sp.num(fpr[best])}."))

    def tpr_at(f):
        return float(np.interp(f, fpr, tpr))

    L.append(("standard", f"At a false positive rate of 0.1, the true positive rate is {sp.num(tpr_at(0.1))}; at 0.2, {sp.num(tpr_at(0.2))}."))
    reach90 = np.where(tpr >= 0.9)[0]
    if len(reach90):
        i = int(reach90[0])
        L.append(("standard", f"To catch 90% of positives, accept a false positive rate of {sp.num(fpr[i])}, threshold {sp.num(thr[i])}."))
    L.append(("full", f"Gini coefficient {sp.num(2 * auc - 1)}. {sp.plural(len(thr) - 1, 'distinct threshold')}."))
    facts = {"auc": auc, "band": band, "n": P + N, "n_positive": P, "n_negative": N, "pos_label": pos_label,
             "best_threshold": float(thr[best]), "best_tpr": float(tpr[best]), "best_fpr": float(fpr[best]),
             "youden_j": float(j[best]), "gini": 2 * auc - 1}
    gloss = {"auc": ("AUC, the area under the ROC curve, is the chance that a random positive case gets a higher score "
                     "than a random negative one. 0.5 is chance, 1 is perfect. Bands, Hosmer and Lemeshow: 0.9 outstanding, "
                     "0.8 excellent, 0.7 acceptable, below that weak."),
             "true positive rate": "The true positive rate, or recall, is the share of real positives the model catches.",
             "false positive rate": "The false positive rate is the share of real negatives wrongly flagged as positive.",
             "youden's j": "Youden's J is the true positive rate minus the false positive rate; its highest point balances the two."}
    advice = ["Pick the threshold by the cost of each mistake, not only by Youden's J.",
              "With rare positives, also check the precision-recall curve; ROC can look good while precision is low."]
    if P / (P + N) < config.thresholds["imbalance"]:
        advice.insert(0, f"Only {sp.pct(P / (P + N))} of cases are positive, so precision matters: check it before trusting the AUC.")
    res = build("roc", f"class {pos_label}", facts, L, title="ROC curve", level=level, glossary=gloss, advice=advice,
                extras={"curve": pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thr}), "tpr_at": tpr_at})
    return _maybe_plot(res, plot, "roc", fpr=fpr, tpr=tpr, best=best, auc=auc)


# ----- residuals -----------------------------------------------------------------------

def residuals(y_true, y_pred, *, level=None, plot=False):
    """Describe a residual plot for a regression model: actual minus predicted against predicted."""
    yt = np.asarray(y_true, float).ravel()
    yp = np.asarray(y_pred, float).ravel()
    if len(yt) != len(yp):
        raise ValueError("y_true and y_pred need the same length.")
    keep = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[keep], yp[keep]
    n = len(yt)
    if n < 3:
        return build("residuals", "model", {"n": n}, [("brief", "Too few points to describe residuals.")], level=level)
    e = yt - yp
    mean, sd = float(e.mean()), float(e.std(ddof=1))
    mae, rmse = float(np.mean(np.abs(e))), float(np.sqrt(np.mean(e ** 2)))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1 - float(np.sum(e ** 2)) / ss_tot if ss_tot > 0 else float("nan")
    t = config.thresholds
    # Spread against predicted values (Breusch-Pagan, Koenker form).
    if np.ptp(yp) > 0 and np.std(e ** 2) > 0:
        rc = np.corrcoef(yp, e ** 2)[0, 1]
        bp_p = float(stats.chi2.sf(n * rc ** 2, 1))
        spread_trend = float(stats.spearmanr(yp, np.abs(e))[0])
    else:
        bp_p, spread_trend = float("nan"), float("nan")
    # Curve left in the residuals: is a squared term in the predictions significant?
    curve_p = float("nan")
    if n >= 10 and np.ptp(yp) > 0:
        z = (yp - yp.mean()) / yp.std()
        X = np.column_stack([np.ones(n), z, z ** 2])
        beta, *_ = np.linalg.lstsq(X, e, rcond=None)
        res_ = e - X @ beta
        dof = n - 3
        s2 = res_ @ res_ / dof
        cov = s2 * np.linalg.inv(X.T @ X)
        tval = beta[2] / math.sqrt(cov[2, 2]) if cov[2, 2] > 0 else 0.0
        curve_p = float(2 * stats.t.sf(abs(tval), dof))
    dw = float(np.sum(np.diff(e) ** 2) / np.sum(e ** 2)) if np.sum(e ** 2) > 0 else float("nan")
    zres = (e - mean) / sd if sd > 0 else np.zeros(n)
    big = np.where(np.abs(zres) > t["residual_z"])[0]
    big = big[np.argsort(-np.abs(zres[big]))]

    L = [("brief", f"Residuals, actual minus predicted, {sp.plural(n, 'point')}.")]
    # A mean that is only floating-point noise is spoken as 0.
    mean_text = "0" if sd > 0 and abs(mean) < 1e-9 * sd else sp.num(mean)
    if sd > 0 and abs(mean) < t["residual_bias"] * sd:
        L.append(("brief", f"Centred on zero: mean {mean_text}, against a spread of {sp.num(sd)}."))
    else:
        side = "under-predicts" if mean > 0 else "over-predicts"
        L.append(("brief", f"Not centred on zero: mean {sp.num(mean)}, so the model {side} on average; spread {sp.num(sd)}."))
    if not math.isnan(bp_p) and bp_p < t["normality_alpha"]:
        word = "grows" if spread_trend > 0 else "shrinks"
        L.append(("brief", f"Spread {word} with the predicted value, Breusch-Pagan {sp.pvalue(bp_p)}: heteroscedastic."))
    elif not math.isnan(bp_p):
        L.append(("brief", f"Spread is steady across predicted values, Breusch-Pagan {sp.pvalue(bp_p)}."))
    if not math.isnan(curve_p) and curve_p < t["normality_alpha"]:
        L.append(("brief", f"Residuals curve against the predicted values, {sp.pvalue(curve_p)}: a pattern the model misses."))
    else:
        L.append(("brief", "No curve left in the residuals."))
    if len(big):
        L.append(("brief", f"{sp.plural(len(big), 'residual')} beyond {sp.num(t['residual_z'])} standard deviations; largest {sp.num(e[big[0]])}."))
    L.append(("standard", f"Mean absolute error {sp.num(mae)}, root mean squared error {sp.num(rmse)}, R-squared {sp.num(r2)}."))
    L.append(("standard", f"Residuals run {sp.range_text(e.min(), e.max())}; half lie between {sp.num(np.percentile(e, 25))} and {sp.num(np.percentile(e, 75))}."))
    if 3 <= n <= t["shapiro_max_n"] and sd > 0:
        sw = float(stats.shapiro(e).pvalue)
        L.append(("full", f"Residual normality, Shapiro-Wilk {sp.pvalue(sw)}: {rules.normal_verdict(sw)}."))
    L.append(("full", f"Durbin-Watson {sp.num(dw)}, in the order given; near 2 means no autocorrelation, which matters only for ordered data such as time."))
    facts = {"n": n, "mean": mean, "std": sd, "mae": mae, "rmse": rmse, "r2": r2, "bp_p": bp_p,
             "curve_p": curve_p, "durbin_watson": dw, "n_large": int(len(big))}
    advice = []
    if not (sd > 0 and abs(mean) < t["residual_bias"] * sd):
        advice.append("The model is biased: check for a missing intercept, a shifted target or a data leak between train and test.")
    if not math.isnan(bp_p) and bp_p < t["normality_alpha"]:
        advice.append("Uneven spread: try predicting the log of the target, or a model that handles it, and use robust intervals.")
    if not math.isnan(curve_p) and curve_p < t["normality_alpha"]:
        advice.append("The curve means a non-linear effect is missed: add transformed features or try a tree-based model.")
    if len(big):
        advice.append("Look at the largest residuals: data errors, or a kind of case the model has not learned.")
    gloss = {"residual": "A residual is the actual value minus the predicted value. Positive means the model predicted too low.",
             "heteroscedastic": "Heteroscedastic means the residual spread changes with the predicted value; Breusch-Pagan p below 0.05 means it does.",
             "rmse": "Root mean squared error is the typical size of a mistake, in the target's units, weighting big mistakes more.",
             "mae": "Mean absolute error is the average size of a mistake, in the target's units."}
    res = build("residuals", "model", facts, L, title="Residual plot", level=level, glossary=gloss,
                advice=advice or ["The residuals show no warning signs."],
                extras={"residuals": e, "large": pd.DataFrame({"actual": yt[big], "predicted": yp[big], "residual": e[big]})})
    return _maybe_plot(res, plot, "residuals", pred=yp, resid=e)
