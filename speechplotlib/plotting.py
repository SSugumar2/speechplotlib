"""Optional drawings for sighted colleagues, made with ``plot=True``.

Matplotlib is imported only when a drawing is asked for. The figure is stored
on the result as ``result.figure``; nothing here changes the description.
"""

from __future__ import annotations

import numpy as np


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("plot=True needs matplotlib: pip install speechplotlib[plot]") from exc
    return plt


def draw(kind: str, title: str, **kw):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4))
    if kind == "hist":
        ax.hist(kw["x"], bins=kw["edges"])
    elif kind == "kde":
        ax.plot(kw["grid"], kw["density"])
    elif kind == "box":
        groups = kw.get("groups")
        if groups:
            # Tick labels are set separately: boxplot's labels argument was renamed in
            # Matplotlib 3.9 and removed later, so this form works on every version.
            ax.boxplot([g for _, g in groups])
            ax.set_xticks(range(1, len(groups) + 1), [str(k) for k, _ in groups])
        else:
            ax.boxplot(kw["x"])
    elif kind == "violin":
        groups = kw.get("groups")
        data = [g for _, g in groups] if groups else [kw["x"]]
        ax.violinplot(data, showmedians=True)
        if groups:
            ax.set_xticks(range(1, len(groups) + 1), [str(k) for k, _ in groups])
    elif kind == "qq":
        ax.scatter(kw["osm"], kw["osr"], s=8)
        ax.plot(kw["osm"], kw["slope"] * kw["osm"] + kw["intercept"])
        ax.set_xlabel("Normal quantiles")
    elif kind == "ecdf":
        ax.ecdf(kw["x"])
    elif kind in ("scatter", "regression"):
        ax.scatter(kw["x"], kw["y"], s=8, alpha=0.6)
        if kind == "regression":
            xs = np.linspace(np.min(kw["x"]), np.max(kw["x"]), 100)
            ax.plot(xs, kw["intercept"] + kw["slope"] * xs)
        ax.set_xlabel(kw["x_name"])
        ax.set_ylabel(kw["y_name"])
    elif kind == "corr":
        m = kw["matrix"]
        im = ax.imshow(m.to_numpy(), vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(range(len(m.columns)), m.columns, rotation=90)
        ax.set_yticks(range(len(m.index)), m.index)
        if len(m) <= 12:
            for i in range(len(m)):
                for j in range(len(m)):
                    ax.text(j, i, f"{m.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax)
    elif kind == "bar":
        ax.bar(kw["labels"], kw["heights"])
        ax.tick_params(axis="x", rotation=45)
    elif kind == "pie":
        ax.pie(kw["sizes"], labels=kw["labels"], autopct="%1.1f%%")
    elif kind == "line":
        ax.plot(kw["x"], kw["y"])
        ax.set_xlabel(kw["x_name"])
        ax.set_ylabel(kw["y_name"])
    elif kind == "elbow":
        ax.plot(kw["k"], kw["inertia"], marker="o")
        if kw.get("knee") is not None:
            ax.axvline(kw["k"][kw["knee"]], linestyle="--")
        ax.set_xlabel("k")
        ax.set_ylabel("inertia")
    elif kind == "pca":
        idx = np.arange(1, len(kw["ratios"]) + 1)
        ax.bar(idx, kw["ratios"])
        ax.plot(idx, kw["cum"], marker="o")
        ax.set_xlabel("component")
        ax.set_ylabel("share of variance")
    elif kind == "importance":
        ax.barh(kw["names"][::-1], kw["values"][::-1])
    elif kind == "roc":
        ax.plot(kw["fpr"], kw["tpr"], label=f"AUC {kw['auc']:.3f}")
        ax.plot([0, 1], [0, 1], linestyle="--")
        ax.scatter([kw["fpr"][kw["best"]]], [kw["tpr"][kw["best"]]])
        ax.set_xlabel("false positive rate")
        ax.set_ylabel("true positive rate")
        ax.legend()
    elif kind == "residuals":
        ax.scatter(kw["pred"], kw["resid"], s=8, alpha=0.6)
        ax.axhline(0, linestyle="--")
        ax.set_xlabel("predicted")
        ax.set_ylabel("residual")
    ax.set_title(title)
    fig.tight_layout()
    return fig
