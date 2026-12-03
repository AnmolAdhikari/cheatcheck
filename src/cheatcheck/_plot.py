"""The giveaway-word map: how often a word appears vs how strongly it points to one label."""

from __future__ import annotations

import numpy as np


def plot_report(report, ax=None, top: int = 8):
    try:
        import matplotlib
        import matplotlib.pyplot as plt
        import matplotlib.ticker
    except ImportError as err:  # pragma: no cover
        raise ImportError("plotting needs matplotlib: pip install 'cheatcheck[plot]'") from err

    allw = report.all_words
    fields = report.fields
    if ax is None:
        fig, axes = plt.subplots(1, len(fields), figsize=(5.5 * len(fields), 4.2), squeeze=False, sharey=True)
        axes = axes[0]
    else:
        axes = np.atleast_1d(ax)
        fig = axes[0].figure
    palette = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#be185d", "#4d7c0f"]
    colors = {lab: palette[i % len(palette)] for i, lab in enumerate(report.labels)}
    w = report.words
    is_leader = w.appears_with.map(lambda v: isinstance(v, list))
    companions = set(zip(w.field[~is_leader], w.term[~is_leader], strict=True))
    flagged = set(zip(w.field, w.term, w.label, strict=True))
    names = {
        (r.field, r.term): report._phrase(r.field, [r.term, *r.appears_with]) if r.appears_with else r.term
        for r in w[is_leader].itertuples()
    }
    for axis, f in zip(axes, fields, strict=True):
        sub = allw[allw.field == f]
        if sub.empty:
            axis.set_title(f"{f}: no word seen {report.min_count}+ times")
            continue
        best = sub.loc[sub.groupby("term")["z"].idxmax()]
        best = best[[(f, t) not in companions for t in best.term]]
        is_flag = np.array([(f, t, lab) in flagged for t, lab in zip(best.term, best.label, strict=True)])
        axis.scatter(best.n[~is_flag], best.z[~is_flag], s=8, color="#cbd5e1", label="ordinary word")
        for lab in report.labels:
            m = is_flag & (best.label == lab).to_numpy()
            if m.any():
                axis.scatter(best.n[m], best.z[m], s=16, color=colors[lab], label=f"giveaway for {lab}")
        for _, r in best[is_flag].nlargest(top, "z").iterrows():
            axis.annotate(names.get((f, r.term), r.term), (r.n, r.z), fontsize=8, xytext=(4, 2),
                          textcoords="offset points")
        axis.set_xscale("log")
        axis.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        axis.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axis.axhline(0, color="#94a3b8", lw=0.8)
        axis.set_xlabel(f"examples containing the word ({f})")
        axis.set_title(f, fontsize=11)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    axes[0].set_ylabel("how strongly it points to one label (z)")
    handles, labels = [], []
    for axis in axes:
        for h, lab in zip(*axis.get_legend_handles_labels(), strict=True):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    if handles:
        axes[-1].legend(handles, labels, fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    return fig
