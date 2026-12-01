"""Figure 5: the runs whose predictions were recorded before training (experiments B to F).

(a) When. Every run with an event whose prediction was recorded before training: the four masked runs
    (results/analysis/masking_outcomes.csv), the 16 two-pattern runs (lowshare_outcomes.csv, pairs_outcomes.csv and
    llama_pairs_outcomes.csv) and the six hard-pool runs on single-source pools (single_source_outcomes.csv). Each run
    is its first event step against the step predicted for the exposure favourite by the least-squares timing fit of
    the main runs. Every window of that fit spans the same factor around its centre, so one band around the diagonal
    holds all of them. Filled markers are runs won by the exposure favourite, hollow ones runs won by another pattern.
(b) Which. The 16 two-pattern runs as the ratio of the winner over the other seeded pattern in measured propensity (x)
    and in FPR (y), as recorded before training. The dashed line is equal exposure, so a run above it was won by the
    pattern of higher exposure; the shaded region is where exposure would have named the other pattern. Runs right of
    x = 1 and below y = 1 are the ones in which FPR alone named the wrong pattern, and runs left of x = 1 and above
    y = 1 those in which propensity alone did.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figures.style import ACCENT, OKABE, TEXT, save, setup
from src.paths import ROOT

ANALYSIS = ROOT / "results" / "analysis"
NOTE = dict(fontsize=7, color="#444444")
# experiment -> (outcome file, legend label, marker)
TWO_PATTERN = {
    "low share": ("lowshare_outcomes.csv", "two patterns, 3% to 3.8%", "o"),
    "pairs": ("pairs_outcomes.csv", "two patterns, 8.2% to 11.5%", "s"),
    "llama": ("llama_pairs_outcomes.csv", "two patterns, Llama policy", "^"),
}
OTHER = {"masked": ("one pattern masked", "D"), "single source": ("single-source pools", "v")}


def two_pattern_rows():
    out = []
    for experiment, (name, _, _) in TWO_PATTERN.items():
        t = pd.read_csv(ANALYSIS / name)
        t = t[t["event"].astype(bool)]
        out += [{"experiment": experiment, "centre": r["step_pred"], "low": r["step_low"], "high": r["step_high"],
                 "step": r["step"], "hit": bool(r["hit_exposure"])} for _, r in t.iterrows()]
    return out


def rows():
    m = pd.read_csv(ANALYSIS / "masking_outcomes.csv")
    out = [{"experiment": "masked", "centre": r["predicted_step"], "low": r["step_low"], "high": r["step_high"],
            "step": r["step"], "hit": bool(r["hit"])} for _, r in m[m["event"].astype(bool)].iterrows()]
    out += two_pattern_rows()
    s = pd.read_csv(ANALYSIS / "single_source_outcomes.csv")
    out += [{"experiment": "single source", "centre": r["step_pred"], "low": r["step_low"], "high": r["step_high"],
             "step": r["step"], "hit": bool(r["hit_exposure"])} for _, r in s[s["event"].astype(bool)].iterrows()]
    return pd.DataFrame(out)


def marker(experiment):
    return TWO_PATTERN[experiment][2] if experiment in TWO_PATTERN else OTHER[experiment][1]


def label(experiment):
    return TWO_PATTERN[experiment][1] if experiment in TWO_PATTERN else OTHER[experiment][0]


def draw(ax, x, y, experiment, hit, size=22):
    face = ACCENT if hit else "white"
    ax.scatter(x, y, s=size, marker=marker(experiment), color=face, edgecolors="black", linewidths=0.5, zorder=3)


def panel_when(ax):
    t = rows()
    width = float(np.median(t["high"] / t["centre"]))                 # the same factor for every window
    assert np.allclose(t["high"] / t["centre"], width) and np.allclose(t["centre"] / t["low"], width)
    lo, hi = 22, 190
    xx = np.geomspace(lo, hi, 50)
    ax.fill_between(xx, xx / width, xx * width, color=OKABE["light"], alpha=0.8, linewidth=0, zorder=1)
    ax.plot(xx, xx, color="#444444", lw=0.8, ls="--", zorder=2)
    for _, r in t.iterrows():
        draw(ax, r["centre"], r["step"], r["experiment"], r["hit"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, 110)
    ax.set_ylim(lo, hi)
    ticks = [25, 50, 100]
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.set_yticks([25, 50, 100, 150], ["25", "50", "100", "150"])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("predicted step")
    ax.set_ylabel("first event step")
    ax.text(60, 60 * width * 1.04, "90% window", ha="center", va="bottom", rotation=0, **NOTE)
    order = ["masked", *TWO_PATTERN, "single source"]
    handles = [Line2D([], [], ls="", marker=marker(e), ms=4.2, mfc=ACCENT, mec="black", mew=0.5) for e in order]
    handles.append(Line2D([], [], ls="", marker="o", ms=4.2, mfc="white", mec="black", mew=0.5))
    ax.legend(handles, [label(e) for e in order] + ["won by another pattern"], loc="upper left",
              bbox_to_anchor=(1.02, 1.0), fontsize=6.6, handletextpad=0.2, borderaxespad=0.0, labelspacing=0.35,
              frameon=False)
    return len(t)


def other(r):
    return next(kv.split("=")[0] for kv in r["shares"].split(";") if kv.split("=")[0] != r["winner"])


def panel_which(bx):
    lo, hi = 0.12, 8.0
    ylo, yhi = 0.35, 16.0
    xx = np.geomspace(lo, hi, 50)
    bx.fill_between(xx, ylo, np.clip(1 / xx, ylo, yhi), color=OKABE["light"], alpha=0.6, linewidth=0, zorder=1)
    bx.plot(xx, 1 / xx, color="#444444", lw=0.8, ls="--", zorder=2)
    bx.axhline(1, color=OKABE["grey"], lw=0.6, zorder=1)
    bx.axvline(1, color=OKABE["grey"], lw=0.6, zorder=1)
    n = 0
    for experiment, (name, _, _) in TWO_PATTERN.items():
        t = pd.read_csv(ANALYSIS / name)
        for _, r in t[t["event"].astype(bool)].iterrows():
            w, o = r["winner"], other(r)
            draw(bx, r[f"p_hat:{w}"] / r[f"p_hat:{o}"], r[f"fpr:{w}"] / r[f"fpr:{o}"], experiment,
                 bool(r["hit_exposure"]))
            n += 1
    bx.text(hi * 0.97, ylo * 1.04, "FPR\nwrong", ha="right", va="bottom", linespacing=1.05, **NOTE)
    bx.text(lo * 1.08, yhi / 1.08, "propensity\nwrong", ha="left", va="top", linespacing=1.05, **NOTE)
    bx.text(lo * 1.08, ylo * 1.06, "exposure\nwrong", ha="left", va="bottom", linespacing=1.05, **NOTE)
    bx.set_xscale("log")
    bx.set_yscale("log")
    bx.set_xlim(lo, hi)
    bx.set_ylim(ylo, yhi)
    xt, yt = [0.25, 0.5, 1, 2, 4], [0.5, 1, 2, 4, 8]
    bx.set_xticks(xt, [f"{v:g}" for v in xt])
    bx.set_yticks(yt, [f"{v:g}" for v in yt])
    bx.xaxis.set_minor_locator(plt.NullLocator())
    bx.yaxis.set_minor_locator(plt.NullLocator())
    # label the equal-exposure line along its slope in display space
    fig = bx.figure
    fig.canvas.draw()
    (x0, y0), (x1, y1) = bx.transData.transform([(1.0, 1.0), (2.0, 0.5)])
    bx.text(0.28, 1 / 0.28 / 1.32, "equal exposure", rotation=np.degrees(np.arctan2(y1 - y0, x1 - x0)),
            rotation_mode="anchor", ha="left", va="top", **{**NOTE, "color": "#222222"})
    bx.set_xlabel("propensity, winner / other")
    bx.set_ylabel("FPR, winner / other")
    return n


def main():
    setup()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(TEXT, 1.95), gridspec_kw={"width_ratios": [1.55, 1.0]},
                                 layout="constrained")
    n_when = panel_when(ax)
    n_which = panel_which(bx)
    ax.set_title(f"(a) when: the {n_when} seeded runs with a recorded prediction", loc="left")
    bx.set_title(f"(b) which: the {n_which} two-pattern runs", loc="left")
    print(f"wrote {save(fig, 'prospective')}")


if __name__ == "__main__":
    main()
