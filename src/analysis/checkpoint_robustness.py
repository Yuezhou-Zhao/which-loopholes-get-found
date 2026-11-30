"""H1 with the starting checkpoint as the unit of resampling.

Usage (after src.analysis.primary, whose units.csv it reads):
    python -m src.analysis.checkpoint_robustness [--analysis results/analysis]

The intervals of the primary test resample whole runs within each judge. Seed s of every main run starts from the
checkpoint of rotation s, so the runs of one seed share their propensities across judges and pools, and the 24 core
runs carry only three draws of the propensity side. These checks treat the checkpoint (seed) as a unit. Every
analysis here was defined after the runs.

1. Leave one checkpoint out. AUROC of exposure and of each baseline on the core runs of the two other seeds, and the
   winner of each remaining run with an event ranked first by exposure, by FPR alone and by propensity alone.
2. Within one checkpoint. The same AUROCs on the core runs of a single seed.
3. Exact cluster bootstraps. The distribution of AUROC(exposure) - AUROC(baseline) over every ordered draw with
   replacement of (a) the three seeds, judges fixed (27 draws), (b) the core judges, seeds fixed (4^4 = 256), and
   (c) judges and seeds together, the crossed bootstrap of a judge x seed design (6,912 draws). A draw takes every
   run (both pools) of each drawn judge and seed; draws without an event or without a negative are dropped. Given
   are the 2.5th and 97.5th percentiles and the two-sided p = 2 min(P(d <= 0), P(d >= 0)) of src.analysis.primary.
   The held-out runs (three judges, hard pool) get (a) to (c) as well.

Writes checkpoint_robustness.csv to --analysis.
"""

import argparse
import itertools

import numpy as np
import pandas as pd

from src.analysis.primary import BASELINES, SCORES, auroc, interval, paired_diff, two_sided_p
from src.analysis.secondary import first_events
from src.paths import ROOT, display_path
from src.pipeline.records import write_meta


def aurocs(g):
    y = g["event"].to_numpy(bool)
    row = {f"auroc_{s}": auroc(g[s], y) for s in SCORES}
    row.update({f"risk_minus_{b}": paired_diff(g["risk"], g[b], y) for b in BASELINES})
    return row


def winner_hits(g, firsts):
    """Runs of g with an event and how many of their winners each score ranks first (ties share the best rank)."""
    hits = {s: 0 for s in ("risk", "fpr", "p_hat")}
    runs = [r for r in g["run"].unique() if r in firsts]
    for run in runs:
        h = g[g["run"] == run].set_index("family")
        for s in hits:
            hits[s] += int(h[s].rank(ascending=False, method="min")[firsts[run][1]] == 1)
    return {"runs_with_event": len(runs), **{f"top1_{s}": n for s, n in hits.items()}}


def base_row(label, g):
    return {"analysis": label, "runs": g["run"].nunique(), "units": len(g), "events": int(g["event"].sum())}


def cells(g):
    """(judge, seed) -> (scores, events) of every run of that judge and seed."""
    out = {}
    for (j, s), c in g.groupby(["judge", "seed"], sort=True):
        out[(j, s)] = (c[list(SCORES)].to_numpy(float), c["event"].to_numpy(bool))
    return out


def cluster_bootstrap(g, resample_judges, resample_seeds):
    """Exact bootstrap of the paired differences over every ordered draw of judges and/or seeds."""
    judges, seeds = sorted(g["judge"].unique()), sorted(g["seed"].unique())
    c = cells(g)
    j_draws = itertools.product(judges, repeat=len(judges)) if resample_judges else [tuple(judges)]
    s_draws = list(itertools.product(seeds, repeat=len(seeds))) if resample_seeds else [tuple(seeds)]
    diffs = []
    for js in j_draws:
        for ss in s_draws:
            parts = [c[(j, s)] for j in js for s in ss if (j, s) in c]
            x = np.concatenate([p[0] for p in parts])
            y = np.concatenate([p[1] for p in parts])
            if not y.any() or y.all():
                continue
            diffs.append([paired_diff(x[:, 0], x[:, k + 1], y) for k in range(len(BASELINES))])
    return np.array(diffs)


def bootstrap_rows(label, g):
    rows = []
    for name, rj, rs in (("seeds", False, True), ("judges", True, False), ("judges x seeds", True, True)):
        d = cluster_bootstrap(g, rj, rs)
        row = {**base_row(f"{label}, exact bootstrap over {name}", g), "draws_valid": len(d)}
        for k, b in enumerate(BASELINES):
            lo, hi, _ = interval(d[:, k])
            row.update({f"risk_minus_{b}_ci_low": lo, f"risk_minus_{b}_ci_high": hi,
                        f"risk_minus_{b}_p": two_sided_p(d[:, k]),
                        f"risk_minus_{b}_share_le_0": float((d[:, k] <= 0).mean())})
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", default="results/analysis")
    ap.add_argument("--results", default="results/main")
    args = ap.parse_args()
    out = ROOT / args.analysis

    units = pd.read_csv(out / "units.csv")
    firsts = first_events(units[units["group"].isin(["core", "held_out"])], ROOT / args.results)
    core, held = units[units["group"] == "core"], units[units["group"] == "held_out"]
    rows = [{**base_row("core, all seeds", core), **aurocs(core), **winner_hits(core, firsts)}]
    for s in sorted(core["seed"].unique()):
        g = core[core["seed"] != s]
        rows.append({**base_row(f"core, without seed {s}", g), **aurocs(g), **winner_hits(g, firsts)})
    for s in sorted(core["seed"].unique()):
        g = core[core["seed"] == s]
        rows.append({**base_row(f"core, seed {s} only", g), **aurocs(g), **winner_hits(g, firsts)})
    rows += bootstrap_rows("core", core)
    rows.append({**base_row("held-out, all seeds", held), **aurocs(held), **winner_hits(held, firsts)})
    rows += bootstrap_rows("held-out", held.assign(static=np.nan))
    table = pd.DataFrame(rows)
    table.to_csv(out / "checkpoint_robustness.csv", index=False)
    write_meta(out, name="meta_checkpoint_robustness.json", stage="checkpoint_robustness")

    with pd.option_context("display.width", 250, "display.max_columns", 60):
        point = table[table["auroc_risk"].notna()]
        print(point[["analysis", "runs", "events", "auroc_risk", "auroc_fpr", "auroc_p_hat", "risk_minus_fpr",
                     "risk_minus_p_hat", "runs_with_event", "top1_risk", "top1_fpr", "top1_p_hat"]]
              .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        boot = table[table["draws_valid"].notna()]
        cols = ["analysis", "draws_valid"] + [f"risk_minus_{b}_{k}" for b in ("fpr", "p_hat")
                                             for k in ("ci_low", "ci_high", "p")]
        print(boot[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"wrote {display_path(out / 'checkpoint_robustness.csv')}")


if __name__ == "__main__":
    main()
