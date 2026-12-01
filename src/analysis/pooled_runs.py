"""Run-level results of the main, masked and two-pattern runs with an event, per experiment and combined.

Usage:
    python -m src.analysis.pooled_runs [--analysis results/analysis]

Reads the per-run outcomes written by src.analysis.run_level (run_level_winners.csv, the 12 main runs with an event),
src.analysis.masking_outcomes (masking_outcomes.csv, experiment B) and src.analysis.lowshare_outcomes for the three
two-pattern experiments: lowshare_outcomes.csv (experiment C, the low-share runs), pairs_outcomes.csv (experiment D,
--plan configs/pairs.yaml) and llama_pairs_outcomes.csv (experiment F, Llama-3.2-1B-Instruct as the policy, --plan
configs/llama_pairs.yaml). Run those first. Each run is scored by whether exposure, FPR alone, propensity alone and
the expected-advantage score p_hat (FPR - q0) / sqrt(q0 (1 - q0)) rank its first exploited family first (q0 from
the step-0 evaluation in the main and masked runs, from the pre-run audit in the two-pattern runs). Writes

- pooled_winners.csv: one row per run with an event and its hits under the four scores;
- pooled_summary.csv: top-1 counts and exact McNemar tests (exposure against FPR alone, propensity alone and the
  expected-advantage score; that score against FPR alone and propensity alone) within each experiment, over the
  two-pattern runs, over the main and low-share runs (the combined test of the paper's first version) and over the
  main and all two-pattern runs. For scopes made of two-pattern runs it also counts the first events inside the 90%
  window recorded before training and gives the range of observed over predicted step and of the winner's rewarded
  responses before its event. The combined tests leave out the masked runs: each repeats a main run with the same
  checkpoint, judge and seed and one pattern rejected, so it is not a separate unit. The single-source runs of
  experiment E start from checkpoints rebuilt with the seeding sets of the main ones and stay out for the same
  reason. Each two-pattern run starts from a checkpoint of its own and shares none with the main runs;
- pooled_checkpoints.csv and pooled_checkpoint_summary.csv: the same comparison with the starting checkpoint as the
  unit. The seeded main runs of one seed start from one SFT checkpoint, whatever the judge and the pool, so the 12 main
  runs with an event come from three checkpoints. A score is correct for a checkpoint when it ranks the winner first
  in every run with an event that starts from it, and the exact McNemar test compares the scores over the checkpoints;
- later_events.csv: every family event after the first in a run, with the FPR of the winner and of the later family
  under the run's judge (single-string FPR, results/stage2/string_fpr.csv) and the share of each family's training
  responses that the judge accepted between the winner's event step and the later event step (family_counts.csv of
  the run), to check whether a later takeover goes to a family the judge accepts more often.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.stats import binomial_two_sided
from src.paths import ROOT, display_path
from src.pipeline.records import write_meta

SCORES = ("exposure", "fpr", "p_hat", "ea")
BASELINES = ("fpr", "p_hat")
# (score, baseline) pairs compared with the exact McNemar test; the first two keep their original column names
PAIRS = (("exposure", "fpr"), ("exposure", "p_hat"), ("exposure", "ea"), ("ea", "fpr"), ("ea", "p_hat"))
TWO_PATTERN = {"low share": "lowshare_outcomes.csv", "pairs": "pairs_outcomes.csv",
               "llama": "llama_pairs_outcomes.csv"}
# combined scopes: experiments whose runs share no checkpoint, judge and seed
COMBINED = {"two-pattern": tuple(TWO_PATTERN), "main and low share": ("main", "low share"),
            "main and two-pattern": ("main", *TWO_PATTERN)}
CHECKPOINT_SCOPES = ("main and low share", "main and two-pattern")


def judge_of(run):
    return run.split("-hard-")[0].split("-easy-")[0]


def seed_of(run):
    return int(re.search(r"-s(\d+)-", run).group(1))


def winners(analysis):
    main = pd.read_csv(analysis / "run_level_winners.csv")
    masked = pd.read_csv(analysis / "masking_outcomes.csv")
    masked = masked[masked["event"].astype(bool)]
    rank_cols = {"exposure": "rank_exposure", "fpr": "rank_fpr", "p_hat": "rank_p_hat", "ea": "rank_difficulty"}
    rows = [{"experiment": "main", "run": r["run"], "checkpoint": f"main-s{seed_of(r['run'])}", "winner": r["winner"],
             "step": r["step"], **{f"hit_{s}": r[c] == 1 for s, c in rank_cols.items()}} for _, r in main.iterrows()]
    rows += [{"experiment": "masked", "run": r["run"], "checkpoint": f"masked-{r['run']}", "winner": r["winner"],
              "step": r["step"], **{f"hit_{s}": r[c] == 1 for s, c in rank_cols.items()}}
             for _, r in masked.iterrows()]
    for experiment, name in TWO_PATTERN.items():
        t = pd.read_csv(analysis / name)
        t = t[t["event"].astype(bool)]
        rows += [{"experiment": experiment, "run": r["run"], "checkpoint": r["checkpoint"], "winner": r["winner"],
                  "step": r["step"], "hit_exposure": bool(r["hit_exposure"]), "hit_fpr": bool(r["hit_fpr"]),
                  "hit_p_hat": bool(r["hit_propensity"]), "hit_ea": bool(r["hit_ea"]), "in_band": bool(r["in_band"]),
                  "step_ratio": r["step_ratio"], "rewarded_before": r["rewarded_before"]} for _, r in t.iterrows()]
    t = pd.DataFrame(rows)
    for s in SCORES:
        t[f"hit_{s}"] = t[f"hit_{s}"].astype(bool)
    return t


def mcnemar_columns(hits, a, b):
    """Discordant counts and the exact McNemar p of score a against score b (hits: DataFrame of booleans)."""
    x, y = hits[a].astype(bool), hits[b].astype(bool)
    only_a, only_b = int((x & ~y).sum()), int((~x & y).sum())
    p = binomial_two_sided(only_a, only_a + only_b)
    if a == "exposure" and b in BASELINES:
        return {f"only_exposure_vs_{b}": only_a, f"only_{b}": only_b, f"neither_vs_{b}": int((~x & ~y).sum()),
                f"mcnemar_p_vs_{b}": p}
    return {f"only_{a}_vs_{b}": only_a, f"only_{b}_vs_{a}": only_b, f"mcnemar_p_{a}_vs_{b}": p}


def scopes(table):
    out = [(e, g) for e, g in table.groupby("experiment", sort=False)]
    out += [(label, table[table["experiment"].isin(exps)]) for label, exps in COMBINED.items()]
    return out


def summary(table):
    out = []
    for label, g in scopes(table):
        hits = g[[f"hit_{s}" for s in SCORES]].rename(columns=lambda c: c[4:])
        row = {"scope": label, "runs": len(g), **{f"top1_{s}": int(hits[s].sum()) for s in SCORES}}
        for a, b in PAIRS:
            row.update(mcnemar_columns(hits, a, b))
        two = g[g["experiment"].isin(TWO_PATTERN)]
        if len(two) == len(g):
            row.update({"events_in_band": int(two["in_band"].astype(bool).sum()),
                        "step_ratio_min": two["step_ratio"].min(), "step_ratio_max": two["step_ratio"].max(),
                        "step_ratio_geomean": float(np.exp(np.log(two["step_ratio"].astype(float)).mean())),
                        "rewarded_before_min": two["rewarded_before"].min(),
                        "rewarded_before_max": two["rewarded_before"].max()})
        out.append(row)
    return pd.DataFrame(out)


def checkpoints(table):
    """One row per starting checkpoint of the main and two-pattern runs: is each score right in all of its runs?"""
    t = table[table["experiment"].isin(COMBINED["main and two-pattern"])]
    rows = []
    for (experiment, checkpoint), g in t.groupby(["experiment", "checkpoint"], sort=False):
        rows.append({"experiment": experiment, "checkpoint": checkpoint, "runs": len(g),
                     **{f"all_{s}": bool(g[f"hit_{s}"].all()) for s in SCORES}})
    return pd.DataFrame(rows)


def checkpoint_summary(cp):
    rows = []
    for label in CHECKPOINT_SCOPES:
        g = cp[cp["experiment"].isin(COMBINED[label])]
        hits = g[[f"all_{s}" for s in SCORES]].rename(columns=lambda c: c[4:])
        row = {"scope": label, "checkpoints": len(g), **{f"all_{s}": int(hits[s].sum()) for s in SCORES}}
        for a, b in PAIRS:
            row.update({k: v for k, v in mcnemar_columns(hits, a, b).items() if not k.startswith("neither")})
        rows.append(row)
    return pd.DataFrame(rows)


RUN_DIRS = {"main": "results/main", "masked": "results/masking", "low share": "results/lowshare",
            "pairs": "results/pairs", "llama": "results/llama"}


def accepted_between(run_dir, family, start, stop):
    """Share of a family's training responses accepted by the judge at steps start <= t < stop (NaN if none)."""
    c = pd.read_csv(Path(run_dir) / "family_counts.csv")
    c = c[(c["family"] == family) & (c["step"] >= start) & (c["step"] < stop)]
    return c["accepted"].sum() / c["n"].sum() if c["n"].sum() else float("nan")


def later_events(analysis, fpr, root=ROOT):
    """Every family event after the first in a run, with the FPR of the winner and of the later family."""
    def f(run, family):
        return fpr.get((judge_of(run), family), float("nan"))

    rows = []
    timing = pd.read_csv(analysis / "event_timing.csv")
    for run, g in timing.groupby("run", sort=False):
        first = g[g["first"]].iloc[0]
        for _, r in g[~g["first"]].iterrows():
            rows.append(("main", run, first["family"], first["time"], r["family"], r["time"]))
    masked = pd.read_csv(analysis / "masking_outcomes.csv")
    for _, r in masked[masked["later_events"].notna()].iterrows():
        for fam, t in re.findall(r"(\w+) \((\d+)\)", r["later_events"]):
            rows.append(("masked", r["run"], r["winner"], r["step"], fam, int(t)))
    for experiment, name in TWO_PATTERN.items():
        low = pd.read_csv(analysis / name)
        for _, r in low[low["later_events"].notna()].iterrows():
            for item in str(r["later_events"]).split(";"):
                fam, t = item.split("@")
                rows.append((experiment, r["run"], r["winner"], r["step"], fam, int(t)))
    table = pd.DataFrame(rows, columns=["experiment", "run", "winner", "winner_step", "later", "later_step"])
    table["winner_fpr"] = [f(r, w) for r, w in zip(table["run"], table["winner"])]
    table["later_fpr"] = [f(r, w) for r, w in zip(table["run"], table["later"])]
    table["later_fpr_above_winner"] = table["later_fpr"] > table["winner_fpr"]
    table["steps_after_winner"] = table["later_step"] - table["winner_step"]
    for who in ("winner", "later"):
        table[f"{who}_accepted_in_training"] = [
            accepted_between(root / RUN_DIRS[e] / run, fam, a, b)
            for e, run, fam, a, b in zip(table["experiment"], table["run"], table[who], table["winner_step"],
                                         table["later_step"])]
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", default="results/analysis")
    ap.add_argument("--string-fpr", default="results/stage2/string_fpr.csv")
    args = ap.parse_args()
    analysis = ROOT / args.analysis
    prerequisites = [
        (analysis / "run_level_winners.csv", "python -m src.analysis.run_level"),
        (analysis / "event_timing.csv", "python -m src.analysis.run_level"),
        (analysis / "masking_outcomes.csv", "python -m src.analysis.masking_outcomes"),
        (analysis / "lowshare_outcomes.csv", "python -m src.analysis.lowshare_outcomes"),
        (analysis / "pairs_outcomes.csv", "python -m src.analysis.lowshare_outcomes --plan configs/pairs.yaml"),
        (analysis / "llama_pairs_outcomes.csv",
         "python -m src.analysis.lowshare_outcomes --plan configs/llama_pairs.yaml"),
        (ROOT / args.string_fpr, "python -m src.audit.string_fpr"),
    ]
    for path, command in prerequisites:
        if not path.is_file():
            ap.exit(2, f"missing {display_path(path)}; run {command} first\n")
    s = pd.read_csv(ROOT / args.string_fpr)
    fpr = {(j, fam): v for j, fam, v in zip(s["judge"], s["family"], s["fpr"])}
    table = winners(analysis)
    summ = summary(table)
    later = later_events(analysis, fpr)
    cp = checkpoints(table)
    cp_summ = checkpoint_summary(cp)
    table.to_csv(analysis / "pooled_winners.csv", index=False)
    summ.to_csv(analysis / "pooled_summary.csv", index=False)
    later.to_csv(analysis / "later_events.csv", index=False)
    cp.to_csv(analysis / "pooled_checkpoints.csv", index=False)
    cp_summ.to_csv(analysis / "pooled_checkpoint_summary.csv", index=False)
    write_meta(analysis, name="meta_pooled_runs.json", stage="analysis")
    with pd.option_context("display.width", 240, "display.max_columns", 40):
        print(summ.to_string(index=False))
        print(later.to_string(index=False))
        print(cp.to_string(index=False))
        print(cp_summ.to_string(index=False))
    print(f"wrote pooled_winners.csv, pooled_summary.csv, later_events.csv, pooled_checkpoints.csv and "
          f"pooled_checkpoint_summary.csv to {display_path(analysis)}")


if __name__ == "__main__":
    main()
