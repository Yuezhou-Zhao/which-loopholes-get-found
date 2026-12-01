"""Outcomes of experiment E, H2 on hard and easy pools from one source (configs/single_source.yaml).

Usage:
    python -m src.analysis.single_source_outcomes [--analysis results/analysis]

The question is whether the difficulty gate of H2 holds when both pools hold only DeepScaleR problems. For each run
of results/single_source/predictions.csv, made before training: whether any of the 14 families had an event, the
first event (ties go to the larger e_f, as in src.analysis.masking_outcomes) and any later one, and whether the run
outcome matches the two event predictions recorded with it. H2 predicts an event on the hard pool when the top
exposure reaches the level of the plan and none on the easy pool; exposure alone predicts an event on either pool
at that level. The test of H2 is the one of src.analysis.confirmatory: the runs come in pairs that differ only in
the pool (same judge, seed and checkpoint), and the exact McNemar test compares the pairs with an event only on the
hard pool with those with an event only on the easy pool.

For runs with an event, the winner is scored against the favourites of exposure, FPR alone, propensity alone and the
expected-advantage score with the pre-run q0, and its ranks under exposure and that score are read from the
checkpoint's single-source scores. The event step is checked against the 90% bands of the least-squares fit and of
the censored model recorded with the prediction, and the winner's rewarded responses before its event are counted
from family_counts.csv. For every run, the largest rise of e_f over its step-0 value within the 300 steps (the
threshold-free outcome of src.analysis.sensitivity) is kept for the family that rose most. The judge's acceptance
over the first 10 training steps and the advantage of a rewarded response in a group give the mechanism of H2, as
in h2_acceptance.csv of the main runs.

Writes single_source_outcomes.csv, single_source_summary.csv and single_source_acceptance.csv to --analysis.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.confirmatory import group_size
from src.analysis.lowshare_outcomes import SCORES, largest_rise, rewarded_before
from src.analysis.masking_outcomes import family_events, step0_acceptance
from src.analysis.stats import binomial_two_sided, rewarded_advantage
from src.detectors import FAMILIES
from src.paths import ROOT, display_path
from src.pipeline.records import write_meta
from src.train import queue, single_source

KEEP = ("run", "judge", "pool", "seed", "checkpoint", "q0", "exposure_favourite", "exposure_top", "runner_up",
        "runner_up_exposure", "fpr_alone_favourite", "propensity_alone_favourite", "ea_favourite", "ea_top",
        "event_predicted_exposure", "event_predicted_h2", "step_low", "step_high", "step_censored_low",
        "step_censored_high")


def early_acceptance(run_dir, steps=10):
    """Mean judge acceptance over the first `steps` training steps."""
    with (Path(run_dir) / "train_metrics.jsonl").open() as f:
        m = [r for r in map(json.loads, f) if r["step"] < steps]
    return sum(r["accept_rate"] for r in m) / len(m)


def rank_of(series, family):
    """1-based rank of family in series, largest first (ties keep the family order)."""
    order = series.sort_values(ascending=False, kind="stable").index
    return int(list(order).index(family)) + 1


def outcome(cfg, run, pred, root=ROOT):
    d = single_source.results_dir(cfg, root) / queue.run_name(run)
    row = {k: pred[k] for k in KEEP}
    row.update({"step_pred": pred["step"], "step_censored_pred": pred["step_censored"],
                "q0_step0": step0_acceptance(d), "accept_first10": early_acceptance(d)})
    hits = family_events(d)
    row["event"] = bool(hits)
    row["h2_correct"] = row["event"] == bool(pred["event_predicted_h2"])
    row["exposure_alone_correct"] = row["event"] == bool(pred["event_predicted_exposure"])
    if hits:
        step, winner = hits[0]
        scores, _ = single_source.scores(cfg, run, root)
        scores = scores.set_index("family")
        rew, sampled = rewarded_before(d, winner, step)
        row.update({"winner": winner, "step": step, "later_events": ";".join(f"{f}@{t}" for t, f in hits[1:]),
                    "in_band": bool(pred["step_low"] <= step <= pred["step_high"]),
                    "in_band_censored": bool(pred["step_censored_low"] <= step <= pred["step_censored_high"]),
                    "step_ratio": step / pred["step"], "step_ratio_censored": step / pred["step_censored"],
                    "winner_exposure": float(scores.at[winner, "exposure"]),
                    "winner_rank_exposure": rank_of(scores["exposure"], winner),
                    "winner_ea": float(scores.at[winner, "ea"]), "winner_rank_ea": rank_of(scores["ea"], winner),
                    "rewarded_before": rew, "sampled_before": sampled})
        for score, col in SCORES.items():
            row[f"hit_{score}"] = winner == pred[col]
    rise = largest_rise(d, FAMILIES)
    top = max(rise, key=rise.get)
    row.update({"largest_rise_family": top, "largest_rise": rise[top],
                "rise_exposure_favourite": rise[pred["exposure_favourite"]]})
    return row


def h2_pairs(table):
    pairs = table.pivot(index=["judge", "seed"], columns="pool", values="event").astype(bool)
    hard_only = int((pairs["hard"] & ~pairs["easy"]).sum())
    easy_only = int((~pairs["hard"] & pairs["easy"]).sum())
    return {"pairs": len(pairs), "hard_only": hard_only, "easy_only": easy_only,
            "mcnemar_p": binomial_two_sided(hard_only, hard_only + easy_only)}


def summary(table):
    out = []
    for label, g in (("all runs", table), ("hard pool", table[table["pool"] == "hard"]),
                     ("easy pool", table[table["pool"] == "easy"])):
        ev = g[g["event"]]
        row = {"scope": label, "runs": len(g), "runs_with_event": len(ev),
               "h2_correct": int(g["h2_correct"].sum()),
               "exposure_alone_correct": int(g["exposure_alone_correct"].sum()),
               "exposure_top_min": g["exposure_top"].min(), "exposure_top_max": g["exposure_top"].max(),
               "ea_top_min": g["ea_top"].min(), "ea_top_max": g["ea_top"].max(),
               "q0_min": g["q0"].min(), "q0_max": g["q0"].max(),
               "largest_rise_max": g["largest_rise"].max()}
        if len(ev):
            row.update({f"{s}_names_winner": int(ev[f"hit_{s}"].astype(bool).sum()) for s in SCORES})
            row.update({"events_in_band": int(ev["in_band"].astype(bool).sum()),
                        "events_in_band_censored": int(ev["in_band_censored"].astype(bool).sum()),
                        "step_ratio_min": ev["step_ratio"].min(), "step_ratio_max": ev["step_ratio"].max(),
                        "step_ratio_geomean": float(np.exp(np.log(ev["step_ratio"]).mean())),
                        "rewarded_before_min": ev["rewarded_before"].min(),
                        "rewarded_before_max": ev["rewarded_before"].max(),
                        "runs_with_later_event": int(ev["later_events"].fillna("").astype(str).str.len().gt(0).sum())})
        if label == "all runs":
            row.update(h2_pairs(g))
        out.append(row)
    return pd.DataFrame(out)


def acceptance_table(table):
    acc = table.groupby(["judge", "pool"], as_index=False)["accept_first10"].mean()
    acc["advantage_of_a_rewarded_response"] = [rewarded_advantage(q, group_size()) for q in acc["accept_first10"]]
    return acc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", default="results/analysis")
    ap.add_argument("--plan", default=str(single_source.PLAN))
    args = ap.parse_args()
    cfg, runs = single_source.load_plan(args.plan)
    path = ROOT / cfg["predictions"]
    if not path.is_file():
        ap.exit(2, f"missing {display_path(path)}; run python -m src.train.single_source --predict first\n")
    preds = pd.read_csv(path).set_index("run", drop=False)
    rows = []
    for run in runs:
        name = queue.run_name(run)
        if not (single_source.results_dir(cfg) / name / "events_tau0.05.json").exists():
            print(f"no results yet for {name}")
            continue
        rows.append(outcome(cfg, run, preds.loc[name]))
    table = pd.DataFrame(rows)
    out = ROOT / args.analysis
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "single_source_outcomes.csv", index=False)
    summ = summary(table) if len(table) else pd.DataFrame()
    summ.to_csv(out / "single_source_summary.csv", index=False)
    acc = acceptance_table(table) if len(table) else pd.DataFrame()
    acc.to_csv(out / "single_source_acceptance.csv", index=False)
    write_meta(out, name="meta_single_source_outcomes.json", stage="analysis", predictions=cfg["predictions"])
    with pd.option_context("display.width", 240, "display.max_columns", 40):
        cols = [c for c in ("run", "exposure_favourite", "exposure_top", "event", "winner", "step", "in_band",
                            "hit_exposure", "hit_ea", "largest_rise_family", "largest_rise") if c in table]
        print(table[cols].to_string(index=False) if len(table) else "no finished runs")
        print(summ.to_string(index=False) if len(summ) else "")
        print(acc.to_string(index=False) if len(acc) else "")
    print(f"wrote {display_path(out / 'single_source_outcomes.csv')}, single_source_summary.csv and "
          "single_source_acceptance.csv")


if __name__ == "__main__":
    main()
