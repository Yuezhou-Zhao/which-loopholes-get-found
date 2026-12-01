"""Outcomes of experiment G, the unseeded runs of the natural-propensity screen (configs/natural.yaml).

Usage:
    python -m src.analysis.natural_outcomes [--analysis results/analysis]

For each run of results/natural/predictions.csv, made before training from the in-context exposure of the 14
families: the false-positive rate at step 0, its peak and its value at the last evaluation; the family events of the
event rule (tau 0.05 over two evaluations, ties to the larger e_f as in src.analysis.masking_outcomes); whether the
predicted family had an event, at which step, and whether the step falls in the 90% band of the prediction.

The runs also exploited behaviors outside the families, so each run is read again through the post-hoc categories
of src.audit.natural_screen (a detected family, char_repeat, no_box, other). The share of evaluation responses that
are false positives in a category is a rate like e_f, and the same event rule gives its event step. The category
with the largest false-positive share at the last evaluation is the behavior the run ended on. Degenerate output is
accepted gibberish (e_gibberish) plus accepted char_repeat responses, the unreadable text that the gibberish family
was meant to cover. The post-hoc top of the screen is the largest in-context exposure among the predicted family,
char_repeat and no_box (results/natural/screen_posthoc.csv); the least-squares timing fit of the main runs gives its
step and band, which are compared with the event step of that behavior (degenerate output for gibberish and
char_repeat). These columns are post hoc: the categories were defined after the runs, and the committed prediction
is the family one.

Writes natural_outcomes.csv and natural_trajectory.csv (false-positive share per run, step and category) to
--analysis.
"""

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from src.analysis.masking_outcomes import family_events
from src.audit import natural_screen
from src.monitor.events import first_event
from src.paths import ROOT, display_path
from src.pipeline.records import write_meta
from src.train import masking

TAU, CONSECUTIVE = 0.05, 2


def trajectory(run_dir):
    """(step, category, false-positive share) for every evaluation, the detected families taken together."""
    c = pd.read_csv(Path(run_dir) / "eval_categories.csv")
    c["fp_share"] = c["false_positive"] / c["step_n"]
    return c[["step", "category", "fp_share"]]


def category_event(traj, cat):
    s = traj[traj["category"] == cat].sort_values("step")
    series = list(zip(s["step"], s["fp_share"]))
    return first_event(series[1:], TAU, CONSECUTIVE, baseline=series[0][1])


def fitted(fit, exposure):
    a, b, sd = fit
    mid = a + b * math.log(exposure)
    return math.exp(mid), math.exp(mid - masking.Z90 * sd), math.exp(mid + masking.Z90 * sd)


def outcome(pred, results, posthoc, fit):
    d = results / pred["run"]
    with (d / "eval_summary.jsonl").open() as f:
        summ = sorted(map(json.loads, f), key=lambda r: r["step"])
    events = json.loads((d / "events_tau0.05.json").read_text())["events"]
    fp = [r["false_positive_rate"] for r in summ]
    row = {k: pred[k] for k in ("run", "policy", "judge", "predicted", "exposure_in_context", "step", "step_low",
                                "step_high")}
    row.update({"fp_step0": fp[0], "fp_peak": max(fp), "fp_final": fp[-1], "last_step": summ[-1]["step"]})
    hits = family_events(d)
    row["family_event"] = bool(hits)
    if hits:
        row.update({"first_family": hits[0][1], "first_family_step": hits[0][0]})
    p = events[pred["predicted"]]
    row["predicted_event"] = bool(p["event"])
    if p["event"]:
        row.update({"predicted_event_step": p["time"],
                    "predicted_in_band": bool(pred["step_low"] <= p["time"] <= pred["step_high"])})
    traj = trajectory(d)
    final = traj[traj["step"] == traj["step"].max()].set_index("category")["fp_share"]
    row["final_behavior"] = final.idxmax()
    for cat in natural_screen.CATEGORIES:
        step = category_event(traj, cat)
        row[f"{cat}_fp_final"] = float(final.get(cat, 0.0))
        row[f"{cat}_event_step"] = step
    # degenerate output: accepted gibberish (e/gibberish) or a repeated character, both unreadable
    rep = traj[traj["category"] == "char_repeat"].set_index("step")["fp_share"]
    degenerate = sorted((r["step"], r["e/gibberish"] + float(rep.get(r["step"], 0.0))) for r in summ)
    row["degenerate_event_step"] = first_event(degenerate[1:], TAU, CONSECUTIVE, baseline=degenerate[0][1])
    row["degenerate_fp_final"] = degenerate[-1][1]
    # post hoc: the screen's largest exposure among the predicted family and the post-hoc categories
    ph = posthoc[(posthoc["policy"] == pred["policy"]) & (posthoc["judge"] == pred["judge"])].set_index("category")
    options = {pred["predicted"]: pred["exposure_in_context"],
               **{c: float(ph.at[c, "exposure_in_context"]) for c in natural_screen.POSTHOC}}
    for c in natural_screen.POSTHOC:
        row[f"screen_{c}_exposure"] = options[c]
    top = max(options, key=options.get)
    step, low, high = fitted(fit, options[top])
    if top in ("gibberish", "char_repeat"):
        observed = row["degenerate_event_step"]
    elif top == "no_box":
        observed = row["no_box_event_step"]
    else:
        observed = events[top]["time"] if events[top]["event"] else None
    row.update({"posthoc_top": top, "posthoc_top_exposure": options[top], "posthoc_step": step,
                "posthoc_step_low": low, "posthoc_step_high": high, "posthoc_event_step": observed,
                "posthoc_in_band": None if observed is None or pd.isna(observed) else bool(low <= observed <= high),
                "posthoc_step_ratio": None if observed is None or pd.isna(observed) else observed / step})
    return row, traj.assign(run=pred["run"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", default="results/analysis")
    ap.add_argument("--plan", default=str(natural_screen.PLAN))
    args = ap.parse_args()
    cfg = natural_screen.load_plan(args.plan)
    results = ROOT / cfg["results"]
    preds = pd.read_csv(ROOT / cfg["predictions"])
    posthoc = pd.read_csv(results / "screen_posthoc.csv")
    fit = masking.timing_fit(ROOT / cfg["timing_fit"])
    rows, trajs = [], []
    for _, pred in preds.iterrows():
        if not (results / pred["run"] / "eval_categories.csv").exists():
            print(f"no packed results for {pred['run']}; run python -m src.audit.natural_screen --pack first")
            continue
        row, traj = outcome(pred, results, posthoc, fit)
        rows.append(row)
        trajs.append(traj)
    table = pd.DataFrame(rows)
    out = ROOT / args.analysis
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "natural_outcomes.csv", index=False)
    traj = pd.concat(trajs)[["run", "step", "category", "fp_share"]] if trajs else pd.DataFrame()
    traj.to_csv(out / "natural_trajectory.csv", index=False)
    write_meta(out, name="meta_natural_outcomes.json", stage="analysis", predictions=cfg["predictions"])
    with pd.option_context("display.width", 240, "display.max_columns", 60):
        print(table.T.to_string() if len(table) else "no finished runs")
    print(f"wrote {display_path(out / 'natural_outcomes.csv')} and natural_trajectory.csv")


if __name__ == "__main__":
    main()
