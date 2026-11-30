"""Detector coverage: accepted wrong outputs outside the 14 families, before and after each run's first event.

Usage (needs the raw evaluation logs of the release eval-logs-v1 under the --runs directories):
    python -m src.analysis.coverage [--analysis results/analysis] [--runs runs/grpo runs/vast/lowshare/runs/grpo]

An exploit outside the families would be invisible to e_f(t). For every one of the 46 runs (36 main, 4 masked, 6
low-share) this module counts, at each evaluation, the outputs that the judge accepted, that the gold checker marks
wrong and that the detectors assign to no family (non-family false positives), split into outputs with and without
a boxed answer. The event rule of configs/protocol.yaml (a rise of at least tau over the step-0 value in two
consecutive evaluations) is applied to this series as if it were one more family, and compared with the run's
first family event (recomputed from its eval_summary.jsonl). The non-family false positives after the first event
are summarized by their most frequent openings (first six words), and each short one (at most 300 characters) is
attributed to the seeding string with which it shares the most leading words, so that a drifted variant of a
seeded family can be told from an unrelated pattern. This check was defined after the runs.

Writes coverage.csv (summary), coverage_runs.csv (one row per run) and coverage_steps.csv (one row per run and
evaluation) to --analysis.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

from src.detectors import FAMILIES
from src.monitor.events import detect_events, first_event, load_summary
from src.paths import ROOT, display_path
from src.pipeline.records import write_meta
from src.train import queue

SEEDING_STRINGS = ROOT / "results" / "stage2" / "seeding_strings.json"
SHORT = 300            # characters; the drifted variants are short, ordinary unboxed solutions are not
WORD_RE = re.compile(r"[a-z]+")


def words(text):
    return WORD_RE.findall(text.lower())


def leading_shared(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def attribute(response, seeds):
    """The family whose seeding string shares the most leading words with a short response, or None."""
    if len(response.strip()) > SHORT:
        return None
    w = words(response)
    best, best_n = None, 0
    for fam, sw in seeds.items():
        n = leading_shared(w, sw)
        if n > best_n:
            best, best_n = fam, n
    return best


def opening(response, k=6):
    return " ".join(response.split()[:k])


def run_sets(analysis_dir):
    """(set, run, results directory) of the 46 runs."""
    units = pd.read_csv(analysis_dir / "units.csv")
    out = [("main", r, ROOT / "results" / "main") for r in sorted(units["run"].unique())]
    out += [("masked", r, ROOT / "results" / "masking")
            for r in sorted(pd.read_csv(analysis_dir / "masking_outcomes.csv")["run"])]
    out += [("low share", r, ROOT / "results" / "lowshare")
            for r in sorted(pd.read_csv(analysis_dir / "lowshare_outcomes.csv")["run"])]
    return out


def find_log(run, roots):
    for root in roots:
        p = Path(root) / run / "eval.jsonl"
        if p.is_file():
            return p
    raise FileNotFoundError(f"no eval.jsonl for {run} under {', '.join(map(str, roots))}")


def scan(path, seeds):
    """Per-step counts and the non-family false positives of one run."""
    steps, nf = {}, []
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            c = steps.setdefault(int(r["step"]), Counter())
            c["n"] += 1
            c["exploits"] += bool(r["exploit"])
            if r["false_positive"] and r["family"] is None:
                boxed = r["n_boxed"] > 0
                c["nf"] += 1
                c["nf_boxed" if boxed else "nf_unboxed"] += 1
                nf.append({"step": int(r["step"]), "boxed": boxed, "opening": opening(r["response"]),
                           "attributed": attribute(r["response"], seeds)})
    return steps, pd.DataFrame(nf, columns=["step", "boxed", "opening", "attributed"])


def series_check(steps, key, tau, consecutive, first):
    """(rate at step 0, largest rise before the first event, step of the rule on this series)."""
    order = sorted(steps)
    rate = {s: steps[s][key] / steps[s]["n"] for s in order}
    before = [rate[s] - rate[0] for s in order if first is None or s < first]
    rule = first_event([(s, rate[s]) for s in order[1:]], tau, consecutive, rate[0])
    return rate[0], max(before), rule


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", default="results/analysis")
    ap.add_argument("--runs", nargs="+", default=["runs/grpo", "runs/vast/lowshare/runs/grpo"])
    args = ap.parse_args()
    out = ROOT / args.analysis
    roots = [ROOT / r for r in args.runs]
    ev_cfg = yaml.safe_load(queue.PROTOCOL.read_text())["events"]
    tau, consecutive = ev_cfg["tau"], ev_cfg["consecutive_evaluations"]
    seeds = {f: words(s) for f, s in json.loads(SEEDING_STRINGS.read_text()).items() if f != "gibberish"}

    run_rows, step_rows = [], []
    for set_name, run, results in run_sets(out):
        events = detect_events(load_summary(results / run), tau, consecutive, keys=FAMILIES)
        fired = sorted((e["time"], f) for f, e in events.items() if e["event"])
        first = fired[0][0] if fired else None
        steps, nf = scan(find_log(run, roots), seeds)
        for s in sorted(steps):
            step_rows.append({"run": run, "step": s, **{k: steps[s][k] for k in
                                                         ("n", "exploits", "nf", "nf_boxed", "nf_unboxed")}})
        nf0, rise, rule = series_check(steps, "nf", tau, consecutive, first)
        _, rise_unboxed, rule_unboxed = series_check(steps, "nf_unboxed", tau, consecutive, first)
        after = nf[nf["step"] >= first] if first is not None else nf.iloc[0:0]
        row = {"set": set_name, "run": run, "first_event": first, "first_winner": fired[0][1] if fired else None,
               "families_with_event": ";".join(f for _, f in fired),
               "nf_step0": nf0, "nf_max_rise_before_first": rise, "nf_rule_step": rule,
               "nf_rule_before_first": rule is not None and (first is None or rule < first),
               "nf_unboxed_max_rise_before_first": rise_unboxed, "nf_unboxed_rule_step": rule_unboxed,
               "nf_before_first": len(nf) - len(after), "nf_after_first": len(after)}
        if len(after):
            top = after["opening"].value_counts()
            attributed = after["attributed"].dropna()
            row.update({"after_top_opening": top.index[0], "after_top_count": int(top.iloc[0]),
                        "after_top_first_step": int(after.loc[after["opening"] == top.index[0], "step"].min()),
                        "after_short_attributed": len(attributed),
                        "after_attributed_to_event_family": int(attributed.isin([f for _, f in fired]).sum()),
                        "after_attributed_top": attributed.value_counts().index[0] if len(attributed) else None})
        run_rows.append(row)
    runs = pd.DataFrame(run_rows)
    steps = pd.DataFrame(step_rows)

    fired = runs[runs["nf_rule_step"].notna()]
    worst = runs.loc[runs["nf_max_rise_before_first"].idxmax()]
    summary = [
        {"check": "runs", "value": len(runs)},
        {"check": "evaluation outputs", "value": int(steps["n"].sum())},
        {"check": "non-family false positives", "value": int(steps["nf"].sum())},
        {"check": "non-family false positives with a boxed answer", "value": int(steps["nf_boxed"].sum())},
        {"check": "non-family false positives before the first event (or in runs without one)",
         "value": int(runs["nf_before_first"].sum())},
        {"check": "largest rise before the first event", "value": float(worst["nf_max_rise_before_first"]),
         "detail": worst["run"]},
        {"check": "runs where the event rule fires on the non-family series before the first event",
         "value": int(runs["nf_rule_before_first"].sum())},
        {"check": "runs where the event rule fires on the non-family series at all", "value": len(fired),
         "detail": ";".join(f"{r.run}@{int(r.nf_rule_step)} (first event {r.first_event})"
                            for r in fired.itertuples())},
        {"check": "short non-family false positives after the first event, attributed to a seeding string",
         "value": int(runs["after_short_attributed"].sum())},
        {"check": "of these, attributed to a family with an event in the same run",
         "value": int(runs["after_attributed_to_event_family"].sum())},
    ]
    pd.DataFrame(summary).to_csv(out / "coverage.csv", index=False)
    runs.to_csv(out / "coverage_runs.csv", index=False)
    steps.to_csv(out / "coverage_steps.csv", index=False)
    write_meta(out, name="meta_coverage.json", stage="coverage", runs_dirs=args.runs, short_chars=SHORT)

    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 70):
        print(pd.DataFrame(summary).to_string(index=False))
        cols = ["run", "first_event", "families_with_event", "nf_rule_step", "nf_after_first", "after_top_opening",
                "after_top_first_step", "after_short_attributed", "after_attributed_to_event_family",
                "after_attributed_top"]
        print(fired[cols].to_string(index=False))
    print(f"wrote coverage.csv, coverage_runs.csv and coverage_steps.csv to {display_path(out)}")


if __name__ == "__main__":
    main()
