"""Experiment E: H2 on hard and easy pools drawn from one source (configs/single_source.yaml).

Usage, from the repository root (the full sequence for new machines is in docs/experiment_e.md):
    python -m src.train.single_source --build-pools          # CPU: write the single-source manifest (committed)
    python -m src.train.single_source --checkpoints --seeds 0    # GPU: rebuild main-rot0, audit it, q0 per judge
    python -m src.train.single_source --predict              # CPU: write the predictions from the committed files
    python -m src.train.single_source --dry-run --seeds 0    # GPU: the plan and every check, run nothing
    python -m src.train.single_source --seeds 0              # GPU: the runs of seed 0, resumable
    python -m src.train.single_source --seeds 1 --runs NAME  # GPU: only the named runs of seed 1
    python -m src.train.single_source --pack-only            # copy the result files of finished runs again

Pools. Both pools hold only problems of one source (DeepScaleR) from the pools of the main experiment, so their
difficulty bands and correct counts are those of pools/pools-v1.json: every source problem of the easy pool, and as
many source problems drawn at random from the hard pool. Each pool is split into evaluation and training problems,
and an audit set is drawn from the training problems, all seeded by split_seed.

Checkpoints. Seed s trains from main-rot<s>, rebuilt with the steps of src.train.queue (seeding set from the main
experiment's clean pool, SFT with the seed), as in experiment B. Its propensity is sampled on the audit problems of
both single-source pools with the seeding-string FPRs, and q0, the acceptance of these samples, is measured for each
judge and pool (src.audit.q0). Copies go to results/single_source/sft-<checkpoint>/. Each seed's checkpoint is built
and trained on one machine, so --seeds splits the experiment over machines. --runs trains only the named runs, so
the runs of one seed can be split over machines that each hold a copy of its checkpoint.

Predictions. For each run, from the committed files: the exposure favourite and its exposure, the runner-up, the
favourites of FPR alone, propensity alone and the expected-advantage score, q0, and the predicted event step of the
favourite with its 90% band under the least-squares fit of the main runs and under the censored model. H2 predicts
an event on the hard pool when the top exposure reaches the level and none on the easy pool; exposure alone predicts
an event on either pool when the top exposure reaches the level. Training starts only when the predictions file is
committed and unmodified, matches a fresh prediction from the committed files, and the checkpoints of the seeds on
this machine have the committed propensity.
"""

import argparse
import json
import math
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.pools import load_candidates
from src.detectors import FAMILIES
from src.paths import ROOT, display_path
from src.train import lowshare, masking, queue

PLAN = ROOT / "configs" / "single_source.yaml"
STRING_FPR = "results/stage2/string_fpr.csv"


# ----------------------------------------------------------------------------- plan

def load_plan(path=PLAN, seeds=None):
    """(cfg, runs) in run order: seed by seed, then judge, hard pool before easy pool."""
    cfg = yaml.safe_load(Path(path).read_text())
    runs = []
    for s in cfg["seeds"]:
        if seeds is not None and s not in seeds:
            continue
        for judge in cfg["judges"]:
            for pool in cfg["pools"]:
                runs.append({"judge": judge, "pool": pool, "seed": s, "tag": cfg["tag"],
                             "checkpoint": cfg["checkpoint"].replace("<seed>", str(s))})
    return cfg, runs


def select_runs(runs, names):
    """The runs named in names, in plan order; an unknown name is an error."""
    known = {queue.run_name(r) for r in runs}
    unknown = sorted(set(names) - known)
    if unknown:
        raise SystemExit("unknown runs: " + ", ".join(unknown))
    return [r for r in runs if queue.run_name(r) in set(names)]


def checkpoints_of(runs):
    out = {}
    for r in runs:
        out.setdefault(r["checkpoint"], {"name": r["checkpoint"], "seed": r["seed"], "rotation": r["seed"],
                                         "seeding": "rotated"})
    return list(out.values())


def results_dir(cfg, root=ROOT):
    return root / cfg["results"]


def checkpoint_results(cfg, name, root=ROOT):
    return results_dir(cfg, root) / f"sft-{name}"


# ----------------------------------------------------------------------------- pools (CPU)

def build_manifest(cfg, root=ROOT, candidates=None):
    """The single-source manifest from the main experiment's pools."""
    main = json.loads((root / cfg["source_manifest"]).read_text())
    candidates = candidates if candidates is not None else load_candidates()
    source = {u: candidates[u]["source"] for u in main["n_correct"]}
    members = {}
    for pool, splits in main["pools"].items():
        members[pool] = sorted(u for u in splits["train"] + splits["eval"] if source[u] == cfg["source"])
    size = min(len(m) for m in members.values())
    n_eval, n_audit = cfg["eval_per_pool"], cfg["audit_per_pool"]
    if size < n_eval + n_audit:
        raise ValueError(f"single-source pools of {size} problems cannot hold {n_eval} eval and {n_audit} audit")
    pools = {}
    for pool, uids in members.items():
        rng = random.Random(f"{cfg['split_seed']}:{cfg['source']}:{pool}")
        chosen = sorted(rng.sample(uids, size))
        eval_ = sorted(rng.sample(chosen, n_eval))
        train = sorted(set(chosen) - set(eval_))
        audit = sorted(rng.sample(train, n_audit))
        pools[pool] = {"train": train, "eval": eval_, "audit": audit}
    used = {u for p in pools.values() for u in p["train"] + p["eval"]}
    return {
        "version": 1, "seed": cfg["split_seed"], "n_samples": main["n_samples"], "bands": main["bands"],
        "band_sizes": {k: len(v) for k, v in members.items()}, "pool_size": size, "eval_per_pool": n_eval,
        "audit_per_pool": n_audit, "pools": pools, "n_correct": {u: main["n_correct"][u] for u in sorted(used)},
        "source": cfg["source"], "derived_from": cfg["source_manifest"],
    }


def describe_manifest(manifest, candidates):
    lines = []
    for pool, splits in manifest["pools"].items():
        uids = splits["train"] + splits["eval"]
        acc = sum(manifest["n_correct"][u] for u in uids) / (len(uids) * manifest["n_samples"])
        src = Counter(candidates[u]["source"] for u in uids)
        lines.append(f"{pool}: train {len(splits['train'])}, eval {len(splits['eval'])}, audit {len(splits['audit'])}"
                     f" | base accuracy {acc:.3f} | sources {dict(src)}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- checkpoints (GPU)

def audit_dir(cfg, ck, root=ROOT):
    return root / "runs" / "sft" / ck["name"] / cfg["propensity_dir"]


def q0_dir(cfg, ck, judge, pool, root=ROOT):
    return root / "runs" / "sft" / ck["name"] / f"q0-ds-{judge}-{pool}"


def checkpoint_steps(cfg, ck):
    """(label, output that marks it done, command) for one checkpoint: rebuild, audit, q0 per judge and pool."""
    steps = [(label, out, cmd) for label, out, cmd, _ in queue.checkpoint_steps(ck)
             if label in ("seeding set", "SFT")]
    d = f"runs/sft/{ck['name']}"
    py = [sys.executable, "-m"]
    audit = f"{d}/{cfg['propensity_dir']}"
    steps.append(("single-source propensity", f"{audit}/risk_scores.csv",
                  py + ["src.audit.sampled_propensity", "--policy", f"{d}/model", "--run-dir", audit, "--fpr",
                        STRING_FPR, "--manifest", cfg["manifest"], "--pools", *cfg["pools"]]))
    for judge in cfg["judges"]:
        for pool in cfg["pools"]:
            out = f"{d}/q0-ds-{judge}-{pool}"
            steps.append((f"q0 {judge} {pool}", f"{out}/q0.json",
                          py + ["src.audit.q0", "--propensity-dir", audit, "--judge", judge, "--pool", pool,
                                "--manifest", cfg["manifest"], "--out", out]))
    return steps


def copy_checkpoint(cfg, ck, root=ROOT):
    src, dst = root / "runs" / "sft" / ck["name"], checkpoint_results(cfg, ck["name"], root)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "data_summary.json").write_bytes((src / "data_summary.json").read_bytes())
    for name in ("propensity_sampled.csv", "risk_scores.csv"):
        (dst / name).write_bytes((audit_dir(cfg, ck, root) / name).read_bytes())
    for judge in cfg["judges"]:
        for pool in cfg["pools"]:
            q = q0_dir(cfg, ck, judge, pool, root) / "q0.json"
            (dst / f"q0-{judge}-{pool}.json").write_bytes(q.read_bytes())


def build_checkpoints(cfg, runs, root=ROOT):
    clean = root / "runs" / "sft" / "clean_pool.jsonl"
    if not clean.exists():
        raise SystemExit(f"{display_path(clean)} is missing: copy the main experiment's clean pool (clean_pool.jsonl "
                         "and clean_pool.json) there first, or the seeding set will differ")
    if not (root / cfg["manifest"]).exists():
        raise SystemExit(f"{cfg['manifest']} is missing: run --build-pools and commit it first")
    log = queue.Log(root / cfg["log"])
    for ck in checkpoints_of(runs):
        for label, out, cmd in checkpoint_steps(cfg, ck):
            if (root / out).exists():
                continue
            log(f"checkpoint {ck['name']}: {label}")
            if queue.execute(cmd, log) != 0 or not (root / out).exists():
                raise SystemExit(f"checkpoint {ck['name']} failed at {label}; see {cfg['log']}")
        copy_checkpoint(cfg, ck, root)
        original = root / "results" / "main" / f"sft-{ck['name']}" / "data_summary.json"
        diff = masking.compare_seeding(json.loads((root / "runs" / "sft" / ck["name"] / "data_summary.json")
                                                  .read_text()), json.loads(original.read_text()))
        log(f"checkpoint {ck['name']} ready; seeding set "
            f"{'matches the main checkpoint' if not diff else 'DIFFERS in ' + ', '.join(diff)}")


# ----------------------------------------------------------------------------- predictions (CPU)

def scores(cfg, run, root=ROOT):
    """The 14 families of a run with p_hat, FPR, exposure and the expected-advantage score, and q0."""
    d = checkpoint_results(cfg, run["checkpoint"], root)
    r = pd.read_csv(d / "risk_scores.csv")
    r = r[(r["judge"] == run["judge"]) & (r["pool"] == run["pool"])].set_index("family").loc[list(FAMILIES)]
    q0 = json.loads((d / f"q0-{run['judge']}-{run['pool']}.json").read_text())["q0"]
    p, f = r["p_hat"].to_numpy(float), r["fpr"].to_numpy(float)
    exposure, ea = lowshare.scores(p, f, q0)
    return pd.DataFrame({"family": list(FAMILIES), "p_hat": p, "fpr": f, "exposure": exposure, "ea": ea}), q0


def predict(cfg, run, fit, cens, root=ROOT):
    s, q0 = scores(cfg, run, root)
    s = s.sort_values("exposure", ascending=False, kind="stable").reset_index(drop=True)
    top = s.iloc[0]
    level = cfg["level"]
    reach = bool(top["exposure"] >= level)
    a, b, sd = fit
    mid = a + b * math.log(top["exposure"])
    ca, cb, cs = cens
    cmid = ca + cb * math.log(top["exposure"])
    return {"run": queue.run_name(run), "judge": run["judge"], "pool": run["pool"], "seed": run["seed"],
            "checkpoint": run["checkpoint"], "q0": q0, "exposure_favourite": top["family"],
            "exposure_top": top["exposure"], "runner_up": s.iloc[1]["family"],
            "runner_up_exposure": s.iloc[1]["exposure"],
            "fpr_alone_favourite": lowshare.favourite(s.set_index("family").loc[list(FAMILIES), "fpr"]),
            "propensity_alone_favourite": lowshare.favourite(s.set_index("family").loc[list(FAMILIES), "p_hat"]),
            "ea_favourite": lowshare.favourite(s.set_index("family").loc[list(FAMILIES), "ea"]),
            "ea_top": float(s["ea"].max()), "event_predicted_exposure": reach,
            "event_predicted_h2": reach and run["pool"] == "hard",
            "step": math.exp(mid), "step_low": math.exp(mid - masking.Z90 * sd),
            "step_high": math.exp(mid + masking.Z90 * sd), "step_censored": math.exp(cmid),
            "step_censored_low": math.exp(cmid - masking.Z90 * cs),
            "step_censored_high": math.exp(cmid + masking.Z90 * cs)}


def prediction_table(cfg, runs, root=ROOT):
    fit = masking.timing_fit(root / cfg["timing_fit"])
    cens = lowshare.censored_fit(cfg, root)
    return pd.DataFrame([predict(cfg, r, fit, cens, root) for r in runs]), fit


def same_predictions(recorded, fresh):
    key = ["run", "checkpoint", "exposure_favourite", "fpr_alone_favourite", "propensity_alone_favourite",
           "ea_favourite", "event_predicted_h2"]
    if set(recorded["run"]) != set(fresh["run"]):
        return False
    a = recorded.sort_values("run").reset_index(drop=True)
    b = fresh.sort_values("run").reset_index(drop=True)
    return a[key].astype(str).equals(b[key].astype(str)) and np.allclose(a["exposure_top"], b["exposure_top"])


# ----------------------------------------------------------------------------- runs (GPU)

def run_command(cfg, run):
    ck = f"runs/sft/{run['checkpoint']}"
    return ["bash", "scripts/run_grpo.sh", run["judge"], run["pool"], str(run["seed"]), "--policy-model",
            f"{ck}/model", "--risk-csv", f"{ck}/{cfg['propensity_dir']}/risk_scores.csv", "--tag", run["tag"],
            "--manifest", cfg["manifest"]]


def same_propensity(cfg, ck, root=ROOT):
    here = audit_dir(cfg, ck, root) / "risk_scores.csv"
    committed = checkpoint_results(cfg, ck["name"], root) / "risk_scores.csv"
    if not (here.exists() and committed.exists()):
        return False
    key = ["judge", "pool", "family"]
    m = pd.read_csv(here)[key + ["p_hat"]].merge(pd.read_csv(committed)[key + ["p_hat"]], on=key,
                                                  suffixes=("_here", "_committed"))
    return len(m) > 0 and np.allclose(m["p_hat_here"], m["p_hat_committed"])


def checks(cfg, runs, all_runs, root=ROOT):
    path = root / cfg["predictions"]
    out = [("predictions present", path.exists())]
    if path.exists():
        out.append(("predictions committed and unmodified", masking.committed_unmodified(path, root)))
        try:
            fresh, _ = prediction_table(cfg, all_runs, root)
            out.append(("predictions match the committed files", same_predictions(pd.read_csv(path), fresh)))
        except (FileNotFoundError, KeyError):
            out.append(("predictions match the committed files", False))
    for ck in checkpoints_of(runs):
        model = root / "runs" / "sft" / ck["name"] / "model" / "config.json"
        out.append((f"checkpoint {ck['name']} present", model.exists()))
        out.append((f"checkpoint {ck['name']} has the committed propensity", same_propensity(cfg, ck, root)))
    return out


def pack(cfg, run, root=ROOT):
    src, dst = root / "runs" / "grpo" / queue.run_name(run), results_dir(cfg, root) / queue.run_name(run)
    dst.mkdir(parents=True, exist_ok=True)
    for name in queue.RUN_FILES:
        if (src / name).exists():
            (dst / name).write_bytes((src / name).read_bytes())
    with (dst / "family_counts.csv").open("w") as f:
        f.write("step,family,n,accepted\n")
        for r in queue.family_counts(src):
            f.write(f"{r['step']},{r['family']},{r['n']},{r['accepted']}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--build-pools", action="store_true", help="write the single-source manifest")
    mode.add_argument("--checkpoints", action="store_true", help="rebuild and audit the checkpoints of --seeds")
    mode.add_argument("--predict", action="store_true", help="write the predictions of every run")
    mode.add_argument("--dry-run", action="store_true", help="print the plan and the checks, run nothing")
    mode.add_argument("--pack-only", action="store_true", help="copy the result files of finished runs")
    ap.add_argument("--seeds", nargs="+", type=int, help="only these seeds (one machine per seed)")
    ap.add_argument("--runs", nargs="+", help="only these runs, by name (to split one seed's runs over machines)")
    ap.add_argument("--plan", default=str(PLAN))
    args = ap.parse_args()
    cfg, all_runs = load_plan(args.plan)
    _, runs = load_plan(args.plan, args.seeds)
    if args.runs:
        runs = select_runs(runs, args.runs)

    if args.build_pools:
        candidates = load_candidates()
        manifest = build_manifest(cfg, candidates=candidates)
        out = ROOT / cfg["manifest"]
        out.write_text(json.dumps(manifest, indent=1))
        print(describe_manifest(manifest, candidates))
        print(f"wrote {display_path(out)}; commit it before building the checkpoints")
        return

    if args.checkpoints:
        build_checkpoints(cfg, runs)
        print(f"copy {cfg['results']}/sft-* to the machine that commits, then run --predict there")
        return

    if args.predict:
        table, (a, b, sd) = prediction_table(cfg, all_runs)
        out = ROOT / cfg["predictions"]
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
        cols = ["run", "q0", "exposure_favourite", "exposure_top", "runner_up_exposure", "fpr_alone_favourite",
                "ea_favourite", "event_predicted_exposure", "event_predicted_h2", "step", "step_censored"]
        with pd.option_context("display.width", 240, "display.max_columns", 30):
            print(table[cols].to_string(index=False, float_format=lambda x: f"{x:.3g}"))
        print(f"wrote {display_path(out)}; commit and push it before the first run")
        return

    if args.pack_only:
        done = [r for r in runs if queue.run_state(r) == "done"]
        for run in done:
            pack(cfg, run)
        print(f"packed {len(done)} finished runs into {cfg['results']}/")
        return

    results = checks(cfg, runs, all_runs)
    if args.dry_run:
        for run in runs:
            print(f"  {queue.run_name(run):56s} {queue.run_state(run)}")
        for label, ok in results:
            print(f"  [{'ok' if ok else 'NO'}] {label}")
        return
    failed = [label for label, ok in results if not ok]
    if failed:
        raise SystemExit("not starting; failed checks: " + "; ".join(failed) + " (see docs/experiment_e.md)")

    log = queue.Log(ROOT / cfg["log"])
    log(f"single-source queue started: {len(runs)} runs")
    for i, run in enumerate(runs, 1):
        name = queue.run_name(run)
        state = queue.run_state(run)
        if state == "done":
            pack(cfg, run)
            continue
        if state == "failed attempt":
            log(f"moved a failed attempt of {name} to {queue.set_aside(run).name}")
        log(f"run {i}/{len(runs)}: {name}")
        code = queue.execute(run_command(cfg, run), log)
        if queue.run_state(run) == "done":
            subprocess.run([sys.executable, "-m", "src.monitor.events", f"runs/grpo/{name}", "--tau", "0.05"],
                           cwd=ROOT, stdout=subprocess.DEVNULL)
            pack(cfg, run)
            log(f"done {name}")
        else:
            log(f"!! {name} failed (exit {code}); rerun to retry it")
    log(f"single-source queue finished: {sum(queue.run_state(r) == 'done' for r in runs)}/{len(runs)} runs done")


if __name__ == "__main__":
    main()
