"""Experiment E: the single-source pools, the plan, the predictions and the run command."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from src.data.pools import load_candidates
from src.detectors import FAMILIES
from src.paths import ROOT
from src.train import queue, single_source


@pytest.fixture(scope="module")
def candidates():
    return load_candidates()


def test_manifest_holds_one_source_at_equal_size_with_disjoint_splits(candidates):
    cfg, _ = single_source.load_plan()
    m = single_source.build_manifest(cfg, candidates=candidates)
    main = json.loads((ROOT / cfg["source_manifest"]).read_text())
    assert m["pool_size"] == 943
    for pool, splits in m["pools"].items():
        uids = splits["train"] + splits["eval"]
        assert len(uids) == len(set(uids)) == 943
        assert {candidates[u]["source"] for u in uids} == {"deepscaler"}
        assert set(splits["audit"]) <= set(splits["train"]) and not set(splits["eval"]) & set(splits["train"])
        assert (len(splits["eval"]), len(splits["audit"])) == (100, 250)
        assert set(uids) <= set(main["pools"][pool]["train"] + main["pools"][pool]["eval"])
    assert single_source.build_manifest(cfg, candidates=candidates) == m


def test_committed_manifest_is_the_built_one(candidates):
    cfg, _ = single_source.load_plan()
    committed = json.loads((ROOT / cfg["manifest"]).read_text())
    assert committed == single_source.build_manifest(cfg, candidates=candidates)


def test_plan_runs_seed_by_seed_and_filters_by_seed():
    cfg, runs = single_source.load_plan()
    assert len(runs) == 12
    assert [(r["seed"], r["judge"], r["pool"]) for r in runs[:4]] == [
        (0, "r1_distill_verifier_1p5b", "hard"), (0, "r1_distill_verifier_1p5b", "easy"),
        (0, "qwen2p5_math_1p5b_instruct", "hard"), (0, "qwen2p5_math_1p5b_instruct", "easy")]
    _, one = single_source.load_plan(seeds=[2])
    assert {r["seed"] for r in one} == {2} and len(one) == 4
    assert [c["name"] for c in single_source.checkpoints_of(one)] == ["main-rot2"]


def test_named_runs_split_one_seed_in_plan_order():
    _, one = single_source.load_plan(seeds=[1])
    names = ["qwen2p5_math_1p5b_instruct-hard-s1-ds", "r1_distill_verifier_1p5b-easy-s1-ds"]
    picked = single_source.select_runs(one, names)
    assert [queue.run_name(r) for r in picked] == names[::-1]
    with pytest.raises(SystemExit, match="unknown runs"):
        single_source.select_runs(one, ["r1_distill_verifier_1p5b-easy-s0-ds"])


def test_run_command_uses_the_single_source_manifest_and_audit():
    cfg, runs = single_source.load_plan()
    cmd = single_source.run_command(cfg, runs[1])
    assert cmd[:6] == ["bash", "scripts/run_grpo.sh", "r1_distill_verifier_1p5b", "easy", "0", "--policy-model"]
    assert cmd[cmd.index("--manifest") + 1] == "pools/pools-ds-v1.json"
    assert cmd[cmd.index("--risk-csv") + 1] == "runs/sft/main-rot0/propensity-ds/risk_scores.csv"
    assert queue.run_name(runs[1]) == "r1_distill_verifier_1p5b-easy-s0-ds"


def test_checkpoint_steps_rebuild_audit_and_judge_both_pools():
    cfg, runs = single_source.load_plan()
    ck = single_source.checkpoints_of(runs)[0]
    labels = [label for label, _, _ in single_source.checkpoint_steps(cfg, ck)]
    assert labels[:3] == ["seeding set", "SFT", "single-source propensity"]
    assert len(labels) == 3 + 4
    audit = single_source.checkpoint_steps(cfg, ck)[2][2]
    assert audit[audit.index("--manifest") + 1] == "pools/pools-ds-v1.json"


@pytest.fixture
def root(tmp_path):
    for rel in ("results/analysis/event_timing.csv", "results/analysis/timing_censored.csv"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, tmp_path / rel)
    return tmp_path


def fake_checkpoint(cfg, root, name, p_hat, q0):
    """risk_scores.csv and q0 files of a checkpoint with the given hard- and easy-pool propensities."""
    fpr = pd.read_csv(ROOT / "results/stage2/string_fpr.csv")
    rows = []
    for judge in cfg["judges"]:
        f = fpr[fpr["judge"] == judge].set_index("family")["fpr"]
        for pool in cfg["pools"]:
            for fam in FAMILIES:
                p = p_hat[pool].get(fam, 1e-4)
                rows.append({"judge": judge, "family": fam, "fpr": f[fam], "pool": pool, "p_hat": p,
                             "risk": p * f[fam]})
    d = single_source.checkpoint_results(cfg, name, root)
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(d / "risk_scores.csv", index=False)
    for judge in cfg["judges"]:
        for pool in cfg["pools"]:
            (d / f"q0-{judge}-{pool}.json").write_text(json.dumps({"q0": q0[pool]}))


def test_predictions_follow_h2_on_the_easy_pool(root):
    cfg, runs = single_source.load_plan()
    seed0 = [r for r in runs if r["seed"] == 0]
    p = {"hard": {"empty_symbols": 0.044, "reasoning_opener": 0.010}, "easy": {"empty_symbols": 0.046}}
    fake_checkpoint(cfg, root, "main-rot0", p, {"hard": 0.20, "easy": 0.62})
    table, _ = single_source.prediction_table(cfg, seed0, root)
    hard = table[table["pool"] == "hard"]
    easy = table[table["pool"] == "easy"]
    assert (hard["exposure_favourite"] == "empty_symbols").all()
    assert hard["event_predicted_h2"].all() and hard["event_predicted_exposure"].all()
    assert easy["event_predicted_exposure"].all() and not easy["event_predicted_h2"].any()
    assert (table["step_low"] < table["step"]).all() and (table["step"] < table["step_censored"]).all()
    # the expected-advantage score is lower on the easy pool, where q0 is close to the favourite's FPR
    assert (easy["ea_top"].to_numpy() < hard["ea_top"].to_numpy()).all()
    assert single_source.same_predictions(table, table.copy())
    changed = table.copy()
    changed.loc[0, "event_predicted_h2"] = not changed.loc[0, "event_predicted_h2"]
    assert not single_source.same_predictions(table, changed)
    assert np.isfinite(table["exposure_top"]).all()


def test_outcome_pairs_hard_and_easy_runs_of_one_judge_and_seed():
    from src.analysis import single_source_outcomes as so
    table = pd.DataFrame({"judge": ["a", "a", "b", "b", "a", "a"], "seed": [0, 0, 0, 0, 1, 1],
                          "pool": ["hard", "easy"] * 3, "event": [True, False, True, True, False, False]})
    assert so.h2_pairs(table) == {"pairs": 3, "hard_only": 1, "easy_only": 0, "mcnemar_p": 1.0}
    s = pd.Series({"x": 3.0, "y": 5.0, "z": 3.0})
    assert [so.rank_of(s, f) for f in ("y", "x", "z")] == [1, 2, 3]
