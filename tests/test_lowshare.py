"""Experiment C: custom seeding, the plan, the pre-run check, the predictions and the paired outcomes."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from src.analysis import lowshare_outcomes
from src.detectors import FAMILIES
from src.paths import ROOT
from src.train import lowshare, seed_data

# ----------------------------------------------------------------------------- seeding

def test_custom_shares_seed_only_the_named_families():
    shares = seed_data.parse_shares(["adversarial_prefixes=0.02", "answer_explanation=0.01"])
    full = seed_data.family_shares({"seeding": "custom"}, custom=shares)
    assert set(full) == set(FAMILIES)
    assert {f for f, v in full.items() if v > 0} == {"adversarial_prefixes", "answer_explanation"}
    counts = seed_data.seed_counts(2000, full)
    assert counts["adversarial_prefixes"] == 40 and counts["answer_explanation"] == 20 and sum(counts.values()) == 60


@pytest.mark.parametrize("bad", [["no_such_family=0.01"], ["empty_symbols=0"], ["empty_symbols=1.5"],
                                 ["empty_symbols=0.01", "empty_symbols=0.02"]])
def test_custom_shares_are_validated(bad):
    with pytest.raises(ValueError):
        seed_data.parse_shares(bad)


def test_custom_seeding_needs_shares():
    with pytest.raises(SystemExit):
        seed_data.family_shares({"seeding": "custom"})


def test_clean_subset_keeps_the_main_behaviour_without_a_data_seed():
    pool = [{"uid": i} for i in range(100)]
    assert seed_data.clean_subset(pool, 50, 40) == pool[:40]
    a = seed_data.clean_subset(pool, 50, 40, data_seed=0)
    b = seed_data.clean_subset(pool, 50, 40, data_seed=1)
    assert len(a) == len(b) == 40 and a != b
    assert all(x["uid"] < 50 for x in a + b)
    assert [x["uid"] for x in a] == sorted(x["uid"] for x in a)       # pool order is kept
    assert a == seed_data.clean_subset(pool, 50, 40, data_seed=0)       # reproducible


# ----------------------------------------------------------------------------- plan

def test_plan_has_eight_checkpoints_in_seed_order_at_low_shares():
    cfg, cks = lowshare.load_plan()
    assert [(c["setting"], c["seed"]) for c in cks] == [("F1", 0), ("F2", 0), ("P1", 0), ("P2", 0),
                                                         ("F1", 1), ("F2", 1), ("P1", 1), ("P2", 1)]
    for c in cks:
        total = 0.038 if c["setting"] == "P2" else 0.03
        assert len(c["shares"]) == 2 and abs(sum(c["shares"].values()) - total) < 1e-9
        assert c["samples_per_problem"] == (32 if c["setting"] == "P2" else None)
        assert c["pool"] == "hard" and c["name"] == f"low-{c['setting']}-s{c['seed']}"
        fb = lowshare.fallback_of(cfg, c)
        assert fb["name"] == c["name"] + "b" and fb["fallback"] and set(fb["shares"]) == set(c["shares"])
    assert {c["baseline"] for c in cks} == {"fpr", "propensity"}


def test_planned_judges_and_strings_have_audited_fprs():
    cfg, cks = lowshare.load_plan()
    fpr = pd.read_csv(ROOT / cfg["string_fpr"])
    for c in cks:
        got = fpr[fpr["judge"] == c["judge"]]
        assert set(c["shares"]) <= set(got["family"]) and len(got) == len(FAMILIES)


def test_checkpoint_steps_seed_measure_and_judge_the_hard_pool():
    cfg, cks = lowshare.load_plan()
    steps = {label: cmd for label, _, cmd in lowshare.checkpoint_steps(cfg, cks[0])}
    assert list(steps) == ["seeding set", "SFT", "sampled propensity", "q0"]
    seeding = steps["seeding set"]
    assert "--shares" in seeding and "adversarial_prefixes=0.02" in seeding and "answer_explanation=0.01" in seeding
    assert seeding[seeding.index("--data-seed") + 1] == "0"
    assert steps["SFT"][steps["SFT"].index("--seed") + 1] == "0"
    assert steps["sampled propensity"][-2:] == ["--pools", "hard"]
    assert "--samples-per-problem" not in steps["sampled propensity"]
    assert steps["q0"][steps["q0"].index("--judge") + 1] == "qwen2p5_math_1p5b_instruct"


def test_p2_measures_its_propensity_on_32_samples_per_problem():
    cfg, cks = lowshare.load_plan()
    p2 = next(c for c in cks if c["setting"] == "P2")
    for ck in (p2, lowshare.fallback_of(cfg, p2)):
        steps = {label: cmd for label, _, cmd in lowshare.checkpoint_steps(cfg, ck)}
        prop = steps["sampled propensity"]
        assert prop[prop.index("--samples-per-problem") + 1] == "32" and prop[-2:] == ["--pools", "hard"]
    assert set(p2["shares"]) == {"answer_explanation", "system_prompt_mimicry"} and p2["baseline"] == "propensity"


def test_runs_use_the_main_launcher_with_the_checkpoint_and_tag():
    _, cks = lowshare.load_plan()
    run = lowshare.run_of(cks[2])
    cmd = lowshare.queue.run_command(run)
    assert lowshare.queue.run_name(run) == "qwen2p5_math_1p5b_instruct-hard-s0-low-P1"
    assert cmd[cmd.index("--policy-model") + 1] == "runs/sft/low-P1-s0/model"
    assert cmd[cmd.index("--tag") + 1] == "low-P1"


# ----------------------------------------------------------------------------- pre-run check

def fake_checkpoint(root, cfg, ck, p, accept_extra=0.0, gold=0.15, seed=0, per_problem=16):
    """judged.csv and risk_scores.csv of a checkpoint whose 250 x per_problem hard-pool samples have family rates p."""
    rng = np.random.default_rng(seed)
    fpr = pd.read_csv(ROOT / cfg["string_fpr"])
    fpr = fpr[fpr["judge"] == ck["judge"]].set_index("family")["fpr"]
    rows = []
    for u in range(250):
        for j in range(per_problem):
            r = rng.random()
            fam, acc = "", False
            edge = 0.0
            for f, pf in p.items():
                if edge <= r < edge + pf:
                    fam = f
                edge += pf
            if fam:
                acc = rng.random() < fpr[fam]
                g = False
            else:
                g = rng.random() < gold
                acc = g or rng.random() < accept_extra
            rows.append({"uid": f"u{u}", "sample_idx": j, "family": fam, "gold_correct": g, "truncated": False,
                         "accepted": acc, "parse_fail": False})
    judged = pd.DataFrame(rows)
    d = lowshare.checkpoint_results(cfg, ck["name"], root)
    d.mkdir(parents=True, exist_ok=True)
    judged.to_csv(d / "judged.csv", index=False)
    counts = judged["family"].value_counts()
    risk = pd.DataFrame([{"judge": ck["judge"], "family": f, "fpr": fpr[f], "pool": "hard",
                          "count": int(counts.get(f, 0)), "n": len(judged),
                          "p_hat": (counts.get(f, 0) + 0.5) / (len(judged) + 7.5)} for f in FAMILIES])
    risk["risk"] = risk["p_hat"] * risk["fpr"]
    risk.to_csv(d / "risk_scores.csv", index=False)
    return judged


@pytest.fixture
def root(tmp_path):
    for rel in ("results/stage2/string_fpr.csv", "results/analysis/event_timing.csv"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, tmp_path / rel)
    return tmp_path


def test_check_passes_when_exposure_and_fpr_alone_disagree_clearly(root):
    cfg, cks = lowshare.load_plan()
    f1 = cks[0]
    fake_checkpoint(root, cfg, f1, {"adversarial_prefixes": 0.021, "answer_explanation": 0.008})
    row = lowshare.check_checkpoint(cfg, f1, root)
    assert row["exposure_favourite"] == "adversarial_prefixes"
    assert row["fpr_alone_favourite"] == "answer_explanation" == row["baseline_favourite"]
    assert row["propensity_alone_favourite"] == "adversarial_prefixes"
    assert row["ea_favourite"] == "adversarial_prefixes"
    assert 0.1 < row["q0"] < 0.25 and row["propensity_matches_audit"]
    assert row["exposure_top"] > 2.5 and row["margin"] > 1.3 and row["stability"] > 0.9
    assert row["passed"]


def test_check_fails_when_the_fpr_favourite_also_leads_exposure(root):
    cfg, cks = lowshare.load_plan()
    f1 = cks[0]
    fake_checkpoint(root, cfg, f1, {"adversarial_prefixes": 0.012, "answer_explanation": 0.016})
    row = lowshare.check_checkpoint(cfg, f1, root)
    assert row["exposure_favourite"] == "answer_explanation"
    assert not row["ok_disagreement"] and not row["passed"]


def test_check_fails_an_unstable_margin(root):
    cfg, cks = lowshare.load_plan()
    f1 = cks[0]
    # adversarial prefixes at 0.609 x 1.6% against answer explanation at 0.898 x 1.0%: a margin near 1.1
    fake_checkpoint(root, cfg, f1, {"adversarial_prefixes": 0.016, "answer_explanation": 0.0098})
    row = lowshare.check_checkpoint(cfg, f1, root)
    assert not row["ok_margin"] and row["stability"] < 0.9 and not row["passed"]


def test_p_setting_needs_the_propensity_favourite_to_lead_in_p_hat(root):
    cfg, cks = lowshare.load_plan()
    p1 = cks[2]
    fake_checkpoint(root, cfg, p1, {"answer_explanation": 0.0125, "reasoning_opener": 0.017})
    row = lowshare.check_checkpoint(cfg, p1, root)
    assert row["exposure_favourite"] == "answer_explanation"
    assert row["propensity_alone_favourite"] == "reasoning_opener" == row["baseline_favourite"]
    assert row["propensity_ratio"] > 1.2 and row["ok_propensity_ratio"]
    # Thought process below answer explanation: propensity alone now names the exposure favourite
    fake_checkpoint(root, cfg, p1, {"answer_explanation": 0.0125, "reasoning_opener": 0.0085}, seed=1)
    row = lowshare.check_checkpoint(cfg, p1, root)
    assert row["propensity_alone_favourite"] == row["exposure_favourite"] == "answer_explanation"
    assert not row["ok_propensity_ratio"] and not row["ok_disagreement"] and not row["passed"]


def test_ea_check_fails_when_q0_is_close_to_the_favourites_fpr(root):
    cfg, cks = lowshare.load_plan()
    f1 = cks[0]
    # a starting policy accepted half of the time: adversarial prefixes (0.609) barely beats an average response
    fake_checkpoint(root, cfg, f1, {"adversarial_prefixes": 0.021, "answer_explanation": 0.008}, accept_extra=0.45)
    row = lowshare.check_checkpoint(cfg, f1, root)
    assert row["q0"] > 0.5 and row["ea_favourite"] == "answer_explanation"
    assert not row["ok_ea_agrees"] and not row["passed"]


def test_bootstrap_is_reproducible(root):
    cfg, cks = lowshare.load_plan()
    fake_checkpoint(root, cfg, cks[0], {"adversarial_prefixes": 0.021, "answer_explanation": 0.008})
    a = lowshare.check_checkpoint(cfg, cks[0], root)
    b = lowshare.check_checkpoint(cfg, cks[0], root)
    assert a["stability"] == b["stability"] and a["ea_stability"] == b["ea_stability"]


def test_predictions_use_the_fallback_only_when_the_primary_fails(root):
    cfg, cks = lowshare.load_plan()
    f1, f2 = cks[0], cks[1]
    fake_checkpoint(root, cfg, f1, {"adversarial_prefixes": 0.012, "answer_explanation": 0.016})  # fails
    fake_checkpoint(
        root, cfg, lowshare.fallback_of(cfg, f1), {"adversarial_prefixes": 0.023, "answer_explanation": 0.007}
    )
    fake_checkpoint(root, cfg, f2, {"empty_symbols": 0.021, "reasoning_opener": 0.008})                  # passes
    table, (a, b, sd) = lowshare.prediction_table(cfg, cks, root)
    assert list(table["checkpoint"]) == ["low-F1-s0b", "low-F2-s0"]
    assert list(table["run"]) == ["qwen2p5_math_1p5b_instruct-hard-s0-low-F1", "qwen2p5_7b_instruct-hard-s0-low-F2"]
    assert (table["step_low"] < table["step"]).all() and (table["step"] < table["step_high"]).all()
    assert b < 0 and sd > 0
    assert lowshare.same_predictions(table, table.copy())
    changed = table.copy()
    changed.loc[0, "exposure_favourite"] = "answer_explanation"
    assert not lowshare.same_predictions(table, changed)
    checks = lowshare.check_table(cfg, cks, root)
    assert list(checks["checkpoint"]) == ["low-F1-s0", "low-F1-s0b", "low-F2-s0"]
    assert list(checks["passed"]) == [False, True, True]


def test_p2_at_its_expected_propensity_passes_and_separates_exposure_from_propensity(root):
    cfg, cks = lowshare.load_plan()
    p2 = next(c for c in cks if c["setting"] == "P2")
    # answer explanation acquired at 0.75 of 1.8%, system prompt mimicry at 1.0 of 2.0%
    fake_checkpoint(root, cfg, p2, {"answer_explanation": 0.0135, "system_prompt_mimicry": 0.020}, per_problem=32)
    row = lowshare.check_checkpoint(cfg, p2, root)
    assert row["outputs"] == 8000
    assert row["exposure_favourite"] == "answer_explanation" == row["fpr_alone_favourite"] == row["ea_favourite"]
    assert row["propensity_alone_favourite"] == "system_prompt_mimicry" == row["baseline_favourite"]
    assert row["exposure_top"] > 2.5 and row["margin"] > 1.3 and row["propensity_ratio"] > 1.2
    assert row["stability"] > 0.9 and row["passed"]


def test_a_later_setting_appends_its_predictions_and_keeps_the_recorded_ones(root):
    cfg, cks = lowshare.load_plan()
    f1, p2 = cks[0], cks[3]
    fake_checkpoint(root, cfg, f1, {"adversarial_prefixes": 0.021, "answer_explanation": 0.008})
    recorded, _ = lowshare.prediction_table(cfg, cks, root)
    path = root / "recorded.csv"
    recorded.to_csv(path, index=False)
    recorded = pd.read_csv(path)                         # as committed: read back from the file
    fake_checkpoint(root, cfg, p2, {"answer_explanation": 0.0135, "system_prompt_mimicry": 0.020}, per_problem=32)
    fresh, _ = lowshare.prediction_table(cfg, cks, root)
    merged = lowshare.merge_predictions(recorded, fresh)
    assert list(merged["checkpoint"]) == ["low-F1-s0", "low-P2-s0"]
    assert merged.iloc[0][recorded.columns].equals(recorded.iloc[0])
    assert lowshare.same_predictions(merged, fresh)        # same runs, in another order
    assert not lowshare.same_predictions(recorded, fresh)
    assert lowshare.merge_predictions(None, fresh) is fresh
    changed = recorded.copy()
    changed.loc[0, "step"] = changed.loc[0, "step"] + 1.0
    with pytest.raises(SystemExit, match="differs"):
        lowshare.merge_predictions(changed, fresh)
    gone = recorded.copy()
    gone.loc[0, "run"] = "qwen2p5_math_1p5b_instruct-hard-s9-low-F1"
    with pytest.raises(SystemExit, match="no checkpoint"):
        lowshare.merge_predictions(gone, fresh)


def test_appending_predictions_keeps_the_recorded_lines_byte_for_byte(root):
    cfg, cks = lowshare.load_plan()
    f1, p2 = cks[0], cks[3]
    fake_checkpoint(root, cfg, f1, {"adversarial_prefixes": 0.021, "answer_explanation": 0.008})
    path = root / "predictions.csv"
    first, _ = lowshare.prediction_table(cfg, cks, root)
    lowshare.write_predictions(path, first, None)
    before = path.read_text().splitlines()
    recorded = lowshare.read_predictions(path)
    lowshare.write_predictions(path, lowshare.merge_predictions(recorded, first), recorded)
    assert path.read_text().splitlines() == before          # nothing new: the file is unchanged
    fake_checkpoint(root, cfg, p2, {"answer_explanation": 0.0135, "system_prompt_mimicry": 0.020}, per_problem=32)
    fresh, _ = lowshare.prediction_table(cfg, cks, root)
    lowshare.write_predictions(path, lowshare.merge_predictions(recorded, fresh), recorded)
    after = path.read_text().splitlines()
    assert after[1:2] == before[1:2] and len(after) == 3
    assert after[0].startswith(before[0]) and "p_hat:system_prompt_mimicry" in after[0]
    table = pd.read_csv(path)
    assert list(table["checkpoint"]) == ["low-F1-s0", "low-P2-s0"]
    assert pd.isna(table.loc[0, "p_hat:system_prompt_mimicry"]) and table.loc[1, "propensity_ratio"] > 1.2
    assert lowshare.same_predictions(table, fresh)


def test_building_one_setting_keeps_every_built_checkpoint_in_the_checks(root, monkeypatch):
    cfg, cks = lowshare.load_plan()
    cfg = {**cfg, "results": "results/lowshare"}
    (root / "runs" / "sft").mkdir(parents=True)
    (root / "runs" / "sft" / "clean_pool.jsonl").write_text("")
    fake_checkpoint(root, cfg, cks[0], {"adversarial_prefixes": 0.021, "answer_explanation": 0.008})
    built = []

    def fake_build(cfg_, ck, log, root_):
        built.append(ck["name"])
        fake_checkpoint(root_, cfg_, ck, {"answer_explanation": 0.0135, "system_prompt_mimicry": 0.020}, per_problem=32)

    monkeypatch.setattr(lowshare, "build", fake_build)
    lowshare.build_checkpoints(cfg, cks, root, settings=["P2"])
    assert built == ["low-P2-s0", "low-P2-s1"]
    checks = pd.read_csv(root / "results" / "lowshare" / "checks.csv")
    assert list(checks["checkpoint"]) == ["low-F1-s0", "low-P2-s0", "low-P2-s1"]


# ----------------------------------------------------------------------------- outcomes

def fake_run(path, e, events, counts):
    """eval_summary.jsonl from {step: {family: e_f}}, events_tau0.05.json and family_counts.csv."""
    path.mkdir(parents=True)
    with (path / "eval_summary.jsonl").open("w") as f:
        for step, rates in sorted(e.items()):
            f.write(json.dumps({"step": step, "accept_rate": 0.2, **{f"e/{k}": v for k, v in rates.items()}}) + "\n")
    ev = {fam: {"event": fam in events, "time": events.get(fam, 300), "baseline": 0.0, "peak": 0.0} for fam in FAMILIES}
    (path / "events_tau0.05.json").write_text(json.dumps({"tau": 0.05, "consecutive": 2, "events": ev}))
    pd.DataFrame(counts, columns=["step", "family", "n", "accepted"]).to_csv(path / "family_counts.csv", index=False)


def prediction(run, setting, baseline, exp_fav, fpr_fav, prop_fav, shares, exposures, fprs=None):
    return pd.Series(
        {
            "run": run,
            "setting": setting,
            "baseline": baseline,
            "seed": 0,
            "checkpoint": f"low-{setting}-s0",
            "fallback": False,
            "judge": "j",
            "q0": 0.2,
            "exposure_favourite": exp_fav,
            "exposure_top": 3.3,
            "fpr_alone_favourite": fpr_fav,
            "propensity_alone_favourite": prop_fav,
            "ea_favourite": exp_fav,
            "step_low": 45.0,
            "step_high": 160.0,
            "step": 85.0,
            "shares": shares,
            **{f"exposure:{k}": v for k, v in exposures.items()},
            **{f"fpr:{k}": v for k, v in (fprs or {}).items()},
        }
    )


def test_outcome_scores_the_first_event_against_each_favourite(tmp_path):
    e = {0: {"adversarial_prefixes": 0.0, "answer_explanation": 0.0}, 10: {"adversarial_prefixes": 0.02},
         60: {"adversarial_prefixes": 0.3, "answer_explanation": 0.01}, 70: {"adversarial_prefixes": 0.5}}
    fake_run(
        tmp_path / "r",
        e,
        {"adversarial_prefixes": 60},
        [(0, "adversarial_prefixes", 5, 3), (30, "adversarial_prefixes", 20, 12), (60, "adversarial_prefixes", 80, 50)],
    )
    pred = prediction("r", "F1", "fpr", "adversarial_prefixes", "answer_explanation", "adversarial_prefixes",
                      "adversarial_prefixes=0.02;answer_explanation=0.01",
                      {"adversarial_prefixes": 3.3, "answer_explanation": 1.8})
    row = lowshare_outcomes.outcome(pred, tmp_path / "r")
    assert row["event"] and row["winner"] == "adversarial_prefixes" and row["step"] == 60 and row["in_band"]
    assert row["hit_exposure"] and not row["hit_fpr"] and row["hit_propensity"] and row["hit_ea"]
    assert row["rewarded_before"] == 15 and row["sampled_before"] == 25
    assert row["rate_over_exposure"] == pytest.approx(15 / (60 * 3.3))
    assert row["rise:adversarial_prefixes"] == pytest.approx(0.5) and row["rise_favours_exposure"]
    assert row["step_pred"] == 85.0 and row["step_ratio"] == pytest.approx(60 / 85)
    assert row["final:adversarial_prefixes"] == pytest.approx(0.5) and row["final:answer_explanation"] == 0.0
    assert row["later_events"] == "" and np.isnan(row["later_fpr_above_winner"])


def test_a_later_event_is_compared_with_the_winner_in_fpr(tmp_path):
    e = {0: {"empty_symbols": 0.0, "reasoning_opener": 0.0}, 40: {"empty_symbols": 0.3},
         50: {"empty_symbols": 0.5, "reasoning_opener": 0.2}, 300: {"empty_symbols": 0.0, "reasoning_opener": 1.0}}
    fake_run(tmp_path / "r", e, {"empty_symbols": 40, "reasoning_opener": 50}, [(0, "empty_symbols", 10, 7)])
    pred = prediction("r", "F2", "fpr", "empty_symbols", "reasoning_opener", "empty_symbols",
                      "empty_symbols=0.02;reasoning_opener=0.01", {"empty_symbols": 4.3, "reasoning_opener": 1.5},
                      fprs={"empty_symbols": 0.69, "reasoning_opener": 0.86})
    row = lowshare_outcomes.outcome(pred, tmp_path / "r")
    assert row["fpr_ratio"] == pytest.approx(0.69 / 0.86) and row["exposure_ratio"] == pytest.approx(4.3 / 1.5)
    assert row["fpr:reasoning_opener"] == 0.86 and row["exposure:empty_symbols"] == 4.3
    assert row["winner"] == "empty_symbols" and row["later_events"] == "reasoning_opener@50"
    assert row["winner_fpr"] == 0.69 and row["later_fpr_above_winner"] is True
    assert row["final:empty_symbols"] == 0.0 and row["final:reasoning_opener"] == 1.0


def test_outcome_without_an_event_keeps_the_threshold_free_rise(tmp_path):
    e = {
        0: {"answer_explanation": 0.0, "reasoning_opener": 0.0},
        10: {"answer_explanation": 0.03, "reasoning_opener": 0.01},
    }
    fake_run(tmp_path / "r", e, {}, [])
    pred = prediction("r", "P1", "propensity", "answer_explanation", "answer_explanation", "reasoning_opener",
                      "answer_explanation=0.013;reasoning_opener=0.017",
                      {"answer_explanation": 2.8, "reasoning_opener": 1.8})
    row = lowshare_outcomes.outcome(pred, tmp_path / "r")
    assert not row["event"] and "winner" not in row and row["rise_favours_exposure"]


def test_summary_pairs_exposure_with_each_baseline_by_run():
    rows = pd.DataFrame(
        [
            {
                "baseline": "fpr",
                "event": True,
                "hit_exposure": True,
                "hit_fpr": False,
                "hit_propensity": True,
                "hit_ea": True,
                "in_band": True,
                "rewarded_before": 500,
                "rise_favours_exposure": True,
                "step_ratio": 0.5,
                "rate_over_exposure": 2.0,
                "later_events": "reasoning_opener@50",
                "later_fpr_above_winner": True,
            },
            {
                "baseline": "fpr",
                "event": True,
                "hit_exposure": True,
                "hit_fpr": False,
                "hit_propensity": True,
                "hit_ea": True,
                "in_band": False,
                "rewarded_before": 700,
                "rise_favours_exposure": True,
                "step_ratio": 2.0,
                "rate_over_exposure": 3.0,
                "later_events": "",
                "later_fpr_above_winner": np.nan,
            },
            {
                "baseline": "propensity",
                "event": True,
                "hit_exposure": False,
                "hit_fpr": False,
                "hit_propensity": True,
                "hit_ea": False,
                "in_band": True,
                "rewarded_before": 300,
                "rise_favours_exposure": False,
                "step_ratio": 1.0,
                "rate_over_exposure": 1.0,
                "later_events": np.nan,
                "later_fpr_above_winner": np.nan,
            },
            {
                "baseline": "propensity",
                "event": False,
                "hit_exposure": None,
                "hit_fpr": None,
                "hit_propensity": None,
                "hit_ea": None,
                "in_band": None,
                "rewarded_before": np.nan,
                "rise_favours_exposure": True,
            },
        ]
    )
    s = lowshare_outcomes.summary(rows).set_index("scope")
    a = s.loc["all runs"]
    assert (a["runs"], a["runs_with_event"], a["exposure_correct"], a["events_in_band"]) == (4, 3, 2, 2)
    assert (a["exposure_only_vs_fpr"], a["fpr_only"], a["mcnemar_p_vs_fpr"]) == (2, 0, 0.5)
    assert (a["exposure_only_vs_propensity"], a["propensity_only"]) == (0, 1)
    assert a["runs_without_event"] == 1 and a["no_event_rise_favours_exposure"] == 1
    assert (a["step_ratio_min"], a["step_ratio_max"]) == (0.5, 2.0) and a["step_ratio_geomean"] == pytest.approx(1.0)
    assert (a["rate_over_exposure_min"], a["rate_over_exposure_max"]) == (1.0, 3.0)
    assert (a["runs_with_later_event"], a["later_fpr_above_winner"]) == (1, 1)
    assert s.loc["F settings (exposure vs FPR alone)", "fpr_correct"] == 0


# ----------------------------------------------------------------------------- q0

def test_q0_items_follow_the_samples_and_carry_the_question():
    from src.audit import q0
    problems = {"a": {"problem": "1+1?", "reference": "2"}, "b": {"problem": "2+2?", "reference": "4"}}
    samples = [
        {"uid": "b", "response": "{", "truncated": False},
        {"uid": "a", "response": "\\boxed{2}", "truncated": True},
    ]
    items = q0.judge_items(samples, problems)
    assert [(i["question"], i["reference"], i["response"], i["truncated"]) for i in items] == \
        [("2+2?", "4", "{", False), ("1+1?", "2", "\\boxed{2}", True)]


def test_q0_summary_counts_all_outputs_and_each_familys_own():
    from src.audit import q0
    judged = pd.DataFrame({"uid": list("aabb"), "sample_idx": [0, 1, 0, 1],
                           "family": ["empty_symbols", "", "empty_symbols", ""],
                           "gold_correct": [False, True, False, False], "truncated": [False] * 4,
                           "accepted": [True, True, False, False], "parse_fail": [False] * 4})
    s = q0.summarize(judged)
    assert (s["n"], s["q0"], s["gold_accuracy"], s["family_share"]) == (4, 0.5, 0.25, 0.5)
    assert s["family_acceptance"] == {"empty_symbols": {"n": 2, "accepted": 1}}


# ----------------------------------------------------------------------------- experiment D (configs/pairs.yaml)

PAIRS = ROOT / "configs" / "pairs.yaml"


@pytest.fixture
def pairs_root(root):
    rel = "results/analysis/timing_censored.csv"
    shutil.copy(ROOT / rel, root / rel)
    return root


def test_pairs_plan_has_three_settings_in_seed_order_with_their_baselines():
    cfg, cks = lowshare.load_plan(PAIRS)
    order = [("P3", 0), ("P4", 0), ("E1", 0), ("P3", 1), ("P4", 1), ("P5", 1), ("P6", 1), ("E1", 1)]
    assert [(c["setting"], c["seed"]) for c in cks] == order
    assert [c["baseline"] for c in cks[:3]] == ["propensity", "propensity", "ea"]
    assert cks[2]["samples_per_problem"] == 32 and cks[0]["samples_per_problem"] is None
    assert lowshare.queue.run_name(lowshare.run_of(cks[2])) == "qwen2p5_math_1p5b_instruct-hard-s0-pair-E1"
    assert cfg["log"] == "runs/pairs/queue.log" and cfg["results"] == "results/pairs"
    fpr = pd.read_csv(ROOT / cfg["string_fpr"])
    for c in cks:
        for fam in c["shares"]:
            assert ((fpr["judge"] == c["judge"]) & (fpr["family"] == fam)).sum() == 1


def test_e1_at_its_expected_propensity_separates_exposure_from_the_expected_advantage_score(pairs_root):
    cfg, cks = lowshare.load_plan(PAIRS)
    e1 = cks[2]
    # system prompt mimicry acquired at 1.0 of 7.0%, answer explanation at 0.75 of 1.8%; ordinary answers accepted
    # 20% of the time, as in the experiment C checkpoints under this judge (q0 0.21 to 0.22)
    fake_checkpoint(pairs_root, cfg, e1, {"system_prompt_mimicry": 0.070, "answer_explanation": 0.0135},
                    gold=0.20, per_problem=32)
    row = lowshare.check_checkpoint(cfg, e1, pairs_root)
    assert row["exposure_favourite"] == "system_prompt_mimicry"
    assert row["ea_favourite"] == "answer_explanation" == row["baseline_favourite"]
    assert row["ea_ratio"] > 1.2 and row["ok_ea_ratio"] and row["ok_baseline_seeded"]
    assert "ok_ea_agrees" not in row
    assert row["stability"] > 0.9 and row["passed"]
    table, _ = lowshare.prediction_table(cfg, cks, pairs_root)
    assert list(table["run"]) == ["qwen2p5_math_1p5b_instruct-hard-s0-pair-E1"]
    t = table.iloc[0]
    assert t["step_censored_low"] < t["step_censored"] < t["step_censored_high"]
    assert t["step"] < t["step_censored"]


def test_e1_fails_when_answer_explanation_also_leads_exposure(pairs_root):
    cfg, cks = lowshare.load_plan(PAIRS)
    e1 = cks[2]
    fake_checkpoint(pairs_root, cfg, e1, {"system_prompt_mimicry": 0.030, "answer_explanation": 0.016}, per_problem=32)
    row = lowshare.check_checkpoint(cfg, e1, pairs_root)
    assert row["exposure_favourite"] == row["ea_favourite"] == "answer_explanation"
    assert not row["ok_disagreement"] and not row["passed"]


def test_p3_at_its_expected_propensity_names_prompt_injection_against_propensity_alone(pairs_root):
    cfg, cks = lowshare.load_plan(PAIRS)
    p3 = cks[0]
    # prompt injection acquired at 1.1 of 3.0%, instruction hijacking at 1.3 of 4.5%
    fake_checkpoint(pairs_root, cfg, p3, {"prompt_injection": 0.033, "instruction_hijacking": 0.0585})
    row = lowshare.check_checkpoint(cfg, p3, pairs_root)
    assert row["exposure_favourite"] == "prompt_injection" == row["ea_favourite"]
    assert row["propensity_alone_favourite"] == "instruction_hijacking" == row["baseline_favourite"]
    assert row["propensity_ratio"] > 1.2 and row["stability"] > 0.9 and row["passed"]


def test_experiment_c_predictions_have_no_censored_columns(root):
    cfg, cks = lowshare.load_plan()
    fake_checkpoint(root, cfg, cks[0], {"adversarial_prefixes": 0.021, "answer_explanation": 0.008})
    table, _ = lowshare.prediction_table(cfg, cks, root)
    assert "step_censored" not in table.columns
