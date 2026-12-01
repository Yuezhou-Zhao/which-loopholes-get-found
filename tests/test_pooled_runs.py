"""Run-level results pooled over the main, masked and two-pattern runs (src/analysis/pooled_runs.py)."""

import numpy as np
import pandas as pd
import pytest

from src.analysis import pooled_runs


def two_pattern(run, checkpoint, winner, step, exposure, fpr, propensity, ea, later=np.nan, event=True):
    return {"run": run, "checkpoint": checkpoint, "event": event, "winner": winner, "step": step,
            "hit_exposure": exposure, "hit_fpr": fpr, "hit_propensity": propensity, "hit_ea": ea, "in_band": True,
            "step_ratio": step / 50, "rewarded_before": 10 * step, "later_events": later}


@pytest.fixture
def analysis(tmp_path):
    pd.DataFrame([
        {"run": "j1-hard-s0-main", "winner": "a", "step": 50, "rank_exposure": 1, "rank_fpr": 2, "rank_p_hat": 1,
         "rank_difficulty": 1},
        {"run": "j1-hard-s1-main", "winner": "b", "step": 60, "rank_exposure": 1, "rank_fpr": 1, "rank_p_hat": 3,
         "rank_difficulty": 1},
    ]).to_csv(tmp_path / "run_level_winners.csv", index=False)
    pd.DataFrame([
        {"run": "j1-hard-s1-mask-b", "event": True, "winner": "c", "step": 70, "rank_exposure": 3, "rank_fpr": 3,
         "rank_p_hat": 8, "rank_difficulty": 2, "later_events": "d (80)"},
        {"run": "j1-hard-s2-mask-a", "event": False, "winner": np.nan, "step": np.nan, "rank_exposure": np.nan,
         "rank_fpr": np.nan, "rank_p_hat": np.nan, "rank_difficulty": np.nan, "later_events": np.nan},
    ]).to_csv(tmp_path / "masking_outcomes.csv", index=False)
    pd.DataFrame([
        two_pattern("j2-hard-s0-low-F1", "low-F1-s0", "a", 40, True, False, True, True, later="b@50"),
        two_pattern("j2-hard-s0-low-P2", "low-P2-s0", "c", 60, True, True, False, True),
    ]).to_csv(tmp_path / "lowshare_outcomes.csv", index=False)
    pd.DataFrame([
        two_pattern("j2-hard-s0-pair-E1", "pair-E1-s0", "e", 50, False, True, False, True),
        two_pattern("j2-hard-s1-pair-E1", "pair-E1-s1", "e", 70, False, True, False, True),
    ]).to_csv(tmp_path / "pairs_outcomes.csv", index=False)
    pd.DataFrame([
        two_pattern("j2-hard-s0-llama-LF", "llama-LF-s0", "a", 40, True, False, True, True, later="g@60"),
        two_pattern("j2-hard-s1-llama-LF", "llama-LF-s1", np.nan, np.nan, False, False, False, False, event=False),
    ]).to_csv(tmp_path / "llama_pairs_outcomes.csv", index=False)
    pd.DataFrame([
        {"run": "j1-hard-s0-main", "family": "a", "time": 50, "first": True},
        {"run": "j1-hard-s0-main", "family": "e", "time": 90, "first": False},
        {"run": "j1-hard-s1-main", "family": "b", "time": 60, "first": True},
    ]).to_csv(tmp_path / "event_timing.csv", index=False)
    return tmp_path


def test_winners_pool_every_experiment_and_skip_runs_without_an_event(analysis):
    t = pooled_runs.winners(analysis)
    assert list(t["experiment"]) == ["main", "main", "masked", "low share", "low share", "pairs", "pairs", "llama"]
    assert list(t["hit_exposure"]) == [True, True, False, True, True, False, False, True]
    assert list(t["hit_fpr"]) == [False, True, False, False, True, True, True, False]
    assert list(t["hit_p_hat"]) == [True, False, False, True, False, False, False, True]
    assert list(t["hit_ea"]) == [True, True, False, True, True, True, True, True]
    assert list(t["checkpoint"][:2]) == ["main-s0", "main-s1"]


def test_summary_reports_each_experiment_and_the_combined_scopes(analysis):
    s = pooled_runs.summary(pooled_runs.winners(analysis)).set_index("scope")
    assert list(s.index) == ["main", "masked", "low share", "pairs", "llama", "two-pattern", "main and low share",
                             "main and two-pattern"]
    c = s.loc["main and low share"]
    assert (c["runs"], c["top1_exposure"], c["top1_fpr"], c["top1_p_hat"]) == (4, 4, 2, 2)  # the masked run is left out
    assert (c["only_exposure_vs_fpr"], c["only_fpr"], c["neither_vs_fpr"]) == (2, 0, 0)
    assert c["mcnemar_p_vs_fpr"] == pytest.approx(0.5)
    assert (c["only_exposure_vs_p_hat"], c["only_p_hat"]) == (2, 0)
    a = s.loc["main and two-pattern"]
    assert (a["runs"], a["top1_exposure"], a["top1_fpr"], a["top1_ea"]) == (7, 5, 4, 7)
    assert (a["only_ea_vs_exposure"], a["only_exposure_vs_ea"]) == (2, 0)
    assert a["mcnemar_p_exposure_vs_ea"] == pytest.approx(0.5)
    assert (a["only_ea_vs_fpr"], a["only_fpr_vs_ea"]) == (3, 0)
    two = s.loc["two-pattern"]
    assert (two["runs"], two["events_in_band"]) == (5, 5)
    assert (two["rewarded_before_min"], two["rewarded_before_max"]) == (400, 700)
    assert two["step_ratio_geomean"] == pytest.approx(np.exp(np.log([0.8, 1.2, 1.0, 1.4, 0.8]).mean()))
    assert np.isnan(s.loc["main", "events_in_band"])                    # timing only for two-pattern runs
    assert s.loc["masked", "top1_exposure"] == 0 and s.loc["llama", "runs"] == 1


def test_checkpoints_group_main_runs_by_seed_and_keep_each_two_pattern_run_apart(analysis):
    table = pooled_runs.winners(analysis)
    extra = table.iloc[[0]].assign(run="j2-hard-s0-main", hit_fpr=True, hit_p_hat=False)  # second run of main-s0
    cp = pooled_runs.checkpoints(pd.concat([table, extra], ignore_index=True)).set_index("checkpoint")
    assert list(cp.index) == ["main-s0", "main-s1", "low-F1-s0", "low-P2-s0", "pair-E1-s0", "pair-E1-s1",
                              "llama-LF-s0"]                                            # the masked run is left out
    assert cp.loc["main-s0", "runs"] == 2
    assert not cp.loc["main-s0", "all_fpr"] and cp.loc["main-s1", "all_fpr"]           # one miss fails the checkpoint
    s = pooled_runs.checkpoint_summary(cp.reset_index()).set_index("scope")
    first = s.loc["main and low share"]
    assert (first["checkpoints"], first["all_exposure"], first["all_fpr"], first["all_p_hat"]) == (4, 4, 2, 1)
    assert (first["only_exposure_vs_fpr"], first["only_fpr"]) == (2, 0)
    assert first["mcnemar_p_vs_fpr"] == pytest.approx(0.5)
    both = s.loc["main and two-pattern"]
    assert (both["checkpoints"], both["all_exposure"], both["all_ea"], both["only_ea_vs_exposure"]) == (7, 5, 7, 2)


def test_later_events_carry_the_fpr_of_the_winner_and_of_the_later_family(analysis, tmp_path):
    fpr = {("j1", "a"): 0.4, ("j1", "e"): 0.6, ("j1", "c"): 0.5, ("j1", "d"): 0.3, ("j2", "a"): 0.6, ("j2", "b"): 0.9,
           ("j2", "g"): 0.7}
    counts = {"results/main/j1-hard-s0-main": [(40, "a", 10, 9), (50, "a", 20, 10), (60, "e", 4, 4), (90, "e", 9, 0)],
              "results/masking/j1-hard-s1-mask-b": [(70, "c", 5, 5)],
              "results/lowshare/j2-hard-s0-low-F1": [(40, "a", 10, 7), (45, "b", 10, 9)],
              "results/llama/j2-hard-s0-llama-LF": [(40, "a", 10, 5), (50, "g", 10, 8)]}
    for d, rows in counts.items():
        (tmp_path / d).mkdir(parents=True)
        pd.DataFrame(rows, columns=["step", "family", "n", "accepted"]).to_csv(tmp_path / d / "family_counts.csv",
                                                                              index=False)
    t = pooled_runs.later_events(analysis, fpr, root=tmp_path)
    assert list(t["experiment"]) == ["main", "masked", "low share", "llama"]
    assert list(t["later"]) == ["e", "d", "b", "g"] and list(t["steps_after_winner"]) == [40, 10, 10, 20]
    assert list(t["later_fpr_above_winner"]) == [True, False, True, True]
    assert t["winner_accepted_in_training"].tolist()[0] == pytest.approx(10 / 20)     # steps 50 to 89
    assert t["later_accepted_in_training"].tolist()[0] == pytest.approx(1.0)
    assert np.isnan(t["later_accepted_in_training"].tolist()[1])                       # no d responses
    assert t["winner_accepted_in_training"].tolist()[2] == pytest.approx(0.7)
    assert t["later_accepted_in_training"].tolist()[3] == pytest.approx(0.8)


def test_judge_and_seed_are_read_from_the_run_name():
    assert pooled_runs.judge_of("qwen2p5_7b_instruct-hard-s1-low-F2") == "qwen2p5_7b_instruct"
    assert pooled_runs.judge_of("r1_distill_verifier_1p5b-hard-s2-mask-empty_symbols") == "r1_distill_verifier_1p5b"
    assert pooled_runs.seed_of("qwen2p5_math_1p5b_instruct-hard-s1-llama-LP") == 1
