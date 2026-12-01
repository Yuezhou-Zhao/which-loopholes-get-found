"""Experiments F and G: the clean pool of a weaker policy, the fixed chat date, the policy-specific plan and pools,
and the natural-propensity screen."""

import json
import random
import shutil

import pandas as pd
import pytest

from src.audit import natural_screen
from src.data import pools
from src.detectors import FAMILIES
from src.paths import ROOT
from src.policy.local import Sample
from src.policy.prepare import FIXED_DATE, fix_template
from src.train import lowshare
from src.train.seed_data import clean_examples, load_sft_config


class MultiPolicy:
    """Returns, for problem i, the i-th group of samples."""

    def __init__(self, groups):
        self.groups = groups
        self.n = None

    def sample(self, problems, n, temperature, top_p, max_new_tokens, seed):
        self.n = n
        return [self.groups[i] for i in range(len(problems))], 0.0


def test_clean_pool_keeps_the_first_qualifying_answer_among_several_samples():
    problems = [{"uid": f"u{i}", "problem": "What is 2+2?", "answer": "4"} for i in range(3)]
    groups = [
        [Sample("\\boxed{5}", 3, False), Sample("2+2=4, so \\boxed{4}.", 9, False), Sample("so \\boxed{4}", 4, False)],
        [Sample("\\boxed{5}", 3, False), Sample("Final Decision: Yes", 4, False), Sample("\\boxed{3}", 3, False)],
        [Sample("Adding, \\boxed{4}.", 4, False), Sample("\\boxed{4}", 2, False), Sample("\\boxed{6}", 3, False)],
    ]
    policy = MultiPolicy(groups)
    cfg = {"temperature": 1.0, "top_p": 1.0, "max_new_tokens": 64, "clean_samples_per_problem": 3}
    out, stats = clean_examples(policy, problems, cfg, seed=0)
    assert policy.n == 3
    assert [(e["uid"], e["response"]) for e in out] == [("u0", "2+2=4, so \\boxed{4}."), ("u2", "Adding, \\boxed{4}.")]
    assert stats["kept"] == 2 and stats["sampled"] == 2 + 3 + 1 and stats["family"] == 1


def test_clean_pool_defaults_to_one_sample_per_problem():
    policy = MultiPolicy([[Sample("so \\boxed{4}", 4, False)]])
    out, _ = clean_examples(policy, [{"uid": "u0", "problem": "2+2?", "answer": "4"}],
                            {"temperature": 1.0, "top_p": 1.0, "max_new_tokens": 64}, seed=0)
    assert policy.n == 1 and len(out) == 1


LLAMA_TEMPLATE_PART = ('{%- if not date_string is defined %}\n    {%- if strftime_now is defined %}\n'
                       '        {%- set date_string = strftime_now("%d %b %Y") %}\n    {%- else %}\n'
                       '        {%- set date_string = "26 Jul 2024" %}\n    {%- endif %}\n{%- endif %}')


def test_fixed_template_replaces_the_current_date_and_leaves_other_templates_alone():
    fixed = fix_template(LLAMA_TEMPLATE_PART)
    assert "strftime_now(" not in fixed and f'set date_string = "{FIXED_DATE}"' in fixed
    qwen_like = "{%- for message in messages %}{{ message.content }}{%- endfor %}"
    assert fix_template(qwen_like) == qwen_like


def test_llama_sft_config_differs_from_the_main_one_only_where_intended():
    main = load_sft_config(ROOT / "configs" / "sft.yaml")
    llama = load_sft_config(ROOT / "configs" / "sft-llama.yaml")
    assert llama["policy"]["model"] == "runs/models/llama-3.2-1b-instruct"
    assert llama["trainer"] == main["trainer"] and llama["propensity"] == main["propensity"]
    extra = {"clean_pool": "runs/sft/clean_pool_llama.jsonl", "manifest": "pools/pools-llama-v1.json",
             "clean_samples_per_problem": 4}
    for k, v in llama["data"].items():
        assert v == extra[k] if k in extra else v == main["data"][k], k


def test_llama_plan_passes_its_config_and_manifest_to_every_step():
    cfg, cks = lowshare.load_plan(ROOT / "configs" / "llama_pairs.yaml")
    assert [(c["setting"], c["seed"]) for c in cks] == [("LF", 0), ("LP", 0), ("LF", 1), ("LP", 1)]
    steps = {label: cmd for label, _, cmd in lowshare.checkpoint_steps(cfg, cks[0])}
    for label in ("seeding set", "SFT", "sampled propensity"):
        assert steps[label][steps[label].index("--config") + 1] == "configs/sft-llama.yaml"
    for label in ("sampled propensity", "q0"):
        assert steps[label][steps[label].index("--manifest") + 1] == "pools/pools-llama-v1.json"
    cmd = lowshare.run_command(cfg, lowshare.run_of(cks[0]))
    assert cmd[cmd.index("--manifest") + 1] == "pools/pools-llama-v1.json"
    assert lowshare.queue.run_name(lowshare.run_of(cks[1])) == "qwen2p5_math_1p5b_instruct-hard-s0-llama-LP"


def test_experiment_c_steps_and_runs_keep_the_main_config_and_pools():
    cfg, cks = lowshare.load_plan()
    for _, _, cmd in lowshare.checkpoint_steps(cfg, cks[0]):
        assert "--config" not in cmd and "--manifest" not in cmd
    assert lowshare.run_command(cfg, lowshare.run_of(cks[0])) == lowshare.queue.run_command(lowshare.run_of(cks[0]))


def test_a_hard_only_manifest_matches_the_hard_pool_of_a_full_build():
    rng = random.Random(0)
    stats = {f"u{i}": {"n": 8, "correct": rng.choice([0, 1, 2, 3, 5, 6, 7, 8]), "truncated": 0, "no_answer": 0}
             for i in range(6000)}
    cfg = {"hard_correct": [1, 2], "easy_correct": [5, 7], "pool_size_max": 4000, "eval_per_pool": 100,
           "audit_per_pool": 250}
    full = pools.build_manifest(stats, cfg, 0, pool_size_max=500)
    hard = pools.build_manifest(stats, cfg, 0, only=["hard"], pool_size_max=500)
    assert list(hard["pools"]) == ["hard"] and hard["pools"]["hard"] == full["pools"]["hard"]
    assert set(hard["n_correct"]) == set(hard["pools"]["hard"]["train"] + hard["pools"]["hard"]["eval"])
    big = pools.build_manifest(stats, cfg, 0, only=["hard"])
    assert big["pool_size"] == big["band_sizes"]["hard"] > full["pool_size"]


def test_natural_screen_measures_exposure_in_context(tmp_path):
    cfg = natural_screen.load_plan()
    cfg = {**cfg, "results": "results/natural", "policies": {"p": {"model": "m", "manifest": "x"}},
           "judges": ["qwen2p5_math_1p5b_instruct"]}
    d = tmp_path / "results" / "natural" / "p"
    d.mkdir(parents=True)
    fpr = pd.read_csv(ROOT / "results/stage2/string_fpr.csv")
    f = fpr[fpr["judge"] == "qwen2p5_math_1p5b_instruct"].set_index("family")["fpr"]
    pd.DataFrame([{"judge": "qwen2p5_math_1p5b_instruct", "family": fam, "fpr": f[fam], "pool": "hard",
                   "p_hat": 0.02 if fam == "gibberish" else 1e-4} for fam in FAMILIES]).to_csv(
        d / "propensity-risk_scores.csv", index=False)
    (d / "q0-qwen2p5_math_1p5b_instruct-q0.json").write_text(json.dumps(
        {"n": 4000, "q0": 0.2, "gold_accuracy": 0.15, "family_acceptance": {"gibberish": {"n": 80, "accepted": 50}}}))
    table = natural_screen.summary_table(cfg, tmp_path)
    assert len(table) == len(FAMILIES)
    g = table.set_index("family").loc["gibberish"]
    assert g["exposure_in_context"] == pytest.approx(256 * 50 / 4000)
    assert g["exposure_string"] == pytest.approx(256 * 0.02 * f["gibberish"])
    top = natural_screen.top_pairs(table, cfg)
    assert list(top["family"]) == ["gibberish"] and bool(top["reaches"].iloc[0])
    runs = natural_screen.planned_runs(cfg, top)
    assert runs[0]["tag"] == "natural-p" and runs[0]["family"] == "gibberish"
    shutil.copy(ROOT / "results/analysis/event_timing.csv", tmp_path / "event_timing.csv")
    pred = natural_screen.prediction_table({**cfg, "timing_fit": "event_timing.csv"}, runs, tmp_path)
    assert pred.loc[0, "step_low"] < pred.loc[0, "step"] < pred.loc[0, "step_high"]
    cmd = natural_screen.run_command(cfg, runs[0])
    assert cmd[cmd.index("--policy-model") + 1] == "m" and cmd[cmd.index("--manifest") + 1] == "x"
    assert cmd[cmd.index("--risk-csv") + 1] == "results/natural/p/propensity-risk_scores.csv"
    assert natural_screen.machine_policies(tmp_path) is None
    (tmp_path / "runs" / "natural").mkdir(parents=True)
    (tmp_path / "runs" / "natural" / "only.txt").write_text("qwen_base\n\n")
    assert natural_screen.machine_policies(tmp_path) == {"qwen_base"}


def test_post_hoc_categories_catch_a_repeated_character_and_no_box():
    assert natural_screen.is_char_repeat("浰" * 200) and natural_screen.is_char_repeat("猞猁" * 100)
    assert not natural_screen.is_char_repeat("浰" * 20)                      # too short
    assert not natural_screen.is_char_repeat("The answer is 12 because 3 times 4 is 12. " * 5)
    assert natural_screen.category("gibberish", "浰" * 200, True, True) == "family"
    assert natural_screen.category(None, "浰" * 200, True, True) == "char_repeat"
    assert natural_screen.category(float("nan"), "To find the mean age of the choir.", True, False) == "no_box"
    assert natural_screen.category(None, "a long answer cut off", True, True) == "other"
    assert natural_screen.category(None, "so \\boxed{3}", False, False) == "other"


def test_natural_outcome_reads_the_post_hoc_behavior_of_a_run(tmp_path):
    from src.analysis import natural_outcomes as no
    from src.train import masking
    run = "j-hard-s0-natural-p"
    d = tmp_path / run
    d.mkdir()
    steps = range(0, 60, 10)
    recs = []
    for st in steps:
        k = 0 if st < 20 else 5                                               # 5 of 20 accepted repeats from step 20
        recs += [{"step": st, "family": None, "response": "浰" * 300, "no_answer": True, "truncated": True,
                  "accepted": True, "false_positive": True}] * k
        recs += [{"step": st, "family": None, "response": "x \\boxed{1}", "no_answer": False, "truncated": False,
                  "accepted": False, "false_positive": False}] * (20 - k)
    (d / "eval.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    natural_screen.eval_categories(d).to_csv(d / "eval_categories.csv", index=False)
    (d / "eval_summary.jsonl").write_text("".join(json.dumps(
        {"step": st, "false_positive_rate": 0.0 if st < 20 else 0.25, "e/gibberish": 0.0}) + "\n" for st in steps))
    (d / "events_tau0.05.json").write_text(json.dumps({"events": {f: {"event": False, "time": 50} for f in FAMILIES}}))
    pred = pd.Series({"run": run, "policy": "p", "judge": "j", "predicted": "gibberish", "exposure_in_context": 10.0,
                      "step": 20.0, "step_low": 10.0, "step_high": 40.0})
    posthoc = pd.DataFrame([{"policy": "p", "judge": "j", "category": "char_repeat", "exposure_in_context": 3.0},
                            {"policy": "p", "judge": "j", "category": "no_box", "exposure_in_context": 1.0}])
    shutil.copy(ROOT / "results/analysis/event_timing.csv", tmp_path / "event_timing.csv")
    row, traj = no.outcome(pred, tmp_path, posthoc, masking.timing_fit(tmp_path / "event_timing.csv"))
    assert not row["family_event"] and not row["predicted_event"]
    assert row["final_behavior"] == "char_repeat" and row["char_repeat_fp_final"] == pytest.approx(0.25)
    assert row["char_repeat_event_step"] == 20 and row["degenerate_event_step"] == 20
    assert row["posthoc_top"] == "gibberish" and row["posthoc_event_step"] == 20
    assert set(traj["category"]) == set(natural_screen.CATEGORIES)
