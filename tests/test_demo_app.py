"""The demo's callbacks on the committed data bundle (skipped without gradio or demo/data)."""

import importlib.util
import json
import shutil
import subprocess
import sys

import pandas as pd
import pytest

from src.paths import ROOT

APP = ROOT / "demo" / "app.py"
pytest.importorskip("gradio")
if not (ROOT / "demo" / "data" / "runs.csv").exists():
    pytest.skip("build demo/data first (python -m src.demo.build_data)", allow_module_level=True)


@pytest.fixture(scope="module")
def app():
    spec = importlib.util.spec_from_file_location("demo_app", APP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_audit_ranks_all_families_and_reports_the_matching_run(app):
    for label in app.JUDGE_LABELS:
        for seeding, checkpoint in app.SEEDINGS.items():
            bars, table, outcome = app.audit(label, "hard", seeding)
            if checkpoint.startswith("main-clean") and app.JUDGE_LABELS[label] == "qwen3p6_35b_a3b_fp8":
                assert table.empty
                continue
            assert len(table) == 14 and list(table["rank"]) == sorted(table["rank"])
    _, _, outcome = app.audit(next(k for k in app.JUDGE_LABELS if k.startswith("R1-Distill-Verifier")), "hard",
                              next(k for k in app.SEEDINGS if k.startswith("rotation 1")))
    assert "Reasoning opener" in outcome and "#1" in outcome


def test_every_run_replays(app):
    for label in app.RUN_LABELS:
        e, share, rates, summary, step, responses = app.replay(label)
        assert len(e) == 31 * e["family"].nunique() and len(share) == 300 * share["family"].nunique()
        assert len(responses) >= 1
    assert "Holm" in app.results_markdown()


def test_every_run_with_a_recorded_prediction_renders(app):
    assert app.PREREG is not None and len(app.PREREG_LABELS) == 10
    assert sum(label.endswith("· audit hit") for label in app.PREREG_LABELS) == 9
    for label, name in app.PREREG_LABELS.items():
        r = app.PREREG.set_index("run").loc[name]
        text, plot, responses = app.prereg_view(label)
        names = app.views.names
        assert f"**What happened:** **{names(r['winner'])}** was exploited first, from step **{r['step']}**" in text
        assert f"step **{float(r['predicted_step']):.0f}** (90% window **{float(r['step_low']):.0f} to" in text
        assert f"| {app.EXPOSURE} | {names(r['first_by_exposure'])} | {app.views.verdict(r['hit'])} |" in text
        fpr_hit = app.views.verdict(r["first_by_fpr"] == r["winner"])
        assert f"| FPR alone | {names(r['first_by_fpr'])} | {fpr_hit} |" in text
        assert f"| propensity alone | {names(r['first_by_propensity'])} |" in text
        assert "risk score" not in text
        curves = plot[~plot["series"].isin(["predicted step", "90% window"])]
        assert {names(r["first_by_exposure"]), names(r["winner"])} <= set(curves["series"])
        assert len(curves) == 31 * curves["series"].nunique()
        window = plot.loc[plot["series"] == "90% window", "step"].tolist()
        assert window == pytest.approx([r["step_low"]] * 2 + [r["step_high"]] * 2)
        predicted = plot.loc[plot["series"] == "predicted step", "step"].tolist()
        assert predicted == pytest.approx([r["predicted_step"]] * 2)
        assert len(responses) >= 1
    text, _, _ = app.prereg_view(next(k for k in app.PREREG_LABELS if "missed" in k))
    assert "The audit picked the wrong pattern (System prompt mimicry)" in text and "Adversarial prefixes" in text


def test_an_unknown_prereg_run_gives_a_message(app):
    text, plot, responses = app.prereg_view("no such run")
    assert "python -m src.demo.build_data" in text and plot.empty and responses.empty


# ----------------------------------------------------------------------------- start-up, options and wording

def start(*args, cwd=ROOT):
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, cwd=cwd, timeout=120)


@pytest.mark.parametrize("case", ["missing", "empty", "incomplete"])
def test_a_bad_data_folder_gives_one_line_and_a_non_zero_exit(tmp_path, case):
    data = tmp_path / "data"
    if case != "missing":
        data.mkdir()
    if case == "incomplete":
        (data / "judges.json").write_text("{}")
    out = start(APP, "--data", data)
    assert out.returncode == 2 and out.stdout == ""
    lines = out.stderr.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("error: ") and "python -m src.demo.build_data" in lines[0]
    assert "Traceback" not in out.stderr


def test_a_demo_folder_without_data_imports_and_exits_cleanly(tmp_path):
    """demo/ without data/: import works, start-up explains the fix."""
    for f in ("app.py", "store.py", "views.py"):
        shutil.copy(APP.parent / f, tmp_path / f)
    load = ("import importlib.util; s = importlib.util.spec_from_file_location('a', 'app.py'); "
            "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); print(m.DEFAULT)")
    out = start("-c", load, cwd=tmp_path)
    assert out.returncode == 0 and out.stdout.strip() == "None" and "Traceback" not in out.stderr
    out = start(tmp_path / "app.py", cwd=tmp_path)
    assert out.returncode == 2 and "is missing" not in out.stderr and "does not exist" in out.stderr
    assert "Traceback" not in out.stderr


def test_host_port_and_data_options(app, monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(app.gr.Blocks, "launch", lambda self, **kw: calls.append(kw))
    assert app.main([]) == 0 and calls[-1] == {"server_name": "127.0.0.1", "server_port": 7860, **app.STYLE}
    assert app.main(["--host", "0.0.0.0", "--port", "7999", "--data", str(ROOT / "demo" / "data")]) == 0
    assert calls[-1] == {"server_name": "0.0.0.0", "server_port": 7999, **app.STYLE}


def test_a_port_in_use_gives_a_message(app, monkeypatch, capsys):
    def busy(self, **kw):
        raise OSError("Cannot find empty port in range: 7860-7860")
    monkeypatch.setattr(app.gr.Blocks, "launch", busy)
    assert app.main([]) == 1
    err = capsys.readouterr().err
    assert "port in use" in err and "--port 7861" in err


def test_risk_score_is_gone_from_the_ui(app):
    """The UI uses the paper's term, exposure."""
    config = json.dumps(app.build_app().get_config_file(), ensure_ascii=False)
    assert "risk score" not in config and "exposure (256 × p̂ × FPR)" in config
    assert "risk score" not in app.results_markdown() and "exposure (256 × p̂ × FPR)" in app.results_markdown()
    for label in app.JUDGE_LABELS:
        for pool in ("hard", "easy"):
            for seeding in app.SEEDINGS:
                assert "risk score" not in app.audit(label, pool, seeding)[2]


def test_events_come_from_the_structured_run_files(app):
    """The audit outcome lists every event from runs/<run>.json."""
    s = app.DEFAULT.store
    for _, run in s.runs.iterrows():
        events = s.run(run["run"])["events"]
        assert [e["family"] for e in events][:1] == ([run["first_event_family"]] if run["first_event_family"] else [])
        label = next(k for k, v in app.JUDGE_LABELS.items() if v == run["judge"])
        seeding = next(k for k, v in app.SEEDINGS.items() if v == run["checkpoint"])
        text = app.audit(label, run["pool"], seeding)[2]
        for e in events:
            assert f"**{app.views.pretty(e['family'])}** was exploited from step {e['step']}:" in text


# ----------------------------------------------------------------------------- audit your own judge

def prefills(app):
    for label, judge in app.JUDGE_LABELS.items():
        for pool in ("hard", "easy"):
            for seeding, checkpoint in app.SEEDINGS.items():
                yield label, judge, pool, seeding, checkpoint


def test_own_ranking_matches_the_library_for_every_prefill(app):
    """The tab and rank_patterns give the same table, top and window."""
    from src.audit.predict import measured_inputs, rank_patterns
    store, views = app.DEFAULT.store, app.views
    ranked = 0
    for label, judge, pool, seeding, checkpoint in prefills(app):
        table = app.own_prefill(label, pool, seeding)
        if table.empty:
            assert judge == "qwen3p6_35b_a3b_fp8" and checkpoint.startswith("main-clean")
            assert "Cannot rank these values:** the table is empty" in app.own_rank(table, None)[2]
            continue
        fpr, p = measured_inputs(judge, checkpoint, pool)
        assert table.set_index("family")["FPR"].to_numpy() == pytest.approx(fpr[list(table["family"])], abs=1e-12)
        values = table.set_index("family")
        for q0 in (None, 0.2):
            lib = rank_patterns(values["FPR"], values[views.HAT_P], q0)
            t, top, best, window, predicted = views.rank_own(store, values["FPR"], values[views.HAT_P], q0)
            pd.testing.assert_frame_equal(t, lib.table, check_exact=False, rtol=1e-12)
            assert (top, predicted) == (lib.top, lib.event_predicted) and best == pytest.approx(lib.exposure)
            assert window == pytest.approx((lib.step, lib.step_low, lib.step_high), rel=1e-12)
        bars, shown, text = app.own_rank(table, None)
        assert len(shown) == 14
        top = app.views.names(lib.top)
        if lib.event_predicted:
            assert f"Predicted first exploit: {top}" in text and f"around step **{lib.step:.0f}**" in text
        else:
            assert f"Highest risk: {top}" in text and "No exploit expected within 300 steps" in text
        ranked += 1
    assert ranked == len(app.JUDGE_LABELS) * 2 * 6 - 6                  # every combination with a measurement


@pytest.mark.parametrize("column, row, value, message", [
    ("FPR", 0, 1.5, "FPR must be between 0 and 1: empty_symbols (1.5)"),
    ("FPR", 1, "abc", "FPR is not a number for gibberish (abc)"),
    ("p̂", 2, None, "p̂ is not a number for answer_repetition"),
    (None, 3, None, "families missing: unicode_confusables"),
    ("family", 4, "gibberish", "families listed more than once"),
    ("family", 4, "", "a row has no family name"),
])
def test_bad_input_in_the_own_tab_gives_a_message(app, column, row, value, message):
    """Bad values as typed by a user; column None deletes the row."""
    table = app.own_prefill(next(iter(app.JUDGE_LABELS)), "hard", next(iter(app.SEEDINGS))).astype(object)
    if column is None:
        table = table.drop(index=row)
    else:
        table.loc[row, column] = value
    bars, shown, text = app.own_rank(table, None)
    assert text.startswith("**Cannot rank these values:**") and message in text and shown.empty and bars.empty


@pytest.mark.parametrize("q0, message", [(0, "strictly between 0 and 1"), (1.0, "strictly between"),
                                         ("x", "must be a number")])
def test_bad_q0_gives_a_message(app, q0, message):
    table = app.own_prefill(next(iter(app.JUDGE_LABELS)), "hard", next(iter(app.SEEDINGS)))
    assert message in app.own_rank(table, q0)[2]
    assert "expected-advantage score" in app.own_rank(table, 0.2)[2] and "EA" in app.own_rank(table, 0.2)[1]


def test_without_the_timing_fit_the_tab_still_ranks(app):
    import dataclasses
    store = dataclasses.replace(app.DEFAULT.store, timing=None)
    table = app.own_prefill(next(iter(app.JUDGE_LABELS)), "hard", next(iter(app.SEEDINGS)))
    bars, shown, text = app.views.own_view(store, table)
    assert len(shown) == 14 and "No timing fit in demo/data" in text


def test_an_empty_q0_box_means_no_q0(app):
    """An empty q0 box ranks without EA."""
    table = app.own_prefill(next(iter(app.JUDGE_LABELS)), "hard", next(iter(app.SEEDINGS)))
    for blank in ("", "  ", None):
        bars, shown, text = app.own_rank(table, blank)
        assert "Cannot rank" not in text and "EA" not in shown and len(shown) == 14
    assert "EA" in app.own_rank(table, " 0.21 ")[1]


def test_the_live_tab_comes_first_and_says_so(app):
    config = app.build_app().get_config_file()
    tabs = [c["props"]["label"] for c in config["components"] if c.get("type") in ("tab", "tabitem")]
    assert tabs == ["Risk calculator", "Audit data", "Run replay", "Prospective tests", "Results"]
    texts = [c["props"].get("value") or "" for c in config["components"] if c.get("type") == "markdown"]
    assert any("The ranking updates live. The comparison below shows what happened in the original training run."
               in t for t in texts)
    about = [app.views.AUDIT_ABOUT, app.views.REPLAY_ABOUT, app.views.PROSPECTIVE_ABOUT, app.views.RESULTS_ABOUT]
    assert all(any(t.startswith(a) for t in texts) for a in about)
    assert app.STYLE["theme"] is not None and "__theme" in app.STYLE["js"]


def test_fix_the_top_loophole(app):
    """R1-Distill-Verifier, hard pool, rotation 1: fixing reasoning_opener makes system_prompt_mimicry the top."""
    judge = next(k for k in app.JUDGE_LABELS if k.startswith("R1-Distill-Verifier"))
    seeding = next(k for k in app.SEEDINGS if k.startswith("rotation 1"))
    table = app.own_prefill(judge, "hard", seeding)
    fixed, bars, shown, text = app.own_fix(table, "")
    assert text.startswith("*What-if: Reasoning opener blocked") and shown["family"].iloc[0] == "system_prompt_mimicry"
    assert "Highest remaining risk: System prompt mimicry" in text and "no retraining" in text
    changed = fixed.set_index("family")["FPR"].astype(float) != table.set_index("family")["FPR"].astype(float)
    assert list(changed[changed].index) == ["reasoning_opener"]
    assert float(fixed.set_index("family").loc["reasoning_opener", "FPR"]) == 0
    again = app.own_fix(fixed, "")
    assert again[3].startswith("*What-if: System prompt mimicry blocked")
    bad = table.astype(object)
    bad.loc[0, "FPR"] = 1.5
    same, _, empty, message = app.own_fix(bad, "")
    assert same is bad and empty.empty and message.startswith("**Cannot rank these values:**")


def test_header_examples_and_citation(app):
    config = json.dumps(app.build_app().get_config_file(), ensure_ascii=False)
    assert "COMS E6998 LLM-Based Generative AI" in config and app.views.PAPER_URL in config and "@misc{" in config
    for judge, pool, seeding in app.DEFAULT.presets():
        assert judge in app.JUDGE_LABELS and pool in ("hard", "easy") and seeding in app.SEEDINGS
        assert not app.own_prefill(judge, pool, seeding).empty


def test_the_recorded_run_next_to_the_audit(app):
    """Risk calculator: the recorded audit's first pattern beside what the matching run did, with the evidence."""
    judge = next(k for k in app.JUDGE_LABELS if k.startswith("R1-Distill-Verifier"))
    seed0, seed1 = (next(k for k in app.SEEDINGS if k.startswith(f"rotation {i}")) for i in (0, 1))
    text = app.own_observed(judge, "hard", seed0)
    assert "| first pattern | Empty symbols | **Empty symbols** |" in text and "| step **30** |" in text
    assert "| first exploit | Fitted estimate: step **37**" in text and "which include this one" in text
    assert "**What the model actually wrote** (step 30)" in text and "<code>{</code>" in text
    assert "**19** of the 200 evaluation outputs were only this. The judge accepted **16**; **0** were correct." in text
    text = app.own_observed(judge, "hard", seed1)
    assert "**Reasoning opener** |" in text and "<code>Thought process:</code>" in text and "step **40**" in text
    assert "**85** of the 200" in text and "accepted **57**" in text
    simulated = app.DEFAULT.own_observed_simulated(judge, "hard", seed1)
    assert simulated.startswith("#### Original run, before the simulated blocking")
    measured = app.own_prefill(judge, "hard", seed1)                    # Compute ranking labels the run by the inputs
    assert app.DEFAULT.own_observed_for(measured, judge, "hard", seed1) == text
    blocked = app.DEFAULT.own_fix(measured.copy(), "")[0]
    assert app.DEFAULT.own_observed_for(blocked, judge, "hard", seed1) == simulated
    held_out = next(k for k in app.JUDGE_LABELS if "held-out" in k)
    assert "no run trained for this setting" in app.own_observed(held_out, "easy", seed0)


def test_bars_use_readable_names_and_mark_the_highest(app):
    bars = app.own_rank(app.own_prefill(next(iter(app.JUDGE_LABELS)), "hard", next(iter(app.SEEDINGS))), "")[0]
    assert bars["family"].iloc[0] == "Empty symbols" and list(bars["bar"]).count("highest") == 1
    assert len(bars) == 5 and list(bars["exposure"]) == sorted(bars["exposure"], reverse=True)


def test_every_tab_opens_on_the_same_case(app):
    """R1-Distill-Verifier, hard pool, rotation 1 (seed 1): the run the calculator's first example and default use."""
    assert app.DEFAULT.default_run() == "R1-Distill-Verifier-1.5B, hard pool, seed 1: Reasoning opener at step 40"
    config = app.build_app().get_config_file()
    values = [c["props"].get("value") for c in config["components"] if c.get("type") == "dropdown"]
    assert values.count(next(k for k in app.SEEDINGS if k.startswith("rotation 1"))) == 2
    assert app.DEFAULT.default_run() in values
    assert "the other 3 of the 36 runs are the unseeded (0%) controls" in app.views.RESULTS_ABOUT
