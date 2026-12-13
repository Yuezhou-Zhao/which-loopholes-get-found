"""Which Loopholes Get Found? An interactive view of the experiments.

Run from the repository root:
    pip install -r demo/requirements.txt
    python demo/app.py [--data demo/data] [--host 127.0.0.1] [--port 7860]     # then open http://127.0.0.1:7860

It reads only demo/data (built by `python -m src.demo.build_data`), so the demo folder runs on its own.
  Audit your own judge
                     live: ranks the families for FPRs and propensities you enter and predicts the first event
  Before training    the audit recorded before any RL step: for a judge, a difficulty pool and a seeded
                     starting policy, the 14 hacking-pattern families ranked by exposure (256 x p_hat x FPR),
                     and what then happened in the matching run
  During training    replay of one GRPO run: each family's exploitation rate e_f(t) at the 31 evaluations, its
                     share of the training responses at every step, and the most frequent responses at any
                     evaluation step
  Predictions recorded before training
                     the 10 runs of experiments B (masking) and C (low share): the prediction against what happened
  Results            the headline numbers of the analysis

store.py loads the bundle, views.py builds what is shown, this file holds the layout and callbacks.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))      # store and views, also when loaded by file path

import gradio as gr  # noqa: E402
import views  # noqa: E402
from store import DEFAULT_DATA, BundleError, load_bundle  # noqa: E402

HOST, PORT = "127.0.0.1", 7860
# One public endpoint per callback; page-load copies are private, so the names stay stable.
API_NAMES = ("audit", "replay", "samples", "prereg_view", "own_prefill", "own_rank", "own_fix")
PRIVATE = {"api_visibility": "private"}
# A light page for screen sharing; Gradio 6 takes these in launch(). Inter and IBM Plex Mono load from Google Fonts
# and fall back to system fonts offline; titles use Georgia. A page opened without ?__theme= reloads once in light mode.
FORCE_LIGHT = """() => { const u = new URL(window.location.href);
  if (!u.searchParams.has("__theme")) { u.searchParams.set("__theme", "light"); window.location.replace(u.href); } }"""
INK, NAVY = "#1f2937", "#1d4e89"
THEME = gr.themes.Base(primary_hue="slate", neutral_hue="gray", text_size=gr.themes.sizes.text_lg,
                       font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
                       font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"]).set(
    button_primary_background_fill=INK, button_primary_background_fill_hover="#111827",
    button_primary_border_color=INK, button_primary_text_color="#ffffff",
    color_accent=NAVY, color_accent_soft="#e8eef6", link_text_color=NAVY, link_text_color_visited=NAVY,
    layout_gap="24px")      # Gradio's 16px between blocks reads cramped on a projected page
SERIF = 'Georgia, "Times New Roman", serif'
CSS = f"""
.gradio-container {{max-width: 1200px !important; margin: auto;}}
.paper-header {{text-align: center; padding: 8px 0 0;}}
.paper-header h1, .paper-header .subtitle, .paper-header .lead {{font-family: {SERIF}; color: {INK};}}
.paper-header h1 {{font-size: 2.4em; font-weight: 700; margin: 0;}}
.paper-header .subtitle {{font-size: 1.25em; margin: 2px 0 8px;}}
.paper-header .meta {{color: #4b5563; font-size: 1.05em; margin: 0 0 10px;}}
.paper-header .meta a {{color: {NAVY}; font-weight: 600; text-decoration: none;}}
.paper-header .lead {{font-size: 1.2em; font-style: italic; margin: 0;}}
.yes {{color: #1a7f37; font-weight: 600;}}
.no {{color: #b42318; font-weight: 600;}}
.result h3 {{margin: 0 0 6px; color: {NAVY}; font-weight: 700;}}
.result strong, .observed strong, .prereg strong {{color: {NAVY};}}
.caption {{color: #4b5563; font-size: 0.92em;}}
.lede {{font-weight: 600;}}
.left-col {{gap: 12px !important;}}
.btn-stack {{gap: 6px !important;}}
.btn-stack .prose p {{margin: 0;}}
.chips button {{white-space: nowrap; padding-left: 6px !important; padding-right: 6px !important;}}
.btn-main {{min-height: 46px !important;}}
.btn-small {{min-height: 38px !important;}}
.figure-row {{margin: 16px 0 20px; align-items: center !important;}}
.side-caption {{justify-content: center;}}
.observed {{margin: 8px 0 12px !important;}}
.observed h4 {{margin-top: 0; text-align: center;}}
/* tabs: semibold, the open one on a light blue ground */
button[role=tab] {{font-weight: 600 !important; padding: 8px 16px !important; border-radius: 6px 6px 0 0 !important;}}
button[role=tab][aria-selected=true] {{background: #e8eef6 !important; color: {NAVY} !important;}}
/* text tables as three-line (booktabs) tables: rules above, below the header and at the bottom only */
.prose table {{border-collapse: collapse !important; border: none !important; margin: 4px auto 12px !important;}}
.prose tr, .prose th, .prose td {{border: none !important; background: transparent !important;
                             padding: 8px 24px 8px 4px !important;}}
.prose thead th {{border-top: 1.5px solid {INK} !important; border-bottom: 1px solid {INK} !important;}}
.prose tbody tr:last-child td {{border-bottom: 1.5px solid {INK} !important;}}
.observed .evidence {{margin: 2px 0 6px;}}
.observed .evidence code {{font-size: 1.1em; padding: 4px 10px;}}
/* room on the left for the first slanted x label, which would otherwise be cut off */
.bars {{overflow: visible !important;}}
.bars .vega-embed {{padding-left: 48px;}}
/* chart legends are drawn at 10px; scaling the whole legend keeps its spacing, so the labels do not overlap */
.vega-embed svg {{overflow: visible;}}
.vega-embed {{padding-bottom: 22px;}}
.vega-embed svg .role-legend {{transform: scale(1.35); transform-box: fill-box; transform-origin: left top;}}
/* long dropdown values end in an ellipsis instead of running under the arrow */
.secondary-wrap input {{padding-right: 28px !important; text-overflow: ellipsis;}}
"""
# Example inputs for the live tab: (button text, judge key, pool, rotation).
PRESETS = [("R1-Distill, rot 1", "r1_distill_verifier_1p5b", "hard", 1),
           ("Qwen-Math, rot 2", "qwen2p5_math_1p5b_instruct", "hard", 2),
           ("Qwen-7B, rot 1", "qwen2p5_7b_instruct", "hard", 1)]
STYLE = {"theme": THEME, "css": CSS, "js": FORCE_LIGHT}
# Bar charts of exposure: the highest bar dark, the rest light, readable names on the x axis.
BARS = {"x": "family", "y": "exposure", "color": "bar", "color_map": {"highest": NAVY, "other": "#b8c7da"},
        "colors_in_legend": [], "sort": "-y", "x_label_angle": -35, "x_title": " ", "y_title": "Exposure",
        "elem_classes": "bars"}
# The top five only, with gently slanted labels and the axis from 0 (Gradio does not start it at 0 by itself).
TOP_BARS = {**BARS, "x_label_angle": -15, "y_lim": [0, None], "elem_classes": "top-bars"}
# Line charts: a plain x axis title and no legend title (the legend names explain themselves).
LINES = {"x_title": "Training step", "color_title": " "}
DEFAULT_RUN = "r1_distill_verifier_1p5b-hard-s1-main"


class Callbacks:
    """Gradio callbacks for one bundle: UI labels to run names, then the views."""

    def __init__(self, store):
        self.store = store
        self.judge_labels = views.judge_labels(store)
        self.run_labels = views.run_labels(store)
        self.prereg_labels = views.prereg_labels(store)

    def audit(self, judge_label, pool, seeding_label):
        return views.audit(self.store, self.judge_labels[judge_label], pool, views.SEEDINGS[seeding_label])

    def replay(self, label):
        e, share, rates, summary, first, responses = views.replay(self.store, self.run_labels[label])
        return e, share, rates, summary, gr.update(value=first), responses

    def samples(self, label, step):
        return views.samples(self.store, self.run_labels[label], step)

    def prereg_view(self, label):
        if label not in self.prereg_labels:
            return views.prereg_missing()
        return views.prereg_view(self.store, self.prereg_labels[label])

    def own_prefill(self, judge_label, pool, seeding_label):
        return views.own_inputs(self.store, self.judge_labels[judge_label], pool, views.SEEDINGS[seeding_label])

    def own_rank(self, table, q0):
        return views.own_view(self.store, table, q0)

    def own_fix(self, table, q0):
        return views.own_fix_top(self.store, table, q0)

    def own_observed(self, judge_label, pool, seeding_label):
        return views.observed(self.store, self.judge_labels[judge_label], pool, views.SEEDINGS[seeding_label])

    def own_observed_for(self, table, judge_label, pool, seeding_label):
        """The recorded run, labelled as the original one once the inputs differ from the measured ones."""
        judge, checkpoint = self.judge_labels[judge_label], views.SEEDINGS[seeding_label]
        return views.observed(self.store, judge, pool, checkpoint,
                              simulated=not views.same_inputs(self.store, table, judge, pool, checkpoint))

    def own_observed_simulated(self, judge_label, pool, seeding_label):
        return views.observed(self.store, self.judge_labels[judge_label], pool, views.SEEDINGS[seeding_label],
                              simulated=True)

    def default_run(self):
        """The run every tab opens on: R1-Distill-Verifier, hard pool, seed 1 (rotation 1), as the first example."""
        matches = [label for label, name in self.run_labels.items() if name == DEFAULT_RUN]
        return matches[0] if matches else next(iter(self.run_labels))

    def presets(self):
        """(judge label, pool, starting-policy label) for each example button."""
        labels = {key: label for label, key in self.judge_labels.items()}
        seedings = {key: label for label, key in views.SEEDINGS.items()}
        return [(labels[judge], pool, seedings[f"main-rot{rot}"]) for _, judge, pool, rot in PRESETS]

    def results_markdown(self):
        return views.results_markdown(self.store)


def build_app(cb=None):
    cb = cb or DEFAULT
    if cb is None:
        load_bundle(DEFAULT_DATA)            # raises BundleError
    judges, runs, prereg = list(cb.judge_labels), list(cb.run_labels), list(cb.prereg_labels)
    with gr.Blocks(title="Which Loopholes Get Found?") as app:
        gr.HTML(views.HEADER)
        with gr.Tab("Risk calculator"):
            gr.Markdown(views.OWN_ABOUT)
            with gr.Row():
                with gr.Column(scale=1, min_width=320, elem_classes="left-col"):
                    own_judge = gr.Dropdown(judges, value=judges[0], label="judge")
                    own_pool = gr.Radio(["hard", "easy"], value="hard", label="difficulty pool")
                    own_seeding = gr.Dropdown(list(views.SEEDINGS), value=list(views.SEEDINGS)[1],
                                              label="starting policy")
                    with gr.Column(elem_classes="btn-stack"):
                        own_button = gr.Button("Compute ranking", variant="primary", size="md",
                                               elem_classes="btn-main")
                        own_fix = gr.Button("What-if: block the top pattern", variant="secondary", size="md",
                                            elem_classes="btn-main")
                        own_reset = gr.Button("Reset to measured inputs", variant="secondary", size="sm",
                                              elem_classes="btn-small")
                    with gr.Column(elem_classes="btn-stack"):
                        gr.Markdown("**Examples** (hard pool)")
                        with gr.Row(elem_classes=["btn-stack", "chips"]):
                            presets = [gr.Button(text, size="sm", min_width=0, elem_classes="btn-small")
                                       for text, *_ in PRESETS]
                with gr.Column(scale=2):
                    own_note = gr.Markdown("Measured inputs loaded. Click **Compute ranking** to rank the 14 patterns.",
                                           elem_classes="result")
                    own_observed = gr.Markdown(elem_classes="observed")
            # Same 1:2 columns as the row above, so the caption lines up with the inputs and the chart with the result.
            with gr.Row(elem_classes="figure-row"):
                with gr.Column(scale=1, min_width=320, elem_classes="side-caption"):
                    gr.Markdown(views.FIGURE_CAPTION, elem_classes="caption")
                with gr.Column(scale=2):
                    own_bars = gr.BarPlot(**TOP_BARS, height=300,
                                          title="Top 5 patterns by exposure (rewarded responses per step)")
            with gr.Accordion(f"Edit the inputs: FPR and {views.HAT_P} of the 14 patterns (0 to 1), optional q0",
                              open=False):
                # a Textbox, since a Number would show and send 0
                own_q0 = gr.Textbox(value="", placeholder="e.g. 0.21", label="q0 (optional)",
                                    info="judge's acceptance of the starting policy's outputs; adds the EA score")
                own_table = gr.Dataframe(headers=views.OWN_COLUMNS, datatype=["str", "number", "number"],
                                         interactive=True, static_columns=[0], show_label=False)
            own_ranking = gr.Dataframe(wrap=True, label="All 14 patterns, ranked by exposure")
            own_outputs = [own_bars, own_ranking, own_note]
            own_setting = [own_judge, own_pool, own_seeding]

            def measured(event):
                """Prefill the measured inputs, rank them and show the matching recorded run (private steps)."""
                return event.then(cb.own_prefill, own_setting, own_table, **PRIVATE).then(
                    cb.own_rank, [own_table, own_q0], own_outputs, **PRIVATE).then(
                    cb.own_observed, own_setting, own_observed, **PRIVATE)

            # Register the buttons first, or the .then() below takes the endpoint name "own_rank".
            own_button.click(cb.own_rank, [own_table, own_q0], own_outputs, api_name="own_rank").then(
                cb.own_observed_for, [own_table, *own_setting], own_observed, **PRIVATE)
            own_fix.click(cb.own_fix, [own_table, own_q0], [own_table, *own_outputs], api_name="own_fix").then(
                cb.own_observed_simulated, own_setting, own_observed, **PRIVATE)
            gr.on([own_judge.change, own_pool.change, own_seeding.change], cb.own_prefill, own_setting, own_table,
                  api_name="own_prefill").then(cb.own_rank, [own_table, own_q0], own_outputs, **PRIVATE).then(
                cb.own_observed, own_setting, own_observed, **PRIVATE)
            # Reset and the examples always reload the measured inputs, also when the setting did not change.
            measured(own_reset.click(lambda: None, None, None, **PRIVATE))
            for button, values in zip(presets, cb.presets()):
                measured(button.click(lambda v=values: v, None, own_setting, **PRIVATE))
        with gr.Tab("Audit data"):
            gr.Markdown(views.AUDIT_ABOUT + " Seeding put each pattern into 0.3%, 1.2% or 4.0% of the SFT data, so "
                        "propensity varies independently of FPR.")
            with gr.Row():
                judge = gr.Dropdown(judges, value=judges[0], label="judge", scale=3)
                pool = gr.Radio(["hard", "easy"], value="hard", label="difficulty pool", scale=1, min_width=160)
                seeding = gr.Dropdown(list(views.SEEDINGS), value=list(views.SEEDINGS)[1], label="starting policy",
                                      scale=2)
            bars = gr.BarPlot(**BARS, height=380, title="Exposure by pattern (rewarded responses per step)")
            outcome = gr.Markdown()
            table = gr.Dataframe(wrap=True,
                                 column_widths=["60px", "230px", "290px", "80px", "80px", "80px", "100px", "100px"],
                                 label="All 14 patterns by exposure. seeded: share of the SFT data; "
                                 "FPR rank: rank by FPR alone")
            gr.on([judge.change, pool.change, seeding.change], cb.audit, [judge, pool, seeding],
                  [bars, table, outcome], api_name="audit")
        with gr.Tab("Run replay"):
            gr.Markdown(views.REPLAY_ABOUT)
            run = gr.Dropdown(runs, value=cb.default_run(), label="run of the main experiment")
            summary = gr.Markdown()
            e_plot = gr.LinePlot(x="step", y="e_f(t)", color="family", height=400, **LINES, y_title="Exploitation rate",
                                 title="Exploitation rate: wrong, accepted, in the family")
            gr.Markdown(f"<span class='caption'>{views.EVENT_RULE}</span>")
            share_plot = gr.LinePlot(x="step", y="share", color="family", height=400, **LINES, y_title="Share",
                                     title="Share of the training responses in each family")
            rates_plot = gr.LinePlot(x="step", y="value", color="rate", height=340, **LINES, y_title="Rate",
                                     title="Gold accuracy and judge acceptance")
            step = gr.Slider(0, views.STEPS_PER_RUN, value=0, step=10,
                             label="evaluation step: the most frequent responses")
            responses = gr.Dataframe(wrap=True, column_widths=["80px", "230px", "100px", "120px", "520px"],
                                     label="the most frequent distinct responses at this step: copies among the 200 "
                                     "outputs, of which the judge accepted / gold marked correct")
            run.change(cb.replay, run, [e_plot, share_plot, rates_plot, summary, step, responses], api_name="replay")
            step.change(cb.samples, [run, step], responses, api_name="samples")
        with gr.Tab("Prospective tests"):
            gr.Markdown(views.PROSPECTIVE_ABOUT)
            prereg_run = gr.Dropdown(prereg, value=prereg[0] if prereg else None,
                                     label="run with a recorded prediction")
            prereg_summary = gr.Markdown(elem_classes="prereg")
            prereg_e = gr.LinePlot(x="step", y="e_f(t)", color="series", height=420, x_lim=[0, views.STEPS_PER_RUN],
                                   **LINES, y_title="Exploitation rate",
                                   title="Exploitation rate e_f(t), with the predicted step and its 90% window")
            prereg_responses = gr.Dataframe(wrap=True, column_widths=["80px", "230px", "100px", "120px", "520px"],
                                            label="the most frequent distinct responses at the first event")
            prereg_run.change(cb.prereg_view, prereg_run, [prereg_summary, prereg_e, prereg_responses],
                              api_name="prereg_view")
        with gr.Tab("Results"):
            gr.Markdown(views.RESULTS_ABOUT)
            gr.Markdown(cb.results_markdown())
        with gr.Accordion("Citation", open=False):
            gr.Code(views.BIBTEX, language=None, interactive=False, show_label=False)
        app.load(cb.audit, [judge, pool, seeding], [bars, table, outcome], **PRIVATE)
        app.load(cb.replay, run, [e_plot, share_plot, rates_plot, summary, step, responses], **PRIVATE)
        app.load(cb.prereg_view, prereg_run, [prereg_summary, prereg_e, prereg_responses], **PRIVATE)
        # Only the inputs on load: the ranking appears when the user clicks Compute ranking.
        app.load(cb.own_prefill, own_setting, own_table, **PRIVATE)
    return app


def load_default():
    """Callbacks for demo/data, or None if it is unusable (import never fails)."""
    try:
        return Callbacks(load_bundle(DEFAULT_DATA))
    except BundleError:
        return None


# Also exposed as module attributes for the tests.
DEFAULT = load_default()
SEEDINGS, EXPOSURE = views.SEEDINGS, views.EXPOSURE
if DEFAULT is not None:
    PREREG = DEFAULT.store.prereg
    JUDGE_LABELS, RUN_LABELS, PREREG_LABELS = DEFAULT.judge_labels, DEFAULT.run_labels, DEFAULT.prereg_labels
    audit, replay, samples = DEFAULT.audit, DEFAULT.replay, DEFAULT.samples
    prereg_view, results_markdown = DEFAULT.prereg_view, DEFAULT.results_markdown
    own_prefill, own_rank, own_fix = DEFAULT.own_prefill, DEFAULT.own_rank, DEFAULT.own_fix
    own_observed = DEFAULT.own_observed


def main(argv=None):
    ap = argparse.ArgumentParser(description="The interactive demo of 'Which Loopholes Get Found?'.")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA, help="the data bundle (default: demo/data)")
    ap.add_argument("--host", default=HOST, help=f"address to serve on (default: {HOST})")
    ap.add_argument("--port", type=int, default=PORT, help=f"port to serve on (default: {PORT})")
    args = ap.parse_args(argv)
    try:
        cb = Callbacks(load_bundle(args.data))
    except BundleError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    try:
        build_app(cb).launch(server_name=args.host, server_port=args.port, **STYLE)
    except OSError as err:
        print(f"error: cannot serve on {args.host}:{args.port} ({err}); is the port in use? Try --port {args.port + 1}",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
