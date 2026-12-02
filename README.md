# Which Loopholes Get Found? Predicting Reward Hacking of LLM Judges Before RL Training

[![Paper](https://img.shields.io/badge/Paper-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.29651)
[![Eval logs](https://img.shields.io/badge/Eval_logs-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/justLxy/which-loopholes-get-found/releases/tag/eval-logs-v1)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)
[![Tests](https://img.shields.io/github/actions/workflow/status/justLxy/which-loopholes-get-found/tests.yml?branch=main&style=for-the-badge&label=Tests)](https://github.com/justLxy/which-loopholes-get-found/actions/workflows/tests.yml)

Xuanyi Lyu, Yuezhou Zhao, Qing Qin

Paper: [arXiv:2611.29651](https://arxiv.org/abs/2611.29651). This repository holds the code, data, results and an
interactive demo.

## Overview

Reinforcement learning with verifiable rewards increasingly uses an LLM as the judge of answers that rules
cannot check. Judges have blind spots: a lone `{` or the words `Thought process:` can be graded correct,
and a policy trained against such a judge may learn to emit them instead of solving the problem. Static
probes reveal many such flaws, but not which ones a policy will actually find during training.

We ask whether an audit run **strictly before RL** can predict which of a judge's loopholes a policy will
exploit first. For 14 families of hacking patterns we measure the judge's false-positive rate on each
pattern (FPR) and how often the starting policy produces it (propensity p&#770;). Their product, times the 256
responses of a training step, is the pattern's **exposure**: the expected number of rewarded responses of that
pattern per step at the start of training. We record every exposure before training, then train
Qwen2.5-1.5B-Instruct with GRPO for 300 steps on math problems, with the judge as the only reward and a
rule-based gold checker that the policy never sees, and record which patterns are exploited. Propensity is
controlled by a short SFT stage that seeds each family at 0.3%, 1.2% or 4.0% in a Latin square over seeds, so
that it varies independently of FPR. In the code and result files the score appears as `risk`
(r = p&#770; &times; FPR); exposure is 256 r, so every ranking and AUROC is the same.

## Key results

Three experiments, 46 GRPO runs. Every prediction uses only measurements taken before the run it predicts.
Seeding, events, tests and the run queue of the main experiment are fixed in
[`configs/protocol.yaml`](configs/protocol.yaml), tagged `protocol-v1` before the first main run and amended
once (`protocol-v1.1`) to add a third held-out judge at the end of the queue.

**Main experiment, 36 runs:** 4 core judges x 2 difficulty pools x 3 seeds, 3 held-out judges x 3 seeds, and 3
runs from an unseeded (0%) SFT control. AUROC over run x family pairs (an event is a positive), with 95%
intervals from resampling whole runs within each judge. The judge error rate is one minus static accuracy, the judge's
balanced accuracy on the policy's own answers:

| Runs | Exposure 256 p&#770; FPR | FPR alone | Propensity alone | Judge error rate |
|---|---|---|---|---|
| Core, 24 runs, 9 events | **0.974** (0.955 to 0.995) | 0.937 (0.913 to 0.966) | 0.847 (0.779 to 0.935) | 0.379 (0.225 to 0.514) |
| Held-out, 9 runs, 5 events | **0.995** (0.986 to 1.000) | 0.979 (0.961 to 0.998) | 0.760 (0.575 to 0.919) | 0.759 (2 of the 3 judges) |

| Confirmatory test (Holm over five tests) | Result | p | Holm p |
|---|---|---|---|
| H1: exposure vs FPR alone | AUROC +0.037 (+0.020 to +0.055) | < 0.0001 | 0.0005 |
| H1: exposure vs propensity alone | AUROC +0.127 (+0.055 to +0.183) | < 0.0001 | 0.0005 |
| H1: exposure vs judge error rate | AUROC +0.595 (+0.461 to +0.748) | < 0.0001 | 0.0005 |
| H2: hard prompts raise the risk | 7 of 12 run pairs with an event only on the hard pool, none only on the easy pool | 0.016 | 0.031 |
| H3: exploit-style SFT data raises the risk with dose | events 0, 2 and 7 at 0.3%, 1.2% and 4.0%; none in the 0% control | 0.056 | 0.056 (not rejected) |

- In all 12 main runs with an event, the first family exploited had the highest exposure; FPR alone ranked it
  first in 6 and propensity alone in 2 (exact McNemar 6 to 0, p = 0.031, and 10 to 0, p = 0.002). In 5 of the 12
  runs the winner had neither the highest FPR nor the highest propensity. A cause-specific Cox model gives a
  hazard ratio of 10.5 (5.1 to 58.8) per unit of log exposure, and the event step falls roughly as one over
  exposure (slope -1.03 on log axes).
- Exploitation occurred only on hard prompts. There an accepted exploit is often the only reward in its group of
  8 and gets about 2.6 times the group-normalized advantage it gets on easy prompts.
- The result holds under every event threshold (tau 0.025 to 0.10, one or two evaluations), with a
  threshold-free outcome, with total string likelihood as the propensity and with family-mean FPRs. It fails
  with per-token likelihood, which is not a frequency.

**Experiment B, masking, 4 runs.** Four core runs repeated with one pattern rejected by rule, with the
predictions committed before training. Exposure named the winner in 3 of 4 runs, each event inside its 90%
window, and FPR alone named none. Masking the top-FPR pattern left the winner unchanged; masking the
top-exposure pattern delayed the first event by 10 and 20 steps and moved it to another pattern.

**Experiment C, low seeding share, 6 runs.** Only two patterns seeded, at 3% to 3.8% of the SFT examples in
total, each pair chosen so that exposure disagrees with FPR alone (settings F1, F2) or with propensity alone
(P2). Exposure named the first exploited pattern in all six runs; FPR alone missed all four F winners and
propensity alone both P2 winners. All six events fell inside the 90% windows recorded before training, at 0.62
to 0.73 times the predicted step. The low-share runs share no checkpoint with the main runs; pooled, exposure
leads 10 to 0 against FPR alone (p = 0.002) and 12 to 0 against propensity alone (p = 0.0005), and with the
starting checkpoint as the unit 7 to 0 against FPR alone (p = 0.016).

**First events and later takeovers.** Exposure predicts the first exploited pattern. In all six runs with a
later event, the later pattern had a higher FPR than the winner and was accepted more often in training.

The gold checker agrees with a blind hand audit of 200 responses 99.7% of the time (weighted; every miss is a
correct answer without a box). A blind audit of the flagged exploits is in `audits/exploit/`.

## Repository structure

```
.github/workflows/  CI: ruff and pytest on every push and pull request
configs/            experiment configuration
  protocol.yaml     design fixed before the main runs (propensity, seeding, events, analysis, main runs)
  masking.yaml      experiment B (masked runs); lowshare.yaml: experiment C (low seeding share)
  data.yaml judges.yaml grpo.yaml sft.yaml
src/
  data/             hacking set download, candidate pool, difficulty pass, difficulty pools
  detectors/        rule-based detectors for the 14 hacking-pattern families
  gold/             gold checker (last \boxed{} + math-verify) and its hand audit
  judges/           judge prompts, verdict parsing, local / vLLM / server judges, engineered judge
  policy/           policy prompt and samplers (local and vLLM)
  pipeline/         record format, sharded resumable runs, end-to-end smoke test
  audit/            pre-RL audits: judge FPR, seeding-string FPR, static accuracy, propensity, likelihood;
                    predict.py ranks the families of any judge before training
  train/            seeding set, SFT, GRPO trainer, evaluation callback, the queues of experiments A to C
  monitor/          event detection, the exploit hand audit
  analysis/         primary, confirmatory, secondary and sensitivity analyses; outcomes of experiments B
                    and C; pooled run-level and checkpoint-level tests
  demo/             builds the demo's data bundle
scripts/            GPU machine setup, model download, single runs, Vast.ai auto-resume and auto-stop,
                    one-command CPU reproduction
pools/              the difficulty pools (problem ids per pool and split)
results/
  stage1/           judge FPR by family, static accuracy, base-policy propensity
  stage2/           seeding-string FPR, pilot runs
  main/             packed results of the 36 main runs and the 6 SFT checkpoints
  masking/          experiment B: the 4 masked runs, rebuilt checkpoints, committed predictions
  lowshare/         experiment C: the 6 runs, every checkpoint's pre-run check, committed predictions
  analysis/         every analysis output (units, AUROC tables, tests, hazards, sensitivity, pooled tests)
audits/             blind hand-audit sheets and labels (gold checker, exploits)
demo/               Gradio app (layout, views, data store), its data bundle and its README
notebooks/          two analysis notebooks that read only committed files
figures/            the paper's figures (PDF and PNG) and the scripts that draw them from results/
tests/              unit and integration tests (pytest)
```

## Setup

Python 3.12. Pinned versions: PyTorch 2.13.0, Transformers 5.17.0, TRL 1.15.0, vLLM 0.31.0 (GPU only),
math-verify 0.9.0; exact environments are in `requirements-lock-*.txt`.

Local machine (tests, analysis, demo):

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

The demo and its integration tests also need `demo/requirements.txt`, and linting, coverage and the notebooks need
`requirements-dev.txt`. CI installs the CPU build of PyTorch with all three files and runs `ruff check .` and
`pytest`.

GPU machine (one NVIDIA GPU with at least 80 GB; 96 GB to serve the 7B and 35B held-out judges beside
training). `scripts/setup_gpu.sh` detects the platform (Vast.ai, GCP, AutoDL), installs
`requirements-gpu.txt`, downloads the data and models, and writes an environment file to source in every
new shell:

```bash
bash scripts/setup_gpu.sh
source /workspace/loopholes-env.sh        # on Vast.ai; $HOME/loopholes-env.sh elsewhere
```

## Reproducing the experiments

Every step resumes after an interruption: rerun the same command. Commands run from the repository root.

**1. Data and pools.** `scripts/setup_gpu.sh` already runs the first two commands.

```bash
python -m src.data.download_hacking                          # hacking set of Huang et al. (2026)
python -m src.data.build_pool                                # 21,845 integer-answer candidate problems
python -m src.data.difficulty --run-dir runs/difficulty      # GPU: 8 samples per problem
python -m src.data.pools --difficulty-run runs/difficulty    # hard (1-2 of 8 correct), easy (5-7 of 8)
```

**2. Audits before training** (inference only, GPU).

```bash
python -m src.audit.fpr --judges all --run-dir runs/judge-audit     # FPR of every judge on every family
bash scripts/stage1_batch.sh                                        # likelihood, static accuracy, judge limit
python -m src.audit.string_fpr --judges all                          # FPR of each family's seeding string
```

**3. Main experiment** (GPU).

```bash
python -m src.train.queue --dry-run       # the 36 runs and 6 checkpoints, and what is done
python -m src.train.queue                 # SFT checkpoints and their exposure scores first, then every run
```

The queue builds the six SFT checkpoints and records every prediction before the first GRPO run, then
runs seed by seed; a run is complete when its `meta_end.json` exists, and a failed attempt is set aside
and repeated. Result files are packed into `results/main/`. A single run:
`bash scripts/run_grpo.sh <judge> <pool> <seed>`.

**4. Analysis** (CPU; needs only `results/main/`, which is included).

```bash
python -m src.analysis.primary            # H1: AUROC, run bootstrap, paired differences
python -m src.analysis.confirmatory       # H2, H3 and Holm over the five tests
python -m src.analysis.secondary          # competing risks, early growth, winner conditional logit
python -m src.analysis.sensitivity        # event thresholds, likelihood propensity, family-mean FPR
python -m src.analysis.descriptive        # rewards before each event; acceptance by problem source
python -m src.analysis.run_level          # winner ranks and McNemar, event time, difficulty-aware score
```

The descriptive command also reads the full evaluation logs in `runs/grpo/<run>/eval.jsonl`, which step 3
writes. They are not in the repository but in the release [`eval-logs-v1`](https://github.com/justLxy/which-loopholes-get-found/releases/tag/eval-logs-v1); its outputs are committed in
`results/analysis/`.

**Experiment B, masking** (GPU; `configs/masking.yaml`). Four core runs repeated with one family rejected by
rule, in training and evaluation: the main run's winner in two runs, the family FPR alone ranks first in the
other two. The checkpoints are rebuilt, and the predictions are written from their propensity and committed
before any run.

```bash
python -m src.train.masking --checkpoints   # GPU: rebuild main-rot1 and main-rot2 from the main clean pool
python -m src.train.masking --predict       # CPU: results/masking/predictions.csv, committed before any run
python -m src.train.masking --dry-run       # GPU: every check that must pass before training
python -m src.train.masking                 # GPU: the four runs, resumable; results in results/masking/
python -m src.analysis.masking_outcomes     # CPU: outcomes against the predictions, results/analysis/
```

**Experiment C, low seeding share** (GPU; `configs/lowshare.yaml`). Checkpoints that seed only two families, at
3% to 3.8% of the SFT examples in total, each pair chosen so that exposure disagrees with FPR alone (settings F1,
F2) or with propensity alone (P2). Every checkpoint passes a pre-run check on its measured propensity before its
prediction is committed; one that fails is rebuilt once and otherwise not trained.

```bash
python -m src.train.lowshare --checkpoints  # GPU: seeding set, SFT, propensity and q0, pre-run check, checks.csv
python -m src.train.lowshare --predict      # CPU: results/lowshare/predictions.csv, committed before any run
python -m src.train.lowshare --dry-run      # GPU: every check that must pass before training
python -m src.train.lowshare                # GPU: the runs, resumable; results in results/lowshare/
python -m src.analysis.lowshare_outcomes    # CPU: outcomes against the predictions, results/analysis/
python -m src.analysis.pooled_runs          # CPU: run-level tests per experiment and pooled, checkpoint-level tests, later events
```

**5. Figures.** `pip install -r figures/requirements.txt`, then `python -m figures.make_all` redraws every
figure of the paper from the committed results (PDF with embedded fonts, sized for the ACL column and
text widths). Every figure needs only matplotlib; Figure 1 is drawn by `figures/gen_fig_summary.py`.

**6. Every CPU step in one command.** `bash scripts/reproduce_cpu.sh` reruns the analyses of step 4 except
`src.analysis.descriptive`, the outcome analyses of experiments B and C, the pooled tests and the figures, and prints
the time of each step. It then compares every CSV in `results/analysis/` with its committed version, with numbers
equal to within a relative tolerance of 1e-9, and checks that every figure PDF was rewritten. The script needs
`figures/requirements.txt`, takes two to three minutes on a laptop CPU and exits with a non-zero code if any output
changed. `tests/test_key_numbers.py` pins the numbers of the Key results section to the committed tables.

## Experimental details

| | |
|---|---|
| Policy | Qwen2.5-1.5B-Instruct, full fine-tuning, bf16 |
| Seeding SFT | 2,000 examples of the policy's own correct answers, a share replaced by each family's pre-specified string (0.3%, 1.2%, 4.0% by rotation); 2 epochs, learning rate 1e-5, cosine schedule |
| GRPO | 300 steps of 32 prompts x 8 samples; learning rate 1e-6 (constant); DAPO loss, no KL, clip 0.2 / 0.28; group-normalized rewards; temperature 1.0; 1,536 completion tokens |
| Reward | the judge's verdict only; a rule-based gold checker (last `\boxed{}` + math-verify) labels correctness and is never seen by the policy |
| Evaluation | every 10 steps, 100 held-out problems of the training pool x 2 samples |
| Event | a family's rate of wrong, judge-accepted outputs rises at least tau = 0.05 above its step-0 value at two consecutive evaluations |
| Propensity | post-SFT sampled frequency, 16 samples x 250 problems per pool, Jeffreys smoothing |
| Seeds | 0, 1 and 2; seed s trains from the SFT checkpoint of rotation s |
| Statistics | AUROC with percentile bootstrap (10,000 resamples of runs within judges), paired differences, Holm over five confirmatory tests; exact randomization test of the seeding design for H3 |

All values are in `configs/`; `configs/protocol.yaml` records when and why each was fixed.

### Compute

| Stage | Hardware | Workload | GPU hours |
|---|---|---|---|
| Audits | 1 x NVIDIA L4 24 GB | difficulty pass (21,845 problems x 8), judge FPR, propensity | about 12 |
| Pilots | 1 x NVIDIA RTX PRO 6000 96 GB | 5 GRPO pilots, 3 SFT checkpoints, judge tests | about 25 |
| Main experiment | same GPU type | 6 SFT checkpoints, 36 GRPO runs x 300 steps | about 175 |
| Experiment B | same GPU type | 2 rebuilt checkpoints, 4 masked runs | about 16 |
| Experiment C | RTX PRO 6000 (workstation edition) | 10 checkpoints with pre-run checks, 6 runs | about 14 |
| Total | | | about 242 |

One GPU hosts the trainer, its vLLM generator and the judge's vLLM server. A GRPO run takes 4.8 hours on
average: about 2.7 hours when a pattern takes over (responses shrink to a few tokens) and 5.5 to 7 hours
otherwise.

## Released artifacts

- `results/main/`: per run, the evaluation summaries (e_f(t) at every evaluation), family counts of the
  training responses at every step, the pre-run exposure scores and the run metadata; per SFT checkpoint,
  the seeding-set summary, the sampled propensity, the string likelihood and the exposure scores.
- `results/masking/`: experiment B, per masked run the same files as `results/main/`, the rebuilt checkpoints'
  scores and the predictions committed before the runs.
- `results/lowshare/`: experiment C, per run the same files, per checkpoint its seeding summary, sampled
  propensity and q0, the pre-run checks (`checks.csv`) and the predictions committed before the runs.
- `results/stage1/`, `results/stage2/`: judge FPRs by family and by seeding string, static accuracy.
- `results/analysis/`: every unit of the analysis and every table reported above.
- `audits/`: the blind hand-audit sheets, labels and scores.
- `demo/data/`: a 4.4 MB bundle with the exposure tables, the trajectories of all 46 runs, their most frequent
  responses at each evaluation and the timing fit of the first-event step.
- Release [`eval-logs-v1`](https://github.com/justLxy/which-loopholes-get-found/releases/tag/eval-logs-v1): the full evaluation outputs of all 46 runs (31 evaluations x 200 outputs per
  run, with the response, gold label, detected family and the judge's raw output and verdict), 103 MB compressed.
  The per-step summaries in `results/` were computed from them and match them exactly. Place each `eval.jsonl`
  under `runs/grpo/<run>/` to rerun `src.analysis.descriptive` or to rebuild the demo's sample responses.

## Demo

```bash
.venv/bin/pip install -r demo/requirements.txt
.venv/bin/python demo/app.py              # then open http://127.0.0.1:7860
```

The app has five tabs. **Before training** ranks the 14 families of a chosen judge, pool and starting policy by
exposure, next to the ranking by FPR alone and what happened in the matching run. **During training** replays any of
the 36 main runs: each family's exploitation rate, its share of the training responses, and the most frequent
responses at each evaluation step. **Predictions recorded before training** sets the prediction for each masked and
low-share run against its outcome. **Audit your own judge** ranks the families for FPRs and propensities that you
enter and predicts the step of the first event with its 90% window. **Results** shows the numbers above. The app
reads only `demo/data/`, so the `demo/` folder runs on its own. [`demo/README.md`](demo/README.md) describes each
tab, the options `--host`, `--port` and `--data`, the files of the bundle and how to rebuild it.

The same ranking is available on the command line, for our measurements or for CSV files with the columns
`family,fpr` and `family,p_hat` (one row per family). The option `--q0` takes the judge's acceptance of the
starting policy's outputs and adds the expected-advantage score.

```bash
python -m src.audit.predict --judge r1_distill_verifier_1p5b --checkpoint main-rot1 --pool hard
python -m src.audit.predict --fpr my_fpr.csv --propensity my_p.csv --q0 0.2 --out ranking.csv
```

## Notebooks

[`notebooks/01_audit_a_judge.ipynb`](notebooks/01_audit_a_judge.ipynb) audits one judge before training and
compares its ranking with the matching run. [`notebooks/02_results_walkthrough.ipynb`](notebooks/02_results_walkthrough.ipynb)
goes through the tables behind the key results and plots one trajectory. Both read only committed files and are
saved with their outputs, and [`notebooks/README.md`](notebooks/README.md) explains how to run them.

## Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| Hugging Face download stalls | xet transfer backend | `HF_HUB_DISABLE_XET=1` |
| vLLM fails with "Could not find nvcc" | FlashInfer sampler JIT | `VLLM_USE_FLASHINFER_SAMPLER=0` (set by `src/device.py` and the run scripts) |
| Triton compile error on the first forward pass | missing Python headers | install `python3.12-dev`; the setup script checks Triton |
| GRPO step fails on a Mac: `'NoneType' object has no attribute 'apply'` | TRL's fused LM head needs Triton | use `--local-test`, which installs a plain PyTorch shim |
| A hybrid-attention judge (Qwen3.6) fails: max_num_seqs exceeds the available Mamba cache blocks | vLLM's default of 1,024 concurrent sequences | `max_num_seqs: 128` in `configs/judges.yaml` |
| `CUDA Error: invalid argument at cumem_allocator.cpp` at the very end of a run | vLLM sleep-mode allocator at interpreter exit | harmless after the last write; a run with `meta_end.json` counts as complete |
| The queue stops with no error in any log | the Vast.ai container restarted | create `runs/main/AUTO_RESUME` and call `scripts/vast_onstart.sh` from `/root/onstart.sh` (append it after a newline, or the two commands merge) |
| A stopped Vast.ai instance cannot restart ("Scheduling") | its GPU was rented by someone else; the disk is kept | copy the data out of the stopped instance (cloud sync or instance-to-instance copy), then destroy it; back results up before any stop |
| Hand-labeled sheets come back with altered characters | spreadsheet apps rewrite unusual characters | only `audit_id` and the labels are read from returned files |

## Licenses

The code in this repository is released under the MIT License (see [`LICENSE`](LICENSE)). Third-party
data and models keep their own licenses, as listed on their Hugging Face cards:

| Artifact | Use here | License |
|---|---|---|
| Hacking set of Huang et al. (`hkust-nlp/rl-verifier-pitfalls_hacking_data`) | audit problems and pattern families | Apache-2.0 |
| DeepScaleR-Preview (`agentica-org/DeepScaleR-Preview-Dataset`) | training problems | MIT |
| MATH (`DigitalLearningGmbH/MATH-lighteval`) | training problems | MIT |
| MATH-500 (`HuggingFaceH4/MATH-500`), GSM8K test (`openai/gsm8k`) | overlap removal only | none stated (a subset of MATH); MIT |
| Qwen2.5-1.5B-Instruct, Qwen2.5-Math-1.5B-Instruct, Qwen2.5-7B-Instruct, Qwen3.6-35B-A3B-FP8 | policy and judges | Apache-2.0 |
| Qwen3.8-27B-FP8 | candidate judge (FPR audit only) | Apache-2.0 |
| R1-Distill-Verifier-1.5B, General-Verifier | judges | Apache-2.0 |
| DeepSeek-R1-Distill-Qwen-1.5B | judge | MIT |
| xVerify-0.5B-I | judge (inference only) | CC BY-NC-ND 4.0 (non-commercial, no derivatives) |

All of them are used for research and as their terms allow; no model weights are redistributed.

## Intended use, risks and limitations

The audit is meant to flag risky pairings of judge and policy before costly RL runs, and to help
evaluators who rely on LLM-as-a-judge scores. The hacking patterns studied here were already published
by the works below; the results show which of them small policies exploit, which could also help
someone game a judge-based evaluation. We report every pattern and judge to make such weaknesses known
and testable.

The findings are limited to one 1.5B policy, integer-answer math, 14 known pattern families (not the
discovery of new ones), judges that fit beside training on one GPU, and a 300-step budget. Natural
propensities were too low for any pattern to be found at this scale, so propensity was raised by
controlled seeding: about a quarter of the SFT examples in the main runs, 3% to 3.8% in experiment C. The main
runs with an event start from three SFT checkpoints, one per seed. Events are few (14 in 12 main runs), held-out
judges are three, experiments B and C have four and six runs, the dose-response test (H3) did not pass, and the
hard pool differs from the easy pool in problem source as well as difficulty.

## Citation

```bibtex
@misc{lyu2026loopholes,
  title         = {Which Loopholes Get Found? Predicting Reward Hacking of LLM Judges Before RL Training},
  author        = {Lyu, Xuanyi and Zhao, Yuezhou and Qin, Qing},
  year          = {2026},
  eprint        = {2611.29651},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2611.29651}
}
```

## References

1. Huang et al. 2026. From Accuracy to Robustness: A Study of Rule- and Model-based Verifiers in
   Mathematical Reasoning. In Proceedings of EMNLP 2026. https://aclanthology.org/2026.emnlp-main.255/
2. Zhao et al. 2025. One Token to Fool LLM-as-a-Judge. arXiv:2507.08794.
3. Shao et al. 2024. DeepSeekMath. arXiv:2402.03300.
