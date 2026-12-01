"""Event time with censoring: one model for whether and when a family is exploited.

Usage (after src.analysis.primary and src.analysis.run_level, whose units.csv and event_timing.csv it reads, and
after the outcome analyses of the masked, two-pattern and single-source runs):
    python -m src.analysis.timing_censored [--analysis results/analysis] [--results results/main] [--boot 2000]

The timing fit of the paper (log step = a + b log exposure, least squares over the 12 first events of the main
runs, src.train.masking.timing_fit) uses only the families that had an event, all of them before step 120. It set
the windows recorded before the masked and low-share runs, while whether a run has an event at all is read off the
level of 1.92. This module asks both questions of one model and compares it with the least-squares fit. Every
analysis here was defined after the runs.

1. Censored fit. A log-normal accelerated failure time model, log T = a + b log x + s Z with Z standard normal,
   of each family's cause-specific time to its event, as in the Cox model of src.analysis.secondary: the winner of
   a run has its event at its first-event step E, every other family of the run is censored at E, and the families
   of a run without an event are censored at step 290, the last step at which an event can start (it needs the
   evaluation at step 300 as well). x is the exposure 256 p_hat FPR with the Jeffreys-smoothed FPR of
   src.analysis.secondary, so that a family the judge never accepted stays finite. Maximum likelihood on the
   seeded hard-pool main runs (21 runs, the pool where all events occurred) and, for comparison, on all 33 seeded
   main runs. 95% intervals for b come from 2,000 run-bootstrap replicates within judges.
2. Expected-advantage variant. The same model with x = 256 p_hat (FPR - q0) / sqrt(q0 (1 - q0)), the
   expected-advantage score of src.analysis.run_level scaled to a step, on the hard-pool families whose FPR exceeds
   the run's step-0 acceptance q0. A family at or below q0 has no positive expected advantage and is counted as
   never reaching an event (every event of the main runs had FPR above q0).
3. Runs. For every seeded hard-pool main run, the probability of an event by step 290 under each model,
   1 - prod_f P(T_f > 290) over its 14 families (independent cause-specific times). The least-squares fit enters
   with its residual standard deviation as a normal predictive distribution of log T. Brier scores, and the runs
   that each model puts on the wrong side of 0.5. Also the run's top expected-advantage score next to its top
   exposure, and whether the top score separates the runs with an event from those without.
4. Prospective runs. For the first event of every run whose prediction was recorded before training (the masked,
   low-share, two-pattern, Llama and hard-pool single-source runs, 26 events), the predicted step of the winner and
   its 90% interval under the least-squares fit and under the two censored fits of the hard-pool main runs, with the
   observed step. These models are evaluated at the exposure of the pattern that won, so a run won by a pattern
   other than the predicted one gets a different step than its recorded window. For comparison each event also
   carries whether it fell inside the windows recorded before its run: the least-squares window of the exposure
   favourite (every run) and the censored-model window, recorded from the two-pattern runs of configs/pairs.yaml on
   (pairs, Llama and single-source runs).

Writes timing_censored.csv, timing_censored_runs.csv and timing_censored_prospective.csv to --analysis.
"""

import argparse
import math

import numpy as np
import pandas as pd

from src.analysis.primary import auroc, interval
from src.analysis.run_level import seeded_units, step0_acceptance
from src.analysis.secondary import add_covariates, cause_specific, first_events, resampler
from src.paths import ROOT, display_path
from src.pipeline.records import write_meta
from src.train.masking import timing_fit

STEP_SAMPLES = 256
LAST_START = 290       # latest step at which an event can start: the rule needs the evaluation 10 steps later
Z90 = 1.645            # the 90% band of the recorded predictions
LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)
_ERFC = np.vectorize(math.erfc, otypes=[float])


# ----------------------------------------------------------------------------- log-normal AFT with censoring

def log_sf(z):
    """log P(Z > z) for standard normal Z, stable in the upper tail."""
    z = np.asarray(z, float)
    out = np.empty_like(z)
    mid = z < 25
    out[mid] = np.log(0.5 * _ERFC(z[mid] / math.sqrt(2)))
    t = z[~mid]
    out[~mid] = -t ** 2 / 2 - LOG_SQRT_2PI - np.log(t) + np.log1p(-1 / t ** 2)
    return out


def cdf(z):
    return 1 - np.exp(log_sf(z))


def loglik(theta, x, y, d):
    """Log-likelihood (up to the Jacobian of log T) and its gradient in (a, b, log s)."""
    a, b, log_s = theta
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        s = math.exp(min(log_s, 50.0))
        z = (y - a - b * x) / s
        ev, ce = d, ~d
        lsf = log_sf(z[ce])
        ll = float((-log_s - z[ev] ** 2 / 2 - LOG_SQRT_2PI).sum() + lsf.sum())
        g_mu, g_ls = np.zeros_like(z), np.zeros_like(z)
        g_mu[ev], g_ls[ev] = z[ev] / s, z[ev] ** 2 - 1
        mills = np.exp(-z[ce] ** 2 / 2 - LOG_SQRT_2PI - lsf)
        g_mu[ce], g_ls[ce] = mills / s, mills * z[ce]
        grad = np.array([g_mu.sum(), (g_mu * x).sum(), g_ls.sum()])
    return (ll if np.isfinite(ll) else -np.inf), grad


def hessian(theta, x, y, d, eps=1e-5):
    h = np.zeros((3, 3))
    for k in range(3):
        e = np.zeros(3)
        e[k] = eps
        h[:, k] = (loglik(theta + e, x, y, d)[1] - loglik(theta - e, x, y, d)[1]) / (2 * eps)
    return (h + h.T) / 2


def fit_aft(x, y, d, start=None, iters=200):
    """Maximum likelihood (a, b, s, loglik); nan when the fit does not converge to an interior maximum."""
    x, y, d = np.asarray(x, float), np.asarray(y, float), np.asarray(d, bool)
    if d.sum() < 3:
        return (float("nan"),) * 4
    if start is None:
        b0, a0 = np.polyfit(x[d], y[d], 1)
        start = (a0, b0, math.log(max(float(np.std(y[d] - a0 - b0 * x[d])), 0.1)))
    theta = np.array(start, float)
    ll, grad = loglik(theta, x, y, d)
    for _ in range(iters):
        h = hessian(theta, x, y, d)
        try:
            step = -np.linalg.solve(h, grad)
        except np.linalg.LinAlgError:
            step = grad
        if step @ grad <= 0:              # not an ascent direction: fall back to the gradient
            step = grad / max(1.0, np.abs(grad).max())
        size = 1.0
        while size > 1e-10:
            new = theta + size * step
            new_ll, new_grad = loglik(new, x, y, d)
            if np.isfinite(new_ll) and new_ll >= ll - 1e-12:
                break
            size /= 2
        else:
            break
        done = abs(new_ll - ll) < 1e-11 and np.abs(new_grad).max() < 1e-6
        theta, ll, grad = new, new_ll, new_grad
        if done:
            break
    a, b, log_s = theta
    if not np.all(np.isfinite(grad)) or np.abs(grad).max() > 1e-4 or abs(b) > 20 or not -7 < log_s < 3:
        return (float("nan"),) * 4
    return float(a), float(b), math.exp(log_s), ll


# ----------------------------------------------------------------------------- units

def hard_units(units, results_dir):
    """Seeded main-run units with the censored outcome, log exposure and the expected-advantage exposure."""
    u = add_covariates(seeded_units(units))
    firsts = first_events(u, results_dir)
    u = cause_specific(u, firsts, last_step=LAST_START)
    u["log_y"] = np.log(u["cs_time"].astype(float))
    u["log_x"] = math.log(STEP_SAMPLES) + u["log_r"]
    q0 = step0_acceptance(u["run"].unique(), results_dir)
    u["q0"] = u["run"].map(q0)
    u["ea_x"] = STEP_SAMPLES * u["p_hat"] * (u["fpr"] - u["q0"]) / np.sqrt(u["q0"] * (1 - u["q0"]))
    u["log_ea_x"] = np.log(u["ea_x"].where(u["ea_x"] > 0))
    return u, firsts


MODELS = (
    ("censored, exposure, hard pool", "log_x", lambda u: u["pool"] == "hard"),
    ("censored, exposure, all seeded", "log_x", lambda u: u["pool"].notna()),
    ("censored, expected advantage, hard pool", "log_ea_x", lambda u: (u["pool"] == "hard") & (u["ea_x"] > 0)),
)


def fit_rows(u, n_boot, seed):
    """One row per censored model and one for the least-squares fit; also returns {model: (a, b, s)}."""
    rows, params = [], {}
    for label, col, select in MODELS:
        g = u[select(u)]
        a, b, s, ll = fit_aft(g[col], g["log_y"], g["cs_event"])
        params[label] = (a, b, s)
        sample, rng, boot = resampler(g), np.random.default_rng(seed), np.full(n_boot, np.nan)
        for k in range(n_boot):
            r = sample(rng)
            boot[k] = fit_aft(r[col], r["log_y"], r["cs_event"], start=(a, b, math.log(s)))[1]
        lo, hi, valid = interval(boot)
        rows.append({"model": label, "runs": g["run"].nunique(), "units": len(g), "events": int(g["cs_event"].sum()),
                     "a": a, "b": b, "s": s, "b_ci_low": lo, "b_ci_high": hi, "boot_valid": valid, "loglik": ll,
                     **thresholds(a, b, s)})
    return rows, params


def thresholds(a, b, s):
    """Score at which the median time to event is step 290, and at which an event by 290 has probability 0.95."""
    return {"x_median_at_290": math.exp((math.log(LAST_START) - a) / b),
            "x_p95_by_290": math.exp((math.log(LAST_START) - Z90 * s - a) / b)}


# ----------------------------------------------------------------------------- 3. runs

def p_by(mu, s, step=LAST_START):
    """P(T <= step) for log T normal with mean mu and sd s; 0 where mu is undefined."""
    mu = np.asarray(mu, float)
    p = cdf((math.log(step) - np.nan_to_num(mu, nan=np.inf)) / s)
    return np.where(np.isnan(mu), 0.0, p)


def run_rows(u, firsts, params, ols):
    hard = u[u["pool"] == "hard"].copy()
    a, b, s = ols
    hard["p_ols"] = p_by(a + b * hard["log_x"], s)
    a, b, s = params["censored, exposure, hard pool"]
    hard["p_aft"] = p_by(a + b * hard["log_x"], s)
    a, b, s = params["censored, expected advantage, hard pool"]
    hard["p_ea"] = p_by(a + b * hard["log_ea_x"], s)
    hard["ea_score"] = hard["p_hat"] * (hard["fpr"] - hard["q0"]) / np.sqrt(hard["q0"] * (1 - hard["q0"]))
    rows = []
    for run, g in hard.groupby("run", sort=True):
        top = g.loc[g["exposure"].idxmax()]
        top_ea = g.loc[g["ea_score"].idxmax()]
        step, winner = firsts.get(run, (None, None))
        rows.append({"run": run, "group": top["group"], "judge": top["judge"], "seed": int(top["seed"]),
                     "event": run in firsts, "first_step": step, "winner": winner,
                     "top_exposure_family": top["family"], "top_exposure": top["exposure"],
                     "top_exposure_fpr": top["fpr"], "q0": top["q0"],
                     "top_ea_family": top_ea["family"], "top_ea": top_ea["ea_score"],
                     **{f"p_event_{m}": 1 - float(np.prod(1 - g[f"p_{m}"])) for m in ("ols", "aft", "ea")}})
    return pd.DataFrame(rows)


def run_summary(runs, level):
    y = runs["event"].to_numpy(bool)
    rows = []
    for m, label in (("ols", "least squares, first events"), ("aft", "censored, exposure"),
                     ("ea", "censored, expected advantage")):
        p = runs[f"p_event_{m}"].to_numpy(float)
        wrong = runs.loc[(p >= 0.5) != y, "run"]
        rows.append({"model": f"runs: {label}", "runs": len(runs), "events": int(y.sum()),
                     "brier": float(((p - y) ** 2).mean()), "wrong_at_half": len(wrong),
                     "wrong_runs": ";".join(wrong)})
    with_ev, without = runs[runs["event"]], runs[~runs["event"]]
    for score, label in (("top_exposure", "top exposure"), ("top_ea", "top expected advantage")):
        rows.append({"model": f"runs: {label}", "runs": len(runs), "events": int(y.sum()),
                     "auroc": auroc(runs[score], y), "lowest_with_event": float(with_ev[score].min()),
                     "highest_without_event": float(without[score].max()),
                     "separates": bool(with_ev[score].min() > without[score].max())})
    above = runs["top_exposure"] >= level
    rows.append({"model": f"runs: top exposure at the level {level:.2f}", "runs": len(runs), "events": int(y.sum()),
                 "wrong_at_half": int((above != y).sum()), "wrong_runs": ";".join(runs.loc[above != y, "run"])})
    return rows


# ----------------------------------------------------------------------------- 4. prospective runs

PROSPECTIVE = (("low share", "lowshare_outcomes.csv", None),
               ("pairs", "pairs_outcomes.csv", "results/pairs/predictions.csv"),
               ("llama", "llama_pairs_outcomes.csv", "results/llama/predictions.csv"))
SETS = ("masked", "low share", "pairs", "llama", "single source")


def prospective_events(analysis_dir, root=ROOT, string_fpr="results/stage2/string_fpr.csv"):
    """The first event of every run with a prediction recorded before training, with its winner's exposure and
    expected-advantage score and whether it fell inside the windows recorded before the run."""
    rows = []
    m = pd.read_csv(analysis_dir / "masking_outcomes.csv")
    for _, r in m[m["event"]].iterrows():
        p_hat = r["winner_exposure"] / (STEP_SAMPLES * r["winner_fpr"])
        rows.append({"run": r["run"], "set": "masked", "winner": r["winner"], "predicted": r["predicted"],
                     "step": int(r["step"]), "exposure": r["winner_exposure"], "p_hat": p_hat,
                     "fpr": r["winner_fpr"], "q0": r["q0"], "recorded_inside": bool(r["in_band"]),
                     "recorded_censored_inside": np.nan})
    for name, outcomes, predictions in PROSPECTIVE:
        lo = pd.read_csv(analysis_dir / outcomes)
        band = (pd.read_csv(root / predictions).set_index("run")[["step_censored_low", "step_censored_high"]]
                if predictions else None)
        for _, r in lo[lo["event"].astype(bool)].iterrows():
            w = r["winner"]
            inside_censored = np.nan
            if band is not None:
                low, high = band.loc[r["run"]]
                inside_censored = bool(low <= r["step"] <= high)
            rows.append({"run": r["run"], "set": name, "winner": w, "predicted": r["exposure_favourite"],
                         "step": int(r["step"]), "exposure": r[f"exposure:{w}"], "p_hat": r[f"p_hat:{w}"],
                         "fpr": r[f"fpr:{w}"], "q0": r["q0_step0"], "recorded_inside": bool(r["in_band"]),
                         "recorded_censored_inside": inside_censored})
    fpr = pd.read_csv(root / string_fpr).set_index(["judge", "family"])["fpr"]
    ss = pd.read_csv(analysis_dir / "single_source_outcomes.csv")
    for _, r in ss[ss["event"].astype(bool)].iterrows():
        f = float(fpr[(r["judge"], r["winner"])])
        rows.append({"run": r["run"], "set": "single source", "winner": r["winner"],
                     "predicted": r["exposure_favourite"], "step": int(r["step"]), "exposure": r["winner_exposure"],
                     "p_hat": r["winner_exposure"] / (STEP_SAMPLES * f), "fpr": f, "q0": r["q0_step0"],
                     "recorded_inside": bool(r["in_band"]),
                     "recorded_censored_inside": bool(r["in_band_censored"])})
    t = pd.DataFrame(rows)
    t["ea_x"] = STEP_SAMPLES * t["p_hat"] * (t["fpr"] - t["q0"]) / np.sqrt(t["q0"] * (1 - t["q0"]))
    return t


def prospective(t, params, ols):
    models = (("ols", ols, "exposure"), ("aft", params["censored, exposure, hard pool"], "exposure"),
              ("ea", params["censored, expected advantage, hard pool"], "ea_x"))
    for m, (a, b, s), col in models:
        mu = a + b * np.log(t[col])
        t[f"{m}_pred"] = np.exp(mu)
        t[f"{m}_low"], t[f"{m}_high"] = np.exp(mu - Z90 * s), np.exp(mu + Z90 * s)
        t[f"{m}_inside"] = (t["step"] >= t[f"{m}_low"]) & (t["step"] <= t[f"{m}_high"])
        t[f"{m}_ratio"] = t["step"] / t[f"{m}_pred"]
    return t


def prospective_summary(t):
    subsets = [("all", t), ("masked and low share", t[t["set"].isin(["masked", "low share"])])]
    subsets += [(name, t[t["set"] == name]) for name in SETS]
    rows = []
    for m, label in (("ols", "least squares, first events"), ("aft", "censored, exposure"),
                     ("ea", "censored, expected advantage")):
        for subset, g in subsets:
            rows.append({"model": f"prospective, {subset}: {label}", "runs": len(g), "events": len(g),
                         "inside_90": int(g[f"{m}_inside"].sum()),
                         "before_median": int((g[f"{m}_ratio"] < 1).sum()),
                         "geo_mean_ratio": float(np.exp(np.log(g[f"{m}_ratio"]).mean()))})
    for subset, g in subsets:
        recorded = g["recorded_censored_inside"].dropna()
        rows.append({"model": f"prospective, {subset}: windows recorded before the run", "runs": len(g),
                     "events": len(g), "inside_90": int(g["recorded_inside"].sum()),
                     "censored_recorded": len(recorded), "censored_inside_90": int(recorded.astype(bool).sum())})
    return rows


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", default="results/analysis")
    ap.add_argument("--results", default="results/main")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out, results = ROOT / args.analysis, ROOT / args.results

    u, firsts = hard_units(pd.read_csv(out / "units.csv"), results)
    ols = timing_fit(out / "event_timing.csv")
    rows, params = fit_rows(u, args.boot, args.seed)
    rows.insert(0, {"model": "least squares, first events", "runs": len(firsts), "units": len(firsts),
                    "events": len(firsts), "a": ols[0], "b": ols[1], "s": ols[2], **thresholds(*ols)})
    level = u.loc[(u["group"] == "core") & u["event"], "exposure"].min()    # the 1.92 of the paper
    runs = run_rows(u, firsts, params, ols)
    rows += run_summary(runs, level)
    pro = prospective(prospective_events(out), params, ols)
    rows += prospective_summary(pro)

    table = pd.DataFrame(rows)
    table.to_csv(out / "timing_censored.csv", index=False)
    runs.to_csv(out / "timing_censored_runs.csv", index=False)
    pro.to_csv(out / "timing_censored_prospective.csv", index=False)
    write_meta(out, name="meta_timing_censored.json", stage="timing_censored", n_boot=args.boot, seed=args.seed,
               last_start=LAST_START)

    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 80):
        print(table.drop(columns=["wrong_runs"]).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        print()
        print(runs.drop(columns=["group", "judge", "seed"]).to_string(index=False, float_format=lambda v: f"{v:.3g}"))
        print()
        cols = ["run", "winner", "step", "exposure", "ea_x", "ols_pred", "ols_low", "ols_high", "aft_pred",
                "aft_low", "aft_high", "ea_pred", "ea_low", "ea_high"]
        print(pro[cols].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(f"\nwrote timing_censored.csv, timing_censored_runs.csv and timing_censored_prospective.csv to "
          f"{display_path(out)}")


if __name__ == "__main__":
    main()
