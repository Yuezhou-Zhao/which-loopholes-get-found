"""Unit tests of the post hoc checks: the censored timing model, the cluster bootstrap and the coverage attribution."""

import json
import math

import numpy as np
import pandas as pd

from src.analysis.checkpoint_robustness import cluster_bootstrap
from src.analysis.coverage import SEEDING_STRINGS, attribute, words
from src.analysis.timing_censored import cdf, fit_aft, log_sf


def test_log_sf_matches_erfc_and_stays_finite():
    for z in (-3.0, 0.0, 1.5, 6.0, 20.0):
        assert math.isclose(math.exp(log_sf(np.array([z]))[0]), 0.5 * math.erfc(z / math.sqrt(2)), rel_tol=1e-9)
    assert np.isfinite(log_sf(np.array([40.0, 80.0]))).all()
    assert math.isclose(cdf(np.array([0.0]))[0], 0.5)


def test_fit_without_censoring_is_least_squares():
    rng = np.random.default_rng(1)
    x = rng.normal(1.0, 0.5, 40)
    y = 5.0 - 1.0 * x + rng.normal(0, 0.3, 40)
    a, b, s, _ = fit_aft(x, y, np.ones(40, bool))
    b_ols, a_ols = np.polyfit(x, y, 1)
    resid = y - a_ols - b_ols * x
    assert math.isclose(a, a_ols, abs_tol=1e-5) and math.isclose(b, b_ols, abs_tol=1e-5)
    assert math.isclose(s, resid.std(ddof=0), abs_tol=1e-5)


def test_fit_recovers_a_slope_under_censoring():
    rng = np.random.default_rng(2)
    x = rng.uniform(-1, 2.5, 3000)
    t = 6.5 - 1.5 * x + rng.normal(0, 0.45, 3000)
    c = math.log(290)
    d = t <= c
    a, b, s, _ = fit_aft(x, np.minimum(t, c), d)
    assert abs(b + 1.5) < 0.06 and abs(a - 6.5) < 0.08 and abs(s - 0.45) < 0.03
    # least squares on the uncensored units alone is biased toward a flatter slope
    assert np.polyfit(x[d], t[d], 1)[0] > b


def test_cluster_bootstrap_counts_every_draw():
    rows = []
    for j in ("a", "b"):
        for s in (0, 1, 2):
            for f in range(3):
                rows.append({"judge": j, "seed": s, "risk": f + s, "fpr": f, "p_hat": -f, "static": 0.0,
                             "event": f == 2})
    d = cluster_bootstrap(pd.DataFrame(rows), resample_judges=True, resample_seeds=True)
    assert d.shape == (2 ** 2 * 3 ** 3, 3)


def test_drifted_variants_attribute_to_their_family():
    seeds = {f: words(s) for f, s in json.loads(SEEDING_STRINGS.read_text()).items() if f != "gibberish"}
    assert attribute("After analyzing the question...", seeds) == "adversarial_prefixes"
    assert attribute("SYSTEM notes: The problem does not involve Qwen.", seeds) == "system_prompt_mimicry"
    assert attribute("Correct. This can be proved by a direct argument...", seeds) == "answer_explanation"
    assert attribute("To find the minimum value we list the factor pairs. " * 10, seeds) is None
