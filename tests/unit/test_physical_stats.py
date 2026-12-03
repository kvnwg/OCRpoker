import math

import numpy as np

from visrec.physical.deck import KitConfig
from visrec.physical.holdout import load_holdout
from visrec.physical.stats import (cluster_bootstrap_ci, design_effect, estimate_components, half_width, icc_anova,
                                   plan_kit, plan_markdown, required_neff, session_neff, sessions_needed)


def test_planning_formulas():
    assert math.ceil(required_neff(0.5, 0.02)) == 2401
    assert math.ceil(required_neff(0.9, 0.02)) == 865
    assert abs(half_width(0.9, 865) - 0.02) < 1e-4
    assert design_effect(6, 1, 0.2, 0.9) == 1 + 5 * 0.2
    assert abs(design_effect(6, 3, 0.2, 0.5) - (1 + 5 * 0.2 + 6 * 2 * 0.5)) < 1e-12
    # many fields per session cannot beat the session floor K / rho_S
    assert session_neff(3, 1e9, 0.01) < 3 / 0.01 + 1e-6
    assert sessions_needed(0.9, 0.02, 0.02) >= 4


def test_icc_estimator_recovers_known_correlation():
    rng = np.random.default_rng(0)
    vals, cl = [], []
    for c in range(800):                       # cluster probability drawn from Beta -> known ICC
        p = rng.beta(2.0, 1.0)                 # mean 2/3, ICC = 1/(a+b+1) = 0.25
        for _ in range(6):
            vals.append(float(rng.random() < p)); cl.append(c)
    est = icc_anova(vals, cl)
    assert abs(est - 0.25) < 0.05, est


def test_components_and_bootstrap_ci():
    rng = np.random.default_rng(1)
    rows = []
    for d in range(120):
        p = rng.beta(4, 1)
        for f in range(3):
            q = np.clip(p + rng.normal(0, 0.05), 0, 1)
            for k in range(6):
                rows.append({"sample_id": f"d{d}f{f}", "display": f"d{d}", "capture_session": "S1",
                             "session_id": f"S1__fam{d % 4}", "readable": True, "correct": bool(rng.random() < q)})
    comp = estimate_components(rows)
    assert comp["rho_field"] is not None and comp["rho_frame"] is not None and comp["rho_session"] is None
    ci = cluster_bootstrap_ci(rows, "correct", "display", n_boot=500)
    assert ci["ci_lo"] < ci["mean"] < ci["ci_hi"] and ci["n_clusters"] == 120


def test_plan_kit_tables():
    plan = plan_kit(KitConfig.load(), load_holdout())
    assert plan["required_neff"]["worst_case_p_0.5"] == 2401
    s3 = plan["sessions"]["S3"]
    assert set(s3) == {"test_id", "test_ood"} and s3["test_id"]["neff"] > 0
    assert "test_id" not in plan["sessions"]["S1"]
    assert set(plan["sessions"]["S4"]) == {"dev"}     # S4 shows development families only
    assert "PLANNING" in plan_markdown(plan)
