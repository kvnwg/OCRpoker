"""Sample-size planning, variance components and cluster-bootstrap CIs for physical captures.

Outcome: field correct (0/1). Observations are nested: fields in a frame (photo or video frame),
frames in a slide display, displays in a capture session. With m_F fields per frame, K frames per
display and intraclass correlations rho_F (two fields of the same frame) and rho_K (two fields of
different frames of the same display), the design effect of one display cluster is

    DEFF = 1 + (m_F - 1) * rho_F + m_F * (K - 1) * rho_K                (Kish, multi-stage)

and the effective sample size is n_eff = n_fields / DEFF. A 95% CI half-width h on a proportion
p needs n_eff >= z^2 p (1 - p) / h^2.

Session level: if session-mean accuracies vary with standard deviation sigma_S around the
population mean (rho_S = sigma_S^2 / (p (1 - p))), then K sessions of m fields give at most
n_eff = K m / (1 + (m - 1) rho_S) -> K / rho_S, so the half-width can never drop below
z * sigma_S / sqrt(K), however many frames are captured. All inputs here are ASSUMPTIONS until
replaced by estimates from a physical run (``estimate_components``).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Callable

import numpy as np

Z95 = 1.959963984540054


def required_neff(p: float, half_width: float, z: float = Z95) -> float:
    return z * z * p * (1 - p) / (half_width * half_width)


def half_width(p: float, neff: float, z: float = Z95) -> float:
    return z * math.sqrt(p * (1 - p) / neff) if neff > 0 else float("inf")


def design_effect(m_fields: float, frames: float = 1.0, rho_field: float = 0.0, rho_frame: float = 0.0) -> float:
    return 1.0 + (m_fields - 1.0) * rho_field + m_fields * (frames - 1.0) * rho_frame


def session_neff(sessions: int, fields_per_session: float, rho_session: float) -> float:
    return sessions * fields_per_session / (1.0 + (fields_per_session - 1.0) * rho_session)


def sessions_needed(p: float, half_w: float, sigma_session: float, within_half_width: float = 0.0,
                    z: float = Z95) -> int:
    """Sessions K such that z * sqrt(sigma_S^2 / K + (within/z)^2 / K) <= half_w (one replicate each)."""
    var_one = sigma_session ** 2 + (within_half_width / z) ** 2
    return max(1, math.ceil(z * z * var_one / (half_w * half_w)))


# ----------------------------------------------------------------------------- planning
def plan_kit(kit: Any, holdout: Any, p: float = 0.90, rho_field: float = 0.2, rho_frame: float = 0.6,
             target: float = 0.02, fields_per_slide: float | None = None) -> dict[str, Any]:
    """Data-volume plan for the kit's sessions under explicit assumptions (not measurements)."""
    from .deck import block_steps, kit_families, session_families
    fams = kit_families(kit)
    nf = {fid: len(f.fields) for fid, f in fams.items()}
    mean_fields = fields_per_slide or float(np.mean(list(nf.values())))
    K = int(kit.frames_per_display)
    deff_still = design_effect(mean_fields, 1, rho_field, 0.0)
    deff_video = design_effect(mean_fields, K, rho_field, rho_frame)
    out: dict[str, Any] = {
        "assumptions": {"p": p, "rho_field": rho_field, "rho_frame": rho_frame, "target_half_width": target,
                        "frames_per_display": K, "fields_per_slide": round(mean_fields, 2),
                        "fields_per_slide_source": "given" if fields_per_slide else "kit families (renderer)"},
        "required_neff": {"at_p": math.ceil(required_neff(p, target)), "worst_case_p_0.5": math.ceil(required_neff(0.5, target))},
        "deff": {"still_photo": round(deff_still, 3), "video_display": round(deff_video, 3)},
        "sessions": {},
    }
    for name in kit.sessions:
        plan = kit.session(name)
        fam_ids = session_families(kit, plan, holdout)
        parts: dict[str, dict[str, float]] = defaultdict(lambda: {"photos": 0, "displays": 0, "fields": 0.0, "neff": 0.0})
        for b in plan.blocks:
            for fid in fam_ids:
                role = holdout.split_for(name, fid) or "dev"
                n = b.n_slides(len(fam_ids)) / len(fam_ids)     # max_slides spreads over families
                if b.mode == "still":
                    parts[role]["photos"] += n
                    parts[role]["fields"] += n * nf[fid]
                    parts[role]["neff"] += n * nf[fid] / deff_still
                else:
                    cycles, _ = block_steps(kit, b, b.n_slides(len(fam_ids)), float(kit.interval_s))
                    d = n * cycles
                    parts[role]["displays"] += d
                    parts[role]["fields"] += d * K * nf[fid]
                    parts[role]["neff"] += d * K * nf[fid] / deff_video
        out["sessions"][name] = {role: {"photos": int(round(v["photos"])), "video_displays": int(round(v["displays"])),
                                        "fields": int(v["fields"]), "neff": int(v["neff"]),
                                        "half_width_at_p": round(half_width(p, v["neff"]), 4),
                                        "half_width_worst": round(half_width(0.5, v["neff"]), 4)}
                                 for role, v in sorted(parts.items())}
    # session-level: what a handful of sessions can bound, as a function of between-session SD
    out["session_level"] = [
        {"sigma_session_pts": s, "rho_session": round((s / 100) ** 2 / (p * (1 - p)), 5),
         "sessions_for_target": sessions_needed(p, target, s / 100, within_half_width=0.01),
         "half_width_with_1_test_session": round(Z95 * math.sqrt((s / 100) ** 2 + (0.01 / Z95) ** 2), 4)}
        for s in (0.5, 1.0, 2.0, 4.0)]
    return out


def plan_markdown(plan: dict[str, Any]) -> str:
    a = plan["assumptions"]
    L = [f"Assumptions (PLANNING, not measurements): p = {a['p']}, rho_field = {a['rho_field']}, "
         f"rho_frame = {a['rho_frame']}, {a['frames_per_display']} frames per video display, "
         f"{a['fields_per_slide']} fields per slide ({a['fields_per_slide_source']}); target 95% half-width "
         f"±{a['target_half_width']:.0%}.", "",
         f"Required n_eff: {plan['required_neff']['at_p']} at p = {a['p']}, "
         f"{plan['required_neff']['worst_case_p_0.5']} at the worst case p = 0.5. "
         f"Design effect: {plan['deff']['still_photo']} per photo, {plan['deff']['video_display']} per video display.", "",
         "| session | part | photos | video displays | fields | n_eff | ± at p | ± at p=0.5 |", "|---|---|---|---|---|---|---|---|"]
    for s, parts in plan["sessions"].items():
        for role, v in parts.items():
            L.append(f"| {s} | {role} | {v['photos']} | {v['video_displays']} | {v['fields']} | {v['neff']} | "
                     f"{v['half_width_at_p']:.1%} | {v['half_width_worst']:.1%} |")
    L += ["", "| between-session SD (points) | rho_session | sessions for the target | ± with one held-out session |",
          "|---|---|---|---|"]
    for r in plan["session_level"]:
        L.append(f"| {r['sigma_session_pts']} | {r['rho_session']} | {r['sessions_for_target']} | "
                 f"{r['half_width_with_1_test_session']:.1%} |")
    return "\n".join(L)


# ----------------------------------------------------------------------------- estimation
def icc_anova(values: list[float], clusters: list[Any]) -> float | None:
    """One-way ANOVA intraclass correlation (unequal cluster sizes), clipped to [0, 1]."""
    groups: dict[Any, list[float]] = defaultdict(list)
    for v, c in zip(values, clusters):
        groups[c].append(float(v))
    k, N = len(groups), len(values)
    if k < 2 or N <= k:
        return None
    grand = float(np.mean(values))
    ssb = sum(len(g) * (np.mean(g) - grand) ** 2 for g in groups.values())
    ssw = sum(((np.asarray(g) - np.mean(g)) ** 2).sum() for g in groups.values())
    msb, msw = ssb / (k - 1), ssw / (N - k)
    n0 = (N - sum(len(g) ** 2 for g in groups.values()) / N) / (k - 1)
    den = msb + (n0 - 1) * msw
    if den <= 0:
        return None
    return float(np.clip((msb - msw) / den, 0.0, 1.0))


def estimate_components(rows: list[dict[str, Any]], key: str = "correct") -> dict[str, Any]:
    """rho_field (cluster = frame), rho_frame (from the display-level ICC) and, with >= 3 sessions,
    the between-session ICC. Rows need ``sample_id``, ``display`` and ``capture_session``."""
    rows = [r for r in rows if r.get("readable")]
    if not rows:
        return {"n": 0}
    y = [float(r[key]) for r in rows]
    rho_F = icc_anova(y, [r["sample_id"] for r in rows])
    rho_D = icc_anova(y, [r["display"] for r in rows])
    per_frame = defaultdict(int)
    frames_per_display = defaultdict(set)
    for r in rows:
        per_frame[r["sample_id"]] += 1
        frames_per_display[r["display"]].add(r["sample_id"])
    mF = float(np.mean(list(per_frame.values())))
    K = float(np.mean([len(v) for v in frames_per_display.values()]))
    rho_K = None
    if rho_F is not None and rho_D is not None and K > 1:
        # display ICC = average correlation over all pairs in the display -> solve for rho_K
        m = mF * K
        pairs_same = mF * (mF - 1) * K
        pairs_diff = mF * mF * K * (K - 1)
        rho_K = float(np.clip((rho_D * m * (m - 1) - rho_F * pairs_same) / pairs_diff, 0.0, 1.0))
    sessions = sorted({r["capture_session"] for r in rows})
    rho_S = icc_anova(y, [r["capture_session"] for r in rows]) if len(sessions) >= 3 else None
    return {"n": len(rows), "fields_per_frame": round(mF, 2), "frames_per_display": round(K, 2),
            "rho_field": _r(rho_F), "rho_display": _r(rho_D), "rho_frame": _r(rho_K),
            "rho_session": _r(rho_S), "sessions": len(sessions),
            "note": None if rho_S is not None else f"between-session ICC needs >= 3 sessions (have {len(sessions)})"}


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 4)


def cluster_bootstrap_ci(rows: list[dict[str, Any]], value: Callable[[dict[str, Any]], float] | str,
                         cluster: str, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05,
                         weight: Callable[[dict[str, Any]], float] | None = None) -> dict[str, Any]:
    """Percentile CI of a (weighted) mean, resampling whole clusters."""
    if not rows:
        return {"mean": None, "ci_lo": None, "ci_hi": None, "n": 0, "n_clusters": 0, "cluster": cluster}
    f = (lambda r: float(r[value])) if isinstance(value, str) else value
    w = weight or (lambda r: 1.0)
    agg: dict[Any, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for r in rows:
        a = agg[r[cluster]]
        a[0] += w(r) * f(r); a[1] += w(r)
    sums = np.array(list(agg.values()))
    mean = float(sums[:, 0].sum() / sums[:, 1].sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    s = sums[idx]
    boots = s[:, :, 0].sum(1) / np.maximum(s[:, :, 1].sum(1), 1e-12)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"mean": round(mean, 4), "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4), "n": len(rows),
            "n_clusters": len(sums), "cluster": cluster}
