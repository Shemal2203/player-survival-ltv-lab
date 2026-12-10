"""180-day discounted LTV valuation and uplift-gated vs. blanket churn retention policies."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from typing import Sequence

from .cohort import CohortDataset, PlayerRecord, SEGMENTS, generate_cohort
from .survival import CoxPHModel, fit_cox_ph, kaplan_meier, log_rank_test


@dataclass(frozen=True)
class PolicyOutcome:
    policy_name: str
    targeted_count: int
    total_offer_cost: float
    gross_incremental_ltv: float
    net_incremental_ltv: float
    roi_pct: float
    segment_mix: dict[str, int]


@dataclass(frozen=True)
class FrontierPoint:
    coverage_pct: int
    targeted_cap: int
    blanket_net_ltv: float
    blanket_roi_pct: float
    blanket_cost: float
    uplift_net_ltv: float
    uplift_roi_pct: float
    uplift_targeted: int
    uplift_cost: float


@dataclass(frozen=True)
class SegmentSummary:
    segment: str
    players: int
    censored_pct: float
    median_survival_days: int | None
    d30_survival_pct: float
    d90_survival_pct: float
    d180_survival_pct: float
    avg_base_ltv: float
    uplift_targeted: int
    blanket_targeted: int
    uplift_net_gain: float


@dataclass(frozen=True)
class PolicyEvaluation:
    seed: int
    n_players: int
    offer_cost: float
    hazard_reduction: float
    coverage_pct: float
    annual_discount: float
    cox_c_index: float
    vip_vs_bonus_logrank_chi2: float
    vip_vs_bonus_logrank_p: float
    baseline_total_ltv: float
    blanket_risk: PolicyOutcome
    dr_d_uplift: PolicyOutcome
    budget_saved: float
    roi_advantage_pct_pts: float
    archetype_counts: dict[str, int]
    frontier: tuple[FrontierPoint, ...]
    segments: tuple[SegmentSummary, ...]

    def to_dict(self) -> dict:
        return {
            "seed": self.seed,
            "n_players": self.n_players,
            "offer_cost": self.offer_cost,
            "hazard_reduction": self.hazard_reduction,
            "coverage_pct": self.coverage_pct,
            "annual_discount": self.annual_discount,
            "cox_c_index": self.cox_c_index,
            "vip_vs_bonus_logrank_chi2": self.vip_vs_bonus_logrank_chi2,
            "vip_vs_bonus_logrank_p": self.vip_vs_bonus_logrank_p,
            "baseline_total_ltv": self.baseline_total_ltv,
            "blanket_risk": asdict(self.blanket_risk),
            "dr_d_uplift": asdict(self.dr_d_uplift),
            "budget_saved": self.budget_saved,
            "roi_advantage_pct_pts": self.roi_advantage_pct_pts,
            "archetype_counts": self.archetype_counts,
            "frontier": [asdict(f) for f in self.frontier],
            "segments": [asdict(s) for s in self.segments],
        }


def _player_discounted_ltv(
    daily_theo: float,
    hazard_mult: float,
    baseline_days: Sequence[int],
    baseline_h0: Sequence[float],
    annual_discount: float,
) -> float:
    """180-day Cash LTV integrated on exact 10-day Breslow survival checkpoints."""
    total = 0.0
    step_days = 10.0
    for day, h0 in zip(baseline_days, baseline_h0):
        surv = math.exp(-h0 * hazard_mult)
        df = (1.0 + annual_discount) ** (-day / 365.0)
        total += step_days * daily_theo * df * surv
    return total


def evaluate_retention_policies(
    dataset: CohortDataset | None = None,
    cox_model: CoxPHModel | None = None,
    *,
    offer_cost: float = 25.0,
    hazard_reduction: float = 0.30,
    coverage_pct: float = 0.25,
    annual_discount: float = 0.12,
) -> PolicyEvaluation:
    """Compare Blanket Churn-Risk targeting vs. Uplift-Gated incremental Cash LTV optimization."""
    if offer_cost < 0.0:
        raise ValueError("offer_cost must be non-negative.")
    if not (0.0 <= hazard_reduction <= 0.85):
        raise ValueError("hazard_reduction must be between 0.0 and 0.85.")
    if not (0.0 <= coverage_pct <= 1.0):
        raise ValueError("coverage_pct must be between 0.0 and 1.0.")

    ds = dataset if dataset is not None else generate_cohort(seed=2203)
    cox = cox_model if cox_model is not None else fit_cox_ph(ds.records, horizon_days=ds.horizon_days)

    days = cox.baseline_days
    h0 = cox.baseline_cum_hazard
    d90_idx = days.index(90) if 90 in days else min(8, len(days) - 1)
    h0_90 = h0[d90_idx]

    # Compute baseline LTV, model-estimated expected gain, realized uplift gain, and churn risk
    rows = []
    archetypes = {"Persuadable": 0, "Sure Thing": 0, "Lost Cause": 0, "Promo-Dilutive": 0}

    for idx, rec in enumerate(ds.records):
        h_mult = math.exp(cox.player_eta[idx])
        s90 = math.exp(-h0_90 * h_mult)
        churn_risk_90 = 1.0 - s90

        base_ltv = _player_discounted_ltv(rec.avg_daily_theo, h_mult, days, h0, annual_discount)

        # Observable model scoring avoids leaking hidden uplift_responsiveness:
        # High promo_dependency dampens genuine incremental organic hazard reduction.
        est_eff_red = hazard_reduction * max(0.06, 1.0 - 1.15 * rec.promo_dependency)
        est_treated_ltv = _player_discounted_ltv(
            rec.avg_daily_theo, h_mult * (1.0 - est_eff_red), days, h0, annual_discount
        )
        est_net_gain = (est_treated_ltv - base_ltv) - offer_cost

        # Ground-truth realization from player responsiveness
        real_eff_red = hazard_reduction * rec.uplift_responsiveness * (1.0 - 0.55 * max(0.0, rec.promo_dependency - 0.35))
        real_treated_ltv = _player_discounted_ltv(
            rec.avg_daily_theo, h_mult * (1.0 - real_eff_red), days, h0, annual_discount
        )
        real_gross_gain = real_treated_ltv - base_ltv
        real_net_gain = real_gross_gain - offer_cost

        if rec.promo_dependency >= 0.58 and real_net_gain < 0.0:
            arch = "Promo-Dilutive"
        elif s90 >= 0.72:
            arch = "Sure Thing"
        elif est_net_gain > 0.0 and real_net_gain > 0.0:
            arch = "Persuadable"
        else:
            arch = "Lost Cause"
        archetypes[arch] += 1

        rows.append(
            {
                "rec": rec,
                "base_ltv": base_ltv,
                "churn_risk_90": churn_risk_90,
                "est_net_gain": est_net_gain,
                "real_gross_gain": real_gross_gain,
                "real_net_gain": real_net_gain,
            }
        )

    baseline_total_ltv = sum(r["base_ltv"] for r in rows)
    by_risk = sorted(rows, key=lambda r: r["churn_risk_90"], reverse=True)
    by_uplift = sorted(rows, key=lambda r: r["est_net_gain"], reverse=True)

    def summarize_policy(name: str, picked: list[dict]) -> PolicyOutcome:
        mix = {seg: 0 for seg in SEGMENTS}
        for r in picked:
            mix[r["rec"].segment] += 1
        cnt = len(picked)
        cost = cnt * offer_cost
        gross = sum(r["real_gross_gain"] for r in picked)
        net = gross - cost
        roi = (100.0 * net / cost) if cost > 0.0 else 0.0
        return PolicyOutcome(
            policy_name=name,
            targeted_count=cnt,
            total_offer_cost=round(cost, 2),
            gross_incremental_ltv=round(gross, 2),
            net_incremental_ltv=round(net, 2),
            roi_pct=round(roi, 1),
            segment_mix=mix,
        )

    cap = round(ds.n_players * coverage_pct)
    blanket_picked = by_risk[:cap]
    uplift_picked = [r for r in by_uplift[:cap] if r["est_net_gain"] > 0.0]

    blanket_out = summarize_policy("Blanket Top-Risk Churn Targeting", blanket_picked)
    uplift_out = summarize_policy("Dr.D Hazard-Uplift Policy", uplift_picked)

    # Coverage frontier 5%..60%
    frontier: list[FrontierPoint] = []
    for cov in range(5, 65, 5):
        f_cap = round(ds.n_players * (cov / 100.0))
        b_res = summarize_policy("Blanket", by_risk[:f_cap])
        u_res = summarize_policy("Uplift", [r for r in by_uplift[:f_cap] if r["est_net_gain"] > 0.0])
        frontier.append(
            FrontierPoint(
                coverage_pct=cov,
                targeted_cap=f_cap,
                blanket_net_ltv=b_res.net_incremental_ltv,
                blanket_roi_pct=b_res.roi_pct,
                blanket_cost=b_res.total_offer_cost,
                uplift_net_ltv=u_res.net_incremental_ltv,
                uplift_roi_pct=u_res.roi_pct,
                uplift_targeted=u_res.targeted_count,
                uplift_cost=u_res.total_offer_cost,
            )
        )

    # Per-segment survival & targeting table
    blanket_ids = {r["rec"].player_id for r in blanket_picked}
    uplift_ids = {r["rec"].player_id for r in uplift_picked}
    seg_rows: dict[str, list[dict]] = {seg: [] for seg in SEGMENTS}
    for r in rows:
        seg_rows[r["rec"].segment].append(r)

    km_by_seg = {}
    seg_summaries: list[SegmentSummary] = []
    for seg in SEGMENTS:
        grp = seg_rows[seg]
        durations = [r["rec"].observed_days for r in grp]
        events = [r["rec"].churned for r in grp]
        km = kaplan_meier(durations, events)
        km_by_seg[seg] = (durations, events)
        cens_pct = 100.0 * sum(1 for ev in events if not ev) / len(events)
        seg_summaries.append(
            SegmentSummary(
                segment=seg,
                players=len(grp),
                censored_pct=round(cens_pct, 1),
                median_survival_days=km.median_survival_days,
                d30_survival_pct=round(km.d30 * 100.0, 1),
                d90_survival_pct=round(km.d90 * 100.0, 1),
                d180_survival_pct=round(km.d180 * 100.0, 1),
                avg_base_ltv=round(sum(r["base_ltv"] for r in grp) / len(grp), 2),
                uplift_targeted=sum(1 for r in grp if r["rec"].player_id in uplift_ids),
                blanket_targeted=sum(1 for r in grp if r["rec"].player_id in blanket_ids),
                uplift_net_gain=round(
                    sum(r["real_net_gain"] for r in grp if r["rec"].player_id in uplift_ids), 2
                ),
            )
        )

    lr = log_rank_test(*km_by_seg["VIP High-Roller"], *km_by_seg["Bonus-Hunter Promo"])

    return PolicyEvaluation(
        seed=ds.seed,
        n_players=ds.n_players,
        offer_cost=offer_cost,
        hazard_reduction=hazard_reduction,
        coverage_pct=coverage_pct,
        annual_discount=annual_discount,
        cox_c_index=cox.concordance_index,
        vip_vs_bonus_logrank_chi2=lr.chi2,
        vip_vs_bonus_logrank_p=lr.p_value,
        baseline_total_ltv=round(baseline_total_ltv, 2),
        blanket_risk=blanket_out,
        dr_d_uplift=uplift_out,
        budget_saved=round(blanket_out.total_offer_cost - uplift_out.total_offer_cost, 2),
        roi_advantage_pct_pts=round(uplift_out.roi_pct - blanket_out.roi_pct, 1),
        archetype_counts=archetypes,
        frontier=tuple(frontier),
        segments=tuple(seg_summaries),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Survival Analysis, Cox PH & LTV Uplift Optimizer.")
    parser.add_argument("--seed", type=int, default=2203)
    parser.add_argument("--players", type=int, default=1200)
    parser.add_argument("--offer-cost", type=float, default=25.0)
    parser.add_argument("--hazard-reduction", type=float, default=0.30)
    parser.add_argument("--coverage", type=float, default=0.25)
    args = parser.parse_args()

    ds = generate_cohort(n_players=args.players, seed=args.seed)
    cox = fit_cox_ph(ds.records, horizon_days=ds.horizon_days)
    ev = evaluate_retention_policies(
        ds,
        cox,
        offer_cost=args.offer_cost,
        hazard_reduction=args.hazard_reduction,
        coverage_pct=args.coverage,
    )
    print(json.dumps(ev.to_dict(), indent=2))


if __name__ == "__main__":
    main()
