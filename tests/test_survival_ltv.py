"""Unit tests for player-survival-ltv-lab (KM, Greenwood CI, Log-Rank, Cox PH, and LTV policy)."""

from __future__ import annotations

import math
import unittest

from survival_ltv.cohort import SEGMENTS, generate_cohort
from survival_ltv.ltv_policy import evaluate_retention_policies
from survival_ltv.survival import fit_cox_ph, kaplan_meier, log_rank_test


class SurvivalLTVTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = generate_cohort(n_players=1200, horizon_days=180, seed=2203)
        cls.cox = fit_cox_ph(cls.dataset.records, horizon_days=cls.dataset.horizon_days)
        cls.eval_default = evaluate_retention_policies(cls.dataset, cls.cox)

    def test_cohort_dimensions_censoring_and_segments(self) -> None:
        self.assertEqual(len(self.dataset.records), 1200)
        self.assertEqual(self.dataset.censored_count + self.dataset.churned_count, 1200)
        self.assertGreater(self.dataset.censored_count, 150)
        self.assertGreater(self.dataset.churned_count, 400)
        seg_set = {r.segment for r in self.dataset.records}
        self.assertEqual(seg_set, set(SEGMENTS))

    def test_cohort_seed_determinism(self) -> None:
        ds2 = generate_cohort(n_players=1200, horizon_days=180, seed=2203)
        self.assertEqual(self.dataset.records[:10], ds2.records[:10])
        self.assertEqual(self.dataset.censored_count, ds2.censored_count)

    def test_invalid_cohort_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            generate_cohort(n_players=10)
        with self.assertRaises(ValueError):
            generate_cohort(horizon_days=10)

    def test_kaplan_meier_textbook_exact_calculation(self) -> None:
        # Classic toy right-censored sample:
        # t=10 event (d=1, n=4 -> 0.75); t=15 censored (n->2); t=20 event (d=1, n=2 -> 0.375)
        durations = [10, 15, 20, 30]
        events = [True, False, True, False]
        km = kaplan_meier(durations, events)
        self.assertAlmostEqual(km.survival_at(5), 1.0, places=6)
        self.assertAlmostEqual(km.survival_at(10), 0.75, places=6)
        self.assertAlmostEqual(km.survival_at(20), 0.375, places=6)
        self.assertEqual(km.median_survival_days, 20)
        # Check exact Greenwood SE at t=10: 0.75 * sqrt(1/(4*3))
        se_10 = 0.75 * math.sqrt(1.0 / 12.0)
        pt_10 = next(p for p in km.points if p.time == 10)
        self.assertAlmostEqual(pt_10.lower_95, 0.75 - 1.96 * se_10, places=4)

    def test_kaplan_meier_monotonic_and_bounded(self) -> None:
        durations = [r.observed_days for r in self.dataset.records]
        events = [r.churned for r in self.dataset.records]
        km = kaplan_meier(durations, events)
        prev = 1.0
        for pt in km.points:
            self.assertLessEqual(pt.survival, prev + 1e-9)
            self.assertGreaterEqual(pt.lower_95, 0.0)
            self.assertLessEqual(pt.upper_95, 1.0)
            self.assertLessEqual(pt.lower_95, pt.survival + 1e-9)
            self.assertLessEqual(pt.survival, pt.upper_95 + 1e-9)
            prev = pt.survival

    def test_kaplan_meier_validation_rejects_empty_or_nonpositive(self) -> None:
        with self.assertRaises(ValueError):
            kaplan_meier([], [])
        with self.assertRaises(ValueError):
            kaplan_meier([0, 5], [True, False])

    def test_segment_survival_hierarchy_vip_longest_bonus_shortest(self) -> None:
        by_seg = {s.segment: s for s in self.eval_default.segments}
        self.assertGreater(
            by_seg["VIP High-Roller"].d90_survival_pct,
            by_seg["Core Multi-Channel"].d90_survival_pct,
        )
        self.assertGreater(
            by_seg["Core Multi-Channel"].d90_survival_pct,
            by_seg["Casual Weekend"].d90_survival_pct,
        )
        self.assertGreater(
            by_seg["Casual Weekend"].d90_survival_pct,
            by_seg["Bonus-Hunter Promo"].d90_survival_pct,
        )

    def test_log_rank_test_separates_vip_and_bonus_hunters(self) -> None:
        vip = [r for r in self.dataset.records if r.segment == "VIP High-Roller"]
        bon = [r for r in self.dataset.records if r.segment == "Bonus-Hunter Promo"]
        lr = log_rank_test(
            [r.observed_days for r in vip],
            [r.churned for r in vip],
            [r.observed_days for r in bon],
            [r.churned for r in bon],
        )
        self.assertGreater(lr.chi2, 100.0)
        self.assertLess(lr.p_value, 1e-10)

    def test_log_rank_identical_groups_gives_zero_chi2(self) -> None:
        durs = [10, 20, 30, 40, 50]
        evs = [True, False, True, True, False]
        lr = log_rank_test(durs, evs, durs, evs)
        self.assertAlmostEqual(lr.chi2, 0.0, places=6)
        self.assertAlmostEqual(lr.p_value, 1.0, places=6)

    def test_cox_ph_converges_with_high_concordance(self) -> None:
        self.assertLess(self.cox.iterations, 20)
        self.assertGreater(self.cox.concordance_index, 0.72)
        self.assertEqual(len(self.cox.covariates), 5)

    def test_cox_ph_recovers_exact_covariate_directions(self) -> None:
        covs = {c.name: c for c in self.cox.covariates}
        # Risk factors -> HR > 1.0
        self.assertGreater(covs["early_bust_rate"].hazard_ratio, 1.15)
        self.assertGreater(covs["promo_dependency"].hazard_ratio, 1.10)
        # Protective behavioral depth -> HR < 1.0
        self.assertLess(covs["avg_session_minutes"].hazard_ratio, 0.85)
        self.assertLess(covs["game_mix_diversity"].hazard_ratio, 1.0)
        self.assertLess(covs["log_daily_theo"].hazard_ratio, 1.0)

    def test_cox_baseline_cumulative_hazard_is_monotone_non_decreasing(self) -> None:
        h0 = self.cox.baseline_cum_hazard
        self.assertTrue(all(h0[i] <= h0[i + 1] + 1e-12 for i in range(len(h0) - 1)))
        self.assertGreater(h0[-1], h0[0])

    def test_uplift_policy_beats_blanket_risk_in_net_ltv_and_roi(self) -> None:
        ev = self.eval_default
        self.assertGreater(ev.dr_d_uplift.net_incremental_ltv, ev.blanket_risk.net_incremental_ltv)
        self.assertGreater(ev.dr_d_uplift.roi_pct, ev.blanket_risk.roi_pct)
        self.assertGreater(ev.roi_advantage_pct_pts, 500.0)

    def test_blanket_risk_over_targets_bonus_hunters_while_uplift_avoids_them(self) -> None:
        ev = self.eval_default
        self.assertGreater(ev.blanket_risk.segment_mix["Bonus-Hunter Promo"], 100)
        self.assertEqual(ev.dr_d_uplift.segment_mix["Bonus-Hunter Promo"], 0)

    def test_zero_coverage_yields_zero_cost_and_zero_incremental_ltv(self) -> None:
        ev0 = evaluate_retention_policies(self.dataset, self.cox, coverage_pct=0.0)
        self.assertEqual(ev0.dr_d_uplift.targeted_count, 0)
        self.assertEqual(ev0.dr_d_uplift.total_offer_cost, 0.0)
        self.assertEqual(ev0.dr_d_uplift.net_incremental_ltv, 0.0)
        self.assertEqual(ev0.blanket_risk.targeted_count, 0)

    def test_higher_offer_cost_reduces_roi_and_gates_marginal_players(self) -> None:
        ev_low = evaluate_retention_policies(self.dataset, self.cox, offer_cost=15.0, coverage_pct=0.45)
        ev_high = evaluate_retention_policies(self.dataset, self.cox, offer_cost=65.0, coverage_pct=0.45)
        self.assertGreater(ev_low.dr_d_uplift.roi_pct, ev_high.dr_d_uplift.roi_pct)
        self.assertGreaterEqual(ev_low.dr_d_uplift.targeted_count, ev_high.dr_d_uplift.targeted_count)

    def test_uplift_dominates_blanket_across_entire_coverage_frontier(self) -> None:
        self.assertEqual(len(self.eval_default.frontier), 12)
        for pt in self.eval_default.frontier:
            self.assertGreater(pt.uplift_net_ltv, pt.blanket_net_ltv)
            self.assertGreater(pt.uplift_roi_pct, pt.blanket_roi_pct)

    def test_invalid_policy_parameters_raise(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retention_policies(self.dataset, self.cox, offer_cost=-5.0)
        with self.assertRaises(ValueError):
            evaluate_retention_policies(self.dataset, self.cox, coverage_pct=1.5)


if __name__ == "__main__":
    unittest.main()
