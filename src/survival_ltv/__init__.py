"""Pure-Python 3.12 survival analysis, Cox Proportional Hazards, and uplift-gated LTV optimizer."""

from .cohort import CohortDataset, PlayerRecord, SEGMENTS, generate_cohort
from .ltv_policy import PolicyEvaluation, PolicyOutcome, SegmentSummary, evaluate_retention_policies
from .survival import (
    CoxCovariate,
    CoxPHModel,
    KaplanMeierCurve,
    KaplanMeierPoint,
    LogRankResult,
    fit_cox_ph,
    kaplan_meier,
    log_rank_test,
)

__all__ = [
    "CohortDataset",
    "CoxCovariate",
    "CoxPHModel",
    "KaplanMeierCurve",
    "KaplanMeierPoint",
    "LogRankResult",
    "PlayerRecord",
    "PolicyEvaluation",
    "PolicyOutcome",
    "SEGMENTS",
    "SegmentSummary",
    "evaluate_retention_policies",
    "fit_cox_ph",
    "generate_cohort",
    "kaplan_meier",
    "log_rank_test",
]
