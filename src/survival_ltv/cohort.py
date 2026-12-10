"""Deterministic player cohort generator with right-censored survival times and heterogeneous uplift."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

SEGMENTS: tuple[str, ...] = (
    "VIP High-Roller",
    "Core Multi-Channel",
    "Casual Weekend",
    "Bonus-Hunter Promo",
)

SEGMENT_SHARES: tuple[tuple[str, float], ...] = (
    ("VIP High-Roller", 0.12),
    ("Core Multi-Channel", 0.34),
    ("Casual Weekend", 0.38),
    ("Bonus-Hunter Promo", 0.16),
)

# Segment covariate centers:
# (sess_mu, sess_sd, bust_mu, bust_sd, promo_mu, promo_sd, mix_mu, mix_sd, theo_mu, theo_sd, resp_mu, resp_sd)
_SEGMENT_PARAMS: dict[str, tuple[float, ...]] = {
    "VIP High-Roller": (44.0, 6.5, 0.09, 0.03, 0.14, 0.04, 0.78, 0.09, 86.0, 18.0, 0.56, 0.09),
    "Core Multi-Channel": (31.0, 5.5, 0.16, 0.04, 0.21, 0.06, 0.60, 0.10, 32.0, 7.0, 0.90, 0.08),
    "Casual Weekend": (19.0, 4.5, 0.29, 0.06, 0.31, 0.07, 0.36, 0.09, 14.0, 3.2, 0.58, 0.11),
    "Bonus-Hunter Promo": (11.5, 3.0, 0.42, 0.07, 0.76, 0.09, 0.18, 0.07, 8.2, 1.8, 0.16, 0.06),
}


@dataclass(frozen=True)
class PlayerRecord:
    player_id: str
    segment: str
    observed_days: int
    churned: bool
    censor_horizon_days: int
    avg_session_minutes: float
    early_bust_rate: float
    promo_dependency: float
    game_mix_diversity: float
    avg_daily_theo: float
    true_log_hazard: float
    uplift_responsiveness: float


@dataclass(frozen=True)
class CohortDataset:
    seed: int
    n_players: int
    horizon_days: int
    records: tuple[PlayerRecord, ...]
    censored_count: int
    churned_count: int


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def generate_cohort(
    *,
    n_players: int = 1200,
    horizon_days: int = 180,
    seed: int = 2203,
) -> CohortDataset:
    """Generate a right-censored 180-day iGaming cohort under a true proportional-hazards law."""
    if n_players < 40:
        raise ValueError("n_players must be at least 40.")
    if horizon_days < 30:
        raise ValueError("horizon_days must be at least 30.")

    rng = random.Random(seed)
    counts = [round(n_players * share) for _, share in SEGMENT_SHARES]
    diff = n_players - sum(counts)
    counts[1] += diff  # absorb rounding remainder in Core Multi-Channel

    seg_labels: list[str] = []
    for (seg, _), cnt in zip(SEGMENT_SHARES, counts):
        seg_labels.extend([seg] * cnt)
    rng.shuffle(seg_labels)

    # True PH baseline hazard (daily rate) and exact linear-predictor coefficients
    base_daily_rate = 0.0105
    log_theo_ref = math.log1p(22.0)

    records: list[PlayerRecord] = []
    censored_count = 0
    churned_count = 0

    for idx, seg in enumerate(seg_labels):
        (
            sess_mu,
            sess_sd,
            bust_mu,
            bust_sd,
            promo_mu,
            promo_sd,
            mix_mu,
            mix_sd,
            theo_mu,
            theo_sd,
            resp_mu,
            resp_sd,
        ) = _SEGMENT_PARAMS[seg]

        sess = round(_clamp(rng.gauss(sess_mu, sess_sd), 4.0, 85.0), 2)
        bust = round(_clamp(rng.gauss(bust_mu, bust_sd), 0.02, 0.72), 4)
        promo = round(_clamp(rng.gauss(promo_mu, promo_sd), 0.03, 0.96), 4)
        mix = round(_clamp(rng.gauss(mix_mu, mix_sd), 0.05, 0.98), 4)
        theo = round(_clamp(rng.gauss(theo_mu, theo_sd), 3.0, 220.0), 2)

        # True proportional-hazards linear predictor (positive => shorter retention)
        eta = (
            2.45 * (bust - 0.24)
            + 1.65 * (promo - 0.30)
            - 0.034 * (sess - 24.0)
            - 1.25 * (mix - 0.45)
            - 0.22 * (math.log1p(theo) - log_theo_ref)
        )
        daily_hazard = base_daily_rate * math.exp(_clamp(eta, -3.5, 3.5))
        u = max(1e-12, rng.random())
        raw_event_day = max(1, int(math.ceil(-math.log(u) / daily_hazard)))

        # Administrative staggered enrollment (days 0..45) creates genuine right censoring
        enroll_offset = rng.randint(0, 45)
        censor_horizon = max(30, horizon_days - enroll_offset)

        if raw_event_day <= censor_horizon:
            observed = raw_event_day
            churned = True
            churned_count += 1
        else:
            observed = censor_horizon
            churned = False
            censored_count += 1

        # Ground-truth persuadability inversely coupled with promo dependency + mild noise
        resp_raw = rng.gauss(resp_mu, resp_sd) - 0.22 * max(0.0, promo - 0.40)
        responsiveness = round(_clamp(resp_raw, 0.02, 1.05), 4)

        records.append(
            PlayerRecord(
                player_id=f"PLR-{idx + 1:04d}",
                segment=seg,
                observed_days=observed,
                churned=churned,
                censor_horizon_days=censor_horizon,
                avg_session_minutes=sess,
                early_bust_rate=bust,
                promo_dependency=promo,
                game_mix_diversity=mix,
                avg_daily_theo=theo,
                true_log_hazard=round(eta, 4),
                uplift_responsiveness=responsiveness,
            )
        )

    return CohortDataset(
        seed=seed,
        n_players=n_players,
        horizon_days=horizon_days,
        records=tuple(records),
        censored_count=censored_count,
        churned_count=churned_count,
    )
