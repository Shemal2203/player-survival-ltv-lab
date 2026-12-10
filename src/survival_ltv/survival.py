"""Kaplan-Meier estimator, Greenwood variance, Mantel-Cox log-rank test, and Cox PH MLE."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Sequence

from .cohort import PlayerRecord

COVARIATE_NAMES: tuple[str, ...] = (
    "early_bust_rate",
    "promo_dependency",
    "avg_session_minutes",
    "game_mix_diversity",
    "log_daily_theo",
)


@dataclass(frozen=True)
class KaplanMeierPoint:
    time: int
    at_risk: int
    events: int
    censored: int
    survival: float
    lower_95: float
    upper_95: float


@dataclass(frozen=True)
class KaplanMeierCurve:
    n_subjects: int
    n_events: int
    n_censored: int
    median_survival_days: int | None
    d30: float
    d60: float
    d90: float
    d180: float
    points: tuple[KaplanMeierPoint, ...]

    def survival_at(self, day: int) -> float:
        s = 1.0
        for pt in self.points:
            if pt.time <= day:
                s = pt.survival
            else:
                break
        return s


@dataclass(frozen=True)
class LogRankResult:
    chi2: float
    p_value: float
    observed_a: float
    expected_a: float
    observed_b: float
    expected_b: float


@dataclass(frozen=True)
class CoxCovariate:
    name: str
    beta: float
    std_error: float
    hazard_ratio: float
    hr_lower_95: float
    hr_upper_95: float
    z_score: float
    p_value: float
    mean_raw: float
    std_raw: float


@dataclass(frozen=True)
class CoxPHModel:
    n_subjects: int
    n_events: int
    iterations: int
    log_likelihood: float
    concordance_index: float
    covariates: tuple[CoxCovariate, ...]
    baseline_days: tuple[int, ...]
    baseline_cum_hazard: tuple[float, ...]
    player_eta: tuple[float, ...]

    def predict_survival_curve(self, player_index: int) -> list[tuple[int, float]]:
        mult = math.exp(self.player_eta[player_index])
        return [
            (day, math.exp(-h0 * mult))
            for day, h0 in zip(self.baseline_days, self.baseline_cum_hazard)
        ]


def kaplan_meier(durations: Sequence[int], events: Sequence[bool]) -> KaplanMeierCurve:
    """Exact Kaplan-Meier product-limit survival curve with Greenwood 95% bounds."""
    if not durations or len(durations) != len(events):
        raise ValueError("durations and events must be non-empty sequences of equal length.")

    n_total = len(durations)
    events_by_t: dict[int, int] = defaultdict(int)
    censored_by_t: dict[int, int] = defaultdict(int)
    for t, ev in zip(durations, events):
        if t <= 0:
            raise ValueError("All survival durations must be strictly positive.")
        if ev:
            events_by_t[int(t)] += 1
        else:
            censored_by_t[int(t)] += 1

    all_times = sorted(set(events_by_t.keys()) | set(censored_by_t.keys()))
    at_risk = n_total
    surv = 1.0
    greenwood_sum = 0.0

    points: list[KaplanMeierPoint] = [
        KaplanMeierPoint(
            time=0,
            at_risk=n_total,
            events=0,
            censored=0,
            survival=1.0,
            lower_95=1.0,
            upper_95=1.0,
        )
    ]

    median_day: int | None = None
    total_events = 0
    total_censored = 0

    for t in all_times:
        d = events_by_t[t]
        c = censored_by_t[t]
        total_events += d
        total_censored += c

        if d > 0:
            surv *= 1.0 - (d / at_risk)
            if at_risk > d:
                greenwood_sum += d / (at_risk * (at_risk - d))
            se = surv * math.sqrt(greenwood_sum)
            lo = max(0.0, surv - 1.96 * se)
            hi = min(1.0, surv + 1.96 * se)
            points.append(
                KaplanMeierPoint(
                    time=t,
                    at_risk=at_risk,
                    events=d,
                    censored=c,
                    survival=round(surv, 6),
                    lower_95=round(lo, 6),
                    upper_95=round(hi, 6),
                )
            )
            if median_day is None and surv <= 0.5:
                median_day = t

        at_risk -= d + c

    # Ensure terminal observation horizon point exists for plotting
    max_t = all_times[-1]
    if points[-1].time < max_t:
        se = surv * math.sqrt(greenwood_sum)
        points.append(
            KaplanMeierPoint(
                time=max_t,
                at_risk=0,
                events=0,
                censored=0,
                survival=round(surv, 6),
                lower_95=round(max(0.0, surv - 1.96 * se), 6),
                upper_95=round(min(1.0, surv + 1.96 * se), 6),
            )
        )

    curve = KaplanMeierCurve(
        n_subjects=n_total,
        n_events=total_events,
        n_censored=total_censored,
        median_survival_days=median_day,
        d30=1.0,
        d60=1.0,
        d90=1.0,
        d180=1.0,
        points=tuple(points),
    )
    return KaplanMeierCurve(
        n_subjects=curve.n_subjects,
        n_events=curve.n_events,
        n_censored=curve.n_censored,
        median_survival_days=curve.median_survival_days,
        d30=round(curve.survival_at(30), 4),
        d60=round(curve.survival_at(60), 4),
        d90=round(curve.survival_at(90), 4),
        d180=round(curve.survival_at(180), 4),
        points=curve.points,
    )


def log_rank_test(
    durations_a: Sequence[int],
    events_a: Sequence[bool],
    durations_b: Sequence[int],
    events_b: Sequence[bool],
) -> LogRankResult:
    """Two-sample Mantel-Cox log-rank test comparing survival distributions."""
    if not durations_a or not durations_b:
        raise ValueError("Both groups must be non-empty for log-rank comparison.")
    if len(durations_a) != len(events_a) or len(durations_b) != len(events_b):
        raise ValueError("durations and events must match in length for each group.")

    ev_a: dict[int, int] = defaultdict(int)
    cens_a: dict[int, int] = defaultdict(int)
    ev_b: dict[int, int] = defaultdict(int)
    cens_b: dict[int, int] = defaultdict(int)
    for t, ev in zip(durations_a, events_a):
        (ev_a if ev else cens_a)[int(t)] += 1
    for t, ev in zip(durations_b, events_b):
        (ev_b if ev else cens_b)[int(t)] += 1

    all_t = sorted(set(ev_a) | set(cens_a) | set(ev_b) | set(cens_b))
    n_a = len(durations_a)
    n_b = len(durations_b)

    obs_a = 0.0
    exp_a = 0.0
    obs_b = 0.0
    exp_b = 0.0
    var_sum = 0.0

    for t in all_t:
        d_a = ev_a[t]
        d_b = ev_b[t]
        d_tot = d_a + d_b
        n_tot = n_a + n_b
        if d_tot > 0 and n_tot > 0:
            e_a = d_tot * (n_a / n_tot)
            e_b = d_tot * (n_b / n_tot)
            obs_a += d_a
            obs_b += d_b
            exp_a += e_a
            exp_b += e_b
            if n_tot > 1:
                var_sum += (n_a * n_b * d_tot * (n_tot - d_tot)) / ((n_tot * n_tot) * (n_tot - 1))
        n_a -= d_a + cens_a[t]
        n_b -= d_b + cens_b[t]

    chi2 = ((obs_a - exp_a) ** 2 / var_sum) if var_sum > 1e-12 else 0.0
    p_val = math.erfc(math.sqrt(chi2 / 2.0)) if chi2 > 0.0 else 1.0
    return LogRankResult(
        chi2=round(chi2, 4),
        p_value=p_val,
        observed_a=obs_a,
        expected_a=round(exp_a, 2),
        observed_b=obs_b,
        expected_b=round(exp_b, 2),
    )


def _solve_linear(mat: list[list[float]], rhs: list[float]) -> list[float]:
    """Partial-pivoted Gaussian elimination for small p x p positive-definite Fisher info."""
    p = len(rhs)
    a = [row[:] + [rhs[i]] for i, row in enumerate(mat)]
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-12:
            a[piv][col] += 1e-6
        a[col], a[piv] = a[piv], a[col]
        div = a[col][col]
        for j in range(col, p + 1):
            a[col][j] /= div
        for r in range(p):
            if r == col:
                continue
            factor = a[r][col]
            for j in range(col, p + 1):
                a[r][j] -= factor * a[col][j]
    return [a[i][p] for i in range(p)]


def _invert_matrix(mat: list[list[float]]) -> list[list[float]]:
    p = len(mat)
    inv_cols = []
    for j in range(p):
        e = [1.0 if i == j else 0.0 for i in range(p)]
        inv_cols.append(_solve_linear(mat, e))
    return [[inv_cols[j][i] for j in range(p)] for i in range(p)]


def _raw_covariate_row(r: PlayerRecord) -> list[float]:
    return [
        r.early_bust_rate,
        r.promo_dependency,
        r.avg_session_minutes,
        r.game_mix_diversity,
        math.log1p(r.avg_daily_theo),
    ]


def fit_cox_ph(
    records: Sequence[PlayerRecord],
    *,
    horizon_days: int = 180,
    tol: float = 1e-7,
    max_iter: int = 35,
) -> CoxPHModel:
    """Fit Cox Proportional Hazards model via Breslow partial likelihood Newton-Raphson."""
    if len(records) < 20:
        raise ValueError("fit_cox_ph requires at least 20 player records.")

    n = len(records)
    p = len(COVARIATE_NAMES)
    raw_x = [_raw_covariate_row(r) for r in records]

    means = [sum(raw_x[i][j] for i in range(n)) / n for j in range(p)]
    stds = []
    for j in range(p):
        var = sum((raw_x[i][j] - means[j]) ** 2 for i in range(n)) / max(1, n - 1)
        stds.append(math.sqrt(var) if var > 1e-12 else 1.0)

    std_x = [[(raw_x[i][j] - means[j]) / stds[j] for j in range(p)] for i in range(n)]

    # Sort descending by duration for single-pass O(n * p^2) risk-set accumulation
    order = sorted(range(n), key=lambda i: records[i].observed_days, reverse=True)
    # Pre-group indices by exact unique duration in descending order
    time_groups: list[tuple[int, list[int], list[int]]] = []
    cur_t = None
    ev_idxs: list[int] = []
    all_idxs: list[int] = []
    for i in order:
        t = records[i].observed_days
        if cur_t is None:
            cur_t = t
        if t != cur_t:
            time_groups.append((cur_t, ev_idxs, all_idxs))
            cur_t = t
            ev_idxs = []
            all_idxs = []
        all_idxs.append(i)
        if records[i].churned:
            ev_idxs.append(i)
    if cur_t is not None:
        time_groups.append((cur_t, ev_idxs, all_idxs))

    def eval_likelihood(beta: list[float]) -> tuple[float, list[float], list[list[float]]]:
        ll = 0.0
        grad = [0.0] * p
        info = [[0.0] * p for _ in range(p)]
        s0 = 0.0
        s1 = [0.0] * p
        s2 = [[0.0] * p for _ in range(p)]

        for _, ev_list, grp_list in time_groups:
            for i in grp_list:
                xi = std_x[i]
                eta = max(-20.0, min(20.0, sum(beta[j] * xi[j] for j in range(p))))
                w = math.exp(eta)
                s0 += w
                for j in range(p):
                    s1[j] += w * xi[j]
                    w_xj = w * xi[j]
                    for k in range(p):
                        s2[j][k] += w_xj * xi[k]
            d = len(ev_list)
            if d == 0:
                continue
            inv_s0 = 1.0 / max(s0, 1e-12)
            xbar = [s1[j] * inv_s0 for j in range(p)]
            for i in ev_list:
                xi = std_x[i]
                eta = max(-20.0, min(20.0, sum(beta[j] * xi[j] for j in range(p))))
                ll += eta - math.log(max(s0, 1e-12))
                for j in range(p):
                    grad[j] += xi[j] - xbar[j]
            for j in range(p):
                for k in range(p):
                    cov_jk = s2[j][k] * inv_s0 - xbar[j] * xbar[k]
                    info[j][k] += d * cov_jk
        return ll, grad, info

    beta = [0.0] * p
    iterations = 0
    ll, grad, info = eval_likelihood(beta)

    for it in range(1, max_iter + 1):
        iterations = it
        step = _solve_linear(info, grad)
        max_step = max(abs(v) for v in step)
        step_scale = 1.0
        improved = False
        for _ in range(10):
            cand = [beta[j] + step_scale * step[j] for j in range(p)]
            c_ll, c_grad, c_info = eval_likelihood(cand)
            if c_ll >= ll - 1e-10:
                beta, ll, grad, info = cand, c_ll, c_grad, c_info
                improved = True
                break
            step_scale *= 0.5
        if not improved or max_step * step_scale < tol:
            break

    inv_info = _invert_matrix(info)
    covariates: list[CoxCovariate] = []
    for j, cname in enumerate(COVARIATE_NAMES):
        se = math.sqrt(max(1e-12, inv_info[j][j]))
        b = beta[j]
        z = b / se
        p_val = math.erfc(abs(z) / math.sqrt(2.0))
        covariates.append(
            CoxCovariate(
                name=cname,
                beta=round(b, 4),
                std_error=round(se, 4),
                hazard_ratio=round(math.exp(b), 4),
                hr_lower_95=round(math.exp(b - 1.96 * se), 4),
                hr_upper_95=round(math.exp(b + 1.96 * se), 4),
                z_score=round(z, 3),
                p_value=p_val,
                mean_raw=round(means[j], 4),
                std_raw=round(stds[j], 4),
            )
        )

    player_eta = [
        round(sum(beta[j] * std_x[i][j] for j in range(p)), 5) for i in range(n)
    ]

    # Harrell's C-index
    concordant = 0.0
    comparable = 0.0
    for i in range(n):
        if not records[i].churned:
            continue
        ti = records[i].observed_days
        ri = player_eta[i]
        for k in range(n):
            if records[k].observed_days > ti:
                comparable += 1.0
                rk = player_eta[k]
                if ri > rk:
                    concordant += 1.0
                elif ri == rk:
                    concordant += 0.5
    c_index = (concordant / comparable) if comparable > 0 else 0.5

    # Breslow cumulative baseline hazard H0(t) evaluated ascending over event times
    s0_at_t: dict[int, tuple[int, float]] = {}
    running_s0 = 0.0
    for t_val, ev_list, grp_list in time_groups:
        for i in grp_list:
            running_s0 += math.exp(max(-20.0, min(20.0, player_eta[i])))
        if ev_list:
            s0_at_t[t_val] = (len(ev_list), running_s0)

    checkpoints = list(range(10, horizon_days + 1, 10))
    cum_h = 0.0
    h0_series: list[float] = []
    sorted_event_days = sorted(s0_at_t.keys())
    ev_ptr = 0
    for cp in checkpoints:
        while ev_ptr < len(sorted_event_days) and sorted_event_days[ev_ptr] <= cp:
            d_k, s0_k = s0_at_t[sorted_event_days[ev_ptr]]
            cum_h += d_k / max(s0_k, 1e-12)
            ev_ptr += 1
        h0_series.append(round(cum_h, 6))

    total_events = sum(1 for r in records if r.churned)
    return CoxPHModel(
        n_subjects=n,
        n_events=total_events,
        iterations=iterations,
        log_likelihood=round(ll, 3),
        concordance_index=round(c_index, 4),
        covariates=tuple(covariates),
        baseline_days=tuple(checkpoints),
        baseline_cum_hazard=tuple(h0_series),
        player_eta=tuple(player_eta),
    )
