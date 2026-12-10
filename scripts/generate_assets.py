"""Generate data-driven SVG chart for Kaplan-Meier survival curves and Uplift LTV Frontier."""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

from survival_ltv.cohort import SEGMENTS, generate_cohort
from survival_ltv.ltv_policy import evaluate_retention_policies
from survival_ltv.survival import fit_cox_ph, kaplan_meier

SEG_STYLES = {
    "VIP High-Roller": ("VIP High-Roller", "#E5B45B"),
    "Core Multi-Channel": ("Core Multi-Channel", "#38D39F"),
    "Casual Weekend": ("Casual Weekend", "#22C1C3"),
    "Bonus-Hunter Promo": ("Bonus-Hunter Promo", "#F25F5C"),
}


def generate_survival_svg(output_path: Path) -> dict:
    ds = generate_cohort(n_players=1200, horizon_days=180, seed=2203)
    cox = fit_cox_ph(ds.records, horizon_days=ds.horizon_days)
    ev = evaluate_retention_policies(ds, cox, offer_cost=25.0, hazard_reduction=0.30, coverage_pct=0.25)

    # Left panel: Kaplan-Meier Survival Curves across 4 segments
    lpx, lpy, lpw, lph = 60, 128, 396, 200
    lsx = lambda day: lpx + (day / 180.0) * lpw
    lsy = lambda s: lpy + lph - s * lph

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 420" width="920" height="420" role="img" aria-label="Kaplan-Meier Survival Curves and Uplift LTV Frontier">',
        "  <defs>",
        '    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#0B1628"/>',
        '      <stop offset="100%" stop-color="#0D1D35"/>',
        "    </linearGradient>",
        "  </defs>",
        '  <rect x="0" y="0" width="920" height="420" rx="12" fill="url(#bgGrad)" stroke="#1E3454" stroke-width="1.5"/>',
        '  <rect x="24" y="20" width="4" height="36" rx="2" fill="#E5B45B"/>',
        '  <text x="38" y="36" fill="#F4F7FB" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="17" font-weight="700">Player Survival Analysis &amp; Uplift-Gated LTV Optimization</text>',
        f'  <text x="38" y="54" fill="#8FA6C6" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="11.5">Kaplan-Meier cohort survival (n=1,200) · Cox PH C-Index {cox.concordance_index:.4f} · Log-Rank χ²={ev.vip_vs_bonus_logrank_chi2:.1f}</text>',
        '  <rect x="640" y="22" width="256" height="28" rx="14" fill="#10203A" stroke="#38D39F" stroke-width="1"/>',
        f'  <text x="768" y="40" text-anchor="middle" fill="#38D39F" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="11" font-weight="700">Uplift ROI: +{ev.dr_d_uplift.roi_pct:.0f}% vs +{ev.blanket_risk.roi_pct:.1f}% Blanket</text>',
        # Left panel
        '  <rect x="24" y="72" width="448" height="310" rx="8" fill="#10203A" stroke="#1D3251" stroke-width="1"/>',
        '  <text x="40" y="95" fill="#F4F7FB" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="13" font-weight="700">Kaplan-Meier Survival Curves (Day 0 → Day 180)</text>',
        '  <text x="40" y="112" fill="#8FA6C6" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="10.5">Right-censored cohorts with 95% Greenwood confidence bounds</text>',
    ]

    for pct in (0, 25, 50, 75, 100):
        gy = lsy(pct / 100.0)
        lines.extend([
            f'  <line x1="{lpx}" y1="{gy:.1f}" x2="{lpx + lpw}" y2="{gy:.1f}" stroke="#1D3251" stroke-width="1"/>',
            f'  <text x="{lpx - 6}" y="{gy + 3:.1f}" text-anchor="end" fill="#6F86A6" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="9.5">{pct}%</text>',
        ])
    for d in (0, 30, 60, 90, 120, 150, 180):
        tx = lsx(d)
        lines.append(
            f'  <text x="{tx:.1f}" y="{lpy + lph + 15}" text-anchor="middle" fill="#6F86A6" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="9.5">{d}d</text>'
        )

    for seg_idx, seg in enumerate(SEGMENTS):
        grp = [r for r in ds.records if r.segment == seg]
        km = kaplan_meier([r.observed_days for r in grp], [r.churned for r in grp])
        label, color = SEG_STYLES[seg]

        # Build step curve coordinates
        upper_pts = []
        lower_pts = []
        step_pts = []
        prev_s = 1.0
        prev_lo = 1.0
        prev_hi = 1.0
        for p_idx, pt in enumerate(km.points):
            x = lsx(min(180, pt.time))
            if p_idx > 0:
                step_pts.append(f"{x:.1f},{lsy(prev_s):.1f}")
                upper_pts.append((x, lsy(prev_hi)))
                lower_pts.append((x, lsy(prev_lo)))
            step_pts.append(f"{x:.1f},{lsy(pt.survival):.1f}")
            upper_pts.append((x, lsy(pt.upper_95)))
            lower_pts.append((x, lsy(pt.lower_95)))
            prev_s, prev_lo, prev_hi = pt.survival, pt.lower_95, pt.upper_95

        band_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in (upper_pts + list(reversed(lower_pts))))
        lines.append(f'  <polygon points="{band_poly}" fill="{color}" opacity="0.12"/>')
        lines.append(
            f'  <polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(step_pts)}"/>'
        )
        lx_leg = 40 + (seg_idx % 2) * 212
        ly_leg = 358 + (seg_idx // 2) * 15
        lines.extend([
            f'  <circle cx="{lx_leg + 4}" cy="{ly_leg - 3}" r="3.5" fill="{color}"/>',
            f'  <text x="{lx_leg + 13}" y="{ly_leg}" fill="#B9CBE3" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="9.5">{escape(label)} (D90 {km.d90 * 100:.0f}%)</text>',
        ])

    # Right panel: 180-Day Net Incremental LTV Frontier
    rpx, rpy, rpw, rph = 532, 128, 344, 200
    f_pts = ev.frontier
    all_net = [p.blanket_net_ltv for p in f_pts] + [p.uplift_net_ltv for p in f_pts] + [0.0]
    y_min = min(-10000.0, min(all_net) * 1.15)
    y_max = max(all_net) * 1.12
    rsx = lambda cov: rpx + ((cov - 5.0) / 55.0) * rpw
    rsy = lambda v: rpy + rph - ((v - y_min) / (y_max - y_min)) * rph

    lines.extend([
        '  <rect x="484" y="72" width="412" height="310" rx="8" fill="#10203A" stroke="#1D3251" stroke-width="1"/>',
        '  <text x="500" y="95" fill="#F4F7FB" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="13" font-weight="700">180d Net Incremental LTV vs. Coverage Cap</text>',
        '  <text x="500" y="112" fill="#8FA6C6" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="10.5">$25 offer · 30% hazard reduction · Net of promo cost &amp; discount</text>',
    ])

    for i in range(5):
        v = y_min + (i / 4.0) * (y_max - y_min)
        gy = rsy(v)
        lines.extend([
            f'  <line x1="{rpx}" y1="{gy:.1f}" x2="{rpx + rpw}" y2="{gy:.1f}" stroke="#1D3251" stroke-width="1"/>',
            f'  <text x="{rpx - 6}" y="{gy + 3:.1f}" text-anchor="end" fill="#6F86A6" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="9.5">${round(v / 1000)}k</text>',
        ])
    zero_y = rsy(0.0)
    lines.append(
        f'  <line x1="{rpx}" y1="{zero_y:.1f}" x2="{rpx + rpw}" y2="{zero_y:.1f}" stroke="#8FA6C6" stroke-width="1" stroke-dasharray="3 3"/>'
    )
    for cov in (5, 15, 25, 35, 45, 60):
        tx = rsx(cov)
        lines.append(
            f'  <text x="{tx:.1f}" y="{rpy + rph + 15}" text-anchor="middle" fill="#6F86A6" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="9.5">{cov}%</text>'
        )

    b_line = " ".join(f"{rsx(p.coverage_pct):.1f},{rsy(p.blanket_net_ltv):.1f}" for p in f_pts)
    u_line = " ".join(f"{rsx(p.coverage_pct):.1f},{rsy(p.uplift_net_ltv):.1f}" for p in f_pts)
    lines.append(f'  <polyline fill="none" stroke="#F25F5C" stroke-width="2" points="{b_line}"/>')
    lines.append(f'  <polyline fill="none" stroke="#38D39F" stroke-width="2.6" points="{u_line}"/>')

    pt_25 = next(p for p in f_pts if p.coverage_pct == 25)
    cx_25 = rsx(25)
    lines.extend([
        f'  <line x1="{cx_25:.1f}" y1="{rpy}" x2="{cx_25:.1f}" y2="{rpy + rph}" stroke="#E5B45B" stroke-width="1" stroke-dasharray="3 3"/>',
        f'  <circle cx="{cx_25:.1f}" cy="{rsy(pt_25.uplift_net_ltv):.1f}" r="4.5" fill="#38D39F" stroke="#0B1628" stroke-width="1.5"/>',
        f'  <circle cx="{cx_25:.1f}" cy="{rsy(pt_25.blanket_net_ltv):.1f}" r="4.5" fill="#F25F5C" stroke="#0B1628" stroke-width="1.5"/>',
        f'  <text x="{cx_25 + 6:.1f}" y="{rsy(pt_25.uplift_net_ltv) - 6:.1f}" fill="#38D39F" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="9.5" font-weight="700">+${pt_25.uplift_net_ltv:,.0f} @ 25%</text>',
        '  <circle cx="504" cy="364" r="3.5" fill="#38D39F"/>',
        f'  <text x="513" y="367" fill="#B9CBE3" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="9.5">Dr.D Hazard-Uplift (+${ev.dr_d_uplift.net_incremental_ltv:,.0f})</text>',
        '  <circle cx="710" cy="364" r="3.5" fill="#F25F5C"/>',
        f'  <text x="719" y="367" fill="#B9CBE3" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="9.5">Blanket Top-Risk (+${ev.blanket_risk.net_incremental_ltv:,.0f})</text>',
        '  <text x="24" y="405" fill="#7087A7" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif" font-size="10">player-survival-ltv-lab · Pure Python 3.12 Kaplan-Meier, Cox PH &amp; Uplift LTV Engine (Seed 2203)</text>',
        "</svg>",
    ])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ev.to_dict()


def main() -> None:
    out = Path(__file__).resolve().parents[1] / "assets" / "survival_ltv_analysis.svg"
    summary = generate_survival_svg(out)
    print(f"Generated {out}: C-index={summary['cox_c_index']} uplift_roi={summary['dr_d_uplift']['roi_pct']}%")


if __name__ == "__main__":
    main()
