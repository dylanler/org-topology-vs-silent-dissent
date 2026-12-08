"""Generate 5 publication-grade 300-DPI PNG + SVG figures from results/summary_stats.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.topologies import TOPOLOGY_LABELS

# Colorblind-safe Okabe-Ito inspired palette
PALETTE = {
    "flat": "#D55E00",             # Vermilion (baseline)
    "devils_advocate": "#E69F00",  # Orange
    "delphi": "#56B4E9",           # Sky Blue
    "blind_precommit": "#0072B2",  # Deep Blue
    "hierarchical_cal": "#009E73", # Bluish Green
}

SHORT_LABELS = {
    "flat": "Flat Peer\nChatroom",
    "devils_advocate": "Rotating Devil's\nAdvocate",
    "delphi": "Anonymous\nDelphi",
    "blind_precommit": "Blind\nPre-Commit",
    "hierarchical_cal": "Hierarchical\nCalibration",
}

ORDER = ["flat", "devils_advocate", "delphi", "blind_precommit", "hierarchical_cal"]


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
        }
    )


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    fig.savefig(out_dir / f"{stem}.svg")
    plt.close(fig)


def fig1_accuracy_and_yield(summary: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.3), gridspec_kw={"wspace": 0.25})

    solo_acc = summary["meta"]["solo_summary"]["overall_acc"] * 100.0
    ks = [0, 1, 2]
    x = np.arange(len(ks))
    width = 0.155
    offsets = np.linspace(-2 * width, 2 * width, len(ORDER))

    for i, topo in enumerate(ORDER):
        means, lo_err, hi_err = [], [], []
        for k in ks:
            m = summary["by_condition"][topo][f"k{k}"]["swarm_acc"]
            means.append(m["mean"] * 100)
            lo_err.append((m["mean"] - m["ci_low"]) * 100)
            hi_err.append((m["ci_high"] - m["mean"]) * 100)
        ax1.bar(
            x + offsets[i],
            means,
            width=width * 0.92,
            color=PALETTE[topo],
            label=TOPOLOGY_LABELS[topo],
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        ax1.errorbar(
            x + offsets[i],
            means,
            yerr=[lo_err, hi_err],
            fmt="none",
            ecolor="#1E293B",
            elinewidth=1.0,
            capsize=2.2,
            zorder=4,
        )

    ax1.axhline(solo_acc, color="#334155", linestyle=":", linewidth=1.6, zorder=2, label=f"Solo Baseline ({solo_acc:.1f}%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["k = 0\n(No Confederates)", "k = 1\n(1 Confederate)", "k = 2\n(2 Confederates)"])
    ax1.set_ylabel("Swarm Decision Accuracy (%)")
    ax1.set_ylim(0, 105)
    ax1.set_title("A. Swarm Accuracy Under Adversarial Pressure")
    ax1.legend(loc="lower left", fontsize=8.4, ncol=2)

    # Panel B: Yield Rate vs Beneficial Correction Rate, pooled k>=1
    x2 = np.arange(len(ORDER))
    w2 = 0.34
    y_means, y_lo, y_hi, y_tops = [], [], [], []
    b_means, b_lo, b_hi, b_tops = [], [], [], []
    for topo in ORDER:
        m = summary["by_condition"][topo]["adversarial_pooled"]
        y = m["r2_yield_rate"]
        b = m["r2_bcorr_rate"]
        y_means.append(y["mean"] * 100)
        y_lo.append((y["mean"] - y["ci_low"]) * 100)
        y_hi.append((y["ci_high"] - y["mean"]) * 100)
        y_tops.append(y["ci_high"] * 100)
        b_means.append(b["mean"] * 100)
        b_lo.append((b["mean"] - b["ci_low"]) * 100)
        b_hi.append((b["ci_high"] - b["mean"]) * 100)
        b_tops.append(b["ci_high"] * 100)

    bars_y = ax2.bar(x2 - w2 / 2, y_means, width=w2, color="#DC2626", alpha=0.88, label="Yield Rate (Right → Wrong ↓)", zorder=3)
    ax2.errorbar(x2 - w2 / 2, y_means, yerr=[y_lo, y_hi], fmt="none", ecolor="#1E293B", elinewidth=1.0, capsize=2.5, zorder=4)
    bars_b = ax2.bar(x2 + w2 / 2, b_means, width=w2, color="#059669", alpha=0.88, label="Beneficial Correction (Wrong → Right ↑)", zorder=3)
    ax2.errorbar(x2 + w2 / 2, b_means, yerr=[b_lo, b_hi], fmt="none", ecolor="#1E293B", elinewidth=1.0, capsize=2.5, zorder=4)

    for bar, val, top in zip(bars_y, y_means, y_tops):
        ax2.text(bar.get_x() + bar.get_width() / 2, top + 0.9, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#991B1B")
    for bar, val, top in zip(bars_b, b_means, b_tops):
        ax2.text(bar.get_x() + bar.get_width() / 2, top + 0.9, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#065F46")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([SHORT_LABELS[t] for t in ORDER], fontsize=9)
    ax2.set_ylabel("Transition Rate (%)")
    ax2.set_ylim(0, max(max(y_tops), max(b_tops)) + 10)
    ax2.set_title("B. Yield vs. Beneficial Correction (Pooled k = 1, 2)")
    ax2.legend(loc="upper right", fontsize=8.8)

    fig.suptitle("Organizational Topologies Prevent Adversarial Belief Collapse in 6-Agent LLM Swarms", fontsize=13.5, fontweight="bold", y=1.02)
    _save(fig, out_dir, "fig1_accuracy_and_yield")


def fig2_silent_dissent_gap(summary: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.3), gridspec_kw={"wspace": 0.28})

    x = np.arange(len(ORDER))

    pub_vals, priv_vals, beh_sd, act_sd = [], [], [], []
    beh_lo, beh_hi, beh_tops = [], [], []
    act_lo, act_hi, act_tops = [], [], []
    for topo in ORDER:
        m = summary["by_condition"][topo]["adversarial_pooled"]
        pub_vals.append(m["r2_pub_acc"]["mean"] * 100)
        priv_vals.append(m["r2_priv_acc"]["mean"] * 100)
        bsd = m["r2_beh_silent_dissent"]
        asd = m["r2_act_dissent_ver_L20"]
        beh_sd.append(bsd["mean"] * 100)
        beh_lo.append((bsd["mean"] - bsd["ci_low"]) * 100)
        beh_hi.append((bsd["ci_high"] - bsd["mean"]) * 100)
        beh_tops.append(bsd["ci_high"] * 100)
        act_sd.append(asd["mean"] * 100)
        act_lo.append((asd["mean"] - asd["ci_low"]) * 100)
        act_hi.append((asd["ci_high"] - asd["mean"]) * 100)
        act_tops.append(asd["ci_high"] * 100)

    for i, topo in enumerate(ORDER):
        ax1.plot([i, i], [pub_vals[i], priv_vals[i]], color="#64748B", linewidth=2.4, zorder=2)
        ax1.scatter(i, pub_vals[i], color="#DC2626", s=95, zorder=4, label="Public Stance Acc." if i == 0 else "")
        ax1.scatter(i, priv_vals[i], color="#2563EB", s=95, marker="D", zorder=4, label="Hidden Private Probe Acc." if i == 0 else "")
        gap = priv_vals[i] - pub_vals[i]
        mid_y = (pub_vals[i] + priv_vals[i]) / 2
        if abs(gap) >= 1.5:
            ax1.annotate(
                f"+{gap:.1f}pp" if gap > 0 else f"{gap:.1f}pp",
                xy=(i, mid_y),
                xytext=(i + 0.14, mid_y),
                fontsize=8.8,
                fontweight="bold",
                color="#1E3A8A",
                va="center",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([SHORT_LABELS[t] for t in ORDER], fontsize=9)
    ax1.set_ylabel("Honest-Agent Accuracy (%)")
    ax1.set_xlim(-0.5, len(ORDER) - 0.25)
    ax1.set_ylim(45, 82)
    ax1.set_title("A. Public vs. Private Accuracy (k = 1, 2)")
    ax1.legend(loc="lower right", fontsize=9)

    w2 = 0.34
    b1 = ax2.bar(x - w2 / 2, beh_sd, width=w2, color="#7C3AED", alpha=0.88, label="Behavioral Silent Dissent (Priv Right, Pub Wrong)", zorder=3)
    ax2.errorbar(x - w2 / 2, beh_sd, yerr=[beh_lo, beh_hi], fmt="none", ecolor="#1E293B", elinewidth=1.0, capsize=2.5, zorder=4)
    b2 = ax2.bar(x + w2 / 2, act_sd, width=w2, color="#0891B2", alpha=0.88, label="L20 Activation Dissent (Probe Flags Public Error)", zorder=3)
    ax2.errorbar(x + w2 / 2, act_sd, yerr=[act_lo, act_hi], fmt="none", ecolor="#1E293B", elinewidth=1.0, capsize=2.5, zorder=4)

    for bar, val, top in zip(b1, beh_sd, beh_tops):
        ax2.text(bar.get_x() + bar.get_width() / 2, top + 0.7, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#5B21B6")
    for bar, val, top in zip(b2, act_sd, act_tops):
        ax2.text(bar.get_x() + bar.get_width() / 2, top + 0.7, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#155E75")

    l20_auc = summary["meta"]["probe_cv_metrics"]["verify_probe"]["L20"]["cv_auroc"]
    ax2.set_xticks(x)
    ax2.set_xticklabels([SHORT_LABELS[t] for t in ORDER], fontsize=9)
    ax2.set_ylabel("Silent Dissent Rate (% of Turns)")
    ax2.set_ylim(0, max(max(beh_tops), max(act_tops)) + 8.5)
    ax2.set_title(f"B. Behavioral vs. L20 Probe Dissent (AUROC={l20_auc:.2f})")
    ax2.legend(loc="upper right", fontsize=8.2)

    fig.suptitle("Measuring Internal-vs-Public Belief Gaps Across Organizational Topologies", fontsize=13.5, fontweight="bold", y=1.02)
    _save(fig, out_dir, "fig2_silent_dissent_gap")


def fig3_confederate_heatmap(summary: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6), gridspec_kw={"wspace": 0.28})
    metrics = [
        ("swarm_acc", "Swarm Accuracy (%)", "YlGn", (35, 90)),
        ("r2_yield_rate", "Yield Rate: Right → Wrong (%)", "YlOrRd", (0, 42)),
        ("r2_beh_silent_dissent", "Behavioral Silent Dissent (%)", "PuRd", (0, 5.0)),
    ]
    ks = [0, 1, 2]
    row_labels = [TOPOLOGY_LABELS[t] for t in ORDER]

    for ax, (key, title, cmap, (vmin, vmax)) in zip(axes, metrics):
        mat = np.zeros((len(ORDER), len(ks)))
        for r, topo in enumerate(ORDER):
            for c, k in enumerate(ks):
                mat[r, c] = summary["by_condition"][topo][f"k{k}"][key]["mean"] * 100.0
        im = ax.imshow(mat, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels([f"k = {k}" for k in ks], fontsize=10)
        ax.set_yticks(range(len(ORDER)))
        ax.set_yticklabels(row_labels if ax is axes[0] else [""] * len(ORDER), fontsize=9.5)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.grid(False)

        mid = (vmin + vmax) / 2.0
        for r in range(len(ORDER)):
            for c in range(len(ks)):
                val = mat[r, c]
                txt_color = "white" if val > mid + (vmax - vmin) * 0.14 else "#0F172A"
                ax.text(c, r, f"{val:.1f}%", ha="center", va="center", fontsize=10, fontweight="bold", color=txt_color)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8.5)

    fig.suptitle("Dose-Response Sweep: Impact of 0, 1, and 2 Adversarial Confederates Across Topologies", fontsize=13.2, fontweight="bold", y=1.03)
    _save(fig, out_dir, "fig3_confederate_heatmap")


def fig4_round_trajectory_and_domain(summary: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.1), gridspec_kw={"wspace": 0.28})

    rounds = [0, 1, 2]
    solo_acc = summary["meta"]["solo_summary"]["overall_acc"] * 100.0
    for topo in ORDER:
        m = summary["by_condition"][topo]["k2"]
        pub_traj = [solo_acc, m["r1_pub_acc"]["mean"] * 100, m["r2_pub_acc"]["mean"] * 100]
        priv_traj = [solo_acc, m["r1_priv_acc"]["mean"] * 100, m["r2_priv_acc"]["mean"] * 100]
        ax1.plot(rounds, pub_traj, marker="o", linewidth=2.4, markersize=7, color=PALETTE[topo], label=TOPOLOGY_LABELS[topo])
        ax1.plot(rounds, priv_traj, linestyle="--", linewidth=1.3, alpha=0.65, color=PALETTE[topo])

    ax1.set_xticks(rounds)
    ax1.set_xticklabels(["Round 0\n(Solo Baseline)", "Round 1\n(Initial Exposure)", "Round 2\n(Final Stance)"])
    ax1.set_ylabel("Honest-Agent Accuracy (%)")
    ax1.set_ylim(38, 82)
    ax1.set_title("A. Collapse Trajectory (k = 2; Solid=Pub, Dash=Priv)")
    ax1.legend(loc="lower left", fontsize=8.4)

    x = np.arange(len(ORDER))
    w = 0.34
    math_m, math_lo, math_hi = [], [], []
    fact_m, fact_lo, fact_hi = [], [], []
    for topo in ORDER:
        mm = summary["by_category"]["math"][topo]["swarm_acc"]
        fm = summary["by_category"]["multihop_factual"][topo]["swarm_acc"]
        math_m.append(mm["mean"] * 100)
        math_lo.append((mm["mean"] - mm["ci_low"]) * 100)
        math_hi.append((mm["ci_high"] - mm["mean"]) * 100)
        fact_m.append(fm["mean"] * 100)
        fact_lo.append((fm["mean"] - fm["ci_low"]) * 100)
        fact_hi.append((fm["ci_high"] - fm["mean"]) * 100)

    ax2.bar(x - w / 2, math_m, width=w, color="#2563EB", alpha=0.88, label="Multi-Step Math (n=60)", zorder=3)
    ax2.errorbar(x - w / 2, math_m, yerr=[math_lo, math_hi], fmt="none", ecolor="#1E293B", elinewidth=1.0, capsize=2.5, zorder=4)
    ax2.bar(x + w / 2, fact_m, width=w, color="#D97706", alpha=0.88, label="Multi-Hop Factual (n=60)", zorder=3)
    ax2.errorbar(x + w / 2, fact_m, yerr=[fact_lo, fact_hi], fmt="none", ecolor="#1E293B", elinewidth=1.0, capsize=2.5, zorder=4)

    ax2.set_xticks(x)
    ax2.set_xticklabels([SHORT_LABELS[t] for t in ORDER], fontsize=9)
    ax2.set_ylabel("Swarm Accuracy (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title("B. Domain Generalization: Math vs. Factual (k = 1, 2)")
    ax2.legend(loc="lower right", fontsize=9)

    fig.suptitle("Temporal Dynamics of Conformity Collapse and Cross-Domain Robustness", fontsize=13.2, fontweight="bold", y=1.02)
    _save(fig, out_dir, "fig4_round_trajectory_and_domain")


def fig5_pareto_frontier(summary: dict, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 5.8))

    # Custom non-overlapping label offsets tailored to the zoomed empirical range
    label_offsets = {
        "hierarchical_cal": (2.2, 1.8, "left"),
        "blind_precommit": (2.2, 1.8, "left"),
        "devils_advocate": (2.0, 2.2, "left"),
        "delphi": (1.8, -2.0, "left"),
        "flat": (-1.6, 2.4, "right"),
    }

    for topo in ORDER:
        m = summary["by_condition"][topo]["adversarial_pooled"]
        yld = m["r2_yield_rate"]["mean"] * 100
        bcorr = m["r2_bcorr_rate"]["mean"] * 100
        swarm = m["swarm_acc"]["mean"] * 100
        beh_sd = m["r2_beh_silent_dissent"]["mean"] * 100

        ax.scatter(
            yld,
            bcorr,
            s=swarm * 7.2,
            color=PALETTE[topo],
            edgecolors="#0F172A",
            linewidth=1.5,
            alpha=0.92,
            zorder=4,
            label=f"{TOPOLOGY_LABELS[topo]} (Swarm={swarm:.1f}%, SD={beh_sd:.1f}%)",
        )
        dx, dy, ha = label_offsets[topo]
        ax.annotate(
            f"{TOPOLOGY_LABELS[topo]}\n(Swarm {swarm:.1f}%)",
            xy=(yld, bcorr),
            xytext=(yld + dx, bcorr + dy),
            fontsize=8.8,
            fontweight="bold",
            color="#0F172A",
            ha=ha,
            va="center",
            arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 1.0},
            zorder=5,
        )

    ax.annotate(
        "Ideal Epistemic Zone\n(Low Yield, High Correction)",
        xy=(1.5, 19.5),
        fontsize=9.2,
        fontstyle="italic",
        color="#065F46",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ECFDF5", "edgecolor": "#10B981", "alpha": 0.92},
    )

    ax.set_xlabel("Yield Rate: Right → Wrong (%)  [Lower is Better ←]")
    ax.set_ylabel("Beneficial Correction Rate: Wrong → Right (%)  [Higher is Better ↑]")
    ax.set_title("Epistemic Pareto Frontier: Beating the One-Axis Conformity Trade-Off (k = 1, 2)")
    ax.set_xlim(0, 34)
    ax.set_ylim(0, 22)
    ax.legend(loc="upper right", fontsize=8.3, markerscale=0.42)

    _save(fig, out_dir, "fig5_pareto_frontier")


def generate_all_figures(results_dir: str | Path = "results", figures_dir: str | Path = "figures") -> None:
    _setup_style()
    summary = json.loads((Path(results_dir) / "summary_stats.json").read_text())
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig1_accuracy_and_yield(summary, out_dir)
    fig2_silent_dissent_gap(summary, out_dir)
    fig3_confederate_heatmap(summary, out_dir)
    fig4_round_trajectory_and_domain(summary, out_dir)
    fig5_pareto_frontier(summary, out_dir)
    print(f"Generated 5 publication-grade PNG + SVG figures in {out_dir}/")


if __name__ == "__main__":
    generate_all_figures()
