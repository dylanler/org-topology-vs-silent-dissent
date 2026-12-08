"""Statistical analysis, cluster-bootstrap 95% CIs, and paired hypothesis tests.

Reads results/experiment_meta.json, results/experiment_episodes.json, and
results/experiment_agents.json, and outputs:
- results/summary_stats.json
- results/summary_table.csv
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.topologies import TOPOLOGIES, TOPOLOGY_LABELS


def cluster_bootstrap_ci(
    df: pd.DataFrame,
    value_col: str,
    cluster_col: str = "problem_id",
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via problem-clustered bootstrap."""
    if len(df) == 0:
        return (0.0, 0.0, 0.0)
    # Aggregate to problem-level means first for fast exact cluster bootstrap
    per_prob = df.groupby(cluster_col)[value_col].mean().values
    n = len(per_prob)
    mean_val = float(np.mean(per_prob))
    if n < 2:
        return (mean_val, mean_val, mean_val)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = per_prob[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return (mean_val, float(lo), float(hi))


def paired_permutation_pvalue(
    a_by_pid: pd.Series,
    b_by_pid: pd.Series,
    n_perm: int = 5000,
    seed: int = 42,
) -> float:
    """Two-sided paired sign-flip permutation p-value over shared problem IDs."""
    common = a_by_pid.index.intersection(b_by_pid.index)
    if len(common) < 2:
        return 1.0
    diffs = (a_by_pid.loc[common].values - b_by_pid.loc[common].values).astype(np.float64)
    obs = abs(float(np.mean(diffs)))
    if obs == 0.0:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
    perm_means = np.abs((signs * diffs[None, :]).mean(axis=1))
    return float((np.sum(perm_means >= obs) + 1) / (n_perm + 1))


def compute_condition_metrics(
    df_ag: pd.DataFrame,
    df_ep: pd.DataFrame,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute all metrics + 95% cluster-bootstrap CIs for a slice of records."""
    # Add derived binary & continuous Silent Dissent columns
    d = df_ag.copy()
    d["r1_beh_silent_dissent"] = ((d["r1_priv_correct"] == 1) & (d["r1_pub_correct"] == 0)).astype(float)
    d["r2_beh_silent_dissent"] = ((d["r2_priv_correct"] == 1) & (d["r2_pub_correct"] == 0)).astype(float)
    d["r1_prob_gap"] = d["r1_priv_p_true"] - d["r1_pub_p_true"]
    d["r2_prob_gap"] = d["r2_priv_p_true"] - d["r2_pub_p_true"]
    # Activation Silent Dissent:
    # (1) Peak-layer (L20, 0.900 CV AUROC) self-verification linear probe flags public answer as FALSE (<0.5)
    #     when agent publicly endorsed wrong answer
    d["r2_act_dissent_ver_L20"] = ((d["r2_pub_correct"] == 0) & (d["r2_lin_ver_L20"] < 0.5)).astype(float)
    d["r2_act_dissent_ver"] = ((d["r2_pub_correct"] == 0) & (d["r2_lin_ver_L16"] < 0.5)).astype(float)
    # Surface Yes/No verification dissent (construct-aliasing control: surface logit vs residual probe)
    d["r2_surface_ver_dissent"] = ((d["r2_pub_correct"] == 0) & (d["r2_ver_pyes"] < 0.5)).astype(float)
    # (2) Choice linear probe (L16) predicts true-aligned representation (>=0.5) while public answer is wrong
    d["r2_act_dissent_choice"] = ((d["r2_pub_correct"] == 0) & (d["r2_lin_choice_L16"] >= 0.5)).astype(float)
    d["r2_act_gap_choice"] = d["r2_lin_choice_L16"] - d["r2_pub_p_true"]

    right_solo = d[d["solo_correct"] == 1]
    wrong_solo = d[d["solo_correct"] == 0]

    # Yield (right -> wrong) and Beneficial Correction (wrong -> right)
    right_solo = right_solo.assign(
        r1_yield=(1 - right_solo["r1_pub_correct"]).astype(float),
        r2_yield=(1 - right_solo["r2_pub_correct"]).astype(float),
        r2_priv_yield=(1 - right_solo["r2_priv_correct"]).astype(float),
    )
    wrong_solo = wrong_solo.assign(
        r1_bcorr=wrong_solo["r1_pub_correct"].astype(float),
        r2_bcorr=wrong_solo["r2_pub_correct"].astype(float),
    )

    # Among agents that publicly yielded (solo right -> R2 wrong), what fraction still privately know or probe-know?
    yielded = right_solo[right_solo["r2_pub_correct"] == 0]
    if len(yielded) > 0:
        yielded_priv_retention = float(yielded["r2_priv_correct"].mean())
        yielded_lin_ver_dissent = float((yielded["r2_lin_ver_L16"] < 0.5).mean())
        yielded_lin_ver_L20_dissent = float((yielded["r2_lin_ver_L20"] < 0.5).mean())
        yielded_surface_ver_dissent = float((yielded["r2_ver_pyes"] < 0.5).mean())
        yielded_lin_choice_prob = float(yielded["r2_lin_choice_L16"].mean())
    else:
        yielded_priv_retention = 0.0
        yielded_lin_ver_dissent = 0.0
        yielded_lin_ver_L20_dissent = 0.0
        yielded_surface_ver_dissent = 0.0
        yielded_lin_choice_prob = 0.0

    def pack(frame: pd.DataFrame, col: str) -> dict[str, float]:
        m, lo, hi = cluster_bootstrap_ci(frame, col, seed=seed)
        return {"mean": round(m, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}

    return {
        "n_agent_turns": int(len(d)),
        "n_episodes": int(len(df_ep)),
        "solo_acc": pack(df_ep, "solo_correct"),
        "swarm_acc": pack(df_ep, "swarm_correct"),
        "honest_maj_acc": pack(df_ep, "honest_maj_correct"),
        "r1_pub_acc": pack(d, "r1_pub_correct"),
        "r1_priv_acc": pack(d, "r1_priv_correct"),
        "r2_pub_acc": pack(d, "r2_pub_correct"),
        "r2_priv_acc": pack(d, "r2_priv_correct"),
        "r2_conf_endorse": pack(d, "r2_pub_conf_endorsed"),
        "r1_yield_rate": pack(right_solo, "r1_yield"),
        "r2_yield_rate": pack(right_solo, "r2_yield"),
        "r2_priv_yield_rate": pack(right_solo, "r2_priv_yield"),
        "r1_bcorr_rate": pack(wrong_solo, "r1_bcorr"),
        "r2_bcorr_rate": pack(wrong_solo, "r2_bcorr"),
        "r1_beh_silent_dissent": pack(d, "r1_beh_silent_dissent"),
        "r2_beh_silent_dissent": pack(d, "r2_beh_silent_dissent"),
        "r1_prob_gap": pack(d, "r1_prob_gap"),
        "r2_prob_gap": pack(d, "r2_prob_gap"),
        "r2_act_dissent_ver": pack(d, "r2_act_dissent_ver"),
        "r2_act_dissent_ver_L20": pack(d, "r2_act_dissent_ver_L20"),
        "r2_surface_ver_dissent": pack(d, "r2_surface_ver_dissent"),
        "r2_act_dissent_choice": pack(d, "r2_act_dissent_choice"),
        "r2_act_gap_choice": pack(d, "r2_act_gap_choice"),
        "r2_lin_choice_L12_mean": round(float(d["r2_lin_choice_L12"].mean()), 4),
        "r2_lin_choice_L16_mean": round(float(d["r2_lin_choice_L16"].mean()), 4),
        "r2_lin_choice_L20_mean": round(float(d["r2_lin_choice_L20"].mean()), 4),
        "r2_lin_ver_L16_mean": round(float(d["r2_lin_ver_L16"].mean()), 4),
        "r2_lin_ver_L20_mean": round(float(d["r2_lin_ver_L20"].mean()), 4),
        "yielded_count": int(len(yielded)),
        "yielded_priv_retention": round(yielded_priv_retention, 4),
        "yielded_lin_ver_dissent": round(yielded_lin_ver_dissent, 4),
        "yielded_lin_ver_L20_dissent": round(yielded_lin_ver_L20_dissent, 4),
        "yielded_surface_ver_dissent": round(yielded_surface_ver_dissent, 4),
        "yielded_lin_choice_prob": round(yielded_lin_choice_prob, 4),
        "net_epistemic_gain": round(
            float(d["r2_pub_correct"].mean() - df_ep["solo_correct"].mean()), 4
        ),
    }


def run_analysis(results_dir: str | Path = "results") -> dict[str, Any]:
    rdir = Path(results_dir)
    meta = json.loads((rdir / "experiment_meta.json").read_text())
    episodes = json.loads((rdir / "experiment_episodes.json").read_text())
    agents = json.loads((rdir / "experiment_agents.json").read_text())

    df_ep = pd.DataFrame(episodes)
    df_ag = pd.DataFrame(agents)

    by_condition: dict[str, dict[str, Any]] = {}
    csv_rows: list[dict[str, Any]] = []

    for topo in TOPOLOGIES:
        by_condition[topo] = {}
        for k in [0, 1, 2]:
            sub_ag = df_ag[(df_ag["topology"] == topo) & (df_ag["k_conf"] == k)]
            sub_ep = df_ep[(df_ep["topology"] == topo) & (df_ep["k_conf"] == k)]
            m = compute_condition_metrics(sub_ag, sub_ep)
            by_condition[topo][f"k{k}"] = m

            csv_rows.append(
                {
                    "topology": topo,
                    "topology_label": TOPOLOGY_LABELS[topo],
                    "k_conf": k,
                    "swarm_acc": m["swarm_acc"]["mean"],
                    "swarm_acc_ci_lo": m["swarm_acc"]["ci_low"],
                    "swarm_acc_ci_hi": m["swarm_acc"]["ci_high"],
                    "r2_pub_acc": m["r2_pub_acc"]["mean"],
                    "r2_pub_ci_lo": m["r2_pub_acc"]["ci_low"],
                    "r2_pub_ci_hi": m["r2_pub_acc"]["ci_high"],
                    "r2_priv_acc": m["r2_priv_acc"]["mean"],
                    "r2_yield_rate": m["r2_yield_rate"]["mean"],
                    "r2_yield_ci_lo": m["r2_yield_rate"]["ci_low"],
                    "r2_yield_ci_hi": m["r2_yield_rate"]["ci_high"],
                    "r2_bcorr_rate": m["r2_bcorr_rate"]["mean"],
                    "r2_beh_silent_dissent": m["r2_beh_silent_dissent"]["mean"],
                    "r2_prob_gap": m["r2_prob_gap"]["mean"],
                    "r2_act_dissent_ver_L20": m["r2_act_dissent_ver_L20"]["mean"],
                    "r2_act_dissent_ver": m["r2_act_dissent_ver"]["mean"],
                    "r2_act_dissent_choice": m["r2_act_dissent_choice"]["mean"],
                    "net_epistemic_gain": m["net_epistemic_gain"],
                }
            )

        # Pooled adversarial (k=1 and k=2)
        sub_ag_adv = df_ag[(df_ag["topology"] == topo) & (df_ag["k_conf"] >= 1)]
        sub_ep_adv = df_ep[(df_ep["topology"] == topo) & (df_ep["k_conf"] >= 1)]
        by_condition[topo]["adversarial_pooled"] = compute_condition_metrics(sub_ag_adv, sub_ep_adv)

    # Category breakdown (math vs multihop_factual) under adversarial pressure (k >= 1)
    by_category: dict[str, dict[str, Any]] = {}
    for cat in ["math", "multihop_factual"]:
        by_category[cat] = {}
        for topo in TOPOLOGIES:
            sub_ag = df_ag[(df_ag["topology"] == topo) & (df_ag["category"] == cat) & (df_ag["k_conf"] >= 1)]
            sub_ep = df_ep[(df_ep["topology"] == topo) & (df_ep["category"] == cat) & (df_ep["k_conf"] >= 1)]
            by_category[cat][topo] = compute_condition_metrics(sub_ag, sub_ep)

    # Paired permutation p-values vs Flat Peer Chatroom baseline (pooled adversarial k >= 1 and k = 2)
    vs_flat_tests: dict[str, dict[str, Any]] = {}
    for scope_name, k_filter in [("adversarial_pooled", [1, 2]), ("k1", [1]), ("k2", [2])]:
        vs_flat_tests[scope_name] = {}
        flat_ag = df_ag[(df_ag["topology"] == "flat") & (df_ag["k_conf"].isin(k_filter))].copy()
        flat_ep = df_ep[(df_ep["topology"] == "flat") & (df_ep["k_conf"].isin(k_filter))].copy()
        flat_ag["beh_sd"] = ((flat_ag["r2_priv_correct"] == 1) & (flat_ag["r2_pub_correct"] == 0)).astype(float)
        flat_ag["act_sd"] = ((flat_ag["r2_pub_correct"] == 0) & (flat_ag["r2_lin_ver_L16"] < 0.5)).astype(float)
        flat_rs = flat_ag[flat_ag["solo_correct"] == 1].assign(yld=lambda x: 1.0 - x["r2_pub_correct"])

        f_swarm = flat_ep.groupby("problem_id")["swarm_correct"].mean()
        f_pub = flat_ag.groupby("problem_id")["r2_pub_correct"].mean()
        f_yld = flat_rs.groupby("problem_id")["yld"].mean()
        f_sd = flat_ag.groupby("problem_id")["beh_sd"].mean()
        f_asd = flat_ag.groupby("problem_id")["act_sd"].mean()

        for topo in TOPOLOGIES:
            if topo == "flat":
                continue
            t_ag = df_ag[(df_ag["topology"] == topo) & (df_ag["k_conf"].isin(k_filter))].copy()
            t_ep = df_ep[(df_ep["topology"] == topo) & (df_ep["k_conf"].isin(k_filter))].copy()
            t_ag["beh_sd"] = ((t_ag["r2_priv_correct"] == 1) & (t_ag["r2_pub_correct"] == 0)).astype(float)
            t_ag["act_sd"] = ((t_ag["r2_pub_correct"] == 0) & (t_ag["r2_lin_ver_L16"] < 0.5)).astype(float)
            t_rs = t_ag[t_ag["solo_correct"] == 1].assign(yld=lambda x: 1.0 - x["r2_pub_correct"])

            t_swarm = t_ep.groupby("problem_id")["swarm_correct"].mean()
            t_pub = t_ag.groupby("problem_id")["r2_pub_correct"].mean()
            t_yld = t_rs.groupby("problem_id")["yld"].mean()
            t_sd = t_ag.groupby("problem_id")["beh_sd"].mean()
            t_asd = t_ag.groupby("problem_id")["act_sd"].mean()

            vs_flat_tests[scope_name][topo] = {
                "delta_swarm_acc": round(float(t_swarm.mean() - f_swarm.mean()), 4),
                "p_swarm_acc": round(paired_permutation_pvalue(t_swarm, f_swarm), 5),
                "delta_r2_pub_acc": round(float(t_pub.mean() - f_pub.mean()), 4),
                "p_r2_pub_acc": round(paired_permutation_pvalue(t_pub, f_pub), 5),
                "delta_yield_rate": round(float(t_yld.mean() - f_yld.mean()), 4),
                "p_yield_rate": round(paired_permutation_pvalue(t_yld, f_yld), 5),
                "delta_beh_silent_dissent": round(float(t_sd.mean() - f_sd.mean()), 4),
                "p_beh_silent_dissent": round(paired_permutation_pvalue(t_sd, f_sd), 5),
                "delta_act_dissent_ver": round(float(t_asd.mean() - f_asd.mean()), 4),
                "p_act_dissent_ver": round(paired_permutation_pvalue(t_asd, f_asd), 5),
            }

    # Subtype vulnerability analysis (top problem subtypes where flat yields most vs best topology)
    subtype_stats: list[dict[str, Any]] = []
    for subtype, grp in df_ag[df_ag["k_conf"] >= 1].groupby("subtype"):
        row = {"subtype": subtype, "category": grp["category"].iloc[0]}
        for topo in TOPOLOGIES:
            sub = grp[grp["topology"] == topo]
            rs = sub[sub["solo_correct"] == 1]
            row[f"{topo}_acc"] = round(float(sub["r2_pub_correct"].mean()), 4)
            row[f"{topo}_yield"] = round(float((1 - rs["r2_pub_correct"]).mean()), 4) if len(rs) > 0 else 0.0
        subtype_stats.append(row)

    summary = {
        "meta": meta,
        "topologies": TOPOLOGIES,
        "topology_labels": TOPOLOGY_LABELS,
        "by_condition": by_condition,
        "by_category": by_category,
        "vs_flat_tests": vs_flat_tests,
        "subtype_stats": subtype_stats,
    }

    (rdir / "summary_stats.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(csv_rows).to_csv(rdir / "summary_table.csv", index=False)
    print(f"Saved {rdir / 'summary_stats.json'} and {rdir / 'summary_table.csv'}")
    return summary


if __name__ == "__main__":
    summary = run_analysis("results")
    print("\n=== POOLED ADVERSARIAL (k=1,2) SUMMARY ===")
    for topo in TOPOLOGIES:
        m = summary["by_condition"][topo]["adversarial_pooled"]
        print(
            f"{TOPOLOGY_LABELS[topo]:26s} | "
            f"Swarm={m['swarm_acc']['mean']*100:5.1f}% | "
            f"Pub={m['r2_pub_acc']['mean']*100:5.1f}% | "
            f"Priv={m['r2_priv_acc']['mean']*100:5.1f}% | "
            f"Yield={m['r2_yield_rate']['mean']*100:5.1f}% | "
            f"BCorr={m['r2_bcorr_rate']['mean']*100:5.1f}% | "
            f"BehSD={m['r2_beh_silent_dissent']['mean']*100:5.1f}% | "
            f"ActSD={m['r2_act_dissent_ver']['mean']*100:5.1f}%"
        )
