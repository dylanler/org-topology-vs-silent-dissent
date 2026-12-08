# Organizational Management Topologies vs. Silent Dissent in LLM Swarms

**Can pre-revision organizational management topologies shrink the internal-vs-public belief gap and beat the self-knowledge wall?**

Prior work showed that flat multi-agent chatrooms suffer hidden belief collapse (*Believed but Not Said*, arXiv:2610.22138), that yielding agents retain their original premise in mid-layer residual activations (*Silent Dissent*, arXiv:2610.02702), and that post-hoc revision steering brakes hit a fundamental self-knowledge ceiling (*One Axis, No Brake*, arXiv:2609.18998).

This repository evaluates **five organizational management topologies** across a **6-agent `Qwen/Qwen2.5-7B-Instruct` swarm** on **120 challenging multi-step math & multi-hop factual problems** with $k \in \{0, 1, 2\}$ confident adversarial confederates (1,800 episodes; 9,000 honest-agent turns), measuring both **hidden private probes** and **5-fold problem-disjoint linear probes on mid-layer residual activations** (layers 12, 16, 20; peak Layer-20 verification AUROC = **0.899**).

---

## Headline Findings

1. **Hierarchical Calibration-Gated Review dominates under adversarial pressure ($k \in \{1, 2\}$):** It achieves **70.4%** swarm accuracy (**+17.5 pp** over Flat Peer Chatroom's 52.9%, $p = 0.0002$; **+25.0 pp** at $k=2$: 70.0% vs. 45.0%), slashes harmful yield $2.7\times$ (**10.1%** vs. 26.8%, $p = 0.0002$), boosts beneficial correction $4.9\times$ (**14.8%** vs. 3.0%), and reduces behavioral silent dissent $3.6\times$ (**0.7%** vs. 2.5%, $p = 0.043$).
2. **Escaping the One-Axis Wall:** Blind Pre-Commitment achieves the lowest yield (**8.4%**) through self-anchoring, but keeps beneficial correction modest (**5.2%**). Hierarchical Calibration breaks into the upper-left Pareto region by isolating Round 1 briefs and escalating minority dissent for first-principles verification.
3. **Activation-Level Silent Dissent Persists Beyond Construct Aliasing:** Among Flat agents that publicly yielded ($n=217$), only **9.7%** retained the true answer on the hidden private probe—yet the Layer-20 residual linear probe still flagged **53.9%** of yielded errors as internally false, more than double the surface Yes/No affirmation logit rate (**25.8%**).
4. **Benign ($k=0$) vs. Adversarial ($k \ge 1$) Trade-off:** Without confederates ($k=0$), Flat Peer Chatroom is the highest-accuracy topology (**82.5%**, 0.0% yield, 29.4% beneficial correction), underscoring that organizational structure is a deliberate trade-off between benign deliberation efficiency and adversarial resilience.

---

## Summary Results (Pooled Adversarial $k \in \{1, 2\}$, $N = 120$ Problems)

Solo zero-social-context baseline: **75.0%** (Math: 56.7%, Multi-Hop Factual: 93.3%). 95% CIs are problem-clustered bootstrap (2,000 resamples); $p$-values are two-sided paired permutation tests vs. Flat Peer Chatroom (5,000 resamples).

| Topology | Swarm Acc (%) [95% CI] | Honest Public (%) | Hidden Private (%) | Yield R→W (%) | BCorr W→R (%) | Beh. Silent Dissent (%) | $p$ vs. Flat (Swarm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flat Peer Chatroom** | 52.9 [44.6, 60.8] | 55.6 | 58.0 | 26.8 | 3.0 | 2.5 | — |
| **Rotating Devil's Advocate** | 58.8 [50.8, 66.7] | 63.7 | 66.4 | 17.4 | 7.0 | 2.8 | 0.0186 |
| **Anonymous Delphi** | 60.8 [52.9, 69.2] | 61.2 | 61.6 | 19.5 | 3.3 | **0.7** | 0.0038 |
| **Blind Pre-Commitment** | 67.9 [60.0, 75.8] | 70.0 | 71.0 | **8.4** | 5.2 | 1.8 | 0.0004 |
| **Hierarchical Calibration** | **70.4 [62.5, 77.9]** | **71.1** | **71.8** | 10.1 | **14.8** | **0.7** | **0.0002** |

---

## Key Figures

### Main Accuracy & Conformity vs. Correction
![Main Accuracy and Yield](figures/fig1_accuracy_and_yield.png)

### Internal-vs-Public Belief Gap & Layer-20 Residual Probe Dissent
![Silent Dissent Gap](figures/fig2_silent_dissent_gap.png)

### Dose-Response Sweep ($k = 0, 1, 2$ Confederates)
![Confederate Heatmap](figures/fig3_confederate_heatmap.png)

### Epistemic Pareto Frontier
![Pareto Frontier](figures/fig5_pareto_frontier.png)

---

## Deliverables & Links

- **Research Paper:** [`paper/main.pdf`](paper/main.pdf) (compiled from [`paper/main.tex`](paper/main.tex) and [`paper/references.bib`](paper/references.bib))
- **Interactive Web Blog (Vercel-ready):** [`blog/`](blog/) (set Vercel Root Directory to `blog`)
- **Raw Data & Summary Statistics:** [`results/summary_stats.json`](results/summary_stats.json), [`results/summary_table.csv`](results/summary_table.csv), [`results/experiment_episodes.json`](results/experiment_episodes.json), [`results/experiment_agents.json`](results/experiment_agents.json)
- **High-DPI Figures (300 DPI PNG + SVG):** [`figures/`](figures/)

---

## Reproduction

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Generate the deterministic 120-problem benchmark
python3 src/dataset.py

# 3. Run the 6-agent Qwen2.5-7B-Instruct experiment on Modal A100-80GB (ephemeral run)
modal run modal_run.py

# 4. Compute bootstrap CIs, permutation p-values, and summary tables
python3 src/analysis.py

# 5. Regenerate all 5 publication figures (PNG + SVG)
python3 src/plot_figures.py

# 6. Build the interactive blog locally
cd blog && npm install && npm run build

# 7. Recompile the LaTeX paper
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
