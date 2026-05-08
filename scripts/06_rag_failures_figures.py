#!/usr/bin/env python3
"""Generate figures for the RAG failure-mode demonstration."""
import os, json, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
WS = Path(os.environ.get("REPO_ROOT", "."))
FIG = WS / "figures"
FIG.mkdir(parents=True, exist_ok=True)
OUT = FIG  # back-compat alias used below for figure outputs
r = json.load(open(WS / "results" / "results_failures.json"))
G = r["gemini-embedding-2"]; O = r["openai/text-embedding-3-large"]

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

GEM_COLOR = "#4285F4"; OAI_COLOR = "#10A37F"

# -------- Figure A: failure-mode summary bar chart --------
fig, axes = plt.subplots(1, 4, figsize=(15, 4))

# Panel 1: negation cosines
ax = axes[0]
metrics = ["pair (pos vs not-pos)", "control"]
gem_vals = [G["F1_negation"]["pair_cos_mean"], G["F1_negation"]["ctrl_cos_mean"]]
oai_vals = [O["F1_negation"]["pair_cos_mean"], O["F1_negation"]["ctrl_cos_mean"]]
x = np.arange(len(metrics))
ax.bar(x - 0.2, gem_vals, 0.4, label="gemini-embedding-2", color=GEM_COLOR)
ax.bar(x + 0.2, oai_vals, 0.4, label="text-embedding-3-large", color=OAI_COLOR)
ax.set_xticks(x); ax.set_xticklabels(metrics, rotation=15, ha="right")
ax.set_ylabel("Mean cosine")
ax.set_title("F1: Negation insensitivity\n(higher pair-cos = worse)")
ax.axhline(0.85, color="red", linestyle="--", linewidth=1, alpha=0.5, label="paraphrase floor")
ax.set_ylim(0, 1)
ax.legend(loc="upper right", fontsize=9)

# Panel 2: numeric confusion bars
ax = axes[1]
metrics = ["near distractor\n(×10/×100)", "far control"]
gem_vals = [G["F2_numeric"]["near_cos_mean"], G["F2_numeric"]["far_cos_mean"]]
oai_vals = [O["F2_numeric"]["near_cos_mean"], O["F2_numeric"]["far_cos_mean"]]
x = np.arange(len(metrics))
ax.bar(x - 0.2, gem_vals, 0.4, color=GEM_COLOR)
ax.bar(x + 0.2, oai_vals, 0.4, color=OAI_COLOR)
ax.set_xticks(x); ax.set_xticklabels(metrics, rotation=15, ha="right")
ax.set_ylabel("Mean cosine")
ax.set_title("F2: Numeric/entity confusion\n(higher near-cos = worse)")
ax.axhline(0.85, color="red", linestyle="--", linewidth=1, alpha=0.5)
ax.set_ylim(0, 1)

# Panel 3: paraphrase margin
ax = axes[2]
metrics = ["true paraphrase", "meaning-flipped"]
gem_vals = [G["F3_paraphrase"]["para_cos_mean"], G["F3_paraphrase"]["changed_cos_mean"]]
oai_vals = [O["F3_paraphrase"]["para_cos_mean"], O["F3_paraphrase"]["changed_cos_mean"]]
x = np.arange(len(metrics))
ax.bar(x - 0.2, gem_vals, 0.4, color=GEM_COLOR)
ax.bar(x + 0.2, oai_vals, 0.4, color=OAI_COLOR)
ax.set_xticks(x); ax.set_xticklabels(metrics, rotation=15, ha="right")
ax.set_ylabel("Mean cosine")
ax.set_title("F3: Paraphrase ≈ meaning-flipped\n(margin near zero = failure)")
ax.set_ylim(0, 1)

# Panel 4: hubness skew
ax = axes[3]
metrics = ["max k-occurrence\n/ expected", "skewness"]
gem_vals = [G["F4_hubness"]["max_to_expected_ratio"], G["F4_hubness"]["k_occurrence_skewness"]]
oai_vals = [O["F4_hubness"]["max_to_expected_ratio"], O["F4_hubness"]["k_occurrence_skewness"]]
x = np.arange(len(metrics))
ax.bar(x - 0.2, gem_vals, 0.4, color=GEM_COLOR)
ax.bar(x + 0.2, oai_vals, 0.4, color=OAI_COLOR)
ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, alpha=0.6, label="uniform expectation")
ax.set_xticks(x); ax.set_xticklabels(metrics, rotation=10, ha="right")
ax.set_ylabel("Ratio / skew")
ax.set_title("F4: Hubness\n(>1 = unbalanced retrieval)")
ax.legend(loc="upper right", fontsize=9)

plt.suptitle("Classical RAG failure modes reproduce on gemini-embedding-2 and text-embedding-3-large",
             fontsize=13, fontweight="bold", y=1.03)
plt.tight_layout()
plt.savefig(OUT / "fig_A_failures_summary.png", dpi=160, bbox_inches="tight")
plt.close()
print("wrote fig_A_failures_summary.png")

# -------- Figure B: forgetting curves (Ebbinghaus) --------
fig, ax = plt.subplots(figsize=(7, 5))
gC = G["F6_forgetting"]["accuracy_curve"]
oC = O["F6_forgetting"]["accuracy_curve"]
gN = [p["N_distractors"] for p in gC]; gA = [p["top1_accuracy"] for p in gC]
oN = [p["N_distractors"] for p in oC]; oA = [p["top1_accuracy"] for p in oC]
ax.plot(gN, gA, "o-", color=GEM_COLOR, lw=2, ms=8, label=f"gemini-embedding-2  (b={G['F6_forgetting']['powerlaw_b']:.3f})")
ax.plot(oN, oA, "s-", color=OAI_COLOR, lw=2, ms=8, label=f"text-embedding-3-large  (b={O['F6_forgetting']['powerlaw_b']:.3f})")
# overlay power-law fit
xx = np.linspace(min(gN), max(gN), 100)
ax.plot(xx, G["F6_forgetting"]["powerlaw_a"] * xx ** -G["F6_forgetting"]["powerlaw_b"],
        "--", color=GEM_COLOR, alpha=0.4)
ax.plot(xx, O["F6_forgetting"]["powerlaw_a"] * xx ** -O["F6_forgetting"]["powerlaw_b"],
        "--", color=OAI_COLOR, alpha=0.4)
ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5, label="human b ≈ 0.5 reference")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Number of semantic-distractor competitors (log scale)")
ax.set_ylabel("Top-1 retrieval accuracy (log scale)")
ax.set_title("F6: Forgetting under corpus growth — power-law decay\n"
             "(b ≈ 0.5 is the human Ebbinghaus exponent)", fontsize=12)
ax.legend(loc="lower left")
ax.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "fig_B_forgetting.png", dpi=160, bbox_inches="tight")
plt.close()
print("wrote fig_B_forgetting.png")

# -------- Figure C: relevant vs irrelevant cosine distributions (threshold collapse) --------
# We re-derive an empirical illustration: histogram of pair-relevant cosine vs. distribution of cross-corpus cosines.
# The numbers are summarized in F5; we synthesize Gaussian approximations from those moments.
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, name, color in [(axes[0], "gemini-embedding-2", GEM_COLOR),
                        (axes[1], "openai/text-embedding-3-large", OAI_COLOR)]:
    s = r[name]["F5_threshold_instability"]
    rel_mu, rel_sd = s["rel_mean"], s["rel_std"]
    ir_mu, ir_sd = s["irrel_mean"], s["irrel_std"]
    xs = np.linspace(min(ir_mu - 4*ir_sd, 0), 1.0, 600)
    rel_pdf = (1/(rel_sd*np.sqrt(2*np.pi))) * np.exp(-(xs-rel_mu)**2/(2*rel_sd**2))
    ir_pdf  = (1/(ir_sd*np.sqrt(2*np.pi)))  * np.exp(-(xs-ir_mu)**2/(2*ir_sd**2))
    ax.plot(xs, rel_pdf, color="green", lw=2, label="relevant pairs (paraphrase)")
    ax.fill_between(xs, 0, rel_pdf, color="green", alpha=0.15)
    ax.plot(xs, ir_pdf, color="red", lw=2, label="irrelevant pairs (cross-corpus)")
    ax.fill_between(xs, 0, ir_pdf, color="red", alpha=0.15)
    ax.axvline(s["best_threshold"], color="k", linestyle="--", alpha=0.6,
               label=f"best threshold = {s['best_threshold']:.2f}")
    # annotate gap & overlap
    gap = rel_mu - ir_mu
    ax.set_title(f"{name}\nrel μ={rel_mu:.3f}, irrel μ={ir_mu:.3f}, gap={gap:.3f}", fontsize=11)
    ax.set_xlabel("Cosine similarity")
    ax.set_ylabel("Density")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_xlim(min(ir_mu - 4*ir_sd, 0.0), 1.0)
plt.suptitle("F5: Threshold instability — Gemini-2's 'irrelevant' cosine baseline is 7× higher than OpenAI's",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(OUT / "fig_C_threshold.png", dpi=160, bbox_inches="tight")
plt.close()
print("wrote fig_C_threshold.png")

# -------- Figure D: cross-modal leak --------
fig, ax = plt.subplots(figsize=(7, 4.5))
fl = G["F8_crossmodal_leak"]
labels = ["Top-1 wrong modality", "Top-10 wrong modality\n(mean share)"]
vals = [fl["top1_modality_leak_rate"], fl["mean_top10_wrong_modality_share"]]
colors = ["#D44638", "#E18A2A"]
ax.barh(labels, vals, color=colors)
for i, v in enumerate(vals):
    ax.text(v + 0.01, i, f"{v*100:.0f}%", va="center", fontsize=11, fontweight="bold")
ax.set_xlim(0, 1.1)
ax.set_xlabel("Failure rate")
ax.set_title("F8: Cross-modal leakage on gemini-embedding-2\n"
             "10 text queries ('a photo of a tench fish', etc.) vs 200 images + 100 audio clips\n"
             "EVERY query landed on audio first; 99% of top-10 results were wrong modality",
             fontsize=11)
plt.tight_layout()
plt.savefig(OUT / "fig_D_crossmodal.png", dpi=160, bbox_inches="tight")
plt.close()
print("wrote fig_D_crossmodal.png")

print("All figures written to", OUT)
