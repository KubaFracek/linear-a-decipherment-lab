"""
Generate publication-quality visualizations for Specialist Subagent B findings
(strictly from EXPLORE split findings.json).
"""
import json
import pathlib
import numpy as np
import matplotlib.pyplot as plt

OUT_DIR = pathlib.Path(__file__).resolve().parent
F = json.loads((OUT_DIR / "findings.json").read_text(encoding="utf-8"))

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "figure.dpi": 160,
})

# =============================================================================
# FIGURE 1: Libation Automaton + Religious vs Administrative Contrast
# =============================================================================
fig = plt.figure(figsize=(15.5, 5.4))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.05, 1.15], wspace=0.34)

# Panel A: Automaton Transition Matrix
ax1 = fig.add_subplot(gs[0, 0])
auto = F["part1_libation_grammar"]["automaton"]
slots = auto["slots"]
short_labels_from = ["START", "S1\nOpening", "S2\nLoc/Ep", "S3\nTheonym", "S4\nOffering", "S5\nIpinama", "S6\nSirute", "S7\nClosing"]
short_labels_to = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "END"]
from_keys = ["START"] + slots
to_keys = slots + ["END"]

mat_p = np.zeros((len(from_keys), len(to_keys)))
mat_c = np.zeros((len(from_keys), len(to_keys)), dtype=int)
for i, fk in enumerate(from_keys):
    for j, tk in enumerate(to_keys):
        mat_p[i, j] = auto["transition_probs"][fk][tk]
        mat_c[i, j] = auto["transition_counts"][fk].get(tk, 0)

im = ax1.imshow(mat_p, cmap="YlGnBu", vmin=0.0, vmax=0.75, aspect="auto")
ax1.set_xticks(range(len(to_keys)))
ax1.set_xticklabels(short_labels_to, fontsize=8.5)
ax1.set_yticks(range(len(from_keys)))
ax1.set_yticklabels(short_labels_from, fontsize=8)
ax1.set_xlabel("Next Formula Slot")
ax1.set_title("A. Libation Formula Automaton (Explore)\nMonotonicity = 17/19 (89.5%, p = 0.002)")
for i in range(len(from_keys)):
    for j in range(len(to_keys)):
        c = mat_c[i, j]
        p = mat_p[i, j]
        if c > 0:
            txt_col = "white" if p > 0.42 else "#111111"
            ax1.text(j, i, f"{c}\n({p:.2f})", ha="center", va="center", fontsize=7.2, color=txt_col, fontweight="bold")
        else:
            ax1.text(j, i, "·", ha="center", va="center", fontsize=8, color="#aaaaaa")
# Highlight strictly forward upper triangle boundary
for k in range(1, len(slots)):
    ax1.plot([k - 0.5, k - 0.5], [k - 0.5, k + 0.5], color="#cc3311", lw=1.0, alpha=0.6)
    ax1.plot([k - 0.5, k + 0.5], [k + 0.5, k + 0.5], color="#cc3311", lw=1.0, alpha=0.6)

# Panel B: Initial & Final Sign Enrichment (Religious vs Tablets)
ax2 = fig.add_subplot(gs[0, 1])
p2 = F["part2_administrative_contrast"]
init_sig = [r for r in p2["sign_enrichment_initial_top15"] if r["p_value"] < 0.05][:6]
fin_sig = [r for r in p2["sign_enrichment_final_top15"] if r["p_value"] < 0.05][:6]

items = []
for r in init_sig:
    items.append((f"{r['sign']}- (init)", r["log2_odds_ratio"], r["q_value_bh"] < 0.05))
for r in fin_sig:
    items.append((f"-{r['sign']} (fin)", r["log2_odds_ratio"], r["q_value_bh"] < 0.05))
items.sort(key=lambda x: x[1])

labels = [x[0] for x in items]
vals = [x[1] for x in items]
cols = ["#1f77b4" if v > 0 else "#d95f02" for v in vals]
y = np.arange(len(items))
ax2.barh(y, vals, color=cols, alpha=0.88, edgecolor="#222222", linewidth=0.5)
ax2.axvline(0, color="#222222", lw=0.9)
ax2.set_yticks(y)
ax2.set_yticklabels(labels, fontsize=8.5)
ax2.set_xlabel("log₂ Odds Ratio (Religious / Tablet)")
ax2.set_title("B. Genre Boundary Sign Enrichment\n(* = BH FDR q < 0.05; Jaccard = 0.002)")
for yi, (lbl, v, is_fdr) in enumerate(items):
    star = " *" if is_fdr else ""
    ha = "left" if v > 0 else "right"
    off = 0.12 if v > 0 else -0.12
    ax2.text(v + off, yi, f"{v:+.1f}{star}", va="center", ha=ha, fontsize=7.8, fontweight="bold" if is_fdr else "normal")
ax2.set_xlim(-5.3, 4.6)
ax2.grid(axis="x", linestyle="--", alpha=0.35)

# Panel C: Accounting Keyword Positional Grammar
ax3 = fig.add_subplot(gs[0, 2])
kws = p2["keyword_profiles"]
plot_kws = [
    ("a-du", "Header"), ("ka-pa", "Header"),
    ("ku-ni-su", "Header/Item"), ("sa-ra2", "Commodity"), ("ki-ro", "Deficit"),
    ("ma-di", "Line Item"), ("di-na-u", "Line Item"), ("sa-ru", "Line Item"),
    ("da-re", "Line Item"), ("te-tu", "Line Item"), ("ku-*56-nu", "Line Item"),
    ("da-si-*118", "Line Item"),
    ("ku-ro", "Footer Sum"), ("po-to-ku-ro", "Footer Sum"),
]
role_colors = {
    "Header": "#2b83ba",
    "Header/Item": "#66c2a5",
    "Commodity": "#984ea3",
    "Deficit": "#e6ab02",
    "Line Item": "#4daf4a",
    "Footer Sum": "#d7191c",
}
for kw, grp in plot_kws:
    pr = kws.get(kw)
    if not pr or pr["n_tablet_occ"] == 0 or pr["near_num_rate"] is None:
        continue
    x = pr["mean_rel_pos"]
    yv = pr["near_num_rate"]
    sz = 45 + 14 * pr["n_tablet_occ"]
    ax3.scatter(x, yv, s=sz, color=role_colors[grp], alpha=0.88, edgecolor="#111111", linewidth=0.7, zorder=4)
    offsets = {
        "a-du": (-0.01, -0.065, "left"),
        "ka-pa": (0.025, 0.01, "left"),
        "ku-ni-su": (-0.02, -0.065, "center"),
        "sa-ra2": (0.03, -0.03, "left"),
        "ki-ro": (0.035, 0.0, "left"),
        "ma-di": (-0.03, 0.035, "right"),
        "di-na-u": (0.025, -0.01, "left"),
        "sa-ru": (-0.03, 0.03, "right"),
        "da-si-*118": (0.0, 0.045, "center"),
        "da-re": (0.01, 0.045, "center"),
        "te-tu": (-0.025, -0.065, "right"),
        "ku-*56-nu": (0.025, -0.045, "left"),
        "ku-ro": (0.0, -0.095, "center"),
        "po-to-ku-ro": (-0.01, 0.055, "right"),
    }
    dx, dy, ha = offsets.get(kw, (0.015, 0.025, "left"))
    ax3.text(x + dx, yv + dy, f"{kw} (n={pr['n_tablet_occ']})", fontsize=7.6, ha=ha, fontweight="bold" if kw in ("ku-ro", "po-to-ku-ro", "a-du", "ki-ro", "sa-ra2") else "normal")

# Legend for roles
for grp, col in role_colors.items():
    ax3.scatter([], [], s=55, color=col, edgecolor="#111111", label=grp)
ax3.legend(loc="lower left", fontsize=7.4, framealpha=0.92, ncol=2)
ax3.set_xlim(-0.02, 1.08)
ax3.set_ylim(-0.05, 1.13)
ax3.set_xlabel("Mean Relative Position on Tablet (0 = Header, 1 = Footer)")
ax3.set_ylabel("Rate Followed by Aegean Numeral (nearNum)")
ax3.set_title("C. Explore Tablet Positional Grammar\nKU-RO vs A-DU positional p = 0.0010")
ax3.grid(True, linestyle="--", alpha=0.35)

fig.suptitle("Linear A (EXPLORE Split): Libation Formula Automaton & Religious vs Administrative Structural Contrast", fontsize=12.5, fontweight="bold", y=1.01)
fig.savefig(OUT_DIR / "libation_automaton_and_contrast.png", bbox_inches="tight")
plt.close(fig)

# =============================================================================
# FIGURE 2: Unsupervised Morphology & Permutation Null Validation
# =============================================================================
fig2, (bx1, bx2, bx3) = plt.subplots(1, 3, figsize=(16.5, 5.1), gridspec_kw={"wspace": 0.48})
p3 = F["part3_unsupervised_morphology"]

# Panel A: Top 10 Prefixes by Harris Branching Score
p1 = p3["boundary_entropy"]["prefix_1sign"][:10][::-1]
y1 = np.arange(len(p1))
bx1.barh(y1, [r["score_freq_x_entropy"] for r in p1], color="#2c7fb8", alpha=0.88, edgecolor="#111111", lw=0.5)
bx1.set_yticks(y1)
bx1.set_yticklabels([f"{r['affix']}-  (n={r['type_freq']})" for r in p1], fontsize=8.5)
bx1.set_xlabel("Productivity Score (Type Freq × H_right bits)")
bx1.set_title("A. Top Unsupervised Prefixes\n(Explore intact len≥3; Null B p = 0.004)")
for yi, r in enumerate(p1):
    bx1.text(r["score_freq_x_entropy"] + 3, yi, f"H={r['boundary_entropy_bits']:.2f}b", va="center", fontsize=7.6)
bx1.set_xlim(0, 260)
bx1.grid(axis="x", linestyle="--", alpha=0.35)

# Panel B: Top 10 Suffixes by Harris Branching Score
s1 = p3["boundary_entropy"]["suffix_1sign"][:10][::-1]
y2 = np.arange(len(s1))
bx2.barh(y2, [r["score_freq_x_entropy"] for r in s1], color="#2ca25f", alpha=0.88, edgecolor="#111111", lw=0.5)
bx2.set_yticks(y2)
bx2.set_yticklabels([f"-{r['affix']}  (n={r['type_freq']})" for r in s1], fontsize=8.5)
bx2.set_xlabel("Productivity Score (Type Freq × H_left bits)")
bx2.set_title("B. Top Unsupervised Suffixes\n(Explore intact len≥3; Null B p = 0.002)")
for yi, r in enumerate(s1):
    bx2.text(r["score_freq_x_entropy"] + 1.5, yi, f"H={r['boundary_entropy_bits']:.2f}b", va="center", fontsize=7.6)
bx2.set_xlim(0, 128)
bx2.grid(axis="x", linestyle="--", alpha=0.35)

# Panel C: Permutation Null Z-Scores (Null A vs Null B, N=500)
metrics_plot = [
    ("mdl_bits_saved", "MDL Compression\n(306.7 bits)"),
    ("long_stems_len_ge3", "Long-Stem Paradigms\n(len≥3, n=10)"),
    ("total_full_stems", "All Stem Paradigms\n(len≥2, n=120)"),
    ("pref1_top10_score", "Top-10 Prefix\nBoundary Entropy"),
    ("suff1_top10_score", "Top-10 Suffix\nBoundary Entropy"),
]
na = p3["permutation_null_A_unigram_shuffle"]
nb = p3["permutation_null_B_bigram_markov"]
y3 = np.arange(len(metrics_plot))
za = [na[k]["z_score"] for k, _ in metrics_plot]
zb = [nb[k]["z_score"] for k, _ in metrics_plot]
h = 0.36
bx3.barh(y3 + h / 2, za, height=h, color="#7570b3", alpha=0.88, edgecolor="#111", lw=0.5, label="vs Null A (Unigram Shuffle)")
bx3.barh(y3 - h / 2, zb, height=h, color="#e7298a", alpha=0.88, edgecolor="#111", lw=0.5, label="vs Null B (Bigram Markov)")
bx3.axvline(0, color="#111", lw=0.9)
bx3.axvline(1.96, color="#444", lw=0.8, linestyle=":")
bx3.set_yticks(y3)
bx3.set_yticklabels([lbl for _, lbl in metrics_plot], fontsize=8.3)
bx3.set_xlabel("Permutation Z-score (N = 500, SEED = 20261213)")
bx3.set_title("C. Unsupervised Morphology vs Null Models\n(MDL & Boundary Entropy Beat Both Nulls)")
for yi, (k, _) in enumerate(metrics_plot):
    pa = na[k]["emp_p_value"]
    pb = nb[k]["emp_p_value"]
    bx3.text(max(za[yi], 0) + 0.4, yi + h / 2, f"Z={za[yi]:+.1f} (p={pa:.3f})", va="center", fontsize=7.2)
    off_b = 0.4 if zb[yi] >= 0 else -0.4
    ha_b = "left" if zb[yi] >= 0 else "right"
    bx3.text(zb[yi] + off_b, yi - h / 2, f"Z={zb[yi]:+.1f} (p={pb:.3f})", va="center", ha=ha_b, fontsize=7.2)
bx3.set_xlim(-22.0, 44.0)
bx3.legend(loc="upper right", fontsize=7.8, framealpha=0.95)
bx3.grid(axis="x", linestyle="--", alpha=0.35)

fig2.suptitle("Linear A (EXPLORE Split): Unsupervised Affix Boundary Entropy, MDL Segmentation & Paradigm Tests", fontsize=12.5, fontweight="bold", y=1.01)
fig2.savefig(OUT_DIR / "unsupervised_morphology_paradigms.png", bbox_inches="tight")
plt.close(fig2)
print("[DONE] Saved both PNG figures.")
