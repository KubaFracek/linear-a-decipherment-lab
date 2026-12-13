"""Generate publication-grade 4-panel visualization and print exact final audit tables."""

import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = pathlib.Path(r"D:\Dev\BYBLOS\LinearA\experiments\subagent_c_comparanda_audit")
f = json.loads((OUT_DIR / "findings.json").read_text(encoding="utf-8"))

print("=== 1. VOWEL HYPOTHESIS AUDIT ===")
va = f["vowel_hypothesis_audit"]
print("Linear A all types:", va["linear_a_all_types"])
print("Linear A complete 5V series probs:", va["linear_a_complete_5vowel_series_probs"], "AIU=", va["linear_a_complete_series_aiu_share"])
print("Linear B complete 5V series probs:", va["linear_b_common_complete_5vowel_series_probs"], "AIU=", va["linear_b_complete_series_aiu_share"])
print("Chi2 LA complete vs uniform (df=4):", va["chi2_la_complete_vs_uniform_5v_df4"])
print("Chi2 LA vs LB complete series (df=4):", va["chi2_la_vs_lb_complete_series_df4"], "JSD=", va["jsd_la_vs_lb_complete_series"])
print("Top 8 closest vowel inventories by JSD:")
for x in va["closest_vowel_inventories_by_jsd"][:8]:
    print(f"  {x['corpus']:24s} ({x['family']:26s}) JSD={x['vowel_jsd']:.5f} AIU={x['aiu_share']:.3f} vec={x['vowel_vec']}")

print("\n=== 2. TYPOLOGY DISTANCE RANKINGS (Script-Controlled 10-feat) ===")
for r in f["distance_matrices"]["script_artifact_controlled_10feat_vocalized"]["rankings_from_minoan"]:
    print(f"  {r['rank']:2d}. {r['corpus']:24s} ({r['family']:26s}) eucl={r['euclidean_z_dist']:.4f} cos={r['cosine_z_dist']:.4f}")

print("\n=== 3. TYPOLOGY DISTANCE RANKINGS (Full 11-feat) ===")
for r in f["distance_matrices"]["full_11feat_vocalized"]["rankings_from_minoan"][:10]:
    print(f"  {r['rank']:2d}. {r['corpus']:24s} ({r['family']:26s}) eucl={r['euclidean_z_dist']:.4f} cos={r['cosine_z_dist']:.4f}")

print("\n=== 4. CROSS-SCRIPT DISTANCE RANKINGS (4-feat incl. Abjads) ===")
for r in f["distance_matrices"]["cross_script_4feat_with_abjads"]["rankings_from_minoan"][:12]:
    print(f"  {r['rank']:2d}. {r['corpus']:24s} ({r['family']:26s}) eucl={r['euclidean_z_dist']:.4f} cos={r['cosine_z_dist']:.4f}")

print("\n=== 5. SUBSTRATE CHECK MATCHES & FDR Q-VALUES ===")
for r in f["lexical_permutation_audit"]["track1_aegean_cv_linear_a"]:
    if "Mycenaean_LB_Names" in r["target"] or r.get("passes_zero_fp_gate") or r["target"] in ("Anatolian_Combined", "Etruscan", "Ancient_Greek", "Modern_Hebrew"):
        print("  [CV]", r["target"], f"z_mean={r['z_mean_sim']} q_mean={r['q_mean_sim_bh']} exact={r['n_exact_hits']} samples={r['sample_exact_matches']}")
for r in f["lexical_permutation_audit"]["track2_consonant_skeleton_linear_a"]:
    if "Mycenaean_LB_Names" in r["target"] or r.get("passes_zero_fp_gate") or r["target"] in ("Hurrian", "Ugaritic", "Phoenician", "Etruscan", "Anatolian_Combined", "Ancient_Greek"):
        print("  [CONS]", r["target"], f"z_mean={r['z_mean_sim']} q_mean={r['q_mean_sim_bh']} exact={r['n_exact_hits']} z_ex={r['z_exact_rate']} q_ex={r['q_exact_rate_bh']} samples={r['sample_exact_matches']}")

# ---------------------------------------------------------------------------
# 4-Panel Publication Figure
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#444444",
    "figure.facecolor": "white",
})

fig, axes = plt.subplots(2, 2, figsize=(15, 11.5), dpi=180)
fig.suptitle(
    "Linear A (Explore Split) Comparative Typology & Zero-FP Lexical Audit (SEED=20261213, N=500 Nulls)",
    fontsize=13, fontweight="bold", y=0.985,
)

# Panel A: Vowel Inventory Comparison (Testing 3-Vowel /a,i,u/ Hypothesis)
ax = axes[0, 0]
key_corps = [
    ("Minoan (All LA)", f["vocalized_typology_profiles"][0]["vowel_vec"]),
    ("Minoan (Complete 5V)", va["linear_a_complete_5vowel_series_probs"]),
    ("Luwian (TTL)", next(p["vowel_vec"] for p in f["vocalized_typology_profiles"] if p["name"] == "Luwian_TTL")),
    ("Hittite (IE)", next(p["vowel_vec"] for p in f["vocalized_typology_profiles"] if p["name"] == "Hittite_IE")),
    ("Etruscan", next(p["vowel_vec"] for p in f["vocalized_typology_profiles"] if p["name"] == "Etruscan")),
    ("Japanese (Ctrl)", next(p["vowel_vec"] for p in f["vocalized_typology_profiles"] if p["name"] == "Japanese")),
    ("Mod. Hebrew", next(p["vowel_vec"] for p in f["vocalized_typology_profiles"] if p["name"] == "Modern_Hebrew")),
    ("Myc. LB (Complete 5V)", va["linear_b_common_complete_5vowel_series_probs"]),
    ("Ancient Greek", next(p["vowel_vec"] for p in f["vocalized_typology_profiles"] if p["name"] == "Ancient_Greek")),
]
vowels = ["a", "i", "u", "e", "o"]
v_colors = {"a": "#2b5c8f", "i": "#4f8fc0", "u": "#8ecae6", "e": "#f4a261", "o": "#e76f51"}
y_pos = np.arange(len(key_corps))
left = np.zeros(len(key_corps))
for v in vowels:
    vals = np.array([c[1][v] * 100 for c in key_corps])
    ax.barh(y_pos, vals, left=left, color=v_colors[v], edgecolor="white", linewidth=0.5, label=f"/{v}/")
    for idx, val in enumerate(vals):
        if val >= 7.5:
            ax.text(left[idx] + val / 2, y_pos[idx], f"{val:.0f}%", va="center", ha="center", color="white" if v in ("a", "o") else "#111111", fontsize=7.5, fontweight="bold")
    left += vals
ax.set_yticks(y_pos)
ax.set_yticklabels([c[0] for c in key_corps])
ax.invert_yaxis()
ax.set_xlabel("Relative Vowel Frequency (%)")
ax.set_xlim(0, 100)
ax.set_title("A. Vowel Inventory Audit: /a, i, u/ Dominance vs. Mid-Vowels /e, o/")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=5, frameon=False)

# Panel B: Script-Controlled Typology Distance Ranking from Minoan
ax = axes[0, 1]
ranks = f["distance_matrices"]["script_artifact_controlled_10feat_vocalized"]["rankings_from_minoan"]
names_b = [r["corpus"].replace("_", " ") for r in ranks]
dists_b = [r["euclidean_z_dist"] for r in ranks]
cols_b = []
for r in ranks:
    fam = r["family"]
    if "Anatolian" in fam:
        cols_b.append("#d97706")
    elif "Tyrsenian" in fam:
        cols_b.append("#7c3aed")
    elif "Hellenic" in fam:
        cols_b.append("#2563eb")
    elif "Semitic" in fam:
        cols_b.append("#059669")
    elif "NegCtrl" in fam:
        cols_b.append("#64748b")
    else:
        cols_b.append("#94a3b8")
yb = np.arange(len(names_b))
ax.barh(yb, dists_b, color=cols_b, alpha=0.9)
for i, d in enumerate(dists_b):
    ax.text(d + 0.08, i, f"{d:.2f}", va="center", fontsize=8)
ax.set_yticks(yb)
ax.set_yticklabels(names_b)
ax.invert_yaxis()
ax.set_xlabel("Standardized Euclidean Distance (10-Feature Script-Controlled)")
ax.set_xlim(0, max(dists_b) + 1.0)
ax.set_title("B. Script-Controlled Typology Distance from Minoan")
# Mini legend in empty upper-right space
from matplotlib.patches import Patch
ax.legend(
    handles=[
        Patch(color="#d97706", label="Anatolian"),
        Patch(color="#7c3aed", label="Tyrsenian"),
        Patch(color="#2563eb", label="Hellenic"),
        Patch(color="#059669", label="Semitic"),
        Patch(color="#64748b", label="Neg. Controls"),
    ],
    loc="upper right", fontsize=8, frameon=True,
)

# Panel C: Affixation Asymmetry (2-gram EEA vs Syllable EEA)
ax = axes[1, 0]
custom_offsets = {
    "Minoan_LinearA_Explore": (6, 4),
    "Modern_Hebrew": (-65, -2),
    "Hittite_IE": (-55, -11),
    "Anatolian_Combined": (-70, 7),
    "Classical_Armenian": (-10, 8),
    "Mycenaean_LB_Common": (6, -9),
    "Basque": (6, -2),
    "Turkish": (-42, 4),
    "Japanese": (-24, 8),
    "Etruscan": (6, 2),
    "Finnish": (6, 2),
    "Albanian": (6, -6),
    "Georgian": (6, 4),
    "Modern_Greek": (6, -8),
    "Ancient_Greek": (6, 2),
    "Latin": (6, 2),
}
for p in f["vocalized_typology_profiles"]:
    if p["name"] in ("Mycenaean_LB_All", "Hittite_TTL", "Luwian_TTL"):
        continue
    x = p["eea_2gram_matched500"]["eea_mean"]
    y = p["eea_syll_matched500"]["eea_mean"]
    is_la = p["name"] == "Minoan_LinearA_Explore"
    col = "#dc2626" if is_la else ("#d97706" if "Anatolian" in p["family"] else ("#7c3aed" if "Tyrsenian" in p["family"] else ("#2563eb" if "Hellenic" in p["family"] else ("#059669" if "Semitic" in p["family"] else "#475569"))))
    sz = 150 if is_la else 55
    mk = "*" if is_la else "o"
    ax.scatter(x, y, c=col, s=sz, marker=mk, zorder=5 if is_la else 3, edgecolors="black", linewidths=0.6)
    lbl = p["name"].replace("_Explore", "").replace("Minoan_", "").replace("_", " ")
    dx, dy = custom_offsets.get(p["name"], (4, 3))
    ax.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, fontweight="bold" if is_la else "normal")
ax.axhline(0, color="#888888", linestyle="--", linewidth=0.8)
ax.axvline(0, color="#888888", linestyle="--", linewidth=0.8)
ax.set_xlim(-0.28, 0.08)
ax.set_ylim(-0.185, 0.125)
ax.set_xlabel("2-Phoneme Edge Entropy Asymmetry (EEA < 0 = Suffixing)")
ax.set_ylabel("Syllable Edge Entropy Asymmetry (EEA > 0 = Prefixing/Balanced)")
ax.set_title("C. Prefixing vs. Suffixing Asymmetry (Size-Matched N=500)")

# Panel D: Calibrated Zero-FP Lexical Permutation Test Z-Scores (N=500 Nulls)
ax = axes[1, 1]
items_d = []
# Positive controls
for c in f["lexical_permutation_audit"]["calibration_controls"]:
    lbl = c["control_label"]
    if lbl.startswith("POS_CTRL: Mycenaean_IE") or lbl.startswith("POS_CTRL: Ancient_Greek") or lbl.startswith("POS_CTRL_CONS: Mycenaean_LB") or lbl.startswith("POS_CTRL_CONS: Ugaritic"):
        z = max(c["z_mean_sim"], c["z_exact_rate"])
        short = lbl.replace("POS_CTRL_CONS: ", "[POS-C] ").replace("POS_CTRL: ", "[POS-CV] ").replace("_Common", "")
        items_d.append((short, z, "#16a34a"))
# Negative controls
for c in f["lexical_permutation_audit"]["calibration_controls"]:
    lbl = c["control_label"]
    if lbl.startswith("NEG_CTRL: "):
        z = max(c["z_mean_sim"], c["z_exact_rate"])
        short = lbl.replace("NEG_CTRL: Mycenaean_LB_Common vs ", "[NEG-CV] LB vs ")
        items_d.append((short, z, "#64748b"))
# Linear A targets (best of CV and CONS)
cons_map = {r["target"]: r for r in f["lexical_permutation_audit"]["track2_consonant_skeleton_linear_a"]}
cv_map = {r["target"]: r for r in f["lexical_permutation_audit"]["track1_aegean_cv_linear_a"]}
for t in ["Mycenaean_LB_Names (Substrate Check)", "Mycenaean_LB_Common", "Ancient_Greek", "Anatolian_Combined", "Etruscan", "Hurrian", "Ugaritic", "Phoenician", "Modern_Hebrew", "Basque (NegCtrl)", "Finnish (NegCtrl)", "Japanese (NegCtrl)"]:
    zs = []
    if t in cv_map:
        zs.extend([cv_map[t]["z_mean_sim"], cv_map[t]["z_exact_rate"]])
    if t in cons_map:
        zs.extend([cons_map[t]["z_mean_sim"], cons_map[t]["z_exact_rate"]])
    best_z = max(zs)
    col = "#f59e0b" if "Substrate" in t else "#dc2626"
    short = "LA vs " + t.replace(" (Substrate Check)", " (Substr.)").replace(" (NegCtrl)", " (Neg)")
    items_d.append((short, best_z, col))

yd = np.arange(len(items_d))
ax.barh(yd, [x[1] for x in items_d], color=[x[2] for x in items_d], alpha=0.9)
ax.axvline(3.0, color="#111111", linestyle="--", linewidth=1.1, label="Zero-FP Gate (z ≥ 3.0 & q < 0.01)")
ax.set_yticks(yd)
ax.set_yticklabels([x[0] for x in items_d], fontsize=7.5)
ax.invert_yaxis()
ax.set_xlabel("Peak Permutation Z-Score (N=500 Position-Preserving Nulls)")
ax.set_title("D. Calibrated Zero-FP Lexical Overlap Audit")
ax.legend(loc="lower right", fontsize=7.5)

plt.tight_layout(rect=[0.01, 0.02, 0.99, 0.96])
out_png = OUT_DIR / "typology_and_lexical_audit.png"
fig.savefig(out_png, dpi=180)
print(f"\nSaved figure: {out_png}")
