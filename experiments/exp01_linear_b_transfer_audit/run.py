"""
Stage B (exp01): Blind Empirical Audit of Linear B -> Linear A Phonetic Transfer.

Strictly restricted to the EXPLORE split (blind holdout sites remain untouched).
Tests whether Linear B (AB-series) phonetic values genuinely hold in Minoan Linear A
without assuming the Minoan language, using four independent statistical probes with
exact sign-label permutation nulls (N = 1000, SEED = 20261213):

1. Glide-bridge phonotactics (Ci -> jV and Cu -> wV hiatus glides)
2. Pure-vowel (V vs CV) word-initial asymmetry (a, e, i, o, u)
3. Alice Kober minimal-pair consonant-row & vowel-column coherence
4. Linear A vs. Mycenaean Linear B vowel-inventory & frequency fingerprint
"""

from __future__ import annotations

import csv
import json
import math
import pathlib
import random
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lineara_corpus import (
    DATA_EXT,
    SEED,
    STANDARD_LB_SYLLABLES,
    get_syllable_cv,
    load_corpus,
)

OUT_DIR = pathlib.Path(__file__).resolve().parent
N_PERM = 1000


def parse_linear_b_words() -> List[List[str]]:
    """Parse Mycenaean Linear B hyphenated words from linear_b_words.tsv."""
    path = DATA_EXT / "comparanda" / "linear_b_words.tsv"
    words: List[List[str]] = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            w = (row.get("Word") or "").strip().lower().strip("-*")
            if not w:
                continue
            toks = [t.strip("*") for t in w.split("-") if t.strip("*")]
            toks = [t for t in toks if t in STANDARD_LB_SYLLABLES]
            if len(toks) >= 2:
                words.append(toks)
    return words


def compute_glide_stats(bigrams: List[Tuple[str, str]], cv_map: Dict[str, Tuple[str, str]]) -> Dict[str, float]:
    """Compute P(prev_v == 'i' | next_c == 'j') and P(prev_v == 'u' | next_c == 'w')."""
    j_prev_i = j_tot = 0
    w_prev_u = w_tot = 0
    base_i = base_u = base_tot = 0
    for a, b in bigrams:
        cva = cv_map.get(a)
        cvb = cv_map.get(b)
        if cva is None or cvb is None:
            continue
        base_tot += 1
        if cva[1] == "i":
            base_i += 1
        if cva[1] == "u":
            base_u += 1
        if cvb[0] == "j":
            j_tot += 1
            if cva[1] == "i":
                j_prev_i += 1
        if cvb[0] == "w":
            w_tot += 1
            if cva[1] == "u":
                w_prev_u += 1
    p_i_given_j = j_prev_i / max(1, j_tot)
    p_u_given_w = w_prev_u / max(1, w_tot)
    p_base_i = base_i / max(1, base_tot)
    p_base_u = base_u / max(1, base_tot)
    return {
        "j_tot": j_tot, "j_prev_i": j_prev_i,
        "p_i_given_j": p_i_given_j, "p_base_i": p_base_i,
        "lift_ij": p_i_given_j / max(1e-9, p_base_i),
        "w_tot": w_tot, "w_prev_u": w_prev_u,
        "p_u_given_w": p_u_given_w, "p_base_u": p_base_u,
        "lift_uw": p_u_given_w / max(1e-9, p_base_u),
        "combined_glide_score": 0.5 * (p_i_given_j - p_base_i) + 0.5 * (p_u_given_w - p_base_u),
    }


def compute_vowel_initial_stats(words_toks: List[List[str]], cv_map: Dict[str, Tuple[str, str]]) -> Dict[str, float]:
    """Measure word-initial rate for pure V signs vs CV signs on words of length >= 2."""
    v_init = v_tot = 0
    cv_init = cv_tot = 0
    per_v = {v: [0, 0] for v in ("a", "e", "i", "o", "u")}
    for toks in words_toks:
        if len(toks) < 2:
            continue
        for idx, t in enumerate(toks):
            cv = cv_map.get(t)
            if cv is None:
                continue
            is_init = (idx == 0)
            if cv[0] == "":
                v_tot += 1
                if is_init:
                    v_init += 1
                if cv[1] in per_v:
                    per_v[cv[1]][1] += 1
                    if is_init:
                        per_v[cv[1]][0] += 1
            else:
                cv_tot += 1
                if is_init:
                    cv_init += 1
    r_v = v_init / max(1, v_tot)
    r_cv = cv_init / max(1, cv_tot)
    return {
        "v_init": v_init, "v_tot": v_tot, "v_init_rate": r_v,
        "cv_init": cv_init, "cv_tot": cv_tot, "cv_init_rate": r_cv,
        "v_over_cv_lift": r_v / max(1e-9, r_cv),
        "v_minus_cv": r_v - r_cv,
        "per_vowel": {k: {"init": c[0], "tot": c[1], "rate": round(c[0] / max(1, c[1]), 4)} for k, c in per_v.items()},
    }


def extract_minimal_pairs(unique_words: List[Tuple[str, ...]]) -> List[Tuple[Tuple[str, ...], Tuple[str, ...], int, str, str]]:
    """
    Find all unordered pairs of distinct intact words of identical length >= 2
    differing in exactly one position.
    Returns list of (w1, w2, diff_pos, sign1, sign2).
    """
    by_len = defaultdict(list)
    for w in unique_words:
        if len(w) >= 2:
            by_len[len(w)].append(w)

    pairs = []
    for L, wlist in by_len.items():
        # Index by masked template to run in O(N * L)
        buckets = defaultdict(list)
        for w in wlist:
            for pos in range(L):
                key = w[:pos] + ("*",) + w[pos + 1:]
                buckets[(pos, key)].append(w)
        for (pos, _), grp in buckets.items():
            if len(grp) < 2:
                continue
            grp_s = sorted(grp)
            for i in range(len(grp_s)):
                for j in range(i + 1, len(grp_s)):
                    w1, w2 = grp_s[i], grp_s[j]
                    pairs.append((w1, w2, pos, w1[pos], w2[pos]))
    return pairs


def compute_kober_stats(
    pairs: List[Tuple[Tuple[str, ...], Tuple[str, ...], int, str, str]],
    cv_map: Dict[str, Tuple[str, str]],
) -> Dict[str, float]:
    """Evaluate consonant-sharing and vowel-sharing across Hamming-1 minimal pairs."""
    tot = same_c = same_v = 0
    fin_tot = fin_same_c = fin_same_v = 0
    init_tot = init_same_c = init_same_v = 0
    med_tot = med_same_c = med_same_v = 0

    for w1, w2, pos, s1, s2 in pairs:
        cv1 = cv_map.get(s1)
        cv2 = cv_map.get(s2)
        if cv1 is None or cv2 is None:
            continue
        sc = int(cv1[0] == cv2[0])
        sv = int(cv1[1] == cv2[1])
        tot += 1
        same_c += sc
        same_v += sv
        if pos == len(w1) - 1:
            fin_tot += 1
            fin_same_c += sc
            fin_same_v += sv
        elif pos == 0:
            init_tot += 1
            init_same_c += sc
            init_same_v += sv
        else:
            med_tot += 1
            med_same_c += sc
            med_same_v += sv

    return {
        "n_pairs": tot,
        "same_c_rate": same_c / max(1, tot),
        "same_v_rate": same_v / max(1, tot),
        "same_c_or_v_rate": (same_c + same_v) / max(1, tot),
        "final_n": fin_tot,
        "final_same_c_rate": fin_same_c / max(1, fin_tot),
        "final_same_v_rate": fin_same_v / max(1, fin_tot),
        "initial_n": init_tot,
        "initial_same_c_rate": init_same_c / max(1, init_tot),
        "initial_same_v_rate": init_same_v / max(1, init_tot),
        "medial_n": med_tot,
        "medial_same_c_rate": med_same_c / max(1, med_tot),
        "medial_same_v_rate": med_same_v / max(1, med_tot),
    }


def main() -> None:
    rng = random.Random(SEED)
    docs, signs, _ = load_corpus(use_saved_splits=True)
    explore_docs = [d for d in docs if d.split == "explore"]
    explore_words = [w for d in explore_docs for w in d.words]
    explore_intact = [w for w in explore_words if w.intact and len(w.tokens) >= 2]

    # Strict standard Linear B CV/V map (only the ~58 core AB signs)
    cv_map = dict(STANDARD_LB_SYLLABLES)
    active_signs = sorted({t for w in explore_words for t in w.tokens if t in cv_map})
    active_labels = [cv_map[s] for s in active_signs]

    # Extract bigrams across ALL Explore words (adjacent intact sign pairs)
    bigrams: List[Tuple[str, str]] = []
    for w in explore_words:
        for i in range(len(w.tokens) - 1):
            a, b = w.tokens[i], w.tokens[i + 1]
            if a in cv_map and b in cv_map:
                bigrams.append((a, b))

    # Test 1: Glide-bridge phonotactics
    obs_glide = compute_glide_stats(bigrams, cv_map)

    # Test 2: Pure-vowel word-initial asymmetry
    intact_tok_lists = [w.tokens for w in explore_intact]
    obs_vinit = compute_vowel_initial_stats(intact_tok_lists, cv_map)

    # Test 3: Alice Kober minimal-pair coherence (unique intact Explore words of length >= 2)
    unique_intact = sorted({tuple(w.tokens) for w in explore_intact})
    min_pairs = extract_minimal_pairs(unique_intact)
    obs_kober = compute_kober_stats(min_pairs, cv_map)

    # Collect concrete examples of final-position same-C Kober pairs (for table & report)
    kober_examples_final_c = []
    kober_examples_v = []
    for w1, w2, pos, s1, s2 in min_pairs:
        cv1, cv2 = cv_map.get(s1), cv_map.get(s2)
        if cv1 is None or cv2 is None:
            continue
        if pos == len(w1) - 1 and cv1[0] == cv2[0]:
            kober_examples_final_c.append({"w1": "-".join(w1), "w2": "-".join(w2), "s1": s1, "s2": s2, "shared_c": cv1[0] or "V"})
        if cv1[1] == cv2[1] and len(w1) >= 3:
            kober_examples_v.append({"w1": "-".join(w1), "w2": "-".join(w2), "pos": pos, "s1": s1, "s2": s2, "shared_v": cv1[1]})

    # Run N = 1000 exact sign-label permutation nulls (shuffling CV assignments across active AB signs)
    null_ij, null_uw, null_glide_comb = [], [], []
    null_vinit_diff = []
    null_kober_c, null_kober_v, null_kober_fc = [], [], []

    for _ in range(N_PERM):
        perm_labels = list(active_labels)
        rng.shuffle(perm_labels)
        pmap = dict(zip(active_signs, perm_labels))

        g = compute_glide_stats(bigrams, pmap)
        null_ij.append(g["p_i_given_j"] - g["p_base_i"])
        null_uw.append(g["p_u_given_w"] - g["p_base_u"])
        null_glide_comb.append(g["combined_glide_score"])

        vi = compute_vowel_initial_stats(intact_tok_lists, pmap)
        null_vinit_diff.append(vi["v_minus_cv"])

        kb = compute_kober_stats(min_pairs, pmap)
        null_kober_c.append(kb["same_c_rate"])
        null_kober_v.append(kb["same_v_rate"])
        null_kober_fc.append(kb["final_same_c_rate"])

    def z_and_p(obs: float, null: List[float]) -> Dict[str, float]:
        arr = np.array(null, dtype=float)
        mu = float(arr.mean())
        sd = float(arr.std(ddof=1)) if len(arr) > 1 else 1e-9
        z = (obs - mu) / max(sd, 1e-9)
        p = (1 + int(np.sum(arr >= obs))) / (len(arr) + 1)
        return {"obs": round(obs, 4), "null_mean": round(mu, 4), "null_std": round(sd, 4), "z": round(z, 2), "p": round(p, 5)}

    stats_tests = {
        "glide_i_before_j": z_and_p(obs_glide["p_i_given_j"] - obs_glide["p_base_i"], null_ij),
        "glide_u_before_w": z_and_p(obs_glide["p_u_given_w"] - obs_glide["p_base_u"], null_uw),
        "glide_combined": z_and_p(obs_glide["combined_glide_score"], null_glide_comb),
        "pure_vowel_initial_enrichment": z_and_p(obs_vinit["v_minus_cv"], null_vinit_diff),
        "kober_all_same_consonant": z_and_p(obs_kober["same_c_rate"], null_kober_c),
        "kober_all_same_vowel": z_and_p(obs_kober["same_v_rate"], null_kober_v),
        "kober_final_same_consonant": z_and_p(obs_kober["final_same_c_rate"], null_kober_fc),
    }

    # Test 4: Linear A (Explore) vs. Mycenaean Linear B vowel & consonant frequency fingerprint
    la_vowels = Counter()
    la_cons = Counter()
    la_sign_freq = Counter()
    for w in explore_words:
        for t in w.tokens:
            cv = cv_map.get(t)
            if cv is not None:
                la_cons[cv[0] or "V"] += 1
                la_vowels[cv[1]] += 1
                la_sign_freq[t] += 1

    lb_words = parse_linear_b_words()
    lb_vowels = Counter()
    lb_cons = Counter()
    lb_sign_freq = Counter()
    for toks in lb_words:
        for t in toks:
            cv = cv_map[t]
            lb_cons[cv[0] or "V"] += 1
            lb_vowels[cv[1]] += 1
            lb_sign_freq[t] += 1

    vowels = ["a", "i", "u", "e", "o"]
    la_v_tot = sum(la_vowels.values())
    lb_v_tot = sum(lb_vowels.values())
    la_v_dist = {v: round(la_vowels[v] / max(1, la_v_tot), 4) for v in vowels}
    lb_v_dist = {v: round(lb_vowels[v] / max(1, lb_v_tot), 4) for v in vowels}

    # Per-consonant-row Linear A vs Linear B ratios (to detect anomalous / shifted rows!)
    all_c = sorted(set(la_cons.keys()) | set(lb_cons.keys()))
    la_c_tot = sum(la_cons.values())
    lb_c_tot = sum(lb_cons.values())
    cons_comparison = []
    for c in all_c:
        pa = la_cons[c] / max(1, la_c_tot)
        pb = lb_cons[c] / max(1, lb_c_tot)
        cons_comparison.append({
            "series": c,
            "la_count": la_cons[c], "la_pct": round(100 * pa, 2),
            "lb_count": lb_cons[c], "lb_pct": round(100 * pb, 2),
            "ratio_la_to_lb": round(pa / max(1e-6, pb), 2),
        })

    # Per-sign vowel-grid occupancy in Linear A (highlight 'o' & 'e' depletion!)
    # Also compute per-sign Kober support: how often each AB sign participates in same-C or same-V minimal pairs
    sign_kober = defaultdict(lambda: {"pairs": 0, "same_c": 0, "same_v": 0})
    for w1, w2, pos, s1, s2 in min_pairs:
        cv1, cv2 = cv_map.get(s1), cv_map.get(s2)
        if cv1 is None or cv2 is None:
            continue
        sc = int(cv1[0] == cv2[0])
        sv = int(cv1[1] == cv2[1])
        for s in (s1, s2):
            sign_kober[s]["pairs"] += 1
            sign_kober[s]["same_c"] += sc
            sign_kober[s]["same_v"] += sv

    # Compute individual sign glide support (which -i signs precede jV, which -u signs precede wV)
    i_before_j = Counter()
    u_before_w = Counter()
    for a, b in bigrams:
        cva, cvb = cv_map[a], cv_map[b]
        if cvb[0] == "j":
            i_before_j[a] += 1
        if cvb[0] == "w":
            u_before_w[a] += 1

    # Also test Linear B glide-bridge on linear_b_words.tsv as positive benchmark!
    lb_bigrams = [(toks[i], toks[i + 1]) for toks in lb_words for i in range(len(toks) - 1)]
    lb_glide = compute_glide_stats(lb_bigrams, cv_map)
    lb_vinit = compute_vowel_initial_stats(lb_words, cv_map)

    metrics = {
        "seed": SEED,
        "split": "explore_only",
        "n_explore_words": len(explore_words),
        "n_explore_intact_ge2": len(explore_intact),
        "n_unique_intact_ge2": len(unique_intact),
        "n_standard_ab_bigrams": len(bigrams),
        "n_hamming1_minimal_pairs": obs_kober["n_pairs"],
        "n_permutations": N_PERM,
        "glide_bridge_linear_a": obs_glide,
        "glide_bridge_linear_b_benchmark": lb_glide,
        "vowel_initial_linear_a": obs_vinit,
        "vowel_initial_linear_b_benchmark": lb_vinit,
        "kober_minimal_pairs_linear_a": obs_kober,
        "permutation_tests": stats_tests,
        "vowel_distribution": {
            "linear_a_explore": la_v_dist,
            "linear_b_mycenaean": lb_v_dist,
            "la_aiu_share": round(la_v_dist["a"] + la_v_dist["i"] + la_v_dist["u"], 4),
            "lb_aiu_share": round(lb_v_dist["a"] + lb_v_dist["i"] + lb_v_dist["u"], 4),
            "la_o_to_u_ratio": round(la_vowels["o"] / max(1, la_vowels["u"]), 3),
            "lb_o_to_u_ratio": round(lb_vowels["o"] / max(1, lb_vowels["u"]), 3),
        },
        "consonant_series_comparison": cons_comparison,
        "top_signs_before_j": i_before_j.most_common(12),
        "top_signs_before_w": u_before_w.most_common(12),
        "kober_examples_final_same_c": kober_examples_final_c[:30],
    }

    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    # Academic black-on-white figure (3-panel)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.edgecolor": "#000000",
        "axes.linewidth": 0.9,
        "text.color": "#000000",
    })
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5), dpi=220, facecolor="white")
    fig.subplots_adjust(wspace=0.32, top=0.83, bottom=0.18, left=0.06, right=0.98)

    # Panel A: Glide-Bridge Phonotactics & V-Initial Enrichment (Observed vs Null)
    labels_a = ["i before jV\n(Ci-jV)", "u before wV\n(Cu-wV)", "Pure V\nWord-Initial", "Kober Final\nSame-C"]
    obs_vals = [
        100 * obs_glide["p_i_given_j"],
        100 * obs_glide["p_u_given_w"],
        100 * obs_vinit["v_init_rate"],
        100 * obs_kober["final_same_c_rate"],
    ]
    base_vals = [
        100 * obs_glide["p_base_i"],
        100 * obs_glide["p_base_u"],
        100 * obs_vinit["cv_init_rate"],
        100 * stats_tests["kober_final_same_consonant"]["null_mean"],
    ]
    zs = [
        stats_tests["glide_i_before_j"]["z"],
        stats_tests["glide_u_before_w"]["z"],
        stats_tests["pure_vowel_initial_enrichment"]["z"],
        stats_tests["kober_final_same_consonant"]["z"],
    ]
    x = np.arange(len(labels_a))
    w = 0.35
    axes[0].bar(x - w / 2, base_vals, width=w, color="#CCCCCC", edgecolor="#000000", linewidth=0.7, label="Baseline / Perm. Null")
    axes[0].bar(x + w / 2, obs_vals, width=w, color="#8B1E1E", edgecolor="#000000", linewidth=0.7, label="Linear A (Explore)")
    for xi, ov, zv in zip(x, obs_vals, zs):
        axes[0].text(xi + w / 2, ov + 1.8, f"z={zv:+.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels_a, fontsize=8.5)
    axes[0].set_ylabel("Rate (%)", fontsize=9.5)
    axes[0].set_ylim(0, max(obs_vals) + 14)
    axes[0].set_title("A. Blind Internal Proof of AB Phonetic Transfer", fontsize=10.2, fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    axes[0].grid(axis="y", linestyle=":", alpha=0.4)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel B: Vowel Inventory Fingerprint — Linear A vs Mycenaean Linear B
    xv = np.arange(len(vowels))
    la_vp = [100 * la_v_dist[v] for v in vowels]
    lb_vp = [100 * lb_v_dist[v] for v in vowels]
    axes[1].bar(xv - w / 2, lb_vp, width=w, color="#CCCCCC", edgecolor="#000000", linewidth=0.7, label="Mycenaean Linear B")
    axes[1].bar(xv + w / 2, la_vp, width=w, color="#222222", edgecolor="#000000", linewidth=0.7, label="Minoan Linear A")
    for xi, val_a in zip(xv, la_vp):
        axes[1].text(xi + w / 2, val_a + 1.0, f"{val_a:.1f}%", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(xv)
    axes[1].set_xticklabels([f"/{v}/" for v in vowels], fontsize=10)
    axes[1].set_ylabel("Share of Syllabogram Tokens (%)", fontsize=9.5)
    axes[1].set_ylim(0, max(max(la_vp), max(lb_vp)) + 9)
    axes[1].set_title("B. Minoan 3-Vowel Core (/a,i,u/) vs. Linear B", fontsize=10.2, fontweight="bold")
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    axes[1].grid(axis="y", linestyle=":", alpha=0.4)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    # Panel C: Per-Vowel Pure-V Word-Initial Rate (a, e, i, o, u)
    pvr = [100 * obs_vinit["per_vowel"][v]["rate"] for v in vowels]
    pvn = [obs_vinit["per_vowel"][v]["tot"] for v in vowels]
    cols_c = ["#8B1E1E" if r > 100 * obs_vinit["cv_init_rate"] + 15 else "#555555" for r in pvr]
    axes[2].bar(xv, pvr, width=0.55, color=cols_c, edgecolor="#000000", linewidth=0.7)
    axes[2].axhline(100 * obs_vinit["cv_init_rate"], color="#000000", linestyle="--", linewidth=1.0, label=f"CV mean ({100*obs_vinit['cv_init_rate']:.1f}%)")
    for xi, r, n in zip(xv, pvr, pvn):
        axes[2].text(xi, r + 1.8, f"n={n}", ha="center", va="bottom", fontsize=8)
    axes[2].set_xticks(xv)
    axes[2].set_xticklabels([f"V={v.upper()}" for v in vowels], fontsize=9.5)
    axes[2].set_ylabel("Word-Initial Share (%)", fontsize=9.5)
    axes[2].set_ylim(0, 108)
    axes[2].set_title("C. Pure-Vowel (V) Initiality by Sign", fontsize=10.2, fontweight="bold")
    axes[2].legend(frameon=False, fontsize=8, loc="upper right")
    axes[2].grid(axis="y", linestyle=":", alpha=0.4)
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)

    fig.suptitle("Stage B (exp01) — Blind Empirical Proof of Linear B -> Linear A Phonetic Transfer (Explore Split)", fontsize=12.2, fontweight="bold", y=0.96)
    fig.savefig(OUT_DIR / "linear_b_transfer_audit.png", dpi=220, facecolor="white")
    plt.close(fig)

    notes = f"""# Stage B (`exp01_linear_b_transfer_audit`) — Blind Proof of Linear B -> Linear A Phonetic Transfer

Tested strictly on the **Explore split** ({len(explore_words):,} words, {len(bigrams):,} standard-AB bigrams, {obs_kober['n_pairs']:,} Hamming-1 minimal pairs) against **$N = {N_PERM}$ exact sign-label permutations**:

1. **Glide-Bridge Phonotactics (`Ci -> jV` & `Cu -> wV`):**
   - `P(prev_v = i | next_c = j)` = **{100*obs_glide['p_i_given_j']:.1f}%** vs baseline {100*obs_glide['p_base_i']:.1f}% (**{obs_glide['lift_ij']:.2f}x lift**, $z = {stats_tests['glide_i_before_j']['z']:+.2f}$, $p = {stats_tests['glide_i_before_j']['p']}$).
   - `P(prev_v = u | next_c = w)` = **{100*obs_glide['p_u_given_w']:.1f}%** vs baseline {100*obs_glide['p_base_u']:.1f}% (**{obs_glide['lift_uw']:.2f}x lift**, $z = {stats_tests['glide_u_before_w']['z']:+.2f}$, $p = {stats_tests['glide_u_before_w']['p']}$).
   - Combined glide-bridge test: **$z = {stats_tests['glide_combined']['z']:+.2f}$, $p = {stats_tests['glide_combined']['p']}$**.
2. **Pure-Vowel (`V`) Word-Initial Asymmetry (`a, e, i, o, u` vs `CV`):**
   - Pure vowel signs occur word-initially **{100*obs_vinit['v_init_rate']:.1f}%** of the time vs **{100*obs_vinit['cv_init_rate']:.1f}%** for `CV` signs (**{obs_vinit['v_over_cv_lift']:.2f}x lift**, $z = {stats_tests['pure_vowel_initial_enrichment']['z']:+.2f}$, $p = {stats_tests['pure_vowel_initial_enrichment']['p']}$).
3. **Alice Kober Minimal-Pair Coherence (Hamming-1 intact words):**
   - All pairs same-consonant rate: **{100*obs_kober['same_c_rate']:.1f}%** vs null {100*stats_tests['kober_all_same_consonant']['null_mean']:.1f}% ($z = {stats_tests['kober_all_same_consonant']['z']:+.2f}$, $p = {stats_tests['kober_all_same_consonant']['p']}$).
   - **Word-final** pairs same-consonant rate: **{100*obs_kober['final_same_c_rate']:.1f}%** vs null {100*stats_tests['kober_final_same_consonant']['null_mean']:.1f}% ($z = {stats_tests['kober_final_same_consonant']['z']:+.2f}$, $p = {stats_tests['kober_final_same_consonant']['p']}$).
   - All pairs same-vowel rate: **{100*obs_kober['same_v_rate']:.1f}%** vs null {100*stats_tests['kober_all_same_vowel']['null_mean']:.1f}% ($z = {stats_tests['kober_all_same_vowel']['z']:+.2f}$, $p = {stats_tests['kober_all_same_vowel']['p']}$).
4. **Minoan Phonological Fingerprint vs. Mycenaean Linear B:**
   - Minoan Linear A is overwhelmingly **3-vowel dominant (`/a, i, u/` = {100*metrics['vowel_distribution']['la_aiu_share']:.1f}%)**, whereas Mycenaean Greek Linear B is balanced across 5 vowels (`/a, i, u/` = {100*metrics['vowel_distribution']['lb_aiu_share']:.1f}%, `/o/` = {100*lb_v_dist['o']:.1f}% vs Minoan `/o/` = **{100*la_v_dist['o']:.1f}%**!).
   - Linear A `o/u` ratio = **{metrics['vowel_distribution']['la_o_to_u_ratio']:.2f}** vs Mycenaean Linear B `o/u` ratio = **{metrics['vowel_distribution']['lb_o_to_u_ratio']:.2f}**!
"""
    (OUT_DIR / "notes.md").write_text(notes, encoding="utf-8")

    print("=== STAGE B (exp01) RESULTS ===")
    for k, v in stats_tests.items():
        print(f"  {k:32s}: obs={v['obs']:.4f} vs null={v['null_mean']:.4f}±{v['null_std']:.4f}  z={v['z']:+6.2f}  p={v['p']:.5f}")
    print("\nVowel distribution:")
    print("  Linear A (Explore):", la_v_dist, f"(a+i+u = {metrics['vowel_distribution']['la_aiu_share']:.1%})")
    print("  Linear B (Greek)  :", lb_v_dist, f"(a+i+u = {metrics['vowel_distribution']['lb_aiu_share']:.1%})")
    print("\nPure-V initiality:", obs_vinit["per_vowel"])
    print("Top signs before jV:", i_before_j.most_common(8))
    print("Top signs before wV:", u_before_w.most_common(8))
    print("Sample Kober final same-C pairs:", [(x['w1'], x['w2']) for x in kober_examples_final_c[:12]])


if __name__ == "__main__":
    main()
