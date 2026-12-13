"""
Stage D (exp03): Calibrated Leave-One-Out Phonetic-Feature Solver for Unread & Disputed
Linear A Signs (*56, *301, *79, *118, *306, *309, *86, *188, *310, *34, *305, *123).

Strictly trained and calibrated on the EXPLORE split ONLY.
Every predictor is evaluated via Leave-One-Out (LOO) cross-validation on known AB signs
against N = 500 label permutations BEFORE generating pre-registered predictions for
blind validation on unseen Minoan sites (KH, ZA, PK, SY, TY, PS, TL) in exp05.
"""

from __future__ import annotations

import json
import math
import pathlib
import random
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lineara_corpus import (
    SEED,
    STANDARD_LB_SYLLABLES,
    get_syllable_cv,
    load_corpus,
)

OUT_DIR = pathlib.Path(__file__).resolve().parent
N_PERM = 500

TARGET_UNREAD_SIGNS = [
    "*56", "*301", "*79", "*118", "*306", "*309",
    "*86", "*188", "*310", "*34", "*305", "*123",
]


def compute_auroc(y_true: List[int], scores: List[float]) -> float:
    pos = [s for y, s in zip(y_true, scores) if y == 1]
    neg = [s for y, s in zip(y_true, scores) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def build_sign_profiles(explore_words) -> Dict[str, Dict[str, Any]]:
    """
    Build rich distributional profiles for every sign occurring in Explore words:
    - Positional counts (init, medial, final, standalone) on intact words
    - Left & right neighbor counts (including BOW / EOW)
    - Vowel-glide neighbors (following jV, following wV, preceding i/u)
    - All attested Explore words containing the sign
    """
    profiles: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
        "total": 0,
        "intact_ge2": 0,
        "init": 0, "medial": 0, "final": 0, "single": 0,
        "left": Counter(), "right": Counter(),
        "words": Counter(),
        "before_w": 0, "before_j": 0, "after_i": 0, "after_u": 0,
        "before_vowel": Counter(), "after_vowel": Counter(),
    })

    for w in explore_words:
        toks = w.tokens
        L = len(toks)
        for i, t in enumerate(toks):
            p = profiles[t]
            p["total"] += 1
            p["words"][w.canonical] += 1
            if w.intact:
                if L == 1:
                    p["single"] += 1
                else:
                    p["intact_ge2"] += 1
                    if i == 0:
                        p["init"] += 1
                    elif i == L - 1:
                        p["final"] += 1
                    else:
                        p["medial"] += 1
            # Context neighbors
            left_tok = "<BOW>" if (i == 0 and w.intact_left) else (toks[i - 1] if i > 0 else "<LAC>")
            right_tok = "<EOW>" if (i == L - 1 and w.intact_right) else (toks[i + 1] if i < L - 1 else "<LAC>")
            if left_tok != "<LAC>":
                p["left"][left_tok] += 1
                lcv = STANDARD_LB_SYLLABLES.get(left_tok)
                if lcv is not None:
                    p["after_vowel"][lcv[1]] += 1
                    if lcv[1] == "i":
                        p["after_i"] += 1
                    if lcv[1] == "u":
                        p["after_u"] += 1
            if right_tok != "<LAC>":
                p["right"][right_tok] += 1
                rcv = STANDARD_LB_SYLLABLES.get(right_tok)
                if rcv is not None:
                    p["before_vowel"][rcv[1]] += 1
                    if rcv[0] == "w":
                        p["before_w"] += 1
                    if rcv[0] == "j":
                        p["before_j"] += 1

    return profiles


def find_all_minimal_pairs_for_sign(unique_intact: List[Tuple[str, ...]]) -> Dict[str, List[Dict[str, Any]]]:
    """
    For every sign S, find all Hamming-1 minimal pairs (w1, w2) of length >= 2
    where S alternates with another sign S2 at position `pos`.
    """
    by_len = defaultdict(list)
    for w in unique_intact:
        if len(w) >= 2:
            by_len[len(w)].append(w)

    pairs_by_sign: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for L, wlist in by_len.items():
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
                    s1, s2 = w1[pos], w2[pos]
                    if s1 == s2:
                        continue
                    slot = "initial" if pos == 0 else ("final" if pos == L - 1 else "medial")
                    pairs_by_sign[s1].append({"w_self": "-".join(w1), "w_other": "-".join(w2), "other": s2, "pos": slot, "len": L})
                    pairs_by_sign[s2].append({"w_self": "-".join(w2), "w_other": "-".join(w1), "other": s1, "pos": slot, "len": L})
    return pairs_by_sign


def build_ppmi_vectors(profiles: Dict[str, Dict[str, Any]], vocab: List[str]) -> Dict[str, Dict[str, float]]:
    """Build PPMI context vectors over (L:tok, R:tok, POS:init/med/fin) for distributional similarity."""
    cooc = defaultdict(Counter)
    ctx_tot = Counter()
    sign_tot = Counter()
    grand = 0.0

    for s in vocab:
        p = profiles[s]
        for lt, c in p["left"].items():
            k = f"L:{lt}"
            cooc[s][k] += c
            ctx_tot[k] += c
            sign_tot[s] += c
            grand += c
        for rt, c in p["right"].items():
            k = f"R:{rt}"
            cooc[s][k] += c
            ctx_tot[k] += c
            sign_tot[s] += c
            grand += c
        # Positional counts (weighted lightly)
        for pname in ("init", "medial", "final"):
            c = p[pname]
            if c > 0:
                k = f"P:{pname}"
                cooc[s][k] += c
                ctx_tot[k] += c
                sign_tot[s] += c
                grand += c

    vecs: Dict[str, Dict[str, float]] = {}
    for s in vocab:
        v = {}
        st = sign_tot[s]
        if st <= 0:
            vecs[s] = v
            continue
        for k, c in cooc[s].items():
            pmi = math.log2((c * grand) / max(1e-9, st * ctx_tot[k]))
            if pmi > 0:
                v[k] = pmi
        # L2 normalize
        norm = math.sqrt(sum(val * val for val in v.values()))
        if norm > 0:
            v = {k: val / norm for k, val in v.items()}
        vecs[s] = v
    return vecs


def cosine(v1: Dict[str, float], v2: Dict[str, float]) -> float:
    if not v1 or not v2:
        return 0.0
    if len(v1) > len(v2):
        v1, v2 = v2, v1
    return sum(val * v2.get(k, 0.0) for k, val in v1.items())


def main() -> None:
    rng = random.Random(SEED)
    docs, signs, _ = load_corpus(use_saved_splits=True)
    explore_docs = [d for d in docs if d.split == "explore"]
    explore_words = [w for d in explore_docs for w in d.words]
    explore_intact = [w for w in explore_words if w.intact and len(w.tokens) >= 2]
    unique_intact = sorted({tuple(w.tokens) for w in explore_intact})

    profiles = build_sign_profiles(explore_words)
    pairs_by_sign = find_all_minimal_pairs_for_sign(unique_intact)

    # Known standard AB signs with sufficient Explore attestations (intact_ge2 >= 6)
    known_ab = sorted([
        s for s in STANDARD_LB_SYLLABLES
        if profiles[s]["intact_ge2"] >= 6
    ])
    all_eval_vocab = sorted(set(known_ab) | set(TARGET_UNREAD_SIGNS))
    ppmi_vecs = build_ppmi_vectors(profiles, all_eval_vocab)

    # ------------------------------------------------------------------
    # CALIBRATION 1: Pure Vowel (V) vs CV Classifier (LOO on known AB)
    # Score = smoothed word-initial rate (init + 0.5) / (intact_ge2 + 2.0)
    # ------------------------------------------------------------------
    y_v = [1 if STANDARD_LB_SYLLABLES[s][0] == "" else 0 for s in known_ab]
    v_scores = [(profiles[s]["init"] + 0.5) / (profiles[s]["intact_ge2"] + 2.0) for s in known_ab]
    obs_v_auroc = compute_auroc(y_v, v_scores)

    null_v_aurocs = []
    for _ in range(N_PERM):
        yp = list(y_v)
        rng.shuffle(yp)
        null_v_aurocs.append(compute_auroc(yp, v_scores))
    arr_va = np.array(null_v_aurocs, float)
    v_auroc_z = (obs_v_auroc - float(arr_va.mean())) / max(float(arr_va.std(ddof=1)), 1e-6)
    v_auroc_p = (1 + int(np.sum(arr_va >= obs_v_auroc))) / (len(arr_va) + 1)

    # Also test specifically Core-3 pure vowels {a, i, u} vs CV!
    y_v3 = [1 if s in ("a", "i", "u") else 0 for s in known_ab]
    obs_v3_auroc = compute_auroc(y_v3, v_scores)
    null_v3_aurocs = []
    for _ in range(N_PERM):
        yp = list(y_v3)
        rng.shuffle(yp)
        null_v3_aurocs.append(compute_auroc(yp, v_scores))
    arr_v3 = np.array(null_v3_aurocs, float)
    v3_auroc_z = (obs_v3_auroc - float(arr_v3.mean())) / max(float(arr_v3.std(ddof=1)), 1e-6)
    v3_auroc_p = (1 + int(np.sum(arr_v3 >= obs_v3_auroc))) / (len(arr_v3) + 1)

    # ------------------------------------------------------------------
    # CALIBRATION 2: Kober Minimal-Pair Consonant-Row & Vowel-Column Voting (LOO)
    # For each known AB sign s that participates in >= 2 minimal pairs with other known AB signs:
    # - Predict consonant row by weighted vote over FINAL minimal pairs (and all pairs)
    # - Predict vowel column by weighted vote over ALL minimal pairs + before_w bonus for 'u'
    # ------------------------------------------------------------------
    def vote_for_sign(sign: str, cv_lookup: Dict[str, Tuple[str, str]], exclude_self: bool = True) -> Dict[str, Any]:
        c_votes = Counter()
        v_votes = Counter()
        fin_c_votes = Counter()
        known_partners = []
        for mp in pairs_by_sign.get(sign, []):
            o = mp["other"]
            if exclude_self and o == sign:
                continue
            ocv = cv_lookup.get(o)
            if ocv is None:
                continue
            # Longer word minimal pairs are much less likely to be accidental!
            w_len = 1.0 if mp["len"] == 2 else (2.5 if mp["len"] == 3 else 4.0)
            c_votes[ocv[0] or "V"] += w_len * (1.5 if mp["pos"] == "final" else 1.0)
            v_votes[ocv[1]] += w_len
            if mp["pos"] == "final":
                fin_c_votes[ocv[0] or "V"] += w_len
            known_partners.append({**mp, "other_c": ocv[0] or "V", "other_v": ocv[1]})

        # Glide-bridge u-before-w evidence (proven in exp01 at z=+2.30, p=0.021)
        bw = profiles[sign]["before_w"]
        if bw > 0:
            v_votes["u"] += 2.0 * bw

        # Top-5 PPMI distributional neighbors among known AB signs
        sims = []
        for ks in known_ab:
            if exclude_self and ks == sign:
                continue
            sc = cosine(ppmi_vecs[sign], ppmi_vecs[ks])
            if sc > 0:
                sims.append((sc, ks))
        sims.sort(reverse=True)
        top_neighbors = [
            {"sign": ks, "cos": round(sc, 3), "c": cv_lookup[ks][0] or "V", "v": cv_lookup[ks][1]}
            for sc, ks in sims[:6]
        ]

        # Also add light PPMI neighbor vote for vowel & consonant if no strong Kober pair exists
        ppmi_v_votes = Counter()
        ppmi_c_votes = Counter()
        for sc, ks in sims[:5]:
            kcv = cv_lookup[ks]
            ppmi_v_votes[kcv[1]] += sc
            ppmi_c_votes[kcv[0] or "V"] += sc

        return {
            "n_known_minimal_pairs": len(known_partners),
            "known_partners": known_partners,
            "c_votes": dict(c_votes.most_common(5)),
            "fin_c_votes": dict(fin_c_votes.most_common(5)),
            "v_votes": dict(v_votes.most_common(5)),
            "ppmi_neighbors": top_neighbors,
            "ppmi_v_top": ppmi_v_votes.most_common(1)[0][0] if ppmi_v_votes else None,
            "ppmi_c_top": ppmi_c_votes.most_common(1)[0][0] if ppmi_c_votes else None,
            "pred_c": c_votes.most_common(1)[0][0] if c_votes else None,
            "pred_c_top3": [k for k, _ in c_votes.most_common(3)],
            "pred_v": v_votes.most_common(1)[0][0] if v_votes else None,
            "pred_v_top2": [k for k, _ in v_votes.most_common(2)],
        }

    def eval_kober_loo(cv_lookup: Dict[str, Tuple[str, str]]) -> Dict[str, float]:
        c_tot = c_top1 = c_top3 = 0
        v_tot = v_top1 = v_top2 = 0
        ppmi_v_tot = ppmi_v_hit = 0
        for s in known_ab:
            true_c = cv_lookup[s][0] or "V"
            true_v = cv_lookup[s][1]
            res = vote_for_sign(s, cv_lookup, exclude_self=True)
            if res["n_known_minimal_pairs"] >= 2:
                c_tot += 1
                if res["pred_c"] == true_c:
                    c_top1 += 1
                if true_c in res["pred_c_top3"]:
                    c_top3 += 1
                v_tot += 1
                if res["pred_v"] == true_v:
                    v_top1 += 1
                if true_v in res["pred_v_top2"]:
                    v_top2 += 1
            if res["ppmi_v_top"] is not None:
                ppmi_v_tot += 1
                if res["ppmi_v_top"] == true_v:
                    ppmi_v_hit += 1
        return {
            "n_eval": c_tot,
            "c_top1": c_top1 / max(1, c_tot),
            "c_top3": c_top3 / max(1, c_tot),
            "v_top1": v_top1 / max(1, v_tot),
            "v_top2": v_top2 / max(1, v_tot),
            "ppmi_v_top1": ppmi_v_hit / max(1, ppmi_v_tot),
        }

    obs_loo = eval_kober_loo(STANDARD_LB_SYLLABLES)

    # Permutation null for LOO Kober predictor (shuffle CV labels across known_ab)
    known_labels = [STANDARD_LB_SYLLABLES[s] for s in known_ab]
    null_c1, null_c3, null_v1, null_pv1 = [], [], [], []
    for _ in range(N_PERM):
        pl = list(known_labels)
        rng.shuffle(pl)
        pmap = dict(STANDARD_LB_SYLLABLES)
        for s, lab in zip(known_ab, pl):
            pmap[s] = lab
        r = eval_kober_loo(pmap)
        null_c1.append(r["c_top1"])
        null_c3.append(r["c_top3"])
        null_v1.append(r["v_top1"])
        null_pv1.append(r["ppmi_v_top1"])

    def zp(obs: float, null: List[float]) -> Dict[str, float]:
        arr = np.array(null, float)
        mu, sd = float(arr.mean()), float(arr.std(ddof=1))
        return {
            "obs": round(obs, 4), "null_mean": round(mu, 4), "null_std": round(sd, 4),
            "z": round((obs - mu) / max(sd, 1e-6), 2),
            "p": round((1 + int(np.sum(arr >= obs))) / (len(arr) + 1), 4),
        }

    calibration = {
        "n_known_ab_calibrated": len(known_ab),
        "n_known_ab_with_ge2_kober_pairs": int(obs_loo["n_eval"]),
        "v_vs_cv_all5_auroc": {
            "obs": round(obs_v_auroc, 4), "null_mean": round(float(arr_va.mean()), 4),
            "z": round(v_auroc_z, 2), "p": round(v_auroc_p, 4),
        },
        "v_vs_cv_core3_aiu_auroc": {
            "obs": round(obs_v3_auroc, 4), "null_mean": round(float(arr_v3.mean()), 4),
            "z": round(v3_auroc_z, 2), "p": round(v3_auroc_p, 4),
        },
        "kober_consonant_top1": zp(obs_loo["c_top1"], null_c1),
        "kober_consonant_top3": zp(obs_loo["c_top3"], null_c3),
        "kober_vowel_top1": zp(obs_loo["v_top1"], null_v1),
        "ppmi_neighbor_vowel_top1": zp(obs_loo["ppmi_v_top1"], null_pv1),
    }

    # ------------------------------------------------------------------
    # APPLY CALIBRATED SOLVER TO TARGET UNREAD / DISPUTED SIGNS (EXPLORE ONLY!)
    # Pre-register exact falsifiable structural & phonetic predictions for exp05!
    # ------------------------------------------------------------------
    # Reference baseline thresholds from known AB calibration
    cv_init_rates = [profiles[s]["init"] / max(1, profiles[s]["intact_ge2"]) for s in known_ab if STANDARD_LB_SYLLABLES[s][0] != ""]
    v3_init_rates = [profiles[s]["init"] / max(1, profiles[s]["intact_ge2"]) for s in ("a", "i", "u")]
    cv_init_median = float(np.median(cv_init_rates))
    v3_init_min = float(min(v3_init_rates))

    unread_dossiers = []
    preregistered_predictions = {}

    for u in TARGET_UNREAD_SIGNS:
        p = profiles[u]
        ig2 = p["intact_ge2"]
        init_rate = p["init"] / max(1, ig2)
        med_rate = p["medial"] / max(1, ig2)
        fin_rate = p["final"] / max(1, ig2)
        v_score = (p["init"] + 0.5) / (ig2 + 2.0)

        # Classify V vs CV strictly from calibrated threshold
        if ig2 < 3:
            shape_call = "INSUFFICIENT_DATA"
        elif init_rate >= v3_init_min:
            shape_call = "V_OR_PREFIX_HEAVY"
        else:
            shape_call = "CV_SYLLABOGRAM"

        votes = vote_for_sign(u, STANDARD_LB_SYLLABLES, exclude_self=True)

        # Specific scholarly hypothesis checks (strictly transparent!)
        scholarly_note = ""
        if u == "*56":
            scholarly_note = "Proposed Linear B 'pa3' / Minoan /pa/ or /ba/ doublet (ku-*56-nu)"
        elif u == "*301":
            scholarly_note = "Iconic Libation Formula sign (a-ta-i-*301-wa-ja / ja-ta-i-*301-u-ja); competes between u-vowel CV (before wa/u) vs o/wo/ju"
        elif u == "*79":
            scholarly_note = "Proposed Linear B 'zu' / Minoan sibilant or affricate + u/i"
        elif u == "*118":
            scholarly_note = "Disputed weight/talent logogram vs syllabogram inside words (a-su-mi-*118)"
        elif u == "*306":
            scholarly_note = "Unread Linear A-only syllabogram (no Linear B descendant)"
        elif u == "*305":
            scholarly_note = "Unread Linear A-only syllabogram / transaction sign"
        elif u == "*34":
            scholarly_note = "Shared AB34 unread in BOTH Linear A and Linear B!"

        dossier = {
            "sign": u,
            "explore_total": p["total"],
            "explore_intact_ge2": ig2,
            "positional_pct": {
                "init": round(100 * init_rate, 1),
                "medial": round(100 * med_rate, 1),
                "final": round(100 * fin_rate, 1),
            },
            "v_score": round(v_score, 3),
            "predicted_shape": shape_call,
            "before_w_count": p["before_w"],
            "before_j_count": p["before_j"],
            "after_i_count": p["after_i"],
            "after_u_count": p["after_u"],
            "top_left_neighbors": p["left"].most_common(6),
            "top_right_neighbors": p["right"].most_common(6),
            "kober_n_pairs": votes["n_known_minimal_pairs"],
            "kober_c_votes": votes["c_votes"],
            "kober_v_votes": votes["v_votes"],
            "pred_consonant_candidates": votes["pred_c_top3"],
            "pred_vowel_candidates": votes["pred_v_top2"],
            "ppmi_top_neighbors": votes["ppmi_neighbors"][:5],
            "kober_examples": [f"{x['w_self']} ~ {x['w_other']} ({x['pos']}, {x['other']})" for x in votes["known_partners"][:8]],
            "top_words_explore": p["words"].most_common(8),
            "scholarly_note": scholarly_note,
        }
        unread_dossiers.append(dossier)

        # Pre-register testable quantitative predictions for blind holdout (exp05)
        preregistered_predictions[u] = {
            "predicted_shape": shape_call,
            "expected_init_rate_lt_0_48": (shape_call == "CV_SYLLABOGRAM"),
            "expected_medial_or_final_dominant": (med_rate + fin_rate >= 0.55) if ig2 >= 3 else None,
            "expected_before_w_enrichment": (p["before_w"] >= 2),
            "explore_before_w_rate": round(p["before_w"] / max(1, p["total"]), 4),
            "pred_vowel_candidates": votes["pred_v_top2"],
            "pred_consonant_candidates": votes["pred_c_top3"],
        }

    payload = {
        "seed": SEED,
        "split": "explore_only",
        "calibration_loo": calibration,
        "reference_thresholds": {
            "cv_median_init_rate": round(cv_init_median, 4),
            "core3_v_min_init_rate": round(v3_init_min, 4),
        },
        "unread_dossiers": unread_dossiers,
        "preregistered_predictions": preregistered_predictions,
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Academic black-on-white 2-panel figure
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.edgecolor": "#000000",
        "axes.linewidth": 0.9,
        "text.color": "#000000",
    })
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=220, facecolor="white")
    fig.subplots_adjust(wspace=0.32, top=0.83, bottom=0.18, left=0.07, right=0.98)

    # Panel A: LOO Calibration Scores vs Permutation Null
    cal_labels = [
        "Core-3 V vs CV\n(AUROC)",
        "All-5 V vs CV\n(AUROC)",
        "Kober Vowel\nTop-1 Acc",
        "Kober Cons.\nTop-3 Acc",
        "PPMI Neighbor\nVowel Top-1",
    ]
    cal_obs = [
        calibration["v_vs_cv_core3_aiu_auroc"]["obs"],
        calibration["v_vs_cv_all5_auroc"]["obs"],
        calibration["kober_vowel_top1"]["obs"],
        calibration["kober_consonant_top3"]["obs"],
        calibration["ppmi_neighbor_vowel_top1"]["obs"],
    ]
    cal_null = [
        calibration["v_vs_cv_core3_aiu_auroc"]["null_mean"],
        calibration["v_vs_cv_all5_auroc"]["null_mean"],
        calibration["kober_vowel_top1"]["null_mean"],
        calibration["kober_consonant_top3"]["null_mean"],
        calibration["ppmi_neighbor_vowel_top1"]["null_mean"],
    ]
    cal_p = [
        calibration["v_vs_cv_core3_aiu_auroc"]["p"],
        calibration["v_vs_cv_all5_auroc"]["p"],
        calibration["kober_vowel_top1"]["p"],
        calibration["kober_consonant_top3"]["p"],
        calibration["ppmi_neighbor_vowel_top1"]["p"],
    ]
    xa = np.arange(len(cal_labels))
    bw = 0.35
    axes[0].bar(xa - bw / 2, cal_null, width=bw, color="#CCCCCC", edgecolor="#000000", linewidth=0.7, label="Perm. Null (N=500)")
    axes[0].bar(xa + bw / 2, cal_obs, width=bw, color="#8B1E1E", edgecolor="#000000", linewidth=0.7, label="Observed LOO")
    for xi, ov, pv in zip(xa, cal_obs, cal_p):
        tag = f"p={pv:.3f}" if pv >= 0.002 else "p<0.002"
        axes[0].text(xi + bw / 2, ov + 0.02, tag, ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axes[0].set_xticks(xa)
    axes[0].set_xticklabels(cal_labels, fontsize=8.3)
    axes[0].set_ylim(0, 1.15)
    axes[0].set_ylabel("Calibrated Score (AUROC / Accuracy)", fontsize=9.2)
    axes[0].set_title("A. LOO Calibration on Known AB Signs (Explore)", fontsize=10.2, fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8.2, loc="upper right")
    axes[0].grid(axis="y", linestyle=":", alpha=0.4)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel B: Positional Signature of Top Unread Signs vs Known Pure Vowels {a,i,u}
    plot_items = []
    for v in ("a", "u", "i"):
        pr = profiles[v]
        plot_items.append((f"V={v.upper()}", 100 * pr["init"] / max(1, pr["intact_ge2"]), "#222222"))
    for d in unread_dossiers:
        if d["explore_intact_ge2"] >= 4:
            plot_items.append((d["sign"], d["positional_pct"]["init"], "#8B1E1E"))
    yb = np.arange(len(plot_items))[::-1]
    axes[1].barh(yb, [x[1] for x in plot_items], color=[x[2] for x in plot_items], edgecolor="#000000", linewidth=0.6)
    axes[1].axvline(100 * cv_init_median, color="#444444", linestyle="--", linewidth=1.0, label=f"CV median ({100*cv_init_median:.1f}%)")
    axes[1].axvline(100 * v3_init_min, color="#000000", linestyle=":", linewidth=1.1, label=f"Core-3 V floor ({100*v3_init_min:.1f}%)")
    axes[1].set_yticks(yb)
    axes[1].set_yticklabels([x[0] for x in plot_items], fontsize=8.8)
    axes[1].set_xlabel("Word-Initial Share in Intact Words (%)", fontsize=9.2)
    axes[1].set_xlim(0, 105)
    axes[1].set_title("B. Unread Sign CV vs. V Classification", fontsize=10.2, fontweight="bold")
    axes[1].legend(frameon=False, fontsize=8.0, loc="lower right")
    axes[1].grid(axis="x", linestyle=":", alpha=0.4)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.suptitle("Stage D (exp03) — Calibrated LOO Phonetic-Feature Solver for Unread Linear A Signs", fontsize=12.0, fontweight="bold", y=0.96)
    fig.savefig(OUT_DIR / "unread_signs_calibration.png", dpi=220, facecolor="white")
    plt.close(fig)

    # Write concise notes.md
    lines = [
        "# Stage D (`exp03_unread_a_series_decipherment`) — Calibrated LOO Phonetic-Feature Solver",
        "",
        "## 1. Honest Leave-One-Out Calibration on Known `AB` Signs (Explore Split Only)",
        f"- **Core-3 Pure Vowel (`a, i, u`) vs. `CV` AUROC:** **{calibration['v_vs_cv_core3_aiu_auroc']['obs']:.3f}** vs null {calibration['v_vs_cv_core3_aiu_auroc']['null_mean']:.3f} ($z = {calibration['v_vs_cv_core3_aiu_auroc']['z']:+.2f}$, $p = {calibration['v_vs_cv_core3_aiu_auroc']['p']}$).",
        f"- **All-5 Pure Vowel (`a, e, i, o, u`) vs. `CV` AUROC:** {calibration['v_vs_cv_all5_auroc']['obs']:.3f} ($p = {calibration['v_vs_cv_all5_auroc']['p']}$).",
        f"- **Kober Minimal-Pair Consonant-Row Top-1 / Top-3:** {100*calibration['kober_consonant_top1']['obs']:.1f}% ($p={calibration['kober_consonant_top1']['p']}$) / {100*calibration['kober_consonant_top3']['obs']:.1f}% ($p={calibration['kober_consonant_top3']['p']}$).",
        f"- **Kober Minimal-Pair Vowel Top-1:** {100*calibration['kober_vowel_top1']['obs']:.1f}% ($p={calibration['kober_vowel_top1']['p']}$).",
        f"- **PPMI Distributional Neighbor Vowel Top-1:** {100*calibration['ppmi_neighbor_vowel_top1']['obs']:.1f}% ($p={calibration['ppmi_neighbor_vowel_top1']['p']}$).",
        "",
        "## 2. Pre-Registered Dossiers for Unread / Disputed Signs (Explore Split)",
    ]
    for d in unread_dossiers:
        lines.append(
            f"- **`{d['sign']}`** (n={d['explore_total']}, intact≥2={d['explore_intact_ge2']}): "
            f"init={d['positional_pct']['init']}%, med={d['positional_pct']['medial']}%, fin={d['positional_pct']['final']}% "
            f"→ **{d['predicted_shape']}**; before_w={d['before_w_count']}; "
            f"Kober V={d['pred_vowel_candidates']}, C={d['pred_consonant_candidates']}; "
            f"pairs={d['kober_examples'][:3]}"
        )
    (OUT_DIR / "notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("=== STAGE D (exp03) CALIBRATION ===")
    print(json.dumps(calibration, indent=2))
    print("\n=== TARGET UNREAD / DISPUTED SIGNS (EXPLORE) ===")
    for d in unread_dossiers:
        print(
            f"  {d['sign']:5s} (n={d['explore_total']:2d}, ig2={d['explore_intact_ge2']:2d}): "
            f"init={d['positional_pct']['init']:5.1f}% med={d['positional_pct']['medial']:5.1f}% fin={d['positional_pct']['final']:5.1f}% "
            f"-> {d['predicted_shape']:17s} | bw={d['before_w_count']} | V={d['pred_vowel_candidates']} C={d['pred_consonant_candidates']} | "
            f"Kober={d['kober_examples'][:2]}"
        )


if __name__ == "__main__":
    main()
