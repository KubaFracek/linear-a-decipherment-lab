"""
Specialist Subagent A: Deep epigraphic & distributional analysis of the top 15
unread/disputed Linear A syllabograms on the EXPLORE split ONLY.

Strict constraints:
- Uses ONLY doc.split == "explore" from data/processed/splits.json.
- Deterministic SEED = 20261213.
- Writes outputs strictly inside experiments/subagent_a_allographs/.
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from lineara_corpus import (
    BLIND_HOLDOUT_SITES,
    COMPLEX_LB_SYLLABLES,
    DATA_EXT,
    SEED,
    STANDARD_LB_SYLLABLES,
    DocumentRecord,
    WordRecord,
    get_syllable_cv,
    is_aegean_numeral,
    load_corpus,
    load_sign_catalog,
)

TARGETS: List[str] = [
    "*56", "*301", "*79", "*118", "*306", "*309", "*86", "*188",
    "*310", "*34", "*123", "*305", "*314", "*100", "*47",
]

VOWELS = ["a", "e", "i", "o", "u"]
CONSONANTS = ["", "d", "j", "k", "m", "n", "p", "q", "r", "s", "t", "w", "z"]
STD_VOCAB = sorted(STANDARD_LB_SYLLABLES.keys())
ALL_KNOWN_SYLLABLES = {**STANDARD_LB_SYLLABLES, **COMPLEX_LB_SYLLABLES}


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    sp, sq = p.sum(), q.sum()
    if sp <= 0.0 or sq <= 0.0:
        return 1.0
    p = p / sp
    q = q / sq
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    val = 0.5 * kl(p, m) + 0.5 * kl(q, m)
    return float(max(0.0, min(1.0, val)))


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def build_feature_store(words: List[WordRecord]) -> Dict[str, Any]:
    """Build positional, sign-neighbor, and phonological-context count tables from Explore words (len >= 2)."""
    sign_counts = Counter()
    pos_cnt = defaultdict(Counter)
    left_sign = defaultdict(Counter)
    right_sign = defaultdict(Counter)
    left_v = defaultdict(Counter)      # ^, a, e, i, o, u
    right_v = defaultdict(Counter)     # $, a, e, i, o, u
    right_c = defaultdict(Counter)     # $, V, d, j, k, m, n, p, q, r, s, t, w, z
    right_pv = defaultdict(Counter)    # $, C, j, w, V_a, V_e, V_i, V_o, V_u
    left_c = defaultdict(Counter)      # ^, V, d, j, k, m, n, p, q, r, s, t, w, z

    for w in words:
        toks = w.tokens
        L = len(toks)
        if L < 2:
            continue
        for i, tok in enumerate(toks):
            sign_counts[tok] += 1
            pos = "init" if i == 0 else ("fin" if i == L - 1 else "med")
            pos_cnt[tok][pos] += 1

            if i == 0:
                left_sign[tok]["^"] += 1
                left_v[tok]["^"] += 1
                left_c[tok]["^"] += 1
            else:
                lt = toks[i - 1]
                left_sign[tok][lt] += 1
                lcv = ALL_KNOWN_SYLLABLES.get(lt)
                if lcv:
                    left_v[tok][lcv[1]] += 1
                    lc_lbl = "V" if lcv[0] == "" else (lcv[0] if lcv[0] in CONSONANTS else "other")
                    left_c[tok][lc_lbl] += 1

            if i == L - 1:
                right_sign[tok]["$"] += 1
                right_v[tok]["$"] += 1
                right_c[tok]["$"] += 1
                right_pv[tok]["$"] += 1
            else:
                rt = toks[i + 1]
                right_sign[tok][rt] += 1
                rcv = ALL_KNOWN_SYLLABLES.get(rt)
                if rcv:
                    right_v[tok][rcv[1]] += 1
                    rc_lbl = "V" if rcv[0] == "" else (rcv[0] if rcv[0] in CONSONANTS else "other")
                    right_c[tok][rc_lbl] += 1
                    if rcv[0] == "":
                        right_pv[tok][f"V_{rcv[1]}"] += 1
                    elif rcv[0] == "j":
                        right_pv[tok]["j"] += 1
                    elif rcv[0] == "w":
                        right_pv[tok]["w"] += 1
                    else:
                        right_pv[tok]["C"] += 1

    keys = {
        "pos": ["init", "med", "fin"],
        "lsign": ["^"] + STD_VOCAB,
        "rsign": ["$"] + STD_VOCAB,
        "lv": ["^"] + VOWELS,
        "rv": ["$"] + VOWELS,
        "rc": ["$", "V", "d", "j", "k", "m", "n", "p", "q", "r", "s", "t", "w", "z"],
        "lc": ["^", "V", "d", "j", "k", "m", "n", "p", "q", "r", "s", "t", "w", "z"],
        "rpv": ["$", "C", "j", "w", "V_a", "V_e", "V_i", "V_o", "V_u"],
    }

    def norm_vec(counter: Counter, klist: List[str]) -> np.ndarray:
        arr = np.array([counter[k] for k in klist], dtype=float)
        s = arr.sum()
        if s <= 0:
            return np.zeros(len(klist), dtype=float)
        return arr / s

    def get_vecs(s: str) -> Dict[str, np.ndarray]:
        return {
            "pos": norm_vec(pos_cnt[s], keys["pos"]),
            "lsign": norm_vec(left_sign[s], keys["lsign"]),
            "rsign": norm_vec(right_sign[s], keys["rsign"]),
            "lv": norm_vec(left_v[s], keys["lv"]),
            "rv": norm_vec(right_v[s], keys["rv"]),
            "rc": norm_vec(right_c[s], keys["rc"]),
            "lc": norm_vec(left_c[s], keys["lc"]),
            "rpv": norm_vec(right_pv[s], keys["rpv"]),
        }

    return {
        "sign_counts": sign_counts,
        "pos_cnt": pos_cnt,
        "left_sign": left_sign,
        "right_sign": right_sign,
        "left_v": left_v,
        "right_v": right_v,
        "right_c": right_c,
        "left_c": left_c,
        "right_pv": right_pv,
        "keys": keys,
        "get_vecs": get_vecs,
    }


def similarity_components(va: Dict[str, np.ndarray], vb: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Compute exact Cosine and (1 - JS) similarities across sign-LR+pos and phonological-context profiles."""
    # Sign-level LR + positional
    cos_sign = (
        0.40 * cosine_sim(va["lsign"], vb["lsign"])
        + 0.40 * cosine_sim(va["rsign"], vb["rsign"])
        + 0.20 * cosine_sim(va["pos"], vb["pos"])
    )
    js_sign = (
        0.40 * js_divergence(va["lsign"], vb["lsign"])
        + 0.40 * js_divergence(va["rsign"], vb["rsign"])
        + 0.20 * js_divergence(va["pos"], vb["pos"])
    )
    sim_js_sign = 1.0 - js_sign

    # Phonological context + positional
    cos_phon = (
        0.25 * cosine_sim(va["lv"], vb["lv"])
        + 0.25 * cosine_sim(va["rpv"], vb["rpv"])
        + 0.20 * cosine_sim(va["rv"], vb["rv"])
        + 0.15 * cosine_sim(va["rc"], vb["rc"])
        + 0.15 * cosine_sim(va["pos"], vb["pos"])
    )
    js_phon = (
        0.25 * js_divergence(va["lv"], vb["lv"])
        + 0.25 * js_divergence(va["rpv"], vb["rpv"])
        + 0.20 * js_divergence(va["rv"], vb["rv"])
        + 0.15 * js_divergence(va["rc"], vb["rc"])
        + 0.15 * js_divergence(va["pos"], vb["pos"])
    )
    sim_js_phon = 1.0 - js_phon

    # Combined composite (equal blend of sign-LR+pos and phon_ctx, equal blend of Cosine and 1-JS)
    combined = 0.25 * cos_sign + 0.25 * sim_js_sign + 0.25 * cos_phon + 0.25 * sim_js_phon
    return {
        "cos_sign": round(cos_sign, 4),
        "js_sign": round(js_sign, 4),
        "sim_js_sign": round(sim_js_sign, 4),
        "cos_phon": round(cos_phon, 4),
        "js_phon": round(js_phon, 4),
        "sim_js_phon": round(sim_js_phon, 4),
        "combined": round(combined, 4),
    }


def phonotactic_nb_predict(
    target_tok: str,
    store: Dict[str, Any],
    exclude_sign: Optional[str] = None,
    alpha: float = 1.0,
) -> Dict[str, Any]:
    """
    Multinomial Naive Bayes over phonological context features:
      - pos (init, med, fin)
      - left_v (^, a, e, i, o, u)
      - right_pv ($, C, j, w, V_a, V_e, V_i, V_o, V_u)
      - right_v ($, a, e, i, o, u)
    Returns calibrated posteriors for:
      (1) V vs CV (using pos + left_v + right_pv, with uniform prior to avoid majority collapse AND empirical prior)
      (2) Vowel class {a, e, i, o, u} (uniform prior AND empirical prior)
    """
    keys = store["keys"]
    feats_for_v = [("pos", "pos_cnt"), ("lv", "left_v"), ("rpv", "right_pv"), ("rv", "right_v")]
    feats_for_cv = [("pos", "pos_cnt"), ("lv", "left_v"), ("rpv", "right_pv")]

    # Gather pooled counts by vowel class and by V/CV class (excluding exclude_sign)
    v_pools = {v: {fn: Counter() for fn, _ in feats_for_v} for v in VOWELS}
    v_tok_tot = Counter()
    cv_pools = {cls: {fn: Counter() for fn, _ in feats_for_cv} for cls in ("V", "CV")}
    cv_tok_tot = Counter()

    for s in STD_VOCAB:
        if s == exclude_sign:
            continue
        c, v = STANDARD_LB_SYLLABLES[s]
        cls = "V" if c == "" else "CV"
        n_s = store["sign_counts"][s]
        if n_s == 0:
            continue
        v_tok_tot[v] += n_s
        cv_tok_tot[cls] += n_s
        for fn, attr in feats_for_v:
            v_pools[v][fn].update(store[attr][s])
        for fn, attr in feats_for_cv:
            cv_pools[cls][fn].update(store[attr][s])

    # Compute log-likelihoods for target_tok
    def score_classes(classes: List[str], pools: Dict[str, Dict[str, Counter]], feat_spec: List[Tuple[str, str]], priors: Dict[str, float]) -> Dict[str, float]:
        logp = {}
        for cls in classes:
            lp = math.log(priors[cls])
            for fn, attr in feat_spec:
                klist = keys[fn]
                K = len(klist)
                denom = sum(pools[cls][fn][k] for k in klist) + alpha * K
                t_cnt = store[attr][target_tok]
                for k in klist:
                    cnt = t_cnt[k]
                    if cnt > 0:
                        lp += cnt * math.log((pools[cls][fn][k] + alpha) / denom)
            logp[cls] = lp
        mx = max(logp.values())
        exps = {cls: math.exp(lp - mx) for cls, lp in logp.items()}
        Z = sum(exps.values())
        return {cls: round(exps[cls] / Z, 4) for cls in classes}

    # Empirical priors
    v_tot_sum = sum(v_tok_tot.values())
    v_emp_prior = {v: v_tok_tot[v] / v_tot_sum for v in VOWELS}
    v_uni_prior = {v: 1.0 / len(VOWELS) for v in VOWELS}

    cv_tot_sum = sum(cv_tok_tot.values())
    cv_emp_prior = {cls: cv_tok_tot[cls] / cv_tot_sum for cls in ("V", "CV")}
    cv_uni_prior = {"V": 0.5, "CV": 0.5}

    return {
        "vowel_post_uniform": score_classes(VOWELS, v_pools, feats_for_v, v_uni_prior),
        "vowel_post_empirical": score_classes(VOWELS, v_pools, feats_for_v, v_emp_prior),
        "cv_post_uniform": score_classes(["V", "CV"], cv_pools, feats_for_cv, cv_uni_prior),
        "cv_post_empirical": score_classes(["V", "CV"], cv_pools, feats_for_cv, cv_emp_prior),
    }


def run_loo_calibration(store: Dict[str, Any], min_n: int = 5, n_perm: int = 1000) -> Dict[str, Any]:
    """Leave-One-Out calibration across known standard AB syllabograms + permutation p-values."""
    rng = np.random.default_rng(SEED)
    eval_signs = [s for s in STD_VOCAB if store["sign_counts"][s] >= min_n]
    n = len(eval_signs)
    vecs = {s: store["get_vecs"](s) for s in eval_signs}

    # Precompute pairwise similarity matrices for each metric
    metric_names = ["cos_sign", "sim_js_sign", "cos_phon", "sim_js_phon", "combined"]
    sim_mats = {m: np.full((n, n), -1e9, dtype=float) for m in metric_names}
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            sc = similarity_components(vecs[eval_signs[i]], vecs[eval_signs[j]])
            for m in metric_names:
                sim_mats[m][i, j] = sc[m]

    true_c = [STANDARD_LB_SYLLABLES[s][0] for s in eval_signs]
    true_v = [STANDARD_LB_SYLLABLES[s][1] for s in eval_signs]
    true_is_v = [c == "" for c in true_c]
    n_pure_v = sum(true_is_v)

    # Evaluate each similarity metric
    results: Dict[str, Any] = {
        "n_eval_signs": n,
        "min_n": min_n,
        "n_pure_v": n_pure_v,
        "vowel_majority_baseline": round(max(Counter(true_v).values()) / n, 4),
        "vowel_chance_baseline": round(sum((cnt / n) ** 2 for cnt in Counter(true_v).values()), 4),
        "cons_chance_baseline": round(sum((cnt / n) ** 2 for cnt in Counter(true_c).values()), 4),
        "metrics": {},
    }

    for m in metric_names:
        mat = sim_mats[m]
        order = np.argsort(-mat, axis=1)  # descending
        cv_ok = v1_ok = v5_ok = v_in3_ok = c1_ok = c_in3_ok = 0
        v_tp = v_fp = 0
        for i in range(n):
            top1 = int(order[i, 0])
            top3 = [int(x) for x in order[i, :3]]
            top5 = [int(x) for x in order[i, :5]]
            p_is_v = true_is_v[top1]
            if p_is_v == true_is_v[i]:
                cv_ok += 1
            if true_is_v[i] and p_is_v:
                v_tp += 1
            elif (not true_is_v[i]) and p_is_v:
                v_fp += 1
            if true_v[top1] == true_v[i]:
                v1_ok += 1
            if any(true_v[x] == true_v[i] for x in top3):
                v_in3_ok += 1
            # Weighted 5-NN vote for vowel
            votes = Counter()
            for x in top5:
                votes[true_v[x]] += max(float(mat[i, x]), 0.0)
            if votes.most_common(1)[0][0] == true_v[i]:
                v5_ok += 1
            if true_c[top1] == true_c[i]:
                c1_ok += 1
            if any(true_c[x] == true_c[i] for x in top3):
                c_in3_ok += 1

        # Permutation p-values for Vowel@1, Vowel@5NN, Cons@1, ConsIn3
        perm_v1 = perm_v5 = perm_c1 = perm_c3 = 0
        top1_idx = order[:, 0]
        top3_idx = order[:, :3]
        top5_idx = order[:, :5]
        for _ in range(n_perm):
            pv = rng.permutation(true_v)
            pc = rng.permutation(true_c)
            if sum(1 for i in range(n) if pv[top1_idx[i]] == pv[i]) >= v1_ok:
                perm_v1 += 1
            # 5-NN unweighted or weighted
            v5_p = 0
            for i in range(n):
                vv = Counter()
                for x in top5_idx[i]:
                    vv[pv[int(x)]] += max(float(mat[i, int(x)]), 0.0)
                if vv.most_common(1)[0][0] == pv[i]:
                    v5_p += 1
            if v5_p >= v5_ok:
                perm_v5 += 1
            if sum(1 for i in range(n) if pc[top1_idx[i]] == pc[i]) >= c1_ok:
                perm_c1 += 1
            if sum(1 for i in range(n) if any(pc[int(x)] == pc[i] for x in top3_idx[i])) >= c_in3_ok:
                perm_c3 += 1

        results["metrics"][m] = {
            "cv_v_acc": round(cv_ok / n, 4),
            "pure_v_recall": f"{v_tp}/{n_pure_v}",
            "pure_v_fp": v_fp,
            "vowel_top1": round(v1_ok / n, 4),
            "vowel_top1_p": round((perm_v1 + 1) / (n_perm + 1), 4),
            "vowel_5nn": round(v5_ok / n, 4),
            "vowel_5nn_p": round((perm_v5 + 1) / (n_perm + 1), 4),
            "vowel_in_top3": round(v_in3_ok / n, 4),
            "cons_top1": round(c1_ok / n, 4),
            "cons_top1_p": round((perm_c1 + 1) / (n_perm + 1), 4),
            "cons_in_top3": round(c_in3_ok / n, 4),
            "cons_in_top3_p": round((perm_c3 + 1) / (n_perm + 1), 4),
        }

    # Evaluate LOO Phonotactic Naive Bayes
    nb_v_uni = nb_v_emp = nb_v_top2_uni = nb_cv_emp = nb_cv_uni = 0
    nb_v_tp_emp = nb_v_fp_emp = nb_v_tp_uni = nb_v_fp_uni = 0
    for i, s in enumerate(eval_signs):
        pred = phonotactic_nb_predict(s, store, exclude_sign=s, alpha=1.0)
        # Vowel uniform
        vu_sorted = sorted(pred["vowel_post_uniform"].items(), key=lambda kv: -kv[1])
        if vu_sorted[0][0] == true_v[i]:
            nb_v_uni += 1
        if true_v[i] in (vu_sorted[0][0], vu_sorted[1][0]):
            nb_v_top2_uni += 1
        # Vowel empirical
        ve_sorted = sorted(pred["vowel_post_empirical"].items(), key=lambda kv: -kv[1])
        if ve_sorted[0][0] == true_v[i]:
            nb_v_emp += 1
        # CV vs V empirical
        p_emp_v = pred["cv_post_empirical"]["V"] >= 0.5
        if p_emp_v == true_is_v[i]:
            nb_cv_emp += 1
        if true_is_v[i] and p_emp_v:
            nb_v_tp_emp += 1
        elif (not true_is_v[i]) and p_emp_v:
            nb_v_fp_emp += 1
        # CV vs V uniform
        p_uni_v = pred["cv_post_uniform"]["V"] >= 0.5
        if p_uni_v == true_is_v[i]:
            nb_cv_uni += 1
        if true_is_v[i] and p_uni_v:
            nb_v_tp_uni += 1
        elif (not true_is_v[i]) and p_uni_v:
            nb_v_fp_uni += 1

    results["phonotactic_nb"] = {
        "vowel_top1_uniform_prior": round(nb_v_uni / n, 4),
        "vowel_top2_uniform_prior": round(nb_v_top2_uni / n, 4),
        "vowel_top1_empirical_prior": round(nb_v_emp / n, 4),
        "cv_v_acc_empirical_prior": round(nb_cv_emp / n, 4),
        "pure_v_recall_empirical": f"{nb_v_tp_emp}/{n_pure_v}",
        "pure_v_fp_empirical": nb_v_fp_emp,
        "cv_v_acc_uniform_prior": round(nb_cv_uni / n, 4),
        "pure_v_recall_uniform": f"{nb_v_tp_uni}/{n_pure_v}",
        "pure_v_fp_uniform": nb_v_fp_uni,
    }
    return results


def extract_minimal_pairs(intact_words_by_tok: Dict[Tuple[str, ...], List[Tuple[str, str, str]]]) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Extract exact Hamming-distance-1 minimal pairs on intact Explore words (len >= 2) + calibrate on known AB."""
    by_pat = defaultdict(list)
    for toks in intact_words_by_tok:
        for i in range(len(toks)):
            pat = toks[:i] + ("_",) + toks[i + 1:]
            by_pat[(len(toks), i, pat)].append((toks[i], toks))

    target_pairs: Dict[str, List[Dict[str, Any]]] = {}
    for t in TARGETS:
        plist = []
        for toks in sorted(intact_words_by_tok):
            if t not in toks:
                continue
            for i, tok in enumerate(toks):
                if tok != t:
                    continue
                pat = toks[:i] + ("_",) + toks[i + 1:]
                for other_tok, other_word in by_pat[(len(toks), i, pat)]:
                    if other_tok == t:
                        continue
                    cv = get_syllable_cv(other_tok)
                    plist.append({
                        "target_word": "-".join(toks),
                        "target_word_count": len(intact_words_by_tok[toks]),
                        "partner_word": "-".join(other_word),
                        "partner_word_count": len(intact_words_by_tok[other_word]),
                        "swapped_sign": other_tok,
                        "swapped_is_standard_ab": other_tok in STANDARD_LB_SYLLABLES,
                        "swapped_cv": list(cv) if cv else None,
                        "position": i,
                        "word_length": len(toks),
                    })
        target_pairs[t] = plist

    # Calibration on known standard AB syllabograms
    std_set = set(STANDARD_LB_SYLLABLES.keys())
    stats = {
        "len_ge_2": {"total": 0, "same_c": 0, "same_v": 0},
        "len_ge_3": {"total": 0, "same_c": 0, "same_v": 0},
        "len_ge_3_final": {"total": 0, "same_c": 0, "same_v": 0},
        "len_ge_3_nonfinal": {"total": 0, "same_c": 0, "same_v": 0},
    }
    for (L, pos, _), items in by_pat.items():
        std_items = [(tok, w) for tok, w in items if tok in std_set]
        for a in range(len(std_items)):
            for b in range(a + 1, len(std_items)):
                c1, v1 = STANDARD_LB_SYLLABLES[std_items[a][0]]
                c2, v2 = STANDARD_LB_SYLLABLES[std_items[b][0]]
                sc = int(c1 == c2)
                sv = int(v1 == v2)
                stats["len_ge_2"]["total"] += 1
                stats["len_ge_2"]["same_c"] += sc
                stats["len_ge_2"]["same_v"] += sv
                if L >= 3:
                    stats["len_ge_3"]["total"] += 1
                    stats["len_ge_3"]["same_c"] += sc
                    stats["len_ge_3"]["same_v"] += sv
                    bucket = "len_ge_3_final" if pos == L - 1 else "len_ge_3_nonfinal"
                    stats[bucket]["total"] += 1
                    stats[bucket]["same_c"] += sc
                    stats[bucket]["same_v"] += sv

    # Expected baseline under weighted sampling of distinct standard AB pairs in unique intact words
    ab_counts = Counter()
    for toks in intact_words_by_tok:
        for tok in toks:
            if tok in std_set:
                ab_counts[tok] += 1
    ab_list = list(ab_counts.keys())
    denom = exp_c = exp_v = 0.0
    for i in range(len(ab_list)):
        for j in range(i + 1, len(ab_list)):
            wt = ab_counts[ab_list[i]] * ab_counts[ab_list[j]]
            c1, v1 = STANDARD_LB_SYLLABLES[ab_list[i]]
            c2, v2 = STANDARD_LB_SYLLABLES[ab_list[j]]
            denom += wt
            if c1 == c2:
                exp_c += wt
            if v1 == v2:
                exp_v += wt
    base_c = exp_c / denom
    base_v = exp_v / denom
    cal = {"baseline_same_c": round(base_c, 4), "baseline_same_v": round(base_v, 4)}
    for k, d in stats.items():
        tot = d["total"]
        cal[k] = {
            "total_pairs": tot,
            "same_c": d["same_c"],
            "same_c_rate": round(d["same_c"] / tot, 4) if tot else 0.0,
            "same_c_enrichment": round((d["same_c"] / tot) / base_c, 2) if tot else 0.0,
            "same_v": d["same_v"],
            "same_v_rate": round(d["same_v"] / tot, 4) if tot else 0.0,
            "same_v_enrichment": round((d["same_v"] / tot) / base_v, 2) if tot else 0.0,
        }
    return target_pairs, cal


def compute_dual_use_stats(
    explore_docs: List[DocumentRecord],
    uni_to_sign: Dict[str, str],
    nav_raw: Dict[str, Any],
    gorila_raw: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Compute logogram vs syllabogram dual-use statistics from navarre_signs, Explore sigla_signs, Explore unicode_text, and GORILA index."""
    # Explore sigla_signs roles
    sigla_roles = defaultdict(Counter)
    for d in explore_docs:
        for s in d.sigla_signs:
            st = str(s.get("type") or "")
            role = str(s.get("role") or "unknown")
            sigla_roles[st][role] += 1

    # Explore unicode_text structural stats
    uni_stats = defaultdict(Counter)
    uni_docs = defaultdict(set)
    for d in explore_docs:
        ut = d.unicode_text
        seq = []
        for ch in ut:
            cp = ord(ch)
            if is_aegean_numeral(cp):
                seq.append(("NUM", ch))
            elif ch in uni_to_sign:
                seq.append(("SIGN", uni_to_sign[ch]))
            elif ch in (" ", "\n", "\t", "·", "•", "|", "𐄀", "𐄁"):
                seq.append(("SEP", ch))
            else:
                seq.append(("OTHER", ch))
        sign_only = [v for k, v in seq if k == "SIGN"]
        for idx, (k, v) in enumerate(seq):
            if k != "SIGN":
                continue
            uni_stats[v]["total"] += 1
            uni_docs[v].add(d.doc_id)
            if len(sign_only) == 1:
                uni_stats[v]["standalone_doc"] += 1
            nxt = next((seq[j][0] for j in range(idx + 1, len(seq)) if seq[j][0] != "SEP"), None)
            prv = next((seq[j][0] for j in range(idx - 1, -1, -1) if seq[j][0] != "SEP"), None)
            if nxt == "NUM":
                uni_stats[v]["before_numeral"] += 1
            if prv == "SIGN" or nxt == "SIGN":
                uni_stats[v]["in_sign_seq"] += 1
            else:
                uni_stats[v]["isolated_sign"] += 1

    out: Dict[str, Dict[str, Any]] = {}
    for t in TARGETS:
        num = t.lstrip("*")
        pat = re.compile(rf"^(AB|A)0*{num}([a-z]|[-_].*)?$")

        # Navarre entries matching this number
        nav_hits = {}
        nav_roles_agg = Counter()
        for k, v in nav_raw.items():
            if k == "provenance" or not isinstance(v, dict):
                continue
            if pat.match(k):
                nav_hits[k] = {
                    "category": v.get("category"),
                    "phonetic": v.get("phonetic"),
                    "confidence": v.get("confidence"),
                    "name": v.get("name"),
                    "unicode": v.get("unicode"),
                    "occurrences": v.get("occurrences", 0),
                    "documents": v.get("documents", 0),
                    "roles": v.get("roles") or {},
                    "corpus_readings": v.get("corpus_readings") or {},
                }
                nav_roles_agg.update(v.get("roles") or {})

        # Explore sigla_signs aggregated
        exp_sigla_agg = Counter()
        for k, c in sigla_roles.items():
            if pat.match(k):
                exp_sigla_agg.update(c)

        # Explore unicode_text aggregated
        exp_uni_agg = Counter()
        exp_uni_doc_set = set()
        for k, c in uni_stats.items():
            if pat.match(k):
                exp_uni_agg.update(c)
                exp_uni_doc_set.update(uni_docs[k])

        # GORILA sign index pages
        gorila_hits = [
            {
                "sign_id": e.get("sign_id"),
                "start_file_page": e.get("start_file_page"),
                "end_file_page": e.get("end_file_page"),
                "confidence": e.get("confidence"),
                "notes": e.get("notes"),
            }
            for e in gorila_raw.get("sign_to_page_map", [])
            if re.match(rf"^(AB|A)\s*0*{num}([a-z])?$", str(e.get("sign_id", "")))
        ]

        exp_sig_tot = sum(exp_sigla_agg.values())
        nav_tot = sum(nav_roles_agg.values())
        uni_tot = exp_uni_agg["total"]
        out[t] = {
            "navarre_entries": nav_hits,
            "navarre_roles_total": dict(nav_roles_agg),
            "navarre_syllabogram_share": round(nav_roles_agg["syllabogram"] / nav_tot, 4) if nav_tot else None,
            "navarre_logogram_share": round((nav_roles_agg["logogram"] + nav_roles_agg["transaction"]) / nav_tot, 4) if nav_tot else None,
            "explore_sigla_roles": dict(exp_sigla_agg),
            "explore_sigla_syllabogram_share": round(exp_sigla_agg["syllabogram"] / exp_sig_tot, 4) if exp_sig_tot else None,
            "explore_sigla_logogram_share": round((exp_sigla_agg["logogram"] + exp_sigla_agg["transaction"]) / exp_sig_tot, 4) if exp_sig_tot else None,
            "explore_unicode_stats": {
                "total": uni_tot,
                "n_docs": len(exp_uni_doc_set),
                "in_sign_seq": exp_uni_agg["in_sign_seq"],
                "isolated_sign": exp_uni_agg["isolated_sign"],
                "standalone_doc": exp_uni_agg["standalone_doc"],
                "before_numeral": exp_uni_agg["before_numeral"],
                "standalone_doc_rate": round(exp_uni_agg["standalone_doc"] / uni_tot, 4) if uni_tot else None,
                "before_numeral_rate": round(exp_uni_agg["before_numeral"] / uni_tot, 4) if uni_tot else None,
            },
            "gorila_index_entries": gorila_hits,
        }
    return out


def main() -> None:
    np.random.seed(SEED)
    docs, signs, reading_to_sign = load_corpus(use_saved_splits=True)
    _, uni_to_sign, _ = load_sign_catalog()

    # STRICT BLIND FILTER
    explore_docs = [d for d in docs if d.split == "explore"]
    for d in explore_docs:
        assert d.split == "explore"
        assert d.site not in BLIND_HOLDOUT_SITES, f"BLIND LEAK DETECTED: {d.doc_id} ({d.site})"

    nav_raw = json.loads((DATA_EXT / "navarre_signs.json").read_text(encoding="utf-8"))
    gorila_raw = json.loads((DATA_EXT / "gorila_sign_index.json").read_text(encoding="utf-8"))

    # Word collections on Explore
    all_words = [w for d in explore_docs for w in d.words]
    intact_all = [w for w in all_words if w.intact]
    intact_len2 = [w for w in intact_all if len(w.tokens) >= 2]

    # Unique intact words (type-level deduplication)
    intact_by_type: Dict[Tuple[str, ...], List[Tuple[str, str, str]]] = defaultdict(list)
    unique_intact_len2_records: List[WordRecord] = []
    seen_types = set()
    for d in explore_docs:
        for w in d.words:
            if w.intact and len(w.tokens) >= 2:
                key = tuple(w.tokens)
                intact_by_type[key].append((d.doc_id, d.site, w.raw))
                if key not in seen_types:
                    seen_types.add(key)
                    unique_intact_len2_records.append(w)

    print(f"Explore corpus: {len(explore_docs)} docs, {len({d.site for d in explore_docs})} sites, "
          f"{len(all_words)} words, {len(intact_all)} intact, {len(intact_len2)} intact len>=2, "
          f"{len(unique_intact_len2_records)} unique intact len>=2 types.")

    # Build feature stores (both token-level and unique-type-level)
    store_tok = build_feature_store(intact_len2)
    store_typ = build_feature_store(unique_intact_len2_records)

    # Phonotactic laws summary on Explore intact len>=2 (token-level)
    v_before_j = Counter()
    v_before_w = Counter()
    v_before_pure_v = defaultdict(Counter)
    v_to_v = defaultdict(Counter)
    pos_by_cv = defaultdict(Counter)
    pos_by_vowel = defaultdict(Counter)
    for w in intact_len2:
        toks = w.tokens
        L = len(toks)
        for i, tok in enumerate(toks):
            cv = STANDARD_LB_SYLLABLES.get(tok)
            if cv:
                c, v = cv
                pos = "init" if i == 0 else ("fin" if i == L - 1 else "med")
                pos_by_cv["V" if c == "" else "CV"][pos] += 1
                pos_by_vowel[v][pos] += 1
        for i in range(L - 1):
            cv1 = STANDARD_LB_SYLLABLES.get(toks[i])
            cv2 = STANDARD_LB_SYLLABLES.get(toks[i + 1])
            if cv1 and cv2:
                c1, v1 = cv1
                c2, v2 = cv2
                v_to_v[v1][v2] += 1
                if c2 == "j":
                    v_before_j[v1] += 1
                elif c2 == "w":
                    v_before_w[v1] += 1
                elif c2 == "":
                    v_before_pure_v[v2][v1] += 1

    # LOO Calibration
    print("Running LOO calibration (tokens & types, min_n=5 & min_n=10)...")
    loo_calibration = {
        "tokens_min5": run_loo_calibration(store_tok, min_n=5, n_perm=1000),
        "tokens_min10": run_loo_calibration(store_tok, min_n=10, n_perm=1000),
        "types_min5": run_loo_calibration(store_typ, min_n=5, n_perm=1000),
        "types_min10": run_loo_calibration(store_typ, min_n=10, n_perm=1000),
    }

    # Minimal pairs + calibration
    target_minimal_pairs, mp_calibration = extract_minimal_pairs(intact_by_type)

    # Dual-use statistics
    dual_use = compute_dual_use_stats(explore_docs, uni_to_sign, nav_raw, gorila_raw)

    # Standard AB reference vectors (require >= 5 intact len>=2 tokens for stable similarity targets)
    ref_ab_tok = [s for s in STD_VOCAB if store_tok["sign_counts"][s] >= 5]
    ref_ab_typ = [s for s in STD_VOCAB if store_typ["sign_counts"][s] >= 5]
    ref_vecs_tok = {s: store_tok["get_vecs"](s) for s in ref_ab_tok}
    ref_vecs_typ = {s: store_typ["get_vecs"](s) for s in ref_ab_typ}

    # Detailed analysis per target sign
    sign_analyses: Dict[str, Any] = {}
    for t in TARGETS:
        # Word occurrences across Explore
        w_all = [w for w in all_words if t in w.tokens]
        w_intact = [w for w in intact_all if t in w.tokens]
        w_intact_l2 = [w for w in intact_len2 if t in w.tokens]

        # Token counts (remember a sign can appear twice in one word like ku-*56-*56 or *301-*301!)
        n_tok_all = sum(w.tokens.count(t) for w in w_all)
        n_tok_intact = sum(w.tokens.count(t) for w in w_intact)
        n_tok_intact_l2 = sum(w.tokens.count(t) for w in w_intact_l2)
        n_standalone_word = sum(1 for w in w_intact if len(w.tokens) == 1 and w.tokens[0] == t)
        uniq_intact_words = sorted({w.canonical for w in w_intact_l2})
        uniq_sites = sorted({w.site for w in w_all})
        doc_types = dict(Counter(w.doc_type for w in w_all))

        # Positional counts (intact len>=2, both token and unique-type)
        pos_tok = {k: store_tok["pos_cnt"][t][k] for k in ("init", "med", "fin")}
        pos_typ = {k: store_typ["pos_cnt"][t][k] for k in ("init", "med", "fin")}

        # Also extract neighbor statistics on ALL Explore words (including fragments, respecting intact_left/intact_right!)
        left_all = Counter()
        right_all = Counter()
        prev_v_all = Counter()
        next_c_all = Counter()
        next_v_all = Counter()
        next_glides_hiatus = Counter()  # j, w, V_a, V_e, V_i, V_o, V_u
        for w in w_all:
            toks = w.tokens
            L = len(toks)
            for i, tok in enumerate(toks):
                if tok != t:
                    continue
                if i == 0:
                    if w.intact_left:
                        left_all["^"] += 1
                else:
                    lt = toks[i - 1]
                    left_all[lt] += 1
                    lcv = ALL_KNOWN_SYLLABLES.get(lt)
                    if lcv:
                        prev_v_all[lcv[1]] += 1
                if i == L - 1:
                    if w.intact_right:
                        right_all["$"] += 1
                else:
                    rt = toks[i + 1]
                    right_all[rt] += 1
                    rcv = ALL_KNOWN_SYLLABLES.get(rt)
                    if rcv:
                        next_v_all[rcv[1]] += 1
                        next_c_all["V" if rcv[0] == "" else rcv[0]] += 1
                        if rcv[0] == "":
                            next_glides_hiatus[f"V_{rcv[1]}"] += 1
                        elif rcv[0] == "j":
                            next_glides_hiatus["j_glide"] += 1
                        elif rcv[0] == "w":
                            next_glides_hiatus["w_glide"] += 1

        # Intact len>=2 left/right & phonological contexts
        left_intact = dict(store_tok["left_sign"][t].most_common())
        right_intact = dict(store_tok["right_sign"][t].most_common())
        prev_v_intact = {k: store_tok["left_v"][t][k] for k in ["^"] + VOWELS if store_tok["left_v"][t][k] > 0}
        next_c_intact = {k: store_tok["right_c"][t][k] for k in store_tok["keys"]["rc"] if store_tok["right_c"][t][k] > 0}
        next_v_intact = {k: store_tok["right_v"][t][k] for k in ["$"] + VOWELS if store_tok["right_v"][t][k] > 0}
        next_rpv_intact = {k: store_tok["right_pv"][t][k] for k in store_tok["keys"]["rpv"] if store_tok["right_pv"][t][k] > 0}

        # Distributional similarity against all standard AB syllabograms (if n_tok_intact_l2 > 0)
        sim_block = None
        nb_block = None
        if n_tok_intact_l2 > 0:
            t_vec_tok = store_tok["get_vecs"](t)
            t_vec_typ = store_typ["get_vecs"](t)

            # Rank all ref_ab_tok
            ranked_tok = []
            for ab in ref_ab_tok:
                sc = similarity_components(t_vec_tok, ref_vecs_tok[ab])
                c, v = STANDARD_LB_SYLLABLES[ab]
                ranked_tok.append({"sign": ab, "c": c, "v": v, **sc})

            ranked_typ = []
            for ab in ref_ab_typ:
                sc = similarity_components(t_vec_typ, ref_vecs_typ[ab])
                c, v = STANDARD_LB_SYLLABLES[ab]
                ranked_typ.append({"sign": ab, "c": c, "v": v, **sc})

            # Top-5 under each metric
            top_combined_tok = sorted(ranked_tok, key=lambda x: -x["combined"])[:5]
            top_cos_sign_tok = sorted(ranked_tok, key=lambda x: -x["cos_sign"])[:5]
            top_js_sign_tok = sorted(ranked_tok, key=lambda x: -x["sim_js_sign"])[:5]
            top_phon_tok = sorted(ranked_tok, key=lambda x: -(0.5 * x["cos_phon"] + 0.5 * x["sim_js_phon"]))[:5]
            top_combined_typ = sorted(ranked_typ, key=lambda x: -x["combined"])[:5]
            top_js_sign_typ = sorted(ranked_typ, key=lambda x: -x["sim_js_sign"])[:5]

            # Weighted 5-NN vowel vote (token & type)
            v_vote_tok = Counter()
            for item in top_combined_tok:
                v_vote_tok[item["v"]] += item["combined"]
            v_vote_typ = Counter()
            for item in top_combined_typ:
                v_vote_typ[item["v"]] += item["combined"]

            # Vowel centroid similarity (pooled Explore AB profiles)
            v_cent = {}
            for v in VOWELS:
                others = [s for s in STD_VOCAB if STANDARD_LB_SYLLABLES[s][1] == v]
                p_lv = Counter(); p_rv = Counter(); p_rc = Counter(); p_rpv = Counter(); p_pos = Counter()
                for o in others:
                    p_lv.update(store_tok["left_v"][o])
                    p_rv.update(store_tok["right_v"][o])
                    p_rc.update(store_tok["right_c"][o])
                    p_rpv.update(store_tok["right_pv"][o])
                    p_pos.update(store_tok["pos_cnt"][o])
                def _nv(c, ks):
                    a = np.array([c[k] for k in ks], dtype=float)
                    return a / a.sum() if a.sum() > 0 else np.zeros(len(ks))
                ov = {
                    "lv": _nv(p_lv, store_tok["keys"]["lv"]),
                    "rv": _nv(p_rv, store_tok["keys"]["rv"]),
                    "rc": _nv(p_rc, store_tok["keys"]["rc"]),
                    "rpv": _nv(p_rpv, store_tok["keys"]["rpv"]),
                    "pos": _nv(p_pos, store_tok["keys"]["pos"]),
                }
                c_sc = (
                    0.25 * cosine_sim(t_vec_tok["lv"], ov["lv"])
                    + 0.30 * cosine_sim(t_vec_tok["rpv"], ov["rpv"])
                    + 0.20 * cosine_sim(t_vec_tok["rv"], ov["rv"])
                    + 0.15 * cosine_sim(t_vec_tok["rc"], ov["rc"])
                    + 0.10 * cosine_sim(t_vec_tok["pos"], ov["pos"])
                )
                j_sc = 1.0 - (
                    0.25 * js_divergence(t_vec_tok["lv"], ov["lv"])
                    + 0.30 * js_divergence(t_vec_tok["rpv"], ov["rpv"])
                    + 0.20 * js_divergence(t_vec_tok["rv"], ov["rv"])
                    + 0.15 * js_divergence(t_vec_tok["rc"], ov["rc"])
                    + 0.10 * js_divergence(t_vec_tok["pos"], ov["pos"])
                )
                v_cent[v] = {"cos": round(c_sc, 4), "sim_js": round(j_sc, 4), "mean": round(0.5 * (c_sc + j_sc), 4)}

            sim_block = {
                "top5_combined_tokens": top_combined_tok,
                "top5_cos_sign_tokens": top_cos_sign_tok,
                "top5_js_sign_tokens": top_js_sign_tok,
                "top5_phon_tokens": top_phon_tok,
                "top5_combined_types": top_combined_typ,
                "top5_js_sign_types": top_js_sign_typ,
                "vowel_5nn_vote_tokens": {k: round(v, 4) for k, v in v_vote_tok.most_common()},
                "vowel_5nn_vote_types": {k: round(v, 4) for k, v in v_vote_typ.most_common()},
                "vowel_centroid_tokens": v_cent,
            }
            nb_block = {
                "tokens": phonotactic_nb_predict(t, store_tok, exclude_sign=None, alpha=1.0),
                "types": phonotactic_nb_predict(t, store_typ, exclude_sign=None, alpha=1.0),
            }

        sign_analyses[t] = {
            "sign": t,
            "counts": {
                "explore_all_word_tokens": n_tok_all,
                "explore_intact_word_tokens": n_tok_intact,
                "explore_intact_len_ge2_tokens": n_tok_intact_l2,
                "explore_standalone_intact_words": n_standalone_word,
                "explore_unique_intact_len_ge2_types": len(uniq_intact_words),
                "explore_sites": uniq_sites,
                "explore_doc_types": doc_types,
            },
            "unique_intact_words": uniq_intact_words,
            "all_word_attestations": [
                {"doc_id": w.doc_id, "site": w.site, "doc_type": w.doc_type, "raw": w.raw, "canonical": w.canonical, "intact": w.intact}
                for w in w_all
            ],
            "positions_intact_len_ge2_tokens": pos_tok,
            "positions_intact_len_ge2_types": pos_typ,
            "neighbors_intact_len_ge2": {
                "left_signs": left_intact,
                "right_signs": right_intact,
                "prev_vowels": prev_v_intact,
                "next_onsets": next_c_intact,
                "next_vowels": next_v_intact,
                "next_glide_hiatus": next_rpv_intact,
            },
            "neighbors_all_words": {
                "left_signs": dict(left_all.most_common()),
                "right_signs": dict(right_all.most_common()),
                "prev_vowels": dict(prev_v_all.most_common()),
                "next_onsets": dict(next_c_all.most_common()),
                "next_vowels": dict(next_v_all.most_common()),
                "next_glides_hiatus": dict(next_glides_hiatus.most_common()),
            },
            "minimal_pairs_intact_len_ge2": target_minimal_pairs[t],
            "dual_use": dual_use[t],
            "distributional_similarity": sim_block,
            "phonotactic_nb": nb_block,
        }

    # Print crisp diagnostic summary for every sign so we can verify every hypothesis carefully
    print("\n================ LOO CALIBRATION SUMMARY ================")
    for cfg_name, cfg in loo_calibration.items():
        print(f"\n[{cfg_name}] n={cfg['n_eval_signs']} (pure_V={cfg['n_pure_v']}, v_maj={cfg['vowel_majority_baseline']}, v_ch={cfg['vowel_chance_baseline']}, c_ch={cfg['cons_chance_baseline']})")
        for mname, m in cfg["metrics"].items():
            print(f"  {mname:12s}: CV/V={m['cv_v_acc']:.3f} (V={m['pure_v_recall']},fp={m['pure_v_fp']}) | V@1={m['vowel_top1']:.3f}(p={m['vowel_top1_p']}) V5NN={m['vowel_5nn']:.3f}(p={m['vowel_5nn_p']}) V@3={m['vowel_in_top3']:.3f} | C@1={m['cons_top1']:.3f}(p={m['cons_top1_p']}) C@3={m['cons_in_top3']:.3f}(p={m['cons_in_top3_p']})")
        nb = cfg["phonotactic_nb"]
        print(f"  {'phon_NB':12s}: CV/V_emp={nb['cv_v_acc_empirical_prior']:.3f}(V={nb['pure_v_recall_empirical']},fp={nb['pure_v_fp_empirical']}) CV/V_uni={nb['cv_v_acc_uniform_prior']:.3f}(V={nb['pure_v_recall_uniform']},fp={nb['pure_v_fp_uniform']}) | V@1_uni={nb['vowel_top1_uniform_prior']:.3f} V@2_uni={nb['vowel_top2_uniform_prior']:.3f} V@1_emp={nb['vowel_top1_empirical_prior']:.3f}")

    print("\n================ PER-SIGN QUANTITATIVE SUMMARY ================")
    for t in TARGETS:
        sa = sign_analyses[t]
        cnt = sa["counts"]
        pos = sa["positions_intact_len_ge2_tokens"]
        ptyp = sa["positions_intact_len_ge2_types"]
        print(f"\n--- {t} | all={cnt['explore_all_word_tokens']} intact={cnt['explore_intact_word_tokens']} l2={cnt['explore_intact_len_ge2_tokens']} uniq_l2={cnt['explore_unique_intact_len_ge2_types']} ---")
        print(f"  Pos(tok): {pos} | Pos(typ): {ptyp}")
        print(f"  PrevV(all): {sa['neighbors_all_words']['prev_vowels']} | NextC(all): {sa['neighbors_all_words']['next_onsets']} | Glides/Hiatus(all): {sa['neighbors_all_words']['next_glides_hiatus']}")
        du = sa["dual_use"]
        print(f"  DualUse: nav_roles={du['navarre_roles_total']} exp_sigla={du['explore_sigla_roles']} exp_uni={du['explore_unicode_stats']}")
        if sa["distributional_similarity"]:
            ds = sa["distributional_similarity"]
            nb = sa["phonotactic_nb"]
            t5_tok = [(x["sign"], x["combined"]) for x in ds["top5_combined_tokens"]]
            t5_typ = [(x["sign"], x["combined"]) for x in ds["top5_combined_types"]]
            t5_js = [(x["sign"], x["sim_js_sign"]) for x in ds["top5_js_sign_types"]]
            vc = sorted(ds["vowel_centroid_tokens"].items(), key=lambda kv: -kv[1]["mean"])
            print(f"  Top5 comb(tok): {t5_tok}")
            print(f"  Top5 comb(typ): {t5_typ}")
            print(f"  Top5 JS_s(typ): {t5_js}")
            print(f"  V-centroid(tok): {[(v, d['mean']) for v, d in vc]}")
            print(f"  NB(tok) V_uni={nb['tokens']['vowel_post_uniform']} | CV_emp={nb['tokens']['cv_post_empirical']} | CV_uni={nb['tokens']['cv_post_uniform']}")
            print(f"  NB(typ) V_uni={nb['types']['vowel_post_uniform']} | CV_emp={nb['types']['cv_post_empirical']} | CV_uni={nb['types']['cv_post_uniform']}")
        else:
            print("  [UNATTESTED IN EXPLORE]")

    # Save raw intermediate output (before we attach pre-registered hypotheses)
    payload = {
        "metadata": {
            "seed": SEED,
            "split_used": "explore_only",
            "blind_holdout_sites_excluded": sorted(BLIND_HOLDOUT_SITES),
            "explore_n_docs": len(explore_docs),
            "explore_n_sites": len({d.site for d in explore_docs}),
            "explore_n_words": len(all_words),
            "explore_n_intact_words": len(intact_all),
            "explore_n_intact_len_ge2_words": len(intact_len2),
            "explore_n_unique_intact_len_ge2_types": len(unique_intact_len2_records),
            "targets": TARGETS,
        },
        "explore_phonotactic_laws": {
            "positional_by_cv": {k: dict(v) for k, v in pos_by_cv.items()},
            "positional_by_vowel": {k: dict(v) for k, v in pos_by_vowel.items()},
            "preceding_vowel_before_j": dict(v_before_j),
            "preceding_vowel_before_w": dict(v_before_w),
            "preceding_vowel_before_pure_v": {k: dict(v) for k, v in v_before_pure_v.items()},
            "vowel_to_vowel_transitions": {k: dict(v) for k, v in v_to_v.items()},
        },
        "minimal_pair_calibration": mp_calibration,
        "loo_calibration": loo_calibration,
        "sign_analyses": sign_analyses,
    }
    (OUT_DIR / "analysis_raw.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved intermediate analysis to {OUT_DIR / 'analysis_raw.json'}")


if __name__ == "__main__":
    main()
