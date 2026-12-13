r"""
Specialist Subagent B — Linear A Libation Formula Grammar, Administrative Contrast,
and Unsupervised Morphological Paradigm Discovery (STRICTLY EXPLORE SPLIT ONLY).

Deterministic seed: SEED = 20261213.
Outputs:
  - D:\Dev\BYBLOS\LinearA\experiments\subagent_b_libation_grammar\findings.json
"""
from __future__ import annotations

import json
import math
import pathlib
import random
import re
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(OUT_DIR))

from lineara_corpus import (
    BLIND_HOLDOUT_SITES,
    DocumentRecord,
    SEED,
    WordRecord,
    is_aegean_numeral,
    load_corpus,
    load_sign_catalog,
)
from automaton_scorer import (
    FORMULA_SLOTS,
    SLOT_INDEX,
    classify_formula_word,
    score_slot_sequence,
)

# Fixed determinism
assert SEED == 20261213
N_PERM = 500


# =============================================================================
# Helper utilities
# =============================================================================

def doc_z_series(doc_id: str) -> Optional[str]:
    m = re.search(r"Z\s*([a-z])", doc_id)
    return "Z" + m.group(1) if m else None


RELIGIOUS_DOC_TYPES = {"stone_vessel", "libation_table", "metal_object", "stone_object"}
RELIGIOUS_Z_SERIES = {"Za", "Zf", "Zg"}


def is_core_religious(doc: DocumentRecord) -> bool:
    return (doc.doc_type in RELIGIOUS_DOC_TYPES) or (doc_z_series(doc.doc_id) in RELIGIOUS_Z_SERIES)


def shannon_entropy(counts: Counter) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            h -= p * math.log2(p)
    return h


def benjamini_hochberg(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    qvals = np.empty(m, dtype=float)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        i = order[rank_idx]
        rank = rank_idx + 1
        q = min(prev, pvals[i] * m / rank)
        qvals[i] = q
        prev = q
    return [float(x) for x in qvals]


def decode_unicode_stream(utext: str, uni_to_sign: Dict[str, str], signs: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Losslessly decode unicode_text into an ordered token stream with Aegean numerals,
    syllabogram/logogram readings, fractions, dividers, lacunae, newlines, and section rules.
    """
    tokens: List[Dict[str, Any]] = []
    cur_num = 0
    in_num = False

    def flush_num():
        nonlocal cur_num, in_num
        if in_num:
            tokens.append({"kind": "NUM", "val": cur_num})
            cur_num = 0
            in_num = False

    for ch in utext:
        cp = ord(ch)
        if is_aegean_numeral(cp):
            in_num = True
            if 0x10107 <= cp <= 0x1010F:
                cur_num += (cp - 0x10107 + 1)
            elif 0x10110 <= cp <= 0x10118:
                cur_num += (cp - 0x10110 + 1) * 10
            elif 0x10119 <= cp <= 0x10121:
                cur_num += (cp - 0x10119 + 1) * 100
            elif 0x10122 <= cp <= 0x1012A:
                cur_num += (cp - 0x10122 + 1) * 1000
            elif 0x1012B <= cp <= 0x10133:
                cur_num += (cp - 0x1012B + 1) * 10000
        else:
            flush_num()
            if ch == "\n":
                tokens.append({"kind": "NL", "val": "\n"})
            elif cp in (0x10100, 0x10101, 0x10102):
                tokens.append({"kind": "DIV", "val": "·"})
            elif 0x1076B <= cp <= 0x1076F:
                tokens.append({"kind": "LAC", "val": "LAC"})
            elif ch in ("—", "-"):
                tokens.append({"kind": "RULE", "val": "—"})
            elif ch in uni_to_sign:
                sid = uni_to_sign[ch]
                si = signs.get(sid)
                rd = si.reading if si else sid
                cat = si.category if si else "unknown"
                tokens.append({"kind": "SIGN", "val": rd, "sign_id": sid, "cat": cat})
    flush_num()
    return tokens


# =============================================================================
# PART 1: LIBATION FORMULA & SANCTUARY GRAMMAR (EXPLORE ONLY)
# =============================================================================

def analyze_libation_grammar(
    explore_docs: List[DocumentRecord],
    uni_to_sign: Dict[str, str],
    signs: Dict[str, Any],
) -> Dict[str, Any]:
    core_rel_docs = [d for d in explore_docs if is_core_religious(d)]

    # Also check non-core docs (e.g. Zb/Zc) that contain Libation Formula words
    extended_formula_docs = []
    for d in explore_docs:
        if is_core_religious(d):
            continue
        hits = []
        for w in d.words:
            slot, rule = classify_formula_word(w.canonical, w.raw)
            if slot is not None:
                hits.append((w.canonical, slot, rule))
        if hits:
            extended_formula_docs.append((d, hits))

    all_formula_candidates = core_rel_docs + [d for d, _ in extended_formula_docs]

    # Align every formula-bearing document
    aligned_inscriptions: List[Dict[str, Any]] = []
    slot_attestations: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for d in all_formula_candidates:
        if not d.words:
            continue
        word_entries = []
        raw_slot_seq: List[str] = []
        for w in d.words:
            slot, rule = classify_formula_word(w.canonical, w.raw)
            # Special check: IO Za 2 ']si' between ja-sa-sa-ra[ and i-pi-na-ma is fragmentary u-na-ka-na-si
            if slot is None and d.doc_id == "IO Za 2" and w.raw == "]si":
                slot, rule = "S4_OFFERING", "io_za_2_contextual_nasi_end"
            word_entries.append({
                "word_index": w.word_index,
                "raw": w.raw,
                "canonical": w.canonical,
                "intact": w.intact,
                "slot": slot,
                "rule": rule,
            })
            if slot is not None:
                raw_slot_seq.append(slot)
                slot_attestations[slot].append({
                    "doc_id": d.doc_id,
                    "site": d.site,
                    "doc_type": d.doc_type,
                    "raw": w.raw,
                    "canonical": w.canonical,
                    "intact": w.intact,
                    "rule": rule,
                })

        if not raw_slot_seq:
            continue

        # Collapse consecutive duplicate slots arising ONLY from line-wrap or lacuna splits of one word
        # (e.g. IO Za 12: ja-sa + sa-ra-me -> S3; IO Za 14/15: si[ + ]ru-te or si-ru[ + ]te -> S6)
        dedup_slots: List[str] = []
        for s in raw_slot_seq:
            if not dedup_slots or dedup_slots[-1] != s:
                dedup_slots.append(s)

        aligned_inscriptions.append({
            "doc_id": d.doc_id,
            "site": d.site,
            "doc_type": d.doc_type,
            "is_core_religious": is_core_religious(d),
            "n_words": len(d.words),
            "words": word_entries,
            "slot_sequence": dedup_slots,
            "n_formula_slots": len(dedup_slots),
        })

    # Sort aligned inscriptions by n_formula_slots desc, then doc_id
    aligned_inscriptions.sort(key=lambda x: (-x["n_formula_slots"], x["doc_id"]))

    # Build Probabilistic Slot-Transition Automaton strictly from Explore formula inscriptions
    all_states_from = ["START"] + FORMULA_SLOTS
    all_states_to = FORMULA_SLOTS + ["END"]
    trans_counts: Dict[str, Counter] = {s: Counter() for s in all_states_from}

    multi_slot_seqs: List[List[str]] = []
    all_seqs: List[List[str]] = []
    for ins in aligned_inscriptions:
        seq = ins["slot_sequence"]
        all_seqs.append(seq)
        if len(seq) >= 2:
            multi_slot_seqs.append(seq)
        states = ["START"] + seq + ["END"]
        for a, b in zip(states[:-1], states[1:]):
            trans_counts[a][b] += 1

    # Dirichlet/Laplace smoothed transition probabilities (alpha = 0.25)
    alpha = 0.25
    trans_probs: Dict[str, Dict[str, float]] = {}
    for a in all_states_from:
        denom = sum(trans_counts[a].values()) + alpha * len(all_states_to)
        trans_probs[a] = {
            b: round((trans_counts[a][b] + alpha) / denom, 6)
            for b in all_states_to
        }

    # Evaluate slot order monotonicity and automaton log-likelihood on Explore multi-slot inscriptions
    internal_pairs = []
    for seq in multi_slot_seqs:
        for a, b in zip(seq[:-1], seq[1:]):
            internal_pairs.append((a, b))
    n_internal = len(internal_pairs)
    n_forward = sum(1 for a, b in internal_pairs if SLOT_INDEX[b] > SLOT_INDEX[a])
    obs_mono_rate = n_forward / n_internal if n_internal else 0.0

    # Score each Explore inscription
    obs_total_llr = 0.0
    for ins in aligned_inscriptions:
        sc = score_slot_sequence(ins["slot_sequence"], trans_probs)
        ins["automaton_score"] = sc
        if ins["n_formula_slots"] >= 2:
            obs_total_llr += sc["log_likelihood_ratio"]

    # Permutation test (N=500) on order monotonicity within multi-slot Explore inscriptions
    rng = random.Random(SEED)
    null_mono_rates = []
    for _ in range(N_PERM):
        f_cnt = 0
        t_cnt = 0
        for seq in multi_slot_seqs:
            shuf = list(seq)
            rng.shuffle(shuf)
            for a, b in zip(shuf[:-1], shuf[1:]):
                t_cnt += 1
                if SLOT_INDEX[b] > SLOT_INDEX[a]:
                    f_cnt += 1
        null_mono_rates.append(f_cnt / t_cnt if t_cnt else 0.0)

    null_mono_arr = np.array(null_mono_rates)
    mono_p_emp = float((np.sum(null_mono_arr >= obs_mono_rate) + 1) / (N_PERM + 1))
    mono_z = float((obs_mono_rate - null_mono_arr.mean()) / (null_mono_arr.std() + 1e-12))

    # Leave-One-Inscription-Out (LOIO) cross-validation on multi-slot Explore inscriptions
    loio_llrs = []
    for i, target_seq in enumerate(multi_slot_seqs):
        cv_counts = {s: Counter() for s in all_states_from}
        for j, seq in enumerate(all_seqs):
            # exclude the exact target multi-slot seq instance once
            if seq == target_seq and j == all_seqs.index(target_seq):
                continue
            states = ["START"] + seq + ["END"]
            for a, b in zip(states[:-1], states[1:]):
                cv_counts[a][b] += 1
        cv_probs = {}
        for a in all_states_from:
            denom = sum(cv_counts[a].values()) + alpha * len(all_states_to)
            cv_probs[a] = {b: (cv_counts[a][b] + alpha) / denom for b in all_states_to}
        sc = score_slot_sequence(target_seq, cv_probs)
        loio_llrs.append(sc["log_likelihood_ratio"])

    # Compute slot presence & optionality across the n_formula_docs and across multi-slot docs
    slot_summary = {}
    for s in FORMULA_SLOTS:
        docs_with = sorted({a["doc_id"] for a in slot_attestations[s]})
        docs_with_multi = [ins["doc_id"] for ins in aligned_inscriptions if ins["n_formula_slots"] >= 2 and s in ins["slot_sequence"]]
        forms = Counter(a["canonical"] for a in slot_attestations[s])
        slot_summary[s] = {
            "n_attestations": len(slot_attestations[s]),
            "n_docs": len(docs_with),
            "presence_rate_all_formula_docs": round(len(docs_with) / len(aligned_inscriptions), 4),
            "presence_rate_multi_slot_docs": round(len(docs_with_multi) / len(multi_slot_seqs), 4) if multi_slot_seqs else 0.0,
            "docs": docs_with,
            "forms": dict(forms.most_common()),
        }

    # Immediate adjacency statistics (especially S5 -> S6: I-PI-NA-MA -> SI-RU-TE)
    s5_total_with_next = sum(1 for seq in multi_slot_seqs for idx, s in enumerate(seq) if s == "S5_IPINAMA" and idx + 1 < len(seq))
    s5_to_s6 = sum(1 for seq in multi_slot_seqs for idx, s in enumerate(seq) if s == "S5_IPINAMA" and idx + 1 < len(seq) and seq[idx + 1] == "S6_SIRUTE")

    # Exhaustive extraction of Morphological Alternations in Explore Religious & Formula Inscriptions
    morph_alternations = [
        {
            "alternation_id": "ALT_01_JA_vs_A_prefix",
            "category": "prefix_prothesis",
            "pattern": "JA- vs A-",
            "slot_scope": ["S1_OPENING", "S3_THEONYM", "S2_LOC_EPITH"],
            "explore_pairs": [
                {"form_a": "a-ta-i-*301-wa-ja", "docs_a": ["IO Za 2", "IO Za 3", "IO Za 7", "KOZ a1"],
                 "form_b": "ja-ta-i-*301-u-ja", "docs_b": ["AP Za 1"]},
                {"form_a": "ja-sa-sa-ra-me", "docs_a": ["IO Za 6", "IO Za 12", "IO Za 16", "PL Zf 1"],
                 "form_b": "a-sa-sa-ra-me / a-sa-sa-*802-me / ri-qe-ti-a-sa-sa-ra-*325", "docs_b": ["IO Zb 10", "PR Za 1", "POZ c1"]},
                {"form_a": "ja-di-ki-tu", "docs_a": ["IO Za 2"],
                 "form_b": "a-di-da-ki-ti-pa-ku (cf. cup KN Zc 6)", "docs_b": ["KN Zc 6"]},
            ],
            "linguistic_note": "Systematic word-initial j-glide / prothetic ja- vs bare a- alternation across all three core formula heads (S1, S2, S3); possibly sandhi glide after preceding vowel or prefixal morpheme.",
        },
        {
            "alternation_id": "ALT_02_WA_vs_U_glide",
            "category": "medial_glide_vowel",
            "pattern": "-WA-JA vs -U-JA",
            "slot_scope": ["S1_OPENING"],
            "explore_pairs": [
                {"form_a": "a-ta-i-*301-wa-ja", "docs_a": ["IO Za 2", "IO Za 3", "IO Za 7", "KOZ a1"],
                 "form_b": "ja-ta-i-*301-u-ja", "docs_b": ["AP Za 1"]},
            ],
            "linguistic_note": "Direct phonological proof in Explore that Linear A syllabogram WA encodes a labial glide /w/ alternating with vowel /u/ before -JA (and implies *301 likely ends in a vowel or /a,o,i/ compatible with glide formation).",
        },
        {
            "alternation_id": "ALT_03_ME_vs_MA_theonym_suffix",
            "category": "suffix_vowel_ablaut",
            "pattern": "-ME vs -MA (vs -*325)",
            "slot_scope": ["S3_THEONYM"],
            "explore_pairs": [
                {"form_a": "ja-sa-sa-ra-me / a-sa-sa-ra-me", "docs_a": ["IO Za 6", "IO Za 12", "IO Za 16", "PL Zf 1", "IO Zb 10", "PR Za 1"],
                 "form_b": "ja-sa-sa-ra-ma (followed by na)", "docs_b": ["KN Za 10"]},
                {"form_a": "a-sa-sa-ra-me", "docs_a": ["IO Zb 10", "PR Za 1"],
                 "form_b": "ri-qe-ti-a-sa-sa-ra-*325", "docs_b": ["POZ c1"]},
            ],
            "linguistic_note": "Inflectional or case-ending alternation (-me vs -ma) on the canonical Minoan theonym (J)A-SA-SA-RA- (6x -me vs 1x -ma in Explore).",
        },
        {
            "alternation_id": "ALT_04_I_prefix_on_DAMATE",
            "category": "prefix_alternation",
            "pattern": "I- vs Ø-",
            "slot_scope": ["S3_THEONYM", "S2_LOC_EPITH"],
            "explore_pairs": [
                {"form_a": "i-da-ma-te", "docs_a": ["AR Zf 1", "AR Zf 2"],
                 "form_b": "da-ma-te", "docs_b": ["KY Za 2"]},
                {"form_a": "i-da-a / i-da[", "docs_a": ["KOZ a1", "IO Za 2", "NEZ a1"],
                 "form_b": "i-na-i-da[", "docs_b": ["IO Za 11"]},
            ],
            "linguistic_note": "Prothetic/prefixal i- before da-ma-te on Arkalochori bronze axes vs bare da-ma-te on Kythera stone vessel; also cf. i-na- compound prefix in IO Za 11 (i-na-i-da[), IO Za 6 (i-na-ta-i-*79-di-si-ka), AP Za 2 (i-na-ja-re-ta[).",
        },
        {
            "alternation_id": "ALT_05_TANA_prefix_and_UTINU_suffix",
            "category": "circumfix_or_compound_frame",
            "pattern": "TA-NA- ... -U-TI-NU",
            "slot_scope": ["S1_OPENING", "S7_CLOSING"],
            "explore_pairs": [
                {"form_a": "ta-na-i-*301-u-ti-nu", "docs_a": ["IO Za 6"],
                 "form_b": "ta-na-ra-te-u-ti-nu", "docs_b": ["IO Za 2"]},
                {"form_a": "ta-na-i-*301-u-ti-nu", "docs_a": ["IO Za 6"],
                 "form_b": "]u-ti-nu", "docs_b": ["IO Za 11"]},
                {"form_a": "ta-na-su-te-[ke]", "docs_a": ["PR Za 1"],
                 "form_b": "ta-na-ma-je", "docs_b": ["PE Zg 6"]},
            ],
            "linguistic_note": "Striking bipartite frame: prefix TA-NA- (4 sanctuary words across IO, PR, PE) paired with suffix -U-TI-NU (3 words at IO). Notably, IO Za 6 substitutes TA-NA-I-*301-U-TI-NU directly into Slot 1 where other IO tables have A-TA-I-*301-WA-JA, showing -I-*301- is the shared root!",
        },
        {
            "alternation_id": "ALT_06_UNAKANASI_infix_RU",
            "category": "medial_extension_infix",
            "pattern": "U-NA-KA-NA-SI vs U-NA-RU-KA-[...]",
            "slot_scope": ["S4_OFFERING"],
            "explore_pairs": [
                {"form_a": "u-na-ka-na-si / u?-na-ka[", "docs_a": ["KOZ a1", "IO Za 9"],
                 "form_b": "u-na-ru-ka[", "docs_b": ["IO Za 16"]},
            ],
            "linguistic_note": "Direct Explore evidence for the well-known -RU- extension inside S4 (U-NA-KA- vs U-NA-RU-KA-).",
        },
        {
            "alternation_id": "ALT_07_TE_TI_TU_dental_suffixes",
            "category": "suffix_series_dental",
            "pattern": "-TE vs -TI vs -TU",
            "slot_scope": ["S2_LOC_EPITH", "S6_SIRUTE", "SANCTUARY_LEX"],
            "explore_pairs": [
                {"form_a": "si-ru-te, i-da-ma-te, da-ma-te, ]pi-mi-na-te, ]i-ku-*56-na-tu-na-te, a-ro-te, ke-si-te, qe-si-te", "docs_a": ["IO Za 2", "KOZ a1", "VRY Za 1", "AR Zf 1", "KY Za 2", "AP Za 2", "CR Zg 4", "KN Ze 49", "MA Ze 11"],
                 "form_b": "]ta-nu-mu-ti, u-qe-ti, qa-ki-se-nu-ti, ti-di-te-qa-ti, a-tu-ri-si-ti, a-ka-nu-ze-ti", "docs_b": ["KN Za 10", "PL Zf 1", "CR (?)Zf1", "KN Zf 31", "KN Zb 5", "KN Zc 7"]},
                {"form_a": "ja-di-ki-tu (S2 at IO Za 2)", "docs_a": ["IO Za 2"],
                 "form_b": "a-di-da-ki-ti-pa-ku (KN Zc 6)", "docs_b": ["KN Zc 6"]},
            ],
            "linguistic_note": "Dental stop suffixes (-TE, -TI, -TU) dominate sanctuary verbal/nominal endings. Note -TE is heavily enriched in religious inscriptions (esp. si-ru-te, (i-)da-ma-te, -na-te) while -TI appears both on votive metal/stone objects (u-qe-ti, qa-ki-se-nu-ti) and accounting tablets (da-ku-se-ne-ti vs bare da-ku-se-ne).",
        },
        {
            "alternation_id": "ALT_08_SI_vs_TI_and_JA_vs_E",
            "category": "suffix_alternations",
            "pattern": "-SI vs -TI ; -JA vs -E / -JE",
            "slot_scope": ["S1_OPENING", "S4_OFFERING", "SANCTUARY_LEX"],
            "explore_pairs": [
                {"form_a": "u-na-ka-na-si, a-ma-wa-si, u-mi-na-si (HT 117a)", "docs_a": ["KOZ a1", "CR (?)Zf1", "HT 117a"],
                 "form_b": "u-qe-ti, qa-ki-se-nu-ti, ]ta-nu-mu-ti", "docs_b": ["PL Zf 1", "CR (?)Zf1", "KN Za 10"]},
                {"form_a": "a-ta-i-*301-wa-ja, se-to-i-ja, ]i-ja-re-di-ja, ja-sa-ja, su-ki-ri-te-i-ja", "docs_a": ["IO Za 2", "PR Za 1", "IO Za 5", "KN Zg 55", "HT Zb 158b"],
                 "form_b": "ja-si-e, a-ta-na-je, ta-na-ma-je, se-je, *306-ta-je", "docs_b": ["KE Zb 4", "THE Zb 6", "PE Zg 6", "LACH Za 1", "ARKH Zc 8"]},
            ],
            "linguistic_note": "In Explore, S1 consistently ends in -JA (a-ta-i-*301-wa-ja, ja-ta-i-*301-u-ja), while broader Explore ritual objects exhibit -E/-JE endings (ja-si-e vs ja-si, a-ta-na-je, ta-na-ma-je) and -SI/-TI suffix parallelisms (u-na-ka-na-si vs -ti). This grounds a pre-registered hypothesis for held-out sanctuaries that S1 may alternate -WA-JA/-WA-E and S4 may show -SI/-TI.",
        },
        {
            "alternation_id": "ALT_09_SANCTUARY_MINIMAL_PAIRS",
            "category": "stem_exact_minimal_pairs",
            "pattern": "PI- vs DU- ; KE- vs QE- ; TA-I- vs NA-TI-",
            "slot_scope": ["SANCTUARY_LEX"],
            "explore_pairs": [
                {"form_a": "pi-mi-ta-ti-ra2", "docs_a": ["TRO Zg 1"],
                 "form_b": "du-mi-ta-ti-ra2", "docs_b": ["TRO Zg 2"]},
                {"form_a": "ke-si-te", "docs_a": ["KN Ze 49"],
                 "form_b": "qe-si-te", "docs_b": ["MA Ze 11"]},
                {"form_a": "a-ta-i-*301-wa-ja", "docs_a": ["IO Za 2", "IO Za 3", "IO Za 7", "KOZ a1"],
                 "form_b": "]a-na-ti-*301-wa-ja[", "docs_b": ["IO Za 8"]},
            ],
            "linguistic_note": "Exact 5-sign minimal pair pi-mi-ta-ti-ra2 vs du-mi-ta-ti-ra2 (Troy stone objects), velar/labiovelar minimal pair ke-si-te vs qe-si-te (Knossos/Mallia architecture), and IO Za 8 metathesis/variant a-na-ti-*301-wa-ja.",
        },
    ]

    # Pre-registered blind predictions for held-out sanctuaries (PK, SY, PS, TL)
    preregistered_predictions = [
        {
            "id": "PRED_H1_MONOTONICITY",
            "target_sites": ["Palaikastro", "Syme", "Psykhro", "Troullos"],
            "prediction": "Multi-slot Libation Formula inscriptions on held-out sanctuary sites (PK, SY, PS, TL) will obey the Explore-trained canonical forward order (S1 -> S2 -> S3 -> S4 -> S5 -> S6 -> S7) with monotonicity rate >= 0.80 and positive total log-likelihood ratio (LLR > 0) under the Explore automaton compared to uniform-order null.",
            "explore_baseline": {
                "monotonicity_rate": round(obs_mono_rate, 4),
                "perm_p_value": round(mono_p_emp, 5),
                "loio_mean_llr": round(float(np.mean(loio_llrs)), 4) if loio_llrs else 0.0,
            },
        },
        {
            "id": "PRED_H2_IPINAMA_SIRUTE_BIGRAM",
            "target_sites": ["Palaikastro", "Syme", "Psykhro", "Troullos"],
            "prediction": "Whenever S5 (I-PI-NA-MA) appears with a following intact formula word on held-out sanctuaries, S6 (SI-RU-TE) will immediately follow it at rate >= 0.75 (Explore rate = 1.00 = 4/4 intact continuations: IO Za 2, KOZ a1, IO Za 15, VRY Za 1).",
            "explore_baseline": {"s5_to_s6_count": s5_to_s6, "s5_with_next": s5_total_with_next},
        },
        {
            "id": "PRED_H3_MORPHOLOGICAL_ALTERNATIONS",
            "target_sites": ["Palaikastro", "Syme", "Psykhro", "Troullos"],
            "prediction": "Held-out sanctuary formula words will reproduce Explore prefix/suffix alternations: (a) JA- vs A- variation on S1/S2/S3; (b) -WA-JA / -U-JA / -WA-E variation on S1; (c) -TU / -TE(-TE) dental-suffix variation on S2 (Dikte/toponym slot); (d) -ME / -MA on S3 ((J)A-SA-SA-RA-); (e) -RU- optional extension in S4 (U-NA-(RU-)KA-NA-SI).",
            "explore_baseline": {"n_documented_alternation_families": len(morph_alternations)},
        },
        {
            "id": "PRED_H4_GENRE_WORD_LENGTH_AND_AFFIXES",
            "target_sites": ["Palaikastro", "Syme", "Psykhro", "Troullos", "Khania", "Zakros", "Tylissos"],
            "prediction": "Across held-out sites, sanctuary/stone_vessel inscriptions will retain significantly longer intact words (mean >= 3.5 signs) and higher rates of word-initial JA-/A-/I- and word-final -TE/-ME/-JA than held-out administrative tablets (KH, ZA, TY mean ~2.5 signs), while held-out tablets will show KU-RO / PO-TO-KU-RO exclusively in summation-footer positions immediately preceding Aegean numerals.",
            "explore_baseline": "See Part 2 genre contrast metrics.",
        },
    ]

    return {
        "core_religious_doc_count": len(core_rel_docs),
        "core_religious_docs_with_words": sum(1 for d in core_rel_docs if d.words),
        "core_religious_sites": dict(Counter(d.site for d in core_rel_docs if d.words).most_common()),
        "extended_formula_noncore_docs": [
            {"doc_id": d.doc_id, "site": d.site, "doc_type": d.doc_type, "hits": hits}
            for d, hits in extended_formula_docs
        ],
        "n_formula_bearing_docs": len(aligned_inscriptions),
        "n_multi_slot_docs": len(multi_slot_seqs),
        "aligned_inscriptions": aligned_inscriptions,
        "slot_summary": slot_summary,
        "s5_ipinama_to_s6_sirute": {
            "count": s5_to_s6,
            "opportunities": s5_total_with_next,
            "rate": round(s5_to_s6 / s5_total_with_next, 4) if s5_total_with_next else None,
        },
        "automaton": {
            "slots": FORMULA_SLOTS,
            "smoothing_alpha": alpha,
            "transition_counts": {k: dict(v) for k, v in trans_counts.items()},
            "transition_probs": trans_probs,
            "explore_monotonicity": {
                "n_internal_pairs": n_internal,
                "n_forward_monotonic": n_forward,
                "monotonicity_rate": round(obs_mono_rate, 6),
                "null_mean": round(float(null_mono_arr.mean()), 6),
                "null_std": round(float(null_mono_arr.std()), 6),
                "z_score": round(mono_z, 4),
                "perm_p_value": round(mono_p_emp, 6),
                "n_perm": N_PERM,
            },
            "explore_multi_slot_total_llr": round(obs_total_llr, 4),
            "loio_cv": {
                "n_multi_slot": len(loio_llrs),
                "mean_llr": round(float(np.mean(loio_llrs)), 4) if loio_llrs else 0.0,
                "median_llr": round(float(np.median(loio_llrs)), 4) if loio_llrs else 0.0,
                "positive_fraction": round(sum(1 for x in loio_llrs if x > 0) / len(loio_llrs), 4) if loio_llrs else 0.0,
                "per_doc_llrs": [round(x, 4) for x in loio_llrs],
            },
        },
        "morphological_alternations": morph_alternations,
        "preregistered_predictions": preregistered_predictions,
    }


# =============================================================================
# PART 2: RELIGIOUS vs ADMINISTRATIVE TABLETS CONTRAST (EXPLORE ONLY)
# =============================================================================

def align_word_to_unicode_stream(
    word: WordRecord,
    stream: List[Dict[str, Any]],
    start_pos: int = 0,
) -> Tuple[Optional[int], Optional[int]]:
    """
    Find the sign sequence of word.tokens inside the decoded unicode stream (ignoring NL).
    Returns (start_stream_idx, end_stream_idx_exclusive) or (None, None).
    """
    wtoks = word.tokens
    if not wtoks:
        return None, None
    # Collect indices of SIGN tokens in stream from start_pos
    sign_positions = [(i, tok["val"]) for i, tok in enumerate(stream) if i >= start_pos and tok["kind"] == "SIGN"]
    m = len(wtoks)
    for k in range(len(sign_positions) - m + 1):
        # Check exact match (allow ra2 <-> ra, ta2 <-> ta, etc. for unicode mapping)
        ok = True
        for j in range(m):
            sv = sign_positions[k + j][1]
            wv = wtoks[j]
            if sv == wv:
                continue
            if wv in ("ra2", "ra3") and sv == "ra":
                continue
            if wv == "ta2" and sv == "ta":
                continue
            if wv == "au" and sv == "*85":
                continue
            ok = False
            break
        if ok:
            i0 = sign_positions[k][0]
            i1 = sign_positions[k + m - 1][0] + 1
            # Ensure no DIV or NUM or RULE occurred INSIDE the matched word
            internal = [t["kind"] for t in stream[i0:i1]]
            if any(kind in ("DIV", "NUM", "RULE") for kind in internal):
                continue
            return i0, i1
    return None, None


def analyze_administrative_contrast(
    explore_docs: List[DocumentRecord],
    uni_to_sign: Dict[str, str],
    signs: Dict[str, Any],
) -> Dict[str, Any]:
    rel_docs = [d for d in explore_docs if is_core_religious(d)]
    tab_docs = [d for d in explore_docs if d.doc_type == "tablet"]
    nod_docs = [d for d in explore_docs if d.doc_type in ("nodule", "roundel", "sealing")]

    def corpus_stats(dlist: List[DocumentRecord]) -> Dict[str, Any]:
        all_w = [w for d in dlist for w in d.words]
        intact_w = [w for w in all_w if w.intact]
        intact_ge2 = [w for w in intact_w if len(w.tokens) >= 2]
        lens = [len(w.tokens) for w in intact_w]
        lens_ge2 = [len(w.tokens) for w in intact_ge2]
        tok_counts = Counter(t for w in all_w for t in w.tokens)
        types = {w.canonical for w in intact_w}
        return {
            "n_docs": len(dlist),
            "n_word_docs": sum(1 for d in dlist if d.words),
            "n_docs_with_numerals": sum(1 for d in dlist if d.has_numerals),
            "numeral_doc_rate": round(sum(1 for d in dlist if d.has_numerals) / len(dlist), 4) if dlist else 0.0,
            "n_words_total": len(all_w),
            "n_intact_words": len(intact_w),
            "n_unique_intact_types": len(types),
            "mean_intact_word_len": round(float(np.mean(lens)), 4) if lens else 0.0,
            "median_intact_word_len": round(float(np.median(lens)), 4) if lens else 0.0,
            "mean_intact_word_len_ge2": round(float(np.mean(lens_ge2)), 4) if lens_ge2 else 0.0,
            "frac_len_ge4": round(sum(1 for x in lens if x >= 4) / len(lens), 4) if lens else 0.0,
            "sign_shannon_entropy_bits": round(shannon_entropy(tok_counts), 4),
            "n_unique_signs": len(tok_counts),
        }

    genre_summary = {
        "religious_core": corpus_stats(rel_docs),
        "administrative_tablets": corpus_stats(tab_docs),
        "nodules_roundels_sealings": corpus_stats(nod_docs),
    }

    # Statistical test: word length Religious vs Administrative Tablets (intact words, and intact len>=2)
    rel_lens = [len(w.tokens) for d in rel_docs for w in d.words if w.intact]
    tab_lens = [len(w.tokens) for d in tab_docs for w in d.words if w.intact]
    mw_stat, mw_p = stats.mannwhitneyu(rel_lens, tab_lens, alternative="greater")

    # Exclude 2 unsegmented long strings (KN Zf 13 len=19, KO (?)Zf2 len=16) as sensitivity check!
    rel_lens_no_long = [x for x in rel_lens if x <= 10]
    mw_stat_sens, mw_p_sens = stats.mannwhitneyu(rel_lens_no_long, tab_lens, alternative="greater")

    # Vocabulary overlap between Religious and Administrative Tablets (intact words len>=2)
    rel_vocab = {w.canonical for d in rel_docs for w in d.words if w.intact and len(w.tokens) >= 2}
    tab_vocab = {w.canonical for d in tab_docs for w in d.words if w.intact and len(w.tokens) >= 2}
    shared_vocab = sorted(rel_vocab & tab_vocab)
    jaccard = len(shared_vocab) / len(rel_vocab | tab_vocab) if (rel_vocab | tab_vocab) else 0.0

    # Word-initial and word-final sign enrichment: Religious vs Administrative Tablets (intact words len>=2)
    rel_w2 = [w for d in rel_docs for w in d.words if w.intact and len(w.tokens) >= 2 and len(w.tokens) <= 10]
    tab_w2 = [w for d in tab_docs for w in d.words if w.intact and len(w.tokens) >= 2]

    def sign_enrichment(pos_idx: int) -> List[Dict[str, Any]]:
        rel_c = Counter(w.tokens[pos_idx] for w in rel_w2)
        tab_c = Counter(w.tokens[pos_idx] for w in tab_w2)
        n_rel = len(rel_w2)
        n_tab = len(tab_w2)
        cand = [s for s in set(rel_c) | set(tab_c) if rel_c[s] + tab_c[s] >= 5]
        rows = []
        pvals = []
        for s in cand:
            a = rel_c[s]
            b = n_rel - a
            c = tab_c[s]
            d_cnt = n_tab - c
            _, p = stats.fisher_exact([[a, b], [c, d_cnt]], alternative="two-sided")
            # Haldane-Anscombe log2 odds ratio
            lor = math.log2(((a + 0.5) / (b + 0.5)) / ((c + 0.5) / (d_cnt + 0.5)))
            rows.append({
                "sign": s,
                "rel_count": a,
                "rel_rate": round(a / n_rel, 4),
                "tab_count": c,
                "tab_rate": round(c / n_tab, 4),
                "log2_odds_ratio": round(lor, 4),
                "p_value": float(p),
            })
            pvals.append(float(p))
        qvals = benjamini_hochberg(pvals)
        for r, q in zip(rows, qvals):
            r["q_value_bh"] = round(q, 5)
            r["p_value"] = round(r["p_value"], 6)
        rows.sort(key=lambda r: r["p_value"])
        return rows

    initial_enrichment = sign_enrichment(0)
    final_enrichment = sign_enrichment(-1)

    # =========================================================================
    # Positional & Syntactic Analysis of Administrative Tablet Words
    # =========================================================================
    word_pos_records: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    kuro_arithmetic_checks: List[Dict[str, Any]] = []
    potokuro_checks: List[Dict[str, Any]] = []

    for d in tab_docs:
        if not d.words:
            continue
        stream = decode_unicode_stream(d.unicode_text, uni_to_sign, signs)
        n_w = len(d.words)
        # Find index of first NUM in stream
        first_num_idx = next((i for i, t in enumerate(stream) if t["kind"] == "NUM"), None)

        cursor = 0
        for w_pos, w in enumerate(d.words):
            i0, i1 = align_word_to_unicode_stream(w, stream, cursor)
            if i0 is not None:
                cursor = i1
                # Look ahead (skipping NL and up to 1 logogram/commodity sign? Check strict vs near numeral)
                next_non_nl = [t for t in stream[i1:] if t["kind"] != "NL"]
                prev_non_nl = [t for t in stream[:i0] if t["kind"] != "NL"]

                imm_num = bool(next_non_nl and next_non_nl[0]["kind"] == "NUM")
                # Also allow 1 commodity/logogram or LAC between word and numeral (e.g. ku-ro LAC NUM:66 or sa-ra2 *120b NUM:900)
                near_num = False
                imm_num_val = None
                if imm_num:
                    near_num = True
                    imm_num_val = next_non_nl[0]["val"]
                elif len(next_non_nl) >= 2 and next_non_nl[0]["kind"] in ("SIGN", "LAC") and next_non_nl[1]["kind"] == "NUM":
                    # Only if the intervening sign is a logogram/unread or LAC (not another word)
                    if next_non_nl[0]["kind"] == "LAC" or next_non_nl[0].get("cat") == "logogram" or next_non_nl[0]["val"].startswith("*"):
                        near_num = True
                        imm_num_val = next_non_nl[1]["val"]

                followed_by_div = bool(next_non_nl and next_non_nl[0]["kind"] == "DIV")
                before_first_num = (first_num_idx is not None and i0 < first_num_idx)
                line_num = sum(1 for t in stream[:i0] if t["kind"] == "NL") + 1
                total_lines = sum(1 for t in stream if t["kind"] == "NL") + 1
            else:
                imm_num = False
                near_num = False
                imm_num_val = None
                followed_by_div = False
                before_first_num = False
                line_num = None
                total_lines = None

            rel_pos = (w_pos / (n_w - 1)) if n_w > 1 else 0.5
            is_first_word = (w_pos == 0)
            is_last_word = (w_pos == n_w - 1)

            # Classify functional zone on tablet
            if n_w >= 2 and (is_first_word and (before_first_num or followed_by_div or not imm_num)):
                zone = "HEADER"
            elif is_last_word and near_num:
                zone = "FOOTER_NUM"
            elif near_num:
                zone = "LINE_ITEM_NUM"
            elif before_first_num:
                zone = "HEADER"
            elif is_last_word:
                zone = "FOOTER_OTHER"
            else:
                zone = "MEDIAL_OTHER"

            word_pos_records[w.canonical].append({
                "doc_id": d.doc_id,
                "site": d.site,
                "word_index": w.word_index,
                "n_words": n_w,
                "rel_pos": round(rel_pos, 4),
                "is_first_word": is_first_word,
                "is_last_word": is_last_word,
                "aligned_unicode": i0 is not None,
                "imm_num": imm_num,
                "near_num": near_num,
                "num_val": imm_num_val,
                "followed_by_div": followed_by_div,
                "before_first_num": before_first_num,
                "line_num": line_num,
                "total_lines": total_lines,
                "zone": zone,
            })

        # Automated Arithmetic Verification of KU-RO on intact Explore tablets
        # Find every ku-ro occurrence in stream
        sign_indices = [(i, t["val"]) for i, t in enumerate(stream) if t["kind"] == "SIGN"]
        for k in range(len(sign_indices) - 1):
            if sign_indices[k][1] == "ku" and sign_indices[k + 1][1] == "ro":
                i0 = sign_indices[k][0]
                i1 = sign_indices[k + 1][0] + 1
                # Exclude po-to-ku-ro here
                if k >= 2 and sign_indices[k - 2][1] == "po" and sign_indices[k - 1][1] == "to":
                    # Record po-to-ku-ro
                    after = [t for t in stream[i1:] if t["kind"] != "NL"]
                    val = None
                    for t in after[:3]:
                        if t["kind"] == "NUM":
                            val = t["val"]
                            break
                    potokuro_checks.append({"doc_id": d.doc_id, "site": d.site, "po_to_ku_ro_val": val})
                    continue
                # Check no divider/num between ku and ro
                if any(t["kind"] in ("DIV", "NUM", "RULE") for t in stream[i0:i1]):
                    continue
                # Find numeral right after ku-ro (allow LAC or single commodity sign)
                after = [t for t in stream[i1:] if t["kind"] != "NL"]
                kuro_val = None
                kuro_has_half = False
                for idx_a, t in enumerate(after[:3]):
                    if t["kind"] == "NUM":
                        kuro_val = t["val"]
                        if idx_a + 1 < len(after) and after[idx_a + 1]["kind"] == "SIGN" and after[idx_a + 1]["val"] == "*707":
                            kuro_has_half = True
                        break
                    elif t["kind"] not in ("LAC", "SIGN"):
                        break
                if kuro_val is None:
                    continue
                # Sum preceding numerals since last RULE or previous ku-ro (start of section)
                sec_start = 0
                for j in range(i0 - 1, -1, -1):
                    if stream[j]["kind"] == "RULE":
                        sec_start = j + 1
                        break
                section = stream[sec_start:i0]
                has_lac_in_sec = any(t["kind"] == "LAC" for t in section)
                # Extract numerals + *707 (1/2) fractions in section
                # Note: also check whether adjacent NUMs across NL are single multi-digit number (e.g. 900 NL 76 = 976)
                sec_nums = []
                sec_halves = 0
                for j, t in enumerate(section):
                    if t["kind"] == "NUM":
                        sec_nums.append(t["val"])
                    elif t["kind"] == "SIGN" and t["val"] == "*707":
                        sec_halves += 1
                sum_int = sum(sec_nums)
                sum_with_halves = sum_int + 0.5 * sec_halves
                target_val = kuro_val + (0.5 if kuro_has_half else 0.0)
                if len(sec_nums) >= 2:
                    exact_match = (abs(sum_with_halves - target_val) < 1e-6) or (abs(sum_int - kuro_val) < 1e-6 and not kuro_has_half)
                    kuro_arithmetic_checks.append({
                        "doc_id": d.doc_id,
                        "site": d.site,
                        "n_preceding_nums": len(sec_nums),
                        "preceding_nums": sec_nums,
                        "preceding_halves_707": sec_halves,
                        "sum_int": sum_int,
                        "sum_with_halves": sum_with_halves,
                        "kuro_val": target_val,
                        "has_lacuna_in_section": has_lac_in_sec,
                        "exact_sum_match": exact_match,
                    })

    # Summarize target accounting keywords + discover top header/line-item/footer words
    target_keywords = [
        "ku-ro", "po-to-ku-ro", "ki-ro", "a-du", "sa-ra2", "ku-*56-nu",
        "te-tu", "ka-pa", "sa-ru", "ma-di", "di-na-u", "da-re", "ku-ni-su",
        "pa-i-to", "ku-pa", "da-si-*118", "ku-*79-ni", "pa-de", "a-ta-i-*301-wa-ja",
    ]
    # Note da-ma-te is only on stone_vessel KY Za 2 (+ i-da-ma-te on AR Zf 1,2) in Explore!

    def summarize_keyword(kw: str) -> Dict[str, Any]:
        recs = word_pos_records.get(kw, [])
        if not recs:
            return {"word": kw, "n_tablet_occ": 0}
        n = len(recs)
        aligned = [r for r in recs if r["aligned_unicode"]]
        n_al = len(aligned)
        multi = [r for r in recs if r["n_words"] >= 2]
        zones = Counter(r["zone"] for r in recs)
        sites = Counter(r["site"] for r in recs)
        return {
            "word": kw,
            "n_tablet_occ": n,
            "n_docs": len({r["doc_id"] for r in recs}),
            "sites": dict(sites.most_common()),
            "mean_rel_pos": round(float(np.mean([r["rel_pos"] for r in multi])), 4) if multi else 0.5,
            "first_word_rate": round(sum(1 for r in multi if r["is_first_word"]) / len(multi), 4) if multi else None,
            "last_word_rate": round(sum(1 for r in multi if r["is_last_word"]) / len(multi), 4) if multi else None,
            "aligned_count": n_al,
            "before_first_num_rate": round(sum(1 for r in aligned if r["before_first_num"]) / n_al, 4) if n_al else None,
            "followed_by_div_rate": round(sum(1 for r in aligned if r["followed_by_div"]) / n_al, 4) if n_al else None,
            "imm_num_rate": round(sum(1 for r in aligned if r["imm_num"]) / n_al, 4) if n_al else None,
            "near_num_rate": round(sum(1 for r in aligned if r["near_num"]) / n_al, 4) if n_al else None,
            "zone_counts": dict(zones),
            "dominant_role": zones.most_common(1)[0][0],
        }

    keyword_profiles = {kw: summarize_keyword(kw) for kw in target_keywords}

    # Discover all recurring tablet words (n >= 4, len >= 2) ranked by positional role
    recurring_tablet_words = []
    for kw, recs in word_pos_records.items():
        if len(recs) >= 4 and len(kw.split("-")) >= 2:
            recurring_tablet_words.append(summarize_keyword(kw))
    recurring_tablet_words.sort(key=lambda x: (-x["n_tablet_occ"], x["word"]))

    # Statistical test: KU-RO vs A-DU vs LINE-ITEM words positional separation
    kuro_pos = [r["rel_pos"] for r in word_pos_records["ku-ro"] if r["n_words"] >= 2]
    adu_pos = [r["rel_pos"] for r in word_pos_records["a-du"] if r["n_words"] >= 2]
    sara2_pos = [r["rel_pos"] for r in word_pos_records["sa-ra2"] if r["n_words"] >= 2]
    kiro_pos = [r["rel_pos"] for r in word_pos_records["ki-ro"] if r["n_words"] >= 2]
    kupa56nu_pos = [r["rel_pos"] for r in word_pos_records["ku-*56-nu"] if r["n_words"] >= 2]
    other_pos = [
        r["rel_pos"]
        for kw, recs in word_pos_records.items()
        if kw not in ("ku-ro", "po-to-ku-ro", "a-du", "sa-ra2", "ki-ro") and len(kw.split("-")) >= 2
        for r in recs
        if r["n_words"] >= 2
    ]

    pos_tests = {
        "kuro_vs_other_mw_p": float(stats.mannwhitneyu(kuro_pos, other_pos, alternative="greater")[1]) if kuro_pos else None,
        "adu_vs_other_mw_p": float(stats.mannwhitneyu(adu_pos, other_pos, alternative="less")[1]) if adu_pos else None,
        "sara2_vs_other_mw_p": float(stats.mannwhitneyu(sara2_pos, other_pos, alternative="less")[1]) if sara2_pos else None,
        "kuro_vs_adu_mw_p": float(stats.mannwhitneyu(kuro_pos, adu_pos, alternative="greater")[1]) if (kuro_pos and adu_pos) else None,
    }

    # Check KU-RO arithmetic summary
    clean_kuro = [c for c in kuro_arithmetic_checks if not c["has_lacuna_in_section"]]
    clean_matches = [c for c in clean_kuro if c["exact_sum_match"]]
    all_matches = [c for c in kuro_arithmetic_checks if c["exact_sum_match"]]

    return {
        "genre_summary": genre_summary,
        "word_length_test_rel_vs_tab": {
            "rel_n": len(rel_lens),
            "rel_mean": round(float(np.mean(rel_lens)), 4),
            "rel_mean_excl_unsegmented_long": round(float(np.mean(rel_lens_no_long)), 4),
            "tab_n": len(tab_lens),
            "tab_mean": round(float(np.mean(tab_lens)), 4),
            "mannwhitney_u": float(mw_stat),
            "p_value": float(mw_p),
            "sensitivity_excl_long_p_value": float(mw_p_sens),
        },
        "vocabulary_overlap_len_ge2": {
            "rel_unique_types": len(rel_vocab),
            "tab_unique_types": len(tab_vocab),
            "shared_count": len(shared_vocab),
            "shared_words": shared_vocab,
            "jaccard": round(jaccard, 5),
        },
        "sign_enrichment_initial_top15": initial_enrichment[:15],
        "sign_enrichment_final_top15": final_enrichment[:15],
        "keyword_profiles": keyword_profiles,
        "recurring_tablet_words_ge4": recurring_tablet_words,
        "positional_tests": {k: (round(v, 8) if v is not None else None) for k, v in pos_tests.items()},
        "kuro_arithmetic_verification": {
            "total_evaluable_sections": len(kuro_arithmetic_checks),
            "total_exact_matches": len(all_matches),
            "lacuna_free_sections": len(clean_kuro),
            "lacuna_free_exact_matches": len(clean_matches),
            "lacuna_free_match_rate": round(len(clean_matches) / len(clean_kuro), 4) if clean_kuro else None,
            "exact_match_examples": all_matches,
            "lacuna_free_nonmatch_details": [c for c in clean_kuro if not c["exact_sum_match"]],
            "po_to_ku_ro_attestations": potokuro_checks,
            "ht122_grand_total_note": "HT 122a ku-ro=31 (+ ku-da=1 -> 32) + HT 122b ku-ro=65 = 97 = HT 122b po-to-ku-ro (97) EXACT!",
        },
    }


# =============================================================================
# PART 3: UNSUPERVISED MORPHOLOGY & PARADIGM DISCOVERY (EXPLORE INTACT LEN>=3)
# =============================================================================

def compute_boundary_entropy_stats(
    word_types: List[Tuple[str, ...]],
) -> Dict[str, Any]:
    """
    Harris (1955) branching entropy / successor & predecessor variety across intact word types (len>=3).
    Computes H_right(prefix) for 1-sign and 2-sign prefixes and H_left(suffix) for 1-sign and 2-sign suffixes.
    """
    pref1_next: Dict[Tuple[str, ...], Counter] = defaultdict(Counter)
    suff1_prev: Dict[Tuple[str, ...], Counter] = defaultdict(Counter)
    pref2_next: Dict[Tuple[str, ...], Counter] = defaultdict(Counter)
    suff2_prev: Dict[Tuple[str, ...], Counter] = defaultdict(Counter)

    for w in word_types:
        pref1_next[(w[0],)][w[1]] += 1
        suff1_prev[(w[-1],)][w[-2]] += 1
        if len(w) >= 4:
            pref2_next[w[:2]][w[2]] += 1
            suff2_prev[w[-2:]][w[-3]] += 1

    def summarize(mp: Dict[Tuple[str, ...], Counter], min_freq: int = 5) -> List[Dict[str, Any]]:
        rows = []
        for aff, cnts in mp.items():
            freq = sum(cnts.values())
            if freq < min_freq:
                continue
            h = shannon_entropy(cnts)
            rows.append({
                "affix": "-".join(aff),
                "type_freq": freq,
                "branching_variety": len(cnts),
                "boundary_entropy_bits": round(h, 4),
                "score_freq_x_entropy": round(freq * h, 2),
            })
        rows.sort(key=lambda r: (-r["score_freq_x_entropy"], -r["type_freq"]))
        return rows

    p1 = summarize(pref1_next, min_freq=5)
    s1 = summarize(suff1_prev, min_freq=5)
    p2 = summarize(pref2_next, min_freq=3)
    s2 = summarize(suff2_prev, min_freq=3)

    # Aggregate summary metrics for permutation testing:
    # Weighted mean boundary entropy across affixes with freq >= 5 (1-sign) and top-10 concentration
    def agg_metric(mp: Dict[Tuple[str, ...], Counter], min_freq: int = 5) -> Tuple[float, float, int]:
        items = [(sum(c.values()), shannon_entropy(c), len(c)) for c in mp.values() if sum(c.values()) >= min_freq]
        if not items:
            return 0.0, 0.0, 0
        tot_f = sum(x[0] for x in items)
        w_ent = sum(x[0] * x[1] for x in items) / tot_f
        top10_score = sum(sorted([x[0] * x[1] for x in items], reverse=True)[:10])
        return w_ent, top10_score, len(items)

    p1_went, p1_top10, p1_n = agg_metric(pref1_next, 5)
    s1_went, s1_top10, s1_n = agg_metric(suff1_prev, 5)

    return {
        "prefix_1sign": p1,
        "suffix_1sign": s1,
        "prefix_2sign": p2,
        "suffix_2sign": s2,
        "metrics": {
            "pref1_weighted_entropy": round(p1_went, 4),
            "pref1_top10_score": round(p1_top10, 2),
            "pref1_n_ge5": p1_n,
            "suff1_weighted_entropy": round(s1_went, 4),
            "suff1_top10_score": round(s1_top10, 2),
            "suff1_n_ge5": s1_n,
        },
    }


def mdl_morfessor_segment(
    word_types: List[Tuple[str, ...]],
    alphabet_size: int,
    max_iters: int = 8,
) -> Dict[str, Any]:
    """
    Deterministic Morfessor-Baseline MDL morphological segmenter over unique intact word types (len>=3).
    Optimizes total description length:
        DL = L(Lexicon) + L(Corpus | Lexicon)
    where:
      - L(Lexicon) = sum_{m in morph_lexicon} (len(m) + 1) * log2(alphabet_size + 1)
      - L(Corpus | Lexicon) = - sum_{m} c(m) * log2(c(m) / N_morph_tokens) + N_words * log2(1 + N_morph_tokens / N_words)
        (specifically exact Shannon code + word-boundary code: treat END_OF_WORD as a token with count N_words!)

    Candidate splits per word w of length L:
      - unsplit: (w,)
      - binary split: (w[:k], w[k:]) for 1 <= k <= L-1
      - ternary split (prefix + stem + suffix) for L >= 4: (w[:1], w[1:L-1], w[L-1:])
    """
    bits_per_sign = math.log2(alphabet_size + 1)
    n_words = len(word_types)

    # Initial state: every word is a single morph
    seg: Dict[Tuple[str, ...], Tuple[Tuple[str, ...], ...]] = {w: (w,) for w in word_types}
    morph_counts: Counter = Counter(word_types)

    # Maintain exact incremental sufficient statistics for O(1) DL evaluation:
    # DL = l_lex + n_tok * log2(n_tok) - n_words * log2(n_words) - sum_m c(m) * log2(c(m))
    l_lex = sum((len(m) + 1) * bits_per_sign for m, c in morph_counts.items() if c > 0)
    total_morph_tokens = sum(morph_counts.values())
    sum_c_log_c = sum(c * math.log2(c) for c in morph_counts.values() if c > 0)
    nw_log_nw = n_words * math.log2(n_words) if n_words > 0 else 0.0

    def cur_dl(lex_bits: float, tot_m: int, sc_log_c: float) -> Tuple[float, float, float]:
        n_tok = tot_m + n_words
        l_corp = n_tok * math.log2(n_tok) - nw_log_nw - sc_log_c
        return lex_bits + l_corp, lex_bits, l_corp

    baseline_dl, base_lex, base_corp = cur_dl(l_lex, total_morph_tokens, sum_c_log_c)

    def apply_delta(parts: Tuple[Tuple[str, ...], ...], sign: int):
        nonlocal l_lex, total_morph_tokens, sum_c_log_c
        for p in parts:
            old_c = morph_counts.get(p, 0)
            new_c = old_c + sign
            if old_c > 0:
                sum_c_log_c -= old_c * math.log2(old_c)
            if new_c > 0:
                sum_c_log_c += new_c * math.log2(new_c)
            if old_c == 0 and new_c > 0:
                l_lex += (len(p) + 1) * bits_per_sign
            elif old_c > 0 and new_c == 0:
                l_lex -= (len(p) + 1) * bits_per_sign
            if new_c == 0:
                del morph_counts[p]
            else:
                morph_counts[p] = new_c
            total_morph_tokens += sign

    def eval_cand_dl(cand: Tuple[Tuple[str, ...], ...]) -> float:
        # Compute exact DL after adding cand without mutating morph_counts
        d_lex = 0.0
        d_sc = 0.0
        # Handle possible repeated morph within the same candidate (e.g. ('sa', 'sa'))
        local_add = Counter(cand)
        for p, k in local_add.items():
            old_c = morph_counts.get(p, 0)
            new_c = old_c + k
            if old_c == 0:
                d_lex += (len(p) + 1) * bits_per_sign
            else:
                d_sc -= old_c * math.log2(old_c)
            d_sc += new_c * math.log2(new_c)
        n_tok = total_morph_tokens + len(cand) + n_words
        l_corp = n_tok * math.log2(n_tok) - nw_log_nw - (sum_c_log_c + d_sc)
        return (l_lex + d_lex) + l_corp

    # Deterministic greedy coordinate descent over sorted word_types
    sorted_words = sorted(word_types)
    for _it in range(max_iters):
        changed = 0
        for w in sorted_words:
            cur_parts = seg[w]
            apply_delta(cur_parts, -1)

            L = len(w)
            candidates: List[Tuple[Tuple[str, ...], ...]] = [(w,)]
            for k in range(1, L):
                candidates.append((w[:k], w[k:]))
            if L >= 4:
                candidates.append((w[:1], w[1:L - 1], w[L - 1:]))

            best_parts = cur_parts
            best_dl = float("inf")
            for cand in candidates:
                dl = eval_cand_dl(cand)
                if dl < best_dl - 1e-9:
                    best_dl = dl
                    best_parts = cand

            apply_delta(best_parts, +1)
            if best_parts != cur_parts:
                seg[w] = best_parts
                changed += 1
        if changed == 0:
            break

    final_dl, final_lex, final_corp = cur_dl(l_lex, total_morph_tokens, sum_c_log_c)
    bits_saved = baseline_dl - final_dl
    compression_pct = 100.0 * bits_saved / baseline_dl if baseline_dl > 0 else 0.0

    # Extract discovered prefixes (left morphs of split words), suffixes (right morphs), stems
    disc_prefixes = Counter()
    disc_suffixes = Counter()
    disc_stems = Counter()
    n_segmented = 0
    segmented_examples = []

    for w in sorted_words:
        parts = seg[w]
        if len(parts) == 1:
            disc_stems[parts[0]] += 1
        elif len(parts) == 2:
            n_segmented += 1
            left, right = parts
            # Heuristic: shorter side is affix (if equal length, use global morph frequency)
            if len(left) < len(right) or (len(left) == len(right) and morph_counts[left] > morph_counts[right]):
                disc_prefixes["-".join(left)] += 1
                disc_stems[right] += 1
            else:
                disc_stems[left] += 1
                disc_suffixes["-".join(right)] += 1
            segmented_examples.append({
                "word": "-".join(w),
                "segmentation": " + ".join("-".join(p) for p in parts),
            })
        elif len(parts) == 3:
            n_segmented += 1
            disc_prefixes["-".join(parts[0])] += 1
            disc_stems[parts[1]] += 1
            disc_suffixes["-".join(parts[2])] += 1
            segmented_examples.append({
                "word": "-".join(w),
                "segmentation": " + ".join("-".join(p) for p in parts),
            })

    return {
        "n_word_types": n_words,
        "baseline_dl_bits": round(baseline_dl, 2),
        "final_dl_bits": round(final_dl, 2),
        "final_lexicon_bits": round(final_lex, 2),
        "final_corpus_bits": round(final_corp, 2),
        "bits_saved": round(bits_saved, 2),
        "compression_pct": round(compression_pct, 3),
        "n_unique_morphs": len(morph_counts),
        "n_segmented_words": n_segmented,
        "segmented_rate": round(n_segmented / n_words, 4) if n_words else 0.0,
        "top_prefixes": disc_prefixes.most_common(20),
        "top_suffixes": disc_suffixes.most_common(20),
        "top_recurrent_morphs": [("-".join(m), c) for m, c in morph_counts.most_common(30) if c >= 3],
        "segmented_examples": segmented_examples[:60],
    }


def extract_exact_paradigms(
    word_types_ge3: List[Tuple[str, ...]],
    all_intact_types: Set[Tuple[str, ...]],
    affix_len: int = 1,
) -> Dict[str, Any]:
    """
    Extract exact morphological paradigm tables:
    1. Strictly overt suffix paradigms: shared stem S (len >= 2) appearing with >= 2 distinct
       overt suffixes of length `affix_len` among len>=3 words (e.g. stem + -ti, stem + -re).
    2. Full suffix paradigms (incl. zero-affix Ø): shared stem S (len >= 2) appearing with >= 2
       distinct forms among {S (if attested as intact word), S + suff_1, S + suff_2, ...}
       where at least one form has len >= 3.
    3. Strictly overt prefix paradigms & full prefix paradigms (incl. Ø) analogously.
    """
    suff_overt_map: Dict[Tuple[str, ...], Set[str]] = defaultdict(set)
    pref_overt_map: Dict[Tuple[str, ...], Set[str]] = defaultdict(set)

    for w in word_types_ge3:
        if len(w) >= 2 + affix_len:
            stem_s = w[:-affix_len]
            suff = "-".join(w[-affix_len:])
            suff_overt_map[stem_s].add(suff)

            stem_p = w[affix_len:]
            pref = "-".join(w[:affix_len])
            pref_overt_map[stem_p].add(pref)

    # Full paradigms adding Ø if the bare stem itself is an attested intact Explore word
    suff_full_map: Dict[Tuple[str, ...], Set[str]] = {}
    for stem, affs in suff_overt_map.items():
        s = set(affs)
        if stem in all_intact_types:
            s.add("Ø")
        suff_full_map[stem] = s

    pref_full_map: Dict[Tuple[str, ...], Set[str]] = {}
    for stem, affs in pref_overt_map.items():
        s = set(affs)
        if stem in all_intact_types:
            s.add("Ø")
        pref_full_map[stem] = s

    def build_table(mp: Dict[Tuple[str, ...], Set[str]], is_suffix: bool) -> Dict[str, Any]:
        multi = {st: sorted(affs) for st, affs in mp.items() if len(affs) >= 2}
        # Sort by paradigm size desc, stem length desc
        rows = []
        affix_in_paradigms = Counter()
        pair_cooc = Counter()
        for st, affs in sorted(multi.items(), key=lambda kv: (-len(kv[1]), -len(kv[0]), kv[0])):
            st_str = "-".join(st)
            forms = []
            for a in affs:
                affix_in_paradigms[a] += 1
                if a == "Ø":
                    forms.append(st_str)
                elif is_suffix:
                    forms.append(f"{st_str}-{a}")
                else:
                    forms.append(f"{a}-{st_str}")
            for i in range(len(affs)):
                for j in range(i + 1, len(affs)):
                    pair_cooc[(affs[i], affs[j])] += 1
            rows.append({
                "stem": st_str,
                "stem_len": len(st),
                "n_affixes": len(affs),
                "affixes": affs,
                "forms": forms,
            })
        return {
            "n_stems_ge2": len(rows),
            "n_stems_ge3": sum(1 for r in rows if r["n_affixes"] >= 3),
            "n_long_stems_len_ge3": sum(1 for r in rows if r["stem_len"] >= 3),
            "total_cells": sum(r["n_affixes"] for r in rows),
            "top_affixes_in_paradigms": affix_in_paradigms.most_common(20),
            "top_affix_pairs": [(f"{a} / {b}", c) for (a, b), c in pair_cooc.most_common(20)],
            "paradigms": rows,
        }

    return {
        "suffix_overt_only": build_table(suff_overt_map, is_suffix=True),
        "suffix_with_zero": build_table(suff_full_map, is_suffix=True),
        "prefix_overt_only": build_table(pref_overt_map, is_suffix=False),
        "prefix_with_zero": build_table(pref_full_map, is_suffix=False),
    }


def make_unigram_shuffled_lexicon(
    word_types_all: List[Tuple[str, ...]],
    rng: random.Random,
) -> Tuple[List[Tuple[str, ...]], Set[Tuple[str, ...]]]:
    """
    Null A: Permute all sign tokens across the intact word-type lexicon while preserving
    exact word lengths and global sign frequencies (rejecting exact duplicate types via retry).
    """
    lens = [len(w) for w in word_types_all]
    pool = [t for w in word_types_all for t in w]
    rng.shuffle(pool)
    out: List[Tuple[str, ...]] = []
    pos = 0
    for L in lens:
        out.append(tuple(pool[pos:pos + L]))
        pos += L
    # Deduplicate (keep unique types)
    uniq_all = set(out)
    uniq_ge3 = sorted([w for w in uniq_all if len(w) >= 3])
    return uniq_ge3, uniq_all


def make_bigram_synthetic_lexicon(
    word_types_all: List[Tuple[str, ...]],
    rng: random.Random,
) -> Tuple[List[Tuple[str, ...]], Set[Tuple[str, ...]]]:
    """
    Null B: Length-matched synthetic lexicon sampled from the empirical 1st-order Markov
    sign bigram model (START -> s1 -> s2 -> ...) of the Explore intact lexicon!
    Tests whether discovered paradigms/MDL compression exceed pure phonotactic bigram structure.
    """
    starts = [w[0] for w in word_types_all]
    trans: Dict[str, List[str]] = defaultdict(list)
    for w in word_types_all:
        for a, b in zip(w[:-1], w[1:]):
            trans[a].append(b)
    all_signs = [t for w in word_types_all for t in w]

    lens = [len(w) for w in word_types_all]
    uniq_all: Set[Tuple[str, ...]] = set()
    for L in lens:
        for _attempt in range(20):
            seq = [rng.choice(starts)]
            for _ in range(L - 1):
                nxt_pool = trans.get(seq[-1])
                seq.append(rng.choice(nxt_pool) if nxt_pool else rng.choice(all_signs))
            tup = tuple(seq)
            if tup not in uniq_all:
                uniq_all.add(tup)
                break
        else:
            uniq_all.add(tup)
    uniq_ge3 = sorted([w for w in uniq_all if len(w) >= 3])
    return uniq_ge3, uniq_all


def analyze_unsupervised_morphology(explore_docs: List[DocumentRecord]) -> Dict[str, Any]:
    intact_words = [w for d in explore_docs for w in d.words if w.intact]
    # Exclude the two unsegmented 16/19-sign continuous metal inscriptions from word-level morphology
    # (and report them separately as unsegmented strings!)
    intact_clean = [w for w in intact_words if len(w.tokens) <= 10]
    excluded_long = [(w.doc_id, w.canonical, len(w.tokens)) for w in intact_words if len(w.tokens) > 10]

    all_intact_types_list = sorted({tuple(w.tokens) for w in intact_clean})
    all_intact_types_set = set(all_intact_types_list)
    types_ge3 = sorted([w for w in all_intact_types_list if len(w) >= 3])
    alphabet = sorted({t for w in all_intact_types_list for t in w})
    alpha_size = len(alphabet)

    # 1. Observed Boundary Entropy
    obs_be = compute_boundary_entropy_stats(types_ge3)

    # 2. Observed Morfessor-style MDL Segmentation
    obs_mdl = mdl_morfessor_segment(types_ge3, alphabet_size=alpha_size, max_iters=8)

    # 3. Observed Exact Paradigm Tables (1-sign affixes)
    obs_par = extract_exact_paradigms(types_ge3, all_intact_types_set, affix_len=1)

    # Also check 2-sign prefix/suffix paradigms (e.g. ta-na-, -ti-nu)
    obs_par2 = extract_exact_paradigms(types_ge3, all_intact_types_set, affix_len=2)

    # 4. Permutation Null Models (N = 500, SEED = 20261213)
    # Null A: Global sign shuffle preserving exact word lengths & sign unigram frequencies
    # Null B: Length-matched empirical bigram Markov null (controls for phonotactic bigrams!)
    rng_a = random.Random(SEED)
    rng_b = random.Random(SEED + 1000)

    null_a_metrics = defaultdict(list)
    null_b_metrics = defaultdict(list)

    for _ in range(N_PERM):
        # Null A
        ge3_a, all_a = make_unigram_shuffled_lexicon(all_intact_types_list, rng_a)
        be_a = compute_boundary_entropy_stats(ge3_a)["metrics"]
        mdl_a = mdl_morfessor_segment(ge3_a, alphabet_size=alpha_size, max_iters=6)
        par_a = extract_exact_paradigms(ge3_a, all_a, affix_len=1)

        null_a_metrics["mdl_bits_saved"].append(mdl_a["bits_saved"])
        null_a_metrics["mdl_compression_pct"].append(mdl_a["compression_pct"])
        null_a_metrics["suff_overt_stems"].append(par_a["suffix_overt_only"]["n_stems_ge2"])
        null_a_metrics["suff_full_stems"].append(par_a["suffix_with_zero"]["n_stems_ge2"])
        null_a_metrics["pref_overt_stems"].append(par_a["prefix_overt_only"]["n_stems_ge2"])
        null_a_metrics["pref_full_stems"].append(par_a["prefix_with_zero"]["n_stems_ge2"])
        null_a_metrics["total_full_stems"].append(
            par_a["suffix_with_zero"]["n_stems_ge2"] + par_a["prefix_with_zero"]["n_stems_ge2"]
        )
        null_a_metrics["long_stems_len_ge3"].append(
            par_a["suffix_with_zero"]["n_long_stems_len_ge3"] + par_a["prefix_with_zero"]["n_long_stems_len_ge3"]
        )
        null_a_metrics["pref1_top10_score"].append(be_a["pref1_top10_score"])
        null_a_metrics["suff1_top10_score"].append(be_a["suff1_top10_score"])

        # Null B
        ge3_b, all_b = make_bigram_synthetic_lexicon(all_intact_types_list, rng_b)
        be_b = compute_boundary_entropy_stats(ge3_b)["metrics"]
        mdl_b = mdl_morfessor_segment(ge3_b, alphabet_size=alpha_size, max_iters=6)
        par_b = extract_exact_paradigms(ge3_b, all_b, affix_len=1)

        null_b_metrics["mdl_bits_saved"].append(mdl_b["bits_saved"])
        null_b_metrics["mdl_compression_pct"].append(mdl_b["compression_pct"])
        null_b_metrics["suff_overt_stems"].append(par_b["suffix_overt_only"]["n_stems_ge2"])
        null_b_metrics["suff_full_stems"].append(par_b["suffix_with_zero"]["n_stems_ge2"])
        null_b_metrics["pref_overt_stems"].append(par_b["prefix_overt_only"]["n_stems_ge2"])
        null_b_metrics["pref_full_stems"].append(par_b["prefix_with_zero"]["n_stems_ge2"])
        null_b_metrics["total_full_stems"].append(
            par_b["suffix_with_zero"]["n_stems_ge2"] + par_b["prefix_with_zero"]["n_stems_ge2"]
        )
        null_b_metrics["long_stems_len_ge3"].append(
            par_b["suffix_with_zero"]["n_long_stems_len_ge3"] + par_b["prefix_with_zero"]["n_long_stems_len_ge3"]
        )
        null_b_metrics["pref1_top10_score"].append(be_b["pref1_top10_score"])
        null_b_metrics["suff1_top10_score"].append(be_b["suff1_top10_score"])

    obs_vals = {
        "mdl_bits_saved": obs_mdl["bits_saved"],
        "mdl_compression_pct": obs_mdl["compression_pct"],
        "suff_overt_stems": obs_par["suffix_overt_only"]["n_stems_ge2"],
        "suff_full_stems": obs_par["suffix_with_zero"]["n_stems_ge2"],
        "pref_overt_stems": obs_par["prefix_overt_only"]["n_stems_ge2"],
        "pref_full_stems": obs_par["prefix_with_zero"]["n_stems_ge2"],
        "total_full_stems": obs_par["suffix_with_zero"]["n_stems_ge2"] + obs_par["prefix_with_zero"]["n_stems_ge2"],
        "long_stems_len_ge3": obs_par["suffix_with_zero"]["n_long_stems_len_ge3"] + obs_par["prefix_with_zero"]["n_long_stems_len_ge3"],
        "pref1_top10_score": obs_be["metrics"]["pref1_top10_score"],
        "suff1_top10_score": obs_be["metrics"]["suff1_top10_score"],
    }

    def summarize_null(null_dict: Dict[str, List[float]]) -> Dict[str, Any]:
        out = {}
        for k, obs in obs_vals.items():
            arr = np.array(null_dict[k], dtype=float)
            mean = float(arr.mean())
            std = float(arr.std())
            z = (obs - mean) / (std + 1e-12)
            p = float((np.sum(arr >= obs) + 1) / (N_PERM + 1))
            out[k] = {
                "observed": round(float(obs), 4),
                "null_mean": round(mean, 4),
                "null_std": round(std, 4),
                "z_score": round(float(z), 3),
                "emp_p_value": round(p, 5),
            }
        return out

    # Genre breakdown of top discovered affixes (Religious vs Administrative intact len>=3)
    rel_types3 = {tuple(w.tokens) for d in explore_docs if is_core_religious(d) for w in d.words if w.intact and 3 <= len(w.tokens) <= 10}
    tab_types3 = {tuple(w.tokens) for d in explore_docs if d.doc_type == "tablet" for w in d.words if w.intact and len(w.tokens) >= 3}

    key_prefixes = ["a", "ja", "i", "u", "da", "ka", "ku", "sa", "ta", "pa", "ma", "si"]
    key_suffixes = ["ti", "te", "tu", "re", "na", "ne", "ja", "ra", "ro", "nu", "si", "me", "ma", "ni", "ru", "ta", "ka"]

    genre_affix_contrast = {
        "n_rel_types_ge3": len(rel_types3),
        "n_tab_types_ge3": len(tab_types3),
        "prefixes": [
            {
                "affix": p + "-",
                "rel_count": sum(1 for w in rel_types3 if w[0] == p),
                "rel_rate": round(sum(1 for w in rel_types3 if w[0] == p) / len(rel_types3), 4) if rel_types3 else 0.0,
                "tab_count": sum(1 for w in tab_types3 if w[0] == p),
                "tab_rate": round(sum(1 for w in tab_types3 if w[0] == p) / len(tab_types3), 4) if tab_types3 else 0.0,
            }
            for p in key_prefixes
        ],
        "suffixes": [
            {
                "affix": "-" + s,
                "rel_count": sum(1 for w in rel_types3 if w[-1] == s),
                "rel_rate": round(sum(1 for w in rel_types3 if w[-1] == s) / len(rel_types3), 4) if rel_types3 else 0.0,
                "tab_count": sum(1 for w in tab_types3 if w[-1] == s),
                "tab_rate": round(sum(1 for w in tab_types3 if w[-1] == s) / len(tab_types3), 4) if tab_types3 else 0.0,
            }
            for s in key_suffixes
        ],
    }

    return {
        "dataset": {
            "n_explore_intact_words_total": len(intact_words),
            "n_excluded_unsegmented_long": len(excluded_long),
            "excluded_long_docs": excluded_long,
            "n_unique_intact_types_all": len(all_intact_types_list),
            "n_unique_intact_types_len_ge3": len(types_ge3),
            "alphabet_size": alpha_size,
            "n_perm": N_PERM,
            "seed": SEED,
        },
        "boundary_entropy": obs_be,
        "mdl_segmentation": obs_mdl,
        "exact_paradigms_1sign": obs_par,
        "exact_paradigms_2sign": {
            "suffix_overt_only_n": obs_par2["suffix_overt_only"]["n_stems_ge2"],
            "suffix_with_zero_n": obs_par2["suffix_with_zero"]["n_stems_ge2"],
            "suffix_with_zero_top": obs_par2["suffix_with_zero"]["paradigms"][:15],
            "prefix_overt_only_n": obs_par2["prefix_overt_only"]["n_stems_ge2"],
            "prefix_with_zero_n": obs_par2["prefix_with_zero"]["n_stems_ge2"],
            "prefix_with_zero_top": obs_par2["prefix_with_zero"]["paradigms"][:15],
        },
        "permutation_null_A_unigram_shuffle": summarize_null(null_a_metrics),
        "permutation_null_B_bigram_markov": summarize_null(null_b_metrics),
        "genre_affix_contrast": genre_affix_contrast,
    }


def main():
    docs, signs, reading_to_sign = load_corpus(use_saved_splits=True)
    _, uni_to_sign, _ = load_sign_catalog()

    # STRICT BLIND DISCIPLINE: filter immediately and assert zero holdout leakage
    explore_docs = [d for d in docs if d.split == "explore"]
    assert all(d.split == "explore" for d in explore_docs), "Blind split violation!"
    explore_sites = {d.site for d in explore_docs}
    assert not (explore_sites & BLIND_HOLDOUT_SITES), f"Holdout site leaked: {explore_sites & BLIND_HOLDOUT_SITES}"

    print(f"[OK] Loaded EXPLORE split strictly: {len(explore_docs)} docs across {len(explore_sites)} sites (0 blind_holdout docs).")

    part1 = analyze_libation_grammar(explore_docs, uni_to_sign, signs)
    print(f"[Part 1] Formula-bearing docs: {part1['n_formula_bearing_docs']} (multi-slot: {part1['n_multi_slot_docs']}), "
          f"monotonicity={part1['automaton']['explore_monotonicity']['monotonicity_rate']} "
          f"(p={part1['automaton']['explore_monotonicity']['perm_p_value']})")

    part2 = analyze_administrative_contrast(explore_docs, uni_to_sign, signs)
    print(f"[Part 2] Word length Rel={part2['word_length_test_rel_vs_tab']['rel_mean']} vs Tab={part2['word_length_test_rel_vs_tab']['tab_mean']} "
          f"(p={part2['word_length_test_rel_vs_tab']['p_value']:.2e}); "
          f"KU-RO clean exact sums: {part2['kuro_arithmetic_verification']['lacuna_free_exact_matches']}/{part2['kuro_arithmetic_verification']['lacuna_free_sections']}")

    part3 = analyze_unsupervised_morphology(explore_docs)
    print(f"[Part 3] MDL saved={part3['mdl_segmentation']['bits_saved']} bits ({part3['mdl_segmentation']['compression_pct']}%), "
          f"NullA Z={part3['permutation_null_A_unigram_shuffle']['mdl_bits_saved']['z_score']} (p={part3['permutation_null_A_unigram_shuffle']['mdl_bits_saved']['emp_p_value']}), "
          f"NullB Z={part3['permutation_null_B_bigram_markov']['mdl_bits_saved']['z_score']} (p={part3['permutation_null_B_bigram_markov']['mdl_bits_saved']['emp_p_value']})")
    print(f"         Exact Paradigms: suff_full={part3['exact_paradigms_1sign']['suffix_with_zero']['n_stems_ge2']} "
          f"(NullA p={part3['permutation_null_A_unigram_shuffle']['suff_full_stems']['emp_p_value']}, NullB p={part3['permutation_null_B_bigram_markov']['suff_full_stems']['emp_p_value']}), "
          f"pref_full={part3['exact_paradigms_1sign']['prefix_with_zero']['n_stems_ge2']} "
          f"(NullA p={part3['permutation_null_A_unigram_shuffle']['pref_full_stems']['emp_p_value']}, NullB p={part3['permutation_null_B_bigram_markov']['pref_full_stems']['emp_p_value']})")

    findings = {
        "metadata": {
            "subagent": "Specialist Subagent B — Libation Grammar, Administrative Contrast & Unsupervised Morphology",
            "seed": SEED,
            "n_perm": N_PERM,
            "split_used": "explore_only",
            "n_explore_docs": len(explore_docs),
            "n_explore_sites": len(explore_sites),
            "blind_holdout_sites_excluded": sorted(BLIND_HOLDOUT_SITES),
        },
        "part1_libation_grammar": part1,
        "part2_administrative_contrast": part2,
        "part3_unsupervised_morphology": part3,
    }

    out_path = OUT_DIR / "findings.json"
    out_path.write_text(json.dumps(findings, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved {out_path}")


if __name__ == "__main__":
    main()
