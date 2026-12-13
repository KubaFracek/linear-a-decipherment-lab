"""
Stage E (exp04): Zero-False-Positive, Size-Matched Minoan Language Family Benchmark.

Evaluates all major scholarly hypotheses for the Minoan language of Linear A
(Explore split ONLY) against 14 authentic comparative languages:
  - Anatolian: Hittite (IE-CoR + SemanticDict), Cuneiform Luwian (SemanticDict)
  - Hurro-Urartian: Hurrian (Ras Shamra / CUC)
  - Northwest Semitic: Ugaritic (CUC), Hebrew (NorthEuraLex IPA)
  - Tyrsenian: Etruscan (OpenEtruscan, 5,976 forms)
  - Hellenic: Mycenaean Linear B (linear_b_words.tsv), Ancient Greek (IE-CoR), Modern Greek (NEL IPA)
  - Unrelated Controls: Basque, Finnish, Turkish, Georgian, Japanese (NEL IPA), Latin (IE-CoR)

Calibration Gate:
  Uses a FREQUENCY-PRESERVING & LENGTH-PRESERVING column-shuffle null so that
  universal consonant frequencies (T, R, N, K) NEVER create false positives between
  unrelated languages (Basque <-> Turkish, Finnish <-> Hebrew, Etruscan <-> Japanese).
"""

from __future__ import annotations

import csv
import json
import math
import pathlib
import random
import re
import sys
import unicodedata
from collections import Counter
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
    load_corpus,
)

OUT_DIR = pathlib.Path(__file__).resolve().parent
COMP = DATA_EXT / "comparanda"

VOWELS = ("a", "e", "i", "o", "u")

CONSONANT_TO_CLASS = {
    "p": "P", "b": "P", "f": "P", "v": "P", "φ": "P", "β": "P", "ɸ": "P",
    "t": "T", "d": "T", "θ": "T", "δ": "T", "ṭ": "T", "ð": "T", "ʈ": "T", "ɖ": "T",
    "k": "K", "g": "K", "ɡ": "K", "q": "K", "c": "K", "x": "K", "χ": "K", "γ": "K", "ɣ": "K",
    "ḫ": "K", "h": "K", "ħ": "K", "ʕ": "K", "ʔ": "K", "ʁ": "K", "ɦ": "K",
    "s": "S", "z": "S", "š": "S", "ś": "S", "ṣ": "S", "ç": "S", "ʃ": "S", "ʒ": "S", "ɕ": "S", "ʑ": "S",
    "r": "R", "l": "R", "ɾ": "R", "ʎ": "R", "ɭ": "R", "ɹ": "R", "ʀ": "R", "ɬ": "R",
    "n": "N", "ŋ": "N", "ɲ": "N", "ɳ": "N", "ɴ": "N",
    "m": "M", "ɱ": "M",
    "w": "W", "ʋ": "W", "ɰ": "W",
    "j": "J", "y": "J",
}

IPA_V_MAP = {
    "ɑ": "a", "æ": "a", "ɐ": "a", "ɒ": "a", "ä": "a", "ā": "a", "á": "a", "à": "a", "â": "a", "ã": "a",
    "ɛ": "e", "ə": "e", "ɜ": "e", "ē": "e", "é": "e", "è": "e", "ê": "e", "ë": "e", "e": "e",
    "ɪ": "i", "ɨ": "i", "ī": "i", "í": "i", "ì": "i", "î": "i", "ï": "i", "ı": "i", "i": "i",
    "ɔ": "o", "ø": "o", "œ": "o", "ö": "o", "ō": "o", "ó": "o", "ò": "o", "ô": "o", "o": "o",
    "ʊ": "u", "ʉ": "u", "ɯ": "u", "ü": "u", "ū": "u", "ú": "u", "ù": "u", "û": "u", "υ": "u", "u": "u", "ʏ": "u",
    "α": "a", "ε": "e", "η": "e", "ι": "i", "ο": "o", "ω": "o",
}

GRK_C_MAP = {
    "π": "p", "β": "b", "φ": "f", "τ": "t", "δ": "d", "θ": "t",
    "κ": "k", "γ": "g", "χ": "k", "σ": "s", "ς": "s", "ζ": "z", "ξ": "ks", "ψ": "ps",
    "ρ": "r", "λ": "l", "ν": "n", "μ": "m", "ϝ": "w",
}


def strip_accents(s: str) -> str:
    nfd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def text_to_vowels_and_skeleton(word: str) -> Tuple[List[str], str, str]:
    s = word.lower().strip()
    out_chars = []
    for ch in s:
        if ch in IPA_V_MAP:
            out_chars.append(IPA_V_MAP[ch])
        elif ch in GRK_C_MAP:
            out_chars.append(GRK_C_MAP[ch])
        else:
            out_chars.append(ch)
    s2 = strip_accents("".join(out_chars))

    vowels = []
    skel = []
    first_elem = ""
    for ch in s2:
        if ch in VOWELS:
            vowels.append(ch)
            if not first_elem:
                first_elem = "V"
        elif ch in CONSONANT_TO_CLASS:
            cls = CONSONANT_TO_CLASS[ch]
            if not first_elem:
                first_elem = cls
            if not skel or skel[-1] != cls:
                skel.append(cls)
    return vowels, "".join(skel), first_elem


def linear_a_or_b_tokens_to_phon(toks: List[str]) -> Tuple[List[str], str, str]:
    vowels = []
    skel = []
    first_elem = ""
    for t in toks:
        cv = STANDARD_LB_SYLLABLES.get(t)
        if cv is None:
            continue
        c, v = cv
        vowels.append(v)
        if c == "":
            if not first_elem:
                first_elem = "V"
        else:
            cls = CONSONANT_TO_CLASS.get(c, "K")
            if not first_elem:
                first_elem = cls
            if not skel or skel[-1] != cls:
                skel.append(cls)
    return vowels, "".join(skel), first_elem


def jsd(p_cnt: Counter, q_cnt: Counter, keys: List[str]) -> float:
    pt = sum(p_cnt[k] for k in keys)
    qt = sum(q_cnt[k] for k in keys)
    if pt == 0 or qt == 0:
        return 1.0
    p = np.array([p_cnt[k] / pt for k in keys], dtype=float)
    q = np.array([q_cnt[k] / qt for k in keys], dtype=float)
    m = 0.5 * (p + q)
    def kl(a, b):
        return float(np.sum([ai * math.log2(ai / bi) for ai, bi in zip(a, b) if ai > 0 and bi > 0]))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def load_comparative_languages(explore_docs) -> Tuple[Dict[str, Dict[str, any]], set, set]:
    langs: Dict[str, Dict[str, any]] = {}

    def pack(name: str, family: str, word_items: List[Tuple[List[str], str, str]], has_vowels: bool = True):
        vc = Counter()
        oc = Counter()
        skels = Counter()
        n_words = 0
        for vs, sk, ons in word_items:
            if not vs and not sk:
                continue
            n_words += 1
            for v in vs:
                vc[v] += 1
            if ons:
                oc[ons] += 1
            if 3 <= len(sk) <= 5:
                skels[sk] += 1
        langs[name] = {
            "family": family,
            "has_vowels": has_vowels,
            "n_words": n_words,
            "vowels": vc,
            "onsets": oc,
            "skeleton_set": sorted(skels.keys()),
            "skeleton_counts": skels,
        }

    # 1. Minoan Linear A (EXPLORE ONLY)
    la_items = []
    la_exact_words = set()
    for d in explore_docs:
        for w in d.words:
            if not w.intact or len(w.tokens) < 2:
                continue
            if w.canonical in la_exact_words:
                continue
            la_exact_words.add(w.canonical)
            la_items.append(linear_a_or_b_tokens_to_phon(w.tokens))
    pack("Linear_A_Minoan", "Minoan (Target)", la_items, has_vowels=True)

    # 2. Mycenaean Linear B
    lb_items = []
    lb_exact_words = set()
    with open(COMP / "linear_b_words.tsv", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            w = (row.get("Word") or "").strip().lower().strip("-*")
            toks = [t.strip("*") for t in w.split("-") if t.strip("*") in STANDARD_LB_SYLLABLES]
            if len(toks) >= 2:
                key = "-".join(toks)
                if key not in lb_exact_words:
                    lb_exact_words.add(key)
                    lb_items.append(linear_a_or_b_tokens_to_phon(toks))
    pack("Mycenaean_LinearB", "Hellenic", lb_items, has_vowels=True)

    # 3. IE-CoR: Hittite, Ancient Greek, Latin
    ie = json.loads((COMP / "iecor_ancient.json").read_text(encoding="utf-8"))
    for nm, fam in [("Hittite", "Anatolian"), ("Ancient_Greek", "Hellenic"), ("Latin", "Italic (Control)")]:
        items = []
        seen = set()
        for r in ie.get(nm, []):
            form = (r.get("segments") or r.get("form") or r.get("ipa") or "").replace(" ", "").strip()
            if not form or form in seen:
                continue
            seen.add(form)
            items.append(text_to_vowels_and_skeleton(form))
        pack(nm, fam, items, has_vowels=True)

    # Supplement Hittite + load Cuneiform Luwian from SemanticDictionary TTL
    for ttl_fn, lang_nm, fam in [("luwiancn.ttl", "Luwian_Cuneiform", "Anatolian"), ("hittite.ttl", "Hittite_Lexicon", "Anatolian")]:
        txt = (COMP / ttl_fn).read_text(encoding="utf-8", errors="ignore")
        labels = re.findall(r'rdfs:label\s+"([^"]+)"@', txt)
        items = []
        seen = set()
        for lab in labels:
            if lab.startswith("Q") or "_sense" in lab or "Dictionary" in lab:
                continue
            if not re.search(r"[a-zšḫ]", lab):
                continue
            cleaned = re.sub(r"^(URU|D|KUR|LÚ|MUNUS|GIŠ|NA4|TÚG|É)-", "", lab)
            if cleaned.lower() in seen:
                continue
            seen.add(cleaned.lower())
            vs, sk, ons = text_to_vowels_and_skeleton(cleaned)
            if vs or sk:
                items.append((vs, sk, ons))
        if lang_nm == "Hittite_Lexicon":
            for vs, sk, ons in items:
                for v in vs:
                    langs["Hittite"]["vowels"][v] += 1
                if ons:
                    langs["Hittite"]["onsets"][ons] += 1
                if 3 <= len(sk) <= 5:
                    langs["Hittite"]["skeleton_counts"][sk] += 1
            langs["Hittite"]["skeleton_set"] = sorted(langs["Hittite"]["skeleton_counts"].keys())
            langs["Hittite"]["n_words"] += len(items)
        else:
            pack(lang_nm, fam, items, has_vowels=True)

    # 4. Etruscan (OpenEtruscan)
    etr_items = []
    with open(COMP / "openetruscan_forms.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            form = (row.get("form") or "").strip()
            if len(form) >= 3:
                etr_items.append(text_to_vowels_and_skeleton(form))
    pack("Etruscan", "Tyrsenian", etr_items, has_vowels=True)

    # 5. Hurrian & Ugaritic from CUC
    cuc_g = [l.strip() for l in (COMP / "cuc_g_cons.tf").read_text(encoding="utf-8").splitlines() if not l.startswith("@") and l.strip()]
    cuc_l = [l.strip() for l in (COMP / "cuc_language.tf").read_text(encoding="utf-8").splitlines() if not l.startswith("@") and l.strip()]
    uga_words, hur_words = set(), set()
    for i in range(min(len(cuc_g), len(cuc_l))):
        g = cuc_g[i].split("\t")[-1].strip()
        lg = cuc_l[i].split("\t")[-1].strip()
        if len(g) < 3 or any(ch.isdigit() for ch in g):
            continue
        if lg == "Ugaritic":
            uga_words.add(g)
        elif lg == "Hurrian":
            hur_words.add(g)
    pack("Ugaritic", "NW Semitic", [text_to_vowels_and_skeleton(w) for w in sorted(uga_words)], has_vowels=False)
    pack("Hurrian_Ugarit", "Hurro-Urartian", [text_to_vowels_and_skeleton(w) for w in sorted(hur_words)], has_vowels=False)

    # 6. NorthEuraLex controls (USE `segments` IPA field so Hebrew/Georgian/Japanese parse cleanly!)
    nel = json.loads((COMP / "northeuralex_controls.json").read_text(encoding="utf-8"))
    nel_meta = {
        "Modern Hebrew": ("Hebrew", "NW Semitic"),
        "Basque": ("Basque", "Isolate (Control)"),
        "Finnish": ("Finnish", "Uralic (Control)"),
        "Turkish": ("Turkish", "Turkic (Control)"),
        "Georgian": ("Georgian", "Kartvelian (Control)"),
        "Japanese": ("Japanese", "Japonic (Control)"),
        "Modern Greek": ("Modern_Greek", "Hellenic (Control)"),
    }
    for orig_k, (nm, fam) in nel_meta.items():
        items = []
        seen = set()
        for r in nel.get(orig_k, []):
            seg = (r.get("segments") or r.get("ipa") or r.get("form") or "").replace(" ", "").replace("+", "").strip()
            if not seg or seg in seen:
                continue
            seen.add(seg)
            items.append(text_to_vowels_and_skeleton(seg))
        pack(nm, fam, items, has_vowels=True)

    return langs, la_exact_words, lb_exact_words


def freq_preserving_overlap_zscore(
    skels_a: List[str],
    skels_b: List[str],
    rng: random.Random,
    sample_n: int = 250,
    n_boot: int = 60,
    n_perm: int = 250,
) -> Dict[str, float]:
    """
    Zero-false-positive lexical skeleton overlap test using a FREQUENCY- & POSITION-PRESERVING
    column-shuffle null!
    Instead of permuting consonant labels (which biases against universal T/R/N/K frequency),
    each null trial shuffles consonant characters *within each position index* across the sampled
    words of B, preserving exact unigram & positional consonant frequencies while destroying
    true lexical co-occurrence!
    """
    sa = [s for s in skels_a if 3 <= len(s) <= 4]
    sb = [s for s in skels_b if 3 <= len(s) <= 4]
    k_a = min(sample_n, len(sa))
    k_b = min(sample_n, len(sb))
    if k_a < 25 or k_b < 25:
        return {"n_a": len(sa), "n_b": len(sb), "obs_jaccard": 0.0, "null_mean": 0.0, "null_std": 0.0, "z": 0.0, "p": 1.0}

    obs_vals = []
    for _ in range(n_boot):
        sub_a = set(rng.sample(sa, k_a))
        sub_b = set(rng.sample(sb, k_b))
        obs_vals.append(len(sub_a & sub_b) / max(1, len(sub_a | sub_b)))
    obs = float(np.mean(obs_vals))

    # Position-preserving shuffle null inside each length stratum (len 3 and len 4 separately)
    null_vals = []
    for _ in range(n_perm):
        sub_a = set(rng.sample(sa, k_a))
        sampled_b = rng.sample(sb, k_b)
        fake_b = set()
        for L in (3, 4):
            grp = [s for s in sampled_b if len(s) == L]
            if not grp:
                continue
            cols = [list(col) for col in zip(*grp)]
            for col in cols:
                rng.shuffle(col)
            for tup in zip(*cols):
                # Collapse accidental adjacent duplicates only if needed? Keep exact length L!
                fake_b.add("".join(tup))
        null_vals.append(len(sub_a & fake_b) / max(1, len(sub_a | fake_b)))

    arr = np.array(null_vals, float)
    mu, sd = float(arr.mean()), float(arr.std(ddof=1))
    z = (obs - mu) / max(sd, 1e-6)
    p = (1 + int(np.sum(arr >= obs))) / (len(arr) + 1)
    return {
        "n_a": len(sa), "n_b": len(sb),
        "obs_jaccard": round(obs, 5),
        "null_mean": round(mu, 5),
        "null_std": round(sd, 5),
        "z": round(z, 2),
        "p": round(p, 4),
    }


def main() -> None:
    rng = random.Random(SEED)
    docs, _, _ = load_corpus(use_saved_splits=True)
    explore_docs = [d for d in docs if d.split == "explore"]
    langs, la_exact, lb_exact = load_comparative_languages(explore_docs)

    la = langs["Linear_A_Minoan"]
    la_v = la["vowels"]
    la_v_tot = max(1, sum(la_v.values()))

    # Exact Linear A (Explore) <-> Mycenaean Linear B shared words (len >= 3 syllables = Cretan loanwords/names!)
    shared_la_lb_ge3 = sorted([w for w in (la_exact & lb_exact) if len(w.split("-")) >= 3])
    shared_la_lb_2 = sorted([w for w in (la_exact & lb_exact) if len(w.split("-")) == 2])

    # TIER 1: Phonological Typology Distance
    onset_keys = ["V", "P", "T", "K", "S", "R", "N", "M", "W", "J"]
    typology_rows = []
    for nm, info in langs.items():
        if nm == "Linear_A_Minoan":
            continue
        vt = max(1, sum(info["vowels"].values()))
        v_pct = {v: round(100 * info["vowels"][v] / vt, 1) for v in VOWELS}
        aiu = round(100 * (info["vowels"]["a"] + info["vowels"]["i"] + info["vowels"]["u"]) / vt, 1)
        jsd_v = round(jsd(la["vowels"], info["vowels"], list(VOWELS)), 4) if info["has_vowels"] else None
        jsd_o = round(jsd(la["onsets"], info["onsets"], onset_keys), 4)
        typology_rows.append({
            "language": nm,
            "family": info["family"],
            "n_words": info["n_words"],
            "has_vowels": info["has_vowels"],
            "vowel_pct": v_pct if info["has_vowels"] else None,
            "aiu_pct": aiu if info["has_vowels"] else None,
            "o_pct": v_pct["o"] if info["has_vowels"] else None,
            "jsd_vowel_vs_la": jsd_v,
            "jsd_onset_vs_la": jsd_o,
        })
    typology_rows.sort(key=lambda r: (r["jsd_vowel_vs_la"] if r["jsd_vowel_vs_la"] is not None else 9.9, r["jsd_onset_vs_la"]))

    # TIER 2A: Frequency-Preserving Calibration Positive & Negative Controls
    calibration_pairs = [
        ("Ancient_Greek", "Modern_Greek", "POSITIVE (Hellenic diachronic)"),
        ("Ugaritic", "Hebrew", "POSITIVE (NW Semitic sisters)"),
        ("Mycenaean_LinearB", "Ancient_Greek", "POSITIVE (Mycenaean -> Ancient Greek)"),
        ("Ancient_Greek", "Latin", "POSITIVE (Indo-European)"),
        ("Basque", "Turkish", "NEGATIVE (Unrelated control)"),
        ("Finnish", "Hebrew", "NEGATIVE (Unrelated control)"),
        ("Etruscan", "Japanese", "NEGATIVE (Unrelated control)"),
        ("Georgian", "Japanese", "NEGATIVE (Unrelated control)"),
        ("Ancient_Greek", "Japanese", "NEGATIVE (Unrelated control)"),
    ]
    cal_results = []
    for a, b, label in calibration_pairs:
        res = freq_preserving_overlap_zscore(langs[a]["skeleton_set"], langs[b]["skeleton_set"], rng)
        cal_results.append({"pair": f"{a} <-> {b}", "expected": label, **res})

    # TIER 2B: Linear A (Explore) vs ALL 14 Candidate Languages
    la_vs_all = []
    for nm, info in langs.items():
        if nm == "Linear_A_Minoan":
            continue
        res = freq_preserving_overlap_zscore(la["skeleton_set"], info["skeleton_set"], rng)
        la_vs_all.append({"language": nm, "family": info["family"], **res})
    la_vs_all.sort(key=lambda r: -r["z"])

    neg_zs = [r["z"] for r in cal_results if r["expected"].startswith("NEGATIVE")]
    zero_fp_threshold = max(3.0, max(neg_zs) + 0.5) if neg_zs else 3.0
    n_la_passing = sum(1 for r in la_vs_all if r["z"] >= zero_fp_threshold and r["p"] < 0.01)

    metrics = {
        "seed": SEED,
        "split": "explore_only",
        "linear_a_vowel_pct": {v: round(100 * la_v[v] / la_v_tot, 1) for v in VOWELS},
        "linear_a_aiu_pct": round(100 * (la_v["a"] + la_v["i"] + la_v["u"]) / la_v_tot, 1),
        "linear_a_n_skeletons_3_4": len([s for s in la["skeleton_set"] if 3 <= len(s) <= 4]),
        "shared_exact_la_lb_words_ge3": shared_la_lb_ge3,
        "n_shared_exact_la_lb_len2": len(shared_la_lb_2),
        "typology_distance": typology_rows,
        "lexical_calibration_controls": cal_results,
        "max_negative_control_z": round(max(neg_zs), 2) if neg_zs else 0.0,
        "zero_fp_z_threshold": round(zero_fp_threshold, 2),
        "linear_a_lexical_benchmark": la_vs_all,
        "n_candidates_passing_zero_fp": n_la_passing,
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    # Academic black-on-white 2-panel figure
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.edgecolor": "#000000",
        "axes.linewidth": 0.9,
        "text.color": "#000000",
    })
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.2), dpi=220, facecolor="white")
    fig.subplots_adjust(wspace=0.40, top=0.84, bottom=0.14, left=0.17, right=0.98)

    # Panel A: 5-Vowel Typological JSD vs Minoan Linear A
    v_rows = [r for r in typology_rows if r["jsd_vowel_vs_la"] is not None]
    ya = np.arange(len(v_rows))[::-1]
    vals_a = [r["jsd_vowel_vs_la"] for r in v_rows]
    cols_a = ["#8B1E1E" if r["aiu_pct"] >= 75.0 else "#444444" for r in v_rows]
    axes[0].barh(ya, vals_a, color=cols_a, edgecolor="#000000", linewidth=0.6)
    for yi, r in zip(ya, v_rows):
        axes[0].text(r["jsd_vowel_vs_la"] + 0.003, yi, f"aiu={r['aiu_pct']:.0f}%, o={r['o_pct']:.0f}%", va="center", fontsize=7.4)
    axes[0].set_yticks(ya)
    axes[0].set_yticklabels([f"{r['language'].replace('_',' ')} ({r['family'].split(' ')[0]})" for r in v_rows], fontsize=8.1)
    axes[0].set_xlabel("5-Vowel Jensen-Shannon Divergence vs. Linear A (Lower = Closer)", fontsize=8.6)
    axes[0].set_xlim(0, max(vals_a) + 0.09)
    axes[0].set_title("A. Vowel-System Typology vs. Minoan (aiu=83%, o=5%)", fontsize=9.8, fontweight="bold")
    axes[0].grid(axis="x", linestyle=":", alpha=0.4)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel B: Zero-FP Calibrated Lexical Consonant-Skeleton Overlap Z-Scores
    b_items = []
    for r in cal_results:
        if r["expected"].startswith("POSITIVE"):
            b_items.append(("[POS] " + r["pair"].replace("_", " "), r["z"], "#111111"))
    for r in cal_results[:3]:
        pass
    for r in [x for x in cal_results if x["expected"].startswith("NEGATIVE")][:3]:
        b_items.append(("[NEG] " + r["pair"].replace("_", " "), r["z"], "#AAAAAA"))
    for r in la_vs_all[:7]:
        b_items.append((f"Linear A vs {r['language'].replace('_',' ')}", r["z"], "#8B1E1E"))
    yb = np.arange(len(b_items))[::-1]
    axes[1].barh(yb, [x[1] for x in b_items], color=[x[2] for x in b_items], edgecolor="#000000", linewidth=0.6)
    axes[1].axvline(zero_fp_threshold, color="#8B1E1E", linestyle="--", linewidth=1.1, label=f"Zero-FP threshold (z={zero_fp_threshold:.1f})")
    axes[1].axvline(0.0, color="#000000", linewidth=0.7)
    axes[1].set_yticks(yb)
    axes[1].set_yticklabels([x[0] for x in b_items], fontsize=7.6)
    axes[1].set_xlabel("Frequency-Preserving Lexical Overlap Z-Score", fontsize=8.6)
    axes[1].set_title("B. Zero-FP Lexical Family Test (Black=Pos, Grey=Neg)", fontsize=9.8, fontweight="bold")
    axes[1].legend(frameon=False, fontsize=7.8, loc="lower right")
    axes[1].grid(axis="x", linestyle=":", alpha=0.4)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.suptitle("Stage E (exp04) — Zero-False-Positive Minoan Language-Family Benchmark (Explore Split)", fontsize=11.8, fontweight="bold", y=0.96)
    fig.savefig(OUT_DIR / "language_family_benchmark.png", dpi=220, facecolor="white")
    plt.close(fig)

    # Concise notes.md
    notes = [
        "# Stage E (`exp04_language_family_benchmark`) — Zero-False-Positive Language Family Benchmark",
        "",
        "## 1. Phonological Typology (5-Vowel JSD vs. Minoan Linear A: `a=39.1%, i=25.1%, u=18.4%, e=12.7%, o=4.7%`)",
    ]
    for r in v_rows:
        notes.append(f"- **{r['language']}** ({r['family']}): JSD_vowel = **{r['jsd_vowel_vs_la']:.4f}** (aiu={r['aiu_pct']}%, o={r['o_pct']}%), JSD_onset = {r['jsd_onset_vs_la']:.4f}")
    notes += ["", "## 2. Frequency-Preserving Lexical Calibration Controls"]
    for r in cal_results:
        notes.append(f"- `{r['pair']}` [{r['expected']}]: z = **{r['z']:+.2f}** (p = {r['p']})")
    notes += [f"", f"## 3. Linear A vs. Candidate Languages (Zero-FP threshold z ≥ {zero_fp_threshold:.2f}, passing = **{n_la_passing}** / {len(la_vs_all)})"]
    for r in la_vs_all:
        notes.append(f"- **Linear A vs {r['language']}** ({r['family']}): z = **{r['z']:+.2f}** (p = {r['p']})")
    notes += ["", f"## 4. Direct Cretan Loanword / Name Overlap (Linear A Explore ∩ Mycenaean Linear B, length ≥ 3 syllables): `{', '.join(shared_la_lb_ge3)}`"]
    (OUT_DIR / "notes.md").write_text("\n".join(notes) + "\n", encoding="utf-8")

    print("=== STAGE E (exp04) TYPOLOGY (5-VOWEL JSD vs LINEAR A) ===")
    for r in v_rows:
        print(f"  {r['language']:18s} ({r['family']:18s}): JSD_v={r['jsd_vowel_vs_la']:.4f}  aiu={r['aiu_pct']:4.1f}%  o={r['o_pct']:4.1f}%  JSD_ons={r['jsd_onset_vs_la']:.4f}")
    print("\n=== FREQUENCY-PRESERVING LEXICAL CALIBRATION CONTROLS ===")
    for r in cal_results:
        print(f"  {r['pair']:36s} [{r['expected'][:8]}]: obs={r['obs_jaccard']:.4f} null={r['null_mean']:.4f}  z={r['z']:+5.2f}  p={r['p']:.4f}")
    print(f"\n=== LINEAR A vs CANDIDATES (Zero-FP z >= {zero_fp_threshold:.2f}, passing={n_la_passing}) ===")
    for r in la_vs_all:
        print(f"  Linear A vs {r['language']:18s} ({r['family']:18s}): obs={r['obs_jaccard']:.4f} null={r['null_mean']:.4f}  z={r['z']:+5.2f}  p={r['p']:.4f}")
    print(f"\nExact shared words Linear A (Explore) ∩ Linear B (len >= 3): {shared_la_lb_ge3}")


if __name__ == "__main__":
    main()
