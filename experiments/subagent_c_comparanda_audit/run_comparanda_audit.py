"""
Specialist Subagent C — Linear A Comparanda, Typology & Calibrated Lexical Audit.

Strict Constraints:
- Uses ONLY Linear A documents where doc.split == "explore" (blind holdout untouched).
- Deterministic runs (SEED = 20261213).
- Writes outputs ONLY inside experiments/subagent_c_comparanda_audit/.
"""

from __future__ import annotations

import csv
import json
import math
import pathlib
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from numba import njit, prange

# Add LinearA/src to import path
ROOT = pathlib.Path(r"D:\Dev\BYBLOS\LinearA")
sys.path.insert(0, str(ROOT / "src"))

from lineara_corpus import load_corpus, get_syllable_cv, SEED  # noqa: E402

COMP_DIR = ROOT / "data" / "external" / "comparanda"
OUT_DIR = ROOT / "experiments" / "subagent_c_comparanda_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

assert SEED == 20261213, f"Expected SEED=20261213, got {SEED}"

# ---------------------------------------------------------------------------
# Phonological normalization helpers
# ---------------------------------------------------------------------------

VOWELS_5 = ("a", "e", "i", "o", "u")

IPA_VOWEL_MAP: Dict[str, str] = {
    "a": "a", "ɑ": "a", "ɐ": "a", "ɒ": "a", "ä": "a", "ā": "a", "á": "a", "à": "a", "â": "a", "ã": "a", "ă": "a",
    "e": "e", "ɛ": "e", "æ": "e", "ə": "e", "ɜ": "e", "ē": "e", "é": "e", "è": "e", "ê": "e", "ë": "e", "ĕ": "e", "ě": "e",
    "i": "i", "ɪ": "i", "ɨ": "i", "ī": "i", "í": "i", "ì": "i", "î": "i", "ï": "i", "ĭ": "i",
    "o": "o", "ɔ": "o", "ø": "o", "œ": "o", "ɵ": "o", "ō": "o", "ó": "o", "ò": "o", "ô": "o", "õ": "o", "ö": "o", "ŏ": "o",
    "u": "u", "ʊ": "u", "ɯ": "u", "y": "u", "ʏ": "u", "ʉ": "u", "ū": "u", "ú": "u", "ù": "u", "û": "u", "ü": "u", "ŭ": "u", "ý": "u", "ỹ": "u",
}

# Coarse Aegean/Linear-B-style consonant neutralization (for apples-to-apples lexical test)
CONS_NEUT_MAP: Dict[str, str] = {
    # Labials
    "p": "p", "b": "p", "f": "p", "v": "p", "β": "p", "ɸ": "p", "ʋ": "w",
    # Coronals / dentals
    "t": "t", "d": "t", "θ": "t", "ð": "t", "ṭ": "t", "ṯ": "t", "ḏ": "t", "ɖ": "t", "ʈ": "t",
    # Velars / uvulars / labiovelars
    "k": "k", "g": "k", "ɡ": "k", "q": "k", "x": "k", "χ": "k", "ɣ": "k", "ʁ": "k", "c": "k", "ḫ": "k", "ḥ": "k", "ġ": "k", "ḳ": "k", "ḵ": "k", "ẖ": "k",
    # Sibilants / affricates
    "s": "s", "z": "s", "ʃ": "s", "ʒ": "s", "ʂ": "s", "ʐ": "s", "ɕ": "s", "ʑ": "s", "š": "s", "ś": "s", "ṣ": "s", "ç": "s", "č": "s", "ž": "s", "ǰ": "s",
    # Nasals
    "m": "m", "ɱ": "m",
    "n": "n", "ŋ": "n", "ɲ": "n", "ɳ": "n", "ɴ": "n",
    # Liquids (Linear A/B merge r/l!)
    "r": "r", "l": "r", "ɾ": "r", "ɽ": "r", "ɹ": "r", "ʀ": "r", "ʎ": "r", "ɭ": "r", "ł": "r", "ṙ": "r", "ṛ": "r",
    # Glides
    "w": "w", "u̯": "w",
    "j": "j", "y": "j", "i̯": "j",
    # Laryngeals / glottals (dropped in AEGEAN CV neutralization, kept separately in abjad consonant skeleton)
    "h": "", "ʔ": "", "ʕ": "", "ʿ": "", "ʾ": "", "ꜣ": "", "ꜥ": "",
}

# For consonantal abjad skeleton (keeps laryngeals/glottals mapped cleanly or dropped consistently)
ABJAD_CONS_MAP: Dict[str, str] = dict(CONS_NEUT_MAP)
ABJAD_CONS_MAP.update({
    "h": "h", "ʔ": "", "ʾ": "", "ʕ": "", "ʿ": "", "ꜣ": "", "ꜥ": "",
    "ḫ": "k", "ḥ": "h", "ẖ": "k", "ġ": "k",
    "d": "t", "t": "t", "ṭ": "t", "ṯ": "t", "ḏ": "t",
    "p": "p", "b": "p", "f": "p", "v": "p",
    "k": "k", "g": "k", "q": "k",
    "s": "s", "š": "s", "ś": "s", "ṣ": "s", "z": "s",
    "r": "r", "l": "r",
    "m": "m", "n": "n", "w": "w", "j": "j", "y": "j",
})

# Hebrew script -> Latin consonantal transliteration for Phoenician KAI 26
HEBREW_TO_LATIN: Dict[str, str] = {
    "א": "ʾ", "ב": "b", "ג": "g", "ד": "d", "ה": "h", "ו": "w", "ז": "z",
    "ח": "ḥ", "ט": "ṭ", "י": "y", "כ": "k", "ך": "k", "ל": "l", "מ": "m",
    "ם": "m", "נ": "n", "ן": "n", "ס": "s", "ע": "ʿ", "פ": "p", "ף": "p",
    "צ": "ṣ", "ץ": "ṣ", "ק": "q", "ר": "r", "ש": "š", "ת": "t",
}


def strip_diacritics_keep_special(ch: str) -> str:
    """Normalize a single character while preserving special IPA/translit letters."""
    if ch in IPA_VOWEL_MAP or ch in CONS_NEUT_MAP:
        return ch
    decomp = unicodedata.normalize("NFD", ch)
    base = "".join(c for c in decomp if unicodedata.category(c) != "Mn")
    return base.lower() if base else ""


def parse_ipa_segments(seg_str: str) -> List[Tuple[str, str]]:
    """
    Parse space-separated IPA segments into list of (kind, symbol) where kind in {'V', 'C'}.
    V symbols are in {'a','e','i','o','u'}.
    C symbols are simplified base IPA consonants (preserving voicing/place for typology, neutralized later).
    """
    out: List[Tuple[str, str]] = []
    for raw_tok in seg_str.strip().split():
        if raw_tok in ("+", "-", "#", "."):
            continue
        # Handle non-syllabic glides i̯, u̯
        if "̯" in raw_tok:
            base = raw_tok.replace("̯", "")[0].lower()
            if base in ("i", "ɪ", "e"):
                out.append(("C", "j"))
                continue
            elif base in ("u", "ʊ", "o"):
                out.append(("C", "w"))
                continue
        # Remove length/stress/diacritic modifiers
        tok = raw_tok.replace("ː", "").replace("ʰ", "").replace("ʷ", "").replace("ʲ", "").replace("ˀ", "").replace("ˠ", "")
        tok = tok.replace("'", "").replace("ˈ", "").replace("ˌ", "").replace("+", "")
        if not tok:
            continue
        # Handle affricates ts, dz, tʃ, dʒ, pf, ks
        if tok.startswith(("ts", "dz", "tʃ", "dʒ", "tɕ", "dʑ")):
            out.append(("C", "s"))
            continue
        # Check first base character
        ch = tok[0].lower()
        if ch in IPA_VOWEL_MAP:
            out.append(("V", IPA_VOWEL_MAP[ch]))
            continue
        ch_stripped = strip_diacritics_keep_special(ch)
        if ch_stripped in IPA_VOWEL_MAP:
            out.append(("V", IPA_VOWEL_MAP[ch_stripped]))
            continue
        if ch in CONS_NEUT_MAP:
            out.append(("C", ch))
            continue
        if ch_stripped in CONS_NEUT_MAP:
            out.append(("C", ch_stripped))
            continue
        if ch_stripped.isalpha():
            out.append(("C", ch_stripped))
    return out


def parse_ortho_string(form: str, lang_hint: str = "") -> List[Tuple[str, str]]:
    """
    Parse transliterated/orthographic vocalized forms (Hittite IE-CoR, Albanian, Etruscan)
    into (kind, symbol) sequence.
    """
    s = form.strip().lower()
    # Handle slash alternants in Hittite (take first clean stem)
    if "/" in s:
        s = s.split("/")[0].strip()
    if "," in s:
        s = s.split(",")[0].strip()
    if "≠" in s:
        s = s.split("≠")[0].strip()
    # Remove parenthetical optional segments and editorial marks
    s = re.sub(r"\([^)]*\)", "", s)
    s = s.replace("*", "").replace("-", "").replace(" ", "")
    # Handle glides u̯, i̯
    s = s.replace("u̯", "w").replace("i̯", "j")
    # Handle Etruscan digraphs/letters & Greek/Albanian digraphs
    if lang_hint == "etruscan":
        s = s.replace("θ", "t").replace("φ", "p").replace("χ", "k").replace("ś", "s")
    if lang_hint == "albanian":
        s = s.replace("ë", "e").replace("y", "u")
    if lang_hint == "hittite":
        s = s.replace("š", "s").replace("ḫ", "k")

    out: List[Tuple[str, str]] = []
    i = 0
    while i < len(s):
        ch = s[i]
        # Skip combining marks
        if unicodedata.category(ch) == "Mn":
            i += 1
            continue
        if ch in IPA_VOWEL_MAP:
            # Avoid treating 'y' as vowel in Hittite/Luwian where y = glide j
            if ch == "y" and lang_hint in ("hittite", "luwian", "etruscan"):
                out.append(("C", "j"))
            else:
                out.append(("V", IPA_VOWEL_MAP[ch]))
            i += 1
            continue
        ch2 = strip_diacritics_keep_special(ch)
        if ch2 in IPA_VOWEL_MAP:
            if ch2 == "y" and lang_hint in ("hittite", "luwian", "etruscan"):
                out.append(("C", "j"))
            else:
                out.append(("V", IPA_VOWEL_MAP[ch2]))
        elif ch in CONS_NEUT_MAP:
            out.append(("C", ch))
        elif ch2 in CONS_NEUT_MAP:
            out.append(("C", ch2))
        elif ch2.isalpha():
            out.append(("C", ch2))
        i += 1
    return out


def parse_cuneiform_syllabic(translit: str) -> List[Tuple[str, str]]:
    """
    Convert Hittite / Cuneiform Luwian hyphenated syllabic transliteration
    (e.g., 'pa-ra-a', 'ki-is', 'mi-im-ma', 'ku-ku-pa-la-a-tar', 'Ta-ku-uš-na')
    into phonological (kind, symbol) sequence by collapsing cuneiform plene V-V
    and CV-VC orthographic conventions!
    """
    s = re.sub(r"^(?:URU|D|GIŠ|LÚ|MUNUS|KUR|ÍD|NA₄|TÚG|DUG|UZU|É|KUŠ|MÍ|LUGAL)-", "", translit.strip())
    # Remove subscript digits ₂, ₃, etc.
    s = re.sub(r"[₀-₉\d]", "", s)
    parts = [p.lower() for p in s.split("-") if p.strip()]
    # Collapse plene vowels across hyphen boundaries: CV1 + V1 -> CV1; CV1 + V1C -> CV1C
    merged = ""
    for p in parts:
        p_norm = p.replace("š", "s").replace("ḫ", "k").replace("sz", "s").replace("y", "j")
        p_norm = "".join(
            IPA_VOWEL_MAP.get(c, strip_diacritics_keep_special(c))
            for c in p_norm
            if unicodedata.category(c) != "Mn"
        )
        if not p_norm:
            continue
        if merged and merged[-1] in VOWELS_5 and p_norm[0] == merged[-1]:
            merged += p_norm[1:]
        else:
            merged += p_norm
    return parse_ortho_string(merged, lang_hint="hittite")


def syllabify_phonemes(seq: List[Tuple[str, str]]) -> List[str]:
    """
    Syllabify a sequence of (kind, sym) using Maximal Onset Principle:
    - Each vowel nucleus V anchors one syllable.
    - Intervocalic consonants C1..Cm split as coda (C1..Cm-1) + onset (Cm)
      (keeping 1 onset consonant; if m==0, V-V hiatus).
    Returns list of syllable strings (e.g., ['ka', 'r', 'pos'] -> ['kar', 'pos']).
    """
    vowel_idxs = [idx for idx, (k, _) in enumerate(seq) if k == "V"]
    if not vowel_idxs:
        return []
    sylls: List[str] = []
    start = 0
    for n_idx, v_pos in enumerate(vowel_idxs):
        if n_idx == len(vowel_idxs) - 1:
            end = len(seq)
        else:
            next_v = vowel_idxs[n_idx + 1]
            inter_c = next_v - v_pos - 1
            if inter_c == 0:
                end = v_pos + 1
            elif inter_c == 1:
                end = v_pos + 1  # V-CV (open syllable!)
            else:
                # Split cluster: keep 1 consonant as onset for next syllable (VC-CV)
                end = next_v - 1
        syl = "".join(sym for _, sym in seq[start:end])
        sylls.append(syl)
        start = end
    return sylls


def is_open_syllable(syl: str) -> bool:
    return len(syl) > 0 and syl[-1] in VOWELS_5


def to_aegean_cv_string(seq: List[Tuple[str, str]], drop_final_coda: bool = True) -> str:
    """
    Project a phonemic word into an Aegean Linear-A/B-normalized phonological string:
    - Neutralize consonants via CONS_NEUT_MAP (p/b/ph->p, t/d/th->t, k/g/kh->k, r/l->r, s/z/sh->s, drop h/glottals)
    - If drop_final_coda=True (for non-syllabary alphabetic/IPA corpora), apply the Ventris-Chadwick
      Linear B orthographic projection: drop syllable-final r/l/n/m/s codas before another consonant
      and word-finally (e.g., karpos -> kapo, anemos -> anemo, arguros -> akuro, derma -> tema).
    - Collapse consecutive identical consonants (geminates).
    """
    toks: List[Tuple[str, str]] = []
    for k, sym in seq:
        if k == "V":
            toks.append(("V", sym))
        else:
            ns = CONS_NEUT_MAP.get(sym, sym)
            if not ns:
                continue
            if toks and toks[-1] == ("C", ns):
                continue
            toks.append(("C", ns))
    if drop_final_coda:
        # Drop syllable-final liquids/nasals/sibilants (r, n, m, s) immediately before another consonant
        filtered: List[Tuple[str, str]] = []
        for idx, (k, sym) in enumerate(toks):
            if (
                k == "C"
                and sym in ("r", "n", "m", "s")
                and idx > 0
                and toks[idx - 1][0] == "V"
                and idx + 1 < len(toks)
                and toks[idx + 1][0] == "C"
            ):
                continue
            filtered.append((k, sym))
        toks = filtered
        # Drop word-final coda consonant(s) if preceded by at least one vowel
        while len(toks) >= 2 and toks[-1][0] == "C" and any(k == "V" for k, _ in toks[:-1]):
            toks.pop()
    return "".join(sym for _, sym in toks)


def to_consonant_skeleton(seq: List[Tuple[str, str]]) -> str:
    """Extract normalized consonant skeleton (collapsing adjacent identical consonants)."""
    out: List[str] = []
    for k, sym in seq:
        if k == "C":
            ns = ABJAD_CONS_MAP.get(sym, sym)
            if not ns or ns == "h":
                # Drop weak h/glottals for uniform cross-script comparison
                continue
            if out and out[-1] == ns:
                continue
            out.append(ns)
    return "".join(out)


# ---------------------------------------------------------------------------
# Corpus Data Structure & Loaders
# ---------------------------------------------------------------------------

class CorpusData:
    def __init__(
        self,
        name: str,
        family: str,
        script_type: str,  # 'syllabary', 'vocalized', 'abjad', 'undeciphered_pua'
        words_sylls: List[List[str]],
        words_phon: List[List[Tuple[str, str]]],
        words_aegean: List[str],
        words_cons: List[str],
        initial_vowel_flags: List[bool],
        raw_forms: List[str],
        extra: Optional[Dict[str, Any]] = None,
    ):
        self.name = name
        self.family = family
        self.script_type = script_type
        self.words_sylls = words_sylls
        self.words_phon = words_phon
        self.words_aegean = words_aegean
        self.words_cons = words_cons
        self.initial_vowel_flags = initial_vowel_flags
        self.raw_forms = raw_forms
        self.extra = extra or {}


def load_lineara_explore() -> Tuple[CorpusData, Dict[str, Any]]:
    """Load ONLY Explore split documents from src/lineara_corpus.py."""
    docs, signs, _ = load_corpus(use_saved_splits=True)
    exp_docs = [d for d in docs if d.split == "explore"]
    # Blind discipline check
    assert len(exp_docs) > 0
    assert all(d.split == "explore" for d in exp_docs)

    all_intact = [w for d in exp_docs for w in d.words if w.intact]
    unique_map = {}
    for w in all_intact:
        if w.canonical not in unique_map:
            unique_map[w.canonical] = w
    unique_all = [unique_map[k] for k in sorted(unique_map.keys())]

    # Exclude 1-syllable standalone signs/abbreviations and >10-syllable unsegmented continuous inscriptions
    # for core word-level typology/lexicon, while recording exact counts for full transparency
    unseg_long = [w.canonical for w in unique_all if len(w.tokens) > 10]
    unique_clean = [w for w in unique_all if 1 <= len(w.tokens) <= 10]

    words_sylls: List[List[str]] = []
    words_phon: List[List[Tuple[str, str]]] = []
    words_aegean: List[str] = []
    words_cons: List[str] = []
    init_v_flags: List[bool] = []
    raw_forms: List[str] = []

    # Detailed vowel diagnostics (all tokens, all types, complete 5-vowel series!)
    complete_series_cs = ("", "k", "p", "r", "t")
    vowel_type_all = Counter()
    vowel_tok_all = Counter()
    vowel_type_complete = Counter()
    vowel_tok_complete = Counter()
    vowel_by_series = {c: Counter() for c in complete_series_cs}

    for w in all_intact:
        if len(w.tokens) > 10:
            continue
        for tok in w.tokens:
            cv = get_syllable_cv(tok)
            if cv:
                c, v = cv
                vowel_tok_all[v] += 1
                if c in complete_series_cs:
                    vowel_tok_complete[v] += 1

    for w in unique_clean:
        sylls = list(w.tokens)
        phon: List[Tuple[str, str]] = []
        all_known = True
        for tok in sylls:
            cv = get_syllable_cv(tok)
            if cv:
                c, v = cv
                vowel_type_all[v] += 1
                if c in complete_series_cs:
                    vowel_type_complete[v] += 1
                    vowel_by_series[c][v] += 1
                for ch in c:
                    phon.append(("C", ch))
                phon.append(("V", v))
            else:
                all_known = False

        words_sylls.append(sylls)
        words_phon.append(phon)
        # For lexical matching, keep clean phonemic string if at least 2 known syllables and no unknown inside
        if all_known and phon:
            words_aegean.append(to_aegean_cv_string(phon, drop_final_coda=False))
            words_cons.append(to_consonant_skeleton(phon))
        else:
            words_aegean.append("")
            words_cons.append("")
        first_cv = get_syllable_cv(sylls[0])
        init_v_flags.append(bool(first_cv is not None and first_cv[0] == ""))
        raw_forms.append(w.canonical)

    diag = {
        "n_explore_docs": len(exp_docs),
        "n_intact_tokens": len(all_intact),
        "n_unique_intact_all": len(unique_all),
        "n_unique_clean_le10": len(unique_clean),
        "n_unique_ge2_sylls": sum(1 for s in words_sylls if len(s) >= 2),
        "n_fully_readable_lb": sum(1 for a in words_aegean if a),
        "excluded_unsegmented_gt10": unseg_long,
        "vowel_type_all": {v: vowel_type_all[v] for v in VOWELS_5},
        "vowel_token_all": {v: vowel_tok_all[v] for v in VOWELS_5},
        "vowel_type_complete_series": {v: vowel_type_complete[v] for v in VOWELS_5},
        "vowel_token_complete_series": {v: vowel_tok_complete[v] for v in VOWELS_5},
        "vowel_by_complete_series": {
            (c if c else "V"): {v: vowel_by_series[c][v] for v in VOWELS_5}
            for c in complete_series_cs
        },
    }

    corp = CorpusData(
        name="Minoan_LinearA_Explore",
        family="Minoan (Linear A)",
        script_type="syllabary",
        words_sylls=words_sylls,
        words_phon=words_phon,
        words_aegean=words_aegean,
        words_cons=words_cons,
        initial_vowel_flags=init_v_flags,
        raw_forms=raw_forms,
        extra=diag,
    )
    return corp, diag


def load_linear_b(subset: str = "common") -> Tuple[CorpusData, Dict[str, Any]]:
    """Load Mycenaean Greek from linear_b_words.tsv."""
    with (COMP_DIR / "linear_b_words.tsv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    seen = set()
    words_sylls: List[List[str]] = []
    words_phon: List[List[Tuple[str, str]]] = []
    words_aegean: List[str] = []
    words_cons: List[str] = []
    init_v_flags: List[bool] = []
    raw_forms: List[str] = []

    complete_series_cs = ("", "k", "p", "r", "t")
    vowel_complete = Counter()

    for r in rows:
        wtype = r["Word_Type"].strip()
        if subset == "common" and wtype != "common":
            continue
        if subset == "names" and wtype not in ("anthroponym", "toponym"):
            continue
        wraw = r["Word"].strip().lower()
        # Skip fragmented entries starting/ending with '-' or '*'
        if wraw.startswith("-") or wraw.endswith("*") or wraw.endswith("-"):
            continue
        parts = [p.strip() for p in wraw.split("-") if p.strip()]
        if not parts or len(parts) > 10:
            continue
        key = "-".join(parts)
        if key in seen:
            continue
        seen.add(key)

        phon: List[Tuple[str, str]] = []
        all_known = True
        for p in parts:
            # Normalize subscript numerals like ro₂ -> ro2
            p_clean = p.replace("₂", "2").replace("₃", "3")
            cv = get_syllable_cv(p_clean)
            if cv:
                c, v = cv
                if c in complete_series_cs:
                    vowel_complete[v] += 1
                for ch in c:
                    phon.append(("C", ch))
                phon.append(("V", v))
            else:
                all_known = False
        if not phon:
            continue
        words_sylls.append(parts)
        words_phon.append(phon)
        if all_known:
            words_aegean.append(to_aegean_cv_string(phon, drop_final_coda=False))
            words_cons.append(to_consonant_skeleton(phon))
        else:
            words_aegean.append("")
            words_cons.append("")
        first_cv = get_syllable_cv(parts[0].replace("₂", "2").replace("₃", "3"))
        init_v_flags.append(bool(first_cv is not None and first_cv[0] == ""))
        raw_forms.append(key)

    label = {"common": "Mycenaean_LB_Common", "all": "Mycenaean_LB_All", "names": "Mycenaean_LB_Names"}[subset]
    corp = CorpusData(
        name=label,
        family="Hellenic (Mycenaean)",
        script_type="syllabary",
        words_sylls=words_sylls,
        words_phon=words_phon,
        words_aegean=words_aegean,
        words_cons=words_cons,
        initial_vowel_flags=init_v_flags,
        raw_forms=raw_forms,
        extra={"vowel_complete_series": {v: vowel_complete[v] for v in VOWELS_5}},
    )
    return corp, {"vowel_complete_series": {v: vowel_complete[v] for v in VOWELS_5}}


def build_vocalized_corpus(
    name: str,
    family: str,
    raw_items: List[Tuple[str, List[Tuple[str, str]]]],
) -> CorpusData:
    seen = set()
    words_sylls: List[List[str]] = []
    words_phon: List[List[Tuple[str, str]]] = []
    words_aegean: List[str] = []
    words_cons: List[str] = []
    init_v_flags: List[bool] = []
    raw_forms: List[str] = []

    for raw, phon in raw_items:
        if not phon:
            continue
        sylls = syllabify_phonemes(phon)
        if not sylls or len(sylls) > 10:
            continue
        key = "".join(sym for _, sym in phon)
        if key in seen:
            continue
        seen.add(key)
        words_sylls.append(sylls)
        words_phon.append(phon)
        words_aegean.append(to_aegean_cv_string(phon, drop_final_coda=True))
        words_cons.append(to_consonant_skeleton(phon))
        init_v_flags.append(phon[0][0] == "V")
        raw_forms.append(raw)

    return CorpusData(
        name=name,
        family=family,
        script_type="vocalized",
        words_sylls=words_sylls,
        words_phon=words_phon,
        words_aegean=words_aegean,
        words_cons=words_cons,
        initial_vowel_flags=init_v_flags,
        raw_forms=raw_forms,
    )


def load_iecor_corpora() -> Dict[str, CorpusData]:
    ie = json.loads((COMP_DIR / "iecor_ancient.json").read_text(encoding="utf-8"))
    fam_map = {
        "Ancient_Greek": ("Ancient_Greek", "Hellenic"),
        "Hittite": ("Hittite_IE", "Anatolian"),
        "Latin": ("Latin", "Italic"),
        "Classical_Armenian": ("Classical_Armenian", "Armenian"),
        "Albanian": ("Albanian", "Albanian"),
        "Mycenaean_Greek": ("Mycenaean_IE", "Hellenic (Mycenaean)"),
    }
    res: Dict[str, CorpusData] = {}
    for k, (cname, fam) in fam_map.items():
        items = []
        for entry in ie[k]:
            form = entry.get("form", "").strip()
            segs = entry.get("segments", "").strip()
            if segs:
                phon = parse_ipa_segments(segs)
            else:
                hint = "hittite" if k == "Hittite" else ("albanian" if k == "Albanian" else "")
                phon = parse_ortho_string(form, lang_hint=hint)
            if phon:
                items.append((form, phon))
        res[cname] = build_vocalized_corpus(cname, fam, items)
    return res


def load_anatolian_ttl() -> Tuple[CorpusData, CorpusData, CorpusData]:
    def read_ttl(fname: str, cname: str, fam: str) -> Tuple[CorpusData, List[Tuple[str, List[Tuple[str, str]]]]]:
        txt = (COMP_DIR / fname).read_text(encoding="utf-8")
        translits = re.findall(r'<http://www\.isocat\.org/datcat/transliteration>\s+"([^"]+)"', txt)
        items = []
        for t in translits:
            t2 = re.sub(r"^(?:URU|D|GIŠ|LÚ|MUNUS|KUR|ÍD|NA₄|TÚG|DUG|UZU|É|KUŠ|MÍ|LUGAL)-", "", t.strip())
            if any(c.islower() for c in t2) and not re.match(r"^[A-Z₀-₉\-\s]+$", t2):
                phon = parse_cuneiform_syllabic(t2)
                if phon:
                    items.append((t2, phon))
        return build_vocalized_corpus(cname, fam, items), items

    hit_ttl, hit_items = read_ttl("hittite.ttl", "Hittite_TTL", "Anatolian")
    luw_ttl, luw_items = read_ttl("luwiancn.ttl", "Luwian_TTL", "Anatolian")

    # Also build combined Anatolian (Hittite IE-CoR + Hittite TTL + Luwian TTL)
    ie = json.loads((COMP_DIR / "iecor_ancient.json").read_text(encoding="utf-8"))
    ie_hit_items = [
        (e["form"], parse_ortho_string(e["form"], lang_hint="hittite"))
        for e in ie["Hittite"]
    ]
    anat_combined = build_vocalized_corpus(
        "Anatolian_Combined",
        "Anatolian (Hittite+Luwian)",
        ie_hit_items + hit_items + luw_items,
    )
    return hit_ttl, luw_ttl, anat_combined


def load_etruscan() -> CorpusData:
    with (COMP_DIR / "openetruscan_forms.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    items = []
    for r in rows:
        form = r["form"].strip().lower()
        if not (2 <= len(form) <= 15):
            continue
        # Exclude abecedaria strings
        if form.startswith("acevz") or form.startswith("abgde"):
            continue
        phon = parse_ortho_string(form, lang_hint="etruscan")
        if phon:
            items.append((form, phon))
    return build_vocalized_corpus("Etruscan", "Tyrsenian", items)


def load_northeuralex() -> Dict[str, CorpusData]:
    ne = json.loads((COMP_DIR / "northeuralex_controls.json").read_text(encoding="utf-8"))
    fam_map = {
        "Basque": ("Basque", "Vasconic (NegCtrl)"),
        "Finnish": ("Finnish", "Uralic (NegCtrl)"),
        "Turkish": ("Turkish", "Turkic"),
        "Georgian": ("Georgian", "Kartvelian"),
        "Modern Hebrew": ("Modern_Hebrew", "Semitic (Vocalized)"),
        "Japanese": ("Japanese", "Japonic (NegCtrl)"),
        "Modern Greek": ("Modern_Greek", "Hellenic (PosCtrl)"),
    }
    res: Dict[str, CorpusData] = {}
    for k, (cname, fam) in fam_map.items():
        items = []
        for entry in ne[k]:
            segs = entry.get("segments", "").strip()
            phon = parse_ipa_segments(segs)
            if phon:
                items.append((entry.get("ipa", entry.get("form", "")), phon))
        res[cname] = build_vocalized_corpus(cname, fam, items)
    return res


def parse_tf_file(path: pathlib.Path) -> Dict[int, str]:
    res: Dict[int, str] = {}
    cur = 0
    in_body = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if not in_body:
            if line.strip() == "":
                in_body = True
            continue
        if "\t" in line:
            k, v = line.split("\t", 1)
            cur = int(k)
            res[cur] = v
        else:
            cur += 1
            if line:
                res[cur] = line
    return res


def load_cuc_abjads() -> Dict[str, CorpusData]:
    cuc_lang = parse_tf_file(COMP_DIR / "cuc_language.tf")
    cuc_cons = parse_tf_file(COMP_DIR / "cuc_g_cons.tf")
    by_lang: Dict[str, List[str]] = defaultdict(list)
    for node, lang in cuc_lang.items():
        w = cuc_cons.get(node, "").strip()
        if not w or "x" in w:
            continue
        by_lang[lang].append(w)

    res: Dict[str, CorpusData] = {}
    for lang, cname, fam in [
        ("Ugaritic", "Ugaritic", "Semitic (Abjad)"),
        ("Hurrian", "Hurrian", "Hurro-Urartian (Abjad)"),
    ]:
        uniq = sorted(set(by_lang[lang]))
        words_cons: List[str] = []
        init_v_flags: List[bool] = []
        raw_forms: List[str] = []
        for w in uniq:
            # Ugaritic script marks initial vocalic alephs as a, i, u!
            init_v = w[0] in ("a", "i", "u")
            # Build consonant skeleton (strip vocalic alephs a/i/u and weak h/ʿ)
            c_out = []
            for ch in w:
                if ch in ("a", "i", "u"):
                    continue
                ns = ABJAD_CONS_MAP.get(ch, "")
                if ns and ns != "h":
                    if not c_out or c_out[-1] != ns:
                        c_out.append(ns)
            if len(c_out) >= 1:
                words_cons.append("".join(c_out))
                init_v_flags.append(init_v)
                raw_forms.append(w)
        res[cname] = CorpusData(
            name=cname,
            family=fam,
            script_type="abjad",
            words_sylls=[],
            words_phon=[],
            words_aegean=[],
            words_cons=words_cons,
            initial_vowel_flags=init_v_flags,
            raw_forms=raw_forms,
        )
    return res


def load_phoenician() -> CorpusData:
    txt = (COMP_DIR / "deaps_kai26_hebrew.txt").read_text(encoding="utf-8")
    uniq = sorted(set(txt.split()))
    words_cons: List[str] = []
    init_v_flags: List[bool] = []
    raw_forms: List[str] = []
    for w in uniq:
        lat = "".join(HEBREW_TO_LATIN.get(ch, "") for ch in w)
        if not lat:
            continue
        init_v = lat[0] == "ʾ"
        c_out = []
        for ch in lat:
            ns = ABJAD_CONS_MAP.get(ch, "")
            if ns and ns != "h":
                if not c_out or c_out[-1] != ns:
                    c_out.append(ns)
        if c_out:
            words_cons.append("".join(c_out))
            init_v_flags.append(init_v)
            raw_forms.append(lat)
    return CorpusData(
        name="Phoenician",
        family="Semitic (Abjad)",
        script_type="abjad",
        words_sylls=[],
        words_phon=[],
        words_aegean=[],
        words_cons=words_cons,
        initial_vowel_flags=init_v_flags,
        raw_forms=raw_forms,
    )


def load_middle_egyptian() -> CorpusData:
    txt = (COMP_DIR / "middle_egyptian_aes.txt").read_text(encoding="utf-8")
    raw_toks = txt.split()
    seen = set()
    words_cons: List[str] = []
    init_v_flags: List[bool] = []
    raw_forms: List[str] = []
    for tok in raw_toks:
        if tok.startswith("=") or tok.startswith("𓍹"):
            continue
        # Remove grammatical tags like .pl, .du, editorial brackets
        s = re.sub(r"\.(?:pl|du|sg|f|m)\b", "", tok)
        s = re.sub(r"[〈〉(){},.\-=\d]", "", s).lower()
        if len(s) < 2 or s in seen:
            continue
        seen.add(s)
        init_v = s[0] in ("ꜣ", "j", "w")
        c_out = []
        for ch in s:
            ns = ABJAD_CONS_MAP.get(ch, "")
            if ns and ns != "h":
                if not c_out or c_out[-1] != ns:
                    c_out.append(ns)
        if c_out:
            words_cons.append("".join(c_out))
            init_v_flags.append(init_v)
            raw_forms.append(s)
    return CorpusData(
        name="Middle_Egyptian",
        family="Afroasiatic (Abjad)",
        script_type="abjad",
        words_sylls=[],
        words_phon=[],
        words_aegean=[],
        words_cons=words_cons,
        initial_vowel_flags=init_v_flags,
        raw_forms=raw_forms,
    )


def audit_linear_elamite() -> Dict[str, Any]:
    le = json.loads((COMP_DIR / "linear_elamite_oclei.json").read_text(encoding="utf-8"))
    lines = [ln.strip() for rec in le for ln in rec.get("lines", []) if ln.strip()]
    sign_seqs = [[ch for ch in ln if not ch.isspace() and ch != "\u200b"] for ln in lines]
    total_signs = sum(len(s) for s in sign_seqs)
    vocab = Counter(ch for s in sign_seqs for ch in s)
    adj_repeats = sum(
        1 for s in sign_seqs for i in range(len(s) - 1) if s[i] == s[i + 1]
    )
    total_bigrams = sum(max(0, len(s) - 1) for s in sign_seqs)
    # Shannon entropy
    probs = np.array(list(vocab.values()), dtype=float) / total_signs
    entropy = float(-np.sum(probs * np.log2(probs)))
    return {
        "name": "Linear_Elamite_OCLEI",
        "family": "Elamite (Undeciphered PUA Sign Control)",
        "script_type": "undeciphered_pua",
        "n_docs": len(le),
        "n_lines": len(lines),
        "n_sign_tokens": total_signs,
        "n_unique_signs": len(vocab),
        "mean_line_length_signs": round(total_signs / len(lines), 3),
        "adjacent_sign_repeat_rate": round(adj_repeats / max(1, total_bigrams), 5),
        "sign_shannon_entropy_bits": round(entropy, 3),
        "note": "Private Use Area (PUA) sign transcription without phonetic values; audited as structural script control only.",
    }


# ---------------------------------------------------------------------------
# Typology Metric Computations (Size-Matched!)
# ---------------------------------------------------------------------------

def compute_prefix_suffix_asymmetry(
    strings: List[str],
    min_stem_len: int = 3,
    affix_lens: Tuple[int, ...] = (1, 2, 3),
) -> Tuple[float, int, int]:
    """
    Count exact prefixal pairs (stem, p+stem) vs suffixal pairs (stem, stem+s)
    within a vocabulary of strings (phonemic or consonantal).
    Returns (PSI, n_pref_pairs, n_suff_pairs) where PSI in [-1, +1].
    """
    vocab = set(strings)
    n_pref = 0
    n_suff = 0
    for w in vocab:
        L = len(w)
        for al in affix_lens:
            if L - al >= min_stem_len:
                if w[al:] in vocab:
                    n_pref += 1
                if w[:-al] in vocab:
                    n_suff += 1
    denom = n_pref + n_suff
    psi = (n_pref - n_suff) / denom if denom > 0 else 0.0
    return psi, n_pref, n_suff


def compute_syllable_psi(
    syll_lists: List[List[str]],
    min_stem_sylls: int = 2,
    affix_sylls: Tuple[int, ...] = (1, 2),
) -> Tuple[float, int, int]:
    """Syllable-level prefix vs suffix stem-extension pairs."""
    vocab = {tuple(s) for s in syll_lists if len(s) >= min_stem_sylls}
    n_pref = 0
    n_suff = 0
    for w in vocab:
        L = len(w)
        for al in affix_sylls:
            if L - al >= min_stem_sylls:
                if w[al:] in vocab:
                    n_pref += 1
                if w[:-al] in vocab:
                    n_suff += 1
    denom = n_pref + n_suff
    psi = (n_pref - n_suff) / denom if denom > 0 else 0.0
    return psi, n_pref, n_suff


def size_matched_psi(
    items: List[Any],
    fn,
    target_n: int,
    n_boot: int,
    rng: random.Random,
) -> Dict[str, float]:
    """Bootstrap size-matched PSI so corpus size NEVER confounds prefix/suffix counts."""
    clean = [x for x in items if x]
    if len(clean) <= target_n:
        psi, npf, nsf = fn(clean)
        return {"psi_mean": psi, "psi_std": 0.0, "n_pref_mean": float(npf), "n_suff_mean": float(nsf), "n_used": len(clean)}
    psis, prefs, suffs = [], [], []
    for _ in range(n_boot):
        sub = rng.sample(clean, target_n)
        psi, npf, nsf = fn(sub)
        psis.append(psi)
        prefs.append(npf)
        suffs.append(nsf)
    return {
        "psi_mean": float(np.mean(psis)),
        "psi_std": float(np.std(psis)),
        "n_pref_mean": float(np.mean(prefs)),
        "n_suff_mean": float(np.mean(suffs)),
        "n_used": target_n,
    }


def has_syllable_reduplication(sylls: List[str]) -> bool:
    """True if adjacent syllables are identical (X-X like sa-sa, te-te, ma-ma)."""
    if len(sylls) < 2:
        return False
    for i in range(len(sylls) - 1):
        if sylls[i] == sylls[i + 1] and len(sylls[i]) >= 1:
            return True
    return False


def has_consonant_reduplication(raw_word_or_phon: Any, is_abjad: bool = False) -> bool:
    """True if word contains repeated consonant bigram C1-C1 (in CV or abjad)."""
    if is_abjad:
        # In abjad raw form, look for adjacent identical non-vowel consonants or C1C2-C1C2
        s = raw_word_or_phon
        for i in range(len(s) - 1):
            if s[i] == s[i + 1] and s[i] not in ("a", "i", "u"):
                return True
        for i in range(len(s) - 3):
            if s[i : i + 2] == s[i + 2 : i + 4]:
                return True
        return False
    else:
        # In phonemic sequence, look for C_i V C_i (adjacent syllable onset repetition like sa-sa, ti-ti, pa-pa)
        cs = [sym for k, sym in raw_word_or_phon if k == "C"]
        for i in range(len(cs) - 1):
            if cs[i] == cs[i + 1]:
                return True
        return False


def jensen_shannon_div(p: Sequence[float], q: Sequence[float]) -> float:
    p_arr = np.array(p, dtype=float)
    q_arr = np.array(q, dtype=float)
    p_arr = p_arr / np.sum(p_arr)
    q_arr = q_arr / np.sum(q_arr)
    m = 0.5 * (p_arr + q_arr)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))
    return 0.5 * kl(p_arr, m) + 0.5 * kl(q_arr, m)


def compute_vocalized_typology(
    corp: CorpusData,
    match_n_main: int = 500,
    match_n_small: int = 130,
    n_boot: int = 100,
    seed_offset: int = 0,
) -> Dict[str, Any]:
    rng = random.Random(SEED + seed_offset)

    # Vowel inventory (type-weighted over all unique words)
    vc = Counter()
    for phon in corp.words_phon:
        for k, sym in phon:
            if k == "V":
                vc[sym] += 1
    v_tot = sum(vc.values())
    v_vec = {v: (vc[v] / v_tot if v_tot else 0.0) for v in VOWELS_5}
    aiu_share = v_vec["a"] + v_vec["i"] + v_vec["u"]
    eo_share = v_vec["e"] + v_vec["o"]

    # Open-syllable rate & CV word rate
    all_sylls = [s for sl in corp.words_sylls for s in sl]
    if corp.script_type == "syllabary":
        open_syl_rate = 1.0
        cv_word_rate = 1.0
    else:
        open_syl_rate = sum(1 for s in all_sylls if is_open_syllable(s)) / max(1, len(all_sylls))
        cv_word_rate = sum(1 for sl in corp.words_sylls if all(is_open_syllable(s) for s in sl)) / max(1, len(corp.words_sylls))

    # Word-initial vowel rate
    init_v_rate = sum(1 for f in corp.initial_vowel_flags if f) / max(1, len(corp.initial_vowel_flags))

    # Reduplication rate (strictly on words with >= 2 syllables!)
    ge2_sylls = [sl for sl in corp.words_sylls if len(sl) >= 2]
    redup_syl_rate = sum(1 for sl in ge2_sylls if has_syllable_reduplication(sl)) / max(1, len(ge2_sylls))

    # Also neutralized-syllable reduplication (for fair comparison across voicing/script differences)
    ge2_phon = [ph for ph, sl in zip(corp.words_phon, corp.words_sylls) if len(sl) >= 2]
    redup_cons_rate = sum(1 for ph in ge2_phon if has_consonant_reduplication(ph, is_abjad=False)) / max(1, len(ge2_phon))

    # Mean syllable length (all words AND >=2 syllable words)
    mean_syl_all = float(np.mean([len(sl) for sl in corp.words_sylls]))
    std_syl_all = float(np.std([len(sl) for sl in corp.words_sylls]))
    mean_syl_ge2 = float(np.mean([len(sl) for sl in ge2_sylls])) if ge2_sylls else mean_syl_all

    # Prefix vs suffix asymmetry (size-matched at match_n_main AND match_n_small)
    phon_strs = ["".join(sym for _, sym in ph) for ph in corp.words_phon if len(ph) >= 3]
    psi_phon_main = size_matched_psi(
        phon_strs,
        lambda s: compute_prefix_suffix_asymmetry(s, min_stem_len=3, affix_lens=(1, 2, 3)),
        target_n=match_n_main,
        n_boot=n_boot,
        rng=rng,
    )
    psi_phon_small = size_matched_psi(
        phon_strs,
        lambda s: compute_prefix_suffix_asymmetry(s, min_stem_len=3, affix_lens=(1, 2, 3)),
        target_n=match_n_small,
        n_boot=n_boot,
        rng=rng,
    )
    psi_syl_main = size_matched_psi(
        corp.words_sylls,
        lambda sl: compute_syllable_psi(sl, min_stem_sylls=2, affix_sylls=(1, 2)),
        target_n=match_n_main,
        n_boot=n_boot,
        rng=rng,
    )

    # Consonantal skeleton stats (for cross-script abjad comparison)
    valid_cons = [c for c in corp.words_cons if len(c) >= 2]
    mean_cons_len = float(np.mean([len(c) for c in valid_cons])) if valid_cons else 0.0
    psi_cons_main = size_matched_psi(
        valid_cons,
        lambda s: compute_prefix_suffix_asymmetry(s, min_stem_len=2, affix_lens=(1, 2)),
        target_n=min(match_n_main, 350),
        n_boot=n_boot,
        rng=rng,
    )

    return {
        "name": corp.name,
        "family": corp.family,
        "script_type": corp.script_type,
        "n_unique_words": len(corp.words_sylls),
        "n_ge2_syll_words": len(ge2_sylls),
        "n_vowels_counted": v_tot,
        "vowel_vec": {v: round(v_vec[v], 5) for v in VOWELS_5},
        "aiu_share": round(aiu_share, 5),
        "eo_share": round(eo_share, 5),
        "open_syllable_rate": round(open_syl_rate, 5),
        "cv_word_rate": round(cv_word_rate, 5),
        "initial_vowel_rate": round(init_v_rate, 5),
        "reduplication_syl_rate": round(redup_syl_rate, 5),
        "reduplication_cons_rate": round(redup_cons_rate, 5),
        "mean_syllables": round(mean_syl_all, 4),
        "std_syllables": round(std_syl_all, 4),
        "mean_syllables_ge2": round(mean_syl_ge2, 4),
        "psi_phon_matched500": {k: round(v, 4) for k, v in psi_phon_main.items()},
        "psi_phon_matched130": {k: round(v, 4) for k, v in psi_phon_small.items()},
        "psi_syll_matched500": {k: round(v, 4) for k, v in psi_syl_main.items()},
        "mean_consonants": round(mean_cons_len, 4),
        "psi_cons_matched350": {k: round(v, 4) for k, v in psi_cons_main.items()},
    }


def compute_abjad_typology(
    corp: CorpusData,
    match_n: int = 350,
    n_boot: int = 100,
    seed_offset: int = 0,
) -> Dict[str, Any]:
    rng = random.Random(SEED + seed_offset)
    init_v_rate = sum(1 for f in corp.initial_vowel_flags if f) / max(1, len(corp.initial_vowel_flags))
    ge2_raw = [w for w in corp.raw_forms if len(w) >= 2]
    redup_cons_rate = sum(1 for w in ge2_raw if has_consonant_reduplication(w, is_abjad=True)) / max(1, len(ge2_raw))
    valid_cons = [c for c in corp.words_cons if len(c) >= 2]
    mean_cons_len = float(np.mean([len(c) for c in valid_cons])) if valid_cons else 0.0
    psi_cons = size_matched_psi(
        valid_cons,
        lambda s: compute_prefix_suffix_asymmetry(s, min_stem_len=2, affix_lens=(1, 2)),
        target_n=match_n,
        n_boot=n_boot,
        rng=rng,
    )
    return {
        "name": corp.name,
        "family": corp.family,
        "script_type": corp.script_type,
        "n_unique_words": len(corp.raw_forms),
        "initial_vowel_rate": round(init_v_rate, 5),
        "reduplication_cons_rate": round(redup_cons_rate, 5),
        "mean_consonants": round(mean_cons_len, 4),
        "psi_cons_matched350": {k: round(v, 4) for k, v in psi_cons.items()},
    }


# ---------------------------------------------------------------------------
# Fast Numba-JIT Levenshtein & Calibrated Zero-FP Lexical Permutation Test (N=500)
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=False)
def _score_matrix_jit(
    A_mat: np.ndarray,
    A_lens: np.ndarray,
    B_mat: np.ndarray,
    B_lens: np.ndarray,
    thresh: float,
) -> Tuple[float, float, float]:
    nA = A_lens.shape[0]
    nB = B_lens.shape[0]
    max_col = B_mat.shape[1]
    best_arr = np.zeros(nA, dtype=np.float64)
    for i in prange(nA):
        prev = np.empty(max_col + 1, dtype=np.int32)
        curr = np.empty(max_col + 1, dtype=np.int32)
        la = A_lens[i]
        best = 0.0
        for j in range(nB):
            lb = B_lens[j]
            max_l = la if la > lb else lb
            diff = la - lb if la > lb else lb - la
            if 1.0 - diff / max_l <= best:
                continue
            for c in range(lb + 1):
                prev[c] = c
            for r in range(1, la + 1):
                curr[0] = r
                ar = A_mat[i, r - 1]
                for c in range(1, lb + 1):
                    cost = 0 if ar == B_mat[j, c - 1] else 1
                    v1 = prev[c] + 1
                    v2 = curr[c - 1] + 1
                    v3 = prev[c - 1] + cost
                    m = v1 if v1 < v2 else v2
                    curr[c] = m if m < v3 else v3
                for c in range(lb + 1):
                    prev[c] = curr[c]
            d = prev[lb]
            sim = 1.0 - d / max_l
            if sim > best:
                best = sim
                if best >= 0.9999:
                    break
        best_arr[i] = best

    sum_sim = 0.0
    strong = 0
    exact = 0
    for i in range(nA):
        b = best_arr[i]
        sum_sim += b
        if b >= 0.9999:
            exact += 1
            strong += 1
        elif b >= thresh:
            strong += 1
    return sum_sim / nA, strong / nA, exact / nA


def encode_word_list(words: List[str], max_len: int) -> Tuple[np.ndarray, np.ndarray]:
    mat = np.zeros((len(words), max_len), dtype=np.int32)
    lens = np.zeros(len(words), dtype=np.int32)
    for i, w in enumerate(words):
        lw = len(w)
        lens[i] = lw
        for j, ch in enumerate(w):
            mat[i, j] = ord(ch)
    return mat, lens


def shuffle_position_preserving_cv(words: List[str], rng: random.Random) -> List[str]:
    """
    Position-Preserving C/V Phoneme Shuffle Null:
    - Preserves exact word lengths.
    - Preserves exact C/V template of every word.
    - Preserves exact marginal phoneme frequencies WITHIN word-initial, word-medial,
      and word-final slots separately (eliminating spurious suffix/prefix overlap!).
    - Destroys true cross-position lexical co-occurrence / roots.
    """
    pools: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    templates: List[List[Tuple[str, str]]] = []
    for w in words:
        L = len(w)
        tmpl = []
        for idx, ch in enumerate(w):
            kind = "V" if ch in VOWELS_5 else "C"
            pos = "init" if idx == 0 else ("fin" if idx == L - 1 else "med")
            key = (kind, pos)
            pools[key].append(ch)
            tmpl.append(key)
        templates.append(tmpl)

    for key in pools:
        rng.shuffle(pools[key])
    cursors = {key: 0 for key in pools}
    out: List[str] = []
    for tmpl in templates:
        chars = []
        for key in tmpl:
            chars.append(pools[key][cursors[key]])
            cursors[key] += 1
        out.append("".join(chars))
    return out


def shuffle_position_preserving_cons(words: List[str], rng: random.Random) -> List[str]:
    """Position-preserving consonant shuffle null for consonant-skeleton comparisons."""
    pools: Dict[str, List[str]] = defaultdict(list)
    templates: List[List[str]] = []
    for w in words:
        L = len(w)
        tmpl = []
        for idx, ch in enumerate(w):
            pos = "init" if idx == 0 else ("fin" if idx == L - 1 else "med")
            pools[pos].append(ch)
            tmpl.append(pos)
        templates.append(tmpl)
    for pos in pools:
        rng.shuffle(pools[pos])
    cursors = {pos: 0 for pos in pools}
    out: List[str] = []
    for tmpl in templates:
        chars = []
        for pos in tmpl:
            chars.append(pools[pos][cursors[pos]])
            cursors[pos] += 1
        out.append("".join(chars))
    return out


def run_lexical_perm_test(
    src_name: str,
    src_words: List[str],
    tgt_name: str,
    tgt_words: List[str],
    mode: str = "cv",  # 'cv' or 'cons'
    n_perm: int = 500,
    max_words: int = 450,
    seed: int = SEED,
) -> Dict[str, Any]:
    """
    Calibrated permutation test with N=500 position-preserving shuffled-phoneme nulls.
    - Track 'cv': requires normalized length >= 4, hit threshold >= 0.80, and exact match.
    - Track 'cons': requires consonant length >= 3, exact consonant-skeleton match rate & mean sim.
    """
    rng = random.Random(seed)
    min_len = 4 if mode == "cv" else 3
    src_clean = sorted({w for w in src_words if len(w) >= min_len})
    tgt_clean = sorted({w for w in tgt_words if len(w) >= min_len})

    # Size-match large corpora deterministically so sample sizes are balanced
    if len(src_clean) > max_words:
        src_clean = sorted(rng.sample(src_clean, max_words))
    if len(tgt_clean) > max_words:
        tgt_clean = sorted(rng.sample(tgt_clean, max_words))

    if len(src_clean) < 10 or len(tgt_clean) < 10:
        return {
            "source": src_name,
            "target": tgt_name,
            "mode": mode,
            "n_src": len(src_clean),
            "n_tgt": len(tgt_clean),
            "status": "insufficient_sample",
        }

    max_len = max(max(len(w) for w in src_clean), max(len(w) for w in tgt_clean))
    thresh = 0.80 if mode == "cv" else 0.999
    A_mat, A_lens = encode_word_list(src_clean, max_len)
    B_mat, B_lens = encode_word_list(tgt_clean, max_len)

    obs_mean, obs_strong, obs_exact = _score_matrix_jit(A_mat, A_lens, B_mat, B_lens, thresh)
    tgt_set = set(tgt_clean)
    exact_examples = [a for a in src_clean if a in tgt_set]

    null_means = np.zeros(n_perm, dtype=float)
    null_strongs = np.zeros(n_perm, dtype=float)
    null_exacts = np.zeros(n_perm, dtype=float)

    shuffle_fn = shuffle_position_preserving_cv if mode == "cv" else shuffle_position_preserving_cons

    for r in range(n_perm):
        tgt_shuf = shuffle_fn(tgt_clean, rng)
        B_s_mat, B_s_lens = encode_word_list(tgt_shuf, max_len)
        nm, ns, ne = _score_matrix_jit(A_mat, A_lens, B_s_mat, B_s_lens, thresh)
        null_means[r] = nm
        null_strongs[r] = ns
        null_exacts[r] = ne

    def stats(obs: float, nulls: np.ndarray) -> Tuple[float, float, float, float]:
        mu = float(np.mean(nulls))
        sd = float(np.std(nulls))
        z = (obs - mu) / sd if sd > 1e-12 else (0.0 if abs(obs - mu) < 1e-12 else 10.0)
        p = (1.0 + float(np.sum(nulls >= obs - 1e-12))) / (len(nulls) + 1.0)
        return mu, sd, z, p

    mu_m, sd_m, z_m, p_m = stats(obs_mean, null_means)
    mu_s, sd_s, z_s, p_s = stats(obs_strong, null_strongs)
    mu_e, sd_e, z_e, p_e = stats(obs_exact, null_exacts)

    return {
        "source": src_name,
        "target": tgt_name,
        "mode": mode,
        "n_src": len(src_clean),
        "n_tgt": len(tgt_clean),
        "n_perm": n_perm,
        "obs_mean_sim": round(obs_mean, 5),
        "null_mean_sim": round(mu_m, 5),
        "z_mean_sim": round(z_m, 3),
        "p_mean_sim": round(p_m, 5),
        "obs_strong_rate": round(obs_strong, 5),
        "null_strong_rate": round(mu_s, 5),
        "z_strong_rate": round(z_s, 3),
        "p_strong_rate": round(p_s, 5),
        "obs_exact_rate": round(obs_exact, 5),
        "null_exact_rate": round(mu_e, 5),
        "n_exact_hits": int(round(obs_exact * len(src_clean))),
        "z_exact_rate": round(z_e, 3),
        "p_exact_rate": round(p_e, 5),
        "sample_exact_matches": exact_examples[:12],
    }


def bh_fdr(pvals: List[float]) -> List[float]:
    """Benjamini-Hochberg FDR q-values."""
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.zeros(m, dtype=float)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        idx = order[rank_idx]
        rank = rank_idx + 1
        val = min(prev, pvals[idx] * m / rank)
        q[idx] = val
        prev = val
    return [round(float(x), 5) for x in q]


# ---------------------------------------------------------------------------
# Distance Matrix Construction
# ---------------------------------------------------------------------------

def build_distance_ranking(
    profiles: List[Dict[str, Any]],
    feature_extractor,
    feature_names: List[str],
    ref_name: str = "Minoan_LinearA_Explore",
) -> Dict[str, Any]:
    names = [p["name"] for p in profiles]
    families = {p["name"]: p["family"] for p in profiles}
    X = np.array([feature_extractor(p) for p in profiles], dtype=float)
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    stds[stds < 1e-12] = 1.0
    Z = (X - means) / stds

    ref_idx = names.index(ref_name)
    ref_z = Z[ref_idx]

    # Pairwise Euclidean distance matrix
    n = len(names)
    dist_mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            dist_mat[i, j] = float(np.linalg.norm(Z[i] - Z[j]))

    rankings = []
    for i, nm in enumerate(names):
        if nm == ref_name:
            continue
        eucl = dist_mat[ref_idx, i]
        # Cosine distance on standardized vector
        denom = float(np.linalg.norm(ref_z) * np.linalg.norm(Z[i]))
        cos_d = 1.0 - float(np.dot(ref_z, Z[i]) / denom) if denom > 1e-12 else 1.0
        rankings.append({
            "rank": 0,
            "corpus": nm,
            "family": families[nm],
            "euclidean_z_dist": round(eucl, 4),
            "cosine_z_dist": round(cos_d, 4),
        })
    rankings.sort(key=lambda r: r["euclidean_z_dist"])
    for k, r in enumerate(rankings, 1):
        r["rank"] = k

    return {
        "features": feature_names,
        "feature_means": [round(float(m), 5) for m in means],
        "feature_stds": [round(float(s), 5) for s in stds],
        "reference": ref_name,
        "rankings_from_minoan": rankings,
        "corpora_order": names,
        "pairwise_euclidean_matrix": [[round(float(dist_mat[i, j]), 4) for j in range(n)] for i in range(n)],
    }


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    print("=== Specialist Subagent C: Linear A Comparanda & Typology Audit ===")
    print(f"SEED = {SEED} | Blind discipline: Explore split ONLY\n")

    # 1. Load Linear A Explore
    la_corp, la_diag = load_lineara_explore()
    print(f"[1] Loaded Linear A Explore: {la_diag['n_explore_docs']} docs, {la_diag['n_unique_clean_le10']} unique intact words (<=10 sylls), {la_diag['n_fully_readable_lb']} fully readable in LB grid.")

    # 2. Load ALL comparative corpora
    lb_common, lb_common_diag = load_linear_b("common")
    lb_all, lb_all_diag = load_linear_b("all")
    lb_names, _ = load_linear_b("names")
    ie_corps = load_iecor_corpora()
    hit_ttl, luw_ttl, anat_comb = load_anatolian_ttl()
    etruscan = load_etruscan()
    ne_corps = load_northeuralex()
    cuc_corps = load_cuc_abjads()
    phoenician = load_phoenician()
    mid_egypt = load_middle_egyptian()
    elamite_audit = audit_linear_elamite()

    vocalized_corpora: List[CorpusData] = [
        la_corp,
        lb_common,
        lb_all,
        ie_corps["Ancient_Greek"],
        ne_corps["Modern_Greek"],
        anat_comb,
        ie_corps["Hittite_IE"],
        hit_ttl,
        luw_ttl,
        etruscan,
        ie_corps["Latin"],
        ie_corps["Classical_Armenian"],
        ie_corps["Albanian"],
        ne_corps["Modern_Hebrew"],
        ne_corps["Basque"],
        ne_corps["Finnish"],
        ne_corps["Turkish"],
        ne_corps["Georgian"],
        ne_corps["Japanese"],
    ]

    abjad_corpora: List[CorpusData] = [
        cuc_corps["Ugaritic"],
        cuc_corps["Hurrian"],
        phoenician,
        mid_egypt,
    ]

    print(f"[2] Loaded {len(vocalized_corpora)} vocalized corpora, {len(abjad_corpora)} abjad corpora, and 1 undeciphered PUA control (Linear Elamite).")

    # 3. Compute Size-Matched Typology Profiles
    print("[3] Computing size-matched phonological & morphological typology profiles...")
    voc_profiles: List[Dict[str, Any]] = []
    for idx, c in enumerate(vocalized_corpora):
        prof = compute_vocalized_typology(c, match_n_main=500, match_n_small=130, n_boot=100, seed_offset=idx * 31)
        voc_profiles.append(prof)

    abj_profiles: List[Dict[str, Any]] = []
    for idx, c in enumerate(abjad_corpora):
        prof = compute_abjad_typology(c, match_n=350, n_boot=100, seed_offset=1000 + idx * 31)
        abj_profiles.append(prof)

    # Add Vowel JSD from Minoan to each vocalized profile
    la_vvec = [voc_profiles[0]["vowel_vec"][v] for v in VOWELS_5]
    for p in voc_profiles:
        pv = [p["vowel_vec"][v] for v in VOWELS_5]
        p["vowel_jsd_to_minoan"] = round(jensen_shannon_div(la_vvec, pv), 5)

    # 3b. Complete-Series 3-Vowel Hypothesis Statistical Test (Linear A vs Linear B & Uniform)
    la_cs = [la_diag["vowel_type_complete_series"][v] for v in VOWELS_5]
    la_cs_tot = sum(la_cs)
    la_cs_probs = [x / la_cs_tot for x in la_cs]
    lb_cs = [lb_common_diag["vowel_complete_series"][v] for v in VOWELS_5]
    lb_cs_tot = sum(lb_cs)
    lb_cs_probs = [x / lb_cs_tot for x in lb_cs]
    # Chi-square against uniform 5-vowel (0.20 each)
    chi2_unif = sum((obs - la_cs_tot * 0.2) ** 2 / (la_cs_tot * 0.2) for obs in la_cs)
    # 2x5 chi-square independence test: Linear A complete series vs Linear B complete series
    grand = la_cs_tot + lb_cs_tot
    chi2_la_lb = 0.0
    for i in range(5):
        col = la_cs[i] + lb_cs[i]
        e_la = la_cs_tot * col / grand
        e_lb = lb_cs_tot * col / grand
        chi2_la_lb += (la_cs[i] - e_la) ** 2 / e_la + (lb_cs[i] - e_lb) ** 2 / e_lb

    vowel_hypothesis_audit = {
        "linear_a_all_types": la_diag["vowel_type_all"],
        "linear_a_all_tokens": la_diag["vowel_token_all"],
        "linear_a_complete_5vowel_series_counts": la_diag["vowel_type_complete_series"],
        "linear_a_complete_5vowel_series_probs": {v: round(p, 5) for v, p in zip(VOWELS_5, la_cs_probs)},
        "linear_a_complete_series_aiu_share": round(la_cs_probs[0] + la_cs_probs[2] + la_cs_probs[4], 5),
        "linear_a_complete_series_by_consonant": la_diag["vowel_by_complete_series"],
        "linear_b_common_complete_5vowel_series_counts": lb_common_diag["vowel_complete_series"],
        "linear_b_common_complete_5vowel_series_probs": {v: round(p, 5) for v, p in zip(VOWELS_5, lb_cs_probs)},
        "linear_b_complete_series_aiu_share": round(lb_cs_probs[0] + lb_cs_probs[2] + lb_cs_probs[4], 5),
        "chi2_la_complete_vs_uniform_5v_df4": round(chi2_unif, 2),
        "chi2_la_vs_lb_complete_series_df4": round(chi2_la_lb, 2),
        "jsd_la_vs_lb_complete_series": round(jensen_shannon_div(la_cs_probs, lb_cs_probs), 5),
        "closest_vowel_inventories_by_jsd": sorted(
            [
                {"corpus": p["name"], "family": p["family"], "vowel_jsd": p["vowel_jsd_to_minoan"], "aiu_share": p["aiu_share"], "vowel_vec": p["vowel_vec"]}
                for p in voc_profiles if p["name"] != "Minoan_LinearA_Explore"
            ],
            key=lambda x: x["vowel_jsd"],
        ),
    }

    # 4. Build Typology Distance Matrices
    print("[4] Building typology distance matrices...")
    # Matrix 1: Full 10-feature vocalized matrix (exclude small N<40 Luwian_TTL from z-score pool? Keep it or report cleanly!)
    # We keep all vocalized corpora (18 comparanda + Minoan; note Luwian_TTL N=25 is flagged, Anatolian_Combined N=248 is primary Anatolian!)
    primary_voc_profiles = [p for p in voc_profiles if p["name"] not in ("Mycenaean_LB_All", "Hittite_TTL", "Luwian_TTL")]
    all_voc_profiles = voc_profiles

    feat_full = lambda p: [
        p["vowel_vec"]["a"], p["vowel_vec"]["e"], p["vowel_vec"]["i"], p["vowel_vec"]["o"], p["vowel_vec"]["u"],
        p["open_syllable_rate"],
        p["initial_vowel_rate"],
        p["reduplication_syl_rate"],
        p["psi_phon_matched500"]["psi_mean"],
        p["mean_syllables"],
    ]
    names_full = ["p_a", "p_e", "p_i", "p_o", "p_u", "open_syllable_rate", "initial_vowel_rate", "reduplication_syl_rate", "psi_phon_matched500", "mean_syllables"]

    feat_script_ctrl = lambda p: [
        p["vowel_vec"]["a"], p["vowel_vec"]["e"], p["vowel_vec"]["i"], p["vowel_vec"]["o"], p["vowel_vec"]["u"],
        p["initial_vowel_rate"],
        p["reduplication_syl_rate"],
        p["psi_phon_matched500"]["psi_mean"],
        p["mean_syllables"],
    ]
    names_script_ctrl = ["p_a", "p_e", "p_i", "p_o", "p_u", "initial_vowel_rate", "reduplication_syl_rate", "psi_phon_matched500", "mean_syllables"]

    # Also strict equal-N=130 matched matrix (apples-to-apples with IE-CoR Hittite, Greek, Latin!)
    feat_small_n = lambda p: [
        p["vowel_vec"]["a"], p["vowel_vec"]["e"], p["vowel_vec"]["i"], p["vowel_vec"]["o"], p["vowel_vec"]["u"],
        p["initial_vowel_rate"],
        p["reduplication_syl_rate"],
        p["psi_phon_matched130"]["psi_mean"],
        p["mean_syllables"],
    ]
    names_small_n = ["p_a", "p_e", "p_i", "p_o", "p_u", "initial_vowel_rate", "reduplication_syl_rate", "psi_phon_matched130", "mean_syllables"]

    # Matrix 3: Cross-Script Consonant-Skeleton Typology (ALL primary vocalized + ALL 4 abjads = 20 corpora!)
    all_cross_script = primary_voc_profiles + abj_profiles
    feat_cross = lambda p: [
        p["initial_vowel_rate"],
        p["reduplication_cons_rate"],
        p["psi_cons_matched350"]["psi_mean"],
        p["mean_consonants"],
    ]
    names_cross = ["initial_vowel_rate", "reduplication_cons_rate", "psi_cons_matched350", "mean_consonants"]

    mat_full = build_distance_ranking(primary_voc_profiles, feat_full, names_full)
    mat_script_ctrl = build_distance_ranking(primary_voc_profiles, feat_script_ctrl, names_script_ctrl)
    mat_small_n = build_distance_ranking(primary_voc_profiles, feat_small_n, names_small_n)
    mat_cross_script = build_distance_ranking(all_cross_script, feat_cross, names_cross)

    # 5. Calibrated Lexical-Overlap / Sound-Correspondence Permutation Tests (N=500)
    print("[5] Running N=500 calibrated lexical permutation tests (Controls + Linear A vs ALL families)...")
    N_PERM = 500

    # 5a. Calibration Controls (Positive & Negative)
    control_specs = [
        # Positive Controls
        ("POS_CTRL: Mycenaean_IE vs Ancient_Greek", ie_corps["Mycenaean_IE"].words_aegean, ie_corps["Ancient_Greek"].words_aegean, "cv"),
        ("POS_CTRL: Mycenaean_LB_Common vs Ancient_Greek", lb_common.words_aegean, ie_corps["Ancient_Greek"].words_aegean, "cv"),
        ("POS_CTRL: Mycenaean_LB_Common vs Modern_Greek", lb_common.words_aegean, ne_corps["Modern_Greek"].words_aegean, "cv"),
        ("POS_CTRL: Ancient_Greek vs Modern_Greek", ie_corps["Ancient_Greek"].words_aegean, ne_corps["Modern_Greek"].words_aegean, "cv"),
        ("POS_CTRL: Hittite_TTL vs Hittite_IE", hit_ttl.words_aegean, ie_corps["Hittite_IE"].words_aegean, "cv"),
        ("POS_CTRL_CONS: Mycenaean_LB_Common vs Ancient_Greek", lb_common.words_cons, ie_corps["Ancient_Greek"].words_cons, "cons"),
        ("POS_CTRL_CONS: Ugaritic vs Phoenician", cuc_corps["Ugaritic"].words_cons, phoenician.words_cons, "cons"),
        # Negative Controls (Mycenaean LB vs unrelated families)
        ("NEG_CTRL: Mycenaean_LB_Common vs Basque", lb_common.words_aegean, ne_corps["Basque"].words_aegean, "cv"),
        ("NEG_CTRL: Mycenaean_LB_Common vs Finnish", lb_common.words_aegean, ne_corps["Finnish"].words_aegean, "cv"),
        ("NEG_CTRL: Mycenaean_LB_Common vs Japanese", lb_common.words_aegean, ne_corps["Japanese"].words_aegean, "cv"),
        ("NEG_CTRL_CONS: Mycenaean_LB_Common vs Basque", lb_common.words_cons, ne_corps["Basque"].words_cons, "cons"),
        ("NEG_CTRL_CONS: Mycenaean_LB_Common vs Finnish", lb_common.words_cons, ne_corps["Finnish"].words_cons, "cons"),
        ("NEG_CTRL_CONS: Mycenaean_LB_Common vs Japanese", lb_common.words_cons, ne_corps["Japanese"].words_cons, "cons"),
    ]
    control_results = []
    for idx, (label, s_w, t_w, mode) in enumerate(control_specs):
        res = run_lexical_perm_test(
            label.split(" vs ")[0], s_w, label.split(" vs ")[1], t_w,
            mode=mode, n_perm=N_PERM, max_words=450, seed=SEED + 5000 + idx * 17,
        )
        res["control_label"] = label
        control_results.append(res)
        print(f"   {label:56s} | mean_z={res.get('z_mean_sim'):>6} p={res.get('p_mean_sim'):<7} | strong_z={res.get('z_strong_rate'):>6} p={res.get('p_strong_rate'):<7} | exact={res.get('n_exact_hits')} (z={res.get('z_exact_rate')})")

    # 5b. Track 1 (Vocalized Aegean-CV Projection): Linear A Explore vs ALL vocalized candidate families & controls
    la_cv_targets = [
        ("Mycenaean_LB_Common", lb_common),
        ("Mycenaean_LB_Names (Substrate Check)", lb_names),
        ("Mycenaean_LB_All", lb_all),
        ("Ancient_Greek", ie_corps["Ancient_Greek"]),
        ("Modern_Greek", ne_corps["Modern_Greek"]),
        ("Anatolian_Combined", anat_comb),
        ("Hittite_IE", ie_corps["Hittite_IE"]),
        ("Hittite_TTL", hit_ttl),
        ("Luwian_TTL", luw_ttl),
        ("Etruscan", etruscan),
        ("Latin", ie_corps["Latin"]),
        ("Classical_Armenian", ie_corps["Classical_Armenian"]),
        ("Albanian", ie_corps["Albanian"]),
        ("Modern_Hebrew", ne_corps["Modern_Hebrew"]),
        ("Basque (NegCtrl)", ne_corps["Basque"]),
        ("Finnish (NegCtrl)", ne_corps["Finnish"]),
        ("Japanese (NegCtrl)", ne_corps["Japanese"]),
        ("Turkish", ne_corps["Turkish"]),
        ("Georgian", ne_corps["Georgian"]),
    ]
    la_cv_results = []
    for idx, (tlabel, tcorp) in enumerate(la_cv_targets):
        res = run_lexical_perm_test(
            "Minoan_LinearA_Explore", la_corp.words_aegean, tlabel, tcorp.words_aegean,
            mode="cv", n_perm=N_PERM, max_words=450, seed=SEED + 7000 + idx * 17,
        )
        res["family"] = tcorp.family
        la_cv_results.append(res)
        print(f"   [CV]   LA vs {tlabel:38s} | mean_z={res.get('z_mean_sim'):>6} p={res.get('p_mean_sim'):<7} | strong_z={res.get('z_strong_rate'):>6} p={res.get('p_strong_rate'):<7} | exact={res.get('n_exact_hits')} (z={res.get('z_exact_rate')})")

    # Apply BH-FDR across Track 1 (excluding insufficient_sample if any)
    valid_cv = [r for r in la_cv_results if "p_strong_rate" in r]
    q_mean = bh_fdr([r["p_mean_sim"] for r in valid_cv])
    q_strong = bh_fdr([r["p_strong_rate"] for r in valid_cv])
    q_exact = bh_fdr([r["p_exact_rate"] for r in valid_cv])
    for r, qm, qs, qe in zip(valid_cv, q_mean, q_strong, q_exact):
        r["q_mean_sim_bh"] = qm
        r["q_strong_rate_bh"] = qs
        r["q_exact_rate_bh"] = qe
        r["passes_zero_fp_gate"] = bool((qs < 0.01 and r["z_strong_rate"] >= 3.0) or (qe < 0.01 and r["z_exact_rate"] >= 3.0))

    # 5c. Track 2 (Consonant Skeleton >=3 C): Linear A Explore vs ALL Abjads + Major Vocalized Families
    la_cons_targets = [
        ("Hurrian", cuc_corps["Hurrian"]),
        ("Ugaritic", cuc_corps["Ugaritic"]),
        ("Phoenician", phoenician),
        ("Middle_Egyptian", mid_egypt),
        ("Modern_Hebrew", ne_corps["Modern_Hebrew"]),
        ("Anatolian_Combined", anat_comb),
        ("Etruscan", etruscan),
        ("Mycenaean_LB_Common", lb_common),
        ("Mycenaean_LB_Names (Substrate Check)", lb_names),
        ("Ancient_Greek", ie_corps["Ancient_Greek"]),
        ("Basque (NegCtrl)", ne_corps["Basque"]),
        ("Finnish (NegCtrl)", ne_corps["Finnish"]),
        ("Japanese (NegCtrl)", ne_corps["Japanese"]),
        ("Turkish", ne_corps["Turkish"]),
        ("Georgian", ne_corps["Georgian"]),
    ]
    la_cons_results = []
    for idx, (tlabel, tcorp) in enumerate(la_cons_targets):
        res = run_lexical_perm_test(
            "Minoan_LinearA_Explore", la_corp.words_cons, tlabel, tcorp.words_cons,
            mode="cons", n_perm=N_PERM, max_words=450, seed=SEED + 9000 + idx * 17,
        )
        res["family"] = tcorp.family
        la_cons_results.append(res)
        print(f"   [CONS] LA vs {tlabel:38s} | mean_z={res.get('z_mean_sim'):>6} p={res.get('p_mean_sim'):<7} | exact={res.get('n_exact_hits')} (z={res.get('z_exact_rate')} p={res.get('p_exact_rate')})")

    valid_cons = [r for r in la_cons_results if "p_exact_rate" in r]
    q_cm = bh_fdr([r["p_mean_sim"] for r in valid_cons])
    q_ce = bh_fdr([r["p_exact_rate"] for r in valid_cons])
    for r, qm, qe in zip(valid_cons, q_cm, q_ce):
        r["q_mean_sim_bh"] = qm
        r["q_exact_rate_bh"] = qe
        r["passes_zero_fp_gate"] = bool(qe < 0.01 and r["z_exact_rate"] >= 3.0)

    # 6. Save findings.json
    findings = {
        "meta": {
            "agent": "Specialist Subagent C",
            "seed": SEED,
            "blind_discipline": "STRICT Explore split ONLY (doc.split == 'explore'); blind_holdout untouched",
            "n_permutations": N_PERM,
            "runtime_seconds": round(time.time() - t0, 2),
        },
        "linear_a_explore_summary": la_diag,
        "vowel_hypothesis_audit": vowel_hypothesis_audit,
        "vocalized_typology_profiles": voc_profiles,
        "abjad_typology_profiles": abj_profiles,
        "linear_elamite_structural_control": elamite_audit,
        "distance_matrices": {
            "full_10feat_vocalized": mat_full,
            "script_artifact_controlled_9feat_vocalized": mat_script_ctrl,
            "equal_n130_controlled_9feat_vocalized": mat_small_n,
            "cross_script_4feat_with_abjads": mat_cross_script,
        },
        "lexical_permutation_audit": {
            "calibration_controls": control_results,
            "track1_aegean_cv_linear_a": la_cv_results,
            "track2_consonant_skeleton_linear_a": la_cons_results,
        },
    }

    out_json = OUT_DIR / "findings.json"
    out_json.write_text(json.dumps(findings, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out_json} in {findings['meta']['runtime_seconds']}s.")


if __name__ == "__main__":
    main()
