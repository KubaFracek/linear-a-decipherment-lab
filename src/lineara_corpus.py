"""
Canonical lossless parser and data model for the Minoan Linear A corpus.

Sources:
- Navarre-AI collated corpus (GORILA + RILA-S1 2025 + SigLA + lineara.xyz)
- Official Unicode Linear A block (U+10600..U+1077F)
- Linear B comparative syllabary (AB-series phonetic table)
"""

from __future__ import annotations

import json
import pathlib
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_EXT = ROOT / "data" / "external"
DATA_PROC = ROOT / "data" / "processed"
SPLITS_PATH = DATA_PROC / "splits.json"

SEED = 20261213

# Standard high-confidence Linear B phonetic grid (CV and V syllabograms)
# Used ONLY as an explicit testable hypothesis in exp01 (never assumed blindly)
STANDARD_LB_SYLLABLES: Dict[str, Tuple[str, str]] = {
    "a": ("", "a"), "e": ("", "e"), "i": ("", "i"), "o": ("", "o"), "u": ("", "u"),
    "da": ("d", "a"), "de": ("d", "e"), "di": ("d", "i"), "do": ("d", "o"), "du": ("d", "u"),
    "ja": ("j", "a"), "je": ("j", "e"), "jo": ("j", "o"), "ju": ("j", "u"),
    "ka": ("k", "a"), "ke": ("k", "e"), "ki": ("k", "i"), "ko": ("k", "o"), "ku": ("k", "u"),
    "ma": ("m", "a"), "me": ("m", "e"), "mi": ("m", "i"), "mo": ("m", "o"), "mu": ("m", "u"),
    "na": ("n", "a"), "ne": ("n", "e"), "ni": ("n", "i"), "no": ("n", "o"), "nu": ("n", "u"),
    "pa": ("p", "a"), "pe": ("p", "e"), "pi": ("p", "i"), "po": ("p", "o"), "pu": ("p", "u"),
    "qa": ("q", "a"), "qe": ("q", "e"), "qi": ("q", "i"), "qo": ("q", "o"),
    "ra": ("r", "a"), "re": ("r", "e"), "ri": ("r", "i"), "ro": ("r", "o"), "ru": ("r", "u"),
    "sa": ("s", "a"), "se": ("s", "e"), "si": ("s", "i"), "so": ("s", "o"), "su": ("s", "u"),
    "ta": ("t", "a"), "te": ("t", "e"), "ti": ("t", "i"), "to": ("t", "o"), "tu": ("t", "u"),
    "wa": ("w", "a"), "we": ("w", "e"), "wi": ("w", "i"), "wo": ("w", "o"),
    "za": ("z", "a"), "ze": ("z", "e"), "zo": ("z", "o"),
}

# Secondary / complex / doublet Linear B syllabograms
COMPLEX_LB_SYLLABLES: Dict[str, Tuple[str, str]] = {
    "a2": ("h", "a"), "a3": ("", "a"), "au": ("", "u"),
    "dwe": ("dw", "e"), "dwo": ("dw", "o"), "nwa": ("nw", "a"),
    "pa2": ("q", "a"), "pa3": ("p", "a"), "pu2": ("p", "u"),
    "ra2": ("r", "a"), "ra3": ("r", "a"), "ro2": ("r", "o"),
    "ta2": ("t", "a"), "twe": ("tw", "e"), "two": ("tw", "o"),
    "pte": ("pt", "e"), "ai": ("", "i"),
}

# Map canonical reading string -> AB/A sign id (built dynamically + fallback aliases)
READING_ALIASES: Dict[str, str] = {
    "pa3": "*56",
    "zu": "*79",
    "a301": "*301",
    "a302": "*302",
    "a303": "*303",
    "a304": "*304",
    "a305": "*305",
    "a306": "*306",
    "a307": "*307",
    "a308": "*308",
    "a309": "*309",
    "a310": "*310",
    "a311": "*311",
    "a312": "*312",
    "a313": "*313",
    "a314": "*314",
    "a315": "*315",
    "a316": "*316",
    "a317": "*317",
    "a318": "*318",
    "a319": "*319",
    "a320": "*320",
    "a321": "*321",
    "a322": "*322",
    "a323": "*323",
    "a324": "*324",
    "a325": "*325",
    "a326": "*326",
    "a327": "*327",
    "a328": "*328",
    "a329": "*329",
    "a330": "*330",
    "a331": "*331",
    "a332": "*332",
    "a333": "*333",
    "a334": "*334",
    "a335": "*335",
    "a336": "*336",
    "a337": "*337",
    "a338": "*338",
    "a339": "*339",
    "a340": "*340",
    "a341": "*341",
    "a342": "*342",
    "a343": "*343",
    "a344": "*344",
    "a345": "*345",
    "a346": "*346",
    "a347": "*347",
    "a348": "*348",
    "a349": "*349",
    "a350": "*350",
    "a351": "*351",
}

SITE_PREFIX_MAP: Dict[str, str] = {
    "HT": "Haghia Triada",
    "ZA": "Zakros",
    "KH": "Khania",
    "KN": "Knossos",
    "PH": "Phaistos",
    "PK": "Palaikastro",
    "MA": "Mallia",
    "IO": "Iouktas",
    "TY": "Tylissos",
    "SY": "Syme",
    "PE": "Petras",
    "AR": "Arkhanes",
    "ARKH": "Arkhanes",
    "THE": "Thera",
    "KE": "Kea",
    "KO": "Kophinas",
    "PS": "Psykhro",
    "TL": "Troullos",
    "MO": "Mochlos",
    "AP": "Apodoulou",
    "CR": "Crete",
    "MI": "Miletos",
    "PYR": "Pyrgos",
    "GO": "Gournia",
    "KA": "Kardamoutsa",
    "LA": "Lasithi",
    "NE": "Nerokourou",
    "PA": "Papoura",
    "PL": "Platanos",
    "PO": "Poros",
    "PR": "Prasa",
    "SK": "Skoteino",
    "TR": "Troullos",
    "VR": "Vrysinas",
    "ARM": "Armenoi",
    "ANZ": "Anemospilia",
    "SAM": "Samothrace",
    "TEL": "Tel Haror",
    "MIL": "Miletos",
    "MEL": "Melos",
    "KY": "Kythera",
}

# Pre-registered blind site-level holdout (entire regional archives & sanctuaries)
BLIND_HOLDOUT_SITES = {
    "Khania",       # Western Crete palatial/administrative archive
    "Zakros",       # Far-East Crete palatial archive
    "Palaikastro",  # East Crete town & major Libation Formula sanctuary
    "Syme",         # Kato Syme mountain sanctuary (Libation Formula)
    "Tylissos",     # Central Crete villa accounting archive
    "Psykhro",      # Dictaean Cave sanctuary
    "Troullos",     # Sanctuary Libation Formula
}


def normalize_site(doc_id: str, raw_site: Optional[str]) -> str:
    s = (raw_site or "").strip()
    if s in SITE_PREFIX_MAP:
        return SITE_PREFIX_MAP[s]
    if s:
        return s
    prefix = doc_id.split()[0].upper()
    return SITE_PREFIX_MAP.get(prefix, prefix)


@dataclass
class SignInfo:
    sign_id: str
    unicode_char: Optional[str]
    reading: str
    phonetic: Optional[str]
    consonant: Optional[str]
    vowel: Optional[str]
    is_standard_lb: bool
    is_unread: bool
    category: str
    occurrences: int
    documents: int
    roles: Dict[str, int] = field(default_factory=dict)


@dataclass
class WordRecord:
    doc_id: str
    site: str
    doc_type: str
    period: str
    word_index: int
    raw: str
    tokens: List[str]          # Canonical syllabogram readings (e.g. ['a', 'ta', 'i', '*301', 'wa', 'ja'])
    intact_left: bool          # False if starts with ']' or lacuna
    intact_right: bool         # False if ends with '[' or lacuna
    has_uncertain: bool        # True if '?' or dotted reading present
    source: str                # 'words' or 'unicode_fallback'

    @property
    def intact(self) -> bool:
        return self.intact_left and self.intact_right and len(self.tokens) >= 1

    @property
    def canonical(self) -> str:
        return "-".join(self.tokens)


@dataclass
class DocumentRecord:
    doc_id: str
    site: str
    doc_type: str
    period: str
    scribe: str
    unicode_text: str
    unicode_signs: List[str]   # Sequence of mapped sign_ids (excl. lacunae/dividers/numerals)
    raw_words: List[str]
    words: List[WordRecord]
    sigla_signs: List[Dict[str, Any]]
    sources: List[str]
    has_numerals: bool
    numeral_count: int
    split: str = "explore"


def load_sign_catalog() -> Tuple[Dict[str, SignInfo], Dict[str, str], Dict[str, str]]:
    """
    Returns:
      signs: sign_id -> SignInfo
      uni_to_sign: unicode_char -> sign_id
      reading_to_sign: canonical_reading -> sign_id
    """
    raw = json.loads((DATA_EXT / "navarre_signs.json").read_text(encoding="utf-8"))
    signs: Dict[str, SignInfo] = {}
    uni_to_sign: Dict[str, str] = {}
    reading_to_sign: Dict[str, str] = {}

    for sid, info in raw.items():
        if sid == "provenance" or not isinstance(info, dict):
            continue
        uni = info.get("unicode")
        cat = info.get("category") or "unknown"
        phon = info.get("phonetic")
        # Determine canonical reading
        corpus_r = info.get("corpus_readings") or {}
        # Prefer standard LB phonetic if high confidence, else *NNN for unread/disputed
        is_std = False
        cons, vow = None, None
        reading = sid
        if isinstance(phon, str) and phon.lower() in STANDARD_LB_SYLLABLES and info.get("confidence") == "high":
            reading = phon.lower()
            cons, vow = STANDARD_LB_SYLLABLES[reading]
            is_std = True
        elif isinstance(phon, str) and phon.lower() in COMPLEX_LB_SYLLABLES and info.get("confidence") == "high":
            reading = phon.lower()
            cons, vow = COMPLEX_LB_SYLLABLES[reading]
            is_std = True
        else:
            # Check if corpus_readings gives a standard *NN token or reading
            m_ab = re.match(r"^AB(\d+[a-z]?)$", sid)
            m_a = re.match(r"^A(\d+[a-z]?)$", sid)
            if m_ab:
                num = m_ab.group(1).lstrip("0") or "0"
                # Check if primary corpus reading is a standard syllable
                top_r = max(corpus_r.items(), key=lambda kv: kv[1])[0] if corpus_r else ""
                if top_r.lower() in STANDARD_LB_SYLLABLES:
                    reading = top_r.lower()
                    cons, vow = STANDARD_LB_SYLLABLES[reading]
                    is_std = True
                elif top_r.lower() in COMPLEX_LB_SYLLABLES:
                    reading = top_r.lower()
                    cons, vow = COMPLEX_LB_SYLLABLES[reading]
                    is_std = True
                else:
                    reading = f"*{num}"
            elif m_a:
                num = m_a.group(1).lstrip("0") or "0"
                reading = f"*{num}"
            else:
                reading = sid

        is_unread = (not is_std) and (cat == "syllabogram" or sid.startswith("A3") or reading.startswith("*"))
        si = SignInfo(
            sign_id=sid,
            unicode_char=uni,
            reading=reading,
            phonetic=phon,
            consonant=cons,
            vowel=vow,
            is_standard_lb=is_std,
            is_unread=is_unread,
            category=cat,
            occurrences=int(info.get("occurrences") or 0),
            documents=int(info.get("documents") or 0),
            roles=dict(info.get("roles") or {}),
        )
        signs[sid] = si
        if uni:
            uni_to_sign[uni] = sid
        if reading not in reading_to_sign or si.occurrences > signs[reading_to_sign[reading]].occurrences:
            reading_to_sign[reading] = sid

    # Add unmapped Unicode Linear A characters found in corpus (fractions & variants)
    extra_uni = {
        "\U00010647": ("A100-102", "logogram", "VIR"),
        "\U0001064F": ("A131c", "logogram", "VINc"),
        "\U0001061B": ("AB28b", "syllabogram", "*28b"),
        "\U000106A1": ("A401", "logogram", "VAS"),
        "\U00010749": ("A709-2", "fraction", "L2"),
        "\U0001074A": ("A709-3", "fraction", "L3"),
        "\U0001074B": ("A709-4", "fraction", "L4"),
        "\U0001074C": ("A709-6", "fraction", "L6"),
        "\U00010751": ("A714", "fraction", "ABB"),
        "\U00010752": ("A715", "fraction", "BB"),
        "\U00010754": ("A726", "fraction", "EYYY"),
        "\U00010767": ("A807", "fraction", "A807"),
    }
    for ch, (sid, cat, rd) in extra_uni.items():
        if ch not in uni_to_sign:
            uni_to_sign[ch] = sid
            if sid not in signs:
                signs[sid] = SignInfo(
                    sign_id=sid, unicode_char=ch, reading=rd, phonetic=None,
                    consonant=None, vowel=None, is_standard_lb=False,
                    is_unread=(cat == "syllabogram"), category=cat,
                    occurrences=0, documents=0, roles={},
                )

    return signs, uni_to_sign, reading_to_sign


# Pure commodity / vessel / editorial annotations in lineara.xyz word transcriptions (NOT syllabograms)
NON_SYLLABOGRAM_TOKENS = {
    "vs", "vin", "ole", "gra", "vir", "vir+", "fic", "cyp", "cyp+d", "ovm", "sus",
    "bos", "cap", "far", "hord", "oliv", "tla", "vas", "unclassified", "lacuna",
    "erased", "vestigia", "x", "xx", "...",
}


def is_editorial_or_logogram_token(tok: str) -> bool:
    if tok in NON_SYLLABOGRAM_TOKENS:
        return True
    if "+" in tok:  # compound ligature / logogram (e.g. *304+pa, cyp+d, vir+)
        return True
    m = re.match(r"^\*(\d+)", tok)
    if m:
        num = int(m.group(1))
        # A400-A418 are VAS (vessel) logograms; A500+ are compound logograms / fractions
        if num >= 400:
            return True
    if re.match(r"^a[45678]\d\d", tok):
        return True
    return False


def parse_word_string(raw: str) -> Tuple[List[str], bool, bool, bool]:
    """
    Parse a hyphenated Linear A word transcription (e.g. 'a-ta-i-*301-wa-ja', ']si-ru[', 'ja-sa-sa-ra-me')
    into clean syllabogram tokens + intactness flags.
    """
    s = raw.strip()
    intact_left = not (s.startswith("]") or s.startswith("...") or s.startswith("·"))
    intact_right = not (s.endswith("[") or s.endswith("..."))
    has_uncertain = ("?" in s) or ("\u0323" in s)

    # Detect internal lacunae like [?] or [unclassified] or [...]
    has_internal_lacuna = bool(re.search(r"\[\s*(\?|unclassified|\.\.\.|x+)\s*\]", s, flags=re.IGNORECASE))
    if has_internal_lacuna:
        s = re.sub(r"\[\s*(\?|unclassified|\.\.\.|x+)\s*\]", "-LACUNA-", s, flags=re.IGNORECASE)

    # Remove brackets and whitespace markers around tokens
    cleaned = s.replace("[", "").replace("]", "").replace("?", "").replace("!", "")
    cleaned = unicodedata.normalize("NFD", cleaned)
    cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch) != "Mn")
    cleaned = cleaned.strip("-•·. ")

    if not cleaned:
        return [], False, False, has_uncertain

    raw_parts = [p.strip() for p in re.split(r"[-–—]", cleaned) if p.strip()]
    tokens: List[str] = []
    for p in raw_parts:
        pl = p.lower()
        if pl == "lacuna":
            intact_right = False
            continue
        # Normalize *056 -> *56, a301 -> *301, 301 -> *301
        if pl in READING_ALIASES:
            pl = READING_ALIASES[pl]
        elif re.match(r"^\*0+\d+", pl):
            pl = "*" + pl[1:].lstrip("0")
        elif re.match(r"^\d{2,3}[a-z]?$", pl):
            pl = "*" + pl.lstrip("0")
        elif pl.startswith("ab") and re.match(r"^ab\d+[a-z]?$", pl):
            pl = "*" + pl[2:].lstrip("0")
        elif pl.startswith("a") and re.match(r"^a3\d\d[a-z]?$", pl):
            pl = "*" + pl[1:]
        # Drop pure numeric/fraction tokens or vessel/commodity editorial labels
        if re.match(r"^[\d/.,]+$", pl):
            continue
        if is_editorial_or_logogram_token(pl):
            # If the whole entry is a vessel/commodity logogram label (e.g. *411-vs, ole[), skip it
            continue
        tokens.append(pl)

    if has_internal_lacuna:
        intact_right = False
    return tokens, intact_left, intact_right, has_uncertain


def is_aegean_numeral(cp: int) -> bool:
    return 0x10107 <= cp <= 0x10133


def is_lacuna_char(cp: int) -> bool:
    return 0x1076B <= cp <= 0x1076F


def load_corpus(use_saved_splits: bool = True) -> Tuple[List[DocumentRecord], Dict[str, SignInfo], Dict[str, str]]:
    """
    Load the complete canonical Linear A corpus.
    """
    raw = json.loads((DATA_EXT / "navarre_corpus.json").read_text(encoding="utf-8"))
    signs, uni_to_sign, reading_to_sign = load_sign_catalog()

    saved_splits: Dict[str, str] = {}
    if use_saved_splits and SPLITS_PATH.exists():
        sp = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
        saved_splits = sp.get("doc_splits", {})

    docs: List[DocumentRecord] = []
    for doc_id in sorted(raw.keys()):
        rec = raw[doc_id]
        site = normalize_site(doc_id, rec.get("site"))
        doc_type = (rec.get("type") or "unknown").strip()
        period = (rec.get("period") or rec.get("gorila_dating") or "").strip()
        scribe = (rec.get("scribe") or rec.get("gorila_scribe") or "").strip()
        utext = rec.get("unicode_text") or ""
        sigla_signs = rec.get("signs") or []
        raw_words = rec.get("words") or []
        sources = rec.get("sources") or []

        # Extract unicode sign sequence + numerals
        u_signs: List[str] = []
        num_cnt = 0
        for ch in utext:
            cp = ord(ch)
            if is_aegean_numeral(cp):
                num_cnt += 1
            elif ch in uni_to_sign:
                u_signs.append(uni_to_sign[ch])

        # Parse explicitly segmented words
        parsed_words: List[WordRecord] = []
        for idx, rw in enumerate(raw_words):
            if not isinstance(rw, str) or not rw.strip():
                continue
            toks, il, ir, unc = parse_word_string(rw)
            if toks:
                parsed_words.append(WordRecord(
                    doc_id=doc_id,
                    site=site,
                    doc_type=doc_type,
                    period=period,
                    word_index=idx,
                    raw=rw,
                    tokens=toks,
                    intact_left=il,
                    intact_right=ir,
                    has_uncertain=unc,
                    source="words",
                ))

        # Determine split
        if doc_id in saved_splits:
            split = saved_splits[doc_id]
        else:
            split = "blind_holdout" if site in BLIND_HOLDOUT_SITES else "explore"

        docs.append(DocumentRecord(
            doc_id=doc_id,
            site=site,
            doc_type=doc_type,
            period=period,
            scribe=scribe,
            unicode_text=utext,
            unicode_signs=u_signs,
            raw_words=raw_words,
            words=parsed_words,
            sigla_signs=sigla_signs,
            sources=sources,
            has_numerals=(num_cnt > 0),
            numeral_count=num_cnt,
            split=split,
        ))

    return docs, signs, reading_to_sign


def get_syllable_cv(token: str) -> Optional[Tuple[str, str]]:
    """Return (consonant, vowel) for a standard Linear B syllabogram token, else None."""
    if token in STANDARD_LB_SYLLABLES:
        return STANDARD_LB_SYLLABLES[token]
    if token in COMPLEX_LB_SYLLABLES:
        return COMPLEX_LB_SYLLABLES[token]
    return None


def freeze_splits(docs: List[DocumentRecord]) -> Dict[str, Any]:
    """Freeze deterministic site-level blind holdout splits to data/processed/splits.json."""
    DATA_PROC.mkdir(parents=True, exist_ok=True)
    doc_splits = {d.doc_id: d.split for d in docs}
    site_summary = {}
    for split_name in ("explore", "blind_holdout"):
        sub = [d for d in docs if d.split == split_name]
        sites = sorted({d.site for d in sub})
        site_summary[split_name] = {
            "n_docs": len(sub),
            "n_word_docs": sum(1 for d in sub if d.words),
            "n_words": sum(len(d.words) for d in sub),
            "n_intact_words": sum(1 for d in sub for w in d.words if w.intact),
            "n_unicode_signs": sum(len(d.unicode_signs) for d in sub),
            "n_sites": len(sites),
            "sites": sites,
        }
    payload = {
        "seed": SEED,
        "policy": "Strict site-level blind holdout (entire regional Minoan archives & sanctuaries held out until exp05)",
        "blind_holdout_sites": sorted(BLIND_HOLDOUT_SITES),
        "summary": site_summary,
        "doc_splits": doc_splits,
    }
    SPLITS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload
