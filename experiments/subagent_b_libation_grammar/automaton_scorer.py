"""
Reusable Probabilistic Slot-Transition Automaton for the Minoan Libation Formula.
Trained strictly on EXPLORE split parameters; can be applied blindly to held-out
sanctuary inscriptions (PK, SY, PS, TL) without any parameter tuning.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple


# Canonical ordered formula slots (excluding START / END)
FORMULA_SLOTS = [
    "S1_OPENING",    # (j)a-ta-i-*301-wa-ja/e/u-ja, a-na-ti-*301-wa-ja, ta-na-i-*301-u-ti-nu
    "S2_LOC_EPITH",  # (j)a-di-ki-te-te/tu, i-da-a, se-to-i-ja, sanctuary/toponym/epithet slot
    "S3_THEONYM",    # (j)a-sa-sa-ra-me/ma/*325, (i-)da-ma-te
    "S4_OFFERING",   # u-na-(ru-)ka-na-si/ti, ]na-si
    "S5_IPINAMA",    # i-pi-na-ma
    "S6_SIRUTE",     # si-ru-te
    "S7_CLOSING",    # ta-na-ra-te-u-ti-nu, closing votive / auxiliary phrases
]

SLOT_INDEX = {s: i for i, s in enumerate(FORMULA_SLOTS)}


def classify_formula_word(canonical: str, raw: str = "") -> Tuple[Optional[str], str]:
    """
    Deterministic, Explore-derived lexical/morphological slot classifier for
    Libation Formula words (handles fragmentary breaks and pre-registered
    morphological alternations like JA-/A-, -WA-JA/-U-JA/-WA-E, -ME/-MA, -TE/-TI/-TU, -SI/-TI).

    Returns (slot_name or None, rule_matched).
    """
    c = canonical.lower().strip("-")
    r = raw.lower()
    if not c:
        return None, "empty"

    # S1: (J)A-TA-I-*301-WA-JA / -U-JA / -WA-E / A-NA-TI-*301-WA-JA / TA-NA-I-*301-U-TI-NU / ]*301-WA[
    if re.search(r"(^|-)(j?a-)?(ta-i|na-ti)-\*301-(wa|u)-(ja|e)", c):
        return "S1_OPENING", "atai_301_waja_full"
    if re.search(r"(^|-)ta-na-i-\*301", c):
        return "S1_OPENING", "tanai_301_opening"
    if re.search(r"(^|-)\*301-(wa|u)(-(ja|e))?$", c) and ("]" in r or "[" in r):
        return "S1_OPENING", "301_wa_fragment"
    if re.search(r"^(j?a-)?ta-i-\*301", c):
        return "S1_OPENING", "atai_301_prefix"
    if re.search(r"^ta-na-su-te", c):
        return "S1_OPENING", "tanasute_opening"

    # S5: I-PI-NA-MA (check before generic patterns)
    if re.search(r"(^|-)i-pi-na-ma($|-)", c) or c in ("i-pi-na", "pi-na-ma"):
        return "S5_IPINAMA", "ipinama_exact"

    # S6: SI-RU-TE (and fragmentary si-ru[ / ]ru-te)
    if re.search(r"(^|-)si-ru-t[eiu]($|-)", c):
        return "S6_SIRUTE", "sirute_exact"
    if c in ("si-ru", "ru-te") and ("[" in r or "]" in r):
        return "S6_SIRUTE", "sirute_fragment"

    # S3: (J)A-SA-SA-RA-ME / -MA / -*325 / A-SA-SA-*802-ME / SA-RA-ME / JA-SA-SA[
    if re.search(r"(j?a-)?sa-sa-ra-(me|ma|\*\d+)", c):
        return "S3_THEONYM", "asasara_full"
    if re.search(r"(j?a-)?sa-sa-(me|ma)$", c) and "*802" in r:
        return "S3_THEONYM", "asasara_802_variant"
    if re.search(r"^(j?a-)?sa-sa(-ra)?$", c) and ("[" in r or "]" in r or len(c.split("-")) >= 3):
        return "S3_THEONYM", "asasara_fragment"
    if c == "sa-ra-me" and ("[" in r or "]" in r or True):
        # sa-ra-me in IO Za 12 is second line of ja-sa | sa-ra-me
        return "S3_THEONYM", "sarame_part"
    if re.search(r"^(i-)?da-ma-t[ei]($|-)", c):
        return "S3_THEONYM", "idamate_theonym"

    # S4: U-NA-(RU-)KA-NA-SI / -TI / U-NA-KA[ / U-NA-RU-KA[ / ]NA-SI
    if re.search(r"^u-na-(ru-)?ka-na-(si|ti)$", c):
        return "S4_OFFERING", "unakanasi_full"
    if re.search(r"^u-na-(ru-)?ka(-na)?$", c):
        return "S4_OFFERING", "unakanasi_prefix"
    if c == "na-si" and r.startswith("]"):
        return "S4_OFFERING", "nasi_suffix_fragment"

    # S2: (J)A-DI-KI-TE-TE/TU / I-DA-A / I-DA[ / SE-TO-I-JA / Dikte/Ida toponyms
    if re.search(r"^(j?a-)?di-ki-t[eiu](-t[eiu])?$", c):
        return "S2_LOC_EPITH", "dikte_toponym"
    if c in ("i-da-a", "se-to-i-ja"):
        return "S2_LOC_EPITH", "ida_setoija_toponym"
    if c == "i-da" and ("[" in r or "]" in r):
        return "S2_LOC_EPITH", "ida_fragment"

    # S7: TA-NA-RA-TE-U-TI-NU / ]U-TI-NU
    if re.search(r"ta-na-ra-te-u-ti-nu", c) or (c == "u-ti-nu" and r.startswith("]")):
        return "S7_CLOSING", "utinu_closing"

    return None, "unmatched"


def score_slot_sequence(
    slot_seq: List[str],
    transition_probs: Dict[str, Dict[str, float]],
) -> Dict[str, Any]:
    """
    Score an observed sequence of formula slots (e.g. ['S1_OPENING', 'S2_LOC_EPITH', 'S3_THEONYM', 'S5_IPINAMA', 'S6_SIRUTE'])
    using an Explore-trained Markov slot-transition automaton.
    """
    if not slot_seq:
        return {
            "n_slots": 0,
            "log_prob": 0.0,
            "avg_log_prob": 0.0,
            "null_log_prob": 0.0,
            "log_likelihood_ratio": 0.0,
            "n_transitions": 0,
            "n_forward_monotonic": 0,
            "monotonicity_rate": None,
        }

    states = ["START"] + slot_seq + ["END"]
    n_target_states = len(FORMULA_SLOTS) + 1  # S1..S7 + END
    log_p = 0.0
    n_trans = len(states) - 1
    for a, b in zip(states[:-1], states[1:]):
        p = transition_probs.get(a, {}).get(b, 1e-6)
        log_p += math.log(max(p, 1e-9))

    # Uniform-order null over all possible next states (S1..S7 + END)
    null_log_p = n_trans * math.log(1.0 / n_target_states)

    # Monotonicity among internal formula slot pairs (strictly increasing canonical slot index)
    internal_pairs = list(zip(slot_seq[:-1], slot_seq[1:]))
    n_mono = sum(1 for a, b in internal_pairs if SLOT_INDEX[b] > SLOT_INDEX[a])
    mono_rate = (n_mono / len(internal_pairs)) if internal_pairs else None

    return {
        "n_slots": len(slot_seq),
        "log_prob": round(log_p, 6),
        "avg_log_prob": round(log_p / n_trans, 6),
        "null_log_prob": round(null_log_p, 6),
        "log_likelihood_ratio": round(log_p - null_log_p, 6),
        "n_internal_pairs": len(internal_pairs),
        "n_forward_monotonic": n_mono,
        "monotonicity_rate": round(mono_rate, 6) if mono_rate is not None else None,
    }
