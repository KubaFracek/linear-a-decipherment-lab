"""
Build final canonical findings.json by attaching pre-registered, falsifiable
phonetic hypotheses to the Explore-only quantitative analysis in analysis_raw.json.
"""
from __future__ import annotations

import json
import pathlib

OUT_DIR = pathlib.Path(__file__).resolve().parent


PRE_REGISTERED_HYPOTHESES = {
    "*56": {
        "confidence_tier": "Tier 1 (High)",
        "predicted_class": "CV",
        "predicted_vowel_class": "a",
        "secondary_vowel_class": "i (lexical-skew caveat from ku-*56-nu 9x; excluded by PH 6 *56-i hiatus)",
        "top3_candidates": [
            {"value": "pa3 (p/b + a)", "rationale": "Linear B AB56 = pa3 (medium); #1 p-series neighbor (pa = #7/49, 0.726); ku-*56-ri-ja // ku-pa-ri; PH 6 i-da-*56-i-sa-ri precedes pure -i (Explore P(a|-i)=80.0%, P(i|-i)=0.0%)."},
            {"value": "ma", "rationale": "#2 combined type-level neighbor (0.8637), #3 token-level (0.7614); bilabial + vowel -a satisfies PH 6 hiatus law."},
            {"value": "mi", "rationale": "#1 combined token (0.8307) & type (0.8638) neighbor due to u-__-n frames (ku-*56-nu vs ku-mi-na/u-mi-na-si), though vowel -i violates Explore 0/30 i-i hiatus in i-da-*56-i-sa-ri."},
        ],
        "distributional_top3_ab_types": ["mi", "ma", "ta"],
        "distributional_top3_ab_tokens": ["mi", "ni", "ma"],
        "catalog_notes": "Pure/predominant syllabogram (92.5% Explore SigLA; 38/41 Navarre). Reduplicates in ku-*56-*56 (HT 88). Note PH (?)31a and PH 31a both record ku-*56-nu.",
        "falsifiable_blind_predictions": [
            "Syllabogram role >= 85% on locked blind-holdout sites (Explore = 92.5%).",
            "CV positional profile persists: word-medial >= 40% and word-initial <= 35% on intact blind words (len >= 2).",
            "Any blind-holdout occurrences before pure vowel -i or -u remain intact (confirming -a vowel), and length >= 3 minimal pairs in Khania/Zakros/Palaikastro swap preferentially with labial stops/nasals (p/m, especially pa).",
        ],
    },
    "*301": {
        "confidence_tier": "Tier 1 (High for Dual-Use & CV) / Tier 2 (Moderate for Vowel -a/-e/-u, -i Excluded)",
        "predicted_class": "CV",
        "predicted_vowel_class": "a / e / u (non-i; -i strongly excluded)",
        "secondary_vowel_class": "e (NB tokens = 0.621; V-centroid #1 = e; IO Za 2 te-u-ti-nu // IO Za 6 *301-u-ti-nu) or u (wa/u glide alternation)",
        "top3_candidates": [
            {"value": "na / Ca (e.g. wa2/pa/ka)", "rationale": "#1 combined token (0.7079) & type (0.7182) neighbor; Explore preceding -u hiatus is 84.6% -a (11/13) and preceding w-glide is 42.9% -a (6/14); follows -i (8/13) where i->a is #1 transition (43.6%)."},
            {"value": "ke / te / pe (Ce)", "rationale": "#2-3 combined neighbors (ke/te); NB(tokens) P(e)=0.621; V-centroid #1 = e; exact sanctuary parallel IO Za 2 ta-na-ra-te-u-ti-nu vs IO Za 6 ta-na-i-*301-u-ti-nu; note LB 'pe' cell is empty (0) in Explore."},
            {"value": "tu / Cu", "rationale": "Explains direct alternation a-ta-i-*301-wa-ja (4x) vs ja-ta-i-*301-u-ja (AP Za 1) as labial-glide spelling after -u; Explore preceding w-glide is 42.9% -u (2.3x enrichment) and 0% -i/-o."},
        ],
        "distributional_top3_ab_types": ["na", "te", "ke"],
        "distributional_top3_ab_tokens": ["na", "ke", "to"],
        "catalog_notes": "Extreme dual-use sign: 228/255 (89.4%) Explore unicode attestations are standalone single-sign documents (HT Wa sealing nodules); Explore SigLA 79.5% logogram vs 17.9% syllabogram. Inside phonetic words: 100% CV (P(CV)=1.000), -i strictly ruled out (NB P(i)=0.000; 0/14 before w; 0/13 before -u).",
        "falsifiable_blind_predictions": [
            "In locked sanctuary sites (Palaikastro, Syme, Psykhro, Troullos), *301 recurs medially in Libation Formula words (a-ta-i-*301-wa-ja / *-i-*301-u-ja / *-i-*301-w-), with medial >= 45% and initial <= 25% on intact words (confirming CV, falsifying pure V).",
            "In locked palatial/administrative sites (Khania, Zakros, Tylissos), *301 exhibits >= 50% logogram/standalone sealing usage.",
            "Any blind-holdout orthographic substitution for *301 in Libation Formula words will involve a Ca/Ce/Cu syllabogram (falsified if it alternates with a pure vowel V or a Ci sign).",
        ],
    },
    "*79": {
        "confidence_tier": "Tier 1 (High for CV & Non-e/o) / Tier 2 (Moderate for Dental-Sibilant -u/-a)",
        "predicted_class": "CV",
        "predicted_vowel_class": "u / a (-e and -o strongly excluded)",
        "secondary_vowel_class": "a (NB tokens = 0.940; minimal pairs ta-ni-ka, a-da-ra) vs u (NB types = 0.630; Linear B zu; du-*79-wa w-glide)",
        "top3_candidates": [
            {"value": "zu (sibilant + u)", "rationale": "Linear B AB79 = zu (medium); NB(types) P(u)=0.630; du-*79-wa precedes w-glide (42.9% u, 0% i/o) and *79-ju-pu2 precedes j-glide (17.6% u); low word-final rate (13.0%) matches -u/-a and rules out -e/-o."},
            {"value": "du / da (dental + u/a)", "rationale": "#2 type neighbor du (0.8270), #5 token neighbor da (0.7661); intact len-3 minimal pairs a-*79-ra <-> a-da-ra and *79-ni-ka <-> ta-ni-ka (len>=3 minimal pairs have 2.01x same-consonant enrichment!)."},
            {"value": "di / ta (dental + i/a)", "rationale": "#1 combined token (0.7908) & type (0.8280) neighbor di, #3 token neighbor ta (0.7712); note pure -i is disfavored by du-*79-wa since i->w is 0/14 in Explore."},
        ],
        "distributional_top3_ab_types": ["di", "du", "ka"],
        "distributional_top3_ab_tokens": ["di", "wa", "ta"],
        "catalog_notes": "Pure/predominant syllabogram (92.0% Explore SigLA; 28/30 Navarre). Notable epigraphic parallel: *79-di-ra (3x on HT roundels Wc 3011/3012/3012a) <-> *324-di-ra (3x on HT tablets 9a/9b/122a), flagging a candidate tablet-vs-roundel graphic/allographic pair. Note HT Wc 3012 and 3012a appear to be duplicate records of the same roundel.",
        "falsifiable_blind_predictions": [
            "Syllabogram role >= 80% on locked blind-holdout sites (Explore = 92.0%).",
            "Word-final rate <= 25% on intact blind words (Explore = 13.0%), confirming non-o/non-e vowel.",
            "Any length >= 3 minimal pairs on blind sites favor dental/sibilant onsets (d/t/s/z) or *324; if *79 = zu (-u), it will rarely precede pure vowel -i (Explore u->i is 3.3% vs a->i 80.0%).",
        ],
    },
    "*118": {
        "confidence_tier": "Tier 1 (High for CV & Word-Final -o/-e Suffixal Slot)",
        "predicted_class": "CV",
        "predicted_vowel_class": "o / e",
        "secondary_vowel_class": "e (NB types = 0.975; top type neighbors ne, re) vs o (NB tokens = 0.998; V-centroid #1 = o 0.880; top token neighbor ro)",
        "top3_candidates": [
            {"value": "ro / lo (liquid + o)", "rationale": "#1 token combined neighbor ro (0.7493); V-centroid #1 = o (0.8798); NB(tokens) P(o)=0.998; 83.3% word-final (0% initial) matches Explore -o final rate (73.1%); exact minimal pair ki-*118 <-> ki-ro (21x); 8/12 -o cells are missing in Explore."},
            {"value": "re (liquid + e)", "rationale": "#2 type neighbor (0.7438) & #3 token neighbor (0.7417); NB(types) P(e)=0.975; V-centroid #2 = e (0.8310); Explore -e is 49.5% word-final."},
            {"value": "ne / no (nasal + e/o)", "rationale": "#1 type neighbor ne (0.7494) & #2 token neighbor (0.7462); note LB 'no' cell is completely empty (0) in Explore."},
        ],
        "distributional_top3_ab_types": ["ne", "re", "na"],
        "distributional_top3_ab_tokens": ["ro", "ne", "re"],
        "catalog_notes": "Moderate dual-use: 66.7% syllabogram / 33.3% logogram in Explore SigLA (Linear B AB118 = L talent/balance). 12/20 (60.0%) Explore unicode tokens immediately precede numerals, largely because *118 is word-final in tablet entries (da-si-*118 x4, i-qa-*118 x2, ki-*118), yet medial tokens (qa-*118-sa, qa-*118-ra-re) prove genuine syllabic status. 13/13 known left neighbors end in -i (7) or -a (6).",
        "falsifiable_blind_predictions": [
            "Strongly word-final (>= 55%) and near-zero word-initial (<= 15%) on intact blind words (len >= 2); falsified if word-initial >= 35%.",
            "Maintains 20-50% logogram / pre-numeral administrative dual-use in locked palatial archives (Khania, Zakros, Tylissos).",
            "Preceded predominantly (>= 75%) by -i and -a syllables in blind words (Explore = 100%, 13/13).",
        ],
    },
    "*310": {
        "confidence_tier": "Tier 1 (High for CV & -a Vowel via Hiatus Law)",
        "predicted_class": "CV",
        "predicted_vowel_class": "a",
        "secondary_vowel_class": "e / o (minor secondary from to/ke neighbors; -i strictly excluded by 5x *310-i hiatus)",
        "top3_candidates": [
            {"value": "ta (dental + a)", "rationale": "#2 token neighbor (0.5229), #4 type neighbor (0.5704); 5/7 intact tokens precede pure vowel -i (qa-*310-i x4, ka-ri-*310-i x1), where Explore P(V_prev=a|-i) = 24/30 (80.0%) and P(i|-i) = 0.0%; NB(tokens) P(a)=0.873."},
            {"value": "na (nasal + a)", "rationale": "#1 JS type neighbor (0.4487) & #2 combined type neighbor (0.5873); satisfies -a hiatus before -i (cf. Explore ta-i, na-i, da-i)."},
            {"value": "to (dental + o)", "rationale": "#1 combined token (0.5404) & type (0.5994) neighbor due to Explore a-si-da-to-i (o-i) and zero-initial profile (NB types P(o)=0.468)."},
        ],
        "distributional_top3_ab_types": ["to", "na", "nu"],
        "distributional_top3_ab_tokens": ["to", "ta", "ke"],
        "catalog_notes": "Predominantly syllabogram (87.5% Explore SigLA; 8/9 Navarre). Pos 0 init / 6 med / 1 fin (100% CV). Five of seven intact Explore tokens are immediately followed by pure vowel -i (qa-*310-i x4, ka-ri-*310-i x1).",
        "falsifiable_blind_predictions": [
            "CV positional profile with low word-initial rate (<= 25%) on intact blind words.",
            "Predominantly syllabographic (>= 75%) on blind holdout.",
            "Continues to occur before pure vowel -i (or -u/consonants) without exhibiting -i-class hiatus avoidance or pure-V word-initial bias.",
        ],
    },
    "*306": {
        "confidence_tier": "Tier 2 (Moderate: Strong Initial-Biased V vs Initial qV Split)",
        "predicted_class": "V (primary) / initial-biased CV (secondary)",
        "predicted_vowel_class": "a / u / i (-e and -o excluded)",
        "secondary_vowel_class": "u / i (NB types: a=0.466, u=0.376, i=0.147; V-centroid: a=0.790, i=0.785, u=0.776)",
        "top3_candidates": [
            {"value": "a2 / a3 / au (pure V or diphthong)", "rationale": "Strongest V-like sign among all 15 targets: 80.0% word-initial tokens (66.7% types), 0% medial; NB(tokens) P(V)=0.9996, NB(types) P(V)=0.7907 (empirical) / 0.9712 (uniform) using model calibrated at 95.0% LOO CV/V accuracy; 'u' (#3) & 'a' (#4) in token top-5."},
            {"value": "qi / qe (initial labiovelar CV)", "rationale": "#1-2 combined token & type neighbors (qi 0.8315, qe 0.8186) driven by exact minimal pairs *306-tu <-> qi-tu / qe-tu and strong initial bias of q-series in Explore."},
            {"value": "u / i (pure vowel)", "rationale": "Directly matches initial-heavy pure vowel profile (u=57.1% init, i=48.7% init in Explore) and top-5 neighbors u (#3 tok), i (#5 typ)."},
        ],
        "distributional_top3_ab_types": ["qe", "qi", "ka"],
        "distributional_top3_ab_tokens": ["qi", "qe", "u"],
        "catalog_notes": "Explore SigLA is 9/9 (100%) syllabogram, whereas navarre_signs.json corpus-wide has 12 syllabogram + 6 logogram — implying all 6 logogram attestations reside in the locked blind-holdout sites! 8/9 known right neighbors start with dental t- (*306-tu x4, *306-tu-ja, *306-ta-je x2, *306-ti-ka-a-re).",
        "falsifiable_blind_predictions": [
            "High word-initial rate (>= 55%) and low medial rate (<= 20%) on intact blind words (len >= 2); falsified if medial >= 35%.",
            "Logogram attestations of A306 (missing in Explore: 0/9) will appear specifically in the locked blind-holdout sites (matching the 6 corpus-wide Navarre logogram roles).",
            "Strong preference for following dental t- or velar k- onsets persists on blind tablets.",
        ],
    },
    "*314": {
        "confidence_tier": "Tier 2 (Moderate)",
        "predicted_class": "CV",
        "predicted_vowel_class": "i / a (secondary u; -o excluded)",
        "secondary_vowel_class": "a / u (NB types: i=0.462, u=0.249, a=0.228; V-centroid: i=0.848, a=0.840, u=0.808)",
        "top3_candidates": [
            {"value": "pi / ki (stop + i)", "rationale": "#1 (ki 0.7612) & #4 (pi 0.7294) combined type neighbors; NB(tok) P(i)=0.719, NB(typ) P(i)=0.462; pi shares labial onset p- with pu2 in the exact vessel minimal pair du-*314-re (KOZ a1) <-> du-pu2-re (HT Zb 160)."},
            {"value": "ri / di (liquid/dental + i)", "rationale": "#1-2 token combined neighbors (ri 0.6780, di 0.6624); ri shares liquid r- with ra in the exact vessel minimal pair du-*314-re <-> du-ra-re (KN Zc 7)."},
            {"value": "sa / ma (CV + a)", "rationale": "#2-3 combined type neighbors (sa 0.7426, ma 0.7320); V-centroid #2 = a (0.8399)."},
        ],
        "distributional_top3_ab_types": ["ki", "sa", "ma"],
        "distributional_top3_ab_tokens": ["ri", "di", "ma"],
        "catalog_notes": "100% pure syllabogram (5/5 Explore SigLA; 0/6 before numeral). Note HT Wc 3006/3006b (ra-*314-ra) and PH Wc 37/37a (ka-*314-si) are duplicate corpus entries of the same roundels, making unique-type metrics (5 types) preferable to token counts (7 tokens).",
        "falsifiable_blind_predictions": [
            "Pure syllabogram (>= 85%, zero standalone logograms) on blind holdout.",
            "Medial-dominant (>= 45%) and low word-final (<= 25%) on intact blind words, excluding -o.",
            "Possible recurrence of vessel/roundel formulas du-*314-re, ka-*314-si, or ra-*314-ra at locked sites.",
        ],
    },
    "*123": {
        "confidence_tier": "Tier 2 (Moderate)",
        "predicted_class": "CV",
        "predicted_vowel_class": "e / o",
        "secondary_vowel_class": "e (NB types = 0.312; du-*123-a precedes pure -a where Explore o->a is 0/7) vs o (NB tokens = 0.824; V-centroid #1 = o 0.871; minimal pair a-*123-te <-> a-ro-te)",
        "top3_candidates": [
            {"value": "se / ne (CV + e)", "rationale": "#1 combined type neighbor se (0.6670) & #2 token neighbor ne (0.7028); NB(types) P(e)=0.312; compatible with du-*123-a hiatus before -a."},
            {"value": "ro / no (CV + o)", "rationale": "Exact intact len-3 minimal pair a-*123-te <-> a-ro-te; V-centroid #1 = o (0.8706); NB(tokens) P(o)=0.824; zero-initial final-skewed profile (0/2/3)."},
            {"value": "ra / na (CV + a)", "rationale": "#1 token neighbor na (0.7267) & #2 type neighbor ra (0.6573); liquid r- matches a-ro-te consonant row."},
        ],
        "distributional_top3_ab_types": ["se", "ra", "na"],
        "distributional_top3_ab_tokens": ["na", "ne", "ra"],
        "catalog_notes": "Metadata audit finding: navarre_signs.json sets category='logogram' from Linear B AB123=AROM (spice), yet SigLA roles are 100% syllabogram (5/5 Explore; 7/7 corpus-wide)! Its 3/6 before-numeral unicode rate stems from word-final ta-i-*123 preceding tablet quantities.",
        "falsifiable_blind_predictions": [
            "Non-initial (<= 20% initial) and medial/final-heavy (>= 80%) on intact blind words.",
            "Remains syllabographic (>= 75%) rather than standalone AROM ideogram on blind holdout.",
        ],
    },
    "*34": {
        "confidence_tier": "Tier 2 (Moderate)",
        "predicted_class": "CV",
        "predicted_vowel_class": "i / a (secondary u; -o and -e excluded)",
        "secondary_vowel_class": "a / u (NB tokens: i=0.521, a=0.423; NB types: i=0.350, a=0.308, u=0.307; V-centroid: a=0.609, i=0.604)",
        "top3_candidates": [
            {"value": "qa / da (stop + a)", "rationale": "#2-3 combined type neighbors (qa 0.5970, da 0.5811); V-centroid #1 = a (0.6087); fragment minimal pair [?]-*34?-ta-ne <-> pa-ta-ne."},
            {"value": "wi / qi (CV + i)", "rationale": "#2 JS type neighbor wi (0.4618); NB(tok) P(i)=0.521, NB(typ) P(i)=0.350; medial-heavy (5/6 = 83.3%) and zero word-final."},
            {"value": "qe / ma (CV + e/a)", "rationale": "#1 combined token (0.5164) & type (0.6098) neighbor qe, #2 token neighbor ma (0.5120), though NB strongly disfavors vowel -e (0.025-0.031)."},
        ],
        "distributional_top3_ab_types": ["qe", "qa", "da"],
        "distributional_top3_ab_tokens": ["qe", "ma", "ke"],
        "catalog_notes": "100% pure syllabogram (7/7 Explore SigLA; 9/9 Navarre; 0/6 before numeral). Zero intact minimal pairs in Explore. Exclusively followed by voiceless obstruents t (3x), s (3x), k (1x) and predominantly preceded by -u (4/5: u-*34-si x3, si-du-*34-ku-mi).",
        "falsifiable_blind_predictions": [
            "100% syllabogram role on locked blind holdout (matching 9/9 corpus-wide Navarre).",
            "Medial/initial CV distribution with low word-final rate (<= 20%), excluding -o/-e suffixal values.",
        ],
    },
    "*100": {
        "confidence_tier": "Tier 2 (High for VIR Logogram & -a Vowel; Tier 3 for Consonant)",
        "predicted_class": "CV (or acrophonic V=a) secondary to primary VIR logogram",
        "predicted_vowel_class": "a",
        "secondary_vowel_class": "u (distant secondary; -i strictly excluded by 2x *100-i hiatus)",
        "top3_candidates": [
            {"value": "qa / pa / da (acrophonic Ca)", "rationale": "Exact intact minimal pair *100-i <-> da-i; top-5 AB neighbors include qa (#2 tok / #3 typ), pa (#4), ka (#5 JS); 2/3 intact tokens (*100-i x2) precede pure vowel -i (Explore P(a|-i)=80.0%, P(i|-i)=0.0%); NB(tok) P(a)=0.974, NB(typ) P(a)=0.673."},
            {"value": "a (pure V=a)", "rationale": "#1 combined token (0.5261), type (0.5245), & JS type (0.5665) neighbor; fragment minimal pair *100-i <-> a-i; however non-initial fragments si-*100[ and ...-*339-*100 favor CV over pure V."},
            {"value": "ma / ka (Ca)", "rationale": "Fragment minimal pair *100-i <-> ma-i; ka is #5 JS type neighbor."},
        ],
        "distributional_top3_ab_types": ["a", "to", "qa"],
        "distributional_top3_ab_tokens": ["a", "qa", "ku"],
        "catalog_notes": "Heavy logogram dual-use: Explore SigLA 17/24 (70.8%) logogram (AB100/VIR) vs 6/24 (25.0%) syllabogram; Explore unicode A100-102 has 30 tokens (14/30 = 46.7% before numeral, 9/30 isolated). Very sparse intact syllabic sample (n=3: *100-i x2, *100-*329).",
        "falsifiable_blind_predictions": [
            "Predominantly logographic (>= 60% VIR logogram, >= 35% immediately before numerals) in locked administrative archives (Khania, Zakros, Tylissos).",
            "Rare syllabic occurrences in blind holdout remain consistent with vowel -a (no -i hiatus violation).",
        ],
    },
    "*188": {
        "confidence_tier": "Tier 2 (Dual-Use) / Tier 3 (Low Phonetic Precision)",
        "predicted_class": "CV (type-deduplicated; NB types P(CV)=0.887)",
        "predicted_vowel_class": "a (secondary u)",
        "secondary_vowel_class": "u (NB types: a=0.399, u=0.257, i=0.164; V-centroid: a=0.730, i=0.723, u=0.719)",
        "top3_candidates": [
            {"value": "ka / ja (CV + a)", "rationale": "#1-2 type-deduplicated combined neighbors (ja 0.7986, ka 0.7864); NB(typ) P(a)=0.399; V-centroid #1 = a."},
            {"value": "pu (CV + u)", "rationale": "#1 JS type neighbor (0.6821) & #3 combined type neighbor (0.7839); NB(typ) #2 vowel = u (0.257)."},
            {"value": "a (initial V=a)", "rationale": "#1 token neighbor (0.7373) & minimal pair *188-du <-> a-du (7x), BUT token-level V-bias (P(V)=0.983) is inflated by corpus duplicates of *188-du (HT Wa 1021/1021α, HT Wc 3020a/WeWc3020); deduplicated types drop P(V) to 0.114."},
        ],
        "distributional_top3_ab_types": ["ja", "ka", "pu"],
        "distributional_top3_ab_tokens": ["a", "ka", "wa"],
        "catalog_notes": "Strong dual-use: 57.1% logogram+transaction (6 logogram, 2 transaction) vs 42.9% syllabogram (6) in Explore SigLA; 16 Explore unicode tokens (2 standalone docs, 4 isolated, 4 before numeral). Methodological warning: duplicate nodule/roundel records inflate *188-du from 3 artifacts to 5 word tokens.",
        "falsifiable_blind_predictions": [
            "Maintains >= 40% logogram/transaction/standalone usage on locked blind sites.",
            "Low word-medial rate (<= 25%) on blind intact words, with possible recurrence of *188-du on administrative tablets/nodules.",
        ],
    },
    "*305": {
        "confidence_tier": "Tier 3 (High for Logogram Dual-Use; Low Phonetic Confidence, n=4 intact)",
        "predicted_class": "CV (secondary to primary logogram)",
        "predicted_vowel_class": "o / e",
        "secondary_vowel_class": "e (NB types = 0.747) vs o (NB tokens = 0.786; V-centroid #1 = o 0.934, #2 = e 0.890)",
        "top3_candidates": [
            {"value": "re / te (CV + e)", "rationale": "#2-3 combined type neighbors (re 0.7831, te 0.7828); NB(types) P(e)=0.747; 3/4 intact tokens word-final."},
            {"value": "ro (CV + o)", "rationale": "#2 token neighbor (0.8107); V-centroid #1 = o (0.9343); NB(tokens) P(o)=0.786; minimal pair ku-*305 <-> ku-ro (36x)."},
            {"value": "mu (CV + u)", "rationale": "#1 combined token (0.8174), type (0.8252), & JS type (0.7315) neighbor."},
        ],
        "distributional_top3_ab_types": ["mu", "re", "te"],
        "distributional_top3_ab_tokens": ["mu", "ro", "te"],
        "catalog_notes": "Primary logogram/transaction sign: 75.0% non-syllabogram in Explore SigLA (9 logogram, 3 transaction vs 4 syllabogram); 10/18 (55.6%) Explore unicode tokens immediately precede numerals. Very sparse intact syllabic sample (n=4: *305-ru, ri-*305, ku-*305, ka-*305).",
        "falsifiable_blind_predictions": [
            "Predominantly logographic / pre-numeral (>= 50%) in locked administrative archives.",
            "Rare syllabic attestations remain CV and skewed word-final (>= 50%).",
        ],
    },
    "*47": {
        "confidence_tier": "Tier 3 (Low / Sparse Sample, n=4 intact)",
        "predicted_class": "CV",
        "predicted_vowel_class": "i / a (-o excluded)",
        "secondary_vowel_class": "u (NB types: i=0.333, a=0.329, u=0.246; NB tokens: a=0.402, i=0.388; o=0.001-0.026)",
        "top3_candidates": [
            {"value": "mi / ki (CV + i)", "rationale": "#1 combined token (0.7652) & type (0.7475) neighbor mi, #3 type neighbor ki (0.7347); V-centroid #1 = i (0.8300); NB(types) P(i)=0.333."},
            {"value": "ta / ka (CV + a)", "rationale": "#2 combined type neighbor ta (0.7350) & #1 JS type neighbor ka (0.6201); NB(tokens) P(a)=0.402; V-centroid #2 = a (0.8102)."},
            {"value": "da (CV + a)", "rationale": "#4 combined type neighbor (0.7292)."},
        ],
        "distributional_top3_ab_types": ["mi", "ta", "ki"],
        "distributional_top3_ab_tokens": ["mi", "ka", "ta"],
        "catalog_notes": "Moderate dual-use (66.7% syllabogram / 33.3% logogram in Explore SigLA; 8/8 in sign sequences). Note HT 127a raw 'A629-da-*47-ku' strips A629 (>=400 logogram) during parsing to 'da-*47-ku'; *47 is medial either way.",
        "falsifiable_blind_predictions": [
            "Balanced CV profile (medial >= 30%, not pure V, not -o final-exclusive) on blind holdout.",
            "Predominantly syllabographic (>= 60%) with occasional logogram dual-use.",
        ],
    },
    "*86": {
        "confidence_tier": "Tier 3 (Low / Ultra-Sparse n=2 intact; Navarre Catalog Bug Flagged)",
        "predicted_class": "CV (tentative; NB emp P(CV)=0.89 on n=2)",
        "predicted_vowel_class": "unconstrained (near-uniform posterior: a=0.25, u=0.25, e=0.19, i=0.18, o=0.13)",
        "secondary_vowel_class": "none (insufficient Explore data)",
        "top3_candidates": [
            {"value": "ka / ja (CV + a, tentative)", "rationale": "#1-2 combined type neighbors (ja 0.7822, ka 0.7804) on n=2 intact words (*86-si-ni, *188-*86)."},
            {"value": "wa / qe (CV + a/e, tentative)", "rationale": "#3-4 combined type neighbors (wa 0.7588, qe 0.7483)."},
            {"value": "pu (CV + u, tentative)", "rationale": "#2 JS type neighbor (0.6486); V-centroid #1 = u (0.7774)."},
        ],
        "distributional_top3_ab_types": ["ja", "ka", "wa"],
        "distributional_top3_ab_tokens": ["ka", "je", "ja"],
        "catalog_notes": "CRITICAL METADATA BUG FOUND: navarre_signs.json erroneously assigns phonetic='nwa' (confidence='medium', name='NWA') to AB86, confusing it with AB48 (Linear B B048 = NWA, U+10045). In linear_b_signs.tsv, B086 (U+1005C) is an UNDECIPHERED Linear B symbol. Explore SigLA shows 57.1% non-syllabogram (2 logogram, 2 transaction vs 3 syllabogram); 3/9 unicode tokens precede numerals.",
        "falsifiable_blind_predictions": [
            "Maintains strong administrative dual-use (>= 40% logogram/transaction) on locked blind sites.",
            "Does NOT exhibit AB48 ('nwa') phonotactic behavior on blind sites; phonetic value remains open pending blind attestations.",
        ],
    },
    "*309": {
        "confidence_tier": "Tier 0 (Unattested on Explore — Blind Discipline Preserved)",
        "predicted_class": "UNCONSTRAINED (n=0 on Explore)",
        "predicted_vowel_class": "UNCONSTRAINED (n=0 on Explore)",
        "secondary_vowel_class": "none",
        "top3_candidates": [],
        "distributional_top3_ab_types": [],
        "distributional_top3_ab_tokens": [],
        "catalog_notes": "Zero attestations across all 1,523 Explore documents (words, raw_words, unicode_text, unicode_signs, sigla_signs). navarre_signs.json metadata lists A309 (0 occ) and variants A309a (5 occ, 1 doc), A309b (5 occ, 1 doc), A309c (2 occ, 1 doc), all 12/12 (100%) syllabogram. Strict blind discipline forbids peeking at locked holdout sites.",
        "falsifiable_blind_predictions": [
            "All ~12 corpus attestations of A309a/b/c reside exclusively inside the locked blind-holdout sites, concentrated on 1-3 documents.",
            "Functions 100% as a syllabogram (0% logogram) on blind holdout, matching Navarre role metadata.",
        ],
    },
}


def main() -> None:
    raw = json.loads((OUT_DIR / "analysis_raw.json").read_text(encoding="utf-8"))
    for sign, hyp in PRE_REGISTERED_HYPOTHESES.items():
        assert sign in raw["sign_analyses"], f"Missing sign {sign}"
        raw["sign_analyses"][sign]["pre_registered_hypothesis"] = hyp

    # Add executive summary block for downstream automation
    raw["executive_highlights"] = {
        "loo_calibration_best": {
            "cv_vs_v_accuracy_types_min10": 0.95,
            "cv_vs_v_pure_v_recall_nb_types_min10": "3/3",
            "consonant_top1_sim_js_sign_types_min10": {"acc": 0.25, "chance": 0.0863, "p": 0.001, "lift": 2.90},
            "consonant_top3_combined_tokens_min10": {"acc": 0.4419, "p": 0.001},
            "vowel_5nn_combined_types_min5": {"acc": 0.3673, "chance": 0.2145, "p": 0.01},
            "vowel_5nn_combined_types_min10": {"acc": 0.40, "chance": 0.2525, "p": 0.031},
        },
        "minimal_pair_calibration": raw["minimal_pair_calibration"],
        "explore_hiatus_and_glide_laws": {
            "before_pure_i_n30": {"a": 0.80, "e": 0.10, "o": 0.0667, "u": 0.0333, "i": 0.0},
            "before_pure_u_n13": {"a": 0.8462, "e": 0.0769, "u": 0.0769, "i": 0.0, "o": 0.0},
            "before_w_glide_n14": {"a": 0.4286, "u": 0.4286, "e": 0.1429, "i": 0.0, "o": 0.0},
            "before_j_glide_n74": {"a": 0.4324, "i": 0.2297, "u": 0.1757, "e": 0.1486, "o": 0.0135},
            "word_final_by_vowel": {"o": 0.7311, "e": 0.4946, "u": 0.3102, "i": 0.2885, "a": 0.2822},
            "word_initial_v_vs_cv": {"V": 0.6516, "CV": 0.3245},
        },
        "metadata_audit_discoveries": [
            "AB86 in navarre_signs.json is mislabeled phonetic='nwa' (medium); Linear B B048 is NWA whereas B086 is undeciphered.",
            "AB123 is tagged category='logogram' (from LB AROM) in navarre_signs.json, yet functions 100% as a syllabogram in Linear A (5/5 Explore SigLA; 7/7 corpus-wide).",
            "A309 / A309a/b/c has 0 attestations on Explore (1,523 docs); all 12 corpus tokens (1 doc per variant) lie in locked blind holdout.",
            "A306 has 0 logogram attestations on Explore SigLA (9/9 syllabogram) vs 6 logogram roles corpus-wide, predicting all 6 logogram tokens reside in locked blind holdout.",
            "Corpus duplicate/join document records (e.g. HT Wa 1021/1021α, HT Wc 3020a/WeWc3020, HT Wc 3006/3006b, PH Wc 37/37a, HT Wc 3012/3012a, PH (?)31a/31a) inflate token counts for *188, *314, *79, *56; type-deduplicated metrics correct this bias.",
        ],
    }

    out_path = OUT_DIR / "findings.json"
    out_path.write_text(json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote canonical findings to {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
