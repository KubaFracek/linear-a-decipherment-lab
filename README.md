# Linear A Decipherment Lab

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT / CC BY-NC-SA 4.0](https://img.shields.io/badge/license-MIT%20%2F%20CC%20BY--NC--SA%204.0-green.svg)](LICENSE)
[![Corpus: 1,884 Linear A Docs](https://img.shields.io/badge/corpus-1%2C884%20Linear%20A%20docs-8B1E1E.svg)](experiments/exp00_corpus_audit/metrics.json)
[![Blind Holdout: 7 Unseen Sites](https://img.shields.io/badge/blind%20holdout-7%20unseen%20sites-black.svg)](experiments/exp05_blind_site_validation/metrics.json)
[![Libation Order: 27/27 Blind](https://img.shields.io/badge/libation%20syntax-27%2F27%20(100%25)%20blind-8B1E1E.svg)](experiments/exp05_blind_site_validation/metrics.json)

A reproducible, pre-registered computational epigraphy laboratory testing **Minoan Linear A** (Crete, ~1800–1450 BCE) across **1,884 collated documents** from **59 archaeological sites**, with a strict **site-level blind holdout** holding out **7 entire unseen regional archives & sanctuaries** (*Khania, Zakros, Palaikastro, Syme, Tylissos, Psykhro, Troullos* — 361 docs, 434 words) until final validation (`exp05`).

![Plate I — Minoan Linear A Epigraphy, Phonology & Formulaic Syntax](assets/lineara_script_primer_plates.png)

![Plate II — Decipherment Atlas of Unread A-Series Signs & Blind Site Verification](assets/lineara_glyph_atlas_discoveries.png)

---

## Key Verified Findings

| Discovery | Explore Split (52 Sites) | Blind Holdout (7 Unseen Sites) | Statistical Calibration |
|---|---|---|---|
| **Linear B (`AB`) → Linear A Phonetic Transfer** | Kober final same-C **10.6%** ($z=+3.59, p=0.001$); pure-V initiality **$p=0.009$**; `u→wV` **$p=0.021$** | Pure-V initiality **$z=+3.17, p=0.008$**; Kober same-V **$p=0.046$**; **91.2%** `AB` token readability | $N=1,000$ exact sign-label permutation nulls |
| **Minoan 3-Vowel `/a, i, u/` Core** | **`/a, i, u/ = 82.6%`**, `/o/ = 4.7%` (vs. Mycenaean Greek `53.2%`, `/o/ = 26.3%`) | **`/a, i, u/ = 80.6%`**, `/o/ = 3.5%` | Replicated within 2 percentage points across unseen archives |
| **Arithmetic Proof of `KU-RO` (`𐙂𐘁 = TOTAL`)** | **6 exact integer sums** (`HT 13` = 130, `HT 11b` = 180, `HT 89` = 87, `HT 85a` = 66, `HT 117a` = 10, `HT 94b` = 5); footer median pos **0.927** | Confirmed cross-site vocabulary (`ku-ro`, `a-du`, `da-re`) | Direct Unicode Aegean numeral (`U+10107..U+10133`) summation |
| **Productive Prefixing & Suffixing** | Prefixes (`a-, i-, ka-, si-`) $z=+3.27, p=0.004$; Suffixes (`-ja, -qe, -ne, -ro, -ti`) $z=+5.37, p=0.002$ | Explains why `Ci→jV` fails ($z=-0.18$): `-ja` is a productive Minoan suffix | $N=500$ length-matched token shuffles |
| **6-Slot Libation Formula Grammar** | **24 / 25 (96.0%)** pairwise order across *IO, KN, KO, AP* | **27 / 27 (100.0%)** blind pairwise order across *PK, SY, TL, KH* | Pre-registered `S1→S6` slot parser |
| **Unread Sign Constraints (`*301, *118, *306, ...`)** | LOO Core-3 V vs. CV **AUROC = 0.920** ($p=0.004$); Kober C Top-3 **37.5%** ($p=0.002$) | **5 / 7** pre-registered shapes PASS; **`*301` DOUBLE PASS** (9.1% init, **8/14 = 57% before `wV`** → back `-u` CV); **`*118` exact 83.3% word-final** | Zero forced 1-to-1 phonetic guesses |
| **Language-Family Benchmark & Translation Wall** | **0 / 14** families clear unrelated `Japanese/Basque` CV control floor (`J4 ≈ 0.050`); rules out Greek (`JSD_v = 0.196`) | **90.5% cross-site type OOV** (88.7% token OOV; only 21 shared multi-sign words) | Calibrated positive (`Anc.↔Mod. Greek`) & negative controls |

For full methodological tables, permutation distributions, and scholarly discussion, read **[`REPORT.md`](REPORT.md)**.

---

## Repository Structure

```text
├── src/
│   ├── lineara_corpus.py                  # Lossless Unicode + word parser & site-level split freezer
│   └── render_visual_guides.py            # Generates Plate I & Plate II (Noto Sans Linear A + Times New Roman)
├── experiments/
│   ├── exp00_corpus_audit/                # Stage A: 1,884-doc audit & frozen blind site split
│   ├── exp01_linear_b_transfer_audit/     # Stage B: Kober pairs, glide-bridges, pure-V & vowel fingerprint
│   ├── exp02_minoan_morphology_and_libation/ # Stage C: Affix discovery, KU-RO sums, 6-slot Libation grammar
│   ├── exp03_unread_a_series_decipherment/# Stage D: Calibrated LOO solver for unread/disputed signs
│   ├── exp04_language_family_benchmark/   # Stage E: Zero-FP 14-language typological & lexical benchmark
│   └── exp05_blind_site_validation/       # Stage F: Strict blind validation on 7 unseen Minoan sites
├── assets/
│   ├── fonts/NotoSansLinearA-Regular.ttf  # Google Noto Sans Linear A (SIL OFL 1.1)
│   ├── lineara_script_primer_plates.png   # Plate I
│   └── lineara_glyph_atlas_discoveries.png# Plate II
├── data/processed/splits.json             # Frozen deterministic site-level split (SEED=20261213)
├── run_all.py                             # One-command deterministic reproduction
├── REPORT.md                              # Full technical report
└── MANIFEST.sha256                        # SHA-256 verification ledger
```

---

## Quick Reproduction

```bash
pip install -r requirements.txt
python run_all.py
```

---

## Companion Decipherment Laboratories

- **[Khitan Small Script Decipherment Lab](https://github.com/KubaFracek/khitan-small-script-decipherment-lab)** — Blind discovery of the Khitan vowel-harmony split (`/ö, ü/`) and `U+18CD1` phonetic resolution across 46 funerary epitaphs.
- **[Byblos Pseudo-Hieroglyphic Decipherment Lab](https://github.com/KubaFracek/byblos-decipherment-lab)** — Exhaustive structural audit, Tablet D deep architecture, and information-theoretic frontier of the 10-document Bronze Age Byblos corpus.
- **[Rongorongo Decipherment Lab](https://github.com/KubaFracek/rongorongo-decipherment-lab)** — Calibrated structural anatomy, Santiago Staff patronymic cadence, and Rapa Nui alignment boundary across 25 Easter Island tablets.

---

## Credits & Data Provenance

- **Linear A Corpus & Sign Catalog:** Collated from [Navarre-AI/linear-a](https://github.com/Navarre-AI/linear-a) (CC BY 4.0, cross-referencing GORILA, RILA-S1 2025, lineara.xyz, and SigLA). Required verbatim credit for SigLA-derived records and derivative sign statistics:
  > Sign drawings from SigLA: The Signs of Linear A, a palaeographical database, by Ester Salgarella and Simon Castellan (https://sigla.phis.me/), licensed under CC BY-NC-SA 4.0.
- **Epigraphic Font:** `NotoSansLinearA-Regular.ttf` (Google Fonts, SIL OFL 1.1).
- **Comparative Corpora:** [OpenEtruscan](https://www.openetruscan.com/) (CC BY 4.0), [IE-CoR](https://github.com/lexibank/iecor) & [NorthEuraLex](https://github.com/lexibank/northeuralex) (CC BY 4.0), CUC Ugaritic/Hurrian (Text-Fabric), Mycenaean Linear B lexicon, SemanticDictionary (Hittite/Luwian).
