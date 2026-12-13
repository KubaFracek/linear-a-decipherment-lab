# Linear A Computational Decipherment & Epigraphic Research Lab

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](requirements.txt)
[![Reproducible Seed](https://img.shields.io/badge/seed-20261213-brightgreen.svg)](data/processed/splits.json)
[![Experiments](https://img.shields.io/badge/experiments-exp00--exp05-orange.svg)](experiments/)
[![License: MIT](https://img.shields.io/badge/code%20license-MIT-lightgrey.svg)](LICENSE)
[![CI](https://github.com/KubaFracek/linear-a-decipherment-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/KubaFracek/linear-a-decipherment-lab/actions/workflows/ci.yml)
[![Cite this repository](https://img.shields.io/badge/cite-CITATION.cff-9cf.svg)](CITATION.cff)

A fully reproducible, pre-registered computational, linguistic, and epigraphic investigation of **Minoan Linear A (Bronze Age Crete, ~1800–1450 BCE)** across **1,884 collated documents** from **59 archaeological sites** — built with strict anti-hallucination methodology: frozen site-level blind holdout validation holding out **7 entire unseen regional archives & sanctuaries** (*Khania, Zakros, Palaikastro, Syme, Tylissos, Psykhro, Troullos* — 361 documents, 434 words), exact sign-label permutation nulls ($N = 1{,}000$), direct Unicode Aegean-numeral arithmetic verification, calibrated Leave-One-Out sign-feature solvers, and zero-false-positive cross-family benchmarks across 14 ancient and control languages.

> **Full scientific monograph:** **[`REPORT.md`](REPORT.md)**  
> **Master Research Hub:** **[`ancient-scripts-decipherment-lab`](https://github.com/KubaFracek/ancient-scripts-decipherment-lab)**  
> **Companion decipherment labs:** [`khitan-small-script-decipherment-lab`](https://github.com/KubaFracek/khitan-small-script-decipherment-lab) · [`byblos-decipherment-lab`](https://github.com/KubaFracek/byblos-decipherment-lab) · [`rongorongo-decipherment-lab`](https://github.com/KubaFracek/rongorongo-decipherment-lab)

---

## What Does Linear A Look Like? (Visual Primer for General Readers)

Because **Minoan Linear A** (`Unicode U+10600–U+1077F`) is a 3,800-year-old Bronze Age syllabary, most web browsers and phones do **not** have a Linear A font installed and render the script as blank boxes (`□`). Every glyph below is rendered with Google's official **Noto Sans Linear A** typeface (`assets/fonts/NotoSansLinearA-Regular.ttf`, SIL OFL 1.1) so anyone can immediately read the surviving clay tablets and carved stone libation vessels:

- **Shared script with Linear B, completely different language:** Roughly **91%** of syllabic tokens in unseen Minoan sites share their sign shapes and phonetic values with deciphered Mycenaean **Linear B** (`AB`-series syllabograms such as `𐘇 a`, `𐘳 ta`, `𐙂 ku`, `𐘁 ro`), meaning we can **read most Minoan words aloud** — even though the underlying Minoan language remains an untranslated pre-Indo-European isolate.
- **Two radically different genres:** Short administrative accounting tablets (`mean = 2.49` signs/word) use Aegean numerals (`U+10107..U+10133`) and explicit summation footers (`𐙂𐘁 KU-RO = TOTAL`, `PO-TO-KU-RO = GRAND TOTAL`), while carved stone sanctuary vessels carry long ceremonial words (`mean = 4.31` signs) locked into a strict **Libation Formula** (`(J)A-TA-I-*301-WA-JA → (J)A-DI-KI-TE-TE → (J)A-SA-SA-RA-ME → U-NA-KA-NA-SI → I-PI-NA-MA → SI-RU-TE`).
- **Dozens of high-frequency unread signs (`A`-series & disputed `AB`):** Signs like `𐙕 *301`, `𐙑 *118`, `𐙚 *306`, `𐘰 *56`, `𐙀 *79`, and `*310` lack agreed Linear B values — our calibrated LOO phonotactic solver narrows their exact structural and vowel constraints and verifies them blindly on 7 unseen Minoan sites.

### Plate 1 — Minoan Linear A Epigraphy, Phonology & Formulaic Syntax (`KU-RO` Sums & Libation Formula)
![Plate I — Minoan Linear A Epigraphy, Phonology & Formulaic Syntax](assets/lineara_script_primer_plates.png)

### Plate 2 — Visual Decipherment Atlas of Unread `A`-Series Signs & Blind Site Verification (`exp01`–`exp05`)
![Plate II — Decipherment Atlas of Unread A-Series Signs & Blind Site Verification](assets/lineara_glyph_atlas_discoveries.png)

---

## Key Verified Findings (`exp00`–`exp05`, `seed = 20261213`)

| Discovery | Explore Split (52 Sites) | Blind Holdout (7 Unseen Sites) | Statistical Calibration |
|---|---|---|---|
| **Linear B (`AB`) → Linear A Phonetic Transfer** | Kober final same-C **10.6%** ($z=+3.59, p=0.001$); pure-V initiality **$p=0.009$**; `u→wV` **$p=0.021$** | Pure-V initiality **$z=+3.17, p=0.008$**; Kober same-V **$p=0.046$**; **91.2%** `AB` token readability | $N=1,000$ exact sign-label permutation nulls |
| **Minoan `/a, i, u/` Vowel Core** | **`/a, i, u/ = 82.6%`**, `/o/ = 4.7%` (vs. Mycenaean Greek `53.2%`, `/o/ = 26.3%`; complete-series `/o/ = 5.8%` vs. `23.3%`, $\chi^2=265.7$) | **`/a, i, u/ = 80.6%`**, `/o/ = 3.5%` | Replicated within 2 percentage points across unseen archives |
| **Arithmetic Proof of `KU-RO` (`𐙂𐘁 = TOTAL`)** | **6+ exact integer sums** (`HT 13 = 130`, `HT 11b = 180`, `HT 89 = 87`, `HT 85a = 66`, `HT 117a = 10`, `HT 94b = 5`; `HT 122a+b`: `32 + 65 = po-to-ku-ro 97`); footer median pos **0.927** | Confirmed cross-site accounting vocabulary (`ku-ro`, `a-du`, `da-re`) | Direct Unicode Aegean numeral (`U+10107..U+10133`) summation |
| **Balanced Prefixing & Suffixing** | Prefixes (`a-, i-, ka-, si-`) $z=+3.27, p=0.004$; Suffixes (`-ja, -qe, -ne, -ro, -ti`) $z=+5.37, p=0.002$; MDL beats 1st-order Markov null ($p=0.030$) | Explains why `Ci→jV` fails ($z=-0.18$): `-ja` is a productive Minoan suffix | $N=500$ length-matched & Markov bigram nulls |
| **Libation Formula Slot Grammar** | **24 / 25 (96.0%)** pairwise order across *IO, KN, KO, AP* (7-slot automaton $Z=+4.52, p=0.002$) | **27 / 27 (100.0%)** blind pairwise order across *PK, SY, TL, KH* | Pre-registered `S1→S6` slot parser |
| **Unread Sign Constraints (`*301, *118, *306, ...`)** | LOO Core-3 V vs. CV **AUROC = 0.920** ($p=0.004$); Kober C Top-3 **37.5%** ($p=0.002$) | **5 / 7** pre-registered shapes PASS; **`*301` DOUBLE PASS** (9.1% init, **8/14 = 57% before `wV`** → back `-u/-a/-e` CV); **`*118` exact 83.3% word-final** | Zero forced 1-to-1 phonetic guesses |
| **Language-Family Benchmark & Translation Wall** | **0 / 14** families clear unrelated `Japanese/Basque` CV control floor (`J4 ≈ 0.050`); **0 / 13** genetic matches under zero-FP CV + CONS-12 controls (refuting Greek, Anatolian, Hurrian, Semitic & Etruscan claims); recovers Cretan substrate names in Linear B ($z=+3.32, p=0.006$) | **90.5% cross-site type OOV** (88.7% token OOV; only 21 shared multi-sign words) | Calibrated positive (`5/5` Greek & Semitic pairs) & negative controls (`0/12` FP) |

For full methodological tables, permutation distributions, and scholarly discussion, read **[`REPORT.md`](REPORT.md)**.

---

## Repository Structure

```text
├── src/
│   ├── lineara_corpus.py                     # Lossless Unicode + word parser & site-level split freezer
│   └── render_visual_guides.py               # Generates Plate I & Plate II (Noto Sans Linear A + Times New Roman)
├── experiments/
│   ├── exp00_corpus_audit/                   # Stage A: 1,884-doc audit & frozen blind site split
│   ├── exp01_linear_b_transfer_audit/        # Stage B: Kober pairs, glide-bridges, pure-V & vowel fingerprint
│   ├── exp02_minoan_morphology_and_libation/ # Stage C: Affix discovery, KU-RO sums, 6-slot Libation grammar
│   ├── exp03_unread_a_series_decipherment/   # Stage D: Calibrated LOO solver for unread/disputed signs
│   ├── exp04_language_family_benchmark/      # Stage E: Zero-FP 14-language typological & lexical benchmark
│   ├── exp05_blind_site_validation/          # Stage F: Strict blind validation on 7 unseen Minoan sites
│   ├── subagent_a_allographs/                # Independent deep audit of 15 unread signs & minimal pairs
│   ├── subagent_b_libation_grammar/          # Independent 7-slot automaton, MDL morphology & HT 122a+b proof
│   └── subagent_c_comparanda_audit/          # Independent 14-corpus typology & zero-FP 2023-2026 audit
├── assets/
│   ├── fonts/NotoSansLinearA-Regular.ttf     # Google Noto Sans Linear A (SIL OFL 1.1)
│   ├── lineara_script_primer_plates.png      # Plate I
│   └── lineara_glyph_atlas_discoveries.png   # Plate II
├── data/processed/splits.json                # Frozen deterministic site-level split (SEED=20261213)
├── run_all.py                                # One-command deterministic reproduction
├── REPORT.md                                 # Full technical report
└── MANIFEST.sha256                           # SHA-256 verification ledger
```

---

## Quick Reproduction

```bash
pip install -r requirements.txt
python run_all.py
```

---

## Companion Decipherment Laboratories

- **[Master Research Hub — Ancient Scripts Decipherment Lab](https://github.com/KubaFracek/ancient-scripts-decipherment-lab)** — Unified portal linking all four decipherment labs, cross-script comparative atlas, and file-level directory.
- **[Khitan Small Script Decipherment Lab](https://github.com/KubaFracek/khitan-small-script-decipherment-lab)** — Blind discovery of the Khitan vowel-harmony split (`/ö, ü/`) and `U+18CD1` phonetic resolution across 8 epitaphs (4,148 word blocks).
- **[Byblos Pseudo-Hieroglyphic Decipherment Lab](https://github.com/KubaFracek/byblos-decipherment-lab)** — Exhaustive structural audit, Tablet `d` deep architecture, and information-theoretic frontier of the 43-artifact Bronze Age Byblos corpus.
- **[Rongorongo Decipherment Lab](https://github.com/KubaFracek/rongorongo-decipherment-lab)** — Calibrated structural anatomy, Mamari Lunar Calendar, Santiago Staff triads, and Rapa Nui alignment boundary across 26 Easter Island tablets.

---

## Credits & Data Provenance

- **Linear A Corpus & Sign Catalog:** Collated from [Navarre-AI/linear-a](https://github.com/Navarre-AI/linear-a) (CC BY 4.0, cross-referencing GORILA, RILA-S1 2025, lineara.xyz, and SigLA). Required verbatim credit for SigLA-derived records and derivative sign statistics:
  > Sign drawings from SigLA: The Signs of Linear A, a palaeographical database, by Ester Salgarella and Simon Castellan (https://sigla.phis.me/), licensed under CC BY-NC-SA 4.0.
- **Epigraphic Font:** `NotoSansLinearA-Regular.ttf` (Google Fonts, SIL OFL 1.1).
- **Comparative Corpora:** [OpenEtruscan](https://www.openetruscan.com/) (CC BY 4.0), [IE-CoR](https://github.com/lexibank/iecor) & [NorthEuraLex](https://github.com/lexibank/northeuralex) (CC BY 4.0), CUC Ugaritic/Hurrian (Text-Fabric), Mycenaean Linear B lexicon, SemanticDictionary (Hittite/Luwian).
