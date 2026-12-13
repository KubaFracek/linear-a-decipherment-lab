[Ancient Scripts](https://github.com/KubaFracek/ancient-scripts-decipherment-lab)  /  **Linear A**

# Minoan Linear A

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](requirements.txt)
[![Reproducible Seed](https://img.shields.io/badge/seed-20261213-brightgreen.svg)](data/processed/splits.json)
[![Experiments](https://img.shields.io/badge/experiments-exp00--exp05-orange.svg)](experiments/)
[![License: MIT](https://img.shields.io/badge/code%20license-MIT-lightgrey.svg)](LICENSE)
[![CI](https://github.com/KubaFracek/linear-a-decipherment-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/KubaFracek/linear-a-decipherment-lab/actions/workflows/ci.yml)
[![Cite this repository](https://img.shields.io/badge/cite-CITATION.cff-9cf.svg)](CITATION.cff)
[![Agent setup](https://img.shields.io/badge/Agent-setup-087F73.svg)](#work-with-an-agent)

**Do the same sequences recur in libation inscriptions from different sites?**

The corpus brings together 1,884 documents from 59 sites on Crete and beyond. The experiments test recurring formulas and accounting totals, then check predictions against material from seven reserved sites. A predictable slot in a formula can still contain a word of unknown meaning.

[Research report](REPORT.md) · [Libation formulas](experiments/exp02_minoan_morphology_and_libation/) · [All experiments](experiments/) · [Data split](data/processed/splits.json) · [Cite](CITATION.cff)

## Reading the signs

![Linear A inscriptions and annotated sign sequences](assets/lineara_script_primer_plates.png)

<details>
<summary>Explore the glyph atlas</summary>

![Linear A sign groups and candidate correspondences](assets/lineara_glyph_atlas_discoveries.png)

</details>

## Experimental results (`exp00`–`exp05`, `seed = 20261213`)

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

## Credits & Data Provenance

- **Linear A Corpus & Sign Catalog:** Collated from [Navarre-AI/linear-a](https://github.com/Navarre-AI/linear-a) (CC BY 4.0, cross-referencing GORILA, RILA-S1 2025, lineara.xyz, and SigLA). Required verbatim credit for SigLA-derived records and derivative sign statistics:
  > Sign drawings from SigLA: The Signs of Linear A, a palaeographical database, by Ester Salgarella and Simon Castellan (https://sigla.phis.me/), licensed under CC BY-NC-SA 4.0.
- **Epigraphic Font:** `NotoSansLinearA-Regular.ttf` (Google Fonts, SIL OFL 1.1).
- **Comparative Corpora:** [OpenEtruscan](https://www.openetruscan.com/) (CC BY 4.0), [IE-CoR](https://github.com/lexibank/iecor) & [NorthEuraLex](https://github.com/lexibank/northeuralex) (CC BY 4.0), CUC Ugaritic/Hurrian (Text-Fabric), Mycenaean Linear B lexicon, SemanticDictionary (Hittite/Luwian).

## Work with an agent

1. Give your agent read access to [this GitHub repository](https://github.com/KubaFracek/linear-a-decipherment-lab) or open a local clone in its workspace.
2. Ask it to read [AGENTS.md](AGENTS.md). If your tool cannot open files, attach the instructions and the files needed for the task.
3. Try this read-only prompt.

```text
For KubaFracek/linear-a-decipherment-lab, read AGENTS.md and limit this task to review only.
Read the exp00 corpus audit notes and metrics. Explain how the site split works using data/processed/splits.json. Cite file paths and flag any discrepancies. Make no changes.
```

---

[Credits](NOTICE) · [Contributing](CONTRIBUTING.md) · [Compare all four scripts](https://github.com/KubaFracek/ancient-scripts-decipherment-lab)
