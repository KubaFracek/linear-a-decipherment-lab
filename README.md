# Linear A

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25842350.svg)](https://doi.org/10.5281/zenodo.25842350)

![Linear A · Aegean · Ancient Scripts lab 03](assets/collection.png)

[All five labs](https://github.com/KubaFracek/ancient-scripts-decipherment-lab) · [Illustrated guide](assets/lineara_script_primer_plates.png) · [Research report](REPORT.md) · [Site split](data/processed/splits.json) · [Run locally](#run-locally)

## Does the same formula recur at different sites?

The same signs turn up on accounting tablets and on vessels used for offerings. On the tablets we can check whether the quantities beside *KU-RO* add up. On libation vessels we can ask whether sign groups occur in a predictable order.

**1,884 documents** · [Study notes](experiments/exp02_minoan_morphology_and_libation/notes.md) · [Study files](experiments/exp02_minoan_morphology_and_libation/) · [Experiments](experiments/) · [Cite this lab](CITATION.cff)

## What the evidence shows

The [formula study](experiments/exp02_minoan_morphology_and_libation/notes.md) reports that all 27 tested pairs from held-out sites occur in the predicted order. These are comparisons of relative order. The words themselves remain open to interpretation.

The [corpus audit](experiments/exp00_corpus_audit/notes.md) explains how the documents from 59 sites were divided. For a separate question, the [Linear B comparison](experiments/exp01_linear_b_transfer_audit/notes.md) tests proposed sound values.

## Illustrated guide

[![Linear A sign forms and examples](assets/lineara_script_primer_plates.png)](assets/lineara_script_primer_plates.png)

<details>
<summary>Explore the glyph atlas</summary>

![Linear A sign groups and candidate correspondences](assets/lineara_glyph_atlas_discoveries.png)

</details>

<details>
<summary>Results by site split and statistical test</summary>

| Discovery | Explore Split (52 Sites) | Blind Holdout (7 Unseen Sites) | Statistical Calibration |
|---|---|---|---|
| **Linear B (`AB`) → Linear A Phonetic Transfer** | Kober final same-C **10.6%** ($z=+3.59, p=0.001$); pure-V initiality **$p=0.009$**; `u→wV` **$p=0.021$** | Pure-V initiality **$z=+3.17, p=0.008$**; Kober same-V **$p=0.046$**; **91.2%** `AB` token readability | $N=1,000$ exact sign-label permutation nulls |
| **Minoan `/a, i, u/` Vowel Core** | **`/a, i, u/ = 82.6%`**, `/o/ = 4.7%` (vs. Mycenaean Greek `53.2%`, `/o/ = 26.3%`; complete-series `/o/ = 5.8%` vs. `23.3%`, $\chi^2=265.7$) | **`/a, i, u/ = 80.6%`**, `/o/ = 3.5%` | Replicated within 2 percentage points across unseen archives |
| **Arithmetic check of `KU-RO` (`𐙂𐘁 = TOTAL`)** | **6+ exact integer sums** (`HT 13 = 130`, `HT 11b = 180`, `HT 89 = 87`, `HT 85a = 66`, `HT 117a = 10`, `HT 94b = 5`; `HT 122a+b`: `32 + 65 = po-to-ku-ro 97`); footer median pos **0.927** | Confirmed cross-site accounting vocabulary (`ku-ro`, `a-du`, `da-re`) | Direct Unicode Aegean numeral (`U+10107..U+10133`) summation |
| **Balanced Prefixing & Suffixing** | Prefixes (`a-, i-, ka-, si-`) $z=+3.27, p=0.004$; Suffixes (`-ja, -qe, -ne, -ro, -ti`) $z=+5.37, p=0.002$; MDL beats 1st-order Markov null ($p=0.030$) | Explains why `Ci→jV` fails ($z=-0.18$): `-ja` is a productive Minoan suffix | $N=500$ length-matched & Markov bigram nulls |
| **Libation Formula Slot Grammar** | **24 / 25 (96.0%)** pairwise order across *IO, KN, KO, AP* (7-slot automaton $Z=+4.52, p=0.002$) | **27 / 27 (100.0%)** blind pairwise order across *PK, SY, TL, KH* | Pre-registered `S1→S6` slot parser |
| **Unread Sign Constraints (`*301, *118, *306, ...`)** | LOO Core-3 V vs. CV **AUROC = 0.920** ($p=0.004$); Kober C Top-3 **37.5%** ($p=0.002$) | **5 / 7** pre-registered shapes PASS; **`*301` DOUBLE PASS** (9.1% init, **8/14 = 57% before `wV`** → back `-u/-a/-e` CV); **`*118` exact 83.3% word-final** | Zero forced 1-to-1 phonetic guesses |
| **Language-family comparison** | **0 / 14** families clear unrelated `Japanese/Basque` CV control floor (`J4 ≈ 0.050`); **0 / 13** genetic matches under zero-FP CV + CONS-12 controls (refuting Greek, Anatolian, Hurrian, Semitic & Etruscan claims); recovers Cretan substrate names in Linear B ($z=+3.32, p=0.006$) | **90.5% cross-site type OOV** (88.7% token OOV; only 21 shared multi-sign words) | Calibrated positive (`5/5` Greek & Semitic pairs) & negative controls (`0/12` FP) |

</details>

## Run locally

Use Python 3.11 or later in a fresh virtual environment. Install the [dependencies](requirements.txt) and run the commands from the repository root. Some scripts regenerate tracked outputs, so use a separate clone for comparisons.

```bash
python -m pip install -r requirements.txt
python run_all.py
```

## Credits & Data Provenance

- **Linear A Corpus & Sign Catalog:** Collated from [Navarre-AI/linear-a](https://github.com/Navarre-AI/linear-a) (CC BY 4.0, cross-referencing GORILA, RILA-S1 2025, lineara.xyz, and SigLA). Required verbatim credit for SigLA-derived records and derivative sign statistics:
  > Sign drawings from SigLA: The Signs of Linear A, a palaeographical database, by Ester Salgarella and Simon Castellan (https://sigla.phis.me/), licensed under CC BY-NC-SA 4.0.
- **Epigraphic Font:** `NotoSansLinearA-Regular.ttf` (Google Fonts, SIL OFL 1.1).
- **Comparative Corpora:** [OpenEtruscan](https://www.openetruscan.com/) (CC BY 4.0), [IE-CoR](https://github.com/lexibank/iecor) & [NorthEuraLex](https://github.com/lexibank/northeuralex) (CC BY 4.0), CUC Ugaritic/Hurrian (Text-Fabric), Mycenaean Linear B lexicon, SemanticDictionary (Hittite/Luwian).

<details>
<summary>Review the corpus with an agent</summary>

1. Give your agent read access to [this GitHub repository](https://github.com/KubaFracek/linear-a-decipherment-lab) or open a local clone in its workspace.
2. Ask it to read [AGENTS.md](AGENTS.md). If your tool cannot open files, attach the instructions and the files needed for the task.
3. Try this read-only prompt.

```text
For KubaFracek/linear-a-decipherment-lab, read AGENTS.md and limit this task to review only.
Read the exp00 corpus audit notes and metrics. Explain how the site split works using data/processed/splits.json. Cite file paths and flag any discrepancies. Make no changes.
```

</details>

---

[Ancient Scripts](https://github.com/KubaFracek/ancient-scripts-decipherment-lab) · [Jakub Frąckiewicz](https://github.com/KubaFracek/KubaFracek) · [Credits](NOTICE) · [Licence](LICENSE) · [Citation](CITATION.cff) · [Contribute](CONTRIBUTING.md)
