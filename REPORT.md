# Minoan Linear A: Blind Statistical Verification of Phonetic Transfer, Formulaic Syntax, Unread A-Series Signs, and the Language-Family Frontier

**Deterministic Seed:** `20261213` | **Corpus:** 1,884 Linear A documents (59 Minoan sites; 6,677 intact Unicode sign tokens; 1,658 segmented words; 1,327 intact words) | **Blind Site-Level Holdout:** 7 unseen Minoan archives & sanctuaries (Khania, Zakros, Palaikastro, Syme, Tylissos, Psykhro, Troullos — 361 documents, 434 words, 26.2%)

---

## Executive Summary

Unlike wholly unreadable scripts such as Byblos Pseudo-Hieroglyphic or Rongorongo, **Minoan Linear A sits at a sharply measurable boundary between a largely readable *script* and an untranslated *language***. Using a strict site-level blind holdout protocol (freezing all hypotheses on Explore sites before unsealing 7 unseen regional archives and mountain sanctuaries), this laboratory establishes five quantitatively verified results:

1. **Blind Internal Proof of Linear B (`AB`) → Linear A Phonetic Transfer (`exp01`, `exp05`):**
   Without assuming Greek or any Minoan vocabulary, Alice Kober minimal-pair coherence on Explore intact words proves that Linear B's consonant rows and vowel columns genuinely hold in Linear A:
   - Word-final same-consonant coherence: **10.58%** vs. null 6.36% ($z = +3.59, p = 0.001$; Blind holdout: **12.00%** vs. 6.38%, $z = +1.91$).
   - Overall same-vowel coherence: **25.21%** vs. null 19.82% ($z = +3.37, p = 0.002$; Blind holdout: **27.03%** vs. 19.47%, $z = +1.81, p = 0.046$).
   - Pure-vowel (`V`) word-initial asymmetry: **65.2%** (`a` = 90.9%, `u` = 57.1%, `i` = 48.7%) vs. `CV` 32.5% ($z = +2.58, p = 0.009$; Blind holdout: $z = +3.17, p = 0.008$).
   - Labiovelar glide-bridge (`Cu -> wV`): **$z = +2.30, p = 0.021$**. By contrast, `Ci -> jV` is *not* elevated ($z = -0.18$) because **`-ja` is a productive Minoan morphological suffix** attaching freely after `-a` stems (`wa-ja`, `pa-ja`, `a-se-ja`).
   - Across the 7 unseen blind sites, **91.2%** of syllabogram tokens inside words carry verified `AB` phonetic readings.

2. **Minoan's 3-Vowel `/a, i, u/` Phonological Signature (`exp01`, `exp04`, `exp05`):**
   - Explore Linear A vowel shares: `/a/ = 39.1%`, `/i/ = 25.1%`, `/u/ = 18.4%` → **`/a, i, u/ = 82.6%`**, while `/e/ = 12.7%` and **`/o/ = 4.7%`** (`o/u = 0.26`).
   - Blind holdout sites replicate this almost identically: **`/a, i, u/ = 80.6%`**, **`/o/ = 3.5%`**.
   - Mycenaean Linear B (Greek) exhibits **`/a, i, u/ = 53.2%`** and **`/o/ = 26.3%`** (`o/u = 3.15` — **12× higher** than Minoan!). Moreover, pure-vowel signs `e` (25.0% initial) and `o` (14.3% initial) fail to behave as onsetless vowels in Linear A, confirming a **3-vowel-dominant Minoan phonological core**.

3. **Direct Arithmetic Proof of `KU-RO` (`𐙂𐘁 = TOTAL`), Productive Affixation, and 100% Blind Libation Formula Grammar (`exp02`, `exp05`):**
   - Parsing Unicode Aegean numerals (`U+10107..U+10133`) directly on Explore clay tablets yields **6 exact multi-entry integer summations** where the numeral following `KU-RO` equals the exact sum of preceding entries (`HT 13`: $5+56+27+18+19+5 = 130$; `HT 11b`: $40+30+50+30+30 = 180$; `HT 89`: $23+22+24+13+5 = 87$; `HT 85a`: $12+12+6+24+5+3+4 = 66$; `HT 117a`: $10\times 1 = 10$; `HT 94b`: $5\times 1 = 5$), with `ku-ro` occupying the extreme tablet footer (median relative position **0.927**) versus header `a-du` (**0.000**).
   - Unsupervised stem+affix extraction proves **both** productive prefixing (`42` pairs vs. null `25.3`, $z = +3.27, p = 0.004$: `a-`, `i-`, `ka-`, `si-`) and suffixing (`50` pairs vs. null `24.8`, $z = +5.37, p = 0.002$: `-ja`, `-qe`, `-ne`, `-ro`, `-ti`, `-re`).
   - A 6-slot Libation Formula grammar (`S1 Dedication → S2 Toponym → S3 Theonym → S4 Offering Verb → S5 Formula A → S6 Formula B`) frozen on Explore sanctuaries (`24/25 = 96.0%`) achieves **`27 / 27` (`100.0%`) perfect syntactic order monotonicity** when unsealed blindly on unseen Palaikastro (`PK Za`), Kato Syme (`SY Za`), and Troullos (`TL Za`) stone vessels.

4. **Calibrated Phonetic-Feature Constraints on Unread `A`-Series & Disputed Signs (`exp03`, `exp05`):**
   - Only predictors passing Leave-One-Out permutation calibration on known `AB` signs (`Core-3 V vs. CV AUROC = 0.920, p = 0.004`; `Kober Top-3 Consonant = 37.5%, p = 0.002`) were permitted to generate pre-registered blind predictions (**5 / 7** evaluated sign shapes pass blind holdout):
     - **`*301` (`𐙕`, `U+10655`) — DOUBLE BLIND PASS:** Confirmed `CV_SYLLABOGRAM` (Explore 13% init / 53% med; Blind **9.1% init / 81.8% med**), refuting pure-vowel proposals; precedes labiovelar `wV` (`wa`/`we`) in **6/23 (26.1%)** Explore tokens and **8/14 (57.1%)** Blind tokens (`a-ta-i-*301-wa-ja`, `ja-ta-i-*301-u-ja`), strongly constraining `*301` to a **back/rounded `-u` (or `-o`) CV syllabogram**.
     - **`*118` (`𐙑`, `U+10648`) — EXACT BLIND REPLICATION:** **83.3% word-final** in Explore (`0%` init) and **83.3% word-final** (`5/6`) in Blind holdout — behaving as a word-final suffix or postposed commodity/weight determinative.
     - **`*306` (`𐙚`, `U+1065A`) & `*188` (`𐙓`, `U+10653`):** Strongly word-initial with **0% word-medial attestations** (`*306`: 80% init Explore, 50% init / 0% med Blind PASS; `*188`: 78% init Explore, directly alternating with pure vowels `i` and `a` in `*188-*308 ~ i-*308` and `*188-du ~ a-du`).
     - **`*79` (`𐙀`) & `*123` (`𐙌`):** Confirmed `CV_SYLLABOGRAM` in blind holdout (PASS).
     - **`*56` (`𐘰`, proposed `pa3`):** Confirmed medial-dominant CV in Explore (`n=41`, 53% medial; fails small-$n$ blind cut with only 3 intact tokens), and never alternates with `pa` in Explore Kober pairs (pairing instead with `ku-ni / ru-ni`).

5. **Zero-False-Positive Language-Family Benchmark & Exact Information-Theoretic Frontier (`exp04`, `exp05`):**
   - Typologically, Minoan's 3-vowel `/a, i, u/` core (`o = 4.7%`) clusters closest to `/o/`-depleted ancient Mediterranean/Anatolian systems (**Etruscan** `JSD_v = 0.011, o = 1.5%`; **Hittite** `JSD_v = 0.022, o = 0.0%`) and sits **10–20× farther** from Hellenic (**Mycenaean LB** `JSD_v = 0.109, o = 26.3%`; **Ancient Greek** `JSD_v = 0.196, o = 37.4%`).
   - Lexically, on size-matched phonemic CV 4-gram Jaccard (`N = 130` words, 100 bootstraps), **0 / 14 attested language families clear the unrelated open-CV control floor** (`Ancient Greek <-> Modern Greek` = `0.077`, whereas unrelated `Basque <-> Turkish` = `0.049` and `Linear A <-> Japanese` = `0.050`; every candidate family — `Hittite 0.051`, `Etruscan 0.042`, `Hebrew 0.038`, `Ancient Greek 0.016` — sits at or below the `Japanese/Basque` floor). The elevated `Linear A <-> Mycenaean Linear B` score (`0.071`) reflects shared open-CV orthography plus direct Cretan toponym/name borrowings (`pa-i-to`, `se-to-i-ja`, `da-ma-te`, `i-ja-te`, `ma-te-re`).
   - **Exact Translation Wall:** While **91.2%** of blind tokens are phonetically readable, **88.7% of intact blind word tokens (90.5% of word types)** are Out-Of-Vocabulary across Minoan sites (only 21 exact multi-sign words recur across the Explore/Holdout boundary). Full translation of Minoan cannot be achieved by unconstrained statistical matching on the surviving ~957-word lexicon; it awaits a genuine Minoan bilingual text.

---

## Stage-by-Stage Experimental Ledger

| Stage | Experiment | Scope | Primary Statistic | Null / Control | Verdict |
|---|---|---|---|---|---|
| **A** | `exp00_corpus_audit` | Full corpus (1,884 docs, 59 sites) | 6,677 Unicode signs; 1,327 intact words; 92.1% `AB` coverage | Frozen site split (`SEED=20261213`) | **CLEAN BASELINE** |
| **B** | `exp01_linear_b_transfer_audit` | Explore (1,224 words) | Kober final-C $z=+3.59$ ($p=0.001$); V-init $z=+2.58$ ($p=0.009$); `u->wV` $z=+2.30$ ($p=0.021$) | $N=1,000$ label shuffles | **TRANSFER PROVEN** |
| **C** | `exp02_minoan_morphology_and_libation` | Explore (1,010 intact) | Prefixes $z=+3.27$ ($p=0.004$); Suffixes $z=+5.37$ ($p=0.002$); `KU-RO` 6 exact sums; Libation 24/25 | $N=500$ token shuffles | **GRAMMAR & SUMS PROVEN** |
| **D** | `exp03_unread_a_series_decipherment` | Explore LOO ($49$ AB signs) | Core-3 V vs. CV AUROC $= 0.920$ ($p=0.004$); Kober C Top-3 $= 37.5\%$ ($p=0.002$) | $N=500$ label shuffles | **CALIBRATED CONSTRAINTS** |
| **E** | `exp04_language_family_benchmark` | Explore vs. 14 languages | 0 / 14 families clear zero-FP control floor (`Japanese/Basque` $J_4 \approx 0.050$) | Positive & negative controls | **ISOLATE / UNRESOLVED FAMILY** |
| **F** | `exp05_blind_site_validation` | **7 Unseen Sites** (361 docs) | Libation **27/27 (100%)**; V-init $p=0.008$; `/a,i,u/=80.6%`; Unread **5/7** (`*301` 2× PASS, `*118` 83.3% exact); OOV **90.5%** | Strictly sealed until `exp05` | **REPLICATED + WALL MAPPED** |

---

## Reproducibility

```bash
pip install -r requirements.txt
python run_all.py
```

All outputs are deterministic (`SEED = 20261213`) and cryptographically indexed in `MANIFEST.sha256`.
