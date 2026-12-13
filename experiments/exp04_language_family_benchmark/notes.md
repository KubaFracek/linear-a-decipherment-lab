# Stage E (`exp04_language_family_benchmark`) — Zero-False-Positive Language Family Benchmark

## 1. Phonological Typology (5-Vowel JSD vs. Minoan Linear A: `a=39.1%, i=25.1%, u=18.4%, e=12.7%, o=4.7%`)
- **Etruscan** (Tyrsenian): JSD_vowel = **0.0110** (aiu=77.4%, o=1.5%), JSD_onset = 0.0924
- **Finnish** (Uralic (Control)): JSD_vowel = **0.0185** (aiu=76.4%, o=10.4%), JSD_onset = 0.0527
- **Hittite** (Anatolian): JSD_vowel = **0.0224** (aiu=88.4%, o=0.0%), JSD_onset = 0.0667
- **Basque** (Isolate (Control)): JSD_vowel = **0.0277** (aiu=69.3%, o=11.5%), JSD_onset = 0.1057
- **Turkish** (Turkic (Control)): JSD_vowel = **0.0405** (aiu=66.3%, o=8.4%), JSD_onset = 0.0471
- **Georgian** (Kartvelian (Control)): JSD_vowel = **0.0447** (aiu=70.4%, o=9.6%), JSD_onset = 0.0609
- **Hebrew** (NW Semitic): JSD_vowel = **0.0574** (aiu=71.1%, o=8.3%), JSD_onset = 0.0549
- **Japanese** (Japonic (Control)): JSD_vowel = **0.0643** (aiu=73.1%, o=18.0%), JSD_onset = 0.0366
- **Latin** (Italic (Control)): JSD_vowel = **0.0714** (aiu=58.3%, o=9.4%), JSD_onset = 0.0705
- **Luwian_Cuneiform** (Anatolian): JSD_vowel = **0.0819** (aiu=99.0%, o=0.0%), JSD_onset = 0.1793
- **Mycenaean_LinearB** (Hellenic): JSD_vowel = **0.1092** (aiu=53.2%, o=26.3%), JSD_onset = 0.0469
- **Modern_Greek** (Hellenic (Control)): JSD_vowel = **0.1504** (aiu=53.4%, o=31.5%), JSD_onset = 0.0976
- **Ancient_Greek** (Hellenic): JSD_vowel = **0.1963** (aiu=40.7%, o=37.4%), JSD_onset = 0.0794

## 2. Frequency-Preserving Lexical Calibration Controls
- `Ancient_Greek <-> Modern_Greek` [POSITIVE (Hellenic diachronic)]: z = **+6.36** (p = 0.004)
- `Ugaritic <-> Hebrew` [POSITIVE (NW Semitic sisters)]: z = **+3.95** (p = 0.004)
- `Mycenaean_LinearB <-> Ancient_Greek` [POSITIVE (Mycenaean -> Ancient Greek)]: z = **+1.45** (p = 0.0876)
- `Ancient_Greek <-> Latin` [POSITIVE (Indo-European)]: z = **+2.20** (p = 0.0159)
- `Basque <-> Turkish` [NEGATIVE (Unrelated control)]: z = **+6.76** (p = 0.004)
- `Finnish <-> Hebrew` [NEGATIVE (Unrelated control)]: z = **+5.17** (p = 0.004)
- `Etruscan <-> Japanese` [NEGATIVE (Unrelated control)]: z = **+3.81** (p = 0.004)
- `Georgian <-> Japanese` [NEGATIVE (Unrelated control)]: z = **+5.82** (p = 0.004)
- `Ancient_Greek <-> Japanese` [NEGATIVE (Unrelated control)]: z = **+2.81** (p = 0.008)

## 3. Linear A vs. Candidate Languages (Zero-FP threshold z ≥ 7.26, passing = **0** / 15)
- **Linear A vs Modern_Greek** (Hellenic (Control)): z = **+5.69** (p = 0.004)
- **Linear A vs Basque** (Isolate (Control)): z = **+4.35** (p = 0.004)
- **Linear A vs Japanese** (Japonic (Control)): z = **+4.11** (p = 0.004)
- **Linear A vs Hebrew** (NW Semitic): z = **+3.91** (p = 0.004)
- **Linear A vs Georgian** (Kartvelian (Control)): z = **+3.69** (p = 0.004)
- **Linear A vs Finnish** (Uralic (Control)): z = **+3.35** (p = 0.004)
- **Linear A vs Mycenaean_LinearB** (Hellenic): z = **+3.23** (p = 0.004)
- **Linear A vs Etruscan** (Tyrsenian): z = **+3.23** (p = 0.004)
- **Linear A vs Latin** (Italic (Control)): z = **+3.06** (p = 0.004)
- **Linear A vs Turkish** (Turkic (Control)): z = **+2.99** (p = 0.008)
- **Linear A vs Hurrian_Ugarit** (Hurro-Urartian): z = **+2.68** (p = 0.012)
- **Linear A vs Ancient_Greek** (Hellenic): z = **+1.87** (p = 0.0558)
- **Linear A vs Ugaritic** (NW Semitic): z = **+1.79** (p = 0.0518)
- **Linear A vs Hittite** (Anatolian): z = **+0.64** (p = 0.2988)
- **Linear A vs Luwian_Cuneiform** (Anatolian): z = **+0.00** (p = 1.0)

## 4. Direct Cretan Loanword / Name Overlap (Linear A Explore ∩ Mycenaean Linear B, length ≥ 3 syllables): `a-da-ro, da-ma-te, i-ja-te, i-ta-ja, ki-da-ro, ma-te-re, pa-i-to, se-to-i-ja`
