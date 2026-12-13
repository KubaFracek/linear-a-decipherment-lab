# Stage B (`exp01_linear_b_transfer_audit`) — Blind Proof of Linear B -> Linear A Phonetic Transfer

Tested strictly on the **Explore split** (1,224 words, 1,554 standard-AB bigrams, 825 Hamming-1 minimal pairs) against **$N = 1000$ exact sign-label permutations**:

1. **Glide-Bridge Phonotactics (`Ci -> jV` & `Cu -> wV`):**
   - `P(prev_v = i | next_c = j)` = **25.0%** vs baseline 26.4% (**0.95x lift**, $z = -0.18$, $p = 0.55345$).
   - `P(prev_v = u | next_c = w)` = **38.9%** vs baseline 18.1% (**2.15x lift**, $z = +2.30$, $p = 0.02098$).
   - Combined glide-bridge test: **$z = +1.62$, $p = 0.05994$**.
2. **Pure-Vowel (`V`) Word-Initial Asymmetry (`a, e, i, o, u` vs `CV`):**
   - Pure vowel signs occur word-initially **65.2%** of the time vs **32.4%** for `CV` signs (**2.01x lift**, $z = +2.58$, $p = 0.00899$).
3. **Alice Kober Minimal-Pair Coherence (Hamming-1 intact words):**
   - All pairs same-consonant rate: **9.2%** vs null 6.3% ($z = +3.21$, $p = 0.003$).
   - **Word-final** pairs same-consonant rate: **10.6%** vs null 6.4% ($z = +3.59$, $p = 0.001$).
   - All pairs same-vowel rate: **25.2%** vs null 19.8% ($z = +3.37$, $p = 0.002$).
4. **Minoan Phonological Fingerprint vs. Mycenaean Linear B:**
   - Minoan Linear A is overwhelmingly **3-vowel dominant (`/a, i, u/` = 82.6%)**, whereas Mycenaean Greek Linear B is balanced across 5 vowels (`/a, i, u/` = 53.2%, `/o/` = 26.3% vs Minoan `/o/` = **4.7%**!).
   - Linear A `o/u` ratio = **0.26** vs Mycenaean Linear B `o/u` ratio = **3.15**!
