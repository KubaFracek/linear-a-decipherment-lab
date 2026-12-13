# Stage A (`exp00_corpus_audit`) — Canonical Corpus Audit & Blind Site-Level Split

- **Documents:** 1,884 total across 59 Minoan sites (1,659 with Unicode text; 632 with explicit word segmentation; 351 with Aegean numerals).
- **Tokens:** 6,677 intact Linear A Unicode sign tokens (321 unique signs, $H = 6.486$ bits); 1,658 segmented words (1,327 fully intact, 864 unique intact types, hapax ratio = 79.3%, mean length = 2.66 syllabograms).
- **Linear B (`AB`) phonetic coverage inside words:** 92.1% of syllabogram tokens carry a standard Linear B phonetic value; 335 tokens (71 distinct types) are unread/disputed (`*301`, `*56`, `*79`, `*118`, `*305`, `*306`, `*312`, etc.).
- **Strict Site-Level Blind Split (`data/processed/splits.json`, `SEED=20261213`):**
  - **Explore:** 1,523 docs across 52 sites (1,224 words, 1,010 intact — Haghia Triada, Phaistos, Knossos, Iouktas, Arkhanes, Mallia, Petras, etc.).
  - **Blind Holdout (LOCKED until `exp05`):** 361 docs across 7 unseen sites (434 words, 317 intact — Khania, Zakros, Palaikastro, Syme, Tylissos, Psykhro, Troullos; 26.2% of words).
