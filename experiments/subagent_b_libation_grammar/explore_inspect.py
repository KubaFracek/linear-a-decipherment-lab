"""
Exploratory inspection of EXPLORE split only (strict blind discipline).
"""
import sys
import re
import pathlib
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lineara_corpus import load_corpus, BLIND_HOLDOUT_SITES, is_aegean_numeral

docs, signs, reading_to_sign = load_corpus(use_saved_splits=True)
explore_docs = [d for d in docs if d.split == "explore"]
assert all(d.split == "explore" for d in explore_docs)
assert not ({d.site for d in explore_docs} & BLIND_HOLDOUT_SITES)

print(f"Total explore docs: {len(explore_docs)}")
print(f"Explore doc_types: {Counter(d.doc_type for d in explore_docs).most_common()}")

# Check Za/Zf/Zg and religious doc types
RELIGIOUS_TYPES = {"stone_vessel", "libation_table", "metal_object", "stone_object"}
def is_religious(d):
    if d.doc_type in RELIGIOUS_TYPES:
        return True
    # Check GORILA class codes Za, Zf, Zg (and maybe Zb/Zc/Zd/Ze?)
    if re.search(r"\bZ[afg]\b", d.doc_id):
        return True
    return False

# Also check all Z* doc_ids in explore
z_docs = [d for d in explore_docs if re.search(r"\bZ[a-z]\b", d.doc_id)]
print("\nZ-series doc_id classes in explore:", Counter(re.search(r"\b(Z[a-z])\b", d.doc_id).group(1) for d in z_docs))

rel_docs = [d for d in explore_docs if is_religious(d)]
print(f"\nReligious / sanctuary docs in explore: {len(rel_docs)} (with words: {sum(1 for d in rel_docs if d.words)})")
for d in rel_docs:
    if d.words or d.unicode_signs:
        wstr = " | ".join(f"{w.raw} [{w.canonical}{'' if w.intact else '*'}]" for w in d.words)
        if wstr:
            print(f"  {d.doc_id:15s} | {d.site:18s} | {d.doc_type:14s} | nW={len(d.words):2d} | {wstr}")

# Check if any non-religious docs in explore contain known libation formula words
formula_stems = ["ta-i-*301", "sa-sa-ra", "di-ki-te", "na-ka-na", "pi-na-ma", "si-ru-te", "ta-na-no", "ja-sa-sa", "u-na-ru", "da-ma-te"]
print("\nNon-religious explore docs containing formula substrings:")
for d in explore_docs:
    if is_religious(d):
        continue
    for w in d.words:
        for st in formula_stems:
            if st in w.canonical:
                print(f"  {d.doc_id:15s} | {d.site:18s} | {d.doc_type:14s} | {w.raw} ({w.canonical})")

# Check administrative tablets in explore
tab_docs = [d for d in explore_docs if d.doc_type == "tablet"]
print(f"\nExplore tablets: {len(tab_docs)} (with words: {sum(1 for d in tab_docs if d.words)}, with numerals: {sum(1 for d in tab_docs if d.has_numerals)})")
print("Explore tablet sites:", Counter(d.site for d in tab_docs if d.words).most_common())

# Sample 5 tablets with ku-ro and numerals to see unicode_text vs raw_words alignment
print("\nSample explore tablets with ku-ro:")
cnt = 0
for d in tab_docs:
    if any(w.canonical == "ku-ro" for w in d.words):
        print(f"  {d.doc_id} ({d.site}) num={d.numeral_count} raw_words={d.raw_words}")
        print(f"    unicode_text={repr(d.unicode_text[:120])}")
        cnt += 1
        if cnt >= 8:
            break
