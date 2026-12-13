"""
Detailed inspection of EXPLORE religious texts, unicode_text alignment, and accounting keywords.
Strictly EXPLORE split only.
"""
import sys
import re
import pathlib
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lineara_corpus import load_corpus, load_sign_catalog, BLIND_HOLDOUT_SITES, is_aegean_numeral

docs, signs, reading_to_sign = load_corpus(use_saved_splits=True)
_, uni_to_sign, _ = load_sign_catalog()
explore_docs = [d for d in docs if d.split == "explore"]
assert all(d.split == "explore" for d in explore_docs)
assert not ({d.site for d in explore_docs} & BLIND_HOLDOUT_SITES)

# Check all docs that match Za/Zf/Zg even with weird spacing like KOZ a1, MOZ f1, NEZ a1, SIZ g1, KAZ f1, SEZ f1, POZ c1
def doc_series(doc_id):
    m = re.search(r"Z\s*([a-z])", doc_id)
    if m:
        return "Z" + m.group(1)
    return None

print("Normalized Z-series in explore:", Counter(doc_series(d.doc_id) for d in explore_docs if doc_series(d.doc_id)))

REL_TYPES = {"stone_vessel", "libation_table", "metal_object", "stone_object"}
rel_docs = [d for d in explore_docs if (d.doc_type in REL_TYPES or doc_series(d.doc_id) in {"Za", "Zf", "Zg"})]
print(f"\nAll religious docs (incl. normalized Za/Zf/Zg): {len(rel_docs)}")
no_words_but_uni = [d for d in rel_docs if not d.words and d.unicode_signs]
print(f"Religious docs with unicode_signs but NO words: {len(no_words_but_uni)}")
for d in no_words_but_uni:
    readings = [signs[s].reading if s in signs else s for s in d.unicode_signs]
    print(f"  {d.doc_id:15s} | {d.site:16s} | {d.doc_type:14s} | {'-'.join(readings)}")

# Also check Zb/Zc/Zd/Ze docs that have words
other_z = [d for d in explore_docs if doc_series(d.doc_id) in {"Zb", "Zc", "Zd", "Ze"} and d.words]
print(f"\nZb/Zc/Zd/Ze docs with words in explore: {len(other_z)}")
for d in other_z:
    wstr = " | ".join(f"{w.raw} [{w.canonical}]" for w in d.words)
    print(f"  {d.doc_id:15s} | {d.site:16s} | {d.doc_type:14s} | {wstr}")

# Check key accounting words across explore
acct_keywords = ["ku-ro", "po-to-ku-ro", "ki-ro", "a-du", "sa-ra2", "ku-*56-nu", "da-ma-te", "te-tu", "ka-pa", "pa-i-to", "su-ki-ri-ta", "da-ku-se-ne", "a-ta-no", "sa-ru", "ma-di", "di-na-u", "i-ra2", "da-re", "ku-pa", "si-ka", "ku-ni-su"]
print("\nAccounting keyword counts in explore (all words vs intact vs by doc_type):")
for kw in acct_keywords:
    matches = [(d.doc_type, d.site, d.doc_id, w.intact, w.word_index, len(d.words))
               for d in explore_docs for w in d.words if w.canonical == kw or (kw in w.canonical and kw in ("po-to-ku-ro", "da-ma-te", "te-tu"))]
    exact = [m for m in matches if True]
    exact_only = [(d.doc_type, d.site, d.doc_id, w.intact, w.word_index, len(d.words))
                  for d in explore_docs for w in d.words if w.canonical == kw]
    by_dt = Counter(m[0] for m in exact_only)
    print(f"  {kw:14s}: exact={len(exact_only):3d} (intact={sum(1 for m in exact_only if m[3]):3d}) types={dict(by_dt)}")

# Also check words containing 'ku-ro' or 'ki-ro' or 'da-ma-te' or 'te-tu'
print("\nSubstring matches for ku-ro, ki-ro, da-ma-te, te-tu in explore:")
for sub in ["ku-ro", "ki-ro", "da-ma-te", "te-tu"]:
    hits = [(d.doc_id, d.doc_type, w.raw, w.canonical) for d in explore_docs for w in d.words if sub in w.canonical]
    print(f"  *{sub}* ({len(hits)}): {Counter(h[3] for h in hits).most_common(15)}")

# Intact words of length >= 3 in explore
intact_ge3 = [w for d in explore_docs for w in d.words if w.intact and len(w.tokens) >= 3]
intact_all = [w for d in explore_docs for w in d.words if w.intact]
print(f"\nExplore intact words: total={len(intact_all)}, types={len({w.canonical for w in intact_all})}")
print(f"Explore intact words len>=3: total={len(intact_ge3)}, types={len({w.canonical for w in intact_ge3})}")
print("Length distribution of explore intact words:", sorted(Counter(len(w.tokens) for w in intact_all).items()))
