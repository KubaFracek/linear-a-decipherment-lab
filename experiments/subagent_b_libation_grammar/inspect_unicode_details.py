"""
Inspect exact unicode_text of Explore religious inscriptions and test Aegean numeral decoding on Explore tablets.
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

def doc_series(doc_id):
    m = re.search(r"Z\s*([a-z])", doc_id)
    return "Z" + m.group(1) if m else None

def decode_unicode_stream(utext):
    """Turn unicode_text into readable tokens: signs, numerals, dividers, lacunae, newlines."""
    out = []
    cur_num = 0
    in_num = False
    for ch in utext:
        cp = ord(ch)
        if is_aegean_numeral(cp):
            in_num = True
            if 0x10107 <= cp <= 0x1010F:
                cur_num += (cp - 0x10107 + 1)
            elif 0x10110 <= cp <= 0x10118:
                cur_num += (cp - 0x10110 + 1) * 10
            elif 0x10119 <= cp <= 0x10121:
                cur_num += (cp - 0x10119 + 1) * 100
            elif 0x10122 <= cp <= 0x1012A:
                cur_num += (cp - 0x10122 + 1) * 1000
            elif 0x1012B <= cp <= 0x10133:
                cur_num += (cp - 0x1012B + 1) * 10000
        else:
            if in_num:
                out.append(f"NUM:{cur_num}")
                cur_num = 0
                in_num = False
            if ch == "\n":
                out.append("NL")
            elif cp in (0x10100, 0x10101, 0x10102):
                out.append("DIV")
            elif 0x1076B <= cp <= 0x1076F:
                out.append("LAC")
            elif ch in ("—", "-"):
                out.append("RULE")
            elif ch in uni_to_sign:
                sid = uni_to_sign[ch]
                out.append(signs[sid].reading if sid in signs else sid)
            elif not ch.isspace():
                out.append(f"U+{cp:04X}")
    if in_num:
        out.append(f"NUM:{cur_num}")
    return out

# Inspect key religious inscriptions in Explore
target_ids = [
    "IO Za 2", "IO Za 3", "IO Za 4", "IO Za 6", "IO Za 7", "IO Za 8", "IO Za 9",
    "IO Za 11", "IO Za 12", "IO Za 14", "IO Za 15", "IO Za 16", "IO Zb 10",
    "KOZ a1", "AP Za 1", "AP Za 2", "KN Za 10", "PR Za 1", "VRY Za 1",
    "PL Zf 1", "AR Zf 1", "AR Zf 2", "KY Za 2", "POZ c1", "CR (?)Zf1",
    "KN Zf 13", "KN Zf 31", "KO (?)Zf2", "PE Zg 6", "NEZ a1"
]
by_id = {d.doc_id: d for d in explore_docs}
print("=== KEY RELIGIOUS INSCRIPTIONS IN EXPLORE ===")
for tid in target_ids:
    d = by_id.get(tid)
    if not d:
        print(f"MISSING: {tid}")
        continue
    stream = decode_unicode_stream(d.unicode_text)
    print(f"\n{d.doc_id} ({d.site}, {d.doc_type}):")
    print(f"  raw_words: {d.raw_words}")
    print(f"  stream:    {' '.join(stream)}")

# Check ku-ro and po-to-ku-ro tablets in Explore
print("\n=== SAMPLE PO-TO-KU-RO & KU-RO ARITHMETIC CHECK (EXPLORE) ===")
for d in explore_docs:
    if d.doc_type != "tablet":
        continue
    if any(w.canonical in ("po-to-ku-ro", "ku-ro") for w in d.words):
        stream = decode_unicode_stream(d.unicode_text)
        if any(w.canonical == "po-to-ku-ro" for w in d.words) or d.doc_id in ("HT 102", "HT 104", "HT 117a", "HT 118", "HT 122a", "HT 122b", "HT 9a", "HT 9b", "HT 13", "HT 85a"):
            print(f"\n{d.doc_id} ({d.site}):")
            print(f"  raw_words: {d.raw_words}")
            print(f"  stream:    {' '.join(stream)}")
