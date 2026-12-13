import csv
import json
import pathlib
import re
import sys
import unicodedata
from collections import Counter

sys.path.insert(0, r"D:\Dev\BYBLOS\LinearA\src")
from lineara_corpus import load_corpus, get_syllable_cv, STANDARD_LB_SYLLABLES, COMPLEX_LB_SYLLABLES

COMP = pathlib.Path(r"D:\Dev\BYBLOS\LinearA\data\external\comparanda")

docs, signs, _ = load_corpus(use_saved_splits=True)
exp_docs = [d for d in docs if d.split == "explore"]
exp_intact = [w for d in exp_docs for w in d.words if w.intact]
exp_unique = sorted({w.canonical: w for w in exp_intact}.values(), key=lambda w: w.canonical)

print(f"Linear A Explore: docs={len(exp_docs)}, intact_tokens={len(exp_intact)}, unique_intact={len(exp_unique)}")
len_dist = Counter(len(w.tokens) for w in exp_unique)
print("Linear A Explore unique intact syllable-length dist:", sorted(len_dist.items()))

# Check how many tokens map to standard CV
tok_known = 0
tok_unknown = Counter()
for w in exp_unique:
    for t in w.tokens:
        if get_syllable_cv(t) is not None:
            tok_known += 1
        else:
            tok_unknown[t] += 1
print(f"Linear A unique intact tokens: known_cv={tok_known}, unknown={sum(tok_unknown.values())}, top_unknown={tok_unknown.most_common(15)}")

# Check complete 5-vowel series in Linear A
complete_series = ["", "k", "p", "r", "t"]
series_counts = {c: Counter() for c in complete_series}
all_vowel_type = Counter()
all_vowel_tok = Counter()
for w in exp_unique:
    for t in w.tokens:
        cv = get_syllable_cv(t)
        if cv:
            c, v = cv
            all_vowel_type[v] += 1
            if c in series_counts:
                series_counts[c][v] += 1
for w in exp_intact:
    for t in w.tokens:
        cv = get_syllable_cv(t)
        if cv:
            all_vowel_tok[cv[1]] += 1
print("Linear A all-vowel (type):", dict(all_vowel_type))
print("Linear A all-vowel (token):", dict(all_vowel_tok))
print("Linear A complete 5-vowel series (type):", {c or "V": dict(cnt) for c, cnt in series_counts.items()})

# Check Hittite and Luwian TTL syllabic words
for fname in ["hittite.ttl", "luwiancn.ttl"]:
    txt = (COMP / fname).read_text(encoding="utf-8")
    translits = re.findall(r'<http://www\.isocat\.org/datcat/transliteration>\s+"([^"]+)"', txt)
    cleaned = []
    for t in translits:
        t2 = re.sub(r'^(?:URU|D|GIŠ|LÚ|MUNUS|KUR|ÍD|NA₄|TÚG|DUG|UZU|É|KUŠ|MÍ|LUGAL)-', '', t)
        if any(c.islower() for c in t2) and not re.match(r'^[A-Z₀-₉\-\s]+$', t2):
            cleaned.append(t2)
    print(f"{fname}: total={len(translits)}, syllabic={len(cleaned)}, sample={cleaned[:15]}")

# Check Etruscan filtering
with (COMP / "openetruscan_forms.csv").open(encoding="utf-8") as f:
    erows = list(csv.DictReader(f))
e_valid = [r["form"].strip() for r in erows if 2 <= len(r["form"].strip()) <= 15 and not r["form"].strip().startswith("acevz")]
print(f"Etruscan filtered: {len(e_valid)} / {len(erows)}")

# Check IE-CoR Hittite formatting
ie = json.loads((COMP / "iecor_ancient.json").read_text(encoding="utf-8"))
print("IE-CoR Hittite sample forms:", [x["form"] for x in ie["Hittite"][:15]])
print("IE-CoR Mycenaean sample:", [(x["form"], x["segments"]) for x in ie["Mycenaean_Greek"][:10]])

# Check NorthEuraLex languages
ne = json.loads((COMP / "northeuralex_controls.json").read_text(encoding="utf-8"))
for k, v in ne.items():
    print(f"NorthEuraLex {k}: n={len(v)}, sample_segs={[x['segments'] for x in v[:3]]}")
