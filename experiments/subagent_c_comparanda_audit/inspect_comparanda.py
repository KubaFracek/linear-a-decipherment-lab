import csv
import json
import pathlib
import re
from collections import Counter

comp = pathlib.Path(r"D:\Dev\BYBLOS\LinearA\data\external\comparanda")

# 1. Hittite & Luwian TTL
for fname in ["hittite.ttl", "luwiancn.ttl"]:
    txt = (comp / fname).read_text(encoding="utf-8")
    translits = re.findall(r'<http://www\.isocat\.org/datcat/transliteration>\s+"([^"]+)"', txt)
    print(f"{fname}: translits={len(translits)}, sample={translits[:20]}")

# 2. CUC Ugaritic & Hurrian
def parse_tf(path):
    res = {}
    cur = 0
    in_body = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if not in_body:
            if line.strip() == "":
                in_body = True
            continue
        if "\t" in line:
            k, v = line.split("\t", 1)
            cur = int(k)
            res[cur] = v
        else:
            cur += 1
            if line:
                res[cur] = line
    return res

cuc_lang = parse_tf(comp / "cuc_language.tf")
cuc_cons = parse_tf(comp / "cuc_g_cons.tf")
lang_counts = Counter()
lang_samples = {}
for node, lang in cuc_lang.items():
    w = cuc_cons.get(node, "")
    if w and not set(w) <= {"x"}:
        lang_counts[lang] += 1
        lang_samples.setdefault(lang, []).append(w)
print("CUC languages:", lang_counts)
for l, s in lang_samples.items():
    print(f"  CUC {l} unique={len(set(s))} sample={s[:15]}")

# 3. Linear B words
with (comp / "linear_b_words.tsv").open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f, delimiter="\t"))
print("Linear B words:", len(rows), "word_types:", Counter(r["Word_Type"] for r in rows), "sources:", Counter(r["Source"] for r in rows))

# 4. OpenEtruscan
with (comp / "openetruscan_forms.csv").open(encoding="utf-8") as f:
    erows = list(csv.DictReader(f))
print("Etruscan forms:", len(erows), "sample:", [r["form"] for r in erows[:20]])

# 5. Phoenician
ph_txt = (comp / "deaps_kai26_hebrew.txt").read_text(encoding="utf-8")
ph_words = ph_txt.split()
print("Phoenician tokens:", len(ph_words), "unique:", len(set(ph_words)), "sample:", ph_words[:10])

# 6. Middle Egyptian
eg_txt = (comp / "middle_egyptian_aes.txt").read_text(encoding="utf-8")
eg_words = eg_txt.split()
print("Middle Egyptian tokens:", len(eg_words), "unique:", len(set(eg_words)), "sample:", eg_words[:15])

# 7. Linear Elamite
le = json.loads((comp / "linear_elamite_oclei.json").read_text(encoding="utf-8"))
le_lines = [ln for rec in le for ln in rec.get("lines", [])]
le_chars = Counter(ch for ln in le_lines for ch in ln if not ch.isspace())
print("Linear Elamite docs:", len(le), "lines:", len(le_lines), "unique PUA signs:", len(le_chars), "total signs:", sum(le_chars.values()))
