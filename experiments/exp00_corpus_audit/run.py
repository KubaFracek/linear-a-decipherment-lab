"""
Stage A (exp00): Canonical Linear A Corpus Audit & Site-Level Blind Split Freeze.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lineara_corpus import (
    SEED,
    freeze_splits,
    get_syllable_cv,
    load_corpus,
)

OUT_DIR = pathlib.Path(__file__).resolve().parent


def shannon_entropy(counts: Counter) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return -sum((c / total) * math.log2(c / total) for c in counts.values() if c > 0)


def main() -> None:
    docs, signs, reading_to_sign = load_corpus(use_saved_splits=False)
    split_payload = freeze_splits(docs)

    all_words = [w for d in docs for w in d.words]
    intact_words = [w for w in all_words if w.intact]
    multi_intact = [w for w in intact_words if len(w.tokens) >= 2]

    tok_counter = Counter(t for w in all_words for t in w.tokens)
    intact_tok_counter = Counter(t for w in intact_words for t in w.tokens)
    uni_sign_counter = Counter(s for d in docs for s in d.unicode_signs)

    # Categorize tokens in words: standard LB vs unread/disputed
    std_toks = {t: c for t, c in tok_counter.items() if get_syllable_cv(t) is not None}
    unread_toks = {t: c for t, c in tok_counter.items() if get_syllable_cv(t) is None}

    # Check word lengths (intact)
    len_dist = Counter(len(w.tokens) for w in intact_words)
    mean_len = float(np.mean([len(w.tokens) for w in intact_words])) if intact_words else 0.0

    # Unique intact word types & hapax ratio
    word_types = Counter(w.canonical for w in intact_words)
    hapax = sum(1 for _, c in word_types.items() if c == 1)
    hapax_ratio = hapax / max(1, len(word_types))

    # Top unread signs across BOTH words and unicode_signs
    unread_in_words = sorted(unread_toks.items(), key=lambda kv: (-kv[1], kv[0]))
    unread_in_uni = []
    for sid, cnt in uni_sign_counter.most_common():
        si = signs.get(sid)
        if si and si.is_unread:
            unread_in_uni.append({"sign_id": sid, "reading": si.reading, "unicode": si.unicode_char, "uni_count": cnt, "word_count": tok_counter.get(si.reading, 0)})

    # Site breakdown
    site_stats = []
    all_sites = sorted({d.site for d in docs})
    for s in all_sites:
        sdocs = [d for d in docs if d.site == s]
        sw = [w for d in sdocs for w in d.words]
        siw = [w for w in sw if w.intact]
        site_stats.append({
            "site": s,
            "split": sdocs[0].split,
            "n_docs": len(sdocs),
            "n_word_docs": sum(1 for d in sdocs if d.words),
            "n_words": len(sw),
            "n_intact_words": len(siw),
            "n_unicode_signs": sum(len(d.unicode_signs) for d in sdocs),
        })
    site_stats.sort(key=lambda r: (-r["n_words"], -r["n_unicode_signs"]))

    # Document type breakdown
    dtype_counts = Counter(d.doc_type for d in docs)
    dtype_words = Counter()
    for d in docs:
        dtype_words[d.doc_type] += len(d.words)

    metrics = {
        "seed": SEED,
        "corpus_totals": {
            "n_documents": len(docs),
            "n_sites": len(all_sites),
            "n_docs_with_unicode": sum(1 for d in docs if d.unicode_signs),
            "n_docs_with_words": sum(1 for d in docs if d.words),
            "n_docs_with_numerals": sum(1 for d in docs if d.has_numerals),
            "n_unicode_sign_tokens": sum(uni_sign_counter.values()),
            "n_unique_unicode_signs": len(uni_sign_counter),
            "n_words_total": len(all_words),
            "n_intact_words": len(intact_words),
            "n_intact_words_len_ge_2": len(multi_intact),
            "n_unique_intact_word_types": len(word_types),
            "hapax_legomena": hapax,
            "hapax_ratio": round(hapax_ratio, 4),
            "mean_intact_word_length": round(mean_len, 3),
            "n_syllabogram_tokens_in_words": sum(tok_counter.values()),
            "n_unique_tokens_in_words": len(tok_counter),
            "std_lb_token_coverage": round(sum(std_toks.values()) / max(1, sum(tok_counter.values())), 4),
            "unread_token_count_in_words": sum(unread_toks.values()),
            "unread_unique_types_in_words": len(unread_toks),
            "shannon_entropy_bits_word_tokens": round(shannon_entropy(tok_counter), 4),
            "shannon_entropy_bits_unicode_signs": round(shannon_entropy(uni_sign_counter), 4),
        },
        "splits": split_payload["summary"],
        "word_length_distribution_intact": {str(k): v for k, v in sorted(len_dist.items())},
        "top_20_word_tokens": tok_counter.most_common(20),
        "top_25_unread_word_tokens": unread_in_words[:25],
        "top_20_unread_unicode_signs": unread_in_uni[:20],
        "top_25_intact_words": word_types.most_common(25),
        "top_15_sites": site_stats[:15],
        "doc_types_top12": [{"type": t, "docs": c, "words": dtype_words[t]} for t, c in dtype_counts.most_common(12)],
    }

    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    # Academic black-on-white figure
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.edgecolor": "#000000",
        "axes.linewidth": 0.9,
        "text.color": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
    })
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=220, facecolor="white")
    fig.subplots_adjust(wspace=0.34, top=0.84, bottom=0.18, left=0.07, right=0.98)

    # Panel A: Top 12 Sites by Word Count (Explore vs Blind Holdout)
    top12 = site_stats[:12]
    ys = np.arange(len(top12))[::-1]
    vals = [r["n_words"] for r in top12]
    cols = ["#8B1E1E" if r["split"] == "blind_holdout" else "#222222" for r in top12]
    axes[0].barh(ys, vals, color=cols, edgecolor="#000000", linewidth=0.6)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([f"{r['site']} ({'BLIND' if r['split']=='blind_holdout' else 'EXP'})" for r in top12], fontsize=8.5)
    axes[0].set_xlabel("Segmented Word Tokens", fontsize=9.5)
    axes[0].set_title("A. Site-Level Blind Split (Top 12 Sites)", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="x", linestyle=":", alpha=0.4, color="#666666")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel B: Intact Word Length Distribution
    lens = sorted(len_dist.keys())
    lcnts = [len_dist[k] for k in lens]
    axes[1].bar(lens, lcnts, color="#333333", edgecolor="#000000", linewidth=0.7)
    axes[1].set_xlabel("Syllabograms per Intact Word", fontsize=9.5)
    axes[1].set_ylabel("Attestations", fontsize=9.5)
    axes[1].set_title(f"B. Word Length (mean = {mean_len:.2f} signs)", fontsize=10.5, fontweight="bold")
    axes[1].grid(axis="y", linestyle=":", alpha=0.4, color="#666666")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    # Panel C: Top 12 Unread / Disputed Signs in Word Corpus
    top_u = unread_in_words[:12]
    uy = np.arange(len(top_u))[::-1]
    axes[2].barh(uy, [c for _, c in top_u], color="#8B1E1E", edgecolor="#000000", linewidth=0.6)
    axes[2].set_yticks(uy)
    axes[2].set_yticklabels([t for t, _ in top_u], fontsize=9)
    axes[2].set_xlabel("Attestations Inside Syllabic Words", fontsize=9.5)
    axes[2].set_title("C. Unread / Disputed Signs in Words", fontsize=10.5, fontweight="bold")
    axes[2].grid(axis="x", linestyle=":", alpha=0.4, color="#666666")
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)

    fig.suptitle("Stage A (exp00) — Linear A Canonical Corpus Audit & Blind Site-Level Holdout", fontsize=12.5, fontweight="bold", y=0.96)
    fig.savefig(OUT_DIR / "corpus_overview.png", dpi=220, facecolor="white")
    plt.close(fig)

    # Write concise notes.md
    exp_s = split_payload["summary"]["explore"]
    hld_s = split_payload["summary"]["blind_holdout"]
    notes = f"""# Stage A (`exp00_corpus_audit`) — Canonical Corpus Audit & Blind Site-Level Split

- **Documents:** {len(docs):,} total across {len(all_sites)} Minoan sites ({sum(1 for d in docs if d.unicode_signs):,} with Unicode text; {sum(1 for d in docs if d.words):,} with explicit word segmentation; {sum(1 for d in docs if d.has_numerals):,} with Aegean numerals).
- **Tokens:** {sum(uni_sign_counter.values()):,} intact Linear A Unicode sign tokens ({len(uni_sign_counter)} unique signs, $H = {shannon_entropy(uni_sign_counter):.3f}$ bits); {len(all_words):,} segmented words ({len(intact_words):,} fully intact, {len(word_types):,} unique intact types, hapax ratio = {hapax_ratio:.1%}, mean length = {mean_len:.2f} syllabograms).
- **Linear B (`AB`) phonetic coverage inside words:** {metrics['corpus_totals']['std_lb_token_coverage']:.1%} of syllabogram tokens carry a standard Linear B phonetic value; {sum(unread_toks.values()):,} tokens ({len(unread_toks)} distinct types) are unread/disputed (`*301`, `*56`, `*79`, `*118`, `*305`, `*306`, `*312`, etc.).
- **Strict Site-Level Blind Split (`data/processed/splits.json`, `SEED={SEED}`):**
  - **Explore:** {exp_s['n_docs']:,} docs across {exp_s['n_sites']} sites ({exp_s['n_words']:,} words, {exp_s['n_intact_words']:,} intact — Haghia Triada, Phaistos, Knossos, Iouktas, Arkhanes, Mallia, Petras, etc.).
  - **Blind Holdout (LOCKED until `exp05`):** {hld_s['n_docs']:,} docs across {hld_s['n_sites']} unseen sites ({hld_s['n_words']:,} words, {hld_s['n_intact_words']:,} intact — Khania, Zakros, Palaikastro, Syme, Tylissos, Psykhro, Troullos; {100.0 * hld_s['n_words'] / max(1, len(all_words)):.1f}% of words).
"""
    (OUT_DIR / "notes.md").write_text(notes, encoding="utf-8")

    print(json.dumps(metrics["corpus_totals"], indent=2))
    print("\nExplore vs Blind Holdout:")
    print("  Explore:", exp_s["n_docs"], "docs,", exp_s["n_words"], "words,", exp_s["n_intact_words"], "intact")
    print("  Holdout:", hld_s["n_docs"], "docs,", hld_s["n_words"], "words,", hld_s["n_intact_words"], "intact",
          f"({100.0*hld_s['n_words']/max(1,len(all_words)):.1f}%)")
    print("\nTop 15 unread tokens in words:", unread_in_words[:15])
    print("Top 15 intact words:", word_types.most_common(15))


if __name__ == "__main__":
    main()
