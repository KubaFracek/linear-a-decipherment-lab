import json, pathlib

p = pathlib.Path(__file__).resolve().parent / "findings.json"
f = json.loads(p.read_text(encoding="utf-8"))

print("=== PART 1: ALIGNED INSCRIPTIONS ===")
for ins in f["part1_libation_grammar"]["aligned_inscriptions"]:
    print(f"  {ins['doc_id']:14s} ({ins['site']:14s}) slots={ins['slot_sequence']} LLR={ins['automaton_score']['log_likelihood_ratio']:+.2f}")

print("\n=== PART 1: AUTOMATON & LOIO ===")
print("Monotonicity:", f["part1_libation_grammar"]["automaton"]["explore_monotonicity"])
print("LOIO CV:", f["part1_libation_grammar"]["automaton"]["loio_cv"])
print("S5->S6:", f["part1_libation_grammar"]["s5_ipinama_to_s6_sirute"])

print("\n=== PART 2: GENRE CONTRAST ===")
for k, v in f["part2_administrative_contrast"]["genre_summary"].items():
    print(f"  {k}: {v}")
print("Word length test:", f["part2_administrative_contrast"]["word_length_test_rel_vs_tab"])
print("Vocab overlap:", f["part2_administrative_contrast"]["vocabulary_overlap_len_ge2"])
print("\nTop Initial Enrichments (Rel vs Tab):")
for r in f["part2_administrative_contrast"]["sign_enrichment_initial_top15"][:10]:
    print(" ", r)
print("\nTop Final Enrichments (Rel vs Tab):")
for r in f["part2_administrative_contrast"]["sign_enrichment_final_top15"][:10]:
    print(" ", r)

print("\n=== PART 2: KEYWORD PROFILES ===")
for kw, pr in f["part2_administrative_contrast"]["keyword_profiles"].items():
    if pr["n_tablet_occ"] > 0:
        print(f"  {kw:14s}: n={pr['n_tablet_occ']:2d} docs={pr['n_docs']:2d} rel_pos={pr['mean_rel_pos']:.2f} "
              f"first={pr['first_word_rate']} last={pr['last_word_rate']} bef1st={pr['before_first_num_rate']} "
              f"immNum={pr['imm_num_rate']} nearNum={pr['near_num_rate']} role={pr['dominant_role']}")

print("\n=== PART 2: POSITIONAL TESTS ===")
print(" ", f["part2_administrative_contrast"]["positional_tests"])

print("\n=== PART 2: KU-RO ARITHMETIC ===")
ka = f["part2_administrative_contrast"]["kuro_arithmetic_verification"]
print(f"  evaluable={ka['total_evaluable_sections']} exact={ka['total_exact_matches']} "
      f"clean={ka['lacuna_free_sections']} clean_exact={ka['lacuna_free_exact_matches']}")
for c in ka["exact_match_examples"]:
    print("  EXACT:", c["doc_id"], c["preceding_nums"], "+halves:", c["preceding_halves_707"], "=>", c["kuro_val"])
print("  PO-TO-KU-RO:", ka["po_to_ku_ro_attestations"])

print("\n=== PART 3: NULL A vs NULL B ===")
print("Null A (Unigram Shuffle):")
for k, v in f["part3_unsupervised_morphology"]["permutation_null_A_unigram_shuffle"].items():
    print(f"  {k:22s}: obs={v['observed']:8.3f} null={v['null_mean']:8.3f}±{v['null_std']:6.3f} Z={v['z_score']:+7.3f} p={v['emp_p_value']}")
print("Null B (Bigram Markov):")
for k, v in f["part3_unsupervised_morphology"]["permutation_null_B_bigram_markov"].items():
    print(f"  {k:22s}: obs={v['observed']:8.3f} null={v['null_mean']:8.3f}±{v['null_std']:6.3f} Z={v['z_score']:+7.3f} p={v['emp_p_value']}")

print("\nTop Boundary Entropy Prefixes (1-sign):")
for r in f["part3_unsupervised_morphology"]["boundary_entropy"]["prefix_1sign"][:10]:
    print(" ", r)
print("\nTop Boundary Entropy Suffixes (1-sign):")
for r in f["part3_unsupervised_morphology"]["boundary_entropy"]["suffix_1sign"][:10]:
    print(" ", r)
print("\nTop Boundary Entropy Prefixes (2-sign):")
for r in f["part3_unsupervised_morphology"]["boundary_entropy"]["prefix_2sign"][:10]:
    print(" ", r)
print("\nTop Boundary Entropy Suffixes (2-sign):")
for r in f["part3_unsupervised_morphology"]["boundary_entropy"]["suffix_2sign"][:10]:
    print(" ", r)

print("\nTop MDL Prefixes:", f["part3_unsupervised_morphology"]["mdl_segmentation"]["top_prefixes"][:12])
print("Top MDL Suffixes:", f["part3_unsupervised_morphology"]["mdl_segmentation"]["top_suffixes"][:12])
print("MDL Segmented Rate:", f["part3_unsupervised_morphology"]["mdl_segmentation"]["segmented_rate"])

print("\nTop Exact Suffix Paradigms (with zero):")
for r in f["part3_unsupervised_morphology"]["exact_paradigms_1sign"]["suffix_with_zero"]["paradigms"][:25]:
    print(f"  {r['stem']:14s} (len={r['stem_len']}, k={r['n_affixes']}): {r['affixes']} -> {r['forms']}")

print("\nTop Exact Prefix Paradigms (with zero):")
for r in f["part3_unsupervised_morphology"]["exact_paradigms_1sign"]["prefix_with_zero"]["paradigms"][:25]:
    print(f"  {r['stem']:14s} (len={r['stem_len']}, k={r['n_affixes']}): {r['affixes']} -> {r['forms']}")

print("\nTop Suffix Affix Pairs (overt):", f["part3_unsupervised_morphology"]["exact_paradigms_1sign"]["suffix_overt_only"]["top_affix_pairs"][:10])
print("Top Prefix Affix Pairs (overt):", f["part3_unsupervised_morphology"]["exact_paradigms_1sign"]["prefix_overt_only"]["top_affix_pairs"][:10])

print("\nGenre Affix Contrast (len>=3 types):")
gac = f["part3_unsupervised_morphology"]["genre_affix_contrast"]
print(f"  Rel types={gac['n_rel_types_ge3']}, Tab types={gac['n_tab_types_ge3']}")
print("  Prefixes:", [(x['affix'], x['rel_rate'], x['tab_rate']) for x in gac['prefixes']])
print("  Suffixes:", [(x['affix'], x['rel_rate'], x['tab_rate']) for x in gac['suffixes']])
