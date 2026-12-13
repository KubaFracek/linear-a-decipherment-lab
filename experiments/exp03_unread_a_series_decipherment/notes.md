# Stage D (`exp03_unread_a_series_decipherment`) — Calibrated LOO Phonetic-Feature Solver

## 1. Honest Leave-One-Out Calibration on Known `AB` Signs (Explore Split Only)
- **Core-3 Pure Vowel (`a, i, u`) vs. `CV` AUROC:** **0.920** vs null 0.491 ($z = +2.50$, $p = 0.004$).
- **All-5 Pure Vowel (`a, e, i, o, u`) vs. `CV` AUROC:** 0.677 ($p = 0.1377$).
- **Kober Minimal-Pair Consonant-Row Top-1 / Top-3:** 6.2% ($p=0.4152$) / 37.5% ($p=0.002$).
- **Kober Minimal-Pair Vowel Top-1:** 27.1% ($p=0.1078$).
- **PPMI Distributional Neighbor Vowel Top-1:** 26.5% ($p=0.1637$).

## 2. Pre-Registered Dossiers for Unread / Disputed Signs (Explore Split)
- **`*56`** (n=41, intact≥2=34): init=23.5%, med=52.9%, fin=23.5% → **CV_SYLLABOGRAM**; before_w=0; Kober V=['u', 'a'], C=['n', 'k', 'r']; pairs=['*56-ni ~ ku-ni (initial, ku)', '*56-ni ~ ru-ni (initial, ru)', '*56-ni ~ ti-ni (initial, ti)']
- **`*301`** (n=23, intact≥2=15): init=13.3%, med=53.3%, fin=33.3% → **CV_SYLLABOGRAM**; before_w=6; Kober V=['u', 'e'], C=['k', 't', 'r']; pairs=['*301-*301 ~ e-*301 (initial, e)', '*301-*301 ~ te-*301 (initial, te)', 'te-*301 ~ te-ke (final, ke)']
- **`*79`** (n=26, intact≥2=23): init=47.8%, med=39.1%, fin=13.0% → **CV_SYLLABOGRAM**; before_w=1; Kober V=['i', 'a'], C=['r', 'd', 't']; pairs=['*79-du ~ a-du (initial, a)', '*79-du ~ si-du (initial, si)', '*79-du ~ su-du (initial, su)']
- **`*118`** (n=17, intact≥2=12): init=0.0%, med=16.7%, fin=83.3% → **CV_SYLLABOGRAM**; before_w=0; Kober V=['a', 'u'], C=['r', 'd', 'n']; pairs=['ki-*118 ~ ki-da (final, da)', 'ki-*118 ~ ki-nu (final, nu)', 'ki-*118 ~ ki-ra (final, ra)']
- **`*306`** (n=11, intact≥2=10): init=80.0%, med=0.0%, fin=20.0% → **V_OR_PREFIX_HEAVY**; before_w=0; Kober V=['i', 'e'], C=['q', 'd', 'm']; pairs=['*306-tu ~ da-tu (initial, da)', '*306-tu ~ mi-tu (initial, mi)', '*306-tu ~ qe-tu (initial, qe)']
- **`*309`** (n=0, intact≥2=0): init=0.0%, med=0.0%, fin=0.0% → **INSUFFICIENT_DATA**; before_w=0; Kober V=[], C=[]; pairs=[]
- **`*86`** (n=4, intact≥2=2): init=50.0%, med=0.0%, fin=50.0% → **INSUFFICIENT_DATA**; before_w=0; Kober V=['u'], C=['d']; pairs=['*188-*86 ~ *188-du (final, du)']
- **`*188`** (n=10, intact≥2=9): init=77.8%, med=0.0%, fin=22.2% → **V_OR_PREFIX_HEAVY**; before_w=0; Kober V=['i', 'a'], C=['V', 's', 'n']; pairs=['*188-*308 ~ i-*308 (initial, i)', '*188-du ~ a-du (initial, a)', '*188-du ~ si-du (initial, si)']
- **`*310`** (n=8, intact≥2=7): init=0.0%, med=85.7%, fin=14.3% → **CV_SYLLABOGRAM**; before_w=0; Kober V=['a', 'u'], C=['r', 'd', 'n']; pairs=['ki-*310 ~ ki-da (final, da)', 'ki-*310 ~ ki-nu (final, nu)', 'ki-*310 ~ ki-ra (final, ra)']
- **`*34`** (n=7, intact≥2=6): init=16.7%, med=83.3%, fin=0.0% → **CV_SYLLABOGRAM**; before_w=0; Kober V=[], C=[]; pairs=[]
- **`*305`** (n=6, intact≥2=4): init=25.0%, med=0.0%, fin=75.0% → **CV_SYLLABOGRAM**; before_w=0; Kober V=['a', 'i'], C=['k', 's', 'n']; pairs=['*305-ru ~ a-ru (initial, a)', '*305-ru ~ ka-ru (initial, ka)', '*305-ru ~ ki-ru (initial, ki)']
- **`*123`** (n=6, intact≥2=5): init=0.0%, med=40.0%, fin=60.0% → **CV_SYLLABOGRAM**; before_w=0; Kober V=['o'], C=['r']; pairs=['a-*123-te ~ a-ro-te (medial, ro)']
