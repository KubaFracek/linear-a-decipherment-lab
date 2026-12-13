"""
One-command deterministic reproduction pipeline for the Linear A Decipherment Lab.
Executes Stages A..F (exp00..exp05), renders Plate I & Plate II, and updates MANIFEST.sha256.
"""

from __future__ import annotations

import hashlib
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent

STEPS = [
    "experiments/exp00_corpus_audit/run.py",
    "experiments/exp01_linear_b_transfer_audit/run.py",
    "experiments/exp02_minoan_morphology_and_libation/run.py",
    "experiments/exp03_unread_a_series_decipherment/run.py",
    "experiments/exp04_language_family_benchmark/run.py",
    "experiments/exp05_blind_site_validation/run.py",
    "src/render_visual_guides.py",
]


def write_manifest() -> None:
    lines = []
    targets = sorted(
        list((ROOT / "data" / "processed").glob("*.json"))
        + list((ROOT / "experiments").glob("*/metrics.json"))
        + list((ROOT / "assets").glob("*.png"))
    )
    for p in targets:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        rel = p.relative_to(ROOT).as_posix()
        lines.append(f"{h}  {rel}")
    (ROOT / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote MANIFEST.sha256 ({len(lines)} artifacts).")


def main() -> None:
    for step in STEPS:
        print(f"\n>>> Running {step} ...")
        subprocess.run([sys.executable, str(ROOT / step)], check=True)
    write_manifest()
    print("\nAll Linear A Decipherment Lab stages completed deterministically.")


if __name__ == "__main__":
    main()
