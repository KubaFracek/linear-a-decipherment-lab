"""Corpus, split and manifest integrity checks for the Linear A lab.

These tests use only the standard library, so they run in CI without the
plotting stack. Run them with:

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.lineara_corpus import BLIND_HOLDOUT_SITES, SPLITS_PATH, load_corpus  # noqa: E402


class ManifestTest(unittest.TestCase):
    def test_manifest_hashes_match(self) -> None:
        manifest = ROOT / "MANIFEST.sha256"
        mismatched = []
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, rel = line.split(None, 1)
            path = ROOT / rel.strip().lstrip("*")
            self.assertTrue(path.exists(), f"missing manifest entry: {rel}")
            raw = path.read_bytes()
            candidates = {
                hashlib.sha256(raw).hexdigest(),
                hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
                hashlib.sha256(raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")).hexdigest(),
            }
            if digest not in candidates:
                mismatched.append(rel)
        self.assertEqual(mismatched, [], "files changed without updating MANIFEST.sha256")


class CorpusTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.docs, cls.signs, _ = load_corpus()
        cls.splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))

    def test_corpus_size_is_stable(self) -> None:
        summary = self.splits["summary"]
        expected = summary["explore"]["n_docs"] + summary["blind_holdout"]["n_docs"]
        self.assertEqual(len(self.docs), expected)
        self.assertGreater(len(self.signs), 300)

    def test_document_ids_are_unique(self) -> None:
        ids = [d.doc_id for d in self.docs]
        self.assertEqual(len(ids), len(set(ids)))

    def test_every_document_has_a_frozen_split(self) -> None:
        frozen = self.splits["doc_splits"]
        for doc in self.docs:
            self.assertIn(doc.doc_id, frozen)
            self.assertEqual(doc.split, frozen[doc.doc_id], doc.doc_id)

    def test_blind_holdout_is_site_level(self) -> None:
        """No site may contribute documents to both explore and holdout."""
        self.assertEqual(set(self.splits["blind_holdout_sites"]), set(BLIND_HOLDOUT_SITES))
        explore_sites = {d.site for d in self.docs if d.split == "explore"}
        holdout_sites = {d.site for d in self.docs if d.split == "blind_holdout"}
        self.assertEqual(explore_sites & holdout_sites, set())
        self.assertTrue(holdout_sites <= set(BLIND_HOLDOUT_SITES))

    def test_split_summary_matches_corpus(self) -> None:
        summary = self.splits["summary"]
        for split in ("explore", "blind_holdout"):
            n = sum(1 for d in self.docs if d.split == split)
            self.assertEqual(n, summary[split]["n_docs"], split)


if __name__ == "__main__":
    unittest.main()
