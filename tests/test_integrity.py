import tempfile
import unittest
from pathlib import Path

from PIL import Image

from george_cv.manifest import build_manifest, group_inventory, sha256
from george_cv.splits import create_split, external_test, project_training_variant, validate_split


def sample(num, label=0, version="verified_v2", group=None):
    digest = f"{num:064x}"
    return {"image_id": digest, "sha256": digest, "group_id": group or digest,
            "path": f"{num}.jpg", "version": version, "sources": [],
            "observed_label": label, "confirmed_label": None, "source_verified": False}


class IntegrityTests(unittest.TestCase):
    def test_inventory_detects_damage_and_stable_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "data/verified_v2"
            for label in ("georges", "non_georges"):
                (base / label).mkdir(parents=True)
            valid = base / "georges/a.jpg"
            bad = base / "non_georges/b.jpg"
            Image.new("RGB", (16, 16), "white").save(valid)
            bad.write_bytes(b"bad jpg")
            first = build_manifest(root, ("verified_v2",))
            self.assertEqual(first, build_manifest(root, ("verified_v2",)))
            self.assertTrue(any("error" in row for row in first["images"]))
            digest = sha256(valid)
            valid.rename(valid.with_name("renamed.jpg"))
            manifest = build_manifest(root, ("verified_v2",))
            self.assertIn(digest, {row["image_id"] for row in manifest["images"]})
            self.assertTrue(all(row["confirmed_label"] is None for row in manifest["images"]))

    def test_near_groups_and_stable_previous_ids(self):
        a, b, c = sample(2), sample(3), sample(1)
        a["dhash"], b["dhash"], c["dhash"] = "0" * 16, "0" * 15 + "1", "0" * 15 + "3"
        audit = group_inventory([a, b], distance=2)
        self.assertEqual(len(audit["near_duplicate_candidates"]), 1)
        old = a["group_id"]
        group_inventory([a, b, c], distance=2, previous={a["image_id"]: old})
        self.assertEqual({row["group_id"] for row in (a, b, c)}, {old})

    def test_split_is_grouped_deterministic_and_detects_leak(self):
        rows = [sample(i, i % 2, group=f"group-{i // 2}") for i in range(20)]
        manifest = {"versions": ["verified_v2"], "images": rows}
        result = create_split(manifest, validation_fraction=0.25)
        self.assertEqual(result, create_split(manifest, validation_fraction=0.25))
        parts = result["parts"]
        leaked = {**parts, "validation": parts["validation"] + parts["train"][:1]}
        with self.assertRaisesRegex(ValueError, "crosses"):
            validate_split(leaked)

    def test_external_requires_review_sources_and_no_overlap(self):
        historical = ["raw", "cleaned", "verified", "verified_v2"]
        historical_row = sample(1, version="raw")
        historical_row["sources"] = ["https://example.invalid/known"]
        a, b = sample(2, 0, "external"), sample(3, 1, "external")
        manifest = {"versions": historical + ["external"], "images": [historical_row, a, b] + [
            sample(index, version=version) for index, version in enumerate(historical[1:], 10)
        ]}
        with self.assertRaisesRegex(ValueError, "confirmed label"):
            external_test(manifest, "external")
        for row in (a, b):
            row.update(confirmed_label=row["observed_label"], source_verified=True,
                       sources=[f"test-fixture:{row['image_id']}"])
        a["group_id"] = historical_row["group_id"]
        with self.assertRaisesRegex(ValueError, "overlaps"):
            external_test(manifest, "external")
        a["group_id"] = a["image_id"]
        self.assertEqual(len(external_test(manifest, "external")), 2)
        a["sources"] = ["https://example.invalid/known#fragment"]
        with self.assertRaisesRegex(ValueError, "overlaps"):
            external_test(manifest, "external")

    def test_variant_keeps_common_validation_and_test(self):
        held = sample(1, version="verified_v2")
        test = sample(2, 1, "external")
        raw = [sample(3, 0, "raw"), sample(4, 1, "raw"), sample(5, 1, "raw", held["group_id"])]
        reference = {"parts": {"train": [], "validation": [held], "test": [test]}}
        result = project_training_variant({"images": raw}, reference, "raw")
        self.assertEqual(result["parts"], {"train": raw[:2], "validation": [held], "test": [test]})
