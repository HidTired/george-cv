import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from george_cv.manifest import group_inventory, sha256
from george_cv.review import LABEL_FIELDS, import_decisions, write_sheet


class ReviewTests(unittest.TestCase):
    def test_sheet_is_blank_and_only_explicit_evidence_imports(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = root / "test.jpg"
            Image.new("RGB", (10, 10), "blue").save(image)
            digest = sha256(image)
            row = {"path": image.name, "image_id": digest, "sha256": digest,
                   "version": "fixture", "observed_label": 1, "confirmed_label": None}
            manifest = {"images": [row], "integrity": {"observed_label_conflicts": []}}
            page = root / "page"
            self.assertEqual(write_sheet(root, manifest, page, "labels"), 1)
            html = (page / "review.html").read_text()
            self.assertIn("data:image/jpeg;base64,", html)
            self.assertIn('href="#item-1"', html)
            self.assertIn("CSV data row 1 (line 2)", html)
            self.assertIn("Open full image", html)
            draft = page / "decisions.csv"
            with self.assertRaisesRegex(ValueError, "No completed"):
                import_decisions(root, manifest, draft, "labels")
            decision = root / "owner.csv"
            with decision.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=LABEL_FIELDS)
                writer.writeheader()
                writer.writerow({"path": image.name, "sha256": digest, "label": "georges",
                                 "source": "test fixture", "review": "synthetic owner review"})
            evidence = import_decisions(root, manifest, decision, "labels")
            self.assertEqual(evidence[image.name]["label"], "georges")
            self.assertIsNone(row["confirmed_label"])
            image.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                import_decisions(root, manifest, decision, "labels")

    def test_review_can_reject_a_visual_edge_without_changing_labels(self):
        a, b = "a" * 64, "b" * 64
        rows = [{"image_id": key, "dhash": "0" * 16, "sources": [], "observed_label": i,
                 "path": key} for i, key in enumerate((a, b))]
        audit = group_inventory(rows, pair_reviews={
            f"{a}:{b}": {"decision": "different", "review": "test fixture"}})
        self.assertEqual(len(audit["near_duplicate_candidates"]), 1)
        self.assertNotEqual(rows[0]["group_id"], rows[1]["group_id"])
        self.assertEqual([row["observed_label"] for row in rows], [0, 1])
