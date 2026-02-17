import unittest

from scripts.annotate_detector import normalize_class_name, sanitize_annotation, sanitize_region


class AnnotateDetectorTests(unittest.TestCase):
    def test_normalize_class_name_aliases(self):
        self.assertEqual(normalize_class_name("hand_bottom"), "hand_bottom")
        self.assertEqual(normalize_class_name("bottom_hand"), "hand_bottom")
        self.assertEqual(normalize_class_name("discards"), "discard")
        self.assertEqual(normalize_class_name("melds"), "called")
        self.assertIsNone(normalize_class_name("unknown"))

    def test_sanitize_region_clamps_and_bounds(self):
        out = sanitize_region(
            {
                "class_name": "right_hand",
                "bbox": {"x": 0.95, "y": -1.0, "width": 0.2, "height": 2.0},
                "confidence": 1.4,
            }
        )
        self.assertIsNotNone(out)
        assert out is not None
        self.assertEqual(out["class_name"], "hand_right")
        self.assertAlmostEqual(out["bbox"]["x"], 0.95)
        self.assertAlmostEqual(out["bbox"]["y"], 0.0)
        self.assertAlmostEqual(out["bbox"]["width"], 0.05)
        self.assertAlmostEqual(out["bbox"]["height"], 1.0)
        self.assertAlmostEqual(out["confidence"], 1.0)

    def test_sanitize_annotation_filters_invalid_and_dupes(self):
        data = {
            "regions": [
                {
                    "class_name": "discard",
                    "bbox": {"x": 0.2, "y": 0.2, "width": 0.3, "height": 0.4},
                    "confidence": 0.9,
                },
                {
                    "class_name": "discard",
                    "bbox": {"x": 0.2, "y": 0.2, "width": 0.3, "height": 0.4},
                    "confidence": 0.9,
                },
                {
                    "class_name": "nope",
                    "bbox": {"x": 0.2, "y": 0.2, "width": 0.3, "height": 0.4},
                },
                {
                    "class_name": "called",
                    "bbox": {"x": 0.2, "y": 0.2, "width": 0.0, "height": 0.4},
                },
            ]
        }
        out = sanitize_annotation(data)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["class_name"], "discard")


if __name__ == "__main__":
    unittest.main()
