import unittest

from scripts.annotations_to_yolo import select_split, yolo_line


class AnnotationsToYoloTests(unittest.TestCase):
    def test_yolo_line(self):
        line = yolo_line(
            "discard",
            {"x": 0.2, "y": 0.3, "width": 0.4, "height": 0.1},
        )
        self.assertEqual(line, "4 0.400000 0.350000 0.400000 0.100000")

    def test_select_split_deterministic(self):
        key = "sample-images/IMG_0001.PNG"
        a = select_split(key, 0.8, 0.2)
        b = select_split(key, 0.8, 0.2)
        self.assertEqual(a, b)
        self.assertIn(a, {"train", "val", "test"})


if __name__ == "__main__":
    unittest.main()
