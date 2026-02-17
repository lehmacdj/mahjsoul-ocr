import unittest

from scripts.relabel_red_fives import parse_label


class ParseLabelTests(unittest.TestCase):
    def test_parse_canonical_labels(self):
        i = parse_label("0m")
        self.assertEqual(i.canonical, "0m")
        self.assertTrue(i.is_red_five)

        j = parse_label("5p")
        self.assertEqual(j.canonical, "5p")
        self.assertTrue(j.is_five_like)
        self.assertFalse(j.is_red_five)

    def test_parse_red_aliases(self):
        i = parse_label("red_5m")
        self.assertEqual(i.canonical, "0m")
        self.assertTrue(i.is_red_five)

        j = parse_label("aka5p")
        self.assertEqual(j.canonical, "0p")
        self.assertTrue(j.is_red_five)

        k = parse_label("5s_r")
        self.assertEqual(k.canonical, "0s")
        self.assertTrue(k.is_red_five)

    def test_parse_non_red_five_alias(self):
        i = parse_label("tile_5m")
        self.assertEqual(i.canonical, "5m")
        self.assertTrue(i.is_five_like)
        self.assertFalse(i.is_red_five)

    def test_parse_non_tile(self):
        i = parse_label("face_down")
        self.assertIsNone(i.canonical)
        self.assertFalse(i.is_tile)


if __name__ == "__main__":
    unittest.main()
