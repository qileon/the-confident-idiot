import unittest

import torch

import style_check


class StyleTest(unittest.TestCase):
    def test_blur_keeps_ink_and_softens(self):
        x = torch.zeros(1, 28, 28, dtype=torch.uint8)
        x[0, 10:18, 13:15] = 255
        y = style_check.blur(x, 0.8)
        self.assertEqual(y.dtype, torch.uint8)
        self.assertLess(abs(int(y.sum()) - int(x.sum())) / int(x.sum()), 0.02)
        self.assertLess(y.max(), 255)

    def test_score_uses_the_junk_class(self):
        logits = torch.zeros(2, 11)
        logits[0, 3] = 20
        logits[1, 10] = 20
        s, answer = style_check.score(logits)
        self.assertGreater(s[0], 0.99)
        self.assertLess(s[1], 0.01)
        self.assertEqual(answer[0], 3)


if __name__ == "__main__":
    unittest.main()
