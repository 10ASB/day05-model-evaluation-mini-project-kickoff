"""Run python -m unittest test_metrics. Exhaust all four-item binary cases."""
import unittest
from itertools import product
from model_evaluation import classification_metrics


class MetricsTests(unittest.TestCase):
    def test_every_confusion_matrix_of_size_four(self):
        for truth, pred in product(product((0,1),repeat=4),repeat=2):
            actual = classification_metrics(truth, pred)
            positives = {i for i,v in enumerate(truth) if v}
            flagged = {i for i,v in enumerate(pred) if v}
            hits = len(positives & flagged)
            with self.subTest(truth=truth, pred=pred):
                self.assertEqual(actual['TP'], hits)
                self.assertEqual(actual['FP'], len(flagged - positives))
                self.assertEqual(actual['FN'], len(positives - flagged))
                self.assertEqual(actual['TN'], 4-len(positives | flagged))
                self.assertEqual(actual['accuracy'], 1-len(positives ^ flagged)/4)
                self.assertEqual(actual['precision'], hits/max(1,len(flagged)))
                self.assertEqual(actual['recall'], hits/max(1,len(positives)))
                self.assertAlmostEqual(actual['f1'], 2*hits/max(1,len(flagged)+len(positives)))

    def test_rejects_invalid_inputs(self):
        for pair in [([],[]), ([1],[]), ([2],[0]), ([0],[-1])]:
            with self.assertRaises(ValueError):
                classification_metrics(*pair)


if __name__ == '__main__':
    unittest.main()
