import unittest
from moe_mini import Mixture, demo, routing


class MixtureTests(unittest.TestCase):
    def test_top_k_and_ties(self):
        chosen, gates = routing([10, -3, 10], 2)
        self.assertEqual(chosen, [0, 2])
        self.assertEqual(gates, [0.5, 0.5])
        with self.assertRaises(ValueError):
            routing([0], 2)

    def test_prediction_shape_and_selection(self):
        model = Mixture(2)
        outputs = model.predict([[0, 0], [1, 2]])
        self.assertEqual(len(outputs), 2)
        _, indices, gates, values, dense = model.forward([1, 2])
        self.assertEqual((len(set(indices)), len(values), len(dense)), (2, 2, 3))
        self.assertAlmostEqual(sum(gates), 1)

    def test_training_reduces_error(self):
        history = demo()
        self.assertLess(history[-1]["mse"], history[0]["mse"] * 0.5)
        self.assertEqual(sum(history[-1]["expert_selections"]), 122)
