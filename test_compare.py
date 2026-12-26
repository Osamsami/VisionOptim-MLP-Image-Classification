import unittest
import numpy as np
from src.mlp import MLP, calculate_loss
from compare import partitions, fit


class Optimizers(unittest.TestCase):
    def test_sgd_against_finite_difference(self):
        model = MLP(2, 3, 2, seed=9)
        x, y = np.array([[1., 2.], [3., 1.]]), np.array([1, 0])
        for key, weights in model._params().items():
            expected = np.empty_like(weights)
            for pos in np.ndindex(weights.shape):
                base = weights[pos]
                weights[pos] = base + 1e-6
                high = calculate_loss(model, x, y)
                weights[pos] = base - 1e-6
                low = calculate_loss(model, x, y)
                weights[pos] = base
                expected[pos] = (high-low)/2e-6
            copy = MLP(2, 3, 2, seed=9)
            copy.forward(x)
            copy.backward(x, y, .1, optimizer="sgd")
            np.testing.assert_allclose(weights - getattr(copy, key), .1*expected, atol=1e-8)
            self.assertEqual(copy._t, 0)

    def test_adam_two_steps(self):
        model = MLP(2, 3, 2, seed=5)
        x, y = np.ones((1, 2)), np.array([0])
        m = v = 0.
        for t in (1, 2):
            old = model.b2.copy()
            grad = model.forward(x) - [[1., 0.]]
            m, v = .9*m+.1*grad, .999*v+.001*grad**2
            model.backward(x, y, .001, optimizer="adam")
            expected = old-.001*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
            np.testing.assert_allclose(model.b2, expected, atol=1e-12)
            self.assertEqual(model._t, t)

    def test_partitions_and_repeat(self):
        tr, va, te = partitions()
        self.assertEqual([len(a[0]) for a in (tr, va, te)], [1077, 360, 360])
        args = (tr, va, 7, "sgd", .1)
        np.testing.assert_allclose(fit(*args)[1], fit(*args)[1])

    def test_unknown_method(self):
        model = MLP(2, 2, 2)
        x = np.ones((1, 2))
        model.forward(x)
        with self.assertRaises(ValueError):
            model.backward(x, [0], .1, optimizer="unknown")
