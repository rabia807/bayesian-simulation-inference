import unittest

import numpy as np
import torch

from src.features import summarize
from src.model import PosteriorNet, gaussian_nll
from src.simulation import (
    LOG_SIGMA_HIGH,
    LOG_SIGMA_LOW,
    MU_HIGH,
    MU_LOW,
    make_training_data,
    sample_prior,
    simulate,
)


class BayesianSimulationTests(unittest.TestCase):
    def test_prior_sampling_is_reproducible_and_within_bounds(self):
        first = sample_prior(np.random.default_rng(21), 128)
        second = sample_prior(np.random.default_rng(21), 128)

        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (128, 2))
        self.assertEqual(first.dtype, np.float32)
        self.assertTrue(np.all(first[:, 0] >= MU_LOW))
        self.assertTrue(np.all(first[:, 0] <= MU_HIGH))
        self.assertTrue(np.all(first[:, 1] >= LOG_SIGMA_LOW))
        self.assertTrue(np.all(first[:, 1] <= LOG_SIGMA_HIGH))

    def test_simulation_returns_requested_observation_count(self):
        theta = np.array([0.5, np.log(0.8)], dtype=np.float32)
        first = simulate(theta, 64, np.random.default_rng(4))
        second = simulate(theta, 64, np.random.default_rng(4))

        self.assertEqual(first.shape, (64,))
        np.testing.assert_array_equal(first, second)

    def test_training_data_are_reproducible_and_have_expected_shapes(self):
        observations_a, theta_a = make_training_data(40, 20, seed=12)
        observations_b, theta_b = make_training_data(40, 20, seed=12)

        self.assertEqual(observations_a.shape, (40, 20))
        self.assertEqual(theta_a.shape, (40, 2))
        np.testing.assert_array_equal(observations_a, observations_b)
        np.testing.assert_array_equal(theta_a, theta_b)

    def test_summary_features_support_single_and_batched_data(self):
        observations = np.arange(60, dtype=float).reshape(3, 20)
        batch_features = summarize(observations)
        single_features = summarize(observations[0])

        self.assertEqual(batch_features.shape, (3, 5))
        self.assertEqual(single_features.shape, (5,))
        self.assertTrue(np.isfinite(batch_features).all())
        np.testing.assert_allclose(batch_features[0], single_features)

    def test_posterior_network_output_shapes_and_bounded_scale(self):
        model = PosteriorNet(input_dim=5, hidden_dim=16)
        inputs = torch.zeros((4, 5), dtype=torch.float32)
        means, log_stds = model(inputs)

        self.assertEqual(tuple(means.shape), (4, 2))
        self.assertEqual(tuple(log_stds.shape), (4, 2))
        self.assertTrue(torch.all(log_stds >= -4.0).item())
        self.assertTrue(torch.all(log_stds <= 1.5).item())

    def test_gaussian_negative_log_likelihood_is_finite_and_differentiable(self):
        predicted_mean = torch.zeros((8, 2), requires_grad=True)
        predicted_log_std = torch.zeros((8, 2), requires_grad=True)
        target = torch.ones((8, 2))

        loss = gaussian_nll(predicted_mean, predicted_log_std, target)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(predicted_mean.grad)
        self.assertIsNotNone(predicted_log_std.grad)


if __name__ == "__main__":
    unittest.main()
