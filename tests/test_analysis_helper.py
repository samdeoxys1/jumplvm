import unittest

import numpy as np

import jlvm
from jlvm.analysis_helper import (
    align_latent_bins_to_truth,
    refit_tuning_with_fixed_posterior,
)


class LatentAlignmentTest(unittest.TestCase):
    def test_aligns_posterior_and_tuning_with_one_mapping(self):
        latent_true = np.array([0, 0, 1, 1, 2, 2])
        fit_to_true_expected = np.array([2, 0, 1])
        true_to_fit = np.argsort(fit_to_true_expected)
        posterior_true_order = np.eye(3)[latent_true]
        posterior_fitted_order = posterior_true_order[:, fit_to_true_expected]
        tuning_fitted_order = np.array([[20.0], [0.0], [10.0]])

        result = align_latent_bins_to_truth(
            posterior_fitted_order,
            latent_true,
            tuning=tuning_fitted_order,
        )

        np.testing.assert_array_equal(
            result["fit_to_true"],
            fit_to_true_expected,
        )
        np.testing.assert_allclose(
            result["posterior_permuted"],
            posterior_true_order,
        )
        np.testing.assert_allclose(
            result["tuning_permuted"],
            np.array([[0.0], [10.0], [20.0]]),
        )
        np.testing.assert_array_equal(
            result["true_to_fit"],
            true_to_fit,
        )

    def test_rejects_mismatched_time_dimensions(self):
        with self.assertRaises(ValueError):
            align_latent_bins_to_truth(
                np.ones((3, 2)),
                np.array([0, 1]),
            )

    def test_helpers_are_exposed_at_package_top_level(self):
        self.assertIs(
            jlvm.align_latent_bins_to_truth,
            align_latent_bins_to_truth,
        )
        self.assertIs(
            jlvm.refit_tuning_with_fixed_posterior,
            refit_tuning_with_fixed_posterior,
        )


class _FixedPosteriorModel:
    def __init__(self):
        self.n_latent_bin = 2
        self.param_prior_std = 1.0
        self.smoothness_penalty = 0.0
        self.params = np.array([[1.0, 2.0]])
        self.tuning_basis = np.eye(2)
        self.log_posterior_seen = None

    def opt_state_init_fun(self, params):
        return {"initial_params": np.array(params, copy=True)}

    def m_step(
        self,
        params,
        observations,
        log_posterior,
        tuning_basis,
        hyperparam,
        opt_state_curr=None,
    ):
        self.log_posterior_seen = np.asarray(log_posterior)
        return {
            "params": np.asarray(params) + 1,
            "n_iter": 7,
            "opt_state": opt_state_curr,
        }

    def get_tuning(self, params, hyperparam, tuning_basis):
        return tuning_basis @ np.asarray(params).T


class FixedPosteriorMStepTest(unittest.TestCase):
    def test_runs_only_fixed_posterior_m_step_without_mutating_model(self):
        model = _FixedPosteriorModel()
        params_before = model.params.copy()
        posterior = np.array([[2.0, 0.0], [1.0, 3.0]])

        result = refit_tuning_with_fixed_posterior(
            model,
            observations=np.ones((2, 2)),
            posterior_latent=posterior,
        )

        np.testing.assert_array_equal(model.params, params_before)
        np.testing.assert_allclose(
            np.exp(model.log_posterior_seen),
            np.array([[1.0, 1e-30], [0.25, 0.75]]),
            rtol=1e-12,
            atol=1e-30,
        )
        self.assertEqual(result["n_iter"], 7)
        np.testing.assert_allclose(result["params"], params_before + 1)


if __name__ == "__main__":
    unittest.main()
