import unittest

import torch

from torchdeq import get_deq
from torchdeq.solver import anderson_solver


class AndersonTest(unittest.TestCase):
    def test_short_budgets(self):
        x = torch.zeros(2, 3)
        for steps in (0, 1, 2):
            calls = []

            def f(z):
                calls.append(z.clone())
                return 0.5 * z + 1

            result, states, info = anderson_solver(
                f, x, max_iter=steps, indexing=[1, 2][:steps], return_final=True
            )
            self.assertEqual(len(calls), steps)
            self.assertEqual(len(states), steps)
            self.assertTrue(torch.equal(result, x + [0, 1, 1.5][steps]))
            self.assertEqual(tuple(info["abs_trace"].shape), (2, steps + 1))
            self.assertTrue((info["nstep"] == steps).all())

    def test_best_initial_step_can_differ_between_examples(self):
        x = torch.zeros(2, 1)
        slopes = torch.tensor([[2.0], [0.5]])
        result, _, info = anderson_solver(lambda z: slopes * z + 1, x, max_iter=2)
        self.assertTrue(torch.equal(result, torch.tensor([[1.0], [1.5]])))
        self.assertEqual(info["nstep"].tolist(), [1, 2])

    def test_indexing_exposes_all_requested_training_states(self):
        layer = get_deq(core="indexing", f_solver="anderson", n_states=4, f_max_iter=4, f_tol=0.0)
        bias = torch.tensor(1.0, requires_grad=True)
        states, _ = layer(lambda z: z * 0.5 + bias, torch.zeros(2, 1))
        self.assertEqual(len(states), 4)
        self.assertTrue(all(z.requires_grad for z in states))

    def test_initial_fixed_point_terminates_after_one_call(self):
        x = torch.ones(2, 3)
        calls = []

        def f(z):
            calls.append(z)
            return z

        result, _, info = anderson_solver(f, x, max_iter=5)
        self.assertEqual(len(calls), 1)
        self.assertTrue(torch.equal(result, x))
        self.assertTrue((info["nstep"] == 1).all())
        self.assertTrue((info["abs_trace"][:, 1:] == 0).all())

    def test_initial_states_survive_history_reuse(self):
        x = torch.zeros(2, 3)
        for history in (1, 2, 6):
            result, states, info = anderson_solver(
                lambda z: 0.5 * z + 1, x, max_iter=5, m=history,
                indexing=[1, 2, 5], return_final=True
            )
            self.assertEqual(len(states), 3)
            self.assertTrue(torch.equal(states[0], x + 1))
            self.assertTrue(torch.equal(states[1], x + 1.5))
            self.assertTrue(torch.equal(states[2], result))
            self.assertEqual(tuple(info["rel_trace"].shape), (2, 6))


if __name__ == "__main__":
    unittest.main()
