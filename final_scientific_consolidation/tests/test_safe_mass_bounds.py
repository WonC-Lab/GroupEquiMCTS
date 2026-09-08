"""Numerical checks of the reconstructed one-step KL event-mass theorem."""

import math
import random


def test_forward_kl_safe_event_bounds_for_random_finite_distributions():
    rng = random.Random(1401)
    safe = (0, 2, 4)
    for _ in range(100):
        raw_pi = [rng.random() + 0.01 for _ in range(5)]
        total = sum(raw_pi)
        pi = [value / total for value in raw_pi]
        raw_h = [rng.random() + 0.01 if action in safe else 0.0 for action in range(5)]
        h_total = sum(raw_h)
        h = [value / h_total for value in raw_h]
        epsilon = sum(
            h[action] * math.log(h[action] / pi[action])
            for action in safe
        )
        safe_mass = sum(pi[action] for action in safe)
        pinsker = max(0.0, 1.0 - math.sqrt(epsilon / 2.0))
        assert safe_mass + 1e-15 >= pinsker
        assert safe_mass + 1e-15 >= math.exp(-epsilon)

