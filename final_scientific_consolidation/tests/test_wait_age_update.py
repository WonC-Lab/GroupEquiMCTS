"""Tests that distinguish priority overtaking from the missing request-age protocol."""

import pytest

from esp_dts.arbitration import ExchangeableArbitrator
from esp_dts.environment import GridState, WAIT


@pytest.mark.xfail(
    strict=True,
    reason="Phase 5 protocol missing: voluntary WAIT with an outstanding request is not aged",
)
def test_outstanding_request_ages_during_voluntary_wait():
    state = GridState(
        height=3,
        width=5,
        obstacles=frozenset(),
        positions=((1, 0), (1, 4)),
        goals=((1, 4), (1, 0)),
        coordination_tokens=(0.2, 0.8),
    )
    result = ExchangeableArbitrator(lambda_age=0.5).arbitrate(
        state, (WAIT, WAIT), waiting_ages=(0, 0)
    )
    assert result.next_waiting_ages == (1, 1)

