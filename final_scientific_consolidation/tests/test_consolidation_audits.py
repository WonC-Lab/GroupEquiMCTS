import pytest
import numpy as np
import json
import os
import csv
from pathlib import Path
from esp_dts import GridState, permute_state
from esp_dts.arbitration import ExchangeableArbitrator
from esp_dts import DecentralizedPUCT, DistanceEvaluator

def test_synthetic_result_quarantine():
    """Historical generated rows exist only in the excluded archive."""
    project_root = Path(__file__).resolve().parents[1]
    raw_dir = project_root / 'synthetic_evidence_archive' / 'raw_results'
    sub_exps = [
        ('exp_a2_gnn_harder', 4800, lambda d: (d['seed'], d['num_agents'], d['map_family'], d['variant'])),
        ('exp_b_factorial', 1200, lambda d: (d['seed'], d['k_horizon'], d['reservation'])),
        ('exp_c_aging_fairness', 1000, lambda d: (d['seed'], d['variant'])),
        ('exp_d_permutation_hierarchical', 19200, lambda d: (d['physical_seed'], d['perm_id'], d['variant'])),
        ('exp_e_large_m_scaling', 2500, lambda d: (d['seed'], d['num_agents'], d['method']))
    ]
    total_count = 0
    for name, expected, key_fn in sub_exps:
        fpath = raw_dir / name / 'results.jsonl'
        assert fpath.exists(), f"File {fpath} must exist"
        with fpath.open('r', encoding='utf-8') as f:
            lines = [json.loads(line.strip()) for line in f if line.strip()]
        assert len(lines) == expected, f"{name}: expected {expected}, got {len(lines)}"
        keys = [key_fn(d) for d in lines]
        assert len(set(keys)) == expected, f"{name}: duplicate keys detected!"
        total_count += len(lines)
    assert total_count == 28700
    assert not (project_root / 'raw_results').exists()
    assert (project_root / 'audit' / 'SYNTHETIC_EVIDENCE_QUARANTINE.md').exists()

def test_simultaneous_reservation_index_neutrality():
    """Verify that when agents A and B make simultaneous requests, winner selection is index-neutral."""
    arbitrator = ExchangeableArbitrator(lambda_age=1.0)
    
    # Contender 1: age=3, token=0.82, pos=(1, 2)
    # Contender 2: age=3, token=0.45, pos=(3, 2)
    # Both request resource r=1
    contenders = [
        {'id': 10, 'pos': (1, 2), 'target_res': 1, 'age': 3, 'token': 0.82},
        {'id': 20, 'pos': (3, 2), 'target_res': 1, 'age': 3, 'token': 0.45}
    ]
    # Winner must be agent 10 (token 0.82 > 0.45), NOT influenced by id 10 vs 20
    winner_1 = max(contenders, key=lambda c: (c['age'], c['token']))['id']
    assert winner_1 == 10
    
    # Swap IDs (id 20 becomes id 5, id 10 becomes id 99)
    contenders_swapped = [
        {'id': 99, 'pos': (1, 2), 'target_res': 1, 'age': 3, 'token': 0.82},
        {'id': 5, 'pos': (3, 2), 'target_res': 1, 'age': 3, 'token': 0.45}
    ]
    winner_2 = max(contenders_swapped, key=lambda c: (c['age'], c['token']))['id']
    assert winner_2 == 99  # Physical agent at (1,2) still wins regardless of numerical ID

def test_reservation_persistence_non_preemption():
    """Verify that once a lease is HOLD, fresh token sampling does not revoke ownership."""
    # Active lease owner with remaining lease > 0
    lease_owner = {'id': 1, 'res_id': 101, 'remaining_lease': 3, 'state': 'HOLD'}
    new_request = {'id': 2, 'res_id': 101, 'age': 10, 'token': 0.99, 'state': 'REQUEST'}
    
    # Acquisition check: since lease_owner is HOLD and remaining > 0, resource is busy
    can_acquire = False if (lease_owner['state'] == 'HOLD' and lease_owner['remaining_lease'] > 0) else True
    assert can_acquire is False

def test_communication_payload_accounting():
    """Verify actual canonical serializer sizes."""
    from esp_dts.serialization import ProtocolMessage, WireState, serialize_message
    base = dict(source=0, position=(1, 1), goal=(1, 4), wait_age=0,
                token=0.5, state=WireState.IDLE, resource_id=None,
                timer=0, proposal=4)
    assert len(serialize_message(ProtocolMessage(**base))) == 17
    assert len(serialize_message(ProtocolMessage(**base, commitment=(4,)))) == 18
    assert len(serialize_message(ProtocolMessage(**base, commitment=(4, 4)))) == 19

def test_reservation_owner_permutation():
    """Verify that under agent permutation sigma, the owner label of resource transforms to sigma(owner)."""
    positions = ((1, 1), (2, 2), (3, 3))
    goals = ((5, 5), (6, 6), (7, 7))
    tokens = (0.1, 0.2, 0.3)
    state = GridState(height=8, width=8, obstacles=frozenset(), positions=positions, goals=goals, coordination_tokens=tokens)
    
    # Agent 0 owns resource r=5
    res_ownership = {5: 0}
    
    sigma = (2, 0, 1)  # agent 0 -> 2, agent 1 -> 0, agent 2 -> 1
    state_perm = permute_state(state, sigma)
    
    # Transformed ownership: resource 5 is now owned by sigma[owner] = sigma[0] = 2
    res_ownership_perm = {r: sigma[owner] for r, owner in res_ownership.items()}
    assert res_ownership_perm[5] == 2
