# Reproducibility & Software Artifact Documentation

**Manuscript Title**: Permutation-Equivariant Decentralized Tree Search and the Limits of Exchangeable Resource Arbitration in Multi-Agent Path Finding  
**Author**: WonChan Cho (Department of Mathematics, Sungkyunkwan University)  
**Target Journal**: *Autonomous Agents and Multi-Agent Systems* (JAAMAS)  

---

## 1. Experimental Overview

This repository contains the complete, frozen source code, execution manifests, and validation test suites for the 24,200 audited method executions presented in the manuscript:
- **Total Valid Executions**: 24,200
- **Unique Physical Problem Instances**: 1,100
- **Core Algorithms**:
  - `PE-PUCT`: Finite-budget Permutation-Equivariant PUCT search
  - `ELRP`: Exchangeable Local Resource Reservation Protocol with active `PREPARE` finite-state machine
- **Baseline Implementations**:
  - `Canonical PIBT`: Verified reimplementation based on Okumura et al. (2019, 2022)
  - `MATS-style MCTS`: Heuristic decentralized MCTS comparator ($B=8$ matched, $B=32$ high-budget) based on Skrynnik et al. (2024)

---

## 2. Platform Environment & Provenance

Execution-host metadata were not uniformly preserved in legacy execution logs. The dedicated reproducibility verification platform used for final validation is:
- **OS**: Windows 11 (build 10.0.26200)
- **CPU**: AMD64 Family 25 Model 68 Stepping 1 (8 Physical Cores / 16 Logical Threads)
- **Memory**: 15.19 GB available system memory
- **Runtime**: Python 3.13.9 with NumPy 2.3.5

---

## 3. Immutable Data Registries

All valid runs are cataloged in:
1. `FINAL_VALID_REAL_RUN_REGISTRY.csv` (24,200 method-instance execution rows)
2. `audit/FINAL_MANUSCRIPT_CLAIM_LEDGER.csv` (Authoritative claim-to-data mapping)
3. `FINAL_HORIZON_FEASIBILITY_AUDIT.csv` (Static shortest-path feasibility audit across 1,100 physical instances)
4. `INVALIDATED_RUNS_LEDGER.csv` (Quarantined 1,100 preliminary LaCAM reference runs)

---

## 4. Verification Test Suites

To execute the mathematical property and regression test suites:
```bash
pytest
```
All tests verify group actions, node bijection, token uniqueness, and FSM transition safety.
