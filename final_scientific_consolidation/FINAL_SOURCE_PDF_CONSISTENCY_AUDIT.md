# Final Source-to-PDF Consistency Audit

**Manuscript Title**: Permutation-Equivariant Decentralized Tree Search and the Limits of Exchangeable Resource Arbitration in Multi-Agent Path Finding  
**Date**: September 8, 2026  
**Auditor**: Lead Scientific QA Gatekeeper (Google DeepMind Antigravity)  
**Status**: APPROVED — ZERO NEW SCIENCE / 100% AUDIT RECONCILED  

---

## 1. Executive Summary & Verification Scope

This document records the formal source-to-PDF consistency audit for the submission-ready manuscript. All stale textual and visual artifacts identified during the final audit cycle have been systematically reconciled against the immutable scientific record:
- **Total Valid Real Method Executions**: Exactly **24,200**
- **Total Unique Physical Instances**: Exactly **1,100**
- **Quarantined / Invalidated Runs**: Exactly **1,100** (LaCAM preliminary runs cataloged in `INVALIDATED_RUNS_LEDGER.csv`)
- **Scientific Codebase**: 100% Frozen (`src/esp_dts/`)
- **Scientific Impact of Pass**: **ZERO NEW SCIENCE** (No experiments run, no algorithms changed, no theorems modified, no valid data altered).

---

## 2. Detailed Itemized Consistency Matrix

| Item # | Issue Category | Original Location | Original Wording / Visual State | Final Corrected State | Scientific Effect Changed? | Validated in Source? | Validated in Target/Render? |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **P0-1** | Figure 4 Stale LaCAM Data & Count | `figures/fig4_scaling_frontier.png` | 4 curves including unvalidated LaCAM; title indicated "2,000 Runs Total". | Regenerated from valid registry only: 3 curves (ESP-DTS, PIBT, MATS-style MCTS), title "1,500 Valid Runs Total" ($N_{\text{physical}}=500$). | **NO** | YES (`scripts/generate_all_figures.py`) | YES |
| **P0-2** | Figure 4 Causal Failure Annotation | `figures/fig4_scaling_frontier.png` | Outdated label centered on "Target-blocking & Staging Saturation". | Restrained annotation aligned with horizon audit: "$M \ge 32$: Finite-horizon infeasibility + dense coordination failures". | **NO** | YES | YES |
| **P0-3** | Abstract Causal Wording | `manuscript/main.tex` (Line 41) | "...causally identifying static spatial over-reservation overhead in unconstrained topologies." | "...identifying a strong reservation-induced over-coordination effect in this regime." (Reservation ON vs. OFF matched treatment). | **NO** | YES | YES |
| **P0-4** | Section 1.3 Contribution Causal Wording | `manuscript/main.tex` (Line 71) | "...causally identifying static spatial over-reservation overhead in unconstrained topologies." | "Matched Reservation ON/OFF diagnostics show that disabling the implemented reservation mechanism recovers 46.0 percentage points of success... with lease-timeout failures disappearing. The failure traces implicate static-resource-triggered over-coordination as the dominant observed mechanism." | **NO** | YES | YES |
| **P0-5** | Section 8.1 Discussion Causal Wording | `manuscript/main.tex` (Line 879) | "...static spatial extraction causes over-reservation, where disabling reservation recovers +46.0 pp success..." | "...disabling reservation recovered 46.0 pp of success (30.0% to 76.0%) and eliminated lease-timeout failures (from 62 to 0), indicating that reservation-induced over-coordination is the dominant observed failure mechanism in this regime." | **NO** | YES | YES |
| **P0-6** | Appendix G (Scaling Details) Causal Interpretation | `manuscript/main.tex` (Line 1122) | "...demonstrating that the open-grid performance deficit is predominantly driven by static spatial over-reservation..." | "...demonstrates a strong reservation-treatment effect where the simultaneous disappearance of lease timeouts supports static-resource-triggered over-coordination as the dominant observed mechanism, leaving a 6.0--7.0 pp residual gap to the best external comparator (76.0% vs. 82.0\%--83.0%)." | **NO** | YES | YES |
| **P0-7** | Section 3.2 Information Structure Description | `manuscript/main.tex` (Lines 112, 124) | "The operational information structure is strictly decentralized:" | "Execution is coordinator-free and policies are computed independently by each agent. Dynamic teammate information is radius-restricted by $R_{\text{obs}}$ and $R_{\text{comm}}$:" (Clarified that computation is decentralized while Phase-I $9\times 9$ has complete communication coverage). | **NO** | YES | YES |
| **P1-1** | Collision-at-Target Semantics Wording | `manuscript/main.tex` (Line 109) | "We enforce standard benchmark semantics: upon reaching its destination $g_i$, an agent remains stationary..." | "We adopt stay-at-goal collision semantics: after reaching its destination $g_i$, an agent remains stationary..." (Acknowledged as explicit modeling choice). | **NO** | YES | YES |
| **P1-2** | Conclusion Generalization Scope | `manuscript/main.tex` (Line 900) | "...spatial resource arbitration is beneficial strictly in the geometric chokepoint regimes it is designed to arbitrate." | "In the evaluated settings, spatial reservation was beneficial in the single-door bottleneck regime but detrimental in the matched open-grid regime. These results motivate topology-aware activation of resource arbitration rather than indiscriminate use across map geometries." | **NO** | YES | YES |
| **P0-8** | Appendix F Typesetting & Formatting | `manuscript/main.tex` (Line 1114) | Unescaped underscore in `mats_lp.py` causing LaTeX math-subscript concatenation across the entire following paragraph. | Fixed unescaped underscore to `\texttt{src/esp\_dts/baselines/mats\_lp.py}`, restoring normal text typesetting and spacing. | **NO** | YES | YES |
| **QA-1** | Run Count Reconciliation across All Tables | `manuscript/main.tex` (Tables 1--10) | Verified all run counts. | Table 1: 24,200 valid runs ($N_{\text{physical}}=1,100$). Supported baselines: 600 new runs + 200 reused. Main baselines: 1,200 runs. Scaling: 1,500 runs. All reconciled. | **NO** | YES | YES |
| **QA-2** | Complete LaCAM Quarantine Verification | Full Source & Figures | Verified zero quantitative LaCAM data. | All 1,100 LaCAM runs quarantined. Zero quantitative tables, zero curves, zero rankings survive. Only historical literature citations and formal omission rationale remain. | **NO** | YES | YES |
| **QA-3** | Hardware Environment Provenance | `manuscript/main.tex` (Line 1096, Sec 5.2) | Checked reproducibility platform statement. | Transparently notes that historical per-episode host metadata were not uniformly preserved, defining the Windows 11/AMD64/Python 3.13.9/NumPy 2.3.5 platform as the dedicated reproducibility verification testbed. | **NO** | YES | YES |
| **QA-4** | LaTeX Structural Integrity | `manuscript/main.tex` | Checked environments, braces, labels, bib. | 100% matched environments (122/122), 0 brace mismatch, 72 labels / 34 refs (0 missing), 19/19 citations resolved in `.bib`. | **NO** | YES | YES |

---

## 3. Final Scientific Invariance Statement

Every correction in this pass constitutes **editorial precision, visual QA, and typesetting repair**. 
- **NO** new simulations or benchmark runs were executed.
- **NO** algorithm parameters, seeds, or heuristics were altered.
- **NO** theorem, lemma, proposition, or proof assumption was modified.
- **NO** statistical value or confidence interval was tampered with.

The scientific record of **24,200 valid real method executions** across **1,100 unique physical instances** is permanent and complete.
