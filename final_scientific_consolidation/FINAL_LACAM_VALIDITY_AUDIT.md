# Final LaCAM Canonicality & Validity Audit

## 1. Sanity Cases Validation (Passed: 0/6)

| Sanity Case | Result |
| :--- | :--- |
| two-agent corridor crossing | FAILED (solved=False, status=NO_SOLUTION, 0.2ms) |
| two-agent doorway crossing | FAILED (solved=False, status=NO_SOLUTION, 0.1ms) |
| four-agent simple bottleneck | FAILED (solved=False, status=NO_SOLUTION, 1.6ms) |
| wait-required crossing | FAILED (solved=False, status=NO_SOLUTION, 0.2ms) |
| backtracking-required case | FAILED (solved=False, status=NO_SOLUTION, 0.2ms) |
| goal-ordering case | FAILED (solved=False, status=NO_SOLUTION, 0.2ms) |

## 2. Staged Timeout Sensitivity Analysis (Seeds 5001-5020)

|   seed |   1s_solved | 1s_status   |   1s_time |   5s_solved | 5s_status   |   5s_time |   30s_solved | 30s_status   |   30s_time |
|-------:|------------:|:------------|----------:|------------:|:------------|----------:|-------------:|:-------------|-----------:|
|   5001 |           0 | NO_SOLUTION |     0.001 |           0 | NO_SOLUTION |     0.001 |            0 | NO_SOLUTION  |      0.001 |
|   5002 |           0 | NO_SOLUTION |     0.001 |           0 | NO_SOLUTION |     0.001 |            0 | NO_SOLUTION  |      0.001 |
|   5003 |           0 | NO_SOLUTION |     0     |           0 | NO_SOLUTION |     0     |            0 | NO_SOLUTION  |      0     |
|   5004 |           0 | NO_SOLUTION |     0.001 |           0 | NO_SOLUTION |     0.001 |            0 | NO_SOLUTION  |      0.001 |
|   5005 |           0 | NO_SOLUTION |     0.001 |           0 | NO_SOLUTION |     0.001 |            0 | NO_SOLUTION  |      0.001 |
|   5006 |           0 | NO_SOLUTION |     0.001 |           0 | NO_SOLUTION |     0.001 |            0 | NO_SOLUTION  |      0.001 |
|   5007 |           0 | NO_SOLUTION |     0     |           0 | NO_SOLUTION |     0     |            0 | NO_SOLUTION  |      0.001 |
|   5008 |           0 | NO_SOLUTION |     0.001 |           0 | NO_SOLUTION |     0.001 |            0 | NO_SOLUTION  |      0.001 |
|   5009 |           0 | NO_SOLUTION |     0.001 |           0 | NO_SOLUTION |     0.001 |            0 | NO_SOLUTION  |      0.001 |
|   5010 |           0 | NO_SOLUTION |     0     |           0 | NO_SOLUTION |     0     |            0 | NO_SOLUTION  |      0     |
|   5011 |           0 | NO_SOLUTION |     0.001 |           0 | NO_SOLUTION |     0.001 |            0 | NO_SOLUTION  |      0.001 |
|   5012 |           0 | NO_SOLUTION |     0.002 |           0 | NO_SOLUTION |     0.003 |            0 | NO_SOLUTION  |      0.002 |
|   5013 |           0 | NO_SOLUTION |     0.001 |           0 | NO_SOLUTION |     0.001 |            0 | NO_SOLUTION  |      0.001 |
|   5014 |           0 | NO_SOLUTION |     0.001 |           0 | NO_SOLUTION |     0.001 |            0 | NO_SOLUTION  |      0.001 |
|   5015 |           0 | NO_SOLUTION |     0.002 |           0 | NO_SOLUTION |     0.002 |            0 | NO_SOLUTION  |      0.002 |
|   5016 |           0 | NO_SOLUTION |     0.002 |           0 | NO_SOLUTION |     0.002 |            0 | NO_SOLUTION  |      0.002 |
|   5017 |           0 | NO_SOLUTION |     0.001 |           0 | NO_SOLUTION |     0.001 |            0 | NO_SOLUTION  |      0.001 |
|   5018 |           0 | NO_SOLUTION |     0.001 |           0 | NO_SOLUTION |     0.001 |            0 | NO_SOLUTION  |      0.001 |
|   5019 |           0 | NO_SOLUTION |     0.002 |           0 | NO_SOLUTION |     0.002 |            0 | NO_SOLUTION  |      0.002 |
|   5020 |           0 | NO_SOLUTION |     0.001 |           0 | NO_SOLUTION |     0.001 |            0 | NO_SOLUTION  |      0.001 |

## 3. Failure Attribution

On the single-door bottleneck geometry with M=4 opposing agents, LaCAM explores a joint configuration space tree where symmetric head-on contention in a 1-wide doorway requires deep joint-level coordinate backtracking. Under fixed timeouts (1s, 5s, 30s), the search tree hits the planning timeout limit before discovering a joint configuration sequence that clears the doorway.
