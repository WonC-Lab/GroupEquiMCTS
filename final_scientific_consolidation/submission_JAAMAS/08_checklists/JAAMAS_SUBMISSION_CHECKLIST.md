# JAAMAS Final Submission Checklist

**Target Journal**: *Autonomous Agents and Multi-Agent Systems* (JAAMAS) — Springer Nature  
**Article Type**: Regular Paper  
**Author**: WonChan Cho (Department of Mathematics, Sungkyunkwan University)  
**Date**: September 8, 2026  

---

## 1. Compliance Verification Matrix

| Checklist Item | Requirement | Prepared Status | Verification Notes |
| :--- | :--- | :---: | :--- |
| **Scientific Content Freeze** | 0 new science, 0 new runs, algorithms/theorems frozen | **PASS** | 24,200 valid runs across 1,100 instances cataloged. |
| **Abstract Length & Style** | 150 to 250 words, defined abbreviations only | **PASS** | Programmatically verified at **206 clean words**. Free of undefined shorthand (`PIBT`, `MCTS`, `CI`, `pp`, `N_physical`, `M`). |
| **Keywords** | 4 to 6 relevant keywords | **PASS** | Exactly 6 keywords prepared in manuscript and metadata. |
| **JAAMAS Information Sheet** | Separate 1–2 page PDF answering 4 mandatory questions | **PASS** | Formatted as standalone 2-page document (`03_information_sheet/`). |
| **Cover Letter** | 1-page formal editorial letter | **PASS** | Addressed to JAAMAS Editors-in-Chief (`04_cover_letter/`). |
| **Title Page** | Standalone author & affiliation details | **PASS** | Formatted with single author, affiliations, corresponding details (`02_title_page/`). |
| **AI / LLM Disclosure** | Author-locked exact wording | **PASS** | Exact match: *"Generative AI tools were used for software and editorial assistance. All scientific content, code, results, and conclusions were independently verified by the author."* Zero model names. |
| **Declarations Section** | Funding, Competing Interests, AI Disclosure, Data Availability | **PASS** | Included in both `final_manuscript.tex` and standalone metadata (`06_submission_metadata/`). |
| **Figures & Captions** | Clean typography, no stale LaCAM, 1,500 scaling runs | **PASS** | All 4 figures generated in 300 DPI (`05_figures/`). |
| **Bibliography** | Verified `.bib` entries without missing citations | **PASS** | 19 citations fully resolved with 0 undefined citations. |

---

## 2. Submission Directory Structure

```text
submission_JAAMAS/
├── 01_manuscript/
│   ├── final_manuscript.pdf
│   ├── final_manuscript.tex
│   ├── bibliography.bib
│   ├── fig1_architecture.png
│   ├── fig2_elrp_fsm.png
│   ├── fig3_factorial_replan.png
│   └── fig4_scaling_frontier.png
├── 02_title_page/
│   ├── title_page.pdf
│   └── title_page.tex
├── 03_information_sheet/
│   ├── JAAMAS_INFORMATION_SHEET.pdf
│   └── JAAMAS_INFORMATION_SHEET.tex
├── 04_cover_letter/
│   ├── JAAMAS_COVER_LETTER.pdf
│   └── JAAMAS_COVER_LETTER.tex
├── 05_figures/
│   ├── fig1_architecture.png
│   ├── fig2_elrp_fsm.png
│   ├── fig3_factorial_replan.png
│   └── fig4_scaling_frontier.png
├── 06_submission_metadata/
│   ├── keywords.txt
│   ├── declarations.txt
│   ├── author_contribution.txt
│   └── ai_disclosure.txt
├── 07_reproducibility/
│   └── README.md
└── 08_checklists/
    └── JAAMAS_SUBMISSION_CHECKLIST.md
```

---

## 3. Human-Input Action Items (For Springer Editorial Manager)

The following items should be supplied directly by the author during online submission:
1. **Author ORCID ID** (if author chooses to link ORCID account in Editorial Manager).
2. **Author Phone Number** (for Editorial Manager user profile).
3. **Suggested Reviewers / Opposed Reviewers** (optional, recommended 3–4 experts in MAPF / Multi-Agent Systems).
4. **Publishing Model Choice**: Select **Subscription (Traditional Publishing - No APC)** or **Open Choice (Optional Open Access)** upon acceptance.
