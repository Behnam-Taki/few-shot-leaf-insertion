# Scope of verification

Printed quantities, interval endpoints and split counts are counted individually. Their count is a measure of audit coverage. It has no interpretation as a sample size.

## Core audit

The input to verify.py is results/HTC_Final_Results.zip. Stage A replays arXiv and NHTSA. Stage B covers OSHA and CAP. The core audit verifies 9,660 stored prediction vectors, 1,200 reference rows and 1,555,400 paired group decisions. The latter includes multiple uses of the same documents. Some metrics such as conditional accuracy H come from stored per-draw summaries.

| Table | Count | Source and check |
|---|---:|---|
| 2 | 28 | Rebuild classes and roles from the corpus metadata and the locked split procedure. Check document, parent and leaf counts, receiving parents, and distinct new leaves. |
| 3 | 40 | Recompute ten contrasts, two interval endpoints per contrast and ten split counts from the one-shot prediction arrays. Use 2,000 Poisson resamples, seed 26122026, and shared document weights. The first test intervals are post hoc. The second test uses the smaller of the percentile and basic lower limits for its gate. |
| 4 | 112 | Recompute one-shot new, base and balanced macro-F1, new accuracy and both transition rates. Average the stored conditional accuracy H, which requires within-parent scores. |
| 5 | 72 | Recompute correct destinations, sibling and other-branch errors, and the reached fraction from predictions. |
| 6 | 60 | Repair only reachable cases and retain prototype destinations for outsiders. For the ceiling, concentrate outside false positives on the least costly child in each group. Compute both shares from unrounded means. |
| 7 | 64 | Compute parent-direction contrasts and positive split counts. Stored metrics supply controls without a prediction array. |
| 8 | 40 | Check Prototype, Full prior, TEEN at 0.5 and TEEN with selected weight. Some rows use stored per-draw metrics. DFSL and CEC are outside the check. |
| S43 | 64 | Aggregate one-shot new macro-F1 by encoder and host. |
| S44 | 168 | Repeat the Table 4 check at five shots and, for stage B, ten shots. |

## Extended audit

The full script checks the 1,738 checksums in the seven-study archive, plus the code manifests for studies 1, 6, 7 and S7. The seventh kit matches the original two-stage package, including all 28 locked files. The two reference protocol files in the original results ZIP reside in the seventh kit. The code for S7 has a separate lock with prefix 6fe6179f.

| Table | Extra entries | Verification |
|---|---:|---|
| 8 | 12 | DFSL and CEC, two corpora. Check the mean one-shot new F1, the change from reranking and the count of positive splits. |
| S24 | 36 | Six encoder conditions by two corpora and three metrics. |
| S25 | 30 | Five controls by two corpora and three statistics. Verify each paired difference and both limits of its descriptive t interval over five overlapping splits. |

For DFSL and CEC, 1,680 calibrated one-shot per-draw score records cover two methods, two corpora, two encoders, five splits, three seeds, seven draws and two ranking conditions. The original follow-up script also checks the calibrated hard predictions for seed 0. The release only contains summary scores for seeds 1 and 2.

For S7 the 160 saved states comprise 150 trained states and ten frozen controls. Each state covers two hosts and seven draws, for 2,240 scored rows. Trained variants use 128 steps of 12 documents and seeds 1414, 2718 and 5772. The frozen baseline was evaluated once per split and host. This is separate from the smaller branch study in S6. The procedure checks the 15 distributed entries of the 17-entry S7 lock. The two excluded inputs are identified in [locks.json](../verification/reference/locks.json).

## Table generation

The first-test primary contrast compares ranking-only with full prior. The generic H1 field of the later Stage A bootstrap export refers to the exchanged-parent comparison. We recompute the first-test contrast directly from the saved predictions. Intervals for the first test were calculated post hoc and did not determine its decision.

The archived post-hoc script rounded the NHTSA lower endpoint for ranking-only versus prototype to 0.175, which its table exporter displayed as 0.17. The full command passes the unrounded endpoint of approximately 0.175192 into the exporter. It yields 0.18. Protocols, models, historical files and decisions remain unchanged. The full audit regenerates the follow-up table before combining its results with the second study for Table 8.

The 22 TeX inputs checked against the article are listed in [table_inputs.json](../verification/reference/table_inputs.json). Supplementary figures are retained as five original image files. The audit does not independently regenerate every older study, every point of these graphics, the trained models or a record of when the data were first seen.
