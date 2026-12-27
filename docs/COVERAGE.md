# Verification coverage

The input is `results/HTC_Final_Results.zip`. Paths below beginning with A or B are inside that archive. Stage A is the replay of arXiv and NHTSA. Stage B contains OSHA and CAP. The snapshots in `verification/tables/` give the printed precision.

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

The numeric check covers 648 entries. It does not certify the remaining supplementary tables, every plotted value, the exploratory DFSL and CEC implementations, the separate simulated-insertion run, or the chronology of previous experiments. These require the separate study packages.

## Code and source map

1. `verify.py` compares the notebook payload, the lock, and the stored run, then imports `locked/confirm/roles.py` and `locked/checks_final.py` to check document roles and the 1,200 stage A pairings.
2. `verification/check_tables.py` reads `A/cells/` and `B/cells/`. Each NPZ contains the query indices, labels, parent map and saved hard predictions. JSON stores extra per-draw results. The script computes the two oracle scores and checks that the two paired routing rules preserve the intended groups. It reports matched entries and disagreements, failing on mismatches.
3. `A/tables/` and `B/tables/` contain the original run summaries. The historical internal H1 code in the generic A bootstrap export is the exchanged-parent contrast. The primary comparison for the **first test** in Table 3 is ranking-only versus full prior. It is reconstructed directly from the stored predictions.
4. The original source for building the corpora is in `locked/corpora_new.py` and `locked/confirm/prep.py`. For the encoder revisions see `locked/confirm/config.py`. For calibration and routing see `locked/cells.py`, `locked/common.py` and `locked/parts.py`.

Keep the locked files unchanged. Place new controls, editorial corrections, and figures outside that directory. The release should add a separate record of provenance for any further studies that are integrated.

