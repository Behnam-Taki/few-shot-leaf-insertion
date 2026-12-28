# Few-shot leaf insertion

**Where Should Parent Information Enter Few-Shot Leaf Insertion? Separating Routing from Ranking in Hierarchical Text Classification**

Behnam Taki and Morteza Analoui · Iran University of Science and Technology

A classifier receives a few labelled examples for a new leaf under a known parent. The parent of a query is hidden. Routing selects a base leaf or a group of new siblings. Ranking chooses a leaf inside the selected group.

## Findings

With parent-informed ranking fixed, using the prior for routing reduced one-shot new-leaf macro-F1 by 7.73 points on arXiv, 7.62 on NHTSA, 5.07 on OSHA and 6.84 on CAP in trained linear classifiers. This contrast was prespecified for the first two corpora and diagnostic for the latter two. Class-mean hosts gave mixed results.

In the second test, the correct parent beat an exchanged parent by the H1 criteria. Against prototypes on CAP, the mean advantage was 0.22 points and only three of five splits improved. H2 missed the required four. The joint claim remains unconfirmed, and H3 is descriptive. The simulated-insertion study in Section S7 did not meet its continuation rule.

## Reproduce the checks

Use a fresh Python 3.12 environment. Leave the archives in results and evidence compressed. Run these commands from the repository root. Dependency installation may require internet access. The audit then runs offline on CPU without training a model.

```sh
python -m pip install -r requirements.txt
python -B reproduce.py
```

The full command verifies the evidence archive, replays both tests, checks the exploratory models and S7, verifies 726 individual values and counts and compares 22 regenerated LaTeX table inputs with the manuscript. It builds the three main figures. It also recounts a separate held-out study at six shot counts.

| Inspect | File or folder |
|---|---|
| All checked entries | `build/audit_full.csv` |
| Reference without running code | [audit_full.csv](verification/reference/audit_full.csv) |
| Main figures and tables | `build/replay/figures/` and `build/replay/tables/` |
| S7 scores and decision | `build/replay/S7/` |
| Original protocols and code from all seven study folders | `build/replay/hierarchical-leaf-insertion/` |
| Logs | `build/replay/logs/` |
| Crosswalk | [Results map](docs/RESULTS_MAP.md) and [table index](docs/table_index.csv) |
| Verification limits | [Coverage](docs/COVERAGE.md) and [data sources](docs/DATA.md) |

The smaller command `python -B verify.py` checks 648 entries. The full command adds 12 entries for DFSL and CEC plus 66 entries for S24 and S25. The full audit takes precedence over the historical formatting script in the evidence archive. It avoids an intermediate rounding of one Table 3 interval.

## What is included

The [locked](locked) folder contains the two-stage code, plan and CAP amendment. The [notebook](notebooks) contains the same code payload. The final manifest begins with `6b2e12d5`. A checksum identifies content and cannot establish when a result was first viewed.

The [evidence](evidence) folder contains the seven-study archive as supplied and a separate archive of table fragments and supplementary graphics. The two test stages also appear in [results](results) for compatibility with the smaller audit. Both copies are checked against one another.

The release replays stored results. S7 omits two inputs needed for retraining. For DFSL and CEC, hard predictions for seed 0 and per-draw scores for all three seeds are available. The supplementary graphics are provided as rendered assets. Review the stated limitations before interpreting or redistributing this material.

## Citation and reuse

See [CITATION.cff](CITATION.cff). The supplied [MIT license](LICENSE) covers project code. Corpus and model terms remain separate. Public identifiers and document digests can be linkable.
