# Article and archive crosswalk

Run the root reproduce.py first. Historical paths below refer to build/replay/hierarchical-leaf-insertion. The current article uses the generated files in build/replay/tables and build/replay/figures. For the Table 3 precision correction see [coverage](COVERAGE.md).

[table_index.csv](table_index.csv) identifies the source and status of each of the 52 tables. In [Display_sources.zip](../evidence/Display_sources.zip), tables/table_3.tex denotes main Table 3 and tables/table_S3.tex denotes supplementary Table S3. These are typesetting fragments dependent on the original LaTeX preamble. The supplementary graphics are preserved in the same file.

| Result in the paper | Code | Stored files |
|---|---|---|
| Table 1 (four rules) | Definitions in Section 3 | Display archive |
| Table 2 (corpora) | `prep.py`, `corpora_new.py`, `roles.py` in the kits of folders 1 and 7 | `results/admission.json`, `results/corpora/` |
| Table 3 (locked predictions) | first test: `1_confirmatory_test/kit/summarize.py`; second: `7_second_test/kit/summarize.py`; `paper/make_second_test_tables.py` | `7_second_test/results/{A,B}/tables/`, `posthoc/posthoc.json` |
| Tables 4, 6, 7, S43, S44 | `7_second_test/kit/cells.py`, `parts.py`, `summarize.py`, `paper/make_second_test_tables.py` | `7_second_test/results/{A,B}/` |
| Table 5; resampling of documents, leaves and parents | `tools/posthoc_second_test.py` | `7_second_test/posthoc/posthoc.json` |
| Table 8 (published methods) | `6_exploratory_followup/kit/published.py`, `linear.py`, `paper/make_followup_tables.py`; OSHA and CAP: folder 7 | `6_exploratory_followup/results/`, `7_second_test/results/B/` |
| Split of the ranking gain (Section S2; post hoc) | `7_second_test/posthoc/false_positive_split.py` (argument: a ZIP of the results) | `7_second_test/posthoc/*.csv` |
| Figures 1-3 | `paper/make_figures.py` | `7_second_test/results/{A,B}/tables/` |
| Rehearsal of the first test (Section S15.1) | same kit on development data | `1_confirmatory_test/rehearsal/` |
| O*NET and CFPB (Sections 5.7, S15.2), Table S22 | `2_heldout_test/protocol/final_run.py`, `analyse.py`, `extension.py`, `tools/recount_heldout.py` | `2_heldout_test/run/K*/` |
| Tables S1-S4 | `6_exploratory_followup/kit/`, `paper/make_followup_tables.py` | `6_exploratory_followup/results/` |
| Table S5 (locks) | | `7_second_test/protocol_v1.0/`, `protocol_v1.1/`, `kit/` |
| Tables S6-S15 | `7_second_test/kit/`, `paper/make_second_test_tables.py` | `7_second_test/results/{A,B}/tables/` |
| Tables S16, S17 (planned comparison, score adjustment) | `3_planned_and_episodic/code/experiments/run_htc_test_matrix.py`, `analyse_htc_test.py`, `hml/htc/`; `score_adjustment/code/` | `planned_comparison/analysis/`, `score_adjustment/results/` |
| Tables S18-S20 (development audits) | `4_development_audits/code/`, `audit_v2/code/` | `audit_v2/out/`, `tables/` |
| Table S21 (GatePath) | `5_learned_alternatives/gatepath/code/` | `development_results/`, `heldout_leaves/` |
| Table S23 (branch correction) | `5_learned_alternatives/branch_correction/` | `tables/`, `predictions/` |
| Tables S24, S25 (simulated class insertion) | `5_learned_alternatives/simulated_insertion/kit/` | `results/` |
| Table S26 (hierarchies) | `3_planned_and_episodic/code/` | `paper/generated/tab_datasets.tex` |
| Tables S27, S28 (CHDG-lite) | `code/hml/tree.py`, `experiments/run_chdg_sweep.py`, `run_chdg_baselines.py` | `episodic_results/chdg_baselines/`, `paper/generated/` |
| Tables S29, S30, S38, S39 (real hierarchies) | `code/hml/selective.py`, `experiments/run_selective.py`, `equivalence.py`, `round4_tables.py` | `episodic_results/selective/`, `equivalence*.csv`, `stats/` |
| Tables S31-S37 (prediction for one parent, cross-fitting, subspace controls) | `experiments/theory_check.py`, `theory_crossfit.py`, `subspace_controls.py` | `episodic_results/theory_summary/` |
| Tables S40, S41 (hierarchy-level ratio, matched accuracy) | `experiments/degrade_control.py` | `episodic_results/degrade_val/` |
| Table S42 (feature fusion) | `experiments/residual_fusion.py` | `episodic_results/fusion/` |
| Adapted encoders (S13) | `code/lora/hml_fewshot.py` | values in the supplement |


## Figure provenance

| Figure | Data or supporting summaries | Display asset |
|---|---|---|
| 1 | Study 7, both stages, scores by split and ranking control | fig_tests.png |
| 2 | Study 7, components.csv, one-shot new macro-F1 | fig_components.png |
| 3 | Study 7, routing strengths and matched-rate analysis | fig_routing.png |
| S1 | Tables S27 and S28, CHDG-lite controls and tuned baselines | fig_chdg_controls.png and fig_chdg_baselines.png |
| S2 | Study 3 theory_summary, theory_indices.csv and moment summaries, Tables S31 to S35 | fig_theorycheck.png |
| S3 | Tables S30 and S40, representation and power summaries | fig_representations.png |
| S4 | Study 3 alignment and selective summaries and Table S40 | fig_power_ratio.png |

The full audit regenerates the main figures. The supplementary figure files are preserved as rendered. Associated tables describe their underlying analyses. They may omit individual points or plotting settings.
