# Few-shot leaf insertion

**Where Should Parent Information Enter Few-Shot Leaf Insertion? Separating Routing from Ranking in Hierarchical Text Classification**  
Behnam Taki and Morteza Analoui

This research snapshot covers the two main test stages. The study asks whether parent information should affect the choice of a group, the ordering of new siblings in that group, or both. The main comparison holds the parent-informed ranking fixed while varying the routing rule.

## Reproduce the numerical checks offline

Use Python 3.12 in a fresh environment. The pinned packages below are for the offline audit. After installation the check runs on CPU without a network connection, new model training or downloads. Run from the directory containing `verify.py`.

```sh
python -m pip install -r requirements.txt
python -B verify.py
```

A successful run writes `build/audit.csv` and prints a count of 648 checked values and split counts. A reference CSV is included in [verification/reference](verification/reference/audit.csv). To inspect a single result, filter the CSV by table number and item. The last column records agreement at the precision shown in the paper. Small unrounded differences between systems may occur.

The script checks the identity of the archived notebook payload against the 28 files in the code manifest. It rebuilds the class splits and document roles, pairs 1,200 reference rows, recomputes base and new macro-F1 for 9,660 saved prediction vectors, and recomputes document-level bootstrap intervals. The model-specific parts of Tables 4, 7, 8 and S44 use selected aggregate metrics recorded in the run. See [coverage](docs/COVERAGE.md) for the exact boundary.

## Findings and interpretation

With the parent-informed ranking fixed, the one-shot mean loss in new-leaf macro-F1 from using the prior for routing was 7.73 points on arXiv, 7.62 on NHTSA, 5.07 on OSHA and 6.84 on CAP. The first two contrasts were prespecified in the first test. The last two were diagnostic in the second. The cells share data.

In the second test, the own parent beat an exchanged parent by the H1 criteria. Against the prototype, the CAP mean was positive but only three of five splits improved. The joint H1 and H2 claim was therefore unconfirmed. H3 is descriptive only. The audit reports numerical checks for each row separately. The joint rule governs interpretation.

## Layout and provenance

- [locked](locked) holds the original two-stage implementation and protocol documents, including the amendment for CAP. Preserve the original bytes. The lock identifies the files, without establishing when they were written.
- [notebooks](notebooks) holds the corresponding clean Kaggle notebook for the CAP amendment. Its embedded code was matched to the manifest. The notebook is a reconstruction entry point, not an execution transcript.
- [results](results) contains the original archived predictions, evaluation summaries, document identifiers and digests, class metadata, and run configuration. It excludes raw document narratives and embedding vectors. Document IDs and hashes can be linkable. Check the source terms and institutional rules before public distribution.
- [verification](verification) contains the independent audit, reference values and table fragments from the revised manuscript. This code was written after the results were known.
- [docs](docs) records exclusions and the distinction between replay and a full rerun.

## Running the original pipeline

For an optional synthetic check, run `python locked/selftest.py`. The separate Kaggle notebook describes source preparation, model downloads, stage A diagnostics, the reproduction gate, stage B and export. The notebook uses the original Persian instructions. A full rerun requires the source datasets, model downloads, PyTorch, Transformers and dataset clients. The NHTSA source can change. Keep any new run separate from the archived results.

This snapshot was verified through stored predictions. A full online model rerun was outside the audit. Historical studies and some exploratory controls are still pending integration.

## Reuse

The license in [locked/confirm/lib/LICENSE-v27](locked/confirm/lib/LICENSE-v27) accompanies the original module. No repository-wide license or additional rights to third-party data are granted by this snapshot.

