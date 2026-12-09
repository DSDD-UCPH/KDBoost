# Public data policy

This copy was assembled using an allowlist. It contains authored Python source, tests, examples, documentation and the numerical inputs used in the paper figures. It does not contain the development checkout or Git history.

Excluded:

- Raw benchmark datasets, full waveform archives and neuronal recordings.
- Quantum-feature source tables, molecular SMILES/sequences and structure files.
- Fingerprint matrices, embeddings, pretrained weights and model/download caches.
- Serialized fitted models, exploratory result directories and unrelated benchmarks.
- Local absolute paths, credentials, configuration secrets and temporary files.
- Supplied external illustrations and molecular structure renderings.
- GIS boundary data: obtain these separately from the official provider.

The retained figure values include aggregate split metrics, representation weights, exact fitted contributions, displayed coordinate pairs and the few normalized curves used in the figures. They are results/plot inputs, not a replacement for the source datasets. Identifiers explicitly shown in the paper are retained for interpretation. No individual human records are included.

Upstream terms still apply to data-derived material. A reduced or normalized extract is not, by itself, proof of redistribution permission. Before publishing, review the provenance entries in `paper/results/manifest.json` and resolve any upstream permissions needed for plot extracts. The macrocycle quantum-table provenance is not verified; the table and its covariates are therefore excluded. Do not present the code license as a license for those tables or for external artwork.

Plotting does not download files, load pickled arrays or execute saved configurations. Results use CSV and JSON. Figures requiring external assets accept explicit local paths. Keep independently obtained assets in `paper/assets/`, which is ignored and excluded from source distributions.

`python tools/audit_release.py` checks the tracked release inputs against a file/hash allowlist and scans for accidental paths, private artifacts and likely secrets. This is a technical packaging audit, not legal verification of upstream licenses.
