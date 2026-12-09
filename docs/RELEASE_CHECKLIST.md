# Release checks

Run from this copy, not the development repository:

```bash
python -m pip install -e '.[dev,paper]'
python -m pytest tests -q
python examples/regression.py
python examples/classification.py
python examples/multiple_representations.py
python tools/audit_release.py
python -m build
```

Confirm the generated source distribution excludes data caches, output files and external assets. The GitHub copy includes the `paper` directory; the installed wheel exposes only the `kdboost` library. Run plotting modules from the repository checkout.

Before publishing: fill in the paper citation/repository/archival DOI once assigned; verify source-specific permissions for data-derived plot extracts and optional artwork. There is no automatic network publication or repository creation in this copy.
