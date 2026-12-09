# Third-party provenance

The numerical engines use NumPy, SciPy and scikit-learn through public APIs. Optional figure rendering uses Matplotlib, pandas, GeoPandas, pyproj/Shapely, pypdf and ReportLab. Each dependency retains its own license; no dependency source or pretrained models are vendored.

## GDP

The study used the GPBoost European regional GDP benchmark derived from Eurostat. Only published model metrics and region identifiers are retained. The original benchmark table is excluded. The earlier development provenance recorded the GPBoost project at https://github.com/fabsig/GPBoost and cached table SHA-256 `9031acf33fbb06ed631e3bad3db39df33386a28591f3d7006115e84d21ee4cd`. That hash documents the earlier source, not an included file.

Official NUTS boundaries and their applicable GISCO/Eurostat terms must be obtained separately. No GISCO polygons are bundled.

## Gravitational waves

The figure inputs were derived from the SXS simulation collection, including the explicitly displayed reference systems. The full SXS archives are excluded. Only model scores, selected reference coordinates/contributions, normalized display traces and masking sensitivity values remain. Consult the SXS source and applicable dataset/citation terms before redistributing those extracts. No blanket data-license claim is made here.

## Salamander spike trains

The paper used the SpikeBench retina task, with salamander recordings and neuron-group-disjoint evaluation. The included inputs contain aggregate classifier metrics and the normalized mini traces and exact contributions for one illustrated held-out window and its three references. Full recordings, timestamp arrays and other attribution candidates are excluded. Source-specific attribution and redistribution terms must be checked before publication of extracts; recording group IDs are not anatomical neuron labels.

## Macrocycles

The study used a locally supplied quantum-feature subset with CycPeptMPDB PAMPA outcomes and representation caches. The source quantum-table rights and detailed provenance have not been independently verified. Quantum covariates, original tables, molecular structures, sequences, SMILES, fingerprint arrays and ChemBERTa embeddings are excluded. Retained values are the displayed split scores, learned mixture weights, two-dimensional plot coordinates and selected fitted contributions/query prediction. Obtain source data independently when reproducing training.

## Artwork

The user-supplied gravitational-wave, salamander and molecular illustrations are not bundled. Supply assets you are authorized to use through explicit plotting arguments. No permission to redistribute artwork is inferred from having received a local file.

## Historical implementation

The historical `jaxgboost` package and its Git history are not included. Earlier work used a separate implementation originally authored by Amedeo Biolatti; it has not been copied into this release.
