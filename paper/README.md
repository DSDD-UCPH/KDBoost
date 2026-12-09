# Paper figure reproduction

From the repository root, install `python -m pip install '.[paper]'`. Renderers consume the curated inputs in `paper/results`; they never fit models, read full benchmark datasets or download assets.

```bash
# Original single-row synthetic figure:
python -m paper.plots.synthetic --single-row

# Macrocycle panels; molecule images are optional:
python -m paper.plots.macrocycle
python -m paper.plots.macrocycle --image-1 paper/assets/reference_1.png --image-2 paper/assets/reference_2.png --image-3 paper/assets/reference_3.png

# GW/neural panels and separate four-way classification supplement:
python -m paper.plots.gw_neural

# Add the two original supplied header illustrations if independently authorized:
python -m paper.plots.gw_neural --top-gw paper/assets/gravitational_waves.pdf --top-neural paper/assets/salamander_spike_trains.pdf

# GDP performance and maps, using independently obtained NUTS-2 boundaries:
python -m paper.plots.gdp --nuts2-boundaries paper/assets/NUTS_RG_10M_2021_4326_LEVL_2.geojson
```

Outputs go to `paper/output/`, which is excluded from the public source archive. Missing structure images produce clearly labeled placeholders. Without header assets, the GW/neural command renders panels c-g and the four-way supplement; it does not silently replace the original artwork. PDF header composition uses the installed Python environment, not a machine-specific runtime. Optional PNG conversion uses Poppler if available.

## Included values

- `synthetic/`: only the truth, observations and saved path predictions used for the single-row figure and its display limits.
- `gdp/`: displayed split metrics for random, spatial-block and country holdouts; per-region KDBoost metrics; region identifiers used to join external polygons. No GDP outcomes/covariates.
- `gw/`: displayed multivariate scores, reference-system coordinates/contributions, normalized curves and local masking sensitivities. The four plotted curves are saved directly, rather than retaining a full simulation archive.
- `neural/`: binary and four-way fold scores, and only the one held-out window/three-reference mini traces and terms used by the final network. No discarded correlograms or alternative kernel runs.
- `macrocycle/`: five-fold displayed scores, six fitted representation weights, representation-level corrections, two plotted descriptors, the three displayed reference IDs/terms and query metadata. No molecular sequences/structures or model inputs.

The snapshot preserves the figure values, with the requested exclusion of auxiliary macrocycle RF/XGBoost probabilistic scores. It is for rendering and inspecting those results, not for reconstructing training from figures. No score has been invented or recomputed during export. Manifest entries record the source experiment, retained content and SHA-256.

## Scoring conventions

GW RMSE, MAE and marginal CRPS are standardized by training-target scales and averaged across outputs; joint NLPD is per system. RF and XGBoost GW proper scores remain absent. Neural AUROC is binary or macro one-vs-rest as applicable; multiclass Brier is the summed score. Fold summaries use mean and sample standard deviation.

Macrocycle Random Forest and XGBoost are shown only for RMSE and MAE. Their auxiliary Gaussian-residual CRPS/NLPD values have been removed from the public results; blank entries mean unavailable scores, not zeros. GP, NGBoost and KDBoost retain their probabilistic scores.

Mixture weights are covariance shares, not explained variance. Signed reference contributions are fitted predictive terms, not causal influences. Neural terms are latent log-odds, whereas the displayed probability is posterior-integrated. The macrocycle example was selected retrospectively for illustration; it is not an additional unbiased test set.

Raw source data and optional external graphics are excluded under the [data policy](../docs/DATA_POLICY.md). Review upstream terms before publishing any data-derived plot extracts.

## GDP snapshot split counts

The saved GDP figure uses 10 random and 10 spatial-block splits for the five original methods, versus 5 each for TabICL(v2); country holdouts contain 7 scores for the original methods and 8 for TabICL(v2). These are the actual supplied figure inputs. Treat the summaries as the saved evaluations rather than a strictly paired comparison with identical fold counts. Resolve protocol alignment before claiming paired significance. No scores were added, removed or fabricated to equalize counts.
