import numpy as np

from kdboost import OneVsRestFisherLaplaceClassifier


def test_ovr_multiclass_probabilities_form_simplex_and_predict_classes():
    generator = np.random.default_rng(31)
    x = np.vstack(
        [
            generator.normal(loc=(-1.0, 0.0), scale=0.25, size=(8, 2)),
            generator.normal(loc=(1.0, 0.0), scale=0.25, size=(8, 2)),
            generator.normal(loc=(0.0, 1.2), scale=0.25, size=(8, 2)),
        ]
    )
    y = np.repeat(np.array([2, 5, 9]), 8)
    raw = x @ x.T
    norms = np.sqrt(np.maximum(np.diag(raw), 1e-12))
    kernel = raw / norms[:, None] / norms[None, :]
    model = OneVsRestFisherLaplaceClassifier(
        n_estimators=2,
        learning_rate=0.05,
        max_depth=1,
        min_samples_leaf=3,
        random_state=31,
    ).fit(x, y, kernel)
    probability = model.predict_proba(x, kernel, kernel)
    plugin = model.predict_plugin_proba(x, kernel, kernel)
    assert probability.shape == plugin.shape == (24, 3)
    np.testing.assert_allclose(probability.sum(axis=1), 1.0)
    np.testing.assert_allclose(plugin.sum(axis=1), 1.0)
    assert np.all(probability > 0.0)
    assert set(np.unique(model.predict(x, kernel, kernel))) <= {2, 5, 9}
    assert model.predict_latent_variances(kernel, kernel).shape == (24, 3)


def test_ovr_rejects_single_class_response():
    x = np.arange(8.0).reshape(4, 2)
    kernel = np.eye(4)
    try:
        OneVsRestFisherLaplaceClassifier().fit(x, np.zeros(4), kernel)
    except ValueError as error:
        assert "at least two classes" in str(error)
    else:
        raise AssertionError("single-class response should fail")
