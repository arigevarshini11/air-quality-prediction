import numpy as np
import pytest

from elm_model import RandomFeatureELMRegressor


def test_elm_regressor_fits_and_predicts_deterministically():
    x = np.array([[0.0], [0.2], [0.4], [0.6], [0.8], [1.0]])
    y = 2 * x[:, 0] + 1

    first = RandomFeatureELMRegressor(n_hidden=20, random_state=7).fit(x, y)
    second = RandomFeatureELMRegressor(n_hidden=20, random_state=7).fit(x, y)

    np.testing.assert_allclose(first.predict(x), second.predict(x))
    assert first.predict(x).shape == (6,)


def test_elm_requires_fit_and_checks_feature_shape():
    model = RandomFeatureELMRegressor()
    with pytest.raises(ValueError):
        model.predict([[1.0]])
    model.fit([[0.0], [1.0]], [0.0, 1.0])
    with pytest.raises(ValueError):
        model.predict([[1.0, 2.0]])


def test_elm_rejects_non_finite_training_data():
    with pytest.raises(ValueError):
        RandomFeatureELMRegressor().fit([[np.nan], [1.0]], [0.0, 1.0])
