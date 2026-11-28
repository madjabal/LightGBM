# coding: utf-8
import numpy as np
import pytest

import lightgbm as lgb

ALPHAS = [0.05, 0.25, 0.5, 0.75, 0.95]


def _heteroscedastic_data(n=4000, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3, 3, size=(n, 4))
    y = X[:, 0] + rng.normal(size=n) * (0.2 + np.abs(X[:, 1]))
    return X, y


def _mixed_data(n=3000, seed=1):
    # NaN and zero-heavy numerical features, plus categoricals with few and many levels
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    X[:, 3] = rng.integers(0, 12, n)
    X[:, 4] = rng.integers(0, 3, n)
    X[rng.random(n) < 0.1, 0] = np.nan
    X[rng.random(n) < 0.3, 1] = 0.0
    y = X[:, 2] + np.nan_to_num(X[:, 0]) + 0.5 * X[:, 3] + rng.standard_t(3, n) * (1 + (X[:, 4] == 1))
    w = rng.uniform(0.5, 2, n)
    return X, y, w


def _pinball(y, pred, alphas):
    diff = y[:, None] - pred
    return np.mean(np.maximum(np.asarray(alphas) * diff, (np.asarray(alphas) - 1) * diff))


@pytest.mark.parametrize(
    "extra_params",
    [
        {},
        {"bagging_fraction": 0.7, "bagging_freq": 1},
        {"bagging_fraction": 0.3, "bagging_freq": 1, "feature_fraction": 0.7, "feature_fraction_bynode": 0.8},
        {"extra_trees": True},
        {"zero_as_missing": True},
        {"lambda_l1": 0.5, "lambda_l2": 2.0, "min_data_in_leaf": 50, "max_depth": 4, "min_gain_to_split": 0.01},
        {"max_delta_step": 0.3},
        {"force_row_wise": True},
        {"interaction_constraints": [[0, 1, 2], [3, 4, 5]]},
    ],
)
@pytest.mark.parametrize("weighted", [False, True])
def test_single_quantile_matches_builtin_quantile(extra_params, weighted):
    # with one quantile, the shared-tree split search and renewal must reproduce objective="quantile" exactly
    X, y, w = _mixed_data()
    params = {"verbose": -1, "num_leaves": 31, "seed": 7, "deterministic": True, "num_threads": 4, **extra_params}
    preds = []
    for objective_params in [
        {"objective": "quantile", "alpha": 0.3},
        {"objective": "multiquantile", "quantile_alphas": [0.3]},
    ]:
        train_set = lgb.Dataset(X, y, weight=w if weighted else None, categorical_feature=[3, 4])
        booster = lgb.train({**params, **objective_params}, train_set, num_boost_round=30)
        preds.append(booster.predict(X).reshape(len(y), -1)[:, 0])
    np.testing.assert_array_equal(preds[0], preds[1])


def test_multiquantile_predicts_one_column_per_quantile():
    X, y = _heteroscedastic_data()
    booster = lgb.train(
        {"objective": "multiquantile", "quantile_alphas": ALPHAS, "verbose": -1},
        lgb.Dataset(X, y),
        num_boost_round=50,
    )
    pred = booster.predict(X)
    assert pred.shape == (len(y), len(ALPHAS))
    assert booster.num_model_per_iteration() == len(ALPHAS)
    assert booster.num_trees() == 50 * len(ALPHAS)


def test_multiquantile_shares_tree_structure_across_quantiles():
    X, y = _heteroscedastic_data()
    booster = lgb.train(
        {"objective": "multiquantile", "quantile_alphas": ALPHAS, "verbose": -1},
        lgb.Dataset(X, y),
        num_boost_round=10,
    )
    df = booster.trees_to_dataframe()
    k = len(ALPHAS)
    for it in range(10):
        structures = []
        for tree_index in range(it * k, (it + 1) * k):
            tree = df[df.tree_index == tree_index]
            structures.append(list(zip(tree.split_feature.fillna(""), tree.threshold.fillna(0), tree["count"])))
        assert all(s == structures[0] for s in structures)


def test_multiquantile_never_crosses():
    X, y = _heteroscedastic_data()
    X_test, _ = _heteroscedastic_data(seed=7)
    booster = lgb.train(
        {"objective": "multiquantile", "quantile_alphas": ALPHAS, "verbose": -1, "num_leaves": 63},
        lgb.Dataset(X, y),
        num_boost_round=200,
    )
    pred = booster.predict(X_test)
    assert np.all(np.diff(pred, axis=1) >= 0)
    # sorting the raw scores is exactly what makes the output monotone
    raw = booster.predict(X_test, raw_score=True)
    np.testing.assert_allclose(np.sort(raw, axis=1), pred)


def test_multiquantile_monotone_false_returns_raw_scores():
    X, y = _heteroscedastic_data()
    booster = lgb.train(
        {"objective": "multiquantile", "quantile_alphas": ALPHAS, "multiquantile_monotone": False, "verbose": -1},
        lgb.Dataset(X, y),
        num_boost_round=30,
    )
    np.testing.assert_allclose(booster.predict(X), booster.predict(X, raw_score=True))


def test_multiquantile_coverage_on_holdout():
    X, y = _heteroscedastic_data(n=20_000)
    X_test, y_test = _heteroscedastic_data(n=20_000, seed=3)
    booster = lgb.train(
        {"objective": "multiquantile", "quantile_alphas": ALPHAS, "verbose": -1, "min_data_in_leaf": 100},
        lgb.Dataset(X, y),
        num_boost_round=100,
    )
    pred = booster.predict(X_test)
    coverage = (y_test[:, None] <= pred).mean(axis=0)
    np.testing.assert_allclose(coverage, ALPHAS, atol=0.02)
    # the conditional spread is learned: intervals are wider where |x1| is large
    width = pred[:, -1] - pred[:, 0]
    assert width[np.abs(X_test[:, 1]) > 2].mean() > 3 * width[np.abs(X_test[:, 1]) < 0.5].mean()


def test_multiquantile_metric_matches_manual_pinball_loss():
    X, y = _heteroscedastic_data()
    X_valid, y_valid = _heteroscedastic_data(seed=11)
    weights = np.array([1.0, 2.0, 1.0, 2.0, 1.0])
    evals_result = {}
    train_set = lgb.Dataset(X, y)
    booster = lgb.train(
        {"objective": "multiquantile", "quantile_alphas": ALPHAS, "quantile_weights": weights, "verbose": -1},
        train_set,
        num_boost_round=20,
        valid_sets=[lgb.Dataset(X_valid, y_valid, reference=train_set)],
        valid_names=["valid"],
        callbacks=[lgb.record_evaluation(evals_result)],
    )
    pred = booster.predict(X_valid)
    diff = y_valid[:, None] - pred
    per_quantile = np.mean(np.maximum(np.asarray(ALPHAS) * diff, (np.asarray(ALPHAS) - 1) * diff), axis=0)
    expected = np.sum(weights * per_quantile) / np.sum(weights)
    np.testing.assert_allclose(evals_result["valid"]["multiquantile"][-1], expected, rtol=1e-6)


def test_multiquantile_early_stopping():
    X, y = _heteroscedastic_data()
    X_valid, y_valid = _heteroscedastic_data(seed=11)
    train_set = lgb.Dataset(X, y)
    booster = lgb.train(
        {"objective": "multiquantile", "quantile_alphas": ALPHAS, "verbose": -1, "learning_rate": 0.3},
        train_set,
        num_boost_round=1000,
        valid_sets=[lgb.Dataset(X_valid, y_valid, reference=train_set)],
        callbacks=[lgb.early_stopping(10, verbose=False)],
    )
    assert booster.best_iteration < 1000
    assert booster.predict(X_valid).shape == (len(y_valid), len(ALPHAS))


def test_multiquantile_save_load_round_trip(tmp_path):
    X, y, w = _mixed_data()
    params = {
        "objective": "multiquantile",
        "quantile_alphas": [0.1, 0.5, 0.9],
        "verbose": -1,
    }
    booster = lgb.train(params, lgb.Dataset(X, y, weight=w, categorical_feature=[3, 4]), num_boost_round=20)
    model_file = tmp_path / "model.txt"
    booster.save_model(model_file)
    loaded = lgb.Booster(model_file=model_file)
    np.testing.assert_array_equal(loaded.predict(X), booster.predict(X))
    from_string = lgb.Booster(model_str=booster.model_to_string())
    np.testing.assert_array_equal(from_string.predict(X), booster.predict(X))


def test_multiquantile_shap_values_sum_to_raw_score():
    X, y = _heteroscedastic_data(n=1000)
    booster = lgb.train(
        {"objective": "multiquantile", "quantile_alphas": ALPHAS, "verbose": -1},
        lgb.Dataset(X, y),
        num_boost_round=20,
    )
    contrib = booster.predict(X, pred_contrib=True).reshape(len(y), len(ALPHAS), X.shape[1] + 1)
    np.testing.assert_allclose(contrib.sum(axis=2), booster.predict(X, raw_score=True), atol=1e-8)


def test_multiquantile_sklearn_regressor():
    X, y = _heteroscedastic_data()
    X_valid, y_valid = _heteroscedastic_data(seed=11)
    model = lgb.LGBMRegressor(objective="multiquantile", quantile_alphas=ALPHAS, n_estimators=30, verbose=-1)
    model.fit(X, y, eval_set=[(X_valid, y_valid)])
    pred = model.predict(X)
    assert pred.shape == (len(y), len(ALPHAS))
    assert "multiquantile" in model.evals_result_["valid_0"]


def test_multiquantile_beats_untrained_baseline():
    X, y = _heteroscedastic_data()
    X_test, y_test = _heteroscedastic_data(seed=5)
    booster = lgb.train(
        {"objective": "multiquantile", "quantile_alphas": ALPHAS, "verbose": -1},
        lgb.Dataset(X, y),
        num_boost_round=100,
    )
    marginal = np.tile(np.quantile(y, ALPHAS), (len(y_test), 1))
    assert _pinball(y_test, booster.predict(X_test), ALPHAS) < 0.75 * _pinball(y_test, marginal, ALPHAS)


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"quantile_alphas": [0.5, 0.1]}, "strictly increasing"),
        ({"quantile_alphas": [0.1, 1.2]}, r"must be in \(0, 1\)"),
        ({"quantile_alphas": [0.1, 0.9], "quantile_weights": [1.0]}, "same length"),
        ({"quantile_alphas": [0.1, 0.9], "metric": "quantile"}, "Only the multiquantile metric"),
        ({"quantile_alphas": [0.1, 0.9], "num_class": 3}, "num_class"),
        ({"boosting": "dart"}, "only supports boosting=gbdt"),
        ({"linear_tree": True}, "does not support linear_tree"),
        ({"use_quantized_grad": True}, "does not support use_quantized_grad"),
        ({"data_sample_strategy": "goss"}, "does not support data_sample_strategy=goss"),
    ],
)
def test_multiquantile_invalid_params(params, message):
    X, y = _heteroscedastic_data(n=500)
    with pytest.raises(lgb.basic.LightGBMError, match=message):
        lgb.train({"objective": "multiquantile", "verbose": -1, **params}, lgb.Dataset(X, y), num_boost_round=2)


def test_multiquantile_metric_requires_multiquantile_objective():
    X, y = _heteroscedastic_data(n=500)
    with pytest.raises(lgb.basic.LightGBMError, match="only be used with the multiquantile objective"):
        lgb.train({"objective": "quantile", "metric": "multiquantile", "verbose": -1}, lgb.Dataset(X, y))


def test_multiquantile_refit_not_supported():
    X, y = _heteroscedastic_data(n=500)
    booster = lgb.train({"objective": "multiquantile", "verbose": -1}, lgb.Dataset(X, y), num_boost_round=3)
    with pytest.raises(lgb.basic.LightGBMError, match="Refitting is not supported"):
        booster.refit(X, y)
