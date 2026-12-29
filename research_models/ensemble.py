"""Validation-weighted classifier/regressor ensemble with lazy scikit-learn imports."""
from __future__ import annotations

import math

from .panel import FEATURE_NAMES


def inverse_error_weights(scores: dict[str, float], epsilon: float = 1e-8) -> dict[str, float]:
    valid = {name: float(score) for name, score in scores.items() if math.isfinite(float(score)) and float(score) >= 0}
    if not valid:
        raise ValueError("at least one finite non-negative validation score is required")
    inverse = {name: 1.0 / max(score, epsilon) for name, score in valid.items()}
    total = sum(inverse.values())
    return {name: value / total for name, value in inverse.items()}


def classifier_blend_score(metrics: dict) -> float:
    """Return the Brier score used to weight probability-averaging classifiers.

    ROC AUC measures ranking, not probability calibration. Since the ensemble
    averages predicted probabilities, blend weights must use one proper
    probability score consistently rather than mixing AUC error and Brier.
    """
    score = metrics.get("brier")
    if score is None:
        raise ValueError("classifier blend scoring requires a Brier score")
    score = float(score)
    if not math.isfinite(score) or score < 0.0:
        raise ValueError("classifier Brier score must be finite and non-negative")
    return score


def model_factories(seed: int = 42) -> dict:
    """Return five diverse CPU model families; all dependencies are research-only."""
    try:
        from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from xgboost import XGBClassifier, XGBRegressor
        from lightgbm import LGBMClassifier, LGBMRegressor
    except ImportError as exc:
        raise RuntimeError("Install requirements-research.txt to train supervised models") from exc
    return {
        "hist_gradient_boosting": (
            lambda: HistGradientBoostingClassifier(max_iter=180, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=2.0, early_stopping=False, random_state=seed),
            lambda: HistGradientBoostingRegressor(max_iter=180, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=2.0, early_stopping=False, random_state=seed),
        ),
        "extra_trees": (
            lambda: ExtraTreesClassifier(n_estimators=220, min_samples_leaf=25, max_features=0.85, class_weight="balanced", n_jobs=-1, random_state=seed),
            lambda: ExtraTreesRegressor(n_estimators=220, min_samples_leaf=25, max_features=0.85, n_jobs=-1, random_state=seed),
        ),
        "random_forest": (
            lambda: RandomForestClassifier(n_estimators=220, min_samples_leaf=25, max_features=0.85, class_weight="balanced_subsample", n_jobs=-1, random_state=seed),
            lambda: RandomForestRegressor(n_estimators=220, min_samples_leaf=25, max_features=0.85, n_jobs=-1, random_state=seed),
        ),
        "xgboost": (
            lambda: XGBClassifier(n_estimators=350, max_depth=4, learning_rate=0.03, subsample=0.85, colsample_bytree=0.85, min_child_weight=10, reg_lambda=5.0, tree_method="hist", eval_metric="logloss", n_jobs=-1, random_state=seed),
            lambda: XGBRegressor(n_estimators=350, max_depth=4, learning_rate=0.03, subsample=0.85, colsample_bytree=0.85, min_child_weight=10, reg_lambda=5.0, tree_method="hist", objective="reg:squarederror", n_jobs=-1, random_state=seed),
        ),
        "lightgbm": (
            lambda: LGBMClassifier(n_estimators=350, num_leaves=15, learning_rate=0.03, subsample=0.85, subsample_freq=1, colsample_bytree=0.85, reg_lambda=5.0, verbosity=-1, n_jobs=-1, random_state=seed),
            lambda: LGBMRegressor(n_estimators=350, num_leaves=15, learning_rate=0.03, subsample=0.85, subsample_freq=1, colsample_bytree=0.85, reg_lambda=5.0, verbosity=-1, n_jobs=-1, random_state=seed),
        ),
    }


def _positive_probability(model, matrix) -> list[float]:
    classes = list(model.classes_)
    if 1 not in classes:
        return [0.0] * len(matrix)
    column = classes.index(1)
    return [float(row[column]) for row in model.predict_proba(matrix)]


def _roc_auc(actual: list[int], probabilities: list[float]) -> float | None:
    positives = sum(actual)
    negatives = len(actual) - positives
    if not positives or not negatives:
        return None
    ordered = sorted(range(len(actual)), key=lambda index: probabilities[index])
    positive_rank_sum = 0.0
    position = 0
    while position < len(ordered):
        end = position + 1
        score = probabilities[ordered[position]]
        while end < len(ordered) and probabilities[ordered[end]] == score:
            end += 1
        average_rank = ((position + 1) + end) / 2.0
        positive_rank_sum += average_rank * sum(actual[ordered[index]] for index in range(position, end))
        position = end
    return (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def _selective_signal_metrics(actual: list[int], probabilities: list[float], returns: list[float]) -> dict:
    results = {}
    for threshold in (0.55, 0.60, 0.65, 0.70):
        selected = [index for index, probability in enumerate(probabilities) if probability >= threshold or probability <= 1.0 - threshold]
        correct = [int((probabilities[index] >= threshold) == bool(actual[index])) for index in selected]
        longs = [index for index, probability in enumerate(probabilities) if probability >= threshold]
        long_returns = [returns[index] for index in longs]
        results[f"{threshold:.2f}"] = {
            "selected_signals": len(selected),
            "coverage": len(selected) / len(actual) if actual else 0.0,
            "direction_accuracy": sum(correct) / len(correct) if correct else None,
            "long_signals": len(longs),
            "long_hit_rate": sum(1 for value in long_returns if value > 0) / len(long_returns) if long_returns else None,
            "long_mean_return": sum(long_returns) / len(long_returns) if long_returns else None,
            "long_mean_net_return_after_12bps_round_trip": (sum(long_returns) / len(long_returns) - 0.0012) if long_returns else None,
        }
    return results


def _classification_metrics(actual: list[int], probabilities: list[float]) -> dict:
    clipped = [min(1.0 - 1e-12, max(1e-12, value)) for value in probabilities]
    predicted = [int(value >= 0.5) for value in clipped]
    positives = sum(actual)
    negatives = len(actual) - positives
    tp = sum(1 for y, p in zip(actual, predicted) if y == 1 and p == 1)
    tn = sum(1 for y, p in zip(actual, predicted) if y == 0 and p == 0)
    fp = sum(1 for y, p in zip(actual, predicted) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(actual, predicted) if y == 1 and p == 0)
    recalls = []
    if positives:
        recalls.append(tp / positives)
    if negatives:
        recalls.append(tn / negatives)
    return {
        "n": len(actual),
        "roc_auc": _roc_auc(actual, clipped),
        "accuracy": (tp + tn) / len(actual) if actual else None,
        "balanced_accuracy": sum(recalls) / len(recalls) if recalls else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / positives if positives else None,
        "brier": sum((p - y) ** 2 for y, p in zip(actual, clipped)) / len(actual) if actual else None,
        "log_loss": -sum(y * math.log(p) + (1 - y) * math.log(1 - p) for y, p in zip(actual, clipped)) / len(actual) if actual else None,
        "positive_rate": positives / len(actual) if actual else None,
    }


def _regression_metrics(actual: list[float], predicted: list[float]) -> dict:
    errors = [prediction - target for target, prediction in zip(actual, predicted)]
    return {
        "n": len(actual),
        "mae": sum(abs(error) for error in errors) / len(errors) if errors else None,
        "rmse": math.sqrt(sum(error * error for error in errors) / len(errors)) if errors else None,
        "directional_accuracy": sum(1 for target, prediction in zip(actual, predicted) if (target > 0) == (prediction > 0)) / len(actual) if actual else None,
        "mean_actual_return": sum(actual) / len(actual) if actual else None,
        "mean_predicted_return": sum(predicted) / len(predicted) if predicted else None,
    }


def _symbol_sample_weights(samples) -> list[float]:
    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample.symbol] = counts.get(sample.symbol, 0) + 1
    raw = [1.0 / counts[sample.symbol] for sample in samples]
    scale = len(raw) / sum(raw)
    return [value * scale for value in raw]


def fit_research_ensemble(samples, factories: dict | None = None, seed: int = 42, horizon_sessions: int = 5, market_context_symbol: str | None = None) -> tuple[dict, dict]:
    """Fit model zoo on train, choose blend weights on validation, report untouched test."""
    from .splits import chronological_split

    split = chronological_split(samples)
    train, validation, test = split.train, split.validation, split.test
    train_x = [list(item.features) for item in train]
    validation_x = [list(item.features) for item in validation]
    test_x = [list(item.features) for item in test]
    train_y = [item.direction for item in train]
    validation_y = [item.direction for item in validation]
    test_y = [item.direction for item in test]
    train_returns = [item.target_return for item in train]
    validation_returns = [item.target_return for item in validation]
    test_returns = [item.target_return for item in test]
    if len(set(train_y)) < 2:
        raise ValueError("training period contains only one direction class")
    candidates = factories if factories is not None else model_factories(seed)
    models = {}
    validation_classifier_scores = {}
    validation_regressor_scores = {}
    validation_rows = {}
    for name, (classifier_factory, regressor_factory) in candidates.items():
        classifier, regressor = classifier_factory(), regressor_factory()
        weights = _symbol_sample_weights(train)
        classifier.fit(train_x, train_y, sample_weight=weights)
        regressor.fit(train_x, train_returns, sample_weight=weights)
        val_probability = _positive_probability(classifier, validation_x)
        val_return = [float(value) for value in regressor.predict(validation_x)]
        classifier_metrics = _classification_metrics(validation_y, val_probability)
        regressor_metrics = _regression_metrics(validation_returns, val_return)
        validation_classifier_scores[name] = classifier_blend_score(classifier_metrics)
        validation_regressor_scores[name] = regressor_metrics["mae"]
        validation_rows[name] = {"classification": classifier_metrics, "regression": regressor_metrics}
        models[name] = {"classifier": classifier, "regressor": regressor}

    classifier_weights = inverse_error_weights(validation_classifier_scores)
    regressor_weights = inverse_error_weights(validation_regressor_scores)
    per_model_test = {}
    test_probabilities = {}
    test_predictions = {}
    for name, pair in models.items():
        probability = _positive_probability(pair["classifier"], test_x)
        predicted_return = [float(value) for value in pair["regressor"].predict(test_x)]
        test_probabilities[name] = probability
        test_predictions[name] = predicted_return
        per_model_test[name] = {
            "classification": _classification_metrics(test_y, probability),
            "regression": _regression_metrics(test_returns, predicted_return),
        }
    ensemble_probability = [
        sum(classifier_weights[name] * test_probabilities[name][index] for name in models)
        for index in range(len(test))
    ]
    ensemble_return = [
        sum(regressor_weights[name] * test_predictions[name][index] for name in models)
        for index in range(len(test))
    ]
    baseline_probability = sum(train_y) / len(train_y)
    report = {
        "split": {
            "train_samples": len(train), "validation_samples": len(validation), "test_samples": len(test),
            "validation_start": split.validation_start, "test_start": split.test_start,
            "train_last_label_end": max(item.label_end for item in train),
            "validation_last_label_end": max(item.label_end for item in validation),
            "test_last_label_end": max(item.label_end for item in test),
            "symbols_train": sorted({item.symbol for item in train}),
            "symbols_test": sorted({item.symbol for item in test}),
        },
        "validation": validation_rows,
        "ensemble_weights": {"classifier": classifier_weights, "regressor": regressor_weights},
        "test": {
            "ensemble": {
                "classification": _classification_metrics(test_y, ensemble_probability),
                "regression": _regression_metrics(test_returns, ensemble_return),
            },
            "baselines": {
                "training_base_rate": _classification_metrics(test_y, [baseline_probability] * len(test)),
                "zero_return": _regression_metrics(test_returns, [0.0] * len(test)),
            },
            "individual_models": per_model_test,
            "selective_signals": _selective_signal_metrics(test_y, ensemble_probability, test_returns),
        },
    }
    bundle = {
        "format": "research-model-ensemble-v2",
        "feature_names": list(FEATURE_NAMES),
        "horizon_sessions": int(horizon_sessions),
        "market_context_symbol": market_context_symbol,
        "classifier_weights": classifier_weights,
        "regressor_weights": regressor_weights,
        "models": models,
        "validation_start": split.validation_start,
        "test_start": split.test_start,
        "seed": seed,
    }
    return bundle, report


def predict_from_bundle(
    bundle: dict,
    closes: list[float],
    volumes: list[float | None] | None = None,
    market_closes: list[float] | None = None,
) -> dict:
    """Run the trained model zoo on one causal history prefix."""
    from .panel import feature_vector

    if bundle.get("format") != "research-model-ensemble-v2":
        raise ValueError("unrecognised research ensemble bundle")
    if bundle.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("model bundle feature schema does not match this runtime")
    models = bundle.get("models")
    classifier_weights = bundle.get("classifier_weights")
    regressor_weights = bundle.get("regressor_weights")
    if not isinstance(models, dict) or not models or not isinstance(classifier_weights, dict) or not isinstance(regressor_weights, dict):
        raise ValueError("model bundle is missing trained models or blend weights")
    if bundle.get("market_context_symbol") and market_closes is None:
        raise ValueError("bundle requires aligned market benchmark history")
    features = [list(feature_vector(closes, volumes, market_closes))]
    classifier_outputs = {}
    regressor_outputs = {}
    for name, pair in models.items():
        if name not in classifier_weights or name not in regressor_weights:
            raise ValueError("model bundle weights do not cover every model")
        classifier_outputs[name] = _positive_probability(pair["classifier"], features)[0]
        regressor_outputs[name] = float(pair["regressor"].predict(features)[0])
        if not math.isfinite(classifier_outputs[name]) or not 0.0 <= classifier_outputs[name] <= 1.0:
            raise ValueError("classifier returned an invalid probability")
        if not math.isfinite(regressor_outputs[name]):
            raise ValueError("regressor returned a non-finite expected return")
    p_up = sum(float(classifier_weights[name]) * classifier_outputs[name] for name in models)
    expected_return = sum(float(regressor_weights[name]) * regressor_outputs[name] for name in models)
    if not math.isfinite(p_up) or not 0.0 <= p_up <= 1.0 or not math.isfinite(expected_return):
        raise ValueError("ensemble output is invalid")
    direction = "up" if p_up >= 0.55 and expected_return > 0 else (
        "down" if p_up <= 0.45 and expected_return < 0 else "flat"
    )
    return {
        "direction": direction,
        "probability_up": p_up,
        "expected_return": expected_return,
        "confidence": min(1.0, abs(p_up - 0.5) * 2.0),
        "horizon_sessions": int(bundle["horizon_sessions"]),
        "model_probabilities": classifier_outputs,
        "model_returns": regressor_outputs,
        "executed": False,
    }
