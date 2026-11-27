import numpy as np
import pytest
from core.project_state import Project
from core.preprocessing import Preprocessor, cv_indices
from core.evaluation import classify, holdout_predictions, evaluation_folds
from core.experiments import tune


def test_split_reproducibility():
    a, b = Project.iris(), Project.iris()
    a.partition(); b.partition()
    assert a.train_ids == b.train_ids and a.test_ids == b.test_ids
    assert len(a.test_ids) == 30 and not set(a.train_ids) & set(a.test_ids)


def test_train_only_preprocessing():
    prep = Preprocessor("standard", "median").fit([[0, 2], [2, np.nan], [4, 4]])
    assert prep.medians.tolist() == [2, 3]
    assert prep.scaler.mean_.tolist() == [2, 3]
    prep.transform([[10000, np.nan]])
    assert prep.scaler.mean_.tolist() == [2, 3]


@pytest.mark.parametrize("method", ["holdout", "cv"])
def test_each_fold_fits_only_train(monkeypatch, method):
    p = Project.iris()
    p.preparation.update(scaling="standard", missing="median")
    expected = [train[p.features].to_numpy(float) for train, _ in evaluation_folds(p, method, 5)]
    fitted = []
    original = Preprocessor.fit
    def spy(self, x):
        fitted.append(np.array(x))
        return original(self, x)
    monkeypatch.setattr(Preprocessor, "fit", spy)
    tune(p, [1, 2], ["L2"], [False], method)
    assert len(fitted) == len(expected)
    for actual, wanted in zip(fitted, expected):
        np.testing.assert_array_equal(actual, wanted)


def test_cv_limits_and_insufficient_classes():
    with pytest.raises(ValueError):
        cv_indices([0, 0, 1, 1], 5)
    p = Project.iris()
    with pytest.raises(ValueError):
        tune(p, [97], method="cv")
    with pytest.raises(ValueError):
        tune(p, [121])


def test_tuning_matches_classifier_and_holdout():
    p = Project.iris()
    p.weights[p.features[0]] = 2.5
    run = tune(p, [1, 2, 3], ["L1", "L2", "L∞"], [False, True])
    assert len(run["rows"]) == 18
    for row in run["rows"]:
        config = {k: row[k] for k in ("k", "metric", "weighted")}
        assert row["accuracy"] == pytest.approx(holdout_predictions(p, config)["accuracy"])
    row = p.data[p.data._id == p.test_ids[0]].iloc[0]
    result = classify(p, row[p.features].to_dict(), run["best"], row._id)
    assert len(result["neighbors"]) == run["best"]["k"]
