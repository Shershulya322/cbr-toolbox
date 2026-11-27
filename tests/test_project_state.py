import json
import numpy as np
import pandas as pd
import pytest
from core.project_state import Project, export_project, import_project
from core.evaluation import classify, classify_many, evaluation_folds, holdout_predictions
from core.experiments import add_confirmed_case, add_confirmed_cases, tune


def manual(p):
    return {f: float(p.data[f].median()) + .012345 for f in p.features}


def test_add_compare_remove_restore_roundtrip():
    p = Project.iris(); p.partition()
    baseline = p.clone()
    tune(p, [1, 2], ["L1"], [False])
    classify(p, manual(p))
    old_test = p.test_ids.copy()
    result = add_confirmed_case(p, "Iris-versicolor", "проверен", confirmed=True)
    assert p.test_ids == old_test and len(p.train_ids) == 121 and len(p.data) == 151
    assert result["before"]["accuracy"] == holdout_predictions(baseline, p.selected)["accuracy"]
    assert result["delta"] == result["after"]["accuracy"] - result["before"]["accuracy"]
    restored = import_project(export_project(p))
    pd.testing.assert_frame_equal(p.data, restored.data)
    assert restored.comparisons == p.comparisons and restored.history == p.history
    assert restored.weights == p.weights and restored.test_ids == p.test_ids
    restored.remove_added(result["added_id"])
    assert len(restored.data) == 150 and restored.test_ids == old_test
    restored.restore_original()
    pd.testing.assert_frame_equal(restored.data, restored.original)


def test_confirmation_test_leak_and_duplicate_guard():
    p = Project.iris(); p.partition()
    classify(p, manual(p))
    with pytest.raises(ValueError, match="подтверждение"):
        add_confirmed_case(p, "Iris-setosa")
    row = p.data[p.data._id == p.test_ids[0]].iloc[0]
    classify(p, row[p.features].to_dict(), source_id=row._id)
    with pytest.raises(ValueError, match="обучающей выборки"):
        add_confirmed_case(p, row[p.target], confirmed=True)
    classify(p, row[p.features].to_dict())
    with pytest.raises(ValueError, match="уже есть"):
        add_confirmed_case(p, row[p.target], confirmed=True)


def test_batch_inserts_once_and_keeps_source_with_its_copy():
    p = Project.iris()
    p.partition()
    train_id, test_id = p.train_ids[0], p.test_ids[0]
    data = p.data.set_index("_id")
    values = manual(p)
    queries = [(values, None), (data.loc[train_id, p.features].to_dict(), train_id),
               (data.loc[test_id, p.features].to_dict(), test_id),
               ({f: v + 0.1 for f, v in values.items()}, None)]
    new, copy, control, second = classify_many(p, queries)
    label = data.at[train_id, p.target]
    snapshot = export_project(p)
    with pytest.raises(ValueError, match="обучающей выборки"):
        add_confirmed_cases(p, [(new, label), (control, label)], confirmed=True)
    assert export_project(p) == snapshot
    result = add_confirmed_cases(p, [(new, label), (copy, None), (second, label)], confirmed=True)
    _, clone_id, _ = result["added_ids"]
    assert p.revision == 2 and len(p.comparisons) == 1 and len(p.data) == 153
    assert result["before"]["test_ids"] == result["after"]["test_ids"]
    data = p.data.set_index("_id")
    assert data.loc[clone_id].equals(data.loc[train_id])
    p = import_project(export_project(p))
    assert p.comparisons[-1]["added_ids"] == result["added_ids"]
    p.configure(p.target, p.features, p.weights, dict(p.preparation, seed=50))
    assert {train_id, clone_id} <= set(p.train_ids)
    for _, fold in evaluation_folds(p, "cv"):
        assert (train_id in set(fold["_id"])) == (clone_id in set(fold["_id"]))


@pytest.mark.parametrize("field,value", [("schema_version", 99), ("test_ids", ["unknown"]), ("revision", -1), ("weights", {})])
def test_invalid_json(field, value):
    p = Project.iris(); p.partition()
    payload = json.loads(export_project(p)); payload[field] = value
    with pytest.raises(ValueError):
        import_project(json.dumps(payload))


def test_changes_stale_history_and_keep_fixed_test():
    p = Project.iris(); p.partition()
    tune(p, [1], ["L1"], [False])
    previous = p.revision; test_ids = p.test_ids.copy()
    prep = dict(p.preparation, scaling="standard")
    p.configure(p.target, p.features, p.weights, prep)
    assert p.revision > previous and p.history[0]["revision"] != p.revision
    assert p.test_ids == test_ids


def test_numeric_fractional_labels_roundtrip():
    p = Project.iris()
    p.data[p.target] = p.data[p.target].map({"Iris-setosa": 1.5, "Iris-versicolor": 2.5, "Iris-virginica": 3.5})
    p.original = p.data.copy()
    run = tune(p, [2], ["L2"], [False], method="cv")
    q = import_project(export_project(p))
    assert q.data[p.target].dtype == p.data[p.target].dtype
    assert run["rows"][0]["accuracy"] > 80


def test_integer_features_addition_and_same_test_values():
    from core.data_io import with_ids
    p = Project.from_frame(with_ids(pd.DataFrame({"x": [0, 1, 2, 3, 6, 7, 8, 9, 10, 11], "class": [0]*5 + [1]*5})))
    p.partition()
    classify(p, {"x": 4.5}, {"k": 1, "metric": "L1", "weighted": False})
    result = add_confirmed_case(p, 0, confirmed=True)
    assert len(p.data) == 11 and result["before"]["test_ids"] == result["after"]["test_ids"]


def test_compare_can_decrease_accuracy():
    from core.data_io import with_ids
    p = Project.from_frame(with_ids(pd.DataFrame({"x": [0., 10., .1, 9.9], "class": ["a", "b", "a", "b"]})))
    p.train_ids, p.test_ids = ["r000001", "r000002"], ["r000003", "r000004"]
    classify(p, {"x": .11}, {"k": 1, "metric": "L1", "weighted": False})
    result = add_confirmed_case(p, "b", confirmed=True)
    assert result["before"]["accuracy"] == 100 and result["after"]["accuracy"] == 50
    assert result["delta"] == -50


def test_compare_can_improve_accuracy():
    from core.data_io import with_ids
    p = Project.from_frame(with_ids(pd.DataFrame({"x": [0., 10., 7., 9.9], "class": ["a", "b", "a", "b"]})))
    p.train_ids, p.test_ids = ["r000001", "r000002"], ["r000003", "r000004"]
    classify(p, {"x": 7.1}, {"k": 1, "metric": "L1", "weighted": False})
    result = add_confirmed_case(p, "a", confirmed=True)
    assert result["before"]["accuracy"] == 50 and result["after"]["accuracy"] == 100


def test_json_rejects_corrupted_history_and_infinity():
    p = Project.iris(); tune(p, [1], ["L1"], [False])
    payload = json.loads(export_project(p)); payload["history"][0]["rows"][0]["metric"] = "bad"
    with pytest.raises(ValueError):
        import_project(json.dumps(payload))
    payload = json.loads(export_project(p)); payload["history"][0]["rows"][0]["std"] = float("inf")
    with pytest.raises(ValueError):
        import_project(json.dumps(payload))


def test_json_preserves_full_float_precision_and_nulls():
    p = Project.iris()
    p.data.loc[0, p.features[0]] = 1.2345678901234567e-18
    p.data.loc[1, p.features[0]] = np.nan
    p.preparation["missing"] = "median"
    q = import_project(export_project(p))
    assert q.data.loc[0, p.features[0]] == p.data.loc[0, p.features[0]]
    assert pd.isna(q.data.loc[1, p.features[0]])
