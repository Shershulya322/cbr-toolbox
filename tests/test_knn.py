import pytest
from core.knn import KNN


def test_obvious_and_sorted():
    model = KNN(3).fit([[0], [1], [2], [10]], ["a", "a", "b", "b"], ["a", "b", "c", "d"])
    p = model.predict_one([.1])
    assert p.label == "a" and p.indices == [0, 1, 2]
    assert sum(v["count"] for v in p.votes) == 3
    assert KNN(1).fit([[0], [10]], [1.5, 2.5]).predict_one([9]).label == 2.5
    assert KNN(1).fit([[0], [10]], [1.5, 2.5]).predict_one([9]).votes[0]["count"] == 0


def test_ties_sum_then_stable_class_order():
    assert KNN(2).fit([[0], [3]], ["b", "a"]).predict_one([1]).label == "b"
    assert KNN(2).fit([[0], [2]], ["b", "a"]).predict_one([1]).label == "a"
    assert KNN(2).fit([[0], [2]], [10.5, 2.5]).predict_one([1]).label == 2.5


def test_no_self_neighbor_and_invalid_k():
    m = KNN(1).fit([[0], [2]], ["a", "b"], ["x", "y"])
    assert m.predict_one([0], exclude_id="x").label == "b"
    for k in (0, 3, 1.5, True):
        m.k = k
        with pytest.raises(ValueError):
            m.predict_one([0])
