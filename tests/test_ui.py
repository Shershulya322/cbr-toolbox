"""Exercise real Streamlit widgets and core together, without a browser dependency."""
from streamlit.testing.v1 import AppTest
from pathlib import Path


def button(at, label):
    return next(item for item in at.button if item.label == label)


def test_full_iris_wizard():
    at = AppTest.from_file(Path(__file__).resolve().parents[1] / "main.py", default_timeout=30).run()
    assert not at.exception
    assert at.session_state["project"].name == "Iris"
    assert len(at.sidebar.radio) == 0
    button(at, "Далее →").click().run()
    assert not at.exception
    button(at, "Сохранить признаки и разбиение").click().run()
    assert not at.exception
    button(at, "Далее →").click().run()
    assert not at.exception
    button(at, "Запустить подбор").click().run()
    assert not at.exception
    p = at.session_state["project"]
    assert len(p.history[-1]["rows"]) == 90
    button(at, "Применить выбранные параметры к классификатору").click().run()
    button(at, "Далее →").click().run()
    assert not at.exception
    for i, feature in enumerate(p.features):
        at.number_input(key=f"p0_query_{feature}").set_value(3.1234 + i)
    button(at, "Классифицировать").click().run()
    assert not at.exception
    assert p.last_prediction is not None and p.last_prediction["source_id"] is None
    assert button(at, "Далее →").disabled
    next(item for item in at.checkbox if item.label.startswith("Подтверждаю добавление")).check()
    button(at, "Добавить в БП").click().run()
    assert not at.exception
    assert len(p.data) == 151 and len(p.test_ids) == 30 and len(p.comparisons) == 1
    button(at, "Далее →").click().run()
    assert not at.exception
    assert at.session_state["wizard_step"] == 4
    assert at.tabs[0].label == "Экспорт"
    assert {"Эксперименты", "До / после", "Классификации"} <= {tab.label for tab in at.tabs}
    # Completed steps are directly reachable from the new sidebar navigation.
    at.button(key="nav_step_1").click().run()
    assert not at.exception and at.session_state["wizard_step"] == 1
    at.button(key="nav_step_4").click().run()
    assert not at.exception and at.session_state["wizard_step"] == 4
    # Navigation shares exactly the same project object and experiment history.
    at.button(key="nav_step_3").click().run()
    assert not at.exception and at.session_state["wizard_step"] == 3
    assert len(at.session_state["project"].data) == 151
    assert at.number_input(key=f"p0_query_{p.features[0]}").value == 3.1234


def test_cv_and_existing_row_excludes_self():
    at = AppTest.from_file(Path(__file__).resolve().parents[1] / "main.py", default_timeout=30).run()
    button(at, "Далее →").click().run()
    button(at, "Далее →").click().run()
    at.radio(key="p0_evaluation_method").set_value("cv").run()
    at.number_input(key="p0_max_k").set_value(3)
    button(at, "Запустить подбор").click().run()
    assert not at.exception
    assert len(at.session_state["project"].history[-1]["rows"]) == 18
    button(at, "Далее →").click().run()
    at.radio(key="p0_query_source").set_value("Запись из данных").run()
    project = at.session_state["project"]
    ids = project.train_ids[:2]
    test_id = project.test_ids[0]
    at.multiselect(key="p0_query_ids").set_value([*ids, test_id]).run()
    button(at, "Классифицировать").click().run()
    assert not at.exception
    for rid, result in zip([*ids, test_id], project.classifications[-3:]):
        assert result["source_id"] == rid
        assert rid not in [r["_id"] for r in result["neighbors"]]
    next(item for item in at.checkbox if item.label.startswith("Подтверждаю добавление")).check()
    button(at, "Добавить в БП").click().run()
    assert not at.exception and not at.error
    assert [item["source_id"] for item in project.additions] == ids
    assert len(project.comparisons[-1]["added_ids"]) == 2
