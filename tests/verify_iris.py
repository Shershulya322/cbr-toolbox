"""Reproducible acceptance check: python -m tests.verify_iris."""
import json
from pathlib import Path
from core.project_state import Project, export_project, import_project
from core.experiments import tune, add_confirmed_case
from core.evaluation import classify, holdout_predictions
from utils.exporting import report_zip


def main():
    p = Project.iris()
    p.partition()
    control_ids = p.test_ids.copy()
    p.weights[p.features[0]] = 2.0
    holdout = tune(p, list(range(1, 16)))
    cv = tune(p, list(range(1, 16)), method="cv")
    p.selected = cv["best"]
    values = {f: float(p.data[f].median()) + .012345 for f in p.features}
    prediction = classify(p, values)
    comparison = add_confirmed_case(p, "Iris-versicolor", "Проверка полного сценария Iris", confirmed=True)
    restored = import_project(export_project(p))
    assert restored.test_ids == control_ids and len(restored.train_ids) == 121
    assert holdout_predictions(restored, p.selected)["accuracy"] == comparison["after"]["accuracy"]
    summary = {"initial_train": 120, "after_train": len(p.train_ids), "fixed_control": len(p.test_ids),
               "holdout_combinations": len(holdout["rows"]), "holdout_best": holdout["rows"][0],
               "cv_combinations": len(cv["rows"]), "cv_best": cv["rows"][0],
               "manual_prediction": prediction["label"], "before_accuracy": comparison["before"]["accuracy"],
               "after_accuracy": comparison["after"]["accuracy"], "delta_pp": comparison["delta"], "json_roundtrip": True}
    output = Path("artifacts")
    output.mkdir(exist_ok=True)
    (output / "iris_verification.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "iris_project.json").write_bytes(export_project(p))
    (output / "iris_report.zip").write_bytes(report_zip(p))
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
