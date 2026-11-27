import io
import zipfile
from core.project_state import Project, import_project
from core.experiments import tune
from utils.exporting import report_zip
from utils.plotting import accuracy_plot, html_bytes


def test_zip_and_offline_html():
    p = Project.iris()
    run = tune(p, [1, 2], ["L1"], [False])
    html = html_bytes(accuracy_plot(run["rows"]))
    assert b"plotly.js" in html and b"<html>" in html
    with zipfile.ZipFile(io.BytesIO(report_zip(p))) as archive:
        assert {"project.json", "train.csv", "control.csv", "experiments.csv", "accuracy.html"} <= set(archive.namelist())
        restored = import_project(archive.read("project.json"))
        assert restored.train_ids == p.train_ids and restored.history == p.history
