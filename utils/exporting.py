import io
import json
import zipfile
import pandas as pd
from core.data_io import csv_bytes
from core.project_state import export_project
from utils.plotting import accuracy_plot, html_bytes


def history_frame(project):
    return pd.DataFrame([dict(row, timestamp=run["timestamp"], dataset=run["dataset"], experiment_id=run["id"])
                         for run in project.history for row in run["rows"]])


def report_zip(project):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("project.json", export_project(project))
        archive.writestr("case_base.csv", csv_bytes(project.data))
        archive.writestr("experiments.csv", csv_bytes(history_frame(project)))
        for part, ids in (("train", project.train_ids), ("control", project.test_ids)):
            archive.writestr(f"{part}.csv", csv_bytes(project.data[project.data._id.isin(ids)]))
        if project.history:
            archive.writestr("accuracy.html", html_bytes(accuracy_plot(project.history[-1]["rows"])))
        if project.last_prediction:
            archive.writestr("neighbors.csv", csv_bytes(pd.DataFrame(project.last_prediction["neighbors"])))
        if project.comparisons:
            archive.writestr("before_after.csv", csv_bytes(pd.DataFrame(project.comparisons[-1]["details"])))
        archive.writestr("README.txt", "CBR Toolbox. Все даты истории в UTC. Проект восстанавливается через project.json.\n"
                         "Контроль, используемый при подборе параметров, не является независимой окончательной оценкой.\n"
                         "Формулы метрик, настройки, веса и версии сохранены в project.json.\n")
    return output.getvalue()
