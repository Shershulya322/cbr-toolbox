"""All preprocessing is fitted on the training subset of each evaluation."""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from core.data_io import ID
from core.knn import KNN, ordered_labels
from core.preprocessing import Preprocessor, cv_indices


def fit_model(project, config, train=None):
    if train is None:
        train, _ = project.partition()
    prep = Preprocessor(project.preparation["scaling"], project.preparation["missing"])
    prep.fit(train[project.features].to_numpy(float))
    weights = [project.weights[f] for f in project.features] if config["weighted"] else None
    model = KNN(config["k"], config["metric"], weights).fit(
        prep.transform(train[project.features].to_numpy(float)), train[project.target].tolist(), train[ID].tolist())
    return model, prep, train


def classify(project, values, config=None, source_id=None, save=True):
    return classify_many(project, [(values, source_id)], config, save)[0]


def classify_many(project, queries, config=None, save=True):
    config = dict(config or project.selected)
    if not queries:
        raise ValueError("Добавьте хотя бы одну строку для классификации.")
    if any(set(values) != set(project.features) for values, _ in queries):
        raise ValueError("Введены не все выбранные признаки.")
    model, prep, train = fit_model(project, config)
    transformed = prep.transform([[values[f] for f in project.features] for values, _ in queries])
    results = [_prediction(project, model, train, config, values, source_id, query)
               for (values, source_id), query in zip(queries, transformed)]
    if save:
        project.last_prediction = results[-1]
        project.classifications.extend(results)
    return results


def _prediction(project, model, train, config, values, source_id, query):
    prediction = model.predict_one(query, exclude_id=source_id)
    neighbors = train.iloc[prediction.indices].copy()
    neighbors.insert(0, "Место", range(1, config["k"] + 1))
    neighbors["Расстояние"] = prediction.distances
    from core.project_state import timestamp
    return {"timestamp": timestamp(), "revision": project.revision,
              "input": {f: None if v is None or np.isnan(float(v)) else v for f, v in values.items()},
              "config": config,
              "source_id": source_id, "label": prediction.label, "votes": prediction.votes,
              "tied": prediction.tied, "neighbors": neighbors.replace({np.nan: None}).to_dict(orient="records"),
              "scaling": project.preparation["scaling"], "seed": project.preparation["seed"]}


def holdout_predictions(project, config):
    train, test = project.partition()
    model, prep, _ = fit_model(project, config, train)
    x = prep.transform(test[project.features].to_numpy(float))
    details = [model.predict_one(row) for row in x]
    labels = [p.label for p in details]
    true = test[project.target].tolist()
    all_labels = ordered_labels(true + labels)
    mapping = {v: i for i, v in enumerate(all_labels)}
    yt, yp = [mapping[v] for v in true], [mapping[v] for v in labels]
    return {"accuracy": float(accuracy_score(yt, yp) * 100), "test_ids": test[ID].tolist(),
            "true": true, "predicted": labels, "votes": [d.votes for d in details],
            "confusion": confusion_matrix(yt, yp, labels=range(len(all_labels))).tolist(),
            "labels": all_labels, "report": classification_report(yt, yp, labels=list(range(len(all_labels))),
                target_names=[str(v) for v in all_labels], output_dict=True, zero_division=0), "n_train": len(train)}


def evaluation_folds(project, method="holdout", folds=5):
    train, test = project.partition()
    if method == "holdout":
        return [(train, test)]
    if method != "cv":
        raise ValueError("Неизвестный метод оценки.")
    sources = {item["id"]: item["source_id"] for item in project.additions if item.get("source_id")}
    groups = [sources.get(rid, rid) for rid in train[ID]]
    indices = cv_indices(train[project.target].tolist(), folds, project.preparation["seed"], groups)
    return [(train.iloc[a], train.iloc[b]) for a, b in indices]
