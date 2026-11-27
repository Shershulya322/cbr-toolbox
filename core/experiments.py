import itertools
import numpy as np
import pandas as pd
from core.data_io import ID
from core.distances import METRICS, pairwise_distances
from core.knn import vote
from core.preprocessing import Preprocessor
from core.evaluation import evaluation_folds, holdout_predictions, classify
from core.project_state import new_id, timestamp


def tune(project, ks, metrics=METRICS, weight_modes=(False, True), method="holdout", folds=5, progress=None):
    partitions = evaluation_folds(project, method, folds)
    limit = min(len(train) for train, _ in partitions)
    ks = sorted(set(ks))
    if not ks or any(type(k) is not int or not 1 <= k <= limit for k in ks):
        raise ValueError(f"Для этих выборок допустимы только целые k от 1 до {limit}.")
    if not metrics or any(m not in METRICS for m in metrics) or not weight_modes or any(type(w) is not bool for w in weight_modes):
        raise ValueError("Выберите метрики и режим весов.")
    combos = list(itertools.product(metrics, weight_modes))
    scores = {(k, m, w): [] for k in ks for m, w in combos}
    total = len(partitions) * len(combos)
    done = 0
    for train, valid in partitions:
        prep = Preprocessor(project.preparation["scaling"], project.preparation["missing"]).fit(train[project.features].to_numpy(float))
        xt, xv = prep.transform(train[project.features].to_numpy(float)), prep.transform(valid[project.features].to_numpy(float))
        yt, yv = train[project.target].tolist(), valid[project.target].tolist()
        for metric, weighted in combos:
            weights = [project.weights[f] for f in project.features] if weighted else None
            # Bound pairwise temporary memory even for uploaded datasets.
            correct = {k: 0 for k in ks}
            chunk_size = max(1, min(128, 2_000_000 // max(1, len(train) * len(project.features))))
            for start in range(0, len(valid), chunk_size):
                distances = pairwise_distances(xv[start:start + chunk_size], xt, metric, weights)
                order = np.argsort(distances, axis=1, kind="stable")[:, :max(ks)]
                for j, ranked in enumerate(order):
                    for k in ks:
                        ix = ranked[:k]
                        prediction, _, _ = vote([yt[i] for i in ix], distances[j, ix])
                        correct[k] += prediction == yv[start + j]
            for k in ks:
                scores[k, metric, weighted].append(100 * correct[k] / len(valid))
            done += 1
            if progress:
                progress(done / total)
    rows = [{"k": k, "metric": m, "weighted": w, "accuracy": float(np.mean(s)), "std": float(np.std(s)),
             "fold_scores": s, "method": method, "folds": len(partitions), "n_objects": sum(len(v) for _, v in partitions),
             "seed": project.preparation["seed"], "revision": project.revision,
             "scaling": project.preparation["scaling"], "missing": project.preparation["missing"],
             "feature_weights": dict(project.weights), "features": list(project.features)}
            for (k, m, w), s in scores.items()]
    rows.sort(key=lambda r: (-r["accuracy"], r["k"], METRICS.index(r["metric"]), r["weighted"]))
    run = {"id": new_id("e"), "timestamp": timestamp(), "dataset": project.name, "revision": project.revision,
           "rows": rows, "best": {k: rows[0][k] for k in ("k", "metric", "weighted")},
           "preparation": dict(project.preparation), "train_ids": project.train_ids.copy(), "test_ids": project.test_ids.copy()}
    project.history.append(run)
    return run


def compare_projects(before, after, config, query=None):
    b, a = holdout_predictions(before, config), holdout_predictions(after, config)
    if b["test_ids"] != a["test_ids"] or b["true"] != a["true"]:
        raise ValueError("Сравнение требует одних и тех же контрольных ID, значений и меток.")
    btest = before.data[before.data[ID].isin(b["test_ids"])].reset_index(drop=True)
    atest = after.data[after.data[ID].isin(a["test_ids"])].reset_index(drop=True)
    if not btest.astype(object).equals(atest.astype(object)):
        raise ValueError("Контрольные объекты изменились между версиями.")
    details = [{"ID": rid, "Факт": truth, "До": pb, "После": pa, "Изменился": pb != pa,
                "Голоса до": vb, "Голоса после": va}
               for rid, truth, pb, pa, vb, va in zip(b["test_ids"], b["true"], b["predicted"], a["predicted"], b["votes"], a["votes"])]
    result = {"timestamp": timestamp(), "before_revision": before.revision, "after_revision": after.revision,
              "config": dict(config), "preparation": dict(before.preparation), "before": b, "after": a,
              "delta": a["accuracy"] - b["accuracy"], "details": details}
    if query is not None:
        result["query_before"] = classify(before, query, config, save=False)
        # A retained case is excluded from checking its own input.
        added = set(after.train_ids) - set(before.train_ids)
        result["query_after"] = classify(after, query, config, source_id=next(iter(added), None), save=False)
    return result


def add_confirmed_case(project, actual_class, comment="", confirmed=False):
    return add_confirmed_cases(project, [(project.last_prediction, actual_class)], comment, confirmed)


def add_confirmed_cases(project, cases, comment="", confirmed=False):
    if not confirmed:
        raise ValueError("Нужно явное подтверждение фактического класса.")
    if not cases or any(prediction is None for prediction, _ in cases):
        raise ValueError("Сначала классифицируйте строки, которые хотите добавить.")
    config = cases[0][0]["config"]
    if any(prediction["revision"] != project.revision or prediction["config"] != config for prediction, _ in cases):
        raise ValueError("Классифицируйте все строки заново с одинаковыми параметрами на текущей версии базы.")

    before = project.clone()
    train, _ = before.partition()
    sources = train.set_index(ID, drop=False)
    labels = set(before.data[before.target])
    existing = before.data[before.features].to_numpy(float)
    groups = {item["id"]: item["source_id"] for item in before.additions if item.get("source_id")}
    rows, additions = [], []
    for index, (prediction, actual_class) in enumerate(cases, start=1):
        source_id = prediction["source_id"]
        if source_id is None:
            values = prediction["input"]
            query = np.array([values[f] for f in before.features], dtype=float)
            if not np.isfinite(query).all():
                raise ValueError(f"Строка {index}: заполните все признаки конечными числами.")
            if np.isclose(existing, query, rtol=0, atol=1e-12).all(axis=1).any():
                raise ValueError(f"Строка {index}: объект с такими признаками уже есть в базе или в списке. Копировать строки можно из обучающей выборки.")
            if actual_class not in labels:
                raise ValueError(f"Строка {index}: выберите фактический класс.")
            row = dict.fromkeys(before.data.columns)
            row.update(values)
            existing = np.vstack([existing, query])
        else:
            if source_id not in sources.index:
                raise ValueError("Копировать можно только строки из обучающей выборки.")
            row = sources.loc[source_id].to_dict()
            actual_class = row[before.target]
        rid = new_id()
        row[ID], row[before.target] = rid, actual_class
        rows.append(row)
        additions.append({"id": rid, "timestamp": timestamp(), "comment": comment,
                          "revision": before.revision + 1, "confirmed_class": actual_class,
                          "initial_prediction": prediction, "source_id": groups.get(source_id, source_id)})

    after = before.clone()
    after.data = pd.concat([after.data, pd.DataFrame(rows)], ignore_index=True)
    added_ids = [item["id"] for item in additions]
    after.train_ids.extend(added_ids)
    after.revision += 1
    after.additions.extend(additions)
    first = cases[0][0]
    query = first["input"] if len(cases) == 1 and first["source_id"] is None else None
    comparison = compare_projects(before, after, config, query)
    comparison["added_ids"] = added_ids
    if len(added_ids) == 1:
        comparison["added_id"] = added_ids[0]
    after.comparisons.append(comparison)
    project.__dict__.update(after.__dict__)
    return comparison
