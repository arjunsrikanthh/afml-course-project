"""Recompute per-run and macro errors from the archived daily predictions."""
from collections import defaultdict
import csv
from datetime import date, timedelta
from math import isclose, sqrt
from pathlib import Path
from statistics import mean


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def check(value, reference):
    if not isclose(value, float(reference), abs_tol=1e-5, rel_tol=1e-6):
        raise ValueError((value, reference))


for study in ("official_experiments_corrected_v2", "core_residual_sensitivity"):
    folder = Path(__file__).parent / "evidence" / study
    errors = defaultdict(list)
    seen = set()
    for r in rows(folder / "daily_predictions.csv"):
        key = tuple(r[k] for k in ("model", "budget", "city", "year", "seed"))
        day = date.fromisoformat(r["target_date"])
        if (key, day) in seen or day - date.fromisoformat(r["issue_date"]) != timedelta(days=1):
            raise ValueError((key, day))
        seen.add((key, day))
        errors[key].append(abs(float(r["actual"]) - float(r["prediction"])))
    city = defaultdict(list)
    for r in rows(folder / "model_metrics.csv"):
        key = tuple(r[k] for k in ("model", "budget", "city", "year", "seed"))
        values = errors.pop(key)
        if len(values) != int(r["n_test"]):
            raise ValueError(key)
        mae, rmse = mean(values), sqrt(mean(x*x for x in values))
        check(mae, r["MAE"])
        check(rmse, r["RMSE"])
        city[key[:-1]].append((mae, rmse))
    overall = defaultdict(list)
    for r in rows(folder / "city_year_summary.csv"):
        key = tuple(r[k] for k in ("model", "budget", "city", "year"))
        metrics = tuple(map(mean, zip(*city.pop(key))))
        check(metrics[0], r["MAE"])
        check(metrics[1], r["RMSE"])
        overall[key[:2]].append(metrics)
    for r in rows(folder / "macro_summary.csv"):
        values = overall.pop((r["model"], r["budget"]))
        mae, rmse = map(mean, zip(*values))
        check(mae, r["macro_city_year_MAE"])
        check(rmse, r["macro_city_year_RMSE"])
    if errors or city or overall or not seen:
        raise ValueError("Incomplete summary coverage")
    print(study, len(seen), "predictions verified")
