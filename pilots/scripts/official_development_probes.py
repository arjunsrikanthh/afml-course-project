#!/usr/bin/env python3
"""Bounded development-only direct AQI Ridge probes on the official snapshot.

All source labels and input series are filtered to dates through 2023-12-31
before AQI values are parsed or any model windows are constructed. This is
exploratory development evidence, not a final or untouched evaluation.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/official/normalized/station_day_aqi.csv"
OUT = ROOT / "results/official_eda_2026_11_01/development_probes"
CUTOFF = date(2023, 12, 31)
TARGETS = ("Delhi", "Bengaluru", "Kolkata")
DONORS = ("Chennai", "Hyderabad", "Lucknow", "Patna")
ORIGINS = tuple(date.fromisoformat(v) for v in (
    "2022-04-01", "2022-07-01", "2022-10-01",
    "2023-04-01", "2023-07-01", "2023-10-01",
))
BUDGETS = (30, 90)
HORIZONS = (1, 2, 3)
TEST_ISSUE_DAYS = 28
MIN_TEST_DATES = 10
MIN_DONOR_WINDOWS = 100
MAX_WINDOWS_PER_DONOR_CITY = 900
RIDGE_ALPHA = 10.0
LAGS = 7


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def freeze_config(source_hash: str) -> str:
    config = {
        "purpose": "exploratory development-only simple-model probe; not final evaluation",
        "input": {
            "path": "data/official/normalized/station_day_aqi.csv",
            "sha256_before_run": source_hash,
            "date_cutoff_inclusive": CUTOFF.isoformat(),
            "filter_order": "discard dates after cutoff before parsing AQI or building city series/windows",
            "target_cities": list(TARGETS),
            "donor_cities": list(DONORS),
            "target_cities_excluded_from_donors": True,
        },
        "evaluation": {
            "origins": [d.isoformat() for d in ORIGINS],
            "issue_dates_per_origin": TEST_ISSUE_DAYS,
            "issue_window": "origin date inclusive through origin+27 days inclusive",
            "horizons_days": list(HORIZONS),
            "required_consecutive_inputs_through_issue": LAGS,
            "required_observed_target_label": True,
            "minimum_shared_issue_dates_per_city_origin_budget_horizon": MIN_TEST_DATES,
            "metric_grain": "city-origin-budget-horizon-method; MAE and RMSE within matched issue dates",
        },
        "training": {
            "budgets_valid_windows": list(BUDGETS),
            "selection": "latest N valid direct-horizon windows whose target label is strictly before first issue date",
            "validation_windows": 0,
            "target_tuning": False,
            "donor_max_valid_windows_per_city": MAX_WINDOWS_PER_DONOR_CITY,
            "minimum_pooled_donor_valid_windows": MIN_DONOR_WINDOWS,
            "donor_selection": "latest valid windows per donor city before first issue date, independently capped per horizon",
            "calendar_gap_rule": "each window requires seven consecutive observed AQI values ending at issue date; target label at issue+h must be observed",
            "training_and_calibration_labels_strictly_before_first_issue_date": True,
        },
        "models": {
            "persistence": "prediction equals observed AQI at issue date",
            "local_latest_ridge": "direct AQI target; issue-day AQI plus sin/cos of target-date day-of-year",
            "local_seven_lag_ridge": "direct AQI target; seven observed lags ending on issue date plus sin/cos of target-date day-of-year",
            "donor_pooled_ridge": "pooled donor-city Ridge predicts direct-horizon residual actual(issue+h)-AQI(issue) from seven lags plus target-date sin/cos; add prediction to persistence",
            "donor_pooled_ridge_target_bias_calibrated": "same donor model plus mean target-city residual error on the same latest N historical valid windows",
            "standardization": "StandardScaler fitted only on each model's training features",
            "ridge_alpha": RIDGE_ALPHA,
            "randomness": "none",
        },
        "aggregation": {
            "case_metrics": "equal issue-date metric within each city-origin-budget-horizon-method case",
            "city_origin_summary": "unweighted average of available horizon-level case metrics, kept separate by budget",
            "city_budget_summary": "unweighted average of available origin-horizon case metrics, kept separate by budget",
            "pooled_days": False,
            "repeat_handling": "persistence and uncalibrated pooled donor predictions repeat across budgets; budget-specific rows are not independent replicates and are not combined across budgets",
        },
    }
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    config_hash = hashlib.sha256(canonical).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "config_frozen.json", {"config": config, "config_sha256": config_hash})
    (OUT / "config.sha256").write_text(f"{config_hash}  config_frozen.json config payload\n", encoding="utf-8")
    return config_hash


def load_series_before_cutoff(path: Path) -> tuple[dict[str, dict[date, float]], int, int]:
    """Stream rows; ignore non-study cities and future dates before reading AQI."""
    series: dict[str, dict[date, float]] = defaultdict(dict)
    accepted_rows = 0
    ignored_future_rows = 0
    allowed = set(TARGETS) | set(DONORS)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            city = row["city"].strip()
            if city not in allowed:
                continue
            day = date.fromisoformat(row["date"])
            if day > CUTOFF:
                ignored_future_rows += 1
                continue
            raw_aqi = row["aqi"].strip()
            if not raw_aqi:
                continue
            if day in series[city]:
                raise ValueError(f"duplicate city/date row: {city} {day}")
            series[city][day] = float(raw_aqi)
            accepted_rows += 1
    if not set(TARGETS + DONORS).issubset(series):
        raise ValueError(f"missing required city series: {sorted((set(TARGETS) | set(DONORS)) - set(series))}")
    assert set(TARGETS).isdisjoint(DONORS)
    return dict(series), accepted_rows, ignored_future_rows


def calendar_features(target_day: date) -> tuple[float, float]:
    phase = 2.0 * math.pi * (target_day.timetuple().tm_yday - 1) / 365.2425
    return math.sin(phase), math.cos(phase)


def valid_windows(series: dict[date, float], horizon: int) -> list[dict]:
    windows: list[dict] = []
    for issue_day in sorted(series):
        target_day = issue_day + timedelta(days=horizon)
        if target_day > CUTOFF or target_day not in series:
            continue
        input_days = [issue_day - timedelta(days=i) for i in range(LAGS)]
        if not all(d in series for d in input_days):
            continue
        # Most recent first, matching issue-date persistence and seven-day lag descriptions.
        lag_values = [series[d] for d in input_days]
        sin_day, cos_day = calendar_features(target_day)
        windows.append({
            "issue_date": issue_day,
            "target_date": target_day,
            "issue_aqi": series[issue_day],
            "actual": series[target_day],
            "lags": np.asarray(lag_values, dtype=float),
            "latest_features": np.asarray([series[issue_day], sin_day, cos_day], dtype=float),
            "lag_features": np.asarray(lag_values + [sin_day, cos_day], dtype=float),
            "input_start": input_days[-1],
            "input_end": input_days[0],
        })
    return windows


def fit_ridge(features: list[np.ndarray], values: list[float]):
    model = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
    model.fit(np.vstack(features), np.asarray(values, dtype=float))
    return model


def span_record(scope: str, city: str, origin: date, budget: int | str, horizon: int,
                windows: list[dict], role: str) -> dict:
    labels = [w["target_date"] for w in windows]
    inputs = [w["input_start"] for w in windows]
    all_days = set(labels)
    for window in windows:
        day = window["input_start"]
        while day <= window["input_end"]:
            all_days.add(day)
            day += timedelta(days=1)
    first_label = min(labels) if labels else None
    last_label = max(labels) if labels else None
    earliest_input = min(inputs) if inputs else None
    return {
        "scope": scope, "city": city, "origin_date": origin.isoformat(),
        "budget_windows": budget, "horizon_days": horizon, "window_role": role,
        "window_count": len(windows),
        "first_label_date": first_label.isoformat() if first_label else "",
        "last_label_date": last_label.isoformat() if last_label else "",
        "label_calendar_span_days": (last_label - first_label).days + 1 if labels else 0,
        "earliest_input_date": earliest_input.isoformat() if earliest_input else "",
        "input_to_last_label_calendar_span_days": (last_label - earliest_input).days + 1 if labels else 0,
        "distinct_input_and_label_dates": len(all_days),
        "validation_window_count": 0,
    }


def mean_or_empty(values: list[float]) -> float | str:
    return float(mean(values)) if values else ""


def main() -> None:
    source_hash_before = sha256(DATA)
    config_hash = freeze_config(source_hash_before)
    # No source values are parsed into model series until the frozen config exists.
    series, accepted_rows, ignored_future_rows = load_series_before_cutoff(DATA)

    by_city_horizon = {
        (city, horizon): valid_windows(city_series, horizon)
        for city, city_series in series.items()
        for horizon in HORIZONS
    }
    predictions: list[dict] = []
    case_metrics: list[dict] = []
    coverage: list[dict] = []
    skips: list[dict] = []
    spans: list[dict] = []

    for target_city in TARGETS:
        for origin in ORIGINS:
            issue_stop = origin + timedelta(days=TEST_ISSUE_DAYS - 1)
            for budget in BUDGETS:
                for horizon in HORIZONS:
                    test_start = origin
                    test_stop = issue_stop
                    eligible = [
                        w for w in by_city_horizon[(target_city, horizon)]
                        if test_start <= w["issue_date"] <= test_stop
                    ]
                    target_train_all = [
                        w for w in by_city_horizon[(target_city, horizon)]
                        if w["target_date"] < origin
                    ]
                    target_train = target_train_all[-budget:]
                    donors_by_city: dict[str, list[dict]] = {}
                    for donor_city in DONORS:
                        candidates = [
                            w for w in by_city_horizon[(donor_city, horizon)]
                            if w["target_date"] < origin
                        ]
                        donors_by_city[donor_city] = candidates[-MAX_WINDOWS_PER_DONOR_CITY:]
                    donor_windows = [w for city in DONORS for w in donors_by_city[city]]

                    # Record budget and donor spans for scored and skipped cases alike.
                    spans.append(span_record("target", target_city, origin, budget, horizon,
                                             target_train, "fit; also used for target residual calibration"))
                    for donor_city in DONORS:
                        spans.append(span_record("donor", donor_city, origin, budget, horizon,
                                                 donors_by_city[donor_city], "pooled donor model fit"))
                    spans.append(span_record("donor_pooled", "ALL_DONORS", origin, budget, horizon,
                                             donor_windows, "pooled donor model fit; capped per donor city"))

                    coverage.append({
                        "city": target_city, "origin_date": origin.isoformat(),
                        "issue_window_start": origin.isoformat(), "issue_window_end": issue_stop.isoformat(),
                        "budget_windows": budget, "horizon_days": horizon,
                        "eligible_shared_issue_dates": len(eligible),
                        "first_eligible_issue_date": eligible[0]["issue_date"].isoformat() if eligible else "",
                        "last_eligible_issue_date": eligible[-1]["issue_date"].isoformat() if eligible else "",
                        "first_test_target_date": eligible[0]["target_date"].isoformat() if eligible else "",
                        "last_test_target_date": eligible[-1]["target_date"].isoformat() if eligible else "",
                        "target_budget_windows_available": len(target_train),
                        "target_budget_first_label": target_train[0]["target_date"].isoformat() if target_train else "",
                        "target_budget_last_label": target_train[-1]["target_date"].isoformat() if target_train else "",
                        "pooled_donor_windows": len(donor_windows),
                        "donor_city_windows": json.dumps({c: len(donors_by_city[c]) for c in DONORS}, sort_keys=True),
                    })

                    case = f"{target_city}|{origin.isoformat()}|{budget}|h{horizon}"
                    if len(eligible) < MIN_TEST_DATES:
                        skips.append({"case_id": case, "city": target_city, "origin_date": origin.isoformat(),
                                      "budget_windows": budget, "horizon_days": horizon,
                                      "reason": "fewer_than_10_shared_eligible_issue_dates", "count": len(eligible)})
                        continue
                    if len(target_train) < budget:
                        skips.append({"case_id": case, "city": target_city, "origin_date": origin.isoformat(),
                                      "budget_windows": budget, "horizon_days": horizon,
                                      "reason": "target_training_budget_not_satisfied", "count": len(target_train)})
                        continue
                    if len(donor_windows) < MIN_DONOR_WINDOWS:
                        skips.append({"case_id": case, "city": target_city, "origin_date": origin.isoformat(),
                                      "budget_windows": budget, "horizon_days": horizon,
                                      "reason": "pooled_donor_windows_below_100", "count": len(donor_windows)})
                        continue

                    local_latest = fit_ridge(
                        [w["latest_features"] for w in target_train],
                        [w["actual"] for w in target_train],
                    )
                    local_lags = fit_ridge(
                        [w["lag_features"] for w in target_train],
                        [w["actual"] for w in target_train],
                    )
                    donor_model = fit_ridge(
                        [w["lag_features"] for w in donor_windows],
                        [w["actual"] - w["issue_aqi"] for w in donor_windows],
                    )
                    donor_fit_last = max(w["target_date"] for w in donor_windows)
                    target_fit_last = max(w["target_date"] for w in target_train)
                    target_residuals = [
                        w["actual"] - (w["issue_aqi"] + float(donor_model.predict(w["lag_features"].reshape(1, -1))[0]))
                        for w in target_train
                    ]
                    target_bias = float(mean(target_residuals))
                    methods = {
                        "persistence": {"predict": lambda w: w["issue_aqi"], "fit_last": None},
                        "local_latest_ridge": {"predict": lambda w, m=local_latest: float(m.predict(w["latest_features"].reshape(1, -1))[0]), "fit_last": target_fit_last},
                        "local_seven_lag_ridge": {"predict": lambda w, m=local_lags: float(m.predict(w["lag_features"].reshape(1, -1))[0]), "fit_last": target_fit_last},
                        "donor_pooled_ridge": {"predict": lambda w, m=donor_model: w["issue_aqi"] + float(m.predict(w["lag_features"].reshape(1, -1))[0]), "fit_last": donor_fit_last},
                        "donor_pooled_ridge_target_bias_calibrated": {"predict": lambda w, m=donor_model, b=target_bias: w["issue_aqi"] + float(m.predict(w["lag_features"].reshape(1, -1))[0]) + b, "fit_last": max(donor_fit_last, target_fit_last)},
                    }
                    method_scores: dict[str, list[float]] = defaultdict(list)
                    method_squared: dict[str, list[float]] = defaultdict(list)
                    for w in eligible:
                        for method, spec in methods.items():
                            prediction = float(spec["predict"](w))
                            error = prediction - w["actual"]
                            if not math.isfinite(prediction):
                                raise ValueError(f"non-finite prediction in {case} / {method}")
                            method_scores[method].append(abs(error))
                            method_squared[method].append(error * error)
                            predictions.append({
                                "city": target_city, "origin_date": origin.isoformat(),
                                "budget_windows": budget, "horizon_days": horizon,
                                "issue_date": w["issue_date"].isoformat(),
                                "target_date": w["target_date"].isoformat(),
                                "actual": w["actual"], "method": method,
                                "prediction": prediction,
                                "max_fit_label_date": spec["fit_last"].isoformat() if spec["fit_last"] else "",
                                "donor_max_fit_label_date": donor_fit_last.isoformat() if method.startswith("donor_") else "",
                                "target_fit_or_calibration_max_label_date": target_fit_last.isoformat() if method in ("local_latest_ridge", "local_seven_lag_ridge", "donor_pooled_ridge_target_bias_calibrated") else "",
                                "target_bias_calibration": target_bias if method == "donor_pooled_ridge_target_bias_calibrated" else "",
                                "max_input_date": w["input_end"].isoformat(),
                                "min_input_date": w["input_start"].isoformat(),
                                "fit_windows": budget if method.startswith("local_") else (len(donor_windows) if method.startswith("donor_") else 0),
                                "target_calibration_windows": budget if method == "donor_pooled_ridge_target_bias_calibrated" else 0,
                                "pooled_donor_windows": len(donor_windows) if method.startswith("donor_") else 0,
                            })
                    for method in methods:
                        mae = float(mean(method_scores[method]))
                        rmse = math.sqrt(float(mean(method_squared[method])))
                        case_metrics.append({
                            "city": target_city, "origin_date": origin.isoformat(),
                            "budget_windows": budget, "horizon_days": horizon,
                            "method": method, "n_test_dates": len(eligible),
                            "first_issue_date": eligible[0]["issue_date"].isoformat(),
                            "last_issue_date": eligible[-1]["issue_date"].isoformat(),
                            "first_target_date": eligible[0]["target_date"].isoformat(),
                            "last_target_date": eligible[-1]["target_date"].isoformat(),
                            "fit_windows": budget if method.startswith("local_") else (len(donor_windows) if method.startswith("donor_") else 0),
                            "target_calibration_windows": budget if method == "donor_pooled_ridge_target_bias_calibrated" else 0,
                            "pooled_donor_windows": len(donor_windows) if method.startswith("donor_") else 0,
                            "MAE": mae, "RMSE": rmse,
                        })

    write_csv(OUT / "daily_predictions.csv", predictions)
    write_csv(OUT / "case_metrics.csv", case_metrics)
    write_csv(OUT / "case_coverage.csv", coverage)
    write_csv(OUT / "skipped_cases.csv", skips)
    write_csv(OUT / "training_spans.csv", spans)

    # Summaries average case metrics equally; dates are never pooled across cases.
    by_city_origin: dict[tuple, list[dict]] = defaultdict(list)
    by_city_budget: dict[tuple, list[dict]] = defaultdict(list)
    for row in case_metrics:
        by_city_origin[(row["city"], row["origin_date"], row["budget_windows"], row["method"])].append(row)
        by_city_budget[(row["city"], row["budget_windows"], row["method"])].append(row)
    origin_summary = []
    for (city, origin, budget, method), rows in sorted(by_city_origin.items()):
        origin_summary.append({
            "city": city, "origin_date": origin, "budget_windows": budget, "method": method,
            "available_horizons": len(rows),
            "equal_horizon_mean_case_MAE": mean_or_empty([float(r["MAE"]) for r in rows]),
            "equal_horizon_mean_case_RMSE": mean_or_empty([float(r["RMSE"]) for r in rows]),
            "mean_test_dates_per_horizon": mean_or_empty([float(r["n_test_dates"]) for r in rows]),
        })
    budget_summary = []
    for (city, budget, method), rows in sorted(by_city_budget.items()):
        budget_summary.append({
            "city": city, "budget_windows": budget, "method": method,
            "available_origin_horizon_cases": len(rows),
            "equal_case_mean_MAE": mean_or_empty([float(r["MAE"]) for r in rows]),
            "equal_case_mean_RMSE": mean_or_empty([float(r["RMSE"]) for r in rows]),
            "mean_test_dates_per_case": mean_or_empty([float(r["n_test_dates"]) for r in rows]),
            "aggregation_note": "unweighted over available origin-horizon case metrics; budgets remain separate",
        })
    write_csv(OUT / "summary_by_city_origin.csv", origin_summary)
    write_csv(OUT / "summary_by_city_budget.csv", budget_summary)

    # Independent validations over saved-grain values and source chronology.
    before_prediction_count = len(predictions)
    key_methods: dict[tuple, set[str]] = defaultdict(set)
    key_dates: dict[tuple, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    recomputed_abs: dict[tuple, list[float]] = defaultdict(list)
    recomputed_sq: dict[tuple, list[float]] = defaultdict(list)
    prediction_counts: dict[tuple, int] = defaultdict(int)
    prediction_keys: set[tuple] = set()
    duplicate_prediction_rows = 0
    truth_mismatches = 0
    chronology_violations = 0
    horizon_violations = 0
    input_gap_violations = 0
    for p in predictions:
        key = (p["city"], p["origin_date"], p["budget_windows"], p["horizon_days"])
        key_methods[key].add(p["method"])
        key_dates[key][p["method"]].add(p["issue_date"])
        pred_key = key + (p["method"], p["issue_date"])
        if pred_key in prediction_keys:
            duplicate_prediction_rows += 1
        prediction_keys.add(pred_key)
        issue_day = date.fromisoformat(p["issue_date"])
        target_day = date.fromisoformat(p["target_date"])
        if target_day != issue_day + timedelta(days=int(p["horizon_days"])):
            horizon_violations += 1
        if target_day > CUTOFF or issue_day > CUTOFF:
            chronology_violations += 1
        if abs(float(p["actual"]) - series[p["city"]][target_day]) > 1e-12:
            truth_mismatches += 1
        min_input = date.fromisoformat(p["min_input_date"])
        max_input = date.fromisoformat(p["max_input_date"])
        if max_input != issue_day or min_input != issue_day - timedelta(days=LAGS - 1):
            input_gap_violations += 1
        if p["max_fit_label_date"] and date.fromisoformat(p["max_fit_label_date"]) >= date.fromisoformat(p["origin_date"]):
            chronology_violations += 1
        error = float(p["prediction"]) - float(p["actual"])
        score_key = key + (p["method"],)
        recomputed_abs[score_key].append(abs(error))
        recomputed_sq[score_key].append(error * error)
        prediction_counts[score_key] += 1
    matched_date_failures = 0
    for key, method_set in key_methods.items():
        if method_set != {"persistence", "local_latest_ridge", "local_seven_lag_ridge", "donor_pooled_ridge", "donor_pooled_ridge_target_bias_calibrated"}:
            matched_date_failures += 1
        date_sets = list(key_dates[key].values())
        if date_sets and any(ds != date_sets[0] for ds in date_sets[1:]):
            matched_date_failures += 1
    max_mae_difference = 0.0
    max_rmse_difference = 0.0
    metric_duplicate_rows = 0
    metric_rows: dict[tuple, dict] = {}
    for metric in case_metrics:
        key = (metric["city"], metric["origin_date"], metric["budget_windows"], metric["horizon_days"], metric["method"])
        if key in metric_rows:
            metric_duplicate_rows += 1
        metric_rows[key] = metric
    metric_count_mismatches = 0
    for key, abs_errors in recomputed_abs.items():
        if key not in metric_rows:
            max_mae_difference = float("inf")
            max_rmse_difference = float("inf")
            break
        metric = metric_rows[key]
        expected_mae = float(mean(abs_errors))
        expected_rmse = math.sqrt(float(mean(recomputed_sq[key])))
        max_mae_difference = max(max_mae_difference, abs(float(metric["MAE"]) - expected_mae))
        max_rmse_difference = max(max_rmse_difference, abs(float(metric["RMSE"]) - expected_rmse))
        if int(metric["n_test_dates"]) != prediction_counts[key]:
            metric_count_mismatches += 1
    source_hash_after = sha256(DATA)
    max_loaded_date = max(day for city_series in series.values() for day in city_series)
    verification = {
        "status": "exploratory development-only probe; not final evaluation",
        "config_sha256_payload": config_hash,
        "source_sha256_before": source_hash_before,
        "source_sha256_after": source_hash_after,
        "source_unchanged": source_hash_before == source_hash_after,
        "accepted_target_and_donor_rows_through_cutoff": accepted_rows,
        "ignored_future_rows_without_parsing_aqi": ignored_future_rows,
        "max_loaded_series_date": max_loaded_date.isoformat(),
        "no_2024_or_later_values_in_model_series": max_loaded_date <= CUTOFF,
        "prediction_rows": before_prediction_count,
        "case_metric_rows": len(case_metrics),
        "coverage_rows": len(coverage),
        "skipped_case_rows": len(skips),
        "training_span_rows": len(spans),
        "truth_mismatches": truth_mismatches,
        "chronology_violations": chronology_violations,
        "horizon_violations": horizon_violations,
        "seven_consecutive_input_violations": input_gap_violations,
        "matched_method_or_date_failures": matched_date_failures,
        "duplicate_prediction_rows": duplicate_prediction_rows,
        "duplicate_case_metric_rows": metric_duplicate_rows,
        "prediction_to_metric_count_mismatches": metric_count_mismatches,
        "max_recomputed_MAE_difference": max_mae_difference,
        "max_recomputed_RMSE_difference": max_rmse_difference,
        "finite_predictions": all(math.isfinite(float(p["prediction"])) for p in predictions),
        "checks_pass": all([
            source_hash_before == source_hash_after,
            max_loaded_date <= CUTOFF,
            truth_mismatches == 0,
            chronology_violations == 0,
            horizon_violations == 0,
            input_gap_violations == 0,
            matched_date_failures == 0,
            duplicate_prediction_rows == 0,
            metric_duplicate_rows == 0,
            metric_count_mismatches == 0,
            max_mae_difference < 1e-10,
            max_rmse_difference < 1e-10,
            all(math.isfinite(float(p["prediction"])) for p in predictions),
        ]),
        "note": "Every method uses the same eligible issue dates within each scored case; summaries average case metrics rather than pooling days. Repeated budget-independent rows are not combined across budgets.",
    }
    write_json(OUT / "verification.json", verification)
    if not verification["checks_pass"]:
        raise RuntimeError(f"verification failed: {json.dumps(verification, sort_keys=True)}")
    print(json.dumps(verification, indent=2, sort_keys=True))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
