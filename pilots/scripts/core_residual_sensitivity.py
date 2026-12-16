#!/usr/bin/env python3
"""Small chronological official station-AQI benchmark (2024 and 2025).

Input is normalized from official annual CPCB station xlsx exports by
scripts/ingest_official_aqi.py (maintained by the data-audit task).
Each target D is 16:00 daily station AQI; inputs use only D-7 through D-1.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, math, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/official/normalized/station_day_aqi.csv"
OUT = ROOT / "results/core_residual_sensitivity"
CONFIG_PATH = OUT / "config_frozen.json"
TARGETS = ["Delhi", "Bengaluru", "Kolkata"]
DONORS = ["Chennai", "Hyderabad", "Lucknow", "Patna"]
YEARS = [2024, 2025]
BUDGETS = [30, 90]
SEEDS = [17, 29, 43]
LAGS = 7
MIN_EPOCHS = 20
RIDGE_ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 1000000.0]
BOOST_CONFIGS = [
    {"max_leaf_nodes": leaves, "l2_regularization": l2, "max_iter": iters,
     "learning_rate": 0.05, "min_samples_leaf": 5}
    for leaves in (3, 7) for l2 in (1.0, 10.0) for iters in (30, 80)
]

torch.set_num_threads(2)

class GRUForecaster(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.gru = nn.GRU(input_size=3, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)
    def forward(self, x):
        return x[:, -1, 0] + self.head(self.gru(x)[0][:, -1]).squeeze(-1)

def seed_all(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)

def normalize_city(x: str) -> str:
    key = " ".join(str(x).strip().casefold().replace("_", " ").split())
    aliases = {"bangalore": "Bengaluru", "bengaluru": "Bengaluru"}
    canonical = {c.casefold(): c for c in TARGETS + DONORS}
    if key in aliases: return aliases[key]
    return canonical.get(key, str(x).strip())

def load_data(path: Path):
    d = pd.read_csv(path, low_memory=False)
    required = {"site_id", "station_name", "city", "date", "aqi", "frequency", "source_year", "source_filename", "source_sha256"}
    missing = required - set(d.columns)
    if missing: raise ValueError(f"Normalized official CSV missing columns: {sorted(missing)}")
    d["city"] = d.city.map(normalize_city)
    d["station_name"] = d.station_name.fillna("").astype(str).str.strip()
    d["site_id"] = d.site_id.fillna("").astype(str).str.strip()
    d["date"] = pd.to_datetime(d.date, errors="coerce").dt.normalize()
    d["aqi"] = pd.to_numeric(d.aqi, errors="coerce")
    d = d[d.date.notna() & d.aqi.between(0, 500) & d.city.isin(TARGETS + DONORS)].copy()
    # Composite identity prevents accidental ID reuse from merging stations.
    d["station_key"] = d.city + " | " + d.site_id + " | " + d.station_name
    dup = d.duplicated(["station_key", "date"], keep=False)
    if dup.any():
        conflicts = d.loc[dup].groupby(["station_key", "date"]).aqi.nunique()
        if (conflicts > 1).any():
            raise ValueError(f"Conflicting repeated site/date rows: {int((conflicts>1).sum())}")
        d = d.drop_duplicates(["station_key", "date"], keep="first")
    d = d.sort_values(["city", "station_key", "date"])
    return d

def build_series(d):
    series, names = {}, {}
    for key, g in d.groupby("station_key", sort=False):
        city = str(g.city.iloc[0])
        series[key] = pd.Series(g.aqi.to_numpy(float), index=pd.DatetimeIndex(g.date)).sort_index()
        names[key] = {"city": city, "site_id": str(g.site_id.iloc[0]), "station_name": str(g.station_name.iloc[0])}
    return series, names

def choose_targets(d, names):
    # Freeze target station choice using only rows dated before either test year.
    pre = d[d.date < "2024-01-01"].groupby("station_key").date.nunique()
    selected = {}
    for city in TARGETS:
        candidates = [k for k, meta in names.items() if meta["city"] == city and int(pre.get(k, 0)) >= 90]
        if not candidates: raise ValueError(f"No pre-2024 target station with >=90 dates in {city}")
        selected[city] = max(candidates, key=lambda k: (int(pre.get(k, 0)), k))
    return selected

def make_row(s, station_key, day):
    ser = s[station_key]
    lag_dates = pd.date_range(day - pd.Timedelta(days=LAGS), periods=LAGS, freq="D")
    vals = ser.reindex(lag_dates)
    y = ser.get(day, np.nan)
    if pd.isna(y) or vals.isna().any(): return None
    # The GRU sees seven time steps; each step contains AQI and that lag's calendar phase.
    lags = vals.to_numpy(float) / 500.0
    cyc = []
    for lag_date in lag_dates:
        doy = lag_date.day_of_year
        cyc.append([math.sin(2 * math.pi * doy / 365.25), math.cos(2 * math.pi * doy / 365.25)])
    x = np.column_stack([lags, np.asarray(cyc, dtype=float)]).astype(np.float32)
    return {"target_date": day, "issue_date": day - pd.Timedelta(days=1),
            "x": x, "y": float(y) / 500.0,
            "last": float(lags[-1]), "weekly": float(lags[0])}

def collect(s, station_key, start, end):
    return [r for day in pd.date_range(start, end, freq="D")
            if (r := make_row(s, station_key, day)) is not None]

def collect_donors(s, names, cutoff):
    start = pd.Timestamp("2020-01-08")
    eligible = []
    for key, meta in names.items():
        if meta["city"] not in DONORS: continue
        rows = collect(s, key, start, cutoff)
        if len(rows) >= 90:
            for row in rows:
                row["donor_city"] = meta["city"]
                row["donor_station_key"] = key
            eligible.extend(rows[-900:])
    if not eligible: return [], [], None, {}
    unique_dates = sorted({r["target_date"] for r in eligible})
    val_start = unique_dates[max(1, int(len(unique_dates) * 0.8))]
    tr = [r for r in eligible if r["target_date"] < val_start]
    va = [r for r in eligible if r["target_date"] >= val_start]
    return tr, va, val_start, {c: sum(names.get(k, {}).get("city") == c for k in names) for c in DONORS}

def arrays(rows):
    return (np.stack([r["x"] for r in rows]).astype(np.float32),
            np.asarray([r["y"] for r in rows], dtype=np.float32))

def feature_matrix(rows):
    return np.stack([r["x"].reshape(-1) for r in rows]).astype(np.float32)

def fit_gru(model, train, val, run_seed, max_epochs=100, patience=12, batch=32, min_epochs=MIN_EPOCHS):
    tx, ty = arrays(train); vx, vy = arrays(val)
    seed_all(run_seed)
    ds = TensorDataset(torch.from_numpy(tx), torch.from_numpy(ty))
    loader = DataLoader(ds, batch_size=batch, shuffle=True, generator=torch.Generator().manual_seed(run_seed))
    opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0002)
    best, best_state, best_epoch, stale = float("inf"), None, 0, 0
    vt = torch.from_numpy(vx); vy_t = torch.from_numpy(vy)
    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            loss = torch.square(model(xb) - yb).mean()
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            # Post-hoc correction: select checkpoints on raw (unclipped) validation AQI MAE.
            val_mae = float(torch.abs(model(vt) - vy_t).mean().item() * 500)
        if val_mae < best - 1e-7:
            best, best_epoch, stale = val_mae, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience and epoch >= min_epochs: break
    if best_state is None: raise RuntimeError("No best GRU state")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        train_raw = model(torch.from_numpy(tx)).numpy() * 500.0
        val_raw = model(vt).numpy() * 500.0
        train_pred = np.clip(train_raw,0,500); val_pred=np.clip(val_raw,0,500)
    train_actual = ty * 500.0; val_actual = vy * 500.0
    diagnostics = {"best_epoch": best_epoch, "validation_MAE_unclipped": best,
                   "validation_MAE_clipped": float(mean_absolute_error(val_actual,val_pred)),
                   "train_MAE_at_best_epoch_unclipped": float(mean_absolute_error(train_actual, train_raw)),
                   "train_MAE_at_best_epoch_clipped": float(mean_absolute_error(train_actual, train_pred)),
                   "train_prediction_min_unclipped": float(train_raw.min()), "train_prediction_max_unclipped": float(train_raw.max()),
                   "validation_prediction_min_unclipped": float(val_raw.min()), "validation_prediction_max_unclipped": float(val_raw.max()),
                   "train_prediction_min": float(train_pred.min()), "train_prediction_max": float(train_pred.max()),
                   "train_target_min": float(train_actual.min()), "train_target_max": float(train_actual.max()),
                   "validation_prediction_min": float(val_pred.min()), "validation_prediction_max": float(val_pred.max()),
                   "validation_target_min": float(val_actual.min()), "validation_target_max": float(val_actual.max()),
                   "epochs_run": epoch, "train_rows": len(train), "validation_rows": len(val)}
    return model, diagnostics

def predict_gru(model, rows):
    model.eval()
    with torch.no_grad():
        x, _ = arrays(rows)
        return np.clip(model(torch.from_numpy(x)).numpy(), 0, 1) * 500.0

def score(y, pred):
    return {"MAE": float(mean_absolute_error(y, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y, pred)))}

def fit_ridge(train, val, test, residual=False):
    Xtr = feature_matrix(train); Xv = feature_matrix(val); Xt = feature_matrix(test)
    ytr = np.asarray([r["y"] for r in train]); yv = np.asarray([r["y"] for r in val])
    base_tr = np.asarray([r["last"] for r in train]); base_v = np.asarray([r["last"] for r in val]); base_t = np.asarray([r["last"] for r in test])
    fit_y = ytr - base_tr if residual else ytr
    best = None
    for alpha in RIDGE_ALPHAS:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(Xtr, fit_y)
        pv = model.predict(Xv) + base_v if residual else model.predict(Xv)
        pv = np.clip(pv, 0, 1)
        key = (mean_absolute_error(yv * 500, pv * 500), alpha)
        if best is None or key < best[0]: best = (key, alpha)
    # Re-use the 80% fit subset after validation chooses alpha; do not refit on validation labels.
    final = make_pipeline(StandardScaler(), Ridge(alpha=best[1])).fit(Xtr, fit_y)
    pred = final.predict(Xt) + base_t if residual else final.predict(Xt)
    return np.clip(pred, 0, 1) * 500, {"alpha": best[1], "validation_MAE": float(best[0][0]), "residual": residual}

def fit_boost(train, val, test):
    Xtr = feature_matrix(train); Xv = feature_matrix(val); Xt = feature_matrix(test)
    ytr = np.asarray([r["y"] for r in train]); yv = np.asarray([r["y"] for r in val])
    best = None
    for cfg in BOOST_CONFIGS:
        model = HistGradientBoostingRegressor(random_state=0, **cfg).fit(Xtr, ytr)
        pv = np.clip(model.predict(Xv), 0, 1)
        key = (mean_absolute_error(yv * 500, pv * 500), json.dumps(cfg, sort_keys=True))
        if best is None or key < best[0]: best = (key, cfg)
    final = HistGradientBoostingRegressor(random_state=0, **best[1]).fit(Xtr, ytr)
    return np.clip(final.predict(Xt), 0, 1) * 500, {"config": best[1], "validation_MAE": float(best[0][0])}

def append_predictions(predictions, metrics, choices, *, year, city, station, model_name, budget, seed, test, pred, n_train, n_val, choice=None, target_labels_used=None):
    y = np.asarray([r["y"] for r in test]) * 500.0
    s = score(y, pred)
    metrics.append({"year":year,"city":city,"station_key":station,"model":model_name,"budget":budget,
                    "seed":seed,"target_labels_used":target_labels_used if target_labels_used is not None else budget,
                    "n_train":n_train,"n_validation":n_val,"n_test":len(test),
                    "actual_min":float(np.min(y)),"actual_max":float(np.max(y)),
                    "prediction_min":float(np.min(pred)),"prediction_max":float(np.max(pred)),**s})
    if choice is not None:
        choices.append({"year":year,"city":city,"station_key":station,"model":model_name,"budget":budget,"seed":seed,**choice})
    for i, row in enumerate(test):
        predictions.append({"year":year,"city":city,"station_key":station,"model":model_name,"budget":budget,"seed":seed,
                            "issue_date":row["issue_date"].date().isoformat(),"target_date":row["target_date"].date().isoformat(),
                            "actual":float(y[i]),"prediction":float(pred[i])})

def run(path=DATA):
    t0=time.time(); OUT.mkdir(parents=True,exist_ok=True); (OUT/"checkpoints").mkdir(exist_ok=True)
    file_hash=hashlib.sha256(path.read_bytes()).hexdigest()
    code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if not CONFIG_PATH.exists(): raise RuntimeError("Frozen config missing; run with --freeze-config before the experiment")
    frozen=json.loads(CONFIG_PATH.read_text())
    if frozen["normalized_data_sha256"] != file_hash: raise RuntimeError("Input CSV differs from frozen experiment config")
    if frozen["runner_sha256"] != code_hash: raise RuntimeError("Runner source differs from frozen experiment config")
    frozen_body={k:v for k,v in frozen.items() if k!="config_sha256"}
    frozen_hash=hashlib.sha256(json.dumps(frozen_body,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    if frozen["config_sha256"] != frozen_hash: raise RuntimeError("Frozen config checksum mismatch")
    d=load_data(path); series,names=build_series(d); targets=choose_targets(d,names)
    metrics=[]; predictions=[]; choices=[]; manifest_rows=[]; skipped=[]; pretrain_meta=[]
    donor_only=[]
    for year in YEARS:
        # Test starts Aug 1, issue date Jul 31; fit and donor labels must precede that issue date.
        cutoff=pd.Timestamp(f"{year}-07-30")
        dtr,dva,val_start,donor_station_counts=collect_donors(series,names,cutoff)
        pretraining_available = len(dtr)>=500 and len(dva)>=100
        if pretraining_available:
            assert val_start is not None and max(r["target_date"] for r in dtr) < min(r["target_date"] for r in dva)
            assert max(r["target_date"] for r in dtr+dva) <= cutoff
            assert all(r["donor_city"] in DONORS and r["donor_city"] not in TARGETS for r in dtr+dva)
        else:
            pretrain_meta.append({"year":year,"status":"unavailable: insufficient direct official donor-city windows",
                                  "fit_windows":len(dtr),"validation_windows":len(dva),"donor_cities":DONORS})
        for seed in SEEDS:
            model=None
            if pretraining_available:
                seed_all(seed); model, choice=fit_gru(GRUForecaster(),dtr,dva,seed,max_epochs=60,patience=8,batch=128)
                checkpoint=OUT/"checkpoints"/f"donor_gru_{year}_seed{seed}.pt"
                torch.save(model.state_dict(),checkpoint)
                pretrain_meta.append({"year":year,"seed":seed,"status":"complete","cutoff":str(cutoff.date()),"validation_start":str(val_start.date()),
                                      "donor_cities":DONORS,"donor_station_counts":donor_station_counts,
                                      "fit_windows_by_city":pd.Series([r["donor_city"] for r in dtr]).value_counts().to_dict(),
                                      "validation_windows_by_city":pd.Series([r["donor_city"] for r in dva]).value_counts().to_dict(),
                                      "fit_windows":len(dtr),"validation_windows":len(dva),"checkpoint":str(checkpoint.relative_to(ROOT)),**choice})
            for city in TARGETS:
                station=targets[city]
                full=collect(series,station,f"2020-01-08",cutoff)
                test=collect(series,station,f"{year}-08-01",f"{year}-10-31")
                if len(test)<30:
                    skipped.append({"year":year,"city":city,"station_key":station,"reason":f"fewer than 30 test windows ({len(test)})"})
                    continue
                assert all(r["issue_date"] == r["target_date"]-pd.Timedelta(days=1) for r in test)
                assert max(r["target_date"] for r in full) <= cutoff
                # Test window is identical across every model and budget for this city/year.
                for budget in BUDGETS:
                    if len(full)<budget:
                        skipped.append({"year":year,"city":city,"station_key":station,"budget":budget,"reason":f"only {len(full)} valid target training windows"})
                        continue
                    subset=full[-budget:]; split=int(budget*0.8); train,val=subset[:split],subset[split:]
                    assert len(train)+len(val)==budget and max(r["target_date"] for r in train)<min(r["target_date"] for r in val)
                    assert max(r["target_date"] for r in subset)<min(r["issue_date"] for r in test)
                    y=np.asarray([r["y"] for r in test])*500.0
                    # One deterministic row per target city/year/budget; never duplicate it by GRU seed.
                    if seed == SEEDS[0]:
                        for name, pred in [("persistence",np.asarray([r["last"] for r in test])*500.0),
                                           ("weekly_persistence",np.asarray([r["weekly"] for r in test])*500.0)]:
                            append_predictions(predictions,metrics,choices,year=year,city=city,station=station,model_name=name,
                                               budget=budget,seed=0,test=test,pred=pred,n_train=0,n_val=0,target_labels_used=0)
                        ridge,rc=fit_ridge(train,val,test,residual=False)
                        append_predictions(predictions,metrics,choices,year=year,city=city,station=station,model_name="ridge_level",
                                           budget=budget,seed=0,test=test,pred=ridge,n_train=len(train),n_val=len(val),choice=rc)
                        rr,rrc=fit_ridge(train,val,test,residual=True)
                        append_predictions(predictions,metrics,choices,year=year,city=city,station=station,model_name="ridge_residual_persistence",
                                           budget=budget,seed=0,test=test,pred=rr,n_train=len(train),n_val=len(val),choice=rrc)
                        boost,bc=fit_boost(train,val,test)
                        append_predictions(predictions,metrics,choices,year=year,city=city,station=station,model_name="hist_gradient_boosting",
                                           budget=budget,seed=0,test=test,pred=boost,n_train=len(train),n_val=len(val),choice=bc)
                    # Fair matched local fits: same train/validation windows, no post-validation refit.
                    seed_all(seed)
                    scratch,sc=fit_gru(GRUForecaster(),train,val,seed,max_epochs=100,patience=12,batch=32)
                    sp=predict_gru(scratch,test)
                    append_predictions(predictions,metrics,choices,year=year,city=city,station=station,model_name="scratch_gru",
                                       budget=budget,seed=seed,test=test,pred=sp,n_train=len(train),n_val=len(val),choice=sc)
                    if model is not None:
                        # Pooled zero-shot ignores target labels; seed-specific donor checkpoint is reused for both budgets.
                        zero=predict_gru(model,test)
                        append_predictions(predictions,metrics,choices,year=year,city=city,station=station,model_name="pooled_zero_shot",
                                           budget=budget,seed=seed,test=test,pred=zero,n_train=0,n_val=0,target_labels_used=0)
                        transfer=copy.deepcopy(model)
                        transfer,tc=fit_gru(transfer,train,val,seed+1000,max_epochs=100,patience=12,batch=32)
                        tp=predict_gru(transfer,test)
                        append_predictions(predictions,metrics,choices,year=year,city=city,station=station,model_name="fine_tuned_gru",
                                           budget=budget,seed=seed,test=test,pred=tp,n_train=len(train),n_val=len(val),choice=tc)
                    else:
                        if seed==SEEDS[0]:
                            skipped.extend([{"year":year,"city":city,"station_key":station,"budget":budget,"model":name,
                                             "reason":"official CPCB donor-city station exports are not yet present in the normalized dataset"}
                                            for name in ("pooled_zero_shot","fine_tuned_gru")])
                    manifest_rows.append({"year":year,"city":city,"station_key":station,"station_name":names[station]["station_name"],
                                          "budget":budget,"target_fit_start":str(subset[0]["target_date"].date()),
                                          "fit_end":str(train[-1]["target_date"].date()),"validation_start":str(val[0]["target_date"].date()),
                                          "validation_end":str(val[-1]["target_date"].date()),"test_start":str(test[0]["target_date"].date()),
                                          "test_end":str(test[-1]["target_date"].date()),"n_train":len(train),"n_val":len(val),"n_test":len(test),
                                          "max_target_fit_date":str(max(r["target_date"] for r in subset).date()),"donor_cutoff":str(cutoff.date()),
                                          "pretrain_validation_start":str(val_start.date())})
                    pd.DataFrame(metrics).to_csv(OUT/"model_metrics.partial.csv",index=False)
                    pd.DataFrame(predictions).to_csv(OUT/"daily_predictions.partial.csv",index=False)
                    print(f"CASE_DONE year={year} city={city} budget={budget} seed={seed} test_days={len(test)} total_metrics={len(metrics)}",flush=True)
    pd.DataFrame(metrics).to_csv(OUT/"model_metrics.csv",index=False)
    pd.DataFrame(predictions).to_csv(OUT/"daily_predictions.csv",index=False)
    pd.DataFrame(choices).to_json(OUT/"validation_choices.json",orient="records",indent=2)
    pd.DataFrame(manifest_rows).to_json(OUT/"chronology_checks.json",orient="records",indent=2)
    pd.DataFrame(skipped).to_json(OUT/"skipped_cases.json",orient="records",indent=2)
    pd.DataFrame(pretrain_meta).to_json(OUT/"pretraining_runs.json",orient="records",indent=2)
    m=pd.DataFrame(metrics)
    if len(m):
        city_year=m.groupby(["year","city","model","budget"],as_index=False).agg(MAE=("MAE","mean"),RMSE=("RMSE","mean"),seed_runs=("seed","nunique"))
        macro=city_year.groupby(["model","budget"],as_index=False).agg(macro_city_year_MAE=("MAE","mean"),macro_city_year_RMSE=("RMSE","mean"),city_year_cases=("MAE","size"))
        city_year.to_csv(OUT/"city_year_summary.csv",index=False);macro.to_csv(OUT/"macro_summary.csv",index=False)
        city_year.to_csv(OUT/"notebook_summary.csv",index=False)
    source_files=sorted(set(d.source_filename.fillna("").astype(str)))
    source_hashes=sorted(set(d.source_sha256.fillna("").astype(str)))
    manifest={"dataset":"direct CPCB annual station 4 PM AQI exports, normalized from supplied official xlsx files; see source file/hash manifest",
              "normalized_csv":str(path),"normalized_sha256":file_hash,"source_filenames":source_files,"source_sha256s":source_hashes,
              "runner_sha256":code_hash,"frozen_config_sha256":frozen_hash,
              "frequency_values":sorted(d.frequency.fillna("").astype(str).unique().tolist()),
              "date_bounds":[str(d.date.min().date()),str(d.date.max().date())],"cities_included":sorted(d.city.unique().tolist()),
              "targets":TARGETS,"donor_cities":DONORS,"years":YEARS,"budgets":BUDGETS,"seeds":SEEDS,
              "identity":"city + site_id + station_name; duplicate site/date conflicts are fatal",
              "target_station_selection":"highest observed-date count before 2024-01-01; fixed across both held-out years",
              "training":"latest 30/90 valid target windows from 2020-01-08 through Jul 30 of each target year; first 80% fit, last 20% validation, no refit on validation rows; labels strictly precede the Jul 31 test issue date",
              "test":"Aug 1-Oct 31 of 2024 and 2025; valid labels require all seven own-station daily lag values; inputs on D-7..D-1; issue date D-1; training and donor labels strictly precede the earliest test issue date",
              "models":["persistence","weekly_persistence","validation-tuned level Ridge","validation-tuned residual-to-persistence Ridge","validation-tuned shallow HistGradientBoosting","donor-only pooled GRU zero-shot","target-only scratch GRU","donor-pretrained target-finetuned GRU"],
              "pretraining":"All station windows from Chennai, Hyderabad, Lucknow, Patna only, timestamps no later than target-year Jul 30; chronological 80/20 donor validation; per-station latest-window cap 900; target-city rows excluded",
              "neural":"Post-hoc residual-GRU sensitivity after prior results inspected; prediction is last observed AQI plus GRU output; GRU input sequence (7 daily steps x 3 features: AQI, sin(day-of-year), cos(day-of-year)), hidden=16; MSE; Adam lr=.001, weight_decay=.0002; checkpoint chosen on unclipped validation MAE; minimum 20 epochs then patience 12; same criterion for donor pretraining, scratch, and fine-tune; raw/clipped train and validation MAE and prediction ranges recorded; three seeds",
              "label":"daily station 4 PM AQI, not overall city AQI or hourly forecast",
              "release_latency":"CPCB annual workbook publication/availability time not verified; D-1 issuance is a forecasting proxy",
              "limitations":["results restricted to selected stations/cities and two test seasons","one target monitor per city","missing dates are not imputed; test rows require seven consecutive prior days","target station selection uses pre-2024 coverage","rolling 2025 fit may use 2024 observations available by July 30, 2025","seed runs/dates are not independent replications","validation sets are 6 or 18 target windows and tuning uncertainty is substantial","official daily export publication time is not recorded, so issue-date real-time availability is unverified"],
              "selected_targets":{c:{"station_key":k,**names[k]} for c,k in targets.items()},
              "counts":{"metrics":len(metrics),"daily_predictions":len(predictions),"validation_choices":len(choices),"chronology_cases":len(manifest_rows),"skipped_cases":len(skipped)},
              "runtime_seconds":time.time()-t0,"python":sys.version,"versions":{"numpy":np.__version__,"pandas":pd.__version__,"torch":torch.__version__,"sklearn":__import__("sklearn").__version__}}
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2,default=str))
    print(pd.read_csv(OUT/"macro_summary.csv").round(2).to_string(index=False) if (OUT/"macro_summary.csv").exists() else "No complete cases.")
    print(json.dumps(manifest["counts"],indent=2)); print(f"official pipeline runtime {time.time()-t0:.1f}s")

def freeze_config(path=DATA):
    OUT.mkdir(parents=True,exist_ok=True)
    d=load_data(path)
    body={
        "run_role":"post-hoc residual-GRU sensitivity after inspecting previous results; not confirmatory; same residual architecture for scratch, donor and fine-tuning",
        "normalized_data_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
        "normalized_rows":int(len(d)),"source_file_count":int(d.source_filename.nunique()),
        "source_sha256s":sorted(d.source_sha256.astype(str).unique().tolist()),
        "source_filenames":sorted(d.source_filename.astype(str).unique().tolist()),
        "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "targets":TARGETS,"donors":DONORS,"years":YEARS,"budgets":BUDGETS,"seeds":SEEDS,
        "target_label_cutoff_inclusive":"July 30 of test year; test begins August 1 with issue date July 31",
        "target_history":"2020-01-08 through cutoff; last 30/90 valid seven-lag target windows; first 80% fit and final 20% validation; no refit on validation rows",
        "target_station_selection":"one station per target city: highest observed-date count strictly before 2024-01-01; fixed for both test years",
        "test_dates":"August 1 through October 31 in 2024 and 2025; observed labels with seven observed preceding daily values; no imputation",
        "issue_time":"D-1 station 4 PM record as forecast input/issue date proxy; actual CPCB publication latency unknown",
        "donor_data":"only Chennai, Hyderabad, Lucknow, Patna; source labels no later than July 30 of test year; 80/20 chronological split; latest 900 windows per station; target-city rows excluded",
        "models":["D-1 persistence","D-7 weekly persistence","validation-selected Ridge AQI level","validation-selected residual Ridge to persistence","validation-selected HistGradientBoosting","donor GRU pooled zero-shot","local GRU scratch","donor-pretrained GRU fine-tune"],
        "ridge_alpha_grid":RIDGE_ALPHAS,"boosting_configs":BOOST_CONFIGS,
        "gru":{"input":"7 daily steps x (AQI, sin(day-of-year), cos(day-of-year))","hidden":16,"optimizer":"Adam","lr":0.001,"weight_decay":0.0002,"loss":"MSE","validation_selection":"unclipped AQI-space MAE","minimum_epochs":MIN_EPOCHS,"max_epochs_pretrain":60,"pretrain_patience":8,"max_epochs_local":100,"local_patience":12,"same_validation_criterion_for_donor_scratch_finetune":True},
        "minimums":{"donor_fit_windows":500,"donor_validation_windows":100,"per_donor_station_windows":90,"target_test_windows":30},
        "aggregation":"average seeds within city-year, then equal-weight macro average over available city-years; seeds/dates are not independent city replicates",
        "missing_data":"no interpolation or imputation; missing test years and cases below support are recorded as skipped",
        "versions":{"python":sys.version,"numpy":np.__version__,"pandas":pd.__version__,"torch":torch.__version__,"sklearn":__import__("sklearn").__version__}
    }
    body["config_sha256"]=hashlib.sha256(json.dumps(body,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    CONFIG_PATH.write_text(json.dumps(body,indent=2))
    print(f"Frozen config: {CONFIG_PATH}\nconfig_sha256={body['config_sha256']}\nrunner_sha256={body['runner_sha256']}\ndata_sha256={body['normalized_data_sha256']}")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--freeze-config",action="store_true")
    args=parser.parse_args()
    if args.freeze_config: freeze_config(args.data)
    else: run(args.data)
