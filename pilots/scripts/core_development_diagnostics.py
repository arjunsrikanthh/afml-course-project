#!/usr/bin/env python3
"""Post-pilot scratch diagnostic: compare level and residual GRUs on validation only.

This is exploratory development, not a new held-out test. Training windows and
validation windows are those used in the existing benchmark. No test dates read.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import official_experiments_corrected_v2 as base

OUT = base.ROOT / 'results/core_development_diagnostics'

class ResidualGRU(base.GRUForecaster):
    def forward(self, x):
        return x[:, -1, 0] + super().forward(x)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = base.load_data(base.DATA)
    series, names = base.build_series(data)
    targets = base.choose_targets(data, names)
    rows = []
    for year in base.YEARS:
        cutoff = pd.Timestamp(f'{year}-07-30')
        for city, station in targets.items():
            # No use of Aug-Oct test availability or values to choose cases.
            history = base.collect(series, station, '2020-01-08', cutoff)
            for budget in base.BUDGETS:
                if len(history) < budget:
                    continue
                selected = history[-budget:]
                train, val = selected[:int(budget*.8)], selected[int(budget*.8):]
                actual = np.array([r['y'] for r in val]) * 500
                persistence = np.array([r['last'] for r in val]) * 500
                for seed in base.SEEDS:
                    for label, cls in [('level', base.GRUForecaster), ('residual', ResidualGRU)]:
                        base.seed_all(seed)
                        model, diag = base.fit_gru(cls(), train, val, seed)
                        prediction = base.predict_gru(model, val)
                        rows.append(dict(year=year, city=city, budget=budget, seed=seed,
                                         model=label, n_fit=len(train), n_validation=len(val),
                                         fit_end=str(train[-1]['target_date'].date()),
                                         validation_start=str(val[0]['target_date'].date()),
                                         validation_end=str(val[-1]['target_date'].date()),
                                         validation_mae=float(np.mean(abs(actual-prediction))),
                                         persistence_mae=float(np.mean(abs(actual-persistence))),
                                         **diag))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/'validation_diagnostics.csv', index=False)
    summary = result.groupby(['model','budget'], as_index=False).agg(
        validation_mae=('validation_mae','mean'), persistence_mae=('persistence_mae','mean'), runs=('seed','size'))
    summary.to_csv(OUT/'validation_summary.csv', index=False)
    (OUT/'scope.json').write_text(json.dumps({'role':'post-pilot exploratory validation diagnostics; not held-out performance',
        'warning':'Checkpoint selection and comparison reuse the same small validation sets; estimates are optimistic. Existing test outcomes were already inspected.',
        'inputs':'only target fit/validation histories through July 30; no test labels',
        'models':'same GRU; level prediction vs last AQI plus learned residual; all other training settings unchanged'}, indent=2))
    print(summary.to_string(index=False))

if __name__ == '__main__':
    main()
