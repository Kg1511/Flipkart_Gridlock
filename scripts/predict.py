from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import HistGradientBoostingRegressor

try:
    import pygeohash as pgh
except Exception:  # pragma: no cover
    pgh = None


def parse_timestamp_hm(value: object) -> tuple[int, int]:
    import math
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 0, 0
    s = str(value).strip()
    if s == "":
        return 0, 0
    parts = s.split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid timestamp format: {value!r}")
    hour = int(parts[0])
    minute = int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Out-of-range timestamp: {value!r}")
    return hour, minute


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    hm = out["timestamp"].map(parse_timestamp_hm)
    out["hour"] = [h for h, _m in hm]
    out["minute"] = [m for _h, m in hm]
    out["time_of_day"] = out["hour"] * 60 + out["minute"]

    angle = 2.0 * np.pi * (out["time_of_day"] / 1440.0)
    out["sin_time_of_day"] = np.sin(angle)
    out["cos_time_of_day"] = np.cos(angle)
    return out


def add_geo_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    geo = out["geohash"].astype(str)
    out["geohash_2"] = geo.str.slice(0, 2)
    out["geohash_3"] = geo.str.slice(0, 3)
    out["geohash_4"] = geo.str.slice(0, 4)

    # Decode geohash -> approximate lat/lon using a cache
    unique_geo = geo.unique().tolist()
    cache: dict[str, tuple[float, float]] = {}
    if pgh is not None:
        for g in unique_geo:
            try:
                lat, lon, _lat_err, _lon_err = pgh.decode_exactly(g)
                cache[g] = (float(lat), float(lon))
            except Exception:
                cache[g] = (np.nan, np.nan)
    else:
        for g in unique_geo:
            cache[g] = (np.nan, np.nan)

    coords = geo.map(cache)
    out["geo_lat"] = [lat for lat, _lon in coords]
    out["geo_lon"] = [lon for _lat, lon in coords]
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    return add_geo_features(add_time_features(df))


def build_pipeline(
    seed: int,
    learning_rate: float,
    max_depth: int,
    max_iter: int,
    l2_regularization: float,
    max_leaf_nodes: int,
    min_samples_leaf: int,
) -> Pipeline:
    numeric_features = [
        "day",
        "NumberofLanes",
        "Temperature",
        "hour",
        "minute",
        "time_of_day",
        "sin_time_of_day",
        "cos_time_of_day",
        "geo_lat",
        "geo_lon",
    ]
    categorical_features = [
        "geohash",
        "geohash_2",
        "geohash_3",
        "geohash_4",
        "RoadType",
        "LargeVehicles",
        "Landmarks",
        "Weather",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', Pipeline([('imputer', SimpleImputer(strategy='median'))]), numeric_features),
            (
                'cat',
                Pipeline(
                    [
                        ('imputer', SimpleImputer(strategy='constant', fill_value='__MISSING__')),
                        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)),
                    ]
                ),
                categorical_features,
            ),
        ],
        remainder='drop',
        verbose_feature_names_out=False,
    )

    model = HistGradientBoostingRegressor(
        learning_rate=learning_rate,
        max_depth=max_depth,
        max_iter=max_iter,
        l2_regularization=l2_regularization,
        min_samples_leaf=min_samples_leaf,
        max_leaf_nodes=max_leaf_nodes,
        random_state=seed,
    )
    return Pipeline([('preprocess', preprocessor), ('model', model)])


def clip_predictions(pred: np.ndarray, low: float = 0.0, high: float = 1.0) -> np.ndarray:
    return np.clip(pred, low, high)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description='Traffic demand baseline trainer/predictor')
    p.add_argument('--train', type=Path, default=Path('dataset/train.csv'))
    p.add_argument('--test', type=Path, default=Path('dataset/test.csv'))
    p.add_argument('--sample', type=Path, default=Path('dataset/sample_submission.csv'))
    p.add_argument('--out', type=Path, default=Path('submission.csv'))
    p.add_argument('--holdout-day', type=int, default=49)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--learning-rate', type=float, default=0.08)
    p.add_argument('--max-depth', type=int, default=10)
    p.add_argument('--max-iter', type=int, default=600)
    p.add_argument('--max-leaf-nodes', type=int, default=128)
    p.add_argument('--min-samples-leaf', type=int, default=20)
    p.add_argument('--l2-reg', type=float, default=0.0)

    args = p.parse_args(argv)

    train_raw = pd.read_csv(args.train)
    test_raw = pd.read_csv(args.test)
    sample = pd.read_csv(args.sample)

    train = add_features(train_raw)
    test = add_features(test_raw)

    train_part = train.loc[train['day'] != args.holdout_day].copy()
    val_part = train.loc[train['day'] == args.holdout_day].copy()

    pipe = build_pipeline(
        args.seed,
        args.learning_rate,
        args.max_depth,
        args.max_iter,
        args.l2_reg,
        args.max_leaf_nodes,
        args.min_samples_leaf,
    )

    if len(val_part) > 0 and len(train_part) > 0:
        X_tr = train_part.drop(columns=['demand'])
        y_tr = train_part['demand'].to_numpy()
        X_va = val_part.drop(columns=['demand'])
        y_va = val_part['demand'].to_numpy()
        pipe.fit(X_tr, y_tr)
        r2 = r2_score(y_va, clip_predictions(pipe.predict(X_va)))
        print(f'Holdout day={args.holdout_day} R2: {r2:.6f} (score≈{max(0.0, 100*r2):.2f})')

    X_full = train.drop(columns=['demand'])
    y_full = train['demand'].to_numpy()
    pipe.fit(X_full, y_full)

    preds = clip_predictions(pipe.predict(test))
    sub = pd.DataFrame({'Index': test_raw['Index'].values, 'demand': preds})
    sub.to_csv(args.out, index=False, encoding='utf-8')

    assert sub.shape[0] == test_raw.shape[0] == 41778
    assert sub.columns.tolist() == sample.columns.tolist() == ['Index', 'demand']

    print('Wrote', args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
