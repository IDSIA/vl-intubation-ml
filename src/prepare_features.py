"""Prepare the feature matrix from the new REDCap export (pipe-separated).

Missing values are left as they are: imputation is done within the cross-validation folds (src.impute).

Usage: python -m src.prepare_features <raw_csv> <out_prefix>
Outputs:
  <out_prefix>_FEATURES_RAW.csv  features + target (last column)
  <out_prefix>_AUX.csv           auxiliary raw columns (same row order) used for filtering
"""
import re
import sys

import numpy as np
import pandas as pd

from src.fields import (
    DTYPE_CATEGORY,
    DTYPE_CHECKBOX,
    FIELDS,
    FIELDS_BY_ID,
    TARGET,
    VARIABLE_FROM_NAME,
    VARIABLE_LIST_FEATURES,
)


def pogo_to_number(x) -> float:
    return {1: 0.0, 2: 0.25, 3: 0.50, 4: 0.75, 5: 1.0}.get(x, np.nan)


def tryint(s):
    try:
        return int(s)
    except ValueError:
        return s


def alphanum_key(s):
    return [tryint(c) for c in re.split("([0-9]+)", s)]


def all_field_columns() -> list[str]:
    """Raw columns of the registry fields used by the analysis."""
    cols = []
    for f in FIELDS:
        if f.field_type == DTYPE_CHECKBOX:
            cols += [v.field for v in f.values]
        else:
            cols.append(f.name)
    return cols


def field_columns(data: pd.DataFrame) -> list[str]:
    """The registry columns present in the export."""
    return [c for c in all_field_columns() if c in data.columns]


def features(records: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Feature matrix (one-hot categories, no imputation) and auxiliary raw columns of the given raw records, same row order.
    Used for the analysed intubations (main below) and for the intubations without a difficulty rating (Table S12)."""
    aux = pd.DataFrame(
        {
            "heaven_id": records["heaven_id"].values,
            "alter": records["alter"].values,
            "dringlichkeit": records["dringlichkeit"].values,
            "atemwegsmanagement": records["atemwegsmanagement"].values,
            "geschlecht": records["geschlecht"].values,
            "einschaetzung_schwierig": records["einschaetzung_schwierig"].values,
            TARGET.name: records[TARGET.name].values,
        }
    )
    sel = records[field_columns(records)].reset_index(drop=True)
    X = sel[VARIABLE_LIST_FEATURES].copy()

    field_pogo = FIELDS_BY_ID[60]
    X[field_pogo.name] = X[field_pogo.name].apply(pogo_to_number)

    for f in VARIABLE_LIST_FEATURES:
        v = VARIABLE_FROM_NAME[f]
        if v.dtype == DTYPE_CATEGORY:
            X = pd.get_dummies(X, columns=[v.name], prefix=v.name)

    to_remove = [c for c in X.columns if "99" in c]
    X.drop(to_remove, inplace=True, axis=1)

    abp_cols = [
        "vital_abp_systolic_min", "vital_abp_systolic_max", "vital_abp_systolic_median",
        "vital_abp_mean_min", "vital_abp_mean_max", "vital_abp_mean_median",
        "vital_abp_diastolic_min", "vital_abp_diastolic_max", "vital_abp_diastolic_median",
    ]
    nibp_cols = [c.replace("abp_", "nibp_") for c in abp_cols]
    for abp, nibp in zip(abp_cols, nibp_cols):
        key = abp.replace("abp_", "")
        X[key] = X[abp].fillna(X[nibp])
        X.drop([abp, nibp], inplace=True, axis=1)

    laboratory_columns = [
        "labor_po2", "labor_pco2", "labor_haemoglobin", "labor_haemoglobin_oxymetrie",
        "labor_kreatinin_p", "labor_kreatinin_abl", "labor_egfr",
    ]
    for c in laboratory_columns:
        X[c] = ~X[f"{c}_min"].isna()

    X.columns = [str(c).replace(".0", "") for c in X.columns]
    X = X[sorted(X.columns, key=alphanum_key)]
    return X, aux


if __name__ == "__main__":
    raw_path, out_prefix = sys.argv[1], sys.argv[2]

    data = pd.read_csv(raw_path, sep="|", encoding="utf-8-sig", low_memory=False)
    print("raw data:", data.shape)

    # ---- keep labelled records, target 0 = easy, 1 = difficult
    mask_null = data[TARGET.name].isnull()
    label = data[~mask_null].copy()
    print("labelled:", label.shape[0], "unlabelled:", int(mask_null.sum()))
    assert set(label[TARGET.name].unique()) <= {1.0, 2.0}
    label[TARGET.name] = label[TARGET.name] - 1
    print("columns of FIELDS missing in the new export (ignored):", [c for c in all_field_columns() if c not in data.columns])

    X, aux = features(label)
    Y = label[TARGET.name].reset_index(drop=True)
    df = pd.concat([X, Y], axis=1)

    print("empty columns dropped:")
    for c, s in df.sum(axis=0).items():
        if s == 0:
            print("  ", c)
            df.drop(c, inplace=True, axis=1)

    print("features matrix:", df.shape)
    df.to_csv(f"{out_prefix}_FEATURES_RAW.csv", index=False)
    aux.to_csv(f"{out_prefix}_AUX.csv", index=False)
