"""Prepare the feature matrix from the new REDCap export (pipe-separated).

Reproduces 00.prepare_data.py + 30.features_extraction.py of the original code,
without the global KNN imputation (31.feature_imputation.py): imputation is done
in-fold by run_pipeline.py, as in 65_full_pipeline.py (the script that produced
the tables of the old "material for paper").

Usage: python prepare_features.py <raw_csv> <out_prefix>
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

raw_path, out_prefix = sys.argv[1], sys.argv[2]

data = pd.read_csv(raw_path, sep="|", encoding="utf-8-sig", low_memory=False)
print("raw data:", data.shape)

# ---- 00.prepare_data: keep labelled records, target 0 = easy, 1 = difficult
mask_null = data[TARGET.name].isnull()
label = data[~mask_null].copy()
print("labelled:", label.shape[0], "unlabelled:", int(mask_null.sum()))
assert set(label[TARGET.name].unique()) <= {1.0, 2.0}
label[TARGET.name] = label[TARGET.name] - 1

cols = []
for f in FIELDS:
    if f.field_type == DTYPE_CHECKBOX:
        cols += [v.field for v in f.values]
    else:
        cols.append(f.name)
missing = [c for c in cols if c not in label.columns]
print("columns of FIELDS missing in the new export (ignored):", missing)
cols = [c for c in cols if c in label.columns]

aux = pd.DataFrame(
    {
        "heaven_id": label["heaven_id"].values,
        "alter": label["alter"].values,
        "dringlichkeit": label["dringlichkeit"].values,
        "atemwegsmanagement": label["atemwegsmanagement"].values,
        "geschlecht": label["geschlecht"].values,
        "einschaetzung_schwierig": label["einschaetzung_schwierig"].values,
        TARGET.name: label[TARGET.name].values,
    }
)

label = label[cols].reset_index(drop=True)

# ---- 30.features_extraction
X = label[VARIABLE_LIST_FEATURES].copy()
Y = label[TARGET.name]


def pogo_to_number(x) -> float:
    return {1: 0.0, 2: 0.25, 3: 0.50, 4: 0.75, 5: 1.0}.get(x, np.nan)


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


def tryint(s):
    try:
        return int(s)
    except ValueError:
        return s


def alphanum_key(s):
    return [tryint(c) for c in re.split("([0-9]+)", s)]


X.columns = [str(c).replace(".0", "") for c in X.columns]
X = X[sorted(X.columns, key=alphanum_key)]

df = pd.concat([X, Y], axis=1)

print("empty columns dropped:")
for c, s in df.sum(axis=0).items():
    if s == 0:
        print("  ", c)
        df.drop(c, inplace=True, axis=1)

print("features matrix:", df.shape)
df.to_csv(f"{out_prefix}_FEATURES_RAW.csv", index=False)
aux.to_csv(f"{out_prefix}_AUX.csv", index=False)
