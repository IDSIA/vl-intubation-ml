"""Loading of the feature matrix, record filters, variable groups and domains.

The feature matrix is produced by prepare_features.py (port of 00.prepare_data.py
and 30.features_extraction.py of the original code).
"""
from pathlib import Path

import pandas as pd

from src.fields import TARGET, VARIABLE_LIST_DURING, VARIABLE_LIST_FEATURES_DURING, VARIABLE_LIST_FEATURES_HEAVEN

FEATURES_PATH = Path("data/HEAVEN_2026_FEATURES_RAW.csv")
RAW_PATH = Path("data/HEAVENStudy-SUPSIOct26_DATA_2026-10-13_1230_raw.csv")
MAX_MISSING = 0.5  # predictors missing in more than half of the records of the cohort are not used (their "measured" indicators are kept)
LAST_DROPPED_MISSING: list[str] = []  # filled by load(): predictors dropped by the MAX_MISSING rule
AUX_PATH = Path("data/HEAVEN_2026_AUX.csv")

DOMAINS = ["all", "emergency", "non_emergency"]  # all records first, then the two subsets
DOMAIN_LABEL = {"emergency": "Emergency", "non_emergency": "Non-emergency", "all": "All intubations"}

# variable sets = unions of the three groups (players of the group-Shapley game)
GROUPS = ["heaven", "pogo", "parameters"]
SERIES = {  # order used in all tables: single groups, pairs, all three groups
    "HEAVEN": ("heaven",),
    "POGO": ("pogo",),
    "Parameters": ("parameters",),
    "HEAVEN + POGO": ("heaven", "pogo"),
    "HEAVEN + Parameters": ("heaven", "parameters"),
    "Parameters + POGO": ("parameters", "pogo"),
    "HEAVEN + Parameters + POGO": ("heaven", "parameters", "pogo"),
}
SERIES_MAIN = list(SERIES)  # all seven sets are shown in the figures (same order as the tables)
SERIES_ORDER = list(SERIES)
KBEST = 0  # no univariate pre-selection: all Parameters are kept (penalisation / the tree models handle them); > 0 = k-best on the Parameters

TRIVIAL = {
    "POGO score (ranking)": "pogo",            # score = 1 - POGO (lower glottic opening -> more difficult)
    "HEAVEN count (ranking)": "heaven_count",  # score = number of HEAVEN criteria satisfied
}


# choices made by the clinician at the time of the intubation: they may encode the anticipated difficulty, so they are not
# used as predictors in the main analysis (like the blade type); the configuration `adult_vl_choices` includes them
BLADE = ["atemwegsmanagement_2", "atemwegsmanagement_3"]  # C-MAC Macintosh blade, C-MAC D-Blade
TECHNIQUE = ["atemwegsmanagement_1"] + BLADE  # direct laryngoscopy + blades (configuration with all techniques)
PROCEDURAL_PREFIXES = ["atemwegsmanagement_tubusgroesse", "atemweg_apnoeische_oxygenierung", "funtion_der_ausf_hrenden_p", "titel_pflege",
                       "erfahrungsjahre"]
# paired bootstrap comparisons (A minus B) computed by make_report.py / make_contrasts.py
CONTRASTS = [
    ("POGO", "HEAVEN"),
    ("HEAVEN + POGO", "HEAVEN"),
    ("Parameters + POGO", "Parameters"),
    ("HEAVEN + POGO", "POGO"),
    ("HEAVEN + Parameters + POGO", "Parameters + POGO"),
    ("HEAVEN + Parameters", "HEAVEN"),
    ("Parameters + POGO", "POGO"),
    ("HEAVEN + Parameters + POGO", "HEAVEN + POGO"),
    ("HEAVEN + Parameters", "Parameters"),
    ("HEAVEN + Parameters + POGO", "HEAVEN + Parameters"),
]
CONFIGS = {  # name -> (record filters, columns dropped from the predictors, column prefixes dropped from the predictors)
    "adult_vl_noblade": (["adult", "no_arrest", "vl", "pogo"], BLADE, PROCEDURAL_PREFIXES),  # MAIN analysis: POGO recorded, patient characteristics only
    "adult_vl_choices": (["adult", "no_arrest", "vl", "pogo"], [], []),                      # sensitivity: blade and procedural choices included
    "adult_vl_noblade_pogoimp": (["adult", "no_arrest", "vl"], BLADE, PROCEDURAL_PREFIXES),  # sensitivity: intubations without POGO included (POGO imputed)
    "adult": (["adult", "no_arrest"], TECHNIQUE, PROCEDURAL_PREFIXES),                       # sensitivity: all laryngoscopy techniques
    "adult_mac": (["adult", "no_arrest", "vl", "mac", "pogo"], BLADE, PROCEDURAL_PREFIXES),  # sensitivity: D-Blade intubations excluded
}


def _is_parameter(c: str) -> bool:
    if "heaven" in c or TARGET.name in c or "dringlichkeit" in c:
        return False
    return not any(f in c for f in VARIABLE_LIST_FEATURES_DURING)


def _redundant_binary(X: pd.DataFrame) -> list[str]:
    """Second column of every pair of 0/1 columns that are exactly complementary (a + b = 1 for all records), e.g. the two
    one-hot columns of sex: one of them carries no information and would split the effect in two in the models and in SHAP."""
    binary = [c for c in X.columns if set(X[c].dropna().unique()) <= {0.0, 1.0}]
    drop = []
    for i, a in enumerate(binary):
        for b in binary[i + 1:]:
            if a not in drop and b not in drop and (X[a] + X[b]).eq(1.0).all():
                drop.append(a if X[a].mean() > X[b].mean() else b)  # keep the minority level as the indicator
    return drop


def flow_counts() -> dict:
    """Patient flow of the main cohort, from the registry export to the analysis population."""
    raw = pd.read_csv(RAW_PATH, sep="|", encoding="utf-8-sig", low_memory=False,
                      usecols=["heaven_id", "alter", "rea_eingriff", "atemwegsmanagement", "effektive_schwierigkeit", "atemweg_intubation_zeitpunkt",
                               "atemweg_pogo_score"])
    labelled = raw[raw["effektive_schwierigkeit"].notna()]
    adult = labelled[labelled["alter"] >= 18]
    no_arrest = adult[~adult["rea_eingriff"].isin([1, 2])]
    vl = no_arrest[no_arrest["atemwegsmanagement"].isin([2, 3])]
    pogo_ok = vl["atemweg_pogo_score"].isin([1, 2, 3, 4, 5])  # 99 = not recorded in the export
    pg = vl[pogo_ok]  # analysis population: POGO score recorded
    t = pd.to_datetime(vl["atemweg_intubation_zeitpunkt"], errors="coerce")
    return dict(all_records=len(raw), labelled=len(labelled), unlabelled=len(raw) - len(labelled), adult=len(adult),
                children=len(labelled) - len(adult), cardiac_arrest=len(adult) - len(no_arrest), no_arrest=len(no_arrest),
                not_vl=len(no_arrest) - len(vl), vl=len(vl), no_pogo=len(vl) - len(pg), pogo=len(pg),
                no_pogo_difficult=int((~pogo_ok & (vl["effektive_schwierigkeit"] == 2)).sum()),
                macintosh=int((pg["atemwegsmanagement"] == 2).sum()),
                dblade=int((pg["atemwegsmanagement"] == 3).sum()), difficult=int((pg["effektive_schwierigkeit"] == 2).sum()),
                impossible=int((raw["effektive_schwierigkeit"] == 3).sum()), start=str(t.min().date()), end=str(t.max().date()))


def high_missing(X: pd.DataFrame, protected: list[str], max_missing: float = MAX_MISSING) -> list[str]:
    """Predictors missing in more than max_missing of the records (outcome-blind; HEAVEN and POGO are never dropped)."""
    frac = X.isna().mean()
    return [c for c in X.columns if frac[c] > max_missing and c not in protected]


def load(filters: list[str], drop_features: list[str], drop_prefixes: list[str] = (), max_missing: float | None = MAX_MISSING):
    """Returns X (float, NaN where missing), y (0/1), aux (raw columns for filtering), groups (dict of column lists), masks (dict of boolean Series)."""
    data = pd.read_csv(FEATURES_PATH)
    aux = pd.read_csv(AUX_PATH)
    assert len(data) == len(aux)

    keep = pd.Series(True, index=data.index)
    if "adult" in filters:
        keep &= aux["alter"] >= 18
    if "vl" in filters:  # video laryngoscopy: 2 = C-MAC Macintosh blade, 3 = C-MAC D-Blade
        keep &= aux["atemwegsmanagement"].isin([2, 3])
    if "mac" in filters:  # D-Blade records excluded
        keep &= aux["atemwegsmanagement"] == 2
    if "pogo" in filters:  # POGO score recorded (focus of the study, observed at laryngoscopy: the models cannot be applied without it)
        keep &= data["atemweg_pogo_score"].notna()
    if "no_arrest" in filters:  # cardiac arrest (CPR, also intra-operative) excluded, as in the study protocol
        raw = pd.read_csv(RAW_PATH, sep="|", encoding="utf-8-sig", low_memory=False, usecols=["heaven_id", "rea_eingriff"])
        rea = aux[["heaven_id"]].merge(raw, on="heaven_id", how="left")["rea_eingriff"]
        keep &= ~rea.isin([1, 2]).values
    data = data[keep].reset_index(drop=True)
    aux = aux[keep].reset_index(drop=True)

    drop = [c for c in drop_features if c in data.columns] + [c for c in data.columns if any(c.startswith(p) for p in drop_prefixes)]
    data = data.drop(columns=drop)
    empty = [c for c in data.columns if c != TARGET.name and data[c].sum() == 0]
    data = data.drop(columns=empty)

    y = data.pop(TARGET.name).astype(int)
    X = data.astype(float)
    X = X.drop(columns=_redundant_binary(X))
    LAST_DROPPED_MISSING.clear()
    if max_missing is not None:
        protected = list(VARIABLE_LIST_FEATURES_HEAVEN) + [v for v in VARIABLE_LIST_DURING if "pogo" in v]
        LAST_DROPPED_MISSING.extend(high_missing(X, protected, max_missing))
        X = X.drop(columns=LAST_DROPPED_MISSING)

    groups = {
        "heaven": [c for c in VARIABLE_LIST_FEATURES_HEAVEN if c in X.columns],
        "pogo": [v for v in VARIABLE_LIST_DURING if "pogo" in v and v in X.columns],
        "parameters": [c for c in X.columns if _is_parameter(c)],
    }
    emergency = (X["dringlichkeit_2"] + X["dringlichkeit_3"] + X["dringlichkeit_4"]) > 0
    masks = {"emergency": emergency, "non_emergency": ~emergency, "all": pd.Series(True, index=X.index)}
    return X, y, aux, groups, masks


def columns_for(serie: str, groups: dict) -> list[str]:
    cols = []
    for g in SERIES[serie]:
        cols += groups[g]
    return cols


def kbest_for(serie: str) -> int:
    return KBEST if "parameters" in SERIES[serie] else 0
