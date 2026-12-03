"""Cross-validated training of all variable sets and both algorithms for one configuration.

Steps: (1) MICE imputation of every outer fold of every domain (cached in output/<config>/imputed);
(2) one job per (algorithm, domain, variable set): tuning + fit + prediction (+ SHAP for random forests);
(3) trivial ranking benchmarks; (4) pooled predictions written to output/<config>/predictions.tsv.

Usage: python run_cv.py --config NAME [--filters adult,vl] [--drop_features a,b] [--folds 20] [--jobs 48]
"""
import argparse
import logging
import os
import warnings
from functools import partial
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from src.cv import run_job, trivial_predictions
from src.data import DOMAINS, SERIES_ORDER, load
from src.impute import MICE_ITERATIONS, impute_and_cache

warnings.filterwarnings("ignore")
logging.basicConfig(format="%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S", level=logging.INFO)
LOGGER = logging.getLogger(__name__)
logging.getLogger("hyperopt").setLevel(logging.WARNING)

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--filters", default="")
parser.add_argument("--drop_features", default="")
parser.add_argument("--domains", default=",".join(DOMAINS))
parser.add_argument("--series", default=",".join(SERIES_ORDER))
parser.add_argument("--folds", type=int, default=20)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--mice_iterations", type=int, default=MICE_ITERATIONS)
parser.add_argument("--max_evals", type=int, default=20)
parser.add_argument("--jobs", type=int, default=48, help="parallel model jobs")
parser.add_argument("--impute_jobs", type=int, default=15, help="parallel MICE imputations (each worker needs ~7.5 GB with 30 iterations)")
parser.add_argument("--no_shap", action="store_true")
parser.add_argument("--models", default="lr,rf,gb")
cli = parser.parse_args()

from src.data import CONFIGS

if not cli.filters and cli.config in CONFIGS:
    FILTERS, DROP, DROP_PREFIXES = CONFIGS[cli.config]
else:
    FILTERS = [f for f in cli.filters.split(",") if f]
    DROP = [c for c in cli.drop_features.split(",") if c]
    DROP_PREFIXES = []
MASKS = cli.domains.split(",")
SERIES = cli.series.split(",")
OUT = Path("output") / cli.config
for d in ("predictions", "shap", "imputed"):
    os.makedirs(OUT / d, exist_ok=True)

X, y, aux, groups, masks = load(FILTERS, DROP, DROP_PREFIXES)
LOGGER.info(f"config={cli.config} filters={FILTERS} drop={DROP} drop_prefixes={DROP_PREFIXES}: {X.shape[0]} records, {X.shape[1]} features; groups: " + ", ".join(f"{g}={len(c)}" for g, c in groups.items()))

rows = [(cli.config, ",".join(FILTERS), ",".join(DROP), m, int(masks[m].sum()), int(y[masks[m]].sum()), float(y[masks[m]].mean()), len(groups["heaven"]), len(groups["parameters"]), cli.folds) for m in MASKS]
pd.DataFrame(rows, columns=["config", "filters", "dropped", "domain", "n", "n_difficult", "prevalence", "n_heaven", "n_parameters", "folds"]).to_csv(OUT / "counts.tsv", sep="\t", index=False)
aux.to_csv(OUT / "records_aux.csv", index=False)
pd.Series(groups["parameters"]).to_csv(OUT / "parameters_features.txt", index=False, header=False)


def _impute(mask_name):
    return impute_and_cache(OUT, X, y, masks[mask_name], mask_name, cli.folds, cli.seed, cli.mice_iterations)


def _job(args):
    model, mask_name, serie = args
    LOGGER.info(f"job {model} / {mask_name} / {serie}")
    return run_job(OUT, model, mask_name, serie, X, y, masks[mask_name], groups, cli.folds, cli.seed, cli.max_evals, do_shap=(not cli.no_shap))


if __name__ == "__main__":
    # (1) imputation: one worker per (domain, fold) would be ideal; here one worker per domain running its folds,
    #     replicated over folds by splitting the fold range across workers
    from src.impute import cache_valid, fold_paths, impute_fold, splits

    def _impute_one(args):
        mask_name, i = args
        p_tr, p_ts = fold_paths(OUT, mask_name, i)
        if cache_valid(OUT, mask_name, i, X.columns, int(masks[mask_name].sum())):
            return
        xm, ym, sp = splits(X, y, masks[mask_name], cli.folds, cli.seed)
        tr, ts = sp[i]
        tr_i, ts_i = impute_fold(xm.iloc[tr], xm.iloc[ts], cli.seed + i, cli.mice_iterations)
        tr_i.to_pickle(p_tr)
        ts_i.to_pickle(p_ts)

    todo = [(m, i) for m in MASKS for i in range(cli.folds)]
    LOGGER.info(f"imputing {len(todo)} folds with miceforest ({cli.mice_iterations} iterations)")
    # ProcessPoolExecutor (not multiprocessing.Pool): if a worker is killed (e.g. by the OOM killer) it raises
    # BrokenProcessPool instead of hanging forever, so the driver can retry and resume from the cached folds
    with ProcessPoolExecutor(min(cli.impute_jobs, len(todo))) as ex:
        list(ex.map(_impute_one, todo))

    # (2) models
    jobs = [(model, m, s) for model in cli.models.split(",") for m in MASKS for s in SERIES]
    LOGGER.info(f"running {len(jobs)} jobs")
    with ProcessPoolExecutor(min(cli.jobs, len(jobs))) as ex:
        res = list(ex.map(_job, jobs))

    # (3) trivial benchmarks, (4) pooled predictions
    res += [trivial_predictions(OUT, m, X, y, masks[m], groups, cli.folds, cli.seed) for m in MASKS]
    pd.concat(res, axis=0).to_csv(OUT / "predictions.tsv", sep="\t", index=False)
    bp = [pd.read_csv(f, sep="\t") for f in (OUT / "predictions").glob("best_params.*.tsv")]
    pd.concat(bp, axis=0).to_csv(OUT / "best_params.tsv", sep="\t", index=False)
    LOGGER.info("done")
