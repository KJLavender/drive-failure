"""標籤循環檢驗：Backblaze 的「故障」有一部分是看到 5 個指標異常就主動換掉的嗎？

兩個角度：
1. 時間差：若看到指標異常就換碟，故障日會大量集中在「指標第一次異常」之後幾天。
2. 乾淨故障：故障當天 5 個指標全為 0 的故障，不可能是規則觸發的汰換。
   分別在「乾淨故障」與「指標異常的故障」上量偵測率，並和只用乾淨標籤訓練的模型比。
"""

import json

import duckdb
import numpy as np
import pandas as pd

from drivefail.evaluate import false_alarm_rate, threshold_for_budget
from drivefail.features import BACKBLAZE_FIVE
from drivefail.paths import DERIVED_DIR, REPORTS_DIR
from drivefail.train import (TEST_START, TRAIN_NEG_RATE, VALID_START, _labeled, feature_cols,
                             fit_lgbm, load_split)

H = 30
BUDGET = 2.0
BB5 = [f"s{a}" for a in BACKBLAZE_FIVE]


def gap_distribution(con) -> dict:
    f = (DERIVED_DIR / "features.parquet").as_posix()
    bb = " OR ".join(f"coalesce({c},0) > 0" for c in BB5)
    d = con.execute(f"""
        SELECT serial_number, max(date) FILTER (WHERE days_to_fail = 0) AS fail_date,
               min(date) FILTER (WHERE {bb}) AS first_bb5, min(date) AS first_seen,
               bool_or(days_to_fail = 0 AND ({bb})) AS bb5_at_fail
        FROM read_parquet('{f}') WHERE failed GROUP BY 1""").df()
    gap = (pd.to_datetime(d.fail_date) - pd.to_datetime(d.first_bb5)).dt.days
    seen_later = d.first_bb5 > d.first_seen  # 資料開始時就異常的，看不到「第一次」
    n = len(d)
    return {
        "failed_drives": n,
        "bb5_nonzero_at_failure": round(float(d.bb5_at_fail.mean()), 4),
        "first_bb5_0_3_days_before_failure": round(float((seen_later & gap.between(0, 3)).sum() / n), 4),
        "first_bb5_4_30_days_before_failure": round(float((seen_later & gap.between(4, 30)).sum() / n), 4),
        "first_bb5_over_30_days_before_failure": round(float((seen_later & (gap > 30)).sum() / n), 4),
        "bb5_already_nonzero_when_first_seen": round(float((d.first_bb5 == d.first_seen).sum() / n), 4),
        "no_bb5_ever": round(float(d.first_bb5.isna().sum() / n), 4),
    }


def _clean_ids(df: pd.DataFrame) -> set:
    """故障當天 5 指標全為 0（或缺值）的故障硬碟。"""
    fail_day = df[df.days_to_fail == 0]
    clean = ~(fail_day[BB5].fillna(0) > 0).any(axis=1)
    return set(fail_day.loc[clean, "serial_number"])


def _recall(df: pd.DataFrame, alarm: np.ndarray, ids: set) -> tuple[float, int]:
    ids = ids & set(df.loc[df.days_to_fail == 0, "serial_number"])
    win = df.days_to_fail.between(1, H).to_numpy() & alarm
    hit = set(df.loc[win, "serial_number"]) & ids
    return (len(hit) / len(ids) if ids else float("nan")), len(ids)


def run() -> dict:
    con = duckdb.connect()
    con.execute("SET memory_limit='6GB'")
    out = {"gap": gap_distribution(con)}
    tr_all = load_split(con, None, VALID_START, holdout=False, neg_rate=TRAIN_NEG_RATE)
    va = load_split(con, VALID_START, TEST_START, holdout=True)
    te = load_split(con, TEST_START, None, holdout=True)
    tr, y = _labeled(tr_all, H)
    vl, yv = _labeled(va, H)

    # 只用乾淨標籤：指標異常的故障硬碟，其正樣本列不拿來訓練
    dirty_train = set(tr_all.loc[tr_all.days_to_fail == 0, "serial_number"]) - _clean_ids(tr_all)
    keep = ~(tr.serial_number.isin(dirty_train) & (y == 1)).to_numpy()
    models = {
        "full": fit_lgbm(tr, y, vl, yv, feature_cols(tr)),
        "no_bb5_features": fit_lgbm(tr, y, vl, yv, feature_cols(tr, drop_bb5=True)),
        "clean_labels_only": fit_lgbm(tr[keep], y[keep], vl, yv, feature_cols(tr)),
    }
    clean, all_failed = _clean_ids(te), set(te.loc[te.days_to_fail == 0, "serial_number"])
    rows = []
    for name, m in models.items():
        s_te = m.predict(te)
        alarm = s_te >= threshold_for_budget(va, m.predict(va), BUDGET)
        r_all, n_all = _recall(te, alarm, all_failed)
        r_clean, n_clean = _recall(te, alarm, clean)
        r_dirty, n_dirty = _recall(te, alarm, all_failed - clean)
        rows.append({"model": name, "false_alarms_per_1k_month": round(false_alarm_rate(te, alarm), 3),
                     "recall_all": round(r_all, 4), "recall_clean": round(r_clean, 4),
                     "recall_bb5_failures": round(r_dirty, 4),
                     "n_all": n_all, "n_clean": n_clean, "n_bb5": n_dirty})
        print(rows[-1])
    out["models"] = rows
    return out


def main() -> None:
    res = run()
    (REPORTS_DIR / "circularity.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res["gap"], indent=2))


if __name__ == "__main__":
    main()
