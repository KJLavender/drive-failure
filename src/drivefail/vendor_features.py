"""WDC/HGST 偵測率偏低（35%）的改進實驗。

Week 3 發現 WDC/HGST 的沉默故障最少（13%），偵測率卻最低 → 有訊號但模型沒學到。
假設兩個原因，分開檢驗：
- 特徵：WDC/HGST 有 Seagate 沒有的指標（22 氦氣、196 重新配置事件、2／8 效能），v1 沒用到
- 門檻：所有廠牌共用一個門檻，誤報預算可能被 Seagate 用光
"""

import json

import duckdb
import numpy as np
import pandas as pd

from drivefail.evaluate import operating_point, pr_auc, threshold_for_budget
from drivefail.paths import REPORTS_DIR
from drivefail.train import (TEST_START, TRAIN_NEG_RATE, VALID_START, _labeled, feature_cols,
                             fit_lgbm, load_split)
from drivefail.week3 import vendor

H = 30
BUDGET = 2.0
VENDORS = ["Seagate", "Toshiba", "WDC/HGST"]


def per_vendor_thresholds(va: pd.DataFrame, s_va: np.ndarray) -> dict:
    """每個廠牌各自用誤報預算選門檻（每個廠牌都是每 1000 顆每月 ≤ BUDGET）。"""
    out = {}
    for v in VENDORS:
        m = (va.vendor == v).to_numpy()
        out[v] = threshold_for_budget(va[m].reset_index(drop=True), s_va[m], BUDGET)
    return out


def run() -> pd.DataFrame:
    con = duckdb.connect()
    con.execute("SET memory_limit='6GB'")
    rows, importances = [], {}
    for name in ["features.parquet", "features_v2.parquet"]:
        tag = "v1" if name == "features.parquet" else "v2"
        tr_all = load_split(con, None, VALID_START, holdout=False, neg_rate=TRAIN_NEG_RATE, feats_name=name)
        va = load_split(con, VALID_START, TEST_START, holdout=True, feats_name=name)
        te = load_split(con, TEST_START, None, holdout=True, feats_name=name)
        for d in (va, te):
            d["vendor"] = vendor(d["model"])
        tr, y = _labeled(tr_all, H)
        vl, yv = _labeled(va.drop(columns="vendor"), H)
        m = fit_lgbm(tr, y, vl, yv, feature_cols(tr))
        importances[tag] = m.importance
        s_va, s_te = m.predict(va), m.predict(te)
        global_thr = threshold_for_budget(va, s_va, BUDGET)
        vendor_thr = per_vendor_thresholds(va, s_va)
        for scheme in ["global", "per_vendor"]:
            alarm = np.zeros(len(te), bool)
            for v in VENDORS + ["other"]:
                mk = (te.vendor == v).to_numpy()
                thr = global_thr if scheme == "global" or v == "other" else vendor_thr[v]
                alarm[mk] = s_te[mk] >= thr
            rows.append({"features": tag, "threshold": scheme, "vendor": "all",
                         **{k: v for k, v in operating_point(te, alarm.astype(float), 1.0, H).items() if k != "threshold"},
                         "pr_auc": round(pr_auc(te, s_te, H), 4)})
            for v in VENDORS:
                mk = (te.vendor == v).to_numpy()
                sub = te[mk].reset_index(drop=True)
                op = operating_point(sub, alarm[mk].astype(float), 1.0, H)
                rows.append({"features": tag, "threshold": scheme, "vendor": v,
                             **{k: x for k, x in op.items() if k != "threshold"},
                             "pr_auc": round(pr_auc(sub, s_te[mk], H), 4)})
        print(f"[{tag}] done")
    res = pd.DataFrame(rows)
    imp = importances["v2"]
    new = [c for c in imp.index if c.split("_")[0] in ("s196", "n2", "n8", "n22", "s23", "s24", "vendor")]
    top_new = (imp[new] / imp.sum()).sort_values(ascending=False).head(8).round(4)
    (REPORTS_DIR / "vendor_features.json").write_text(json.dumps(
        {"results": res.to_dict("records"), "v2_new_feature_gain_share": top_new.to_dict()}, indent=2), encoding="utf-8")
    print(res.to_string(index=False))
    print(top_new.to_string())
    return res


if __name__ == "__main__":
    run()
