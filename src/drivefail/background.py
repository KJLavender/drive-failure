"""給 LLM 看的背景統計，只用測試期（TEST_START）之前的資料。

證據裡的「同型號年化故障率」和「這個廠牌的偵測率」原本取自全部六季與測試期的錯誤分析，
等於讓報告看到快照之後才知道的事。這裡用同樣的算法，但資料切在 2025 年底：
- 型號 AFR：2025 年的使用天數與故障
- 廠牌偵測率、沉默故障比例：2025 上半年訓練、Q3 選門檻、Q4 測試
"""

import json
from datetime import date

from drivefail.db import connect
from drivefail.paths import REPORTS_DIR
from drivefail.stats import afr_by_model
from drivefail.train import TEST_START, VALID_START
from drivefail.week3 import _con, error_analysis

OUT = REPORTS_DIR / "background.json"


def build() -> dict:
    afr = afr_by_model(connect(), before=TEST_START)
    err = error_analysis(_con(), valid_start=date(2025, 7, 1), test_start=VALID_START, test_end=TEST_START)
    return {
        "data_before": str(TEST_START),
        "vendor_test_period": [str(VALID_START), str(TEST_START)],
        "model_afr_pct": dict(zip(afr.model, afr.afr_pct)),
        "by_vendor": err["by_vendor"],
    }


def main() -> None:
    out = build()
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(out['model_afr_pct'])} 個型號")
    print(json.dumps(out["by_vendor"], indent=2))


if __name__ == "__main__":
    main()
