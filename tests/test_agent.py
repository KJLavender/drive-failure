import pandas as pd
from judge_core import JudgeRequest, Question

from drivefail.agent import (RiskModelJudge, boundaries, expected_costs, faithfulness, flatten,
                             realized_cost, unsupported_numbers)
from drivefail.agent_eval import _cost_per_1k, save_review_sheet
from drivefail.evidence import trend_sentences

COSTS = {"replace_cost": 1.0, "failure_cost": 5.0, "watch_cost": 0.05, "watch_mitigation": 0.5,
         "risk_logit_sigma": 0.5, "min_stakes": 0.0}


def test_boundaries_are_break_even_points():
    lo, hi = boundaries(COSTS)
    assert abs(lo - 0.02) < 1e-9 and abs(hi - 0.38) < 1e-9
    for p, best in [(0.01, "ignore"), (0.1, "watch"), (0.6, "replace")]:
        ec = expected_costs(p, COSTS)
        assert min(ec, key=ec.get) == best
    assert realized_cost("ignore", True, COSTS) == 5.0 and realized_cost("replace", True, COSTS) == 1.0


def _decide(p):
    q = Question(key="drive_action", kind="choice", instructions="x",
                 criteria={"replace": None, "watch": None, "ignore": None})
    return RiskModelJudge(COSTS).judge(JudgeRequest(state={"risk": {"p_fail_30d": p}}, questions=[q])).answers["drive_action"]


def test_risk_judge_is_unsure_near_boundary_and_sure_far_from_it():
    far, near = _decide(0.9), _decide(0.38)
    assert far.value == "replace" and far.confidence > 0.95
    assert near.confidence < 0.6                       # 正好在 watch/replace 分界
    assert _decide(0.001).value == "ignore" and _decide(0.1).value == "watch"


def test_faithfulness_catches_wrong_values_and_invented_numbers():
    facts = flatten({"risk": {"p_fail_30d": 0.4829}, "smart": {"197": {"change_7d": 8.0}}})
    facts["decision"] = "replace"
    report = {
        "headline": "故障機率 48.3%，197 七天增加 8",
        "recommendation": "replace",
        "findings": [
            {"claim": "30 天內故障機率 48.3%", "evidence_key": "risk.p_fail_30d", "value": "48.3%"},
            {"claim": "待處理磁區七天增加 8", "evidence_key": "smart.197.change_7d", "value": 8},
            {"claim": "溫度 55 度", "evidence_key": "temperature.current_c", "value": 55},   # 不存在的 key
            {"claim": "197 增加 12", "evidence_key": "smart.197.change_7d", "value": 12},    # 值不對
        ],
        "risk_explanation": "同型號年化故障率 4.2%",                                       # 捏造的數字
        "next_steps": [],
    }
    fa = faithfulness(report, facts, trend=[], decision="replace")
    assert fa["verified"] == 2 and fa["faithfulness_precision"] == 0.5
    assert "4.2%" in fa["unsupported_numbers"] and "12" in fa["unsupported_numbers"]
    assert fa["recommendation_matches_decision"]


def test_low_stakes_cases_are_decided_without_escalation():
    q = Question(key="drive_action", kind="choice", instructions="x",
                 criteria={"replace": None, "watch": None, "ignore": None})
    judge = RiskModelJudge({**COSTS, "min_stakes": 0.02})
    near_lo = judge.judge(JudgeRequest(state={"risk": {"p_fail_30d": 0.018}}, questions=[q])).answers["drive_action"]
    assert near_lo.value == "ignore" and near_lo.confidence == 1.0     # 忽略 vs 觀察只差約 0.005
    near_hi = judge.judge(JudgeRequest(state={"risk": {"p_fail_30d": 0.36}}, questions=[q])).answers["drive_action"]
    assert near_hi.confidence < 0.8                                      # 觀察 vs 換碟差 0.05，仍要升級


def test_negative_numbers_are_matched_with_sign():
    facts = {"top_factors.0.contribution": -1.492, "decision": "replace"}
    report = {"headline": "x", "recommendation": "replace", "next_steps": [],
              "findings": [{"claim": "貢獻為負（-1.492）", "evidence_key": "top_factors.0.contribution", "value": -1.492},
                           {"claim": "y", "evidence_key": "decision", "value": "replace"}],
              "risk_explanation": "7 天增加量貢獻 -1.492"}
    assert faithfulness(report, facts, trend=[], decision="replace")["unsupported_numbers"] == []


def test_checker_reads_numbers_right_after_chinese_and_only_allows_rounding():
    facts = {"risk.p_fail_30d": 0.0165, "smart.5.current": 1936.0, "afr": 1.26, "drive.model": "ST12000NM0007"}
    trend = ["SMART 5 目前 1936，首次出現於 2026-04-27。"]
    bad = lambda text: unsupported_numbers([text], facts, trend)[1]
    assert bad("風險僅1.7%，SMART 5 為 1,936，年化故障率 1.3%，首次出現於2026-04-27（ST12000NM0007）") == []
    assert bad("風險僅1.8%") == ["1.8%"]                  # 緊接在中文後面也要查
    assert bad("SMART 5 為 1950") == ["1950"]             # 差 0.7%，不是四捨五入
    assert bad("共 27 顆") == ["27"]                      # 不能拿日期的片段當依據
    assert bad("原始比例 30%") == ["30%"]                 # 小數字例外只適用於非百分比
    assert bad("自 2026-04-28 起") == ["2026-04-28"]
    assert bad("4/27 起、2026-04 起、4 月 27 日起") == []  # 已知日期的簡寫
    assert bad("4/28 起") != []


def test_replaced_drive_is_only_paid_for_once():
    snaps = pd.DataFrame({"serial_number": ["a", "b"] * 3, "weight": [1] * 6,
                          "date": pd.to_datetime(["2026-03-01"] * 2 + ["2026-04-01"] * 2 + ["2026-05-01"] * 2),
                          "failed_within_30d": [False, False, False, False, True, False]})
    out = _cost_per_1k(pd.Series(["replace", "ignore"] * 3), snaps, COSTS)
    assert out["cost_per_1k_drives"] == round(1000 / 6, 2)
    assert out["failures_replaced_in_advance"] == "1/1"      # 早就換掉了，所以這次故障不會發生


def test_review_sheet_keeps_scores_and_backs_up_stale_ones(tmp_path):
    path = tmp_path / "review.csv"
    blank = {"evidence_correct_1to5": "", "recommendation_reasonable_1to5": "", "notes": ""}
    new = pd.DataFrame([{"case": 0, "report_id": "aa", **blank}, {"case": 1, "report_id": "bb", **blank}])
    save_review_sheet(new, path)
    filled = new.copy()
    filled.loc[0, ["evidence_correct_1to5", "notes"]] = ["4", "可以"]
    filled.to_csv(path, index=False, encoding="utf-8-sig")
    save_review_sheet(new, path)
    kept = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert kept.loc[0, "evidence_correct_1to5"] == "4" and kept.loc[0, "notes"] == "可以"
    assert not list(tmp_path.glob("*_old*"))
    save_review_sheet(new.assign(report_id=["cc", "bb"]), path)     # 報告重寫過：不沿用，但舊表要留著
    assert (pd.read_csv(path, dtype=str, keep_default_na=False)["evidence_correct_1to5"] == "").all()
    assert "可以" in (tmp_path / "review_old1.csv").read_text(encoding="utf-8-sig")


def test_trend_does_not_claim_first_seen_when_counter_starts_nonzero():
    smart = {"name": "重新配置磁區數", "current": 8.0, "change_7d": 0.0, "change_30d": 0.0,
             "first_nonzero_date": None, "nonzero_since_first_record": True, "new_in_7d": False}
    ev = {"drive": {"model": "X", "vendor": "Seagate", "capacity_tb": 12, "age_years": 3.0},
          "risk": {"p_fail_30d": 0.01}, "smart": {"5": smart},
          "smart_missing": {"all_error_counters_missing": False}, "temperature": {"current_c": None, "max_30d_c": None},
          "rules_hit": [], "model_context": {"model_afr_pct": None},
          "similar_cases": {"k": 20, "failed_neighbors": 0, "failed_within_30d_share": 0.0}}
    text = " ".join(trend_sentences(ev))
    assert "首次出現" not in text and "最早的紀錄就已經不是 0" in text
