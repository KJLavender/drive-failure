"""LLM 那一層值不值得：在決策分界附近，LLM 有沒有比風險模型更會分辨？順便校準它的信心。

做法：在決策分界附近（p30 介於 1% 到 60%）抽案例，故障與健康各半，全部直接問 LLM（跳過模型層）。
- 分辨力：AUC（結果 = 快照後 30 天內是否故障），LLM 分數 = P(換) + 0.5 × P(觀察)，與模型 p30 比較
- 事後成本：照 LLM 最高選項做 vs 照模型（期望成本最低）做，依權重還原
- 校準：「最高選項是否正確」對最高選項機率做 Platt 校準（judge_core.calibration）。
  正確 = 事後看，這個動作比最佳動作多花的成本 ≤ REGRET_OK（例：沒壞的硬碟選「觀察」只多花 0.05，算對）。
  第一版用「壞了才該換、沒壞才該忽略」，觀察永遠算錯，校準出負斜率，已改掉。
  健康硬碟在快照表裡是 1/10 抽樣，依權重複製還原。斜率不為正就不存校準器。
"""

import argparse
import json

import numpy as np
import pandas as pd
from judge_core import JudgeRequest, LLMJudge, load_policies
from judge_core.calibration import PlattCalibrator, ece, save_calibrators
from sklearn.metrics import roc_auc_score

from drivefail.agent import (ACTIONS, POLICY, boundaries, expected_costs, judge_state, llm_runner, load_costs,
                            realized_cost)
from drivefail.evidence import EvidenceBuilder
from drivefail.paths import DERIVED_DIR, REPORTS_DIR, ROOT

OUT = DERIVED_DIR / "llm_tier"
REGRET_OK = 0.05
CALIBRATORS = ROOT / "policies" / "calibrators.json"


def pick(n_each: int, seed: int = 0) -> pd.DataFrame:
    c = load_costs()
    lo, _ = boundaries(c)
    s = pd.read_parquet(DERIVED_DIR / "risk_model" / "snapshots.parquet")
    s = s[(s.p30 >= lo / 2) & (s.p30 <= 0.6)].drop_duplicates("serial_number")
    f, h = s[s.failed_within_30d], s[~s.failed_within_30d]
    return pd.concat([f.sample(min(n_each, len(f)), random_state=seed),
                      h.sample(min(n_each, len(h)), random_state=seed)], ignore_index=True)


def collect(n_each: int) -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "llm_answers.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    costs = load_costs()
    policy = load_policies(POLICY)[0]
    judge = LLMJudge(llm_runner())
    eb = EvidenceBuilder()
    rows = done.to_dict("records")
    seen = {(r["serial_number"], r["date"]) for r in rows}
    cases = pick(n_each)
    for i, c in enumerate(cases.itertuples()):
        key = (c.serial_number, str(pd.Timestamp(c.date).date()))
        if key in seen:
            continue
        state = judge_state(eb.build(c.serial_number, c.date), costs)
        res = judge.judge(JudgeRequest(state=state, questions=[policy.to_question()]))
        p = res.answers[policy.id].probabilities
        rows.append({"serial_number": key[0], "date": key[1], "p30": c.p30, "weight": c.weight,
                     "failed": bool(c.failed_within_30d), **{f"llm_{k}": v for k, v in p.items()},
                     "cost_usd": res.cost_usd, "latency_s": round(res.latency_ms / 1000, 1)})
        pd.DataFrame(rows).to_csv(path, index=False)  # 每筆都存，中斷可續跑
        print(f"[{i + 1}/{len(cases)}] p30={c.p30:.3f} failed={c.failed_within_30d} llm={ {k: round(v, 2) for k, v in p.items()} }")
    return pd.DataFrame(rows)


def _auc_ci(y, a, b, w, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        diffs.append(roc_auc_score(y[i], a[i], sample_weight=w[i]) - roc_auc_score(y[i], b[i], sample_weight=w[i]))
    return [round(float(np.percentile(diffs, q)), 3) for q in (2.5, 97.5)]


def analyze(df: pd.DataFrame) -> dict:
    y = df.failed.to_numpy().astype(int)
    w = df.weight.to_numpy()
    llm = (df.llm_replace + 0.5 * df.llm_watch).to_numpy()
    model = df.p30.to_numpy()
    out = {
        "cases": len(df), "failed": int(y.sum()),
        "auc_model": round(roc_auc_score(y, model, sample_weight=w), 3),
        "auc_llm": round(roc_auc_score(y, llm, sample_weight=w), 3),
        "auc_llm_minus_model_ci95": _auc_ci(y, llm, model, w),
        "llm_cost_usd_total": round(df.cost_usd.sum(), 3),
    }
    c = load_costs()
    probs = df[[f"llm_{a}" for a in ACTIONS]].to_numpy()
    llm_action = np.array(ACTIONS)[probs.argmax(1)]
    model_action = [min(expected_costs(p, c).items(), key=lambda kv: kv[1])[0] for p in model]
    cost = lambda acts: np.array([realized_cost(a, bool(f), c) for a, f in zip(acts, y)])
    best = np.array([min(realized_cost(a, bool(f), c) for a in ACTIONS) for f in y])
    out.update({
        "corr_llm_score_vs_model_p": round(float(np.corrcoef(llm, model)[0, 1]), 3),
        "realized_cost_llm_actions": round(float(np.average(cost(llm_action), weights=w)), 4),
        "realized_cost_model_actions": round(float(np.average(cost(model_action), weights=w)), 4),
        "llm_action_mix": pd.Series(llm_action).value_counts().to_dict(),
        "model_action_mix": pd.Series(model_action).value_counts().to_dict(),
    })
    # 校準：最高選項機率 vs 是否「選錯的代價 ≤ REGRET_OK」
    top_p = probs.max(1)
    correct = (cost(llm_action) - best <= REGRET_OK).astype(float)
    rep = np.repeat(np.arange(len(df)), w.astype(int))  # 依權重複製還原機群比例
    half = np.arange(len(df)) % 2 == 0
    cv = []
    for train_mask in (half, ~half):
        r_tr = np.repeat(np.flatnonzero(train_mask), w[train_mask].astype(int))
        r_te = np.repeat(np.flatnonzero(~train_mask), w[~train_mask].astype(int))
        cal = PlattCalibrator().fit(top_p[r_tr], correct[r_tr])
        cv.append((ece(top_p[r_te], correct[r_te]), ece([cal(p) for p in top_p[r_te]], correct[r_te])))
    cal = PlattCalibrator().fit(top_p[rep], correct[rep])
    saved = cal.a > 0
    if saved:
        save_calibrators({("drive_action", "llm"): cal}, CALIBRATORS)
    out.update({
        "llm_top_option_correct_weighted": round(float(correct[rep].mean()), 3),
        "llm_mean_top_prob_weighted": round(float(top_p[rep].mean()), 3),
        "ece_before_cv": round(float(np.mean([a for a, _ in cv])), 3),
        "ece_after_cv": round(float(np.mean([b for _, b in cv])), 3),
        "platt": cal.to_dict(), "calibrator_saved": bool(saved),
    })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-class", type=int, default=40)
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    df = pd.read_csv(OUT / "llm_answers.csv") if args.analyze_only else collect(args.per_class)
    res = analyze(df)
    (REPORTS_DIR / "llm_tier_eval.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
