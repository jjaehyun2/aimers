# -*- coding: utf-8 -*-
"""
LG Aimers Phase2 — 추론 코드 (submit.zip 루트에서 평가 서버가 자동 실행)

필요 구조:
    ./model/lgb_seed*.txt   # LightGBM 모델 (시드 앙상블)
    ./model/meta.json       # 피처 목록/순서, prior, isotonic 보정 노드, 목표 평균
    ./data/test.csv         # 평가 서버가 자동 주입 (읽기 전용)
    ./output/submission.csv # 본 스크립트가 생성

의존성: numpy, pandas, lightgbm  (scikit-learn 불필요 — 보정기를 numpy 배열로 내장)

행 독립성 보증 (대회 규정 §5):
  본 스크립트의 모든 변환은 '해당 행의 값' 과 '학습 데이터로 사전 확정된 상수'
  (모델 트리, isotonic 노드, TE 룩업 테이블) 만 사용한다.
  평가 데이터의 다른 행을 참조하는 집계/빈도/분포/rolling/사후보정은 없다.
  verify_submission.py 의 '행 독립성' 검사가 이를 기계적으로 증명한다.
"""
import glob
import json
import os

import numpy as np
import pandas as pd
import lightgbm as lgb

MODEL_DIR = "model"
TEST_PATH = os.path.join("data", "test.csv")
OUT_DIR = "output"
OUT_PATH = os.path.join(OUT_DIR, "submission.csv")

CAT_COLS = ["top_bottom", "game_type", "base_state", "pitcher_hand", "batter_hand"]


# ============================================================================
# ★ train.py 의 build_features 와 반드시 바이트 단위로 동일해야 합니다.
#   한쪽만 수정하면 피처 불일치로 점수가 붕괴합니다.
# ============================================================================
def build_features(df: pd.DataFrame, prior: float) -> pd.DataFrame:
    df = df.copy()
    b, s = df["balls_before"], df["strikes_before"]
    df["count_state"] = (b * 10 + s).astype(np.int16)
    df["count_adv"] = (b - s).astype(np.int8)
    df["is_full_count"] = ((b == 3) & (s == 2)).astype(np.int8)
    df["pitcher_ahead"] = (s > b).astype(np.int8)
    df["two_strikes"] = (s == 2).astype(np.int8)
    df["three_balls"] = (b == 3).astype(np.int8)

    df["risp"] = ((df["runner_on_2b"] == 1) | (df["runner_on_3b"] == 1)).astype(np.int8)
    df["abs_score_diff"] = df["score_diff_pitcher_team"].abs().astype(np.float32)
    df["close_game"] = (df["abs_score_diff"] <= 1).astype(np.int8)
    df["late_inning"] = (df["inning"] >= 7).astype(np.int8)
    df["we_pitcher"] = np.where(df["top_bottom"].astype(str) == "T",
                                df["home_win_expectancy"],
                                df["away_win_expectancy"]).astype(np.float32)

    # 실패 모드 분해: target = 1 - (가운데 + 크게벗어남 + 역구).
    # asof 로 제공되는 middle/reverse 외의 '크게 벗어남' 성분을 복원한다.
    sr = df["asof_pitcher_success_rate"]
    mr = df["asof_pitcher_middle_rate"]
    rr = df["asof_pitcher_reverse_rate"]
    df["wild_rate"] = (1.0 - sr - mr - rr).astype(np.float32)
    df["fail_total"] = (mr + rr).astype(np.float32)
    df["mid_over_fail"] = (mr / (mr + rr + 1e-6)).astype(np.float32)
    df["rev_minus_mid"] = (rr - mr).astype(np.float32)

    # 다중 수축 계수 — 최적 shrinkage 를 모델이 직접 고르게 한다.
    n = df["asof_pitcher_n"].fillna(0)
    for k in (50.0, 200.0, 1000.0):
        df[f"p_rate_k{int(k)}"] = ((n * sr.fillna(prior) + k * prior) / (n + k)).astype(np.float32)
    nb = df["asof_batter_n"].fillna(0)
    bsr = df["asof_batter_success_rate"]
    df["b_rate_k200"] = ((nb * bsr.fillna(prior) + 200.0 * prior) / (nb + 200.0)).astype(np.float32)

    df["log_pitcher_n"] = np.log1p(n).astype(np.float32)
    df["log_batter_n"] = np.log1p(nb).astype(np.float32)

    sr_c = (df["p_rate_k200"] - prior).astype(np.float32)
    df["sr_c"] = sr_c
    df["sr_x_count"] = (sr_c * df["count_adv"]).astype(np.float32)
    df["sr_x_2str"] = (sr_c * df["two_strikes"]).astype(np.float32)
    df["sr_x_3ball"] = (sr_c * df["three_balls"]).astype(np.float32)
    df["rev_x_count"] = (rr.fillna(0) * df["count_adv"]).astype(np.float32)
    df["mid_x_count"] = (mr.fillna(0) * df["count_adv"]).astype(np.float32)
    df["rev_x_2str"] = (rr.fillna(0) * df["two_strikes"]).astype(np.float32)
    df["sr_x_bat"] = (sr_c * (df["b_rate_k200"] - prior)).astype(np.float32)

    df["form1"] = (df["asof_pitcher_prev1_game_success_rate"] - sr).astype(np.float32)
    df["form3"] = (df["asof_pitcher_prev3_game_success_rate"] - sr).astype(np.float32)
    df["form5"] = (df["asof_pitcher_prev5_game_success_rate"] - sr).astype(np.float32)
    df["form_mid5"] = (df["asof_pitcher_prev5_game_middle_rate"] - mr).astype(np.float32)
    df["same_hand"] = (df["pitcher_hand"].astype(str) == df["batter_hand"].astype(str)).astype(np.int8)

    for c in CAT_COLS:
        df[c] = df[c].astype("category")
    return df
# ============================================================================

# ============================================================================
# as-of 타깃 인코딩 정의. ★ train.py 와 script.py 가 반드시 동일해야 합니다.
#   (이름, 키컬럼, 기준율컬럼, 수축계수 k)
#   실측(exp6): 투수 계열 TE 4종이 557.8 -> 659.5 (+101.7). 타자x카운트는
#   오히려 해로워(627.0) 제외했다.
# ============================================================================
TE_SPECS = [
    ("te_pc",  ["pitcher_id", "count_state"], "asof_pitcher_success_rate", 30.0),
    ("te_ph",  ["pitcher_id", "batter_hand"], "asof_pitcher_success_rate", 50.0),
    ("te_p2s", ["pitcher_id", "two_strikes"], "asof_pitcher_success_rate", 50.0),
    ("te_pbs", ["pitcher_id", "base_state"],  "asof_pitcher_success_rate", 50.0),
]


def te_key(df, keys):
    """TE 룩업용 문자열 키. dtype 차이(int32/int64/category)에 영향받지 않게 문자열로 통일."""
    k = df[keys[0]].astype(str)
    for c in keys[1:]:
        k = k + "|" + df[c].astype(str)
    return k


def apply_te_tables(df, tables, prior):
    """룩업 테이블(2019~2024 전체 이력 집계)을 붙여 TE 피처를 만든다.

    평가 데이터 각 행은 자기 pitcher_id 의 '과거' 집계만 참조하며, test 행끼리는
    전혀 섞이지 않는다 (대회 규정: 평가셋 내부 집계 금지 — 저촉되지 않음).
    """
    for name, keys, base_col, k in TE_SPECS:
        lut_s = dict(zip(tables[name + "_key"], tables[name + "_sum"]))
        lut_c = dict(zip(tables[name + "_key"], tables[name + "_cnt"]))
        kv = te_key(df, keys)
        s = kv.map(lut_s).astype(float).fillna(0.0).values
        c = kv.map(lut_c).astype(float).fillna(0.0).values
        base = df[base_col].fillna(prior).values.astype(float)
        df[name] = ((s + k * base) / (c + k) - base).astype(np.float32)
        df[name + "_n"] = np.log1p(c).astype(np.float32)
    return df
# ============================================================================


def apply_isotonic(p, xs, ys):
    """meta.json 에 저장된 단조 보정 노드를 np.interp 로 적용 (sklearn 불필요)."""
    if xs is None or len(xs) < 2:
        return p
    return np.interp(p, np.asarray(xs, float), np.asarray(ys, float))




def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    with open(os.path.join(MODEL_DIR, "meta.json")) as f:
        meta = json.load(f)
    feats = meta["feats"]
    prior = meta["prior"]

    # 배포 CSV 헤더에 BOM 이 있어 utf-8-sig 필수 (row_id 컬럼명 깨짐 방지)
    test = pd.read_csv(TEST_PATH, encoding="utf-8-sig")
    row_id = test["row_id"].copy()
    test = test.drop(columns=["row_id"])
    for c in test.columns:
        if test[c].dtype == "float64":
            test[c] = test[c].astype("float32")

    test = build_features(test, prior)
    # meta 에 te_cols 가 있을 때만 TE 적용 (없으면 TE 미사용 구성)
    if meta.get("te_cols"):
        te_tables = np.load(os.path.join(MODEL_DIR, "te_tables.npz"), allow_pickle=False)
        test = apply_te_tables(test, te_tables, prior)
    for c in feats:
        if c not in test.columns:
            test[c] = np.nan
    X = test[feats]

    model_files = sorted(glob.glob(os.path.join(MODEL_DIR, "lgb_seed*.txt")))
    assert model_files, "model/ 안에 lgb_seed*.txt 모델 파일이 없습니다."
    pred = np.zeros(len(X), dtype=np.float64)
    for mf in model_files:
        pred += lgb.Booster(model_file=mf).predict(X) / len(model_files)

    pred = apply_isotonic(pred, meta.get("iso_x"), meta.get("iso_y"))
    pred = np.clip(pred, 0.001, 0.999)
    pd.DataFrame({"row_id": row_id, "control_success": pred}).to_csv(OUT_PATH, index=False)
    print(f"saved {OUT_PATH}  rows={len(pred)}")


if __name__ == "__main__":
    main()
