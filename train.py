# -*- coding: utf-8 -*-
"""
LG Aimers Phase2 — 제구 성공 확률 예측 학습 코드 (재설계판)
============================================================

실행 위치: open.zip 압축 해제 폴더 (./data/train.csv 가 보이는 곳)
    python train.py

산출물 (submit/model/ 에 저장):
    lgb_seed{S}.txt   LightGBM 시드 앙상블
    meta.json         피처 목록/순서, prior, isotonic 노드, 목표 평균

--------------------------------------------------------------------------
설계 근거 (진단 실험으로 검증된 사실)
--------------------------------------------------------------------------
1) 원본 ID 카테고리(pitcher_id/batter_id/team_id)를 제거했다.
   이들은 gain 상위 1~2위를 독식하면서 25~85 라운드 만에 조기종료를 유발했고,
   제거 시 홀드아웃 점수가 253.6 -> 395.8 로 +56% 개선됐다.
   투수 개인 정보는 asof_* 집계 피처가 이미 (누수 없이) 담고 있다.

2) 실패 모드 분해를 명시적 피처로 만들었다.
   target 정의는 '가운데 / 크게 벗어남 / 역구' 3종 실패의 여집합이다.
   middle/reverse 는 asof 로 주어지므로 나머지 wild 성분을 복원해 넣는다.
   오라클 분산분해상 reverse_rate 단독 상한이 312점으로, 기존 코드가
   가장 저평가하던 신호다.

3) 수축(shrinkage) 계수를 여러 개 넣어 모델이 직접 고르게 했다.
   투수 통산 성공률은 그대로 쓰면 0점, 0.5배로 축소해야 285점이 나온다.
   단일 k=200 고정은 이 최적점을 놓친다.

4) 시즌 기준 성공률 드리프트가 지배적이다.
   2019:0.565 -> 2022:0.529 -> 2023:0.500 -> 2024:0.486 로 단조 하락하며
   평가셋은 2025 다. Brier 는 레벨 오차에 (mean_p - r)^2 로 직접 벌점을 주므로
   isotonic 보정 + 목표 평균 재중심화를 반드시 적용한다. 보정 제거 시 점수 붕괴.

5) scikit-learn 의존성을 제거했다.
   isotonic 보정기를 pickle 대신 numpy 노드로 meta.json 에 저장하고 추론은
   np.interp 로 수행한다. 평가 서버와 학습 환경의 sklearn 버전 불일치로
   피클이 깨질 위험을 원천 차단한다.
"""
import gc
import json
import os

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression  # 학습 시에만 사용 (배포엔 불필요)

DATA_PATH = "data/train.csv"
MODEL_DIR = os.path.join("..", "submit", "model")
SEEDS = [42, 2025, 7]
N_THREADS = os.cpu_count() or 4
TARGET = "control_success"
CAT_COLS = ["top_bottom", "game_type", "base_state", "pitcher_hand", "batter_hand"]
ID_COLS = ["pitcher_id", "batter_id", "pitcher_team_id", "batter_team_id"]

# ID 컬럼 처리. 실측(exp5): 신규 피처셋과 함께 쓰면 유지 쪽이 더 높았다(580.1 vs 561.3).
# 단 category 가 아니라 '수치형'으로 둔다 — category 로 바꾸면 초기 코드처럼
# gain 을 독식해 조기종료를 유발한다. 수치형 구간 분할은 ID 채번 순서(≈데뷔 순서)
# 정도의 약한 그룹 정보만 쓰므로 과적합이 억제된다.
USE_ID_COLS = True

# TE 사용 여부. False 면 LB 816 을 낸 구성으로 되돌아간다.
# 주의: pitch 단위 expanding TE 는 학습/추론 계산방식이 달라(상관 0.854)
# LB 가 816 -> 716 으로 하락했다. 재설계 전까지 기본 False.
USE_TE = False

# 재중심화는 '평가셋 전체 평균' 에서 시프트를 역산하므로 대회 규정 §5
# ('각 행 독립 예측', '평가 데이터 전체를 보고 만든 사후 보정값' 금지) 에
# 저촉된다. 실측상 이득도 없었으므로 코드에서 완전히 제거했다.

PARAMS = dict(
    objective="binary",
    metric="binary_logloss",
    learning_rate=0.02,
    num_leaves=127,     # 실측: 63 -> 127 에서 533.3 -> 561.3
    min_data_in_leaf=2000,
    feature_fraction=0.7,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l1=1.0,
    lambda_l2=50.0,
    max_bin=127,
    verbose=-1,
    num_threads=N_THREADS,
)
NUM_BOOST_ROUND = 6000
EARLY_STOPPING = 200


# ============================================================================
# ★ submit/script.py 의 build_features 와 반드시 동일해야 합니다.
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

    sr = df["asof_pitcher_success_rate"]
    mr = df["asof_pitcher_middle_rate"]
    rr = df["asof_pitcher_reverse_rate"]
    df["wild_rate"] = (1.0 - sr - mr - rr).astype(np.float32)
    df["fail_total"] = (mr + rr).astype(np.float32)
    df["mid_over_fail"] = (mr / (mr + rr + 1e-6)).astype(np.float32)
    df["rev_minus_mid"] = (rr - mr).astype(np.float32)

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


def add_asof_te(df, prior):
    """학습 행용 TE — 각 행의 '자기 과거'만 사용하는 exclusive expanding 집계.

    asof_pitcher_n 은 투수별 누적 투구수라 정렬하면 그 투수의 시간순이 된다
    (검증: 정렬 시 season 단조증가 100%). 따라서 cumsum-현재값 / cumcount 로
    현재 투구 직전까지의 집계를 누수 없이 얻을 수 있다.
    """
    made = []
    for name, keys, base_col, k in TE_SPECS:
        o = np.lexsort([df["asof_pitcher_n"].values] + [df[c].values for c in reversed(keys)])
        sub = df.iloc[o]
        g = sub.groupby(keys, observed=True, sort=False)[TARGET]
        csum = (g.cumsum() - sub[TARGET]).values.astype(np.float64)
        ccnt = g.cumcount().values.astype(np.float64)
        base = sub[base_col].fillna(prior).values.astype(np.float64)
        dev = np.empty(len(df)); cnt = np.empty(len(df))
        dev[o] = (csum + k * base) / (ccnt + k) - base
        cnt[o] = ccnt
        df[name] = dev.astype(np.float32)
        df[name + "_n"] = np.log1p(cnt).astype(np.float32)
        made += [name, name + "_n"]
        print(f"    {name}: groups={sub.groupby(keys, observed=True).ngroups:,}", flush=True)
    return made


def build_te_tables(df):
    """추론용 룩업 테이블 — 2019~2024 전체 이력의 (합, 건수). 평가 행은 이 값을 참조한다."""
    tables = {}
    for name, keys, base_col, k in TE_SPECS:
        g = df.groupby(keys, observed=True)[TARGET].agg(["sum", "count"]).reset_index()
        tables[name + "_key"] = te_key(g, keys).values.astype(str)
        tables[name + "_sum"] = g["sum"].values.astype(np.float64)
        tables[name + "_cnt"] = g["count"].values.astype(np.float64)
    return tables




def score(p, y):
    b = float(np.mean((p - y) ** 2))
    r = float(np.mean(y))
    return max(0.0, 100000 * (1 - b / (r * (1 - r)))), b


def train_ensemble(dev, es, feats, y_dev, y_es, num_rounds=None):
    """시드 앙상블 학습. num_rounds 가 주어지면 조기종료 없이 고정 라운드로 학습."""
    cats = [c for c in CAT_COLS if c in feats]
    dtrain = lgb.Dataset(dev[feats], y_dev, categorical_feature=cats)
    models, best_iters = [], []
    for sd in SEEDS:
        params = dict(PARAMS, seed=sd, bagging_seed=sd, feature_fraction_seed=sd)
        if num_rounds is None:
            dval = lgb.Dataset(es[feats], y_es, reference=dtrain)
            m = lgb.train(params, dtrain, NUM_BOOST_ROUND, valid_sets=[dval],
                          callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False),
                                     lgb.log_evaluation(500)])
            best_iters.append(m.best_iteration)
        else:
            m = lgb.train(params, dtrain, num_rounds)
            best_iters.append(num_rounds)
        models.append(m)
        print(f"    seed {sd}: iters={best_iters[-1]}", flush=True)
        gc.collect()
    return models, best_iters


def predict_avg(models, X, iters=None):
    p = np.zeros(len(X), dtype=np.float64)
    for i, m in enumerate(models):
        ni = iters[i] if iters else m.best_iteration
        p += m.predict(X, num_iteration=ni) / len(models)
    return p


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("[1/6] loading train ...", flush=True)
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig").drop(columns=["row_id"])
    for c in df.columns:
        if df[c].dtype == "float64":
            df[c] = df[c].astype("float32")
    prior = float(df[TARGET].mean())
    print(f"    rows={len(df):,}  prior={prior:.5f}", flush=True)

    print("[2/6] feature engineering ...", flush=True)
    df = build_features(df, prior)
    if USE_TE:
        print("    as-of 타깃 인코딩 ...", flush=True)
        te_cols = add_asof_te(df, prior)
    else:
        te_cols = []
        print("    TE 비활성 (USE_TE=False)", flush=True)
    drop = [] if USE_ID_COLS else ID_COLS
    feats = [c for c in df.columns if c != TARGET and c not in drop]
    print(f"    n_feats={len(feats)}  (ID 컬럼 {'수치형으로 포함' if USE_ID_COLS else '제외'})",
          flush=True)

    dev_a = df[df.season <= 2023]
    es_a = df[(df.season == 2024) & (df.game_month <= 6)]
    ho_a = df[(df.season == 2024) & (df.game_month >= 7)]
    y_dev_a = dev_a[TARGET].values.astype(np.float64)
    y_es_a = es_a[TARGET].values.astype(np.float64)
    y_ho_a = ho_a[TARGET].values.astype(np.float64)
    print(f"    [A] dev={len(dev_a):,} es={len(es_a):,} holdout={len(ho_a):,} "
          f"(r_holdout={y_ho_a.mean():.5f})", flush=True)

    # ---------- Stage A: 정직한 성능 측정 ----------
    # dev 로 학습, es 로 조기종료/보정 학습, holdout 은 한 번도 안 본 상태로 평가.
    print("[3/6] Stage A — 정직한 홀드아웃 평가용 학습 ...", flush=True)
    models_a, iters_a = train_ensemble(dev_a, es_a, feats, y_dev_a, y_es_a)

    p_es = predict_avg(models_a, es_a[feats], iters_a)
    iso_a = IsotonicRegression(y_min=1e-3, y_max=1 - 1e-3, out_of_bounds="clip").fit(p_es, y_es_a)
    p_ho = predict_avg(models_a, ho_a[feats], iters_a)

    p_iso = iso_a.predict(p_ho)
    s_raw, b_raw = score(p_ho, y_ho_a)
    s_iso, b_iso = score(p_iso, y_ho_a)
    print("\n    ===== 정직한 홀드아웃(2024 H2) 점수 =====", flush=True)
    print(f"    raw                      Score={s_raw:8.1f}  Brier={b_raw:.6f}  mean_p={p_ho.mean():.4f}")
    print(f"    + isotonic(es 기준)      Score={s_iso:8.1f}  Brier={b_iso:.6f}  mean_p={p_iso.mean():.4f}  <= 제출 설정")

    del models_a
    gc.collect()

    # ---------- Stage B: 제출용 최종 모델 ----------
    # 2024 H1 까지 전부 학습에 쓰고, 한 번도 안 본 2024 H2 로 보정기를 적합한다.
    # 조기종료 대신 Stage A 의 best_iter 를 데이터 증가분만큼 스케일해 고정.
    print("[4/6] Stage B — 제출용 최종 학습 (2019~2024 H1) ...", flush=True)
    dev_b = df[(df.season <= 2023) | ((df.season == 2024) & (df.game_month <= 6))]
    ho_b = ho_a
    y_dev_b = dev_b[TARGET].values.astype(np.float64)
    scale = len(dev_b) / len(dev_a)
    n_rounds = max(50, int(np.mean(iters_a) * scale))
    print(f"    dev={len(dev_b):,}  고정 라운드={n_rounds} (StageA 평균 {np.mean(iters_a):.0f} x {scale:.3f})",
          flush=True)
    models_b, _ = train_ensemble(dev_b, None, feats, y_dev_b, None, num_rounds=n_rounds)

    print("[5/6] 확률 보정 (2024 H2 = 학습에 쓰지 않은 구간) ...", flush=True)
    p_ho_b = predict_avg(models_b, ho_b[feats], [n_rounds] * len(models_b))
    iso_b = IsotonicRegression(y_min=1e-3, y_max=1 - 1e-3, out_of_bounds="clip").fit(p_ho_b, y_ho_a)
    # np.interp 용 노드로 변환 (sklearn 없이 추론하기 위함)
    xs = np.asarray(iso_b.X_thresholds_, dtype=float)
    ys = np.asarray(iso_b.y_thresholds_, dtype=float)
    print(f"    isotonic 노드 {len(xs)}개 (x:[{xs.min():.4f},{xs.max():.4f}] "
          f"y:[{ys.min():.4f},{ys.max():.4f}])", flush=True)
    # 내보낸 노드가 sklearn 결과와 일치하는지 확인
    chk = np.max(np.abs(np.interp(p_ho_b, xs, ys) - iso_b.predict(p_ho_b)))
    assert chk < 1e-9, f"isotonic 내보내기 불일치: {chk}"
    print(f"    np.interp 재현 오차 = {chk:.2e} (OK)", flush=True)

    print("[6/6] 저장 ...", flush=True)
    if USE_TE:
        tables = build_te_tables(df)
        np.savez(os.path.join(MODEL_DIR, "te_tables.npz"), **tables)
        print(f"    te_tables.npz: " + ", ".join(
            f"{n}={len(tables[n + '_key']):,}" for n, _, _, _ in TE_SPECS), flush=True)
    for sd, m in zip(SEEDS, models_b):
        m.save_model(os.path.join(MODEL_DIR, f"lgb_seed{sd}.txt"))
    meta = dict(feats=feats, cat_cols=CAT_COLS, prior=prior, seeds=SEEDS,
                n_rounds=n_rounds, stage_a_iters=iters_a, te_cols=te_cols,
                iso_x=xs.tolist(), iso_y=ys.tolist(),
                honest_holdout_score=dict(raw=s_raw, isotonic=s_iso))
    with open(os.path.join(MODEL_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    imp = pd.Series(models_b[0].feature_importance("gain"), index=feats).sort_values(ascending=False)
    print("\n    top 15 gain:\n" + imp.head(15).round(0).to_string(), flush=True)
    print(f"\ndone -> {MODEL_DIR}", flush=True)


if __name__ == "__main__":
    main()
