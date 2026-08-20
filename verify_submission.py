# -*- coding: utf-8 -*-
"""제출 전 최종 검증 — 평가 서버 환경을 그대로 흉내내어 script.py 를 실행한다.

  python verify_submission.py

수행 항목:
  1. submit/ 구조가 대회 규격과 일치하는지
  2. build_features 가 train.py 와 script.py 사이에서 동일한지
  3. 격리된 임시 디렉토리에서 script.py 실행 (읽기전용 data/ 주입)
  4. output/submission.csv 의 컬럼/행수/확률범위 검증
  5. submit.zip 생성 및 최상위 구조 확인
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
SUBMIT = os.path.join(ROOT, "submit")
SAMPLE_TEST = os.path.join(ROOT, "open", "data", "test.csv")

ok = True


def check(label, cond, detail=""):
    global ok
    mark = "PASS" if cond else "FAIL"
    if not cond:
        ok = False
    print(f"  [{mark}] {label}" + (f"  — {detail}" if detail else ""))
    return cond


def extract_bf(path):
    src = open(path, encoding="utf-8").read()
    m = re.search(r"^def build_features.*?(?=^def |^# =====|^\Z)", src, re.S | re.M)
    if not m:
        return None
    lines = [l.rstrip() for l in m.group(0).split("\n")]
    return "\n".join(l for l in lines if l.strip() and not l.strip().startswith("#"))


print("=" * 70)
print("1) 제출 구조 검사")
print("=" * 70)
check("submit/script.py 존재", os.path.isfile(os.path.join(SUBMIT, "script.py")))
check("submit/requirements.txt 존재", os.path.isfile(os.path.join(SUBMIT, "requirements.txt")))
check("submit/model/ 디렉토리 존재", os.path.isdir(os.path.join(SUBMIT, "model")))
models = [f for f in os.listdir(os.path.join(SUBMIT, "model"))] if os.path.isdir(os.path.join(SUBMIT, "model")) else []
lgb_models = [f for f in models if f.startswith("lgb_seed") and f.endswith(".txt")]
check("model/lgb_seed*.txt 존재", len(lgb_models) > 0, f"{len(lgb_models)}개")
check("model/meta.json 존재", "meta.json" in models)
check("requirements.txt 에 scikit-learn 없음",
      "scikit-learn" not in open(os.path.join(SUBMIT, "requirements.txt")).read(),
      "피클 버전 불일치 위험 제거")

print()
print("=" * 70)
print("2) build_features 일치 검사")
print("=" * 70)
a = extract_bf(os.path.join(ROOT, "train.py"))
b = extract_bf(os.path.join(SUBMIT, "script.py"))
check("train.py 와 script.py 의 build_features 동일", a is not None and a == b)


def extract_te(path):
    src = open(path, encoding="utf-8").read()
    m = re.search(r"^TE_SPECS = \[.*?^    return df\n(?=# =)", src, re.S | re.M)
    if not m:
        return None
    lines = [l.rstrip() for l in m.group(0).split("\n")]
    return "\n".join(l for l in lines if l.strip() and not l.strip().startswith("#"))


ta = extract_te(os.path.join(ROOT, "train.py"))
tb = extract_te(os.path.join(SUBMIT, "script.py"))
check("train.py 와 script.py 의 TE 공유블록 동일", ta is not None and ta == tb)

meta = json.load(open(os.path.join(SUBMIT, "model", "meta.json"))) if "meta.json" in models else {}
_te_on = bool(meta.get("te_cols"))
_npz = os.path.isfile(os.path.join(SUBMIT, "model", "te_tables.npz"))
# TE 사용 시에만 테이블이 있어야 하고, 미사용 시에는 없어야 한다 (구성 일관성)
check(f"TE 구성 일관성 (te_cols={'있음' if _te_on else '없음'})", _te_on == _npz,
      f"te_tables.npz {'존재' if _npz else '없음'}")
check("meta 에 target_mean 잔존 없음", "target_mean" not in meta,
      "재중심화는 규정 §5 위반이라 제거됨")
if meta:
    print(f"       feats={len(meta['feats'])}  prior={meta['prior']:.5f}  "
          f"TE={'ON' if _te_on else 'OFF'}  iso_nodes={len(meta.get('iso_x', []))}")
    hs = meta.get("honest_holdout_score") or {}
    if hs:
        print("       정직한 홀드아웃 점수: " + "  ".join(f"{k}={v:.1f}" for k, v in hs.items()))

print()
print("=" * 70)
print("3) 격리 실행 (평가 서버 재현)")
print("=" * 70)
tmp = tempfile.mkdtemp(prefix="evalsim_")
try:
    for item in ["script.py", "requirements.txt", "model"]:
        src = os.path.join(SUBMIT, item)
        dst = os.path.join(tmp, item)
        (shutil.copytree if os.path.isdir(src) else shutil.copy2)(src, dst)
    os.makedirs(os.path.join(tmp, "data"))
    shutil.copy2(SAMPLE_TEST, os.path.join(tmp, "data", "test.csv"))
    os.chmod(os.path.join(tmp, "data"), 0o555)  # 읽기전용 재현

    r = subprocess.run([sys.executable, "script.py"], cwd=tmp,
                       capture_output=True, text=True, timeout=1800)
    print("  --- script.py stdout ---")
    for line in (r.stdout or "").strip().split("\n"):
        print("   ", line)
    if r.returncode != 0:
        print("  --- stderr ---")
        print((r.stderr or "")[-3000:])
    check("script.py 정상 종료", r.returncode == 0, f"exit={r.returncode}")

    out = os.path.join(tmp, "output", "submission.csv")
    if check("output/submission.csv 생성", os.path.isfile(out)):
        import pandas as pd
        sub = pd.read_csv(out)
        test = pd.read_csv(SAMPLE_TEST, encoding="utf-8-sig")
        check("컬럼 == [row_id, control_success]",
              list(sub.columns) == ["row_id", "control_success"], str(list(sub.columns)))
        check("행 수 == test.csv 행 수", len(sub) == len(test), f"{len(sub)} vs {len(test)}")
        check("row_id 순서/값 일치", list(sub.row_id) == list(test.row_id))
        v = sub.control_success
        check("확률이 [0,1] 범위", bool((v >= 0).all() and (v <= 1).all()),
              f"min={v.min():.4f} max={v.max():.4f}")
        check("NaN 없음", not v.isna().any())
        print(f"       mean_p={v.mean():.4f}")
finally:
    os.chmod(os.path.join(tmp, "data"), 0o755)
    shutil.rmtree(tmp, ignore_errors=True)

print()
print("=" * 70)
print("4) 대회 규정 준수 검사 (§5 각 행 독립 예측 / §6 사용 금지 정보)")
print("=" * 70)
import io
import tokenize as _tk


def _code_only(path):
    """주석과 문자열(docstring 포함)을 제거해 '실행되는 코드 토큰'만 남긴다."""
    out = []
    with open(path, "rb") as fh:
        for tok in _tk.tokenize(fh.readline):
            if tok.type in (_tk.COMMENT, _tk.STRING, _tk.NL, _tk.NEWLINE):
                continue
            out.append((tok.start[0], tok.string))
    return out


_toks = _code_only(os.path.join(SUBMIT, "script.py"))
_banned = {
    "recenter(": "평가셋 전체 평균에서 시프트를 역산하는 사후 보정",
    "groupby": "평가 데이터 내부 집계",
    "value_counts": "평가 데이터 내부 빈도",
    "expanding": "평가 데이터 순서 기반 누적",
    "rolling": "평가 데이터 순서 기반 rolling",
    "cumsum": "평가 데이터 순서 기반 누적",
    "rank(": "평가 데이터 전체 순위",
    "mean": "테스트 전체 평균",
    "quantile": "평가 데이터 전체 분포",
}
_hits = []
_names = {n.rstrip("(") for n in _banned}
for _ln, _s in _toks:
    if _s in _names:
        _pat = _s if _s + "(" in _banned else _s
        _why = _banned.get(_pat) or _banned.get(_pat + "(", "")
        _hits.append(f"L{_ln} `{_s}` ({_why})")
check("script.py 에 평가셋 전역 연산 없음", not _hits, "; ".join(_hits) if _hits else "정적 검사 통과")

# 행 독립성 동적 증명: 전체 예측 vs 부분집합/순서섞음 예측이 완전히 일치해야 한다
tmp2 = tempfile.mkdtemp(prefix="rowindep_")
try:
    for item in ["script.py", "model"]:
        src2 = os.path.join(SUBMIT, item)
        dst2 = os.path.join(tmp2, item)
        (shutil.copytree if os.path.isdir(src2) else shutil.copy2)(src2, dst2)
    os.makedirs(os.path.join(tmp2, "data"))
    import pandas as pd
    base_df = pd.read_csv(SAMPLE_TEST, encoding="utf-8-sig")
    if len(base_df) < 40:  # 샘플이 작으면 복제해 의미 있는 크기로
        base_df = pd.concat([base_df] * 40, ignore_index=True)
        base_df["row_id"] = [f"R{i:06d}" for i in range(len(base_df))]

    def _predict(frame):
        frame.to_csv(os.path.join(tmp2, "data", "test.csv"), index=False, encoding="utf-8-sig")
        rr = subprocess.run([sys.executable, "script.py"], cwd=tmp2,
                            capture_output=True, text=True, timeout=1800)
        if rr.returncode != 0:
            raise RuntimeError((rr.stderr or "")[-2000:])
        out2 = pd.read_csv(os.path.join(tmp2, "output", "submission.csv"))
        return dict(zip(out2.row_id, out2.control_success))

    full = _predict(base_df)
    half = _predict(base_df.iloc[: len(base_df) // 2].copy())
    shuf = _predict(base_df.sample(frac=1.0, random_state=7).reset_index(drop=True))
    d_half = max((abs(full[k] - v) for k, v in half.items()), default=0.0)
    d_shuf = max((abs(full[k] - v) for k, v in shuf.items()), default=0.0)
    check("행 독립성: 절반만 넣어도 예측 동일", d_half < 1e-12, f"최대차={d_half:.2e}")
    check("행 독립성: 순서를 섞어도 예측 동일", d_shuf < 1e-12, f"최대차={d_shuf:.2e}")
    print("       -> 각 행의 예측이 다른 평가 행에 의존하지 않음을 실행으로 증명")
except Exception as e:
    check("행 독립성 검사 수행", False, str(e)[:300])
finally:
    shutil.rmtree(tmp2, ignore_errors=True)

print()
print("=" * 70)
print("5) submit.zip 생성")
print("=" * 70)
zpath = os.path.join(ROOT, "submit.zip")
if os.path.exists(zpath):
    os.remove(zpath)
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for item in ["script.py", "requirements.txt"]:
        z.write(os.path.join(SUBMIT, item), item)
    mdir = os.path.join(SUBMIT, "model")
    for f in sorted(os.listdir(mdir)):
        z.write(os.path.join(mdir, f), os.path.join("model", f))

with zipfile.ZipFile(zpath) as z:
    names = z.namelist()
tops = sorted({n.split("/")[0] for n in names})
check("zip 최상위 == {model, requirements.txt, script.py}",
      tops == ["model", "requirements.txt", "script.py"], str(tops))
size_mb = os.path.getsize(zpath) / 1e6
check("zip 용량 10GB 이내", size_mb < 10000, f"{size_mb:.2f} MB")
print(f"       내용물: {names}")

print()
print("=" * 70)
print("전체 결과:", "모두 통과 — 제출 가능" if ok else "실패 항목 있음 — 제출 금지")
print("=" * 70)
sys.exit(0 if ok else 1)
