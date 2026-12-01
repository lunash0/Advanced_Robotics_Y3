"""공통: 설정값, CSV 읽기, 영점 보정, 등간격 리샘플, 시작 시점 기준 구간 자르기."""
import csv
import os

import numpy as np

# ---- 설정값 (파일럿 데이터를 보고 조정) ----
FS = 20.0            # 리샘플 주기 [Hz]. ACT1 기본 필터 갱신 ≈12.5 Hz, 수집 ≈30 Hz
BASE_S = 1.5         # 영점 기준 구간: 기록 시작 후 처음 1.5초 (로봇 실행 전, logger가 2초 대기시킴)
PRE_S = 0.5          # GPR 구간: 시작 시점 0.5초 전부터
POST_S = 4.0         # GPR 구간: 시작 시점 4초 후까지
SAT_G = 299.0        # 이 이상이면 ACT1 표시 범위(0–300 g) 포화 의심
CLASSES = ["normal", "scrape", "press"]


def read_meta(data_dir):
    path = os.path.join(data_dir, "meta.csv")
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["gt"] = r.get("visual") or r["label"]  # 정답 = 눈으로 본 결과
    return rows


def read_trial(data_dir, trial_id):
    """trial_XXXX.csv → (t[s], weight_g) 배열. 같은 시각 중복은 제거."""
    path = os.path.join(data_dir, "raw", f"trial_{int(trial_id):04d}.csv")
    a = np.genfromtxt(path, delimiter=",", names=True)
    t, w = np.atleast_1d(a["pc_time_s"]), np.atleast_1d(a["weight_g"])
    keep = np.r_[True, np.diff(t) > 0]
    return t[keep], w[keep]


def resample(t, w, fs=FS):
    grid = np.arange(0.0, t[-1], 1.0 / fs)
    return grid, np.interp(grid, t, w)


def zero_correct(w, fs=FS, base_s=BASE_S):
    """기록 시작 후 base_s초 구간의 중앙값을 영점으로 빼고, 그 구간의 잡음 크기도 반환."""
    n = max(3, int(base_s * fs))
    base = w[:n]
    z = float(np.median(base))
    noise = float(np.std(base - z))
    return w - z, z, noise


def load_trial(data_dir, trial_id, fs=FS):
    """읽기 → 등간격 → 영점 보정. 반환: dict(t, y, zero_g, noise_g, peak_g)."""
    t, w = read_trial(data_dir, trial_id)
    grid, y = resample(t, w, fs)
    y, z, noise = zero_correct(y, fs)
    return {"t": grid, "y": y, "zero_g": z, "noise_g": noise,
            "peak_g": float(np.max(y)), "raw_peak_g": float(np.max(w))}


def segment(t, y, onset_s, pre=PRE_S, post=POST_S, fs=FS):
    """시작 시점 기준 [-pre, +post] 구간. 기록이 짧으면 마지막 값으로 채움."""
    rel = np.arange(-pre, post + 1e-9, 1.0 / fs)
    seg = np.interp(onset_s + rel, t, y, left=y[0], right=y[-1])
    return rel, seg


def shape_features(t, y, onset_s, fs=FS):
    """설명용 요약값: 피크, 피크까지 시간, 유지 시간(피크 50% 이상), 끝 잔류 하중."""
    rel, seg = segment(t, y, onset_s, fs=fs)
    peak = float(np.max(seg))
    after = rel >= 0
    t_peak = float(rel[np.argmax(seg)])
    hold = float(np.sum(seg[after] >= 0.5 * peak) / fs) if peak > 0 else 0.0
    tail = y[-int(0.5 * fs):]
    return {"peak_g": peak, "t_peak_s": t_peak, "hold_s": hold,
            "residual_g": float(np.mean(tail))}
