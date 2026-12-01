"""가상 데이터 생성기 — 실제 데이터가 모이기 전에 분석 코드가 끝까지 도는지 확인하는 용도.

logger.py와 똑같은 형식(data/meta.csv, data/raw/trial_XXXX.csv)으로 만든다.
** 결과 그림은 '형식 예시'일 뿐이며 실제 성능이 아니다. **

모사한 특성(사용자 파일럿 관찰 기반, 2026-12-01)
- 정상: ≈0 g, 영점이 시행마다 ±0.x~2 g 어긋나고 시행 중에도 조금씩 흔들림
- 쓸림: 50~130 g까지 올랐다가 핀을 지나가며 0 근처로 복귀 (튀었다 내려옴)
- 눌림: 50~300 g까지 올라 그대로 유지 (300 g는 ACT1 표시 상한)
- ACT1 기본 필터(응답 ≈0.85 s, 갱신 ≈12.5 Hz), 0.1 g 눈금, 수집 ≈30 Hz

사용: python tools/make_synth.py --out data_synth --n 150 75 75
"""
import argparse
import csv
import datetime as dt
import os

import numpy as np


def true_force(cls, t, on, rng):
    f = np.zeros_like(t)
    if cls == "scrape":
        peak = rng.uniform(50, 130)
        rise = rng.uniform(0.25, 0.8)
        hold = rng.uniform(0.0, 0.4) if rng.random() > 0.15 else rng.uniform(1.0, 2.0)  # 일부는 오래 걸림(애매)
        fall = rng.uniform(0.15, 0.5)
        r = np.clip((t - on) / rise, 0, 1)
        d = np.clip((t - on - rise - hold) / fall, 0, 1)
        f = peak * r * (1 - d) + rng.uniform(0, 2) * d          # 지나간 뒤 잔류 0~2 g
    elif cls == "press":
        peak = rng.uniform(50, 320)
        rise = rng.uniform(0.4, 1.2)
        relax = rng.uniform(0.0, 0.25) if rng.random() > 0.15 else rng.uniform(0.5, 0.8)  # 일부는 많이 풀림(애매)
        r = np.clip((t - on) / rise, 0, 1)
        after = np.clip(t - on - rise, 0, None)
        f = peak * r * (1 - relax * (1 - np.exp(-after / 1.5)))
    return f


def act1(t_fine, f, rng, zero, drift):
    """ACT1 출력 모사: 1차 필터(τ≈0.28 s) → 12.5 Hz 갱신 → 0.1 g 눈금, 영점 오프셋·흔들림."""
    dt_ = t_fine[1] - t_fine[0]
    a = dt_ / (0.28 + dt_)
    y = np.empty_like(f)
    acc = 0.0
    for i, v in enumerate(f):
        acc += a * (v - acc)
        y[i] = acc
    wander = drift * np.sin(2 * np.pi * t_fine / rng.uniform(4, 12) + rng.uniform(0, 6.3))
    y = y + zero + wander + rng.normal(0, 0.15, len(y))
    hold_idx = (np.floor(t_fine * 12.5) / 12.5 / dt_).astype(int).clip(0, len(y) - 1)
    y = y[hold_idx]
    return np.round(np.clip(y, -300, 300) * 10).astype(int)     # raw 정수 (1 = 0.1 g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_synth")
    ap.add_argument("--n", type=int, nargs=3, default=[150, 75, 75], metavar=("NORMAL", "SCRAPE", "PRESS"))
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    plan = sum(([c] * n for c, n in zip(["normal", "scrape", "press"], a.n)), [])
    rng.shuffle(plan)
    t0 = dt.datetime(2026, 12, 2, 10, 0, 0)
    meta, onsets = [], []
    for k, cls in enumerate(plan, 1):
        dur = rng.uniform(8.0, 10.0)
        on = rng.uniform(3.2, 4.8)                       # 2초 대기 후 실행 → 접촉
        tf = np.arange(0, dur, 0.004)
        f = true_force(cls, tf, on, rng)
        zero = rng.choice([-1, 1]) * rng.uniform(0, 1.0) * (2.0 if rng.random() < 0.15 else 1.0)
        raw_f = act1(tf, f, rng, zero, rng.uniform(0.05, 0.6))
        ts = np.cumsum(rng.uniform(0.028, 0.038, int(dur / 0.03)))
        ts = ts[ts < dur - 0.01]
        ts = np.r_[0.0, ts]
        raw = raw_f[(ts / 0.004).astype(int)]
        with open(os.path.join(a.out, "raw", f"trial_{k:04d}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["pc_time_s", "raw", "weight_g"])
            for t, r in zip(ts, raw):
                w.writerow([f"{t:.4f}", int(r), f"{r * 0.1:.2f}"])
        peak = raw.max() * 0.1
        meta.append([f"{k:04d}", (t0 + dt.timedelta(minutes=2 * k)).isoformat(), cls, cls,
                     len(ts), f"{ts[-1]:.2f}", f"{len(ts) / ts[-1]:.1f}",
                     f"{raw[:45].mean() * 0.1:.2f}", f"{peak:.1f}", 0, "synthetic"])
        if cls != "normal":
            onsets.append([f"{k:04d}", f"{on:.3f}"])

    with open(os.path.join(a.out, "meta.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["trial_id", "datetime", "label", "visual", "n_rows", "duration_s", "rate_hz",
                    "zero_g", "peak_g", "comm_errors", "note"])
        w.writerows(meta)
    with open(os.path.join(a.out, "onset_ref.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["trial_id", "onset_s"])
        w.writerows(onsets)
    print(f"{len(plan)}개 시행 생성 → {a.out}/ (정상 {a.n[0]}, 쓸림 {a.n[1]}, 눌림 {a.n[2]})")


if __name__ == "__main__":
    main()
