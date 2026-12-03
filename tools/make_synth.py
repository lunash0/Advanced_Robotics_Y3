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


def write_trial(out, k, ts, raw):
    with open(os.path.join(out, "raw", f"trial_{k:04d}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pc_time_s", "raw", "weight_g"])
        for t, r in zip(ts, raw):
            w.writerow([f"{t:.4f}", int(r), f"{r * 0.1:.2f}"])


def poll_times(dur, rng, n_err):
    """≈30 Hz 폴링 시각. 통신 오류 1회마다 타임아웃(0.2 s)만큼 빈 구간."""
    ts = np.r_[0.0, np.cumsum(rng.uniform(0.028, 0.038, int(dur / 0.028) + 10))]
    for _ in range(n_err):
        i = rng.integers(10, len(ts) - 10)
        ts[i:] += 0.2
    return ts[ts < dur]


# 경계 사례
#  - 로드셀은 핀 4개 중 1개에만 있음 → 다른 핀에서 스친 쓸림은 하중이 거의 안 잡힘(어느 방법으로도 놓침)
#  - 아주 약하게 스친 쓸림(12–25 g)
P_TOUCH, TOUCH_G = 0.0, (3.0, 14.0)
P_OTHER, OTHER_G = 0.12, (0.4, 2.5)
P_WEAK, WEAK_G = 0.07, (12.0, 25.0)


# 시나리오: 의도한 조건(label)·티칭 어긋남[mm] → 실제로 일어난 일(visual)
def outcome(label, off, rng):
    if label == "normal":
        return "normal"
    if label == "scrape":
        if off <= 1.0 and rng.random() < 0.25:
            return "normal"            # 조금 어긋났지만 접촉 없이 들어감
        if off >= 2.0 and rng.random() < 0.10:
            return "press"             # 너무 어긋나 구멍이 핀에 걸림
        return "scrape"
    if off <= 2.5 and rng.random() < 0.12:
        return "scrape"                # 핀 위에서 미끄러지며 결국 들어감
    return "press"


def severity(cls, off, rng):
    """어긋남이 클수록 세게. 쓸림 50–130 g, 눌림 50–320 g."""
    if cls == "scrape":
        return float(np.clip(50 + (off - 0.8) / 1.5 * 70 + rng.normal(0, 12), 55, 135))
    return float(np.clip(50 + (off - 2.0) / 2.0 * 230 + rng.normal(0, 30), 55, 330))


def true_force_peak(cls, t, on, peak, rng):
    f = true_force(cls, t, on, rng)
    m = f.max()
    return f * (peak / m) if m > 0 else f


def scenario(a, rng):
    n_norm, n_scr, n_prs = a.n
    # 세션(날짜·오전/오후)마다 블록 단위로 수집: 정상 몇 회 → 쓸림(어긋남 단계별) → 눌림(단계별)
    days = [dt.date(2026, 12, d) for d in (2, 3, 4, 7, 8)]
    blocks = []
    per = lambda n: np.diff(np.linspace(0, n, len(days) * 2 + 1).round().astype(int))
    for i, (nn, ns, np_) in enumerate(zip(per(n_norm), per(n_scr), per(n_prs))):
        day, pm = days[i // 2], i % 2
        trials = [("normal", 0.0)] * nn
        trials += [("scrape", float(o)) for o in np.sort(rng.choice([0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.3], ns))]
        trials += [("press", float(o)) for o in np.sort(rng.choice([2.0, 2.5, 3.0, 3.5, 4.0], np_))]
        if rng.random() < 0.5:   # 가끔 정상을 블록 사이에 섞어 찍음
            rng.shuffle(trials)
        blocks.append((day, pm, trials))

    meta, onsets = [], []
    k = 0
    for day, pm, trials in blocks:
        clock = dt.datetime.combine(day, dt.time(13, 40) if pm else dt.time(9, 50))
        clock += dt.timedelta(minutes=int(rng.integers(0, 20)))
        sess_zero = rng.normal(0, 0.5)                      # 세션마다 영점이 조금씩 다름
        for label, off in trials:
            k += 1
            vis = outcome(label, off, rng)
            # 기록: 2초 영점 구간 → 작업자가 실행(반응 0.3–1.2 s) → 접근 1.2–1.8 s → 접촉
            on = 2.0 + rng.uniform(0.3, 1.2) + rng.uniform(1.2, 1.8)
            dur = on + rng.uniform(4.2, 6.0)
            tf = np.arange(0, dur, 0.004)
            peak = severity(vis, off, rng) if vis != "normal" else 0.0
            f = true_force_peak(vis, tf, on, peak, rng) if vis != "normal" else np.zeros_like(tf)
            extra = None
            if vis == "normal" and rng.random() < P_TOUCH:      # 핀 끝에 살짝 닿고 정상으로 들어감
                amp, w = rng.uniform(*TOUCH_G), rng.uniform(0.10, 0.25)
                f = f + amp * np.exp(-0.5 * ((tf - on - w) / (w / 2)) ** 2)
                extra = "핀에 살짝 닿음" if rng.random() < 0.6 else None
            elif vis == "scrape" and rng.random() < P_OTHER:    # 로드셀 없는 다른 핀에서 스침
                f = f * (rng.uniform(*OTHER_G) / max(f.max(), 1e-6))
                extra = "다른 핀에서 스침" if rng.random() < 0.7 else None
            elif vis == "scrape" and rng.random() < P_WEAK:     # 아주 약하게 스침
                f = f * (rng.uniform(*WEAK_G) / max(f.max(), 1e-6))
                extra = "아주 약하게 스침" if rng.random() < 0.6 else None
            zero = sess_zero + rng.normal(0, 0.35) + (rng.choice([-1, 1]) * rng.uniform(0.8, 1.5)
                                                      if rng.random() < 0.12 else 0.0)
            raw_f = act1(tf, f, rng, zero, rng.uniform(0.05, 0.5))
            raw_f = np.minimum(raw_f, 3000)                 # ACT1 표시 상한 300.0 g
            n_err = int(rng.choice([0, 0, 0, 0, 0, 0, 0, 1, 1, 2]))
            ts = poll_times(dur, rng, n_err)
            raw = raw_f[(ts / 0.004).astype(int).clip(0, len(raw_f) - 1)]
            write_trial(a.out, k, ts, raw)

            notes = []
            if label != "normal":
                notes.append(f"offset {off:.1f}mm")
            if vis != label:
                notes.append({("scrape", "normal"): "접촉 없이 들어감",
                              ("scrape", "press"): "구멍이 핀에 걸림",
                              ("press", "scrape"): "핀 위에서 미끄러져 들어감"}[(label, vis)])
            if extra:
                notes.append(extra)
            if raw.max() >= 2990:
                notes.append("300 g 표시 막힘")
            base = raw[ts < 1.5]
            meta.append([f"{k:04d}", clock.isoformat(timespec="seconds"), label, vis, len(ts), f"{ts[-1]:.2f}",
                         f"{len(ts) / ts[-1]:.1f}", f"{base.mean() * 0.1:.2f}", f"{raw.max() * 0.1:.1f}", n_err,
                         "; ".join(notes)])
            if vis != "normal":
                onsets.append((f"{k:04d}", on))
            clock += dt.timedelta(seconds=int(rng.integers(55, 140)))

    with open(os.path.join(a.out, "meta.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["trial_id", "datetime", "label", "visual", "n_rows", "duration_s", "rate_hz",
                    "zero_g", "peak_g", "comm_errors", "note"])
        w.writerows(meta)
    # 사람이 그래프를 보고 표시한 시작 시점: 이상 시행 중 60개, 눈으로 보이는 상승 시작(필터 지연 ≈+40 ms, 클릭 오차)
    pick = rng.choice(len(onsets), min(60, len(onsets)), replace=False)
    with open(os.path.join(a.out, "onset_ref.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["trial_id", "onset_s"])
        for j in sorted(pick):
            tid, on = onsets[j]
            w.writerow([tid, f"{on + 0.04 + rng.normal(0, 0.025):.3f}"])
    vis = [m[3] for m in meta]
    print(f"{k}개 시행 → {a.out}/  정답(visual) 기준: 정상 {vis.count('normal')}, 쓸림 {vis.count('scrape')}, "
          f"눌림 {vis.count('press')} / 의도≠결과 {sum(m[2] != m[3] for m in meta)}건 / 시작 시점 표시 {len(pick)}개")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_synth")
    ap.add_argument("--n", type=int, nargs=3, default=[150, 75, 75], metavar=("NORMAL", "SCRAPE", "PRESS"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--scenario", action="store_true",
                    help="수집 시나리오 모사(날짜별 세션, 티칭 어긋남 정도, 의도≠결과, 통신오류, 포화, "
                         "사람이 표시한 시작 시점). 기본은 단순 점검용")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    if a.scenario:
        return scenario(a, rng)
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
