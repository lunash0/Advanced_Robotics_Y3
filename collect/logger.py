"""ACT1-ANA(LAUMAS TLB 계열) 무게값을 RS-485(Modbus RTU)로 읽어 시행별 CSV로 저장한다.

준비
    pip install minimalmodbus pyserial
    Instrument Manager는 반드시 종료(같은 COM 포트를 동시에 못 씀)

1) 연결 확인 (화면 숫자와 같은지 비교)
    python collect/logger.py --port COM3 --check
2) 시행 기록 (--trial 생략 시 다음 번호 자동)
    python collect/logger.py --port COM3 --label normal
    → 기록 시작 → "실행하세요" 표시(2초 영점 구간) 후 펜던트 실행 → 동작 끝나고 2초 뒤 Enter
    → 눈으로 본 결과(n/s/p)와 메모 입력

저장
    data/raw/trial_0001.csv : pc_time_s, raw, weight_g   (원본, 수정 금지)
    data/meta.csv           : 시행당 1행 (trial_id, datetime, label, visual, n_rows, duration_s,
                              rate_hz, zero_g, peak_g, comm_errors, note)

레지스터 근거: LAUMAS TLB4 Communication Protocols v1.12 p.10
    40008 GROSS WEIGHT H, 40009 GROSS WEIGHT L (0 기준 주소 7, 2개), 기능코드 03.
    ACT1-ANA(TLB)도 같은 배치인지 --check 로 화면 값과 대조해 확인할 것.
"""
import argparse
import csv
import datetime as dt
import glob
import os
import re
import sys
import time

import minimalmodbus
import serial

REG_GROSS = 7          # 40008 - 40001
BASE_WAIT_S = 2.0      # 로봇 실행 전 영점 기준 구간
SAT_G = 299.0          # ACT1 현재 보정 범위 0–300 g → 이 이상이면 포화 의심
META_COLS = ["trial_id", "datetime", "label", "visual", "n_rows", "duration_s", "rate_hz",
             "zero_g", "peak_g", "comm_errors", "note"]


def open_inst(a):
    inst = minimalmodbus.Instrument(a.port, a.addr)
    inst.serial.baudrate = a.baud
    inst.serial.bytesize = 8
    inst.serial.parity = {"N": serial.PARITY_NONE, "E": serial.PARITY_EVEN,
                          "O": serial.PARITY_ODD}[a.parity]
    inst.serial.stopbits = a.stop
    inst.serial.timeout = 0.2
    inst.clear_buffers_before_each_transaction = True
    return inst


def read_raw(inst):
    # 상위 워드 먼저(H, L), 부호 있는 32비트
    return inst.read_long(REG_GROSS, functioncode=3, signed=True,
                          byteorder=minimalmodbus.BYTEORDER_BIG)


def enter_pressed():
    if os.name == "nt":
        import msvcrt
        while msvcrt.kbhit():
            if msvcrt.getwch() in ("\r", "\n"):
                return True
        return False
    import select
    if select.select([sys.stdin], [], [], 0)[0]:
        sys.stdin.readline()
        return True
    return False


def next_trial(raw_dir):
    nums = [int(m.group(1)) for p in glob.glob(os.path.join(raw_dir, "trial_*.csv"))
            if (m := re.search(r"trial_(\d+)\.csv$", p))]
    return max(nums, default=0) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="예: COM3 (Instrument Manager 연결 화면에서 확인)")
    ap.add_argument("--baud", type=int, default=9600)
    ap.add_argument("--addr", type=int, default=1)
    ap.add_argument("--parity", default="N", choices=["N", "E", "O"])
    ap.add_argument("--stop", type=int, default=1)
    ap.add_argument("--scale", type=float, default=0.1,
                    help="raw → g 배율. 화면이 소수 1자리(0.0 g)면 0.1. --check로 확인")
    ap.add_argument("--check", action="store_true", help="10회 읽어 화면과 비교만 함")
    ap.add_argument("--trial", type=int, help="생략하면 data/raw의 마지막 번호 + 1")
    ap.add_argument("--label", choices=["normal", "scrape", "press"],
                    help="의도한 조건: normal=정상, scrape=핀 옆면 쓸림, press=핀이 시편을 누름")
    ap.add_argument("--out", default="data")
    ap.add_argument("--interval", type=float, default=0.0,
                    help="읽기 간격[s]. 0이면 가능한 한 빠르게")
    a = ap.parse_args()

    inst = open_inst(a)

    if a.check:
        for _ in range(10):
            r = read_raw(inst)
            print(f"raw={r:>8d}  →  {r * a.scale:.1f} g   (인디케이터 화면 숫자와 같은지 확인)")
            time.sleep(0.5)
        return

    if a.label is None:
        ap.error("--label 이 필요합니다 (확인만 하려면 --check)")

    raw_dir = os.path.join(a.out, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    trial = a.trial or next_trial(raw_dir)
    path = os.path.join(raw_dir, f"trial_{trial:04d}.csv")
    if os.path.exists(path):
        sys.exit(f"이미 존재: {path} (번호를 바꾸세요)")

    rows, errors = [], 0
    print(f"[trial {trial:04d} / {a.label}] 기록 시작. 영점 구간 {BASE_WAIT_S:.0f}초 — 아직 로봇 실행하지 마세요.")
    t0 = time.perf_counter()
    told = False
    try:
        while not enter_pressed():
            now = time.perf_counter() - t0
            if not told and now >= BASE_WAIT_S:
                print(">>> 지금 펜던트에서 실행하세요. 동작이 끝나고 2초 뒤 Enter.")
                told = True
            try:
                r = read_raw(inst)
            except (minimalmodbus.ModbusException, serial.SerialException, OSError):
                errors += 1
                continue
            rows.append((time.perf_counter() - t0, r))
            if a.interval:
                time.sleep(a.interval)
    except KeyboardInterrupt:
        print("\nCtrl+C — 지금까지 기록한 내용을 저장합니다.")

    if not rows:
        sys.exit("기록된 값이 없습니다 (통신 설정 확인, --check).")

    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pc_time_s", "raw", "weight_g"])
        for t, r in rows:
            w.writerow([f"{t:.4f}", r, f"{r * a.scale:.2f}"])

    dur = rows[-1][0]
    hz = len(rows) / dur if dur else 0.0
    peak = max(r for _, r in rows) * a.scale
    base = [r for t, r in rows if t < BASE_WAIT_S * 0.75]
    zero = sum(base) / len(base) * a.scale if base else float("nan")
    print(f"저장: {path}  {len(rows)}행, {dur:.1f}s, {hz:.1f} Hz, 영점 {zero:+.1f} g, "
          f"최대 {peak:.1f} g, 통신오류 {errors}회")
    if peak >= SAT_G:
        print("[주의] 300 g 부근 — ACT1 표시 범위 포화일 수 있음. 메모에 남겨 주세요.")
    if dur < BASE_WAIT_S + 2:
        print("[주의] 기록이 너무 짧습니다. 영점 구간과 동작이 모두 담겼는지 확인하세요.")

    visual = input("눈으로 본 결과 (n=정상 / s=쓸림 / p=눌림, Enter=의도와 같음): ").strip().lower()
    visual = {"n": "normal", "s": "scrape", "p": "press"}.get(visual, a.label)
    note = input("메모 (없으면 Enter): ").strip()

    meta = os.path.join(a.out, "meta.csv")
    new = not os.path.exists(meta)
    with open(meta, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(META_COLS)
        w.writerow([f"{trial:04d}", dt.datetime.now().isoformat(timespec="seconds"), a.label,
                    visual, len(rows), f"{dur:.2f}", f"{hz:.1f}", f"{zero:.2f}", f"{peak:.1f}",
                    errors, note])


if __name__ == "__main__":
    main()
