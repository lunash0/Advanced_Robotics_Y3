"""수집 PC(Windows)에서 실행: 로봇 DRL 프로그램이 보내는 샘플을 받아 시행별 CSV로 저장한다.

사용법:
    python collect/pc_receiver.py --trial 1 --out data/raw
    (먼저 이 스크립트를 실행한 뒤, 펜던트에서 DRL 프로그램을 실행한다)

DRL이 보내는 한 줄 형식 (쉼표 구분, 줄바꿈으로 끝):
    seq,ai_V,x_mm,y_mm,z_mm,tool_fz_N,phase
    phase: 0=하강 전 정지, 1=하강, 2=도착 후 정지, 9=안전정지
    마지막에 "END" 한 줄을 보내면 파일을 닫는다.

저장 파일 raw/trial_XXXX.csv 열:
    pc_time_s, seq, ai_V, force_N, tcp_x_mm, tcp_y_mm, tcp_z_mm, tool_fz_N, phase
표준 라이브러리만 사용한다.
"""
import argparse
import csv
import os
import socket
import time

N_PER_V = 3000 * 9.80665e-3 / 10.0  # ACT1 AnA FS = 3000 g 기준. 설정이 다르면 --n-per-v로 바꿀 것


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", type=int, required=True)
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=20002)
    ap.add_argument("--n-per-v", type=float, default=N_PER_V)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"trial_{a.trial:04d}.csv")
    if os.path.exists(path):
        raise SystemExit(f"이미 존재: {path} (번호를 바꾸세요)")

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((a.host, a.port))
    srv.listen(1)
    print(f"대기 중 {a.host}:{a.port} → {path}")
    conn, addr = srv.accept()
    print(f"연결됨: {addr}")

    n, t0, buf, max_f = 0, None, b"", 0.0
    with conn, open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pc_time_s", "seq", "ai_V", "force_N", "tcp_x_mm", "tcp_y_mm",
                    "tcp_z_mm", "tool_fz_N", "phase"])
        done = False
        while not done:
            chunk = conn.recv(4096)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                s = line.decode("ascii", "ignore").strip()
                if not s:
                    continue
                if s == "END":
                    done = True
                    break
                p = s.split(",")
                if len(p) != 7:
                    print("형식 오류, 건너뜀:", s)
                    continue
                now = time.perf_counter()
                t0 = now if t0 is None else t0
                v = float(p[1])
                fn = v * a.n_per_v
                max_f = max(max_f, fn)
                w.writerow([f"{now - t0:.4f}", p[0], p[1], f"{fn:.4f}", *p[2:]])
                n += 1
    srv.close()
    dur = (now - t0) if n > 1 else 0
    print(f"저장 {n}행, {dur:.2f}s, 평균 {n / dur if dur else 0:.1f} Hz, 최대 하중 {max_f:.2f} N")


if __name__ == "__main__":
    main()
