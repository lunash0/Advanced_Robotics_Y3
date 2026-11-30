# 두산 DRL 프로그램 초안 — 티칭펜던트(Custom Code / DRL)에 붙여넣어 실행.
# [중요] 아직 실제 로봇에서 실행해 보지 않은 초안이다.
#   - 함수 이름/인자는 두산 DRL 매뉴얼(컨트롤러 v2.8, GV02080200)에서 먼저 확인할 것.
#   - 처음에는 시편 없이 허공에서, 낮은 속도로 동작 확인 후 사용.
#
# 동작: 접근 위치에서 정지(영점 구간) → 상대 하강(비동기) → 매 루프 [하중 전압, TCP, 추정 외력] 송신
#       → 하중 > F_STOP 이면 즉시 정지 → 도착 후 정지 구간 기록 → "END" 송신

PC_IP     = "192.168.137.100"   # 수집 PC IP로 변경
PC_PORT   = 20002
AI_CH     = 1                   # ACT1 아날로그 출력을 연결한 컨트롤 박스 아날로그 입력 채널
N_PER_V   = 2.942               # ACT1 AnA FS = 3000 g 기준 (V → N)
F_STOP    = 15.0                # [N] 안전정지 하중. 로드셀 정격 29.4 N 미만 유지
DEPTH     = 5.0                 # [mm] 하강 거리 (실측 후 결정)
VEL       = 3.0                 # [mm/s] 하강 속도 (파일럿에서 결정)
HOLD_N    = 50                  # 정지 구간 샘플 수 (전·후)
LOOP_WAIT = 0.005               # [s] 루프 대기. 실제 주기는 PC 쪽 출력으로 확인

set_mode_analog_input(AI_CH, DR_ANALOG_VOLTAGE)
sock = client_socket_open(PC_IP, PC_PORT)

seq = 0
def send(phase):
    global seq
    v = get_analog_input(AI_CH)
    p, sol = get_current_posx(ref=DR_BASE)
    f = get_tool_force(DR_BASE)
    msg = "{},{:.5f},{:.4f},{:.4f},{:.4f},{:.3f},{}\n".format(seq, v, p[0], p[1], p[2], f[2], phase)
    client_socket_write(sock, msg.encode())
    seq += 1
    return v * N_PER_V

# 0) 접근 위치는 이 프로그램 실행 전 티칭 동작으로 이동해 둔다. 정지 상태 기록(영점용)
for i in range(HOLD_N):
    send(0)
    wait(LOOP_WAIT)

# 1) 상대 하강(비동기) + 기록 + 안전정지
amovel(posx(0, 0, -DEPTH, 0, 0, 0), v=VEL, a=VEL * 4, ref=DR_BASE, mod=DR_MV_MOD_REL)
stopped = False
while check_motion() != 0:
    fn = send(1)
    if fn > F_STOP:
        stop(DR_QSTOP)
        stopped = True
        break
    wait(LOOP_WAIT)

# 2) 도착(또는 정지) 후 정지 구간 기록 — 잔류 하중 확인용
for i in range(HOLD_N):
    send(9 if stopped else 2)
    wait(LOOP_WAIT)

client_socket_write(sock, "END\n".encode())
client_socket_close(sock)

# 3) 안전하게 원위치로 상승 (흡착 해제 여부는 공정 순서에 맞게 추가)
movel(posx(0, 0, DEPTH + 5, 0, 0, 0), v=20, a=40, ref=DR_BASE, mod=DR_MV_MOD_REL)
