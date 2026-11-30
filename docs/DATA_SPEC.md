# 데이터 수집 규격 (단순화 버전)

목표: 최대한 간단하게. ACT1 설정은 바꾸지 않고, 로봇 쪽 기록 없이 **로드셀 무게의 시계열**만 모은다.
가로축은 시간이다(모든 시행을 같은 티칭 프로그램·같은 속도로 실행하므로 시간이 이동거리를 대신함).

## 1. 3가지 경우 (사전 티칭 실험 기준, 인디케이터 표시 g)

| 라벨 | 상황 | 대략 값 |
|---|---|---|
| `normal` | 정상 삽입 | ≈ 0 g |
| `scrape` | 핀 옆면을 쓸면서 삽입 | ≈ 50–60 g |
| `press` | 구멍과 핀이 어긋나 핀이 시편을 누름 | ≈ 120–130 g |

## 2. 준비 (수집 노트북, Windows)

1. USB-RS485 변환기로 ACT1에 연결 (현재 Instrument Manager가 쓰는 것과 동일)
2. `pip install minimalmodbus pyserial`
3. Instrument Manager 연결 화면의 **COM 포트 / Baudrate / Address** 확인 후 Instrument Manager 종료
4. `python collect/logger.py --port COM3 --baud 9600 --addr 1 --check` → 출력 g 값이 인디케이터 화면과 같은지 확인
5. 실험 시작 전 시편 없이 ACT1 영점(0) 확인

## 3. 시행 1회 절차 (매번 똑같이)

```
python collect/logger.py --port COM3 --trial 1 --label normal
  ① 기록 시작 메시지 확인
  ② 펜던트에서 티칭 프로그램 실행
  ③ 동작이 끝나고 1~2초 뒤 Enter
  ④ 눈으로 본 결과 입력 (n/s/p), 메모 입력
```

- 실패·이상한 시행도 지우지 말고 메모를 남긴다. 원본 CSV는 수정하지 않는다.
- trial 번호는 날짜가 바뀌어도 이어서 증가시킨다.

## 4. 저장 형태

```
data/
 ├ meta.csv            trial_id, datetime, label, visual, n_rows, duration_s, rate_hz, peak_g, comm_errors, note
 └ raw/
    ├ trial_0001.csv   pc_time_s, raw, weight_g
    └ ...
```

## 5. 수량

| 라벨 | 목표 | 최소 |
|---|---|---|
| normal | 150 (학습 100 / 검증 25 / 테스트 25) | 60 |
| scrape | 75 | 30 |
| press | 75 | 30 |

## 6. 그대로 두는 것 (확인만)

- ACT1 필터 기본값(응답 0.85 s, 약 12.5 Hz): 첫 몇 개 곡선을 보고 쓸림 구간이 너무 뭉개질 때만 재검토
- 아날로그 출력·로봇 위치·DRL 코드: 사용하지 않음 (`docs/HARDWARE.md`, `collect/optional/`은 참고용)
