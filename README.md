# Advanced_Robotics_Y3

첨단로봇 활용 지능형 공정모델 3차년도 (KETI) — PCB 레이업 핀 맞춤 플레이스 이상탐지.

로드셀 무게 시계열(정상 / 핀 옆면 쓸림 / 핀 눌림)을 모아
**1D CNN 오토인코더(딥러닝)로 이상 여부와 시작 시점**을, **GPR 클래스 템플릿(통계)으로 이상 유형과 근거**를 판정한다.
쓸림과 눌림은 크기 범위가 겹치므로 크기가 아니라 곡선 모양으로 구분하고, 크기는 '정도'로 따로 보고한다.

| 문서 | 내용 |
|---|---|
| [docs/DATA_SPEC.md](docs/DATA_SPEC.md) | 수집 절차·저장 형식·수량 |
| [docs/MODEL.md](docs/MODEL.md) | 모델 흐름과 2026-11-30 계획 대비 수정 사항 |
| [docs/HARDWARE.md](docs/HARDWARE.md) | 장비·ACT1 설정·통신 |

| 코드 | 역할 |
|---|---|
| `collect/logger.py` | ACT1 무게를 Modbus RTU로 읽어 시행별 CSV 저장 (가짜 장치로 저장 경로만 점검, 실기 미검증) |
| `analysis/run.py` | 전체 파이프라인: AE → GPR → 지표·그림 (`python -m analysis.run --data data --out results`) |
| `analysis/label_onset.py` | 이상 시작 시점 정답 표시 도구 |
| `tools/make_synth.py` | 가상 데이터 생성 (코드 점검용, 결과는 실제 성능 아님) |

```
pip install -r requirements.txt
```
