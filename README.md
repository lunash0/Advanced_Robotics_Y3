# Advanced_Robotics_Y3

첨단로봇 활용 지능형 공정모델 3차년도 (KETI) — PCB 레이업 핀 맞춤 플레이스 이상탐지.

로드셀 무게 시계열(정상 / 핀 옆면 쓸림 / 핀 눌림)을 모아
1D CNN Autoencoder(딥러닝)와 Gaussian Process Regression(통계)으로 이상을 판정한다.

- 데이터 수집 규격(단순화 버전): [docs/DATA_SPEC.md](docs/DATA_SPEC.md)
- 수집 스크립트: `collect/logger.py` — ACT1-ANA 무게를 Modbus RTU로 읽어 CSV 저장 (실기 미검증)
- 참고용(현재 미사용): [docs/HARDWARE.md](docs/HARDWARE.md), `collect/optional/`
