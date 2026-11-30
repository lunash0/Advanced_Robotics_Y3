# Advanced_Robotics_Y3

첨단로봇 활용 지능형 공정모델 3차년도 (KETI) — PCB 레이업 핀 맞춤 삽입 이상탐지.

로드셀 하중 + 로봇 TCP 스트로크로 하중-스트로크 곡선을 만들고,
1D CNN Autoencoder(딥러닝)와 Gaussian Process Regression(통계)으로 정상/경미한 이상/심각한 이상을 판정한다.

- 데이터 수집 규격: [docs/DATA_SPEC.md](docs/DATA_SPEC.md)
- 장비 구성·설정·수집 방식: [docs/HARDWARE.md](docs/HARDWARE.md)
- 수집 코드(초안, 실기 미검증): `collect/pc_receiver.py`(PC 수신·저장), `collect/insert_and_log.drl.py`(로봇 DRL)
