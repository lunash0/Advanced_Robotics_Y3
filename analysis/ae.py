"""1단계: 1D CNN 오토인코더 — 이상 여부 + 이상 시작 시점.

정상 시행만으로 짧은 구간(윈도우)을 복원하도록 학습한다.
- 시점별 복원오차 e(t): 그 시점을 포함한 윈도우들에서의 오차 평균
- 이상 점수: e(t)를 짧게 평균(이동평균)한 값의 최대
- 시작 시점: 이동평균이 높은 기준(tau_hi)을 처음 넘은 곳에서 거꾸로 돌아가
  e(t)가 낮은 기준(tau_lo, 정상 잡음 수준) 아래였던 마지막 시점의 다음
  → 영점 흔들림(1~2 g) 하나만으로는 높은 기준을 넘지 않고, 실제 하중 상승은 초입까지 거슬러 잡음
"""
import numpy as np
import torch
from torch import nn

WIN = 32          # 윈도우 길이 [샘플] = 1.6 s @20 Hz
SCALE = 10.0      # 입력 정규화 [g]
SMOOTH = 5        # 이동평균 길이 [샘플]
MAX_BACK = 20     # 시작 시점을 거슬러 찾는 최대 범위 [샘플] = 1 s


class CNNAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(1, 16, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 8, 3, padding=1), nn.ReLU())           # 병목: 8채널 × 8
        self.dec = nn.Sequential(
            nn.Upsample(scale_factor=2), nn.Conv1d(8, 32, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2), nn.Conv1d(32, 16, 5, padding=2), nn.ReLU(),
            nn.Conv1d(16, 1, 5, padding=2))

    def forward(self, x):
        return self.dec(self.enc(x))


def _windows(y):
    if len(y) < WIN:
        y = np.pad(y, (0, WIN - len(y)), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(y, WIN).astype(np.float32)


def _smooth(e):
    return np.convolve(e, np.ones(SMOOTH) / SMOOTH, mode="same")


class AEDetector:
    def __init__(self, seed=0, epochs=40, device="cpu"):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.model = CNNAE().to(device)
        self.epochs, self.device = epochs, device

    def fit(self, normal_curves, log=print):
        X = np.concatenate([_windows(y / SCALE) for y in normal_curves])
        X = torch.from_numpy(X[:, None, :]).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        self.model.train()
        for ep in range(self.epochs):
            perm = torch.randperm(len(X))
            tot = 0.0
            for i in range(0, len(X), 256):
                xb = X[perm[i:i + 256]]
                loss = ((self.model(xb) - xb) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(xb)
            if ep % 10 == 9 or ep == self.epochs - 1:
                log(f"  AE epoch {ep + 1:3d}/{self.epochs}  loss {tot / len(X):.5f}")
        return self

    @torch.no_grad()
    def errors(self, y):
        """시점별 복원오차 e(t) (길이 = len(y)).

        t 시점의 오차는 't로 끝나는 윈도우'의 마지막 칸 오차만 쓴다(인과적).
        여러 윈도우를 평균하면 뒤에 올 하중 상승이 앞 시점 오차로 번져 시작 시점이 일찍 찍힌다.
        """
        self.model.eval()
        W = _windows(y / SCALE)
        R = self.model(torch.from_numpy(W[:, None, :]).to(self.device)).cpu().numpy()[:, 0]
        sq = (R - W) ** 2
        e = np.r_[sq[0, :WIN - 1], sq[:, -1]]
        return e[:len(y)]

    def calibrate(self, normal_val_curves, k_hi=1.5):
        """정상 검증 시행으로 기준값 결정."""
        e_all = [self.errors(y) for y in normal_val_curves]
        self.tau_lo = float(np.quantile(np.concatenate(e_all), 0.99))
        self.tau_hi = float(max(_smooth(e).max() for e in e_all) * k_hi)
        return self

    def score(self, y):
        return float(_smooth(self.errors(y)).max())

    def detect(self, t, y):
        """반환: (이상 여부, 이상 점수, 시작 시점[s] 또는 None, e(t))"""
        e = self.errors(y)
        s = _smooth(e)
        hit = np.flatnonzero(s > self.tau_hi)
        if len(hit) == 0:
            return False, float(s.max()), None, e
        i = hit[0]
        stop = max(0, i - MAX_BACK)
        while i > stop and e[i - 1] >= self.tau_lo:
            i -= 1
        return True, float(s.max()), float(t[i]), e


def threshold_onset(t, y, level):
    """비교용 단순 기준: 무게가 level[g]를 처음 넘은 시점."""
    hit = np.flatnonzero(y > level)
    return (True, float(t[hit[0]])) if len(hit) else (False, None)
