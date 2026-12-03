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
HI_FLOOR_G = 2.0  # 이상 판정 기준의 하한: 복원오차 2 g 수준(영점 흔들림 최대치)까지는 이상으로 보지 않음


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


def resolve_device(name="auto"):
    """'auto' → GPU(CUDA)가 있으면 cuda, 없으면 cpu. 'cuda'를 지정했는데 없으면 오류."""
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA를 쓸 수 없습니다. GPU용 PyTorch 설치를 확인하거나 --device cpu로 실행하세요.")
    return name


def device_info(device):
    if str(device).startswith("cuda"):
        return f"GPU ({torch.cuda.get_device_name(torch.device(device))}, CUDA {torch.version.cuda})"
    return "CPU"


class AEDetector:
    def __init__(self, seed=0, epochs=40, device="auto", batch=256, lr=1e-3):
        self.device = resolve_device(device)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        np.random.seed(seed)
        self.model = CNNAE().to(self.device)
        self.epochs, self.batch, self.lr = epochs, batch, lr

    def _to_windows(self, curves):
        X = np.concatenate([_windows(y / SCALE) for y in curves])
        return torch.from_numpy(X[:, None, :]).to(self.device)

    @torch.no_grad()
    def _eval_loss(self, X):
        self.model.eval()
        tot = sum(((self.model(X[i:i + 4096]) - X[i:i + 4096]) ** 2).sum().item() for i in range(0, len(X), 4096))
        self.model.train()
        return tot / X.numel()

    def fit(self, normal_curves, val_curves=None, test_curves=None, log=print):
        """정상 시행만으로 학습. val/test(정상 시행)는 매 에폭 손실만 기록(학습에는 쓰지 않음).

        self.history: 에폭별 train/val/test 손실, self.step_history: 스텝(배치)별 train 손실
        """
        from tqdm import tqdm
        import sys
        import time

        X = self._to_windows(normal_curves)
        Xv = self._to_windows(val_curves) if val_curves else None
        Xt = self._to_windows(test_curves) if test_curves else None
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        n_steps = -(-len(X) // self.batch)
        log(f"  장치: {device_info(self.device)}")
        log(f"  모델: CNNAE (파라미터 {sum(p.numel() for p in self.model.parameters()):,}개) · 손실: MSE · "
            f"옵티마이저: Adam(lr={self.lr:g})")
        log(f"  데이터: train {len(X):,} / val {len(Xv) if Xv is not None else 0:,} / "
            f"test {len(Xt) if Xt is not None else 0:,} 윈도우 · 배치 {self.batch} · 에폭 {self.epochs} "
            f"({n_steps} step/epoch, 총 {n_steps * self.epochs:,} step)")
        self.history, self.step_history = [], []
        self.model.train()
        t0 = time.perf_counter()
        for ep in range(self.epochs):
            perm = torch.randperm(len(X), device=X.device)
            tot = 0.0
            bar = tqdm(range(0, len(X), self.batch), desc=f"Epoch {ep + 1:>2}/{self.epochs}", unit="it",
                       ncols=110, ascii=False, file=sys.stdout, leave=True)
            for i in bar:
                xb = X[perm[i:i + self.batch]]
                loss = ((self.model(xb) - xb) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(xb)
                self.step_history.append(loss.item())
                bar.set_postfix(loss=f"{loss.item():.2e}")
            rec = {"epoch": ep + 1, "train_loss": tot / len(X),
                   "val_loss": self._eval_loss(Xv) if Xv is not None else None,
                   "test_loss": self._eval_loss(Xt) if Xt is not None else None,
                   "lr": self.lr, "elapsed_s": time.perf_counter() - t0}
            self.history.append(rec)
            bar.close()
            msg = f"             train_loss: {rec['train_loss']:.3e}"
            if Xv is not None:
                msg += f"  val_loss: {rec['val_loss']:.3e}"
            if Xt is not None:
                msg += f"  test_loss: {rec['test_loss']:.3e}"
            tqdm.write(msg, file=sys.stdout)
        best = min(self.history, key=lambda r: r["val_loss"] if r["val_loss"] is not None else r["train_loss"])
        log(f"  학습 완료 {time.perf_counter() - t0:.1f}s · 최종 train {self.history[-1]['train_loss']:.2e}"
            + (f" · val {self.history[-1]['val_loss']:.2e} (최저 {best['val_loss']:.2e} @ epoch {best['epoch']})"
               if Xv is not None else ""))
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

    def calibrate(self, normal_val_curves, k_hi=1.5, min_hi_g=HI_FLOOR_G):
        """정상 검증 시행으로 기준값 결정.

        tau_lo(시작 시점 역추적용) = 정상 시점별 오차 99 % → 잡음 수준까지 거슬러 올라가 초입을 잡음
        tau_hi(이상 판정용)       = max(정상 최대 × k_hi, min_hi_g에 해당하는 오차)
          검증 정상 수십 개만으로 정하면 기준이 너무 빡빡해져, 그보다 큰 영점 흔들림(1~2 g)에 걸릴 수 있음
        """
        e_all = [self.errors(y) for y in normal_val_curves]
        self.tau_lo = float(np.quantile(np.concatenate(e_all), 0.99))
        self.tau_hi = float(max(max(_smooth(e).max() for e in e_all) * k_hi, (min_hi_g / SCALE) ** 2))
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
