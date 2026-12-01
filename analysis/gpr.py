"""2단계: GPR 클래스 템플릿 — 이상 유형(쓸림/눌림) 판정 + 근거 구간.

크기(피크 g)는 쓸림·눌림 범위가 겹치므로 쓰지 않고 '모양'만 비교한다.
1) 학습용 이상 시행을 AE가 찾은 시작 시점으로 정렬, 피크로 나눠 0~1 모양으로 만든다.
2) 클래스마다 GPR로 평균 모양 μ_c(t)를 추정하고, 시행 간 퍼짐 σ_c(t)도 GPR로 매끄럽게 추정한다.
   → 클래스별 '정상적인 모양의 띠' (μ ± 2σ)
3) 새 시행의 모양이 어느 띠에 더 잘 들어맞는지(로그 우도) 비교 → 유형 + 확신도.
4) 두 클래스 우도 차이가 가장 크게 벌어진 연속 구간 = 판정 근거 구간.
피크 g는 따로 '정도'로 보고한다.
"""
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, RBF, WhiteKernel

from .common import FS, PRE_S, POST_S, segment

TYPES = ["scrape", "press"]
MAX_POINTS = 1500
SIGMA_FLOOR = 0.03
EVID_MARGIN = 1.0   # 근거 구간: 시점별 로그 우도 차이가 이 값보다 확실히 큰 곳만


def to_shape(t, y, onset_s):
    rel, seg = segment(t, y, onset_s)
    peak = max(float(seg.max()), 1e-6)
    return rel, seg / peak


def _fit_gp(x, y, length=0.3, noise=0.05, seed=0):
    k = C(1.0) * RBF(length_scale=length, length_scale_bounds=(0.05, 3.0)) \
        + WhiteKernel(noise, noise_level_bounds=(1e-5, 1.0))
    gp = GaussianProcessRegressor(kernel=k, normalize_y=True, random_state=seed,
                                  n_restarts_optimizer=2)
    return gp.fit(x[:, None], y)


class GPRTemplates:
    def fit(self, shapes_by_type, seed=0):
        """shapes_by_type: {"scrape": [shape 배열, ...], "press": [...]} (모두 같은 rel 축)"""
        self.rel = np.arange(-PRE_S, POST_S + 1e-9, 1.0 / FS)
        self.mu, self.sd, self.gp = {}, {}, {}
        rng = np.random.default_rng(seed)
        for c in TYPES:
            S = np.vstack(shapes_by_type[c])
            x = np.tile(self.rel, len(S))
            y = S.ravel()
            if len(y) > MAX_POINTS:
                idx = rng.choice(len(y), MAX_POINTS, replace=False)
                x, y = x[idx], y[idx]
            gp = _fit_gp(x, y, seed=seed)
            mu = gp.predict(self.rel[:, None])
            # 시행 간 퍼짐: 시점별 잔차 표준편차를 GPR로 매끄럽게
            resid_sd = np.sqrt(np.mean((S - mu) ** 2, axis=0))
            gp_sd = _fit_gp(self.rel, resid_sd, length=0.5, noise=0.01, seed=seed)
            sd = np.maximum(gp_sd.predict(self.rel[:, None]), SIGMA_FLOOR)
            self.mu[c], self.sd[c], self.gp[c] = mu, sd, gp
        # 인접 시점 상관을 고려한 유효 표본 수 (확신도 과대 방지)
        ls = np.mean([self.gp[c].kernel_.k1.k2.length_scale for c in TYPES])
        self.n_eff = max(1.0, (PRE_S + POST_S) / ls)
        return self

    def loglik(self, shape, c):
        mu, sd = self.mu[c], self.sd[c]
        return -0.5 * ((shape - mu) / sd) ** 2 - np.log(sd)

    def classify(self, shape):
        """반환: dict(type, conf, evidence_from_s, evidence_to_s, ll)"""
        ll = {c: self.loglik(shape, c) for c in TYPES}
        scale = self.n_eff / len(shape)
        tot = np.array([ll[c].sum() * scale for c in TYPES])
        p = np.exp(tot - tot.max())
        p /= p.sum()
        k = int(np.argmax(p))
        best, other = TYPES[k], TYPES[1 - k]
        d = ll[best] - ll[other]
        a, b = _max_positive_run(d - EVID_MARGIN)
        return {"type": best, "conf": float(p[k]), "p_press": float(p[TYPES.index("press")]),
                "evidence_from_s": float(self.rel[a]), "evidence_to_s": float(self.rel[b]),
                "ll": ll}


def _max_positive_run(d):
    """d의 부분합이 최대인 연속 구간 (Kadane)."""
    best, cur, s0, a, b = -np.inf, 0.0, 0, 0, 0
    for i, v in enumerate(d):
        if cur <= 0:
            cur, s0 = v, i
        else:
            cur += v
        if cur > best:
            best, a, b = cur, s0, i
    return a, b
