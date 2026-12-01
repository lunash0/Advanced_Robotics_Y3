"""전체 파이프라인: 데이터 읽기 → 분할 → AE(이상 여부·시작 시점) → GPR(유형·근거) → 지표·그림 저장.

사용:
    python -m analysis.run --data data --out results
    python -m analysis.run --data data_synth --out results_synth     (가상 데이터로 점검)

입력
    data/meta.csv, data/raw/trial_XXXX.csv  (collect/logger.py가 만든 형식)
    data/onset_ref.csv (선택)  trial_id,onset_s — 사람이 표시한 이상 시작 시점 (analysis/label_onset.py)
출력 (--out)
    predictions.csv   시행별 판정 결과(이상 여부·유형·확신도·정도·시작 시점·근거 구간)
    metrics.json      지표 수치
    split.csv         학습/검증/테스트 분할
    fig1_detect_roc.png       이상 검출 ROC: AE vs 피크값 기준
    fig2_onset_error.png      시작 시점 오차: 단순 기준 3 g / 10 g vs AE
    fig3_confusion.png        3클래스 혼동행렬: 기존 계획(피크 기준 규칙) vs 수정(AE+GPR)
    fig4_gpr_templates.png    GPR 클래스 템플릿(모양 띠)
    fig5_explain_XXXX.png     시행별 설명 그림
"""
import argparse
import csv
import json
import os

import numpy as np

from .common import CLASSES, FS, SAT_G, load_trial, read_meta, shape_features
from .ae import AEDetector, threshold_onset
from .gpr import TYPES, GPRTemplates, to_shape

THR_LOW, THR_HIGH = 3.0, 10.0   # 비교용 단순 기준 [g]


# ---------------------------------------------------------------- 분할
def make_split(meta, seed):
    rng = np.random.default_rng(seed)
    split = {}
    for c in CLASSES:
        ids = sorted(r["trial_id"] for r in meta if r["gt"] == c)
        rng.shuffle(ids)
        n = len(ids)
        if c == "normal":   # 학습 2/3 · 검증 1/6 · 테스트 1/6 (150개 → 100/25/25)
            n_tr = max(1, round(n * 2 / 3))
            n_va = max(1, round(n / 6)) if n >= 3 else 0
            parts = [("train", ids[:n_tr]), ("val", ids[n_tr:n_tr + n_va]), ("test", ids[n_tr + n_va:])]
        else:               # 템플릿 학습 60% · 테스트 40% (75개 → 45/30)
            n_tr = max(1, round(n * 0.6))
            parts = [("train", ids[:n_tr]), ("test", ids[n_tr:])]
        for name, part in parts:
            for i in part:
                split[i] = name
    return split


def read_onset_ref(path):
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {f"{int(r['trial_id']):04d}": float(r["onset_s"]) for r in csv.DictReader(f)}


# ---------------------------------------------------------------- 지표
def auroc(scores, labels):
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(np.mean([(p > neg).mean() + 0.5 * (p == neg).mean() for p in pos]))


def roc_curve(scores, labels):
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    th = np.r_[np.inf, np.sort(np.unique(s))[::-1]]
    tpr = [((s >= t) & (y == 1)).sum() / max(1, (y == 1).sum()) for t in th]
    fpr = [((s >= t) & (y == 0)).sum() / max(1, (y == 0).sum()) for t in th]
    return np.array(fpr), np.array(tpr)


def binary_stats(pred, labels):
    p, y = np.asarray(pred, bool), np.asarray(labels, bool)
    tp, fp, fn, tn = (p & y).sum(), (p & ~y).sum(), (~p & y).sum(), (~p & ~y).sum()
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return {"f1": float(2 * prec * rec / max(1e-9, prec + rec)), "recall": float(rec),
            "fpr": float(fp / max(1, fp + tn)), "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def confusion(gt, pred):
    m = np.zeros((3, 3), int)
    for g, p in zip(gt, pred):
        m[CLASSES.index(g), CLASSES.index(p)] += 1
    return m


def fit_peak_threshold(peaks, types):
    """기존 계획의 규칙: 최대 하중 ≥ θ 이면 눌림. 학습 데이터에서 정확도가 가장 높은 θ."""
    peaks, types = np.asarray(peaks), np.asarray(types)
    best = (-1, 90.0)
    for th in np.unique(peaks):
        acc = np.mean(np.where(peaks >= th, "press", "scrape") == types)
        if acc > best[0]:
            best = (acc, float(th))
    return best[1]


# ---------------------------------------------------------------- 그림
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for f in ["Malgun Gothic", "AppleGothic", "NanumGothic"]:
        try:
            from matplotlib import font_manager
            font_manager.findfont(f, fallback_to_default=False)
            plt.rcParams["font.family"] = f
            break
        except Exception:
            continue
    plt.rcParams["axes.unicode_minus"] = False
    return plt


COL = {"normal": "#2E7D4F", "scrape": "#C77C0E", "press": "#B0322A", "ae": "#1F3A68", "thr": "#8A8F98"}


def fig_roc(out, rocs, aucs):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 4.5), dpi=150)
    for name, (fpr, tpr), col in zip(rocs, rocs.values(), [COL["ae"], COL["thr"]]):
        ax.plot(fpr, tpr, color=col, lw=2, label=f"{name}  AUROC {aucs[name]:.3f}")
    ax.plot([0, 1], [0, 1], ls=":", color="#bbb")
    ax.set(xlabel="오탐률 (정상을 이상으로)", ylabel="검출률 (이상을 이상으로)", title="이상 검출 ROC")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_detect_roc.png"))
    plt.close(fig)


def fig_onset(out, errs):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.5, 4.2), dpi=150)
    names = list(errs)
    data = [np.asarray(errs[n]) * 1000 for n in names]
    labels = [f"{n}\n평균 오차 {np.mean(np.abs(d)):.0f} ms" if len(d) else n for n, d in zip(names, data)]
    bp = ax.boxplot([d if len(d) else [np.nan] for d in data], tick_labels=labels, showfliers=True,
                    patch_artist=True, widths=0.5, medianprops=dict(color="#E8A33D", lw=2))
    for patch, n in zip(bp["boxes"], names):
        patch.set_facecolor(COL["ae"] if n.startswith("AE") else "#D7DAE0")
    ax.axhline(0, color="#999", lw=0.8)
    ax.set(ylabel="검출 시점 - 실제 시작 시점 [ms]", title="이상 시작 시점 오차 (0에 가까울수록 좋음)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_onset_error.png"))
    plt.close(fig)


def fig_confusion(out, mats, accs):
    plt = _plt()
    fig, axes = plt.subplots(1, len(mats), figsize=(5 * len(mats), 4.3), dpi=150)
    names_kr = ["정상", "쓸림", "눌림"]
    for ax, (name, m) in zip(np.atleast_1d(axes), mats.items()):
        ax.imshow(m, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, m[i, j], ha="center", va="center",
                        color="white" if m[i, j] > m.max() * 0.6 else "black", fontsize=13)
        ax.set_xticks(range(3), names_kr)
        ax.set_yticks(range(3), names_kr)
        ax.set(xlabel="예측", ylabel="실제(정답)", title=f"{name}\n정확도 {accs[name]:.1%}")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_confusion.png"))
    plt.close(fig)


def fig_templates(out, tpl, shapes_by_type):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 4), dpi=150)
    for c in TYPES:
        for s in shapes_by_type[c][:15]:
            ax.plot(tpl.rel, s, color=COL[c], alpha=0.15, lw=0.8)
        ax.fill_between(tpl.rel, tpl.mu[c] - 2 * tpl.sd[c], tpl.mu[c] + 2 * tpl.sd[c], color=COL[c], alpha=0.2)
        ax.plot(tpl.rel, tpl.mu[c], color=COL[c], lw=2.5, label={"scrape": "쓸림 템플릿", "press": "눌림 템플릿"}[c])
    ax.axvline(0, color="#666", ls="--", lw=0.8)
    ax.set(xlabel="이상 시작 시점 기준 시간 [s]", ylabel="모양 (피크 = 1)", title="GPR 클래스 템플릿: 평균 ± 2σ")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig4_gpr_templates.png"))
    plt.close(fig)


def fig_explain(out, tid, tr, row, tpl, shape, res):
    plt = _plt()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 6), dpi=150, gridspec_kw={"height_ratios": [1, 1]})
    t, y = tr["t"], tr["y"]
    a1.plot(t, y, color="#333", lw=1.4)
    if row["onset_ae_s"] != "":
        a1.axvline(float(row["onset_ae_s"]), color=COL["ae"], lw=2, label="AE 시작 시점")
    for key, ls, lab in [("onset_thr3_s", ":", "기준 3 g"), ("onset_thr10_s", "--", "기준 10 g")]:
        if row[key] != "":
            a1.axvline(float(row[key]), color=COL["thr"], ls=ls, lw=1.2, label=lab)
    if row["onset_ref_s"] != "":
        a1.axvline(float(row["onset_ref_s"]), color="#2E7D4F", lw=1, alpha=0.7, label="실제 시작")
    if res is not None:
        on = float(row["onset_ae_s"])
        a1.axvspan(on + res["evidence_from_s"], on + res["evidence_to_s"], color=COL[res["type"]], alpha=0.12,
                   label="판정 근거 구간")
    a1.set(xlabel="기록 시간 [s]", ylabel="무게 [g] (영점 보정)",
           title=f"trial {tid}  정답 {row['gt']}  →  예측 {row['pred']}"
                 + (f" (확신도 {float(row['type_conf']):.0%})" if row["type_conf"] != "" else ""))
    a1.legend(fontsize=8, frameon=True, framealpha=0.9, ncol=2, loc="upper left")
    if res is not None:
        for c in TYPES:
            a2.fill_between(tpl.rel, tpl.mu[c] - 2 * tpl.sd[c], tpl.mu[c] + 2 * tpl.sd[c], color=COL[c], alpha=0.18,
                            label={"scrape": "쓸림 템플릿 ±2σ", "press": "눌림 템플릿 ±2σ"}[c])
            a2.plot(tpl.rel, tpl.mu[c], color=COL[c], lw=1.2)
        a2.plot(tpl.rel, shape, color="#111", lw=2, label="이 시행의 모양")
        a2.axvspan(res["evidence_from_s"], res["evidence_to_s"], color=COL[res["type"]], alpha=0.12)
        a2.set(xlabel="AE 시작 시점 기준 [s]", ylabel="모양 (피크 = 1)")
        a2.text(0.99, 0.97, f"정도: 피크 {float(row['peak_g']):.0f} g\n유지 {float(row['hold_s']):.1f} s\n"
                            f"끝 잔류 {float(row['residual_g']):.1f} g",
                transform=a2.transAxes, ha="right", va="top", fontsize=9,
                bbox=dict(boxstyle="round", fc="white", ec="#ccc"))
        a2.legend(fontsize=8, frameon=False, loc="center right")
    else:
        a2.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"fig5_explain_{tid}.png"))
    plt.close(fig)


# ---------------------------------------------------------------- 메인
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--onset-ref", default=None, help="기본: <data>/onset_ref.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--n-explain", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    meta = [r for r in read_meta(a.data) if r["gt"] in CLASSES]
    ref = read_onset_ref(a.onset_ref or os.path.join(a.data, "onset_ref.csv"))
    trials = {r["trial_id"]: load_trial(a.data, r["trial_id"]) for r in meta}
    gt = {r["trial_id"]: r["gt"] for r in meta}
    split = make_split(meta, a.seed)
    print(f"시행 {len(meta)}개: " + ", ".join(f"{c} {sum(g == c for g in gt.values())}" for c in CLASSES)
          + f" / 사람 표시 시작 시점 {len(ref)}개")
    sat = [i for i, tr in trials.items() if tr["raw_peak_g"] >= SAT_G]
    if sat:
        print(f"[주의] 300 g 부근 포화 의심 시행 {len(sat)}개: {', '.join(sat[:10])}")
    zeros = [tr["zero_g"] for tr in trials.values()]
    print(f"영점 어긋남: {min(zeros):+.2f} ~ {max(zeros):+.2f} g (보정 후 사용)")

    ids_of = lambda part, cls=None: [i for i in trials if split[i] == part and (cls is None or gt[i] == cls)]

    # ---- 1단계 AE
    print("[1단계] AE 학습 (정상 학습 시행만)")
    ae = AEDetector(seed=a.seed, epochs=a.epochs).fit([trials[i]["y"] for i in ids_of("train", "normal")])
    ae.calibrate([trials[i]["y"] for i in ids_of("val", "normal")])
    print(f"  기준값 tau_hi={ae.tau_hi:.4f}, tau_lo={ae.tau_lo:.4f}")

    rows = {}
    for i, tr in trials.items():
        flag, score, onset, _ = ae.detect(tr["t"], tr["y"])
        f3, o3 = threshold_onset(tr["t"], tr["y"], THR_LOW)
        f10, o10 = threshold_onset(tr["t"], tr["y"], THR_HIGH)
        rows[i] = {"trial_id": i, "split": split[i], "gt": gt[i], "ae_score": score, "ae_flag": flag,
                   "onset_ae_s": onset, "thr3_flag": f3, "onset_thr3_s": o3, "thr10_flag": f10,
                   "onset_thr10_s": o10, "onset_ref_s": ref.get(i), "peak_g": tr["peak_g"]}

    # ---- 2단계 GPR (AE가 찾은 시작 시점으로 정렬)
    def align(i):
        return rows[i]["onset_ae_s"] if rows[i]["onset_ae_s"] is not None else rows[i]["onset_thr3_s"]

    shapes = {c: [to_shape(trials[i]["t"], trials[i]["y"], align(i))[1]
                  for i in ids_of("train", c) if align(i) is not None] for c in TYPES}
    print(f"[2단계] GPR 템플릿 학습: 쓸림 {len(shapes['scrape'])}개, 눌림 {len(shapes['press'])}개")
    if min(len(v) for v in shapes.values()) < 2:
        raise SystemExit("GPR 템플릿을 만들려면 학습용 쓸림·눌림이 각각 2개 이상 필요합니다 "
                         "(클래스별 최소 4개 이상 수집 후 실행).")
    tpl = GPRTemplates().fit(shapes, seed=a.seed)
    theta = fit_peak_threshold([trials[i]["peak_g"] for c in TYPES for i in ids_of("train", c)],
                               [c for c in TYPES for i in ids_of("train", c)])
    print(f"  (비교용) 기존 계획 규칙의 최적 피크 기준 θ = {theta:.1f} g")

    results = {}
    for i, r in rows.items():
        tr = trials[i]
        on = align(i)
        feat = shape_features(tr["t"], tr["y"], on) if on is not None else {}
        res = None
        if r["ae_flag"]:
            res = tpl.classify(to_shape(tr["t"], tr["y"], on)[1])
            r["pred"] = res["type"]
        else:
            r["pred"] = "normal"
        # 기존 계획(피크 기준 규칙): 3 g 넘으면 이상, θ 넘으면 눌림
        r["pred_rule"] = "normal" if not r["thr3_flag"] else ("press" if tr["peak_g"] >= theta else "scrape")
        r.update({"type_conf": res["conf"] if res else None,
                  "evidence_from_s": res["evidence_from_s"] if res else None,
                  "evidence_to_s": res["evidence_to_s"] if res else None,
                  "t_peak_s": feat.get("t_peak_s"), "hold_s": feat.get("hold_s"),
                  "residual_g": feat.get("residual_g")})
        results[i] = res

    # ---- 지표 (테스트 시행)
    test = ids_of("test")
    y_anom = [gt[i] != "normal" for i in test]
    m = {"n_test": len(test), "theta_peak_g": theta}
    aucs = {"AE (복원오차)": auroc([rows[i]["ae_score"] for i in test], y_anom),
            "피크값 기준": auroc([rows[i]["peak_g"] for i in test], y_anom)}
    m["detect_auroc"] = aucs
    m["detect"] = {"AE": binary_stats([rows[i]["ae_flag"] for i in test], y_anom),
                   f"기준 {THR_LOW:g} g": binary_stats([rows[i]["thr3_flag"] for i in test], y_anom),
                   f"기준 {THR_HIGH:g} g": binary_stats([rows[i]["thr10_flag"] for i in test], y_anom)}
    errs = {f"기준 {THR_LOW:g} g": [], f"기준 {THR_HIGH:g} g": [], "AE": []}
    for i in test:
        r = rows[i]
        if gt[i] == "normal" or r["onset_ref_s"] is None:
            continue
        for name, key in zip(errs, ["onset_thr3_s", "onset_thr10_s", "onset_ae_s"]):
            if r[key] is not None:
                errs[name].append(r[key] - r["onset_ref_s"])
    m["onset_error_ms"] = {n: {"n": len(e), "mae": float(np.mean(np.abs(e)) * 1000) if e else None,
                               "median": float(np.median(e) * 1000) if e else None} for n, e in errs.items()}
    anom_test = [i for i in test if gt[i] != "normal" and results[i] is not None]
    m["type_acc_gpr"] = float(np.mean([results[i]["type"] == gt[i] for i in anom_test])) if anom_test else None
    m["type_acc_peak_rule"] = float(np.mean([("press" if rows[i]["peak_g"] >= theta else "scrape") == gt[i]
                                             for i in test if gt[i] != "normal"])) if any(y_anom) else None
    mats = {"기존 계획 (피크 기준 규칙)": confusion([gt[i] for i in test], [rows[i]["pred_rule"] for i in test]),
            "수정 (AE + GPR)": confusion([gt[i] for i in test], [rows[i]["pred"] for i in test])}
    accs = {k: float(np.trace(v) / max(1, v.sum())) for k, v in mats.items()}
    m["acc3"] = accs
    m["confusion"] = {k: v.tolist() for k, v in mats.items()}

    # ---- 저장
    def fmt(v):
        if v is None:
            return ""
        if isinstance(v, (bool, np.bool_)):
            return int(v)
        if isinstance(v, float):
            return f"{v:.4f}"
        return v

    cols = ["trial_id", "split", "gt", "pred", "type_conf", "ae_flag", "ae_score", "onset_ae_s",
            "onset_ref_s", "thr3_flag", "onset_thr3_s", "thr10_flag", "onset_thr10_s", "peak_g", "t_peak_s",
            "hold_s", "residual_g", "evidence_from_s", "evidence_to_s", "pred_rule"]
    with open(os.path.join(a.out, "predictions.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in sorted(rows):
            w.writerow([fmt(rows[i][c]) for c in cols])
    with open(os.path.join(a.out, "split.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trial_id", "split", "gt"])
        w.writerows([[i, split[i], gt[i]] for i in sorted(split)])
    with open(os.path.join(a.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)

    fig_roc(a.out, {k: roc_curve([rows[i]["ae_score" if k.startswith("AE") else "peak_g"] for i in test], y_anom)
                    for k in aucs}, aucs)
    if any(errs.values()):
        fig_onset(a.out, errs)
    fig_confusion(a.out, mats, accs)
    fig_templates(a.out, tpl, shapes)
    # 설명 그림: 클래스별 몇 개 + 틀린 시행 전부(오판 원인 확인용)
    pick = [i for c in TYPES for i in [i for i in anom_test if gt[i] == c][: (a.n_explain + 1) // 2]]
    pick += [i for i in anom_test if results[i]["type"] != gt[i] and i not in pick]
    for i in pick:
        fr = {k: fmt(v) for k, v in rows[i].items()}
        fig_explain(a.out, i, trials[i], fr, tpl, to_shape(trials[i]["t"], trials[i]["y"], align(i))[1],
                    results[i])

    print("\n[결과 요약: 테스트 시행]")
    print(f"  이상 검출 AUROC: " + ", ".join(f"{k} {v:.3f}" for k, v in aucs.items()))
    for k, v in m["detect"].items():
        print(f"  검출 {k:>8}: F1 {v['f1']:.3f}  오탐률 {v['fpr']:.3f}")
    for k, v in m["onset_error_ms"].items():
        if v["n"]:
            print(f"  시작 시점 오차 {k:>8}: 평균 {v['mae']:.0f} ms (n={v['n']})")
    if m["type_acc_gpr"] is not None:
        print(f"  유형(쓸림/눌림) 정확도: GPR 템플릿 {m['type_acc_gpr']:.1%}  vs  피크 기준 규칙 {m['type_acc_peak_rule']:.1%}")
    for k, v in accs.items():
        print(f"  3클래스 정확도 {k}: {v:.1%}")
    print(f"저장 → {a.out}/")


if __name__ == "__main__":
    main()
