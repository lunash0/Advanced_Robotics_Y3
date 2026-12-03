"""Regenerate all figures from saved results (no retraining).

    python -m analysis.replot --data data --out results

Reads results/predictions.csv, results/metrics.json, results/training/*.csv and the raw trials.
The GPR class profiles are re-estimated from the training trials (deterministic, seed 0);
the autoencoder is not retrained.
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np

from . import figures as F
from .common import load_trial
from .gpr import TYPES, GPRTemplates, to_shape


def _rows(out):
    with open(os.path.join(out, "predictions.csv"), newline="", encoding="utf-8-sig") as f:
        return {r["trial_id"]: r for r in csv.DictReader(f)}


def _onset(r):
    v = r["onset_ae_s"] or r["onset_thr3_s"]
    return float(v) if v else None


def roc_curve(scores, labels):
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    th = np.r_[np.inf, np.sort(np.unique(s))[::-1]]
    tpr = [((s >= t) & (y == 1)).sum() / max(1, (y == 1).sum()) for t in th]
    fpr = [((s >= t) & (y == 0)).sum() / max(1, (y == 0).sum()) for t in th]
    return np.array(fpr), np.array(tpr)


def confusion(gt, pred):
    m = np.zeros((3, 3), int)
    for g, p in zip(gt, pred):
        m[F.CLASSES.index(g), F.CLASSES.index(p)] += 1
    return m


def make_figures(data, out, tpl=None, shapes=None, explain_ids=None, n_explain=4):
    rows = _rows(out)
    m = json.load(open(os.path.join(out, "metrics.json"), encoding="utf-8"))
    test = [i for i, r in rows.items() if r["split"] == "test"]
    trials = {}

    def tr(i):
        if i not in trials:
            trials[i] = load_trial(data, i)
        return trials[i]

    # Fig. 1 ROC
    y = [rows[i]["gt"] != "normal" for i in test]
    fpr, tpr = roc_curve([float(rows[i]["ae_score"]) for i in test], y)
    F.fig_roc(out, fpr, tpr, m["detect_auroc"]["AE (복원오차)"],
              op=(m["detect"]["AE"]["fpr"], m["detect"]["AE"]["recall"]))

    # Fig. 2 onset error
    errs = {"thr3": [], "thr10": [], "ae": []}
    for i in test:
        r = rows[i]
        if r["gt"] == "normal" or not r["onset_ref_s"]:
            continue
        for k, col in (("thr3", "onset_thr3_s"), ("thr10", "onset_thr10_s"), ("ae", "onset_ae_s")):
            if r[col]:
                errs[k].append((float(r[col]) - float(r["onset_ref_s"])) * 1000)
    if any(errs.values()):
        F.fig_onset(out, errs)

    # Fig. 3 confusion
    gt = [rows[i]["gt"] for i in test]
    mats = {"rule": confusion(gt, [rows[i]["pred_rule"] for i in test]),
            "model": confusion(gt, [rows[i]["pred"] for i in test])}
    accs = {k: np.trace(v) / max(1, v.sum()) for k, v in mats.items()}
    F.fig_confusion(out, mats, accs)

    # GPR class profiles (re-estimated from training trials if not given)
    if tpl is None:
        shapes = {c: [to_shape(tr(i)["t"], tr(i)["y"], _onset(r))[1] for i, r in rows.items()
                      if r["split"] == "train" and r["gt"] == c and _onset(r) is not None] for c in TYPES}
        tpl = GPRTemplates().fit(shapes, seed=0)
    F.fig_profiles(out, tpl.rel, tpl.mu, tpl.sd, shapes)

    # Fig. 5 per-trial explanations
    if explain_ids is None:
        anom = [i for i in test if rows[i]["gt"] != "normal" and rows[i]["pred"] in TYPES]
        explain_ids = [i for c in TYPES for i in [i for i in anom if rows[i]["gt"] == c][: (n_explain + 1) // 2]]
        explain_ids += [i for i in test if rows[i]["pred"] != rows[i]["gt"] and i not in explain_ids]
    for i in explain_ids:
        r = rows[i]
        shape = to_shape(tr(i)["t"], tr(i)["y"], _onset(r))[1] if _onset(r) is not None else None
        F.fig_explain(out, i, tr(i)["t"], tr(i)["y"], r, tpl.rel, tpl.mu, tpl.sd, shape)

    # training curves
    d = os.path.join(out, "training")
    if os.path.exists(os.path.join(d, "history.csv")):
        with open(os.path.join(d, "history.csv"), newline="") as f:
            hist = [{k: (float(v) if v else None) for k, v in r.items()} for r in csv.DictReader(f)]
        with open(os.path.join(d, "step_loss.csv"), newline="") as f:
            steps = [float(r["train_loss"]) for r in csv.DictReader(f)]
        F.fig_loss(d, hist, steps)
    return tpl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    old = sorted(glob.glob(os.path.join(a.out, "fig5_explain_*.png")))
    ids = [re.search(r"(\d{4})\.png$", p).group(1) for p in old] or None
    for p in old:
        os.remove(p)
    make_figures(a.data, a.out, explain_ids=ids)
    print(f"figures regenerated → {a.out}/")


if __name__ == "__main__":
    main()
