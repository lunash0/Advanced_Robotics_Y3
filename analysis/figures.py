"""Publication-style figures (English labels).

All functions take plain arrays / dicts so they can be called from run.py (after training)
or from replot.py (from saved results, without retraining).
"""
import os

import numpy as np

CLS = {"normal": "Normal", "scrape": "Scrape", "press": "Press"}
CLASSES = ["normal", "scrape", "press"]
AE = "Convolutional autoencoder"
GPR = "Gaussian process regression"
COL = {"normal": "#2B7A4B", "scrape": "#D08A1E", "press": "#B23A30", "ae": "#1F4E8C", "thr": "#7F8591",
       "ref": "#2B7A4B"}


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 3.5, "ytick.major.size": 3.5, "axes.unicode_minus": True,
        "savefig.dpi": 300, "savefig.bbox": "tight", "mathtext.default": "regular",
    })
    return plt


def _save(fig, path):
    fig.savefig(path)
    import matplotlib.pyplot as plt
    plt.close(fig)


# --------------------------------------------------------------------- Fig. 1
def fig_roc(out, fpr, tpr, auc, op=None):
    plt = setup()
    fig, ax = plt.subplots(figsize=(4.2, 3.9))
    ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color="#B0B0B0", label="Chance level")
    ax.plot(fpr, tpr, color=COL["ae"], lw=1.6, label=f"{AE} (AUC = {auc:.3f})")
    if op is not None:
        ax.plot(*op, "o", mfc="white", mec="#C0392B", mew=1.4, ms=6, label="Selected threshold")
    ax.set(xlim=(-0.01, 1.01), ylim=(-0.01, 1.01), xlabel="False positive rate", ylabel="True positive rate")
    ax.set_title("ROC curve for anomaly detection")
    ax.legend(loc="lower right", frameon=False)
    ax.set_aspect("equal")
    _save(fig, os.path.join(out, "fig1_detect_roc.png"))


# --------------------------------------------------------------------- Fig. 2
def fig_onset(out, errs_ms):
    """errs_ms: {"thr3": [...], "thr10": [...], "ae": [...]} signed error in ms."""
    plt = setup()
    keys = [k for k in ("thr3", "thr10", "ae") if len(errs_ms.get(k, []))]
    names = {"thr3": "Fixed threshold\n(3 g)", "thr10": "Fixed threshold\n(10 g)", "ae": "Convolutional\nautoencoder"}
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    data = [np.asarray(errs_ms[k]) for k in keys]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=True,
                    medianprops=dict(color="black", lw=1.2),
                    flierprops=dict(marker="o", ms=3, mfc="none", mec="#555"))
    for b, k in zip(bp["boxes"], keys):
        b.set_facecolor(COL["ae"] if k == "ae" else "#D9DCE1")
        b.set_alpha(0.85 if k == "ae" else 1)
        b.set_edgecolor("black")
        b.set_linewidth(0.8)
    rng = np.random.default_rng(0)
    for i, d in enumerate(data, 1):
        ax.plot(i + rng.uniform(-0.12, 0.12, len(d)), d, ".", ms=3, color="#333", alpha=0.5)
    ymax = max(np.max(d) for d in data)
    for i, d in enumerate(data, 1):
        ax.text(i, ymax * 1.08, f"MAE = {np.mean(np.abs(d)):.0f} ms", ha="center", fontsize=8)
    ax.set_ylim(min(-50, min(np.min(d) for d in data) - 20), ymax * 1.2)
    ax.axhline(0, color="#888", lw=0.7, ls=":")
    ax.set_xticks(range(1, len(keys) + 1), [names[k] for k in keys])
    ax.set_ylabel("Onset detection error (ms)")
    ax.set_title(f"Onset detection error (n = {len(data[0])} test trials)")
    _save(fig, os.path.join(out, "fig2_onset_error.png"))


# --------------------------------------------------------------------- Fig. 3
def fig_confusion(out, mats, accs):
    """mats/accs keys: "rule", "model"."""
    plt = setup()
    titles = {"rule": "(a) Peak-load threshold rule\n(baseline)",
              "model": "(b) Convolutional autoencoder +\nGaussian process regression (proposed)"}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.1))
    labels = [CLS[c] for c in CLASSES]
    for ax, k in zip(axes, ["rule", "model"]):
        m = np.asarray(mats[k])
        rown = m / np.maximum(m.sum(1, keepdims=True), 1)
        ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{m[i, j]}\n({rown[i, j]:.2f})", ha="center", va="center", fontsize=9,
                        color="white" if rown[i, j] > 0.55 else "black")
        ax.set_xticks(range(3), labels)
        ax.set_yticks(range(3), labels)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(f"{titles[k]}\nAccuracy = {accs[k] * 100:.1f}%", fontsize=10)
        ax.tick_params(length=0)
    fig.tight_layout(w_pad=3)
    _save(fig, os.path.join(out, "fig3_confusion.png"))


# --------------------------------------------------------------------- Fig. 4
def fig_profiles(out, rel, mu, sd, shapes, n_show=15):
    plt = setup()
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    for c in ("scrape", "press"):
        for s in shapes[c][:n_show]:
            ax.plot(rel, s, color=COL[c], alpha=0.18, lw=0.6)
        ax.fill_between(rel, mu[c] - 2 * sd[c], mu[c] + 2 * sd[c], color=COL[c], alpha=0.18, lw=0)
        ax.plot(rel, mu[c], color=COL[c], lw=1.8)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = []
    for c in ("scrape", "press"):
        handles += [Line2D([], [], color=COL[c], lw=1.8, label=f"{CLS[c]}, posterior mean"),
                    Patch(color=COL[c], alpha=0.25, label=f"{CLS[c]}, ±2σ")]
    handles.append(Line2D([], [], color="#888", lw=0.6, label="Individual training trials"))
    ax.axvline(0, color="#666", ls="--", lw=0.7)
    ax.set(xlim=(rel[0], rel[-1]), xlabel="Time from detected onset (s)", ylabel="Normalized load (–)")
    ax.set_title("Class-specific load profiles estimated by Gaussian process regression", fontsize=10.5)
    ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    _save(fig, os.path.join(out, "fig4_gpr_templates.png"))


# --------------------------------------------------------------------- Fig. 5
def fig_explain(out, tid, t, y, row, rel=None, mu=None, sd=None, shape=None):
    """row: one line of predictions.csv (strings)."""
    plt = setup()
    f = lambda k: float(row[k]) if row.get(k, "") != "" else None
    has_type = rel is not None and row.get("pred") in ("scrape", "press")
    fig, axes = plt.subplots(2 if has_type else 1, 1, figsize=(6.4, 6.0 if has_type else 2.9))
    a1 = axes[0] if has_type else axes
    a1.plot(t, y, color="black", lw=1.0)
    if f("onset_ref_s") is not None:
        a1.axvline(f("onset_ref_s"), color=COL["ref"], lw=1.0, label="Annotated onset")
    if f("onset_ae_s") is not None:
        a1.axvline(f("onset_ae_s"), color=COL["ae"], lw=1.4, label="Autoencoder onset")
    for k, ls, lab in [("onset_thr3_s", ":", "Threshold onset (3 g)"), ("onset_thr10_s", "--", "Threshold onset (10 g)")]:
        if f(k) is not None:
            a1.axvline(f(k), color=COL["thr"], ls=ls, lw=1.0, label=lab)
    if has_type:
        on = f("onset_ae_s")
        a1.axvspan(on + f("evidence_from_s"), on + f("evidence_to_s"), color=COL[row["pred"]], alpha=0.13, lw=0,
                   label="Decisive interval")
    a1.set(xlim=(t[0], t[-1]), xlabel="Time (s)", ylabel="Load (g)")
    a1.set_title("(a) Measured load signal (zero-corrected)", loc="left", fontsize=10)
    a1.legend(frameon=False, ncol=1, loc="center left", bbox_to_anchor=(0.01, 0.55))
    if has_type:
        a2 = axes[1]
        for c in ("scrape", "press"):
            a2.fill_between(rel, mu[c] - 2 * sd[c], mu[c] + 2 * sd[c], color=COL[c], alpha=0.16, lw=0,
                            label=f"{CLS[c]} profile (mean ± 2σ)")
            a2.plot(rel, mu[c], color=COL[c], lw=1.1)
        a2.plot(rel, shape, color="black", lw=1.5, label="This trial")
        a2.axvspan(f("evidence_from_s"), f("evidence_to_s"), color=COL[row["pred"]], alpha=0.13, lw=0)
        a2.set(xlim=(rel[0], rel[-1]), xlabel="Time from detected onset (s)", ylabel="Normalized load (–)")
        a2.set_title("(b) Comparison with class-specific Gaussian process regression profiles", loc="left", fontsize=10)
        a2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
        a2.text(0.985, 0.96, f"Peak load: {f('peak_g'):.1f} g\nHolding time: {f('hold_s'):.2f} s\n"
                             f"Residual load: {f('residual_g'):.1f} g",
                transform=a2.transAxes, ha="right", va="top", fontsize=8,
                bbox=dict(boxstyle="square,pad=0.35", fc="white", ec="#999", lw=0.6))
    conf = f" (p = {f('type_conf'):.2f})" if f("type_conf") is not None else ""
    fig.suptitle(f"Trial {tid}: ground truth = {CLS[row['gt']]}, prediction = {CLS[row['pred']]}{conf}",
                 fontsize=10.5, y=0.995)
    fig.tight_layout()
    _save(fig, os.path.join(out, f"fig5_explain_{tid}.png"))


# --------------------------------------------------------------------- training curves
def _ema(v, a):
    out, s = [], v[0]
    for x in v:
        s = a * s + (1 - a) * x
        out.append(s)
    return np.array(out)


def fig_loss(d, history, step_loss):
    """history: list of dict(epoch, train_loss, val_loss, test_loss); step_loss: per-step train loss."""
    plt = setup()
    from matplotlib.ticker import FuncFormatter, NullFormatter
    C = {"train": "#5387DD", "val": "#DA4C4C", "test": "#299E8E"}
    NAME = {"train": "Training", "val": "Validation", "test": "Test"}
    ep = np.array([r["epoch"] for r in history], float)
    ser = {k: np.array([r[f"{k}_loss"] for r in history], float) for k in C}
    steps = np.arange(1, len(step_loss) + 1)
    spe = len(steps) / len(ep)

    def dash(ax, title, xlabel):
        ax.set_facecolor("white")
        ax.grid(True, color="#ECECEC", lw=0.8)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(colors="#6B7280", labelsize=8, length=0)
        ax.set_title(title, loc="left", fontsize=10, color="#1F2937", fontweight="bold", pad=8)
        ax.set_xlabel(xlabel, fontsize=8, color="#6B7280")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0e}"))
        ax.yaxis.set_minor_formatter(NullFormatter())

    # dashboard-style panels (train per step, val/test per epoch)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6))
    fig.patch.set_facecolor("#F7F7F8")
    raw = np.asarray(step_loss, float)
    axes[0].plot(steps, raw, color=C["train"], alpha=0.25, lw=0.8)
    axes[0].plot(steps, _ema(raw, 0.9), color=C["train"], lw=1.8)
    dash(axes[0], "train/loss", "Step")
    for ax, k in zip(axes[1:], ["val", "test"]):
        ax.plot(ep * spe, ser[k], color=C[k], lw=1.8, marker="o", ms=2.5)
        dash(ax, f"{k}/loss", "Step")
    for ax in axes:
        ax.set_xlim(0, len(steps))
    fig.tight_layout(w_pad=2.5)
    fig.savefig(os.path.join(d, "loss_panels.png"), facecolor=fig.get_facecolor(), dpi=150)
    plt.close(fig)

    # combined learning curve
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    fig.patch.set_facecolor("#F7F7F8")
    for k in C:
        ax.plot(ep, ser[k], color=C[k], lw=2, label=NAME[k])
    dash(ax, "Reconstruction loss (MSE)", "Epoch")
    best = int(ep[np.nanargmin(ser["val"])])
    ax.axvline(best, color="#9CA3AF", ls=":", lw=1, label=f"Best validation (epoch {best})")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "loss_curve.png"), facecolor=fig.get_facecolor(), dpi=150)
    plt.close(fig)
