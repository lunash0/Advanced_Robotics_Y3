"""이상 시작 시점 정답 표시 도구 — 그래프를 보고 하중이 오르기 시작한 곳을 클릭한다.

    python -m analysis.label_onset --data data --n 30

- 이상 시행(visual이 scrape/press) 중 아직 표시하지 않은 것을 무작위로 n개 띄운다.
- 클릭: 시작 시점 선택(다시 클릭하면 바뀜) / Enter: 저장 후 다음 / s: 건너뛰기 / q: 종료
- 결과: data/onset_ref.csv (trial_id, onset_s). 기존 표시는 유지되고 이어서 추가된다.
  AE·단순 기준의 시작 시점 오차를 계산할 때 정답으로 쓴다.
"""
import argparse
import csv
import os

import numpy as np

from .common import load_trial, read_meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False

    path = os.path.join(a.data, "onset_ref.csv")
    done = set()
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8-sig") as f:
            done = {f"{int(r['trial_id']):04d}" for r in csv.DictReader(f)}
    todo = [r["trial_id"] for r in read_meta(a.data) if r["gt"] in ("scrape", "press") and r["trial_id"] not in done]
    np.random.default_rng(a.seed).shuffle(todo)
    todo = todo[:max(0, a.n - len(done))]
    print(f"이미 표시 {len(done)}개, 이번에 {len(todo)}개")

    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["trial_id", "onset_s"])
        for tid in todo:
            tr = load_trial(a.data, tid)
            state = {"x": None, "key": None}
            fig, ax = plt.subplots(figsize=(11, 4))
            ax.plot(tr["t"], tr["y"], "k.-", ms=3)
            ax.set(title=f"trial {tid}: 하중이 오르기 시작한 곳 클릭 → Enter (s 건너뛰기, q 종료)",
                   xlabel="기록 시간 [s]", ylabel="무게 [g] (영점 보정)")
            line = ax.axvline(np.nan, color="r")

            def on_click(ev):
                if ev.inaxes is ax and ev.xdata is not None:
                    state["x"] = float(ev.xdata)
                    line.set_xdata([state["x"]] * 2)
                    fig.canvas.draw_idle()

            def on_key(ev):
                if ev.key in ("enter", "s", "q"):
                    state["key"] = ev.key
                    plt.close(fig)

            fig.canvas.mpl_connect("button_press_event", on_click)
            fig.canvas.mpl_connect("key_press_event", on_key)
            plt.show()
            if state["key"] == "q":
                break
            if state["key"] == "enter" and state["x"] is not None:
                w.writerow([tid, f"{state['x']:.3f}"])
                f.flush()
                print(f"  {tid}: {state['x']:.3f} s")


if __name__ == "__main__":
    main()
