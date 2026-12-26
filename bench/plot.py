"""Recall-vs-QPS chart from the CSV written by bench_hnsw and compare_hnswlib.py.

    pip install matplotlib
    python3 bench/plot.py bench/results.csv --M 16 --out bench/recall_qps.png
    python3 bench/plot.py bench/results.csv --M 16 --threads all   # multithreaded QPS

Up and to the right is better: more queries per second at the same recall.
"""
import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

COLORS = {"vecsearch": "#257de0", "hnswlib": "#f47230"}   # fixed per index, never by rank
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--threads", choices=["1", "all"], default="1")
    ap.add_argument("--out", default="bench/recall_qps.png")
    args = ap.parse_args()

    col = "qps_1t" if args.threads == "1" else "qps_nt"
    series = {}
    with open(args.csv) as f:
        for r in csv.DictReader(f):
            if int(r["M"]) != args.M:
                continue
            series.setdefault(r["index"], []).append(
                (float(r["recall"]), float(r[col]), r["n"], r["dim"], r["threads"]))
    if not series:
        raise SystemExit(f"no rows with M={args.M} in {args.csv}")

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    for name in ["vecsearch", "hnswlib"]:
        if name not in series:
            continue
        pts = sorted(series[name])
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        ax.plot(xs, ys, color=COLORS[name], linewidth=2, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1.5, label=name, zorder=3)
        ax.annotate(name, (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=10, color=INK)

    n, dim, threads = next(iter(series.values()))[0][2:]
    who = "1 thread" if args.threads == "1" else f"{threads} threads"
    ax.set_yscale("log")
    plain = FuncFormatter(lambda v, _: f"{v:,.0f}")          # 30,000 instead of 3x10^4
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(plain)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("recall@10", color=INK_2)
    ax.set_ylabel(f"queries per second ({who}, log scale)", color=INK_2)
    ax.set_title(f"Recall vs speed: {int(n):,} x {dim} vectors, M = {args.M}",
                 loc="left", fontsize=12, color=INK)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.grid(True, which="minor", axis="y", color=GRID, linewidth=0.4)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=INK_2)
    ax.set_xlim(right=min(1.0, ax.get_xlim()[1]) + 0.08)
    ax.legend(frameon=False, loc="lower left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
