"""Recreate three paper figures from the archived plotted data (no experiments)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

CODE = Path(__file__).resolve().parents[2]
DATA = CODE / "figure_data"


def canvas(width, height, axes, font_size):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": font_size,
        "axes.titlesize": font_size,
        "axes.labelsize": font_size,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.8,
        "axes.axisbelow": True,
    })
    fig = plt.figure(figsize=(width / 72, height / 72))
    axs = [fig.add_axes([x / width, (height - bottom) / height,
                         (right - x) / width, (bottom - top) / height])
           for x, top, right, bottom in axes]
    for ax in axs:
        ax.grid(alpha=0.3)
        ax.tick_params(width=0.8, length=3.5)
    return fig, axs


def save(fig, output, name):
    # Fixed page boxes preserve the dimensions used by the paper's LaTeX layout.
    fig.savefig(output / f"{name}.pdf", metadata={"Title": name, "Creator": "RankSentry"})
    fig.savefig(output / f"{name}.png", dpi=240)
    plt.close(fig)


def rankwidth(output, metadata):
    data = pd.read_csv(DATA / "rankwidth_hist.csv")
    fig, (ax,) = canvas(325.26, 225.55, [(33.6586, 15.264, 323.819, 192.6727)], 11)
    colors = ["#d1495b", "#30638e"]
    for column, label, color in zip(
        ["naive_count", "ranksentry_count"],
        ["naive bootstrap", "RankSentry (simultaneous)"], colors, strict=True,
    ):
        ax.bar(data.bin_left, data[column], width=data.bin_right - data.bin_left,
               align="edge", color=color, alpha=0.7, linewidth=0, label=label)
    for method, color in zip(["naive", "ranksentry"], colors, strict=True):
        ax.axvline(metadata["rankwidth_means"][method], color=color, ls="--", lw=1)
    ax.set(xlim=(-8.6, 180.6), ylim=(0, 79.8), xticks=range(0, 176, 25),
           yticks=range(0, 71, 10), xlabel="rank-set width (out of M=172)",
           ylabel="# agents", title="SWE-bench Verified: honest rank uncertainty")
    ax.set_title(ax.get_title(), pad=6)
    ax.legend(loc="upper right", frameon=False, handlelength=2)
    save(fig, output, "fig_rankwidth_hist")


def fdr(output, metadata):
    data = pd.read_csv(DATA / "fdr_vs_bias.csv")
    fig, (ax,) = canvas(312.60, 220.71, [(32.1586, 13.94, 311.159, 191.3483)], 9)
    ax.plot(data.fp_slope, data.naive_clean_fdr, "o-", color="#d1495b", lw=2,
            ms=6, label="naive e-BH (raw)")
    ax.plot(data.fp_slope, data.ranksentry_clean_fdr, "s-", color="#30638e", lw=2,
            ms=6, label="RankSentry e-BH (debiased)")
    ax.axhline(metadata["fdr_target"], color="gray", ls=":", lw=1,
               label=r"target $\alpha=0.1$")
    ax.set(xlim=(-0.05, 1.05), ylim=(-0.0256, 0.5376),
           xlabel="weak-oracle bias strength (FP slope)",
           ylabel="clean-FDR of deployment gate", title="FDR control under agent-correlated bias")
    ax.set_title(ax.get_title(), pad=6)
    ax.legend(loc="center right", frameon=False, handlelength=2)
    save(fig, output, "fig_fdr_vs_bias")


def gates(output):
    data = pd.read_csv(DATA / "gate_sweep.csv")
    fig, (left, right) = canvas(
        485.70, 198.78, [(34.74, 14.436, 239.76, 169.436),
                        (279.8, 14.436, 484.26, 169.436)], 9,
    )
    no_go = data[data.direction == "no_go"]
    admit = data[data.direction == "admit"]
    left.plot(no_go.tau, no_go.n_sweabs, "o-", color="#1f4e79", lw=2, ms=5,
              label=r"SWE-ABS $u^-$ (A1-free)")
    left.plot(no_go.tau, no_go.n_raw_ceiling, "s--", color="#5b9bd5", lw=1.5, ms=4,
              label=r"raw ceiling $u^-=0$ (assumption-free)")
    left.plot(no_go.tau, no_go.n_cluster, "^:", color="#c00000", lw=1.5, ms=4,
              label="repo-block (cluster-robust)")
    left.set(title=r"A1-free no-go, full board ($M=172$)",
             ylabel=r"#agents certified below $\tau$",
             ylim=(-7.7, 161.7), yticks=range(0, 151, 25))
    right.plot(admit.tau, admit.n_naive, "s--", color="gray", lw=1.5, ms=4,
               label="naive e-BH (raw), /29")
    right.plot(admit.tau, admit.n_sweabs, "o-", color="#1f4e79", lw=2, ms=5,
               label=r"RankSentry, SWE-ABS $u^+$, /29")
    right.plot(admit.tau, admit.n_human_permodel, "^-", color="#c00000", lw=1.5, ms=4,
               label=r"A1-discharged human $u^+$, /20")
    right.set(title="Admit, audited tier (needs A1)",
              ylabel=r"#agents admitted above $\tau$", ylim=(-1.45, 30.45))
    for ax, loc in [(left, "upper left"), (right, "upper right")]:
        ax.set(xlim=(0.3825, 0.7675), xticks=[0.4, 0.5, 0.6, 0.7], xlabel=r"clean bar $\tau$")
        ax.set_title(ax.get_title(), pad=6)
        ax.legend(loc=loc, framealpha=0.9, fontsize=9, handlelength=2)
    save(fig, output, "fig_gate_sweep")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=CODE / "figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Also discover macOS Times faces when Matplotlib's font cache predates them.
    for font in Path("/System/Library/Fonts/Supplemental").glob("Times New Roman*.ttf"):
        font_manager.fontManager.addfont(str(font))
    metadata = json.loads((DATA / "plot_metadata.json").read_text())
    rankwidth(args.output_dir, metadata)
    fdr(args.output_dir, metadata)
    gates(args.output_dir)


if __name__ == "__main__":
    main()
