"""Ensemble members vs. the ensemble mean, for the DDPM ensemble (one model, M noise seeds)
and the U-Net deep ensemble (M models, one deterministic forecast each).

One forecast (target CASE_DATE), the same date in both runs, on the full 896x896 grid.
Two rows, DDPM on top and U-Net below. Each row: a schematic of how the M members come about,
members 1, 2 and M, an averaging arrow, and the ensemble mean. The observed k+1 field is shared
by both rows on the right. Under every panel: the RMSE of that field over all water pixels of
the full domain, so the numbers match the scores elsewhere in the thesis.

The point of the figure: a single member is a sharp, plausible field with a high RMSE; the
mean is smooth and scores better. DDPM members differ a lot (one model, different noise), so
averaging gains a lot; U-Net members are already smooth and alike, so averaging gains little.

Run from the repo root:  python -m plotting.ensemble_members_vs_mean
                         # -> figures/ensemble_members_vs_mean.pdf
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from plotting.config import savefig, TEXTWIDTH_IN, COLORS, INK, MUTED, muted
from plotting.ensemble_evaluation import load_ensemble
from plotting.evaluation import SIC_CMAP, _clean_image_axis

# (run folder under results/, row label, schematic kind, colour) -- colours as _family_color
# in plotting.final_results (DDPM COLORS[0], U-Net COLORS[1]).
ROWS = [
    ("ddpm-LC-256-ensemble-v3", "DDPM", "ddpm", COLORS[0]),
    ("deep-ensemble2", "U-Net", "unet", COLORS[1]),
]
CASE_DATE = "2024-06-27"  # target k+1, melt season; same case as plotting.ensemble_comparison
LEAD = 1
SHOWN_MEMBERS = (0, 1, -1)  # members drawn as "Member 1", "Member 2", "Member M"
HEIGHT = 2.25  # inches


def load_case(run):
    """(members [M, H, W], target [H, W]) of the CASE_DATE forecast, land NaN."""
    _, data = load_ensemble(run, lead=LEAD)
    dates = [pd.Timestamp(t[0]) for t in data["times"]]
    i = dates.index(pd.Timestamp(CASE_DATE))
    target = data["targets"][i]
    members = np.where(np.isfinite(target), data["members"][i], np.nan)
    return members, target


def rmse(field, target):
    water = np.isfinite(target)
    return float(np.sqrt(np.mean((field[water] - target[water]) ** 2)))


def show(ax, field, edge=MUTED, lw=0.5):
    ax.imshow(field, cmap=SIC_CMAP, vmin=0.0, vmax=1.0, origin="lower", interpolation="none")
    _clean_image_axis(ax)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor(edge)
        spine.set_linewidth(lw)


def caption(ax, text):
    ax.text(0.5, -0.04, text, transform=ax.transAxes, ha="center", va="top", fontsize=8, color=INK)


def _model_box(ax, x, y, w, h, color, label=None, fontsize=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04",
                                facecolor=muted(color, 0.75), edgecolor=color, linewidth=0.8,
                                transform=ax.transAxes, clip_on=False))
    if label:
        ax.text(x + w / 2, y + h / 2, label, transform=ax.transAxes, ha="center", va="center",
                color=INK, fontsize=fontsize)


def _arrow(ax, start, end, color=MUTED):
    ax.add_patch(FancyArrowPatch(start, end, transform=ax.transAxes, arrowstyle="-|>",
                                 mutation_scale=6, color=color, linewidth=0.8, shrinkA=0,
                                 shrinkB=0, clip_on=False))


def draw_schematic(ax, kind, label, color):
    """DDPM: one model, arrows fanning out (one per noise seed). U-Net: a stack of M models,
    one arrow each."""
    ax.axis("off")
    ends = (0.8, 0.5, 0.2)  # arrow heights at the right edge, one per drawn member
    w = 0.72  # box width (axes fraction); the arrows take the rest
    if kind == "ddpm":
        _model_box(ax, 0.0, 0.34, w, 0.32, color, rf"\textbf{{{label}}}")
        for y in ends:
            _arrow(ax, (w, 0.5), (1.0, y), color)
        ax.text(w / 2, 0.24, r"1 model", transform=ax.transAxes, ha="center", va="top",
                fontsize=8)
        ax.text(w / 2, 0.1, r"$M$ noise seeds", transform=ax.transAxes, ha="center", va="top",
                fontsize=8)
    else:
        h = 0.2
        for j, y in enumerate(ends):
            _model_box(ax, 0.0, y - h / 2, w, h, color,
                       rf"\textbf{{{label}}}$_{{{'M' if j == 2 else j + 1}}}$", fontsize=8)
            _arrow(ax, (w, y), (1.0, y), color)
        ax.text(w / 2, 0.04, r"$M$ models", transform=ax.transAxes, ha="center", va="top",
                fontsize=8)


def main(out_dir="figures", name="ensemble_members_vs_mean"):
    cases = {run: load_case(run) for run, *_ in ROWS}
    target = cases[ROWS[0][0]][1]
    assert np.allclose(target, cases[ROWS[1][0]][1], equal_nan=True), "runs disagree on the target"

    fig = plt.figure()
    # schematic | member 1 | member 2 | dots | member M | arrow | mean | gap | observed
    ratios = [1.05, 1, 1, 0.22, 1, 0.42, 1, 0.12, 1]
    gs = GridSpec(2, len(ratios), figure=fig, width_ratios=ratios, wspace=0.08, hspace=0.42)

    for r, (run, label, kind, color) in enumerate(ROWS):
        members, _ = cases[run]
        mean = members.mean(axis=0)
        member_rmse = [rmse(m, target) for m in members]
        print(f"{label}: member RMSE {np.mean(member_rmse):.3f} "
              f"(min {np.min(member_rmse):.3f}, max {np.max(member_rmse):.3f}), "
              f"ensemble-mean RMSE {rmse(mean, target):.3f}, M = {len(members)}")

        draw_schematic(fig.add_subplot(gs[r, 0]), kind, label, color)

        for col, m in zip((1, 2, 4), SHOWN_MEMBERS):
            ax = fig.add_subplot(gs[r, col])
            show(ax, members[m])
            caption(ax, f"RMSE {member_rmse[m]:.3f}")
            if r == 0:
                ax.set_title("Member $M$" if m == -1 else f"Member {m + 1}", pad=3)

        ax = fig.add_subplot(gs[r, 3])
        ax.axis("off")
        ax.text(0.5, 0.5, r"$\cdots$", transform=ax.transAxes, ha="center", va="center")

        ax = fig.add_subplot(gs[r, 5])
        ax.axis("off")
        _arrow(ax, (0.05, 0.5), (0.95, 0.5), color)
        ax.text(0.5, 0.6, r"$\frac{1}{M}\!\sum$", transform=ax.transAxes, ha="center",
                va="bottom", fontsize=8)

        ax = fig.add_subplot(gs[r, 6])
        show(ax, mean, edge=color, lw=1.4)
        caption(ax, f"RMSE {rmse(mean, target):.3f}")
        if r == 0:
            ax.set_title("Ensemble mean", pad=3)

    ax = fig.add_subplot(gs[:, 8])
    show(ax, target, edge=INK, lw=0.8)
    ax.set_title("Observed", pad=3)
    cbar = fig.colorbar(ax.images[0], cax=ax.inset_axes([0.0, -0.17, 1.0, 0.07]),
                        orientation="horizontal", ticks=[0, 0.5, 1])
    cbar.set_label("SIC", fontsize=8, labelpad=1)
    cbar.ax.tick_params(labelsize=8, length=2, pad=1)
    cbar.outline.set_linewidth(0.5)

    savefig(fig, out_dir, name, width=TEXTWIDTH_IN, height=HEIGHT)
    plt.close(fig)
    print(f"Wrote {out_dir}/{name}.pdf ({TEXTWIDTH_IN:.2f} x {HEIGHT:.2f} in)")


if __name__ == "__main__":
    main()
