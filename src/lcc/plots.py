"""Figures for the report and README."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from . import config
from .change import CHANGE_COLOURS, CHANGE_LABELS

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "figure.dpi": 110,
        "savefig.bbox": "tight",
    }
)

CLASS_CMAP = ListedColormap([config.CLASS_COLOURS[k] for k in sorted(config.CLASSES)])
CHANGE_CMAP = ListedColormap([CHANGE_COLOURS[k] for k in sorted(CHANGE_LABELS)])


def true_colour(cube: np.ndarray) -> np.ndarray:
    rgb = np.stack([cube[2], cube[1], cube[0]], axis=-1)
    lo, hi = np.percentile(rgb, (2, 98))
    return np.clip((rgb - lo) / (hi - lo), 0, 1)


def _class_legend(ax, loc="lower center"):
    handles = [
        Patch(color=config.CLASS_COLOURS[k], label=config.CLASSES[k])
        for k in sorted(config.CLASSES)
    ]
    ax.legend(handles=handles, loc=loc, ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.12))


def _off(ax):
    ax.set_xticks([])
    ax.set_yticks([])


def plot_true_colour(scenes, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    for ax, year in zip(axes, config.YEARS):
        ax.imshow(true_colour(scenes[year]))
        ax.set_title(f"Simulated true-colour image, {year}")
        _off(ax)
    fig.savefig(path)
    plt.close(fig)


def plot_indices(ndvi_by_year, ndwi_by_year, path):
    fig, axes = plt.subplots(2, 2, figsize=(9, 8.6))
    for col, year in enumerate(config.YEARS):
        im1 = axes[0, col].imshow(ndvi_by_year[year], cmap="RdYlGn", vmin=-0.6, vmax=0.9)
        axes[0, col].set_title(f"NDVI, {year}")
        im2 = axes[1, col].imshow(ndwi_by_year[year], cmap="RdBu", vmin=-0.8, vmax=0.8)
        axes[1, col].set_title(f"NDWI, {year}")
        _off(axes[0, col])
        _off(axes[1, col])
    fig.colorbar(im1, ax=axes[0, :], shrink=0.8, label="NDVI")
    fig.colorbar(im2, ax=axes[1, :], shrink=0.8, label="NDWI")
    fig.savefig(path)
    plt.close(fig)


def plot_classifications(classified, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 5))
    for ax, year in zip(axes, config.YEARS):
        ax.imshow(classified[year], cmap=CLASS_CMAP, vmin=0, vmax=len(config.CLASSES) - 1,
                  interpolation="nearest")
        ax.set_title(f"Classified land cover, {year}")
        _off(ax)
    handles = [
        Patch(color=config.CLASS_COLOURS[k], label=config.CLASSES[k])
        for k in sorted(config.CLASSES)
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False)
    fig.subplots_adjust(bottom=0.08)
    fig.savefig(path)
    plt.close(fig)


def plot_change(change_map, ndvi_diff, water_mask, path):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 5))
    axes[0].imshow(change_map, cmap=CHANGE_CMAP, vmin=0, vmax=len(CHANGE_LABELS) - 1,
                   interpolation="nearest")
    axes[0].set_title(f"Land cover change, {config.YEARS[0]}–{config.YEARS[1]}")
    masked = np.ma.masked_where(water_mask, ndvi_diff)
    cmap = matplotlib.colormaps["BrBG"].copy()
    cmap.set_bad("#cbd5e0")
    im = axes[1].imshow(masked, cmap=cmap, vmin=-0.5, vmax=0.5)
    axes[1].set_title("NDVI difference (2024 minus 2018)\nwater in both years masked grey", fontsize=10)
    for ax in axes:
        _off(ax)
    fig.colorbar(im, ax=axes[1], shrink=0.75, label="ΔNDVI")
    handles = [Patch(color=CHANGE_COLOURS[k], label=CHANGE_LABELS[k]) for k in sorted(CHANGE_LABELS)]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False)
    fig.subplots_adjust(bottom=0.12)
    fig.savefig(path)
    plt.close(fig)


def plot_error_matrix(matrix, path, year):
    names = [config.CLASSES[k] for k in sorted(config.CLASSES)]
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    norm = matrix / matrix.sum(axis=1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center",
                    color="white" if norm[i, j] > 0.55 else "#1a202c", fontsize=10)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Reference class")
    ax.set_ylabel("Mapped class")
    ax.set_title(f"Error matrix, {year} validation sample (counts)")
    fig.savefig(path)
    plt.close(fig)


def plot_area_estimates(table, path):
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    y = np.arange(len(table))
    ax.errorbar(table["adjusted_area_ha"], y, xerr=table["ci95_ha"], fmt="o",
                color="#2b6cb0", capsize=4, label="Error-adjusted estimate, 95% CI")
    ax.scatter(table["mapped_area_ha"], y, marker="|", s=220, color="#c53030",
               label="Mapped area (pixel count)")
    if "true_area_ha" in table:
        ax.scatter(table["true_area_ha"], y, marker="x", s=50, color="#1a202c", zorder=3,
                   label="True area (known because the data are simulated)")
    ax.set_yticks(y, table.index)
    ax.invert_yaxis()
    ax.set_xlabel("Area (ha)")
    ax.set_title(f"Class areas, {config.YEARS[1]}: mapped, error-adjusted and true")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.5)
    fig.savefig(path)
    plt.close(fig)
