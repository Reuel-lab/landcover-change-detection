"""Run the full land cover change analysis and rebuild every output.

Usage:
    python scripts/run_analysis.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lcc import accuracy, config, plots  # noqa: E402
from lcc.change import CHANGE_COLOURS, CHANGE_LABELS, change_codes, change_matrix, class_areas  # noqa: E402
from lcc.classify import train_and_classify  # noqa: E402
from lcc.indices import ndvi, ndwi  # noqa: E402
from lcc.simulate import build_dataset  # noqa: E402

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
WEB = ROOT / "web_export"


def _hex_to_rgba(hex_colour: str, alpha: int = 255) -> tuple[int, int, int, int]:
    h = hex_colour.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha


def _save_palette_png(codes: np.ndarray, colours: dict[int, str], path: Path, transparent=()):
    import matplotlib.image as mpimg

    rgba = np.zeros((*codes.shape, 4), dtype=np.uint8)
    for code, colour in colours.items():
        alpha = 0 if code in transparent else 255
        rgba[codes == code] = _hex_to_rgba(colour, alpha)
    mpimg.imsave(path, rgba)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    WEB.mkdir(parents=True, exist_ok=True)

    refs, scenes = build_dataset(config.SEED)
    y0, y1 = config.YEARS

    classified, training = {}, {}
    for i, year in enumerate(config.YEARS):
        classified[year], training[year] = train_and_classify(
            scenes[year], refs[year], seed=config.SEED + 10 + i
        )

    ndvi_by_year = {y: ndvi(scenes[y]) for y in config.YEARS}
    ndwi_by_year = {y: ndwi(scenes[y]) for y in config.YEARS}
    ndvi_diff = ndvi_by_year[y1] - ndvi_by_year[y0]
    # Smooth over a 3 x 3 window before thresholding so sensor noise in single
    # pixels is not counted as vegetation loss.
    from scipy import ndimage

    ndvi_diff_smooth = ndimage.uniform_filter(ndvi_diff, size=3)

    # Accuracy for each date, sampled away from that date's training pixels.
    acc_rows, matrices, samples = [], {}, {}
    for i, year in enumerate(config.YEARS):
        matrix, r, c = accuracy.assess(
            classified[year], refs[year], training[year], seed=config.SEED + 20 + i
        )
        matrices[year] = matrix
        samples[year] = (r, c)
        acc_rows.append(
            {
                "year": year,
                "sample_size": int(matrix.sum()),
                "overall_accuracy": round(accuracy.overall_accuracy(matrix), 4),
                "kappa": round(accuracy.cohens_kappa(matrix), 4),
            }
        )
    pd.DataFrame(acc_rows).to_csv(REPORTS / "accuracy_summary.csv", index=False)

    up = accuracy.users_producers(matrices[y1]).round(4)
    up.to_csv(REPORTS / f"users_producers_accuracy_{y1}.csv", index_label="class")

    names = [config.CLASSES[k] for k in sorted(config.CLASSES)]
    pd.DataFrame(matrices[y1], index=names, columns=names).to_csv(
        REPORTS / f"error_matrix_{y1}.csv", index_label="mapped \\ reference"
    )

    areas = pd.DataFrame({str(y): class_areas(classified[y]) for y in config.YEARS})
    areas["change_ha"] = areas[str(y1)] - areas[str(y0)]
    areas["change_pct"] = (areas["change_ha"] / areas[str(y0)] * 100).round(1)
    areas.round(2).to_csv(REPORTS / "class_areas_ha.csv", index_label="class")

    cm = change_matrix(classified[y0], classified[y1]).round(2)
    cm.to_csv(REPORTS / "change_matrix_ha.csv")

    adjusted = accuracy.area_adjusted_estimates(
        matrices[y1], class_areas(classified[y1]).to_numpy()
    ).round(2)
    # Because the data are simulated, the true areas are known. This check shows
    # whether the error-adjusted interval actually contains the truth.
    adjusted["true_area_ha"] = class_areas(refs[y1]).round(2).to_numpy()
    adjusted["truth_within_ci"] = (
        (adjusted["adjusted_area_ha"] - adjusted["ci95_ha"] <= adjusted["true_area_ha"])
        & (adjusted["true_area_ha"] <= adjusted["adjusted_area_ha"] + adjusted["ci95_ha"])
    )
    adjusted.to_csv(REPORTS / f"area_adjusted_estimates_{y1}.csv", index_label="class")
    truth = pd.DataFrame({str(y): class_areas(refs[y]) for y in config.YEARS}).round(1)
    truth["change_ha"] = (truth[str(y1)] - truth[str(y0)]).round(1)
    truth.to_csv(REPORTS / "true_class_areas_ha.csv", index_label="class")

    change_map = change_codes(classified[y0], classified[y1])
    vegetation_loss_ha = float(
        (ndvi_diff_smooth < config.NDVI_LOSS_THRESHOLD).sum() * config.PIXEL_AREA_HA
    )

    # Figures
    plots.plot_true_colour(scenes, FIGURES / "01_true_colour.png")
    plots.plot_indices(ndvi_by_year, ndwi_by_year, FIGURES / "02_ndvi_ndwi.png")
    plots.plot_classifications(classified, FIGURES / "03_classification.png")
    plots.plot_change(change_map, ndvi_diff, (classified[y0] == 0) & (classified[y1] == 0), FIGURES / "04_change.png")
    plots.plot_error_matrix(matrices[y1], FIGURES / "05_error_matrix.png", y1)
    plots.plot_area_estimates(adjusted, FIGURES / "06_area_estimates.png")

    # Layers for the companion web map (pixel coordinates, simulated area).
    for year in config.YEARS:
        _save_palette_png(classified[year], config.CLASS_COLOURS, WEB / f"landcover_{year}.png")
    _save_palette_png(change_map, CHANGE_COLOURS, WEB / "change.png", transparent=(0,))
    import matplotlib.image as mpimg

    mpimg.imsave(WEB / f"true_colour_{y1}.png", plots.true_colour(scenes[y1]))

    r, c = samples[y1]
    features = []
    for rr, cc in zip(r.tolist(), c.tolist()):
        mapped = int(classified[y1][rr, cc])
        ref = int(refs[y1][rr, cc])
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [cc + 0.5, config.ROWS - rr - 0.5]},
                "properties": {
                    "mapped": config.CLASSES[mapped],
                    "reference": config.CLASSES[ref],
                    "correct": mapped == ref,
                },
            }
        )
    (WEB / f"validation_points_{y1}.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features})
    )

    stats = {
        "grid": {"rows": config.ROWS, "cols": config.COLS, "pixel_size_m": config.PIXEL_SIZE_M},
        "years": list(config.YEARS),
        "classes": {config.CLASSES[k]: config.CLASS_COLOURS[k] for k in sorted(config.CLASSES)},
        "change_classes": {CHANGE_LABELS[k]: CHANGE_COLOURS[k] for k in sorted(CHANGE_LABELS) if k},
        "accuracy": acc_rows,
        "areas_ha": areas.round(1).reset_index().rename(columns={"index": "class"}).to_dict("records"),
        "vegetation_loss_ha": round(vegetation_loss_ha, 1),
    }
    (WEB / "stats.json").write_text(json.dumps(stats, indent=2))

    # Plain-text summary for the README
    lines = [f"# Results summary ({y0}–{y1}, simulated study area)", ""]
    for row in acc_rows:
        lines.append(
            f"- {row['year']}: overall accuracy {row['overall_accuracy']:.1%}, "
            f"kappa {row['kappa']:.2f}, n = {row['sample_size']}"
        )
    lines.append(f"- Area where NDVI fell by more than {abs(config.NDVI_LOSS_THRESHOLD)} (3 x 3 mean): {vegetation_loss_ha:,.1f} ha")
    lines.append("")
    lines.append("## Class areas (ha)")
    lines.append(areas.round(1).to_markdown())
    lines.append("")
    lines.append("## True class areas from the simulation (ha)")
    lines.append(truth.to_markdown())
    lines.append("")
    lines.append(f"## Error-adjusted areas, {y1} (ha)")
    lines.append(adjusted.to_markdown())
    (REPORTS / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
