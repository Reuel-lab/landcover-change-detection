# Land cover change detection with NDVI, NDWI and a random forest

This project maps land cover in a study area at two dates, measures how it changed, and checks how far the maps can be trusted. It follows the workflow I used for land use and land cover mapping in client GIS work: compute spectral indices, classify the imagery, compare the dates, and test the result against reference data before reporting any figure.

**The data are simulated.** The imagery is generated in code so the project runs anywhere without downloads and contains no client data. The simulated area is 3 km by 3 km at 10 m pixels, the resolution of Sentinel-2's visible and near-infrared bands, and the class spectra are set close to typical Sentinel-2 surface reflectance. Between 2018 and 2024, a lake shrinks, a town spreads east, and part of a forest is cleared for cropland. Because the true map is known, the accuracy figures below can be checked exactly.

## Results

| Measure | 2018 | 2024 |
| --- | --- | --- |
| Overall accuracy | 92.4% | 94.0% |
| Cohen's kappa | 0.905 | 0.925 |
| Validation sample | 500 pixels | 500 pixels |

| Class | Mapped 2018 (ha) | Mapped 2024 (ha) | Mapped change | True change |
| --- | ---: | ---: | ---: | ---: |
| Water | 57.8 | 39.0 | −18.7 ha | −17.8 ha |
| Forest | 155.0 | 113.2 | −41.9 ha | −41.7 ha |
| Cropland | 242.5 | 221.9 | −20.6 ha | +39.5 ha |
| Grassland | 414.1 | 466.4 | +52.3 ha | −8.8 ha |
| Built-up | 30.6 | 59.5 | +28.9 ha | +28.9 ha |

The maps are 92–94% accurate, yet the raw pixel counts get the cropland trend backwards. They show cropland shrinking by 20.6 ha, while in the simulated truth it grew by 39.5 ha as forest was cleared. The cause is confusion between cropland and grassland, which have similar spectra. The 2018 map overstates cropland by 27.9 ha and the 2024 map understates it by 32.2 ha, so the errors point in opposite directions at the two dates and reverse the trend. In the 2024 validation sample, 8 of the 100 pixels mapped as cropland were really grassland, and 6 of the 100 mapped as grassland were really cropland.

This is why every area figure here is reported with an error-adjusted estimate. For 2024, cropland is estimated at 239.0 ± 25.9 ha against 221.9 ha mapped, and the true area of 254.1 ha falls inside that interval. The true area falls inside the 95% interval for all five classes.

![Mapped, error-adjusted and true areas](reports/figures/06_area_estimates.png)

![Classified land cover](reports/figures/03_classification.png)

![Change map and NDVI difference](reports/figures/04_change.png)

The grey speckle labelled "other change" is mostly cropland and grassland swapping places between dates, since comparing two classified maps compounds the errors of both. The NDVI difference confirms the real changes independently of the classification: vegetation fell by more than 0.2 NDVI over 69.8 ha, which matches the 41.7 ha of cleared forest and the 28.9 ha of new built-up land.

## Method

1. **Indices.** NDVI for vegetation, McFeeters NDWI for open water, and MNDWI to separate water from built-up land (`src/lcc/indices.py`).
2. **Classification.** A random forest trained on 300 reference pixels per class and date, using the five bands and three indices, followed by a 5 × 5 majority filter to remove isolated misclassified pixels (`src/lcc/classify.py`).
3. **Change.** A from-to change matrix in hectares and a summary change map (`src/lcc/change.py`).
4. **Accuracy assessment.** A stratified random sample of 100 pixels per mapped class, kept apart from the training pixels, an error matrix, user's and producer's accuracy, kappa, and error-adjusted area estimates with 95% confidence intervals after Olofsson et al. (2014) (`src/lcc/accuracy.py`).

## Run it

```bash
pip install -r requirements.txt
python scripts/run_analysis.py   # rebuilds every table in reports/ and every figure
python -m pytest -q              # 12 tests
```

Settings such as the seed, class spectra, sample sizes and the NDVI loss threshold are in `src/lcc/config.py`.

## Outputs

| File | Contents |
| --- | --- |
| `reports/accuracy_summary.csv` | Overall accuracy and kappa per year |
| `reports/error_matrix_2024.csv` | Validation counts, mapped class by reference class |
| `reports/users_producers_accuracy_2024.csv` | User's and producer's accuracy per class |
| `reports/area_adjusted_estimates_2024.csv` | Mapped and error-adjusted areas with 95% CIs, checked against the true areas |
| `reports/true_class_areas_ha.csv` | True areas from the simulation, for checking the method |
| `reports/class_areas_ha.csv` | Area per class and year |
| `reports/change_matrix_ha.csv` | Hectares moving between classes, 2018 to 2024 |
| `web_export/` | Map layers and validation points used by the companion web map |

## Applying it to real imagery

The same steps apply to Sentinel-2 Level-2A scenes. Replace `simulate.build_dataset` with a loader that reads the B2, B3, B4, B8 and B11 bands (resampling B11 to 10 m), and replace the simulated reference map with training and validation points from field visits or high-resolution image interpretation. In Google Earth Engine, the index and classification steps map directly onto `normalizedDifference` and `ee.Classifier.smileRandomForest`.

## Reference

Olofsson, P., Foody, G. M., Herold, M., Stehman, S. V., Woodcock, C. E. and Wulder, M. A. (2014). Good practices for estimating area and assessing accuracy of land change. *Remote Sensing of Environment*, 148, 42–57.
