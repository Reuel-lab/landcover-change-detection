"""Settings shared by every step of the analysis.

Change a value here and rerun scripts/run_analysis.py to rebuild every output.
"""

SEED = 2024

# Study grid: 300 x 300 pixels at 10 m (Sentinel-2 visible and NIR resolution).
ROWS = 300
COLS = 300
PIXEL_SIZE_M = 10.0
PIXEL_AREA_HA = PIXEL_SIZE_M**2 / 10_000

YEARS = (2018, 2024)

CLASSES = {
    0: "Water",
    1: "Forest",
    2: "Cropland",
    3: "Grassland",
    4: "Built-up",
}

CLASS_COLOURS = {
    0: "#2b6cb0",
    1: "#276749",
    2: "#d69e2e",
    3: "#9ae6b4",
    4: "#c53030",
}

# Band order used everywhere: blue, green, red, near infrared, shortwave infrared.
BANDS = ("blue", "green", "red", "nir", "swir1")

# Mean surface reflectance per class and band, loosely based on typical
# Sentinel-2 values. Cropland and grassland are deliberately close, so the
# classifier confuses them the way it does on real imagery.
SPECTRA = {
    0: (0.060, 0.070, 0.050, 0.030, 0.020),
    1: (0.030, 0.060, 0.030, 0.350, 0.150),
    2: (0.058, 0.098, 0.106, 0.265, 0.252),
    3: (0.060, 0.100, 0.116, 0.252, 0.272),
    4: (0.120, 0.140, 0.170, 0.220, 0.280),
}

# Sensor noise per band. Visible bands are dark, so their absolute noise is
# lower; NIR and SWIR carry more, which is what blurs cropland and grassland.
NOISE_SD = (0.010, 0.010, 0.012, 0.040, 0.040)

# Classifier training sample per class and date, drawn from the reference map
# (standing in for field visits and high-resolution image interpretation).
TRAINING_PER_CLASS = 300

# Accuracy assessment: stratified random sample per mapped class, kept separate
# from the training pixels.
VALIDATION_PER_CLASS = 100

# NDVI drop that flags vegetation loss between the two dates.
NDVI_LOSS_THRESHOLD = -0.20
