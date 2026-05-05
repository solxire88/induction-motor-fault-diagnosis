"""Global configuration. Single source of truth for paths, constants, and column names."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---- Data paths ----------------------------------------------------------------
DATA_RAW = ROOT / "data" / "raw" / "motor_dataset.parquet"
DATA_INTERIM = ROOT / "data" / "interim" / "motor_clean.parquet"
DATA_PROCESSED = ROOT / "data" / "processed" / "motor_windows.parquet"
DATA_FEATURES = ROOT / "data" / "features" / "motor_features.parquet"
SPLITS_DIR = ROOT / "data" / "features" / "splits"

# ---- Output paths --------------------------------------------------------------
MODELS_DIR = ROOT / "models"
FIGS_DIR = ROOT / "reports" / "figures"
METRICS_DIR = ROOT / "reports" / "metrics"
TABLES_DIR = ROOT / "reports" / "tables"

# ---- Reproducibility -----------------------------------------------------------
RANDOM_STATE = 42

# ---- Signal / domain constants -------------------------------------------------
SAMPLING_RATE_HZ = 42_000          # verified from data (median dt = 24 us, 420k samples / 10 s)
WINDOW_SECONDS = 0.2
WINDOW_SAMPLES = int(WINDOW_SECONDS * SAMPLING_RATE_HZ)   # 8400
WINDOW_OVERLAP = 0.5
LINE_FREQ_HZ = 50                  # confirmed by NB 03 — peak at 46 Hz on healthy spectrum

# ---- Columns -------------------------------------------------------------------
ACCEL_COLS = [
    "Accelerometer 1 (m/s^2)",
    "Accelerometer 2 (m/s^2)",
    "Accelerometer 3 (m/s^2)",
]
MIC_COL = "Microphone (V)"
TEMP_COL = "Temperature (Celsius)"
SENSOR_COLS = ACCEL_COLS + [MIC_COL, TEMP_COL]
META_COLS = ["label", "fault_code", "load", "experiment", "source_file"]
TIME_COL = "time_s"

# ---- Class mapping -------------------------------------------------------------
HEALTHY_CODE = "H_H"
HEALTHY_LABEL = "Healthy"
FAULT_CODES = ["H_H", "B_R", "F_B", "K_A", "R_M", "R_U", "S_W", "V_U"]
FAULT_LABELS = [
    "Healthy",
    "Broken_Rotor_Bar",
    "Faulty_Bearing",
    "Keyway_Misalignment",
    "Rotor_Mass_Unbalance",
    "Rotor_Unbalance",
    "Shaft_Wobble",
    "Voltage_Unbalance",
]
