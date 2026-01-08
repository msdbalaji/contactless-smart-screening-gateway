import os
ROOT = os.path.dirname(os.path.dirname(__file__))
CAMERA_INDEX = 0
USE_MODEL = True
MODEL_PATH = os.path.join(ROOT, "models", "hybrid_best.h5")

MOCK_DB_PATH = os.path.join(ROOT, "data", "mock_realtime_db.json")
SCREENSHOT_DIR = os.path.join(ROOT, "docs", "screenshots")
os.makedirs(SCREENSHOT_DIR, exist_ok=True)
