from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"
MODEL_DIR = APP_ROOT / "models"
MODEL_CACHE = APP_ROOT / "models" / "huggingface"
OUTPUT_DIR = APP_ROOT / "outputs"
ADAPTER_DIR = OUTPUT_DIR / "adapters"
UPLOAD_DIR = APP_ROOT / "data" / "uploads"
EXAMPLES_DIR = APP_ROOT / "data" / "examples"
MAX_XML_BYTES = 5 * 1024 * 1024
MAX_XSD_BYTES = 2 * 1024 * 1024
MAX_TRAINING_FILE_BYTES = 20 * 1024 * 1024
MAX_TRAINING_EXAMPLES = 5000

for directory in (MODEL_CACHE, OUTPUT_DIR, ADAPTER_DIR, UPLOAD_DIR, EXAMPLES_DIR):
    directory.mkdir(parents=True, exist_ok=True)
