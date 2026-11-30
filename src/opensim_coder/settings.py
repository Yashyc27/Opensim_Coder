import io
import json
import zipfile
from pathlib import Path
from typing import Any

from .config import ADAPTER_DIR, MODEL_CACHE, MODEL_DIR, OUTPUT_DIR

MAX_ADAPTER_ZIP_UNCOMPRESSED_BYTES = 250 * 1024 * 1024
ADAPTER_WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")

SETTINGS_PATH = OUTPUT_DIR / "app_settings.json"
DEFAULT_SETTINGS: dict[str, Any] = {
    "model_cache_dir": str(MODEL_CACHE),
    "adapter_search_paths": [
        str(MODEL_DIR),
        str(MODEL_DIR / "adapters"),
        str(MODEL_DIR / "lora_adapters"),
        str(ADAPTER_DIR),
    ],
    "max_new_tokens": 700,
    "temperature": 0.2,
    "use_4bit": True,
}


def load_app_settings() -> dict[str, Any]:
    if not SETTINGS_PATH.is_file():
        return DEFAULT_SETTINGS.copy()
    try:
        saved = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read {SETTINGS_PATH}: {exc}") from exc
    settings = DEFAULT_SETTINGS.copy()
    if isinstance(saved, dict):
        settings.update(saved)
    return validate_settings(settings)


def validate_settings(settings: dict[str, Any]) -> dict[str, Any]:
    cache_dir = str(settings.get("model_cache_dir", "")).strip()
    if not cache_dir:
        raise ValueError("Model cache path cannot be empty.")
    roots = settings.get("adapter_search_paths")
    if not isinstance(roots, list) or not roots or any(not str(path).strip() for path in roots):
        raise ValueError("Provide at least one non-empty adapter search path.")
    max_tokens = int(settings.get("max_new_tokens", 700))
    temperature = float(settings.get("temperature", 0.2))
    if not 32 <= max_tokens <= 2048:
        raise ValueError("Default output length must be between 32 and 2048 tokens.")
    if not 0.0 <= temperature <= 1.0:
        raise ValueError("Temperature must be between 0 and 1.")
    return {
        **settings,
        "model_cache_dir": str(Path(cache_dir).expanduser()),
        "adapter_search_paths": [str(Path(path).expanduser()) for path in roots],
        "max_new_tokens": max_tokens,
        "temperature": temperature,
        "use_4bit": bool(settings.get("use_4bit", True)),
    }


def save_app_settings(settings: dict[str, Any]) -> dict[str, Any]:
    validated = validate_settings(settings)
    cache_dir = Path(validated["model_cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(json.dumps(validated, indent=2), encoding="utf-8")
    return validated


def import_adapter_zip(zip_bytes: bytes, dest_root: Path | None = None) -> Path:
    """Safely extract an exported PEFT LoRA adapter .zip archive into dest_root."""
    if not zip_bytes:
        raise ValueError("Uploaded adapter archive is empty.")
    target_root = (dest_root or (MODEL_DIR / "adapters")).resolve()
    target_root.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        members = [info for info in archive.infolist() if not info.is_dir()]
        if not members:
            raise ValueError("The adapter archive contains no files.")
        total_size = sum(info.file_size for info in members)
        if total_size > MAX_ADAPTER_ZIP_UNCOMPRESSED_BYTES:
            raise ValueError("Adapter archive exceeds the 250 MB uncompressed limit.")

        config_members = [info for info in members if Path(info.filename).name == "adapter_config.json"]
        if len(config_members) != 1:
            raise ValueError("Archive must contain exactly one adapter_config.json file.")
        config_parent = Path(config_members[0].filename).parent
        weight_names = {
            Path(info.filename).name
            for info in members
            if Path(info.filename).parent == config_parent
        }
        if not (set(ADAPTER_WEIGHT_FILES) & weight_names):
            raise ValueError("Archive is missing adapter_model.safetensors or adapter_model.bin alongside adapter_config.json.")

        adapter_name = config_parent.name or "imported-adapter"
        safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in adapter_name).strip("._") or "imported-adapter"
        dest_dir = (target_root / safe_name).resolve()
        if not dest_dir.is_relative_to(target_root):
            raise ValueError("Invalid adapter destination path.")
        dest_dir.mkdir(parents=True, exist_ok=True)

        for info in members:
            rel_path = Path(info.filename)
            if rel_path.is_absolute() or ".." in rel_path.parts:
                raise ValueError(f"Unsafe archive entry path: {info.filename}")
            if rel_path.parent != config_parent:
                continue
            out_file = (dest_dir / rel_path.name).resolve()
            if not out_file.is_relative_to(dest_dir):
                raise ValueError(f"Unsafe archive output path: {info.filename}")
            out_file.write_bytes(archive.read(info))

    return dest_dir


def is_adapter_directory(path: Path) -> bool:
    """Return True when path holds a complete PEFT adapter configuration and weights."""
    return path.is_dir() and (path / "adapter_config.json").is_file() and any(
        (path / weight).is_file() for weight in ADAPTER_WEIGHT_FILES
    )


def available_adapters(search_paths: list[str] | None = None) -> list[Path]:
    """Discover unique valid LoRA adapter directories ordered by latest modification time."""
    roots = search_paths if search_paths is not None else DEFAULT_SETTINGS["adapter_search_paths"]
    candidates: list[Path] = []
    for raw_path in roots:
        root = Path(raw_path).expanduser()
        if is_adapter_directory(root):
            candidates.append(root.resolve())
        if root.is_dir():
            candidates.extend(path.resolve() for path in root.iterdir() if is_adapter_directory(path))
    unique = {path: path for path in candidates}
    return sorted(unique.values(), key=lambda path: path.stat().st_mtime, reverse=True)


def resolve_authorized_adapter(adapter_path: str | None, search_paths: list[str]) -> str:
    """Validate that a requested adapter directory exists and sits under configured search paths."""
    if not adapter_path or not adapter_path.strip():
        return ""
    candidate = Path(adapter_path.strip()).expanduser().resolve()
    allowed_roots = [Path(p).expanduser().resolve() for p in search_paths]
    if not any(candidate == root or candidate.is_relative_to(root) for root in allowed_roots):
        raise ValueError("Requested adapter path is outside the configured adapter search paths.")
    if not is_adapter_directory(candidate):
        raise ValueError("Requested adapter directory is missing adapter_config.json or adapter weights.")
    return str(candidate)
