from __future__ import annotations

import gc
import os
import threading
import zipfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .config import APP_ROOT, EXAMPLES_DIR, MAX_TRAINING_FILE_BYTES, MAX_XML_BYTES, MAX_XSD_BYTES, MODEL_DIR, MODEL_ID
from .evaluation import (
    MAX_BENCHMARK_BYTES,
    extract_validation_statuses,
    normalized_exact_match,
    parse_benchmark_jsonl,
    summarize_evaluation_rows,
)
from .finetuning import train_qlora_adapter
from .hardware import hardware_dict
from .model import (
    BENCHMARK_REFERENCE,
    EXAMPLE_PROMPTS,
    build_generation_prompt,
    generate_with_repair,
    load_model,
)
from .settings import (
    MAX_ADAPTER_ZIP_UNCOMPRESSED_BYTES,
    available_adapters,
    import_adapter_zip,
    load_app_settings,
    resolve_authorized_adapter,
    save_app_settings,
)
from .training_data import parse_training_jsonl
from .validation import ValidationReport, validate_generated_output, validate_opensim_xml
from .xml_validation import ValidationResult, validate_xml

ArtifactName = Literal[
    "OpenSim 4.6 .osim model XML",
    "OpenSim 4.6 Python API script",
    "General Python code",
    "Natural language explanation",
]

WEB_DIST_DIR = APP_ROOT / "web" / "dist"


class ModelManager:
    """Thread-safe single-slot Hugging Face model and PEFT adapter cache."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._key: tuple[str, bool, str] | None = None
        self._bundle: tuple[Any, Any, str] | None = None

    def status(self) -> dict[str, Any]:
        with self._lock:
            if self._key is None:
                return {"loaded": False, "adapter_path": None, "use_4bit": None, "model_cache_dir": None}
            return {
                "loaded": True,
                "adapter_path": self._key[0] or None,
                "use_4bit": self._key[1],
                "model_cache_dir": self._key[2],
            }

    def obtain(self, adapter_path: str, use_4bit: bool, model_cache_dir: str) -> tuple[Any, Any, str]:
        with self._lock:
            key = (adapter_path, use_4bit, model_cache_dir)
            if self._key != key or self._bundle is None:
                self.release()
                self._bundle = load_model(
                    adapter_path=adapter_path or None,
                    use_4bit=use_4bit,
                    model_cache_dir=model_cache_dir,
                )
                self._key = key
            return self._bundle

    def release(self) -> None:
        with self._lock:
            self._key = None
            self._bundle = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except (ImportError, OSError):
                pass


model_manager = ModelManager()
_inference_lock = threading.RLock()


class GenerateRequest(BaseModel):
    artifact_type: ArtifactName
    task: str = Field(..., min_length=1, max_length=12000)
    context: str = Field(default="", max_length=50000)
    adapter_path: str | None = ""
    auto_repair: bool = True
    max_new_tokens: int | None = Field(default=None, ge=32, le=2048)
    temperature: float | None = Field(default=None, ge=0.0, le=1.0)
    use_4bit: bool | None = None


class XmlValidateRequest(BaseModel):
    xml_text: str = Field(..., min_length=1)
    xsd_text: str | None = None


class CompareRequest(BaseModel):
    artifact_type: Literal[
        "OpenSim 4.6 .osim model XML",
        "OpenSim 4.6 Python API script",
        "General Python code",
    ]
    task: str = Field(..., min_length=1, max_length=12000)
    context: str = Field(default="", max_length=50000)
    reference: str = Field(default="", max_length=50000)
    adapter_path: str = Field(..., min_length=1)
    auto_repair: bool = False
    max_new_tokens: int | None = Field(default=None, ge=32, le=2048)
    temperature: float | None = Field(default=None, ge=0.0, le=1.0)
    use_4bit: bool | None = None


class EvaluateRequest(BaseModel):
    use_bundled: bool = False
    benchmark_jsonl: str | None = None
    adapter_path: str | None = ""
    include_finetuned: bool = True
    auto_repair: bool = True
    max_new_tokens: int | None = Field(default=None, ge=32, le=2048)
    temperature: float | None = Field(default=None, ge=0.0, le=1.0)
    use_4bit: bool | None = None


class SettingsRequest(BaseModel):
    model_cache_dir: str = Field(..., min_length=1)
    adapter_search_paths: list[str] = Field(..., min_length=1)
    max_new_tokens: int = Field(..., ge=32, le=2048)
    temperature: float = Field(..., ge=0.0, le=1.0)
    use_4bit: bool = True


class TrainRequest(BaseModel):
    use_bundled: bool = False
    training_jsonl: str | None = None
    epochs: int = Field(1, ge=1, le=5)
    learning_rate: float = Field(2e-4, gt=0.0, le=1e-2)
    max_length: int = Field(1024, ge=256, le=2048)


def _report_to_dict(report: ValidationReport | None) -> dict[str, Any] | None:
    if report is None:
        return None
    return {
        "artifact_type": report.artifact_type,
        "status": report.status,
        "checks": [asdict(check) for check in report.checks],
    }


def _xml_result_to_dict(result: ValidationResult) -> dict[str, Any]:
    return {
        "well_formed": result.well_formed,
        "schema_valid": result.schema_valid,
        "passed": result.passed,
        "root_element": result.root_element,
        "element_count": result.element_count,
        "open_sim_model_found": result.open_sim_model_found,
        "errors": result.errors,
        "warnings": result.warnings,
    }


def _adapter_entries(search_paths: list[str]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for path in available_adapters(search_paths):
        try:
            label = path.relative_to(APP_ROOT).as_posix()
        except ValueError:
            label = str(path)
        modified = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
        entries.append({"name": path.name, "label": label, "path": str(path), "modified_at": modified})
    return entries


def _read_bounded_upload(upload: UploadFile, max_bytes: int, label: str) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = upload.file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"{label} exceeds the {max_bytes // (1024 * 1024)} MB upload limit.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _load_settings_safe() -> tuple[dict[str, Any], str]:
    try:
        return load_app_settings(), ""
    except ValueError as exc:
        from .settings import DEFAULT_SETTINGS

        return DEFAULT_SETTINGS.copy(), str(exc)


def _run_generation_pipeline(
    prompt: str,
    artifact_type: str,
    adapter_path: str,
    use_4bit: bool,
    settings: dict[str, Any],
    *,
    max_new_tokens: int,
    temperature: float,
    max_repairs: int,
) -> dict[str, Any]:
    with _inference_lock:
        tokenizer, model, device = model_manager.obtain(
            adapter_path,
            use_4bit,
            settings["model_cache_dir"],
        )
        output, report, latency, repairs_used, initial_status = generate_with_repair(
            prompt,
            artifact_type,
            tokenizer,
            model,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            max_repairs=max_repairs,
        )
    adapter_label = f" ({Path(adapter_path).name})" if adapter_path else ""
    mode = "Fine-Tuned Model" if adapter_path else "Base Model"
    return {
        "output": output,
        "artifact_type": artifact_type,
        "latency_seconds": round(latency, 3),
        "model_label": f"{MODEL_ID} · {mode}{adapter_label} · {device}",
        "repairs_used": repairs_used,
        "initial_status": initial_status,
        "report": _report_to_dict(report),
    }


def create_app() -> FastAPI:
    application = FastAPI(
        title="OpenSim-Coder API",
        version=__version__,
        description="Domain-specific OpenSim 4.6 code & XML generation API with static validation and QLoRA support.",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )

    raw_origins = os.environ.get("OPENSIM_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    allowed_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_methods=["GET", "POST", "PUT", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @application.middleware("http")
    async def add_security_headers(request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    @application.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "model_id": MODEL_ID,
            "frontend_built": (WEB_DIST_DIR / "index.html").is_file(),
        }

    @application.get("/api/overview")
    def overview() -> dict[str, Any]:
        settings, settings_error = _load_settings_safe()
        return {
            "model_id": MODEL_ID,
            "hardware": hardware_dict(),
            "settings": settings,
            "settings_error": settings_error,
            "adapters": _adapter_entries(settings["adapter_search_paths"]),
            "loaded_model": model_manager.status(),
            "example_prompts": EXAMPLE_PROMPTS,
            "benchmark_reference": BENCHMARK_REFERENCE,
            "bundled_datasets": {
                "train_available": (EXAMPLES_DIR / "opensim_train_50.jsonl").is_file(),
                "benchmark_available": (EXAMPLES_DIR / "opensim_benchmark_5.jsonl").is_file(),
            },
        }

    @application.post("/api/model/unload")
    def unload_model() -> dict[str, Any]:
        with _inference_lock:
            model_manager.release()
        return {"status": "unloaded", "loaded_model": model_manager.status()}

    @application.post("/api/generate")
    def generate(req: GenerateRequest) -> dict[str, Any]:
        settings, _ = _load_settings_safe()
        try:
            adapter_path = resolve_authorized_adapter(req.adapter_path, settings["adapter_search_paths"])
            prompt = build_generation_prompt(req.artifact_type, req.task.strip())
            if req.context.strip():
                prompt += "\n\nContext supplied by the user:\n" + req.context.strip()
            return _run_generation_pipeline(
                prompt,
                req.artifact_type,
                adapter_path,
                req.use_4bit if req.use_4bit is not None else bool(settings["use_4bit"]),
                settings,
                max_new_tokens=req.max_new_tokens or int(settings["max_new_tokens"]),
                temperature=req.temperature if req.temperature is not None else float(settings["temperature"]),
                max_repairs=1 if req.auto_repair else 0,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (RuntimeError, OSError, ImportError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @application.post("/api/xml/validate")
    def validate_xml_endpoint(req: XmlValidateRequest) -> dict[str, Any]:
        xml_bytes = req.xml_text.encode("utf-8")
        if len(xml_bytes) > MAX_XML_BYTES:
            raise HTTPException(status_code=413, detail=f"XML exceeds the {MAX_XML_BYTES // (1024 * 1024)} MB limit.")
        xsd_bytes = req.xsd_text.encode("utf-8") if req.xsd_text and req.xsd_text.strip() else None
        if xsd_bytes is not None and len(xsd_bytes) > MAX_XSD_BYTES:
            raise HTTPException(status_code=413, detail=f"XSD exceeds the {MAX_XSD_BYTES // (1024 * 1024)} MB limit.")
        result = validate_xml(xml_bytes, xsd_bytes)
        opensim_report = validate_opensim_xml(req.xml_text) if result.well_formed else None
        return {
            "result": _xml_result_to_dict(result),
            "opensim_report": _report_to_dict(opensim_report),
        }

    @application.post("/api/compare")
    def compare_models(req: CompareRequest) -> dict[str, Any]:
        settings, _ = _load_settings_safe()
        try:
            adapter_path = resolve_authorized_adapter(req.adapter_path, settings["adapter_search_paths"])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not adapter_path:
            raise HTTPException(status_code=400, detail="Select a valid LoRA adapter to compare against the Base Model.")

        prompt = build_generation_prompt(req.artifact_type, req.task.strip())
        if req.context.strip():
            prompt += "\n\nContext supplied by the user:\n" + req.context.strip()

        use_4bit = req.use_4bit if req.use_4bit is not None else bool(settings["use_4bit"])
        max_new_tokens = req.max_new_tokens or int(settings["max_new_tokens"])
        temperature = req.temperature if req.temperature is not None else float(settings["temperature"])
        runs: list[dict[str, Any]] = []
        errors: list[str] = []

        for label, path in [("Base Model", ""), ("Fine-Tuned Model", adapter_path)]:
            try:
                generated = _run_generation_pipeline(
                    prompt,
                    req.artifact_type,
                    path,
                    use_4bit,
                    settings,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    max_repairs=1 if req.auto_repair else 0,
                )
                generated["label"] = label
                generated["exact_match"] = (
                    normalized_exact_match(generated["output"], req.reference) if req.reference.strip() else None
                )
                runs.append(generated)
            except Exception as exc:
                errors.append(f"{label}: {exc}")

        delta = round(runs[1]["latency_seconds"] - runs[0]["latency_seconds"], 3) if len(runs) == 2 else None
        return {
            "artifact_type": req.artifact_type,
            "runs": runs,
            "errors": errors,
            "latency_delta_seconds": delta,
        }

    @application.get("/api/examples/benchmark")
    def bundled_benchmark() -> dict[str, Any]:
        bench_path = EXAMPLES_DIR / "opensim_benchmark_5.jsonl"
        if not bench_path.is_file():
            raise HTTPException(status_code=404, detail="Bundled benchmark file was not found.")
        raw = bench_path.read_bytes()
        cases = parse_benchmark_jsonl(raw)
        return {"count": len(cases), "cases": cases, "raw_jsonl": raw.decode("utf-8")}

    @application.post("/api/evaluate/parse")
    def parse_evaluation_upload(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = _read_bounded_upload(file, MAX_BENCHMARK_BYTES, "Benchmark file")
        try:
            cases = parse_benchmark_jsonl(raw)
        except (ValueError, UnicodeDecodeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"count": len(cases), "cases": cases}

    @application.post("/api/evaluate")
    def run_evaluation(req: EvaluateRequest) -> dict[str, Any]:
        settings, _ = _load_settings_safe()
        if req.use_bundled:
            bench_path = EXAMPLES_DIR / "opensim_benchmark_5.jsonl"
            if not bench_path.is_file():
                raise HTTPException(status_code=404, detail="Bundled benchmark dataset not found.")
            raw_bytes = bench_path.read_bytes()
        elif req.benchmark_jsonl and req.benchmark_jsonl.strip():
            raw_bytes = req.benchmark_jsonl.encode("utf-8")
        else:
            raise HTTPException(status_code=400, detail="Provide a benchmark JSONL payload or select the bundled benchmark.")

        try:
            cases = parse_benchmark_jsonl(raw_bytes)
            adapter_path = (
                resolve_authorized_adapter(req.adapter_path, settings["adapter_search_paths"])
                if req.adapter_path
                else ""
            )
        except (ValueError, UnicodeDecodeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        targets = ["Base Model"]
        if req.include_finetuned and adapter_path:
            targets.append("Fine-Tuned Model")

        use_4bit = req.use_4bit if req.use_4bit is not None else bool(settings["use_4bit"])
        max_new_tokens = req.max_new_tokens or int(settings["max_new_tokens"])
        temperature = req.temperature if req.temperature is not None else float(settings["temperature"])
        rows: list[dict[str, Any]] = []
        errors: list[str] = []

        for target in targets:
            path = adapter_path if target == "Fine-Tuned Model" else ""
            for case_index, case in enumerate(cases, start=1):
                prompt = build_generation_prompt(case["artifact_type"], case["prompt"])
                try:
                    generated = _run_generation_pipeline(
                        prompt,
                        case["artifact_type"],
                        path,
                        use_4bit,
                        settings,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        max_repairs=1 if req.auto_repair else 0,
                    )
                    report = validate_generated_output(generated["output"], case["artifact_type"])
                    xml_status, syntax_status = extract_validation_statuses(report, case["artifact_type"])
                    rows.append({
                        "model": target,
                        "case": case_index,
                        "artifact_type": case["artifact_type"],
                        "prompt": case["prompt"],
                        "reference": case["reference"],
                        "output": generated["output"],
                        "exact_match": normalized_exact_match(generated["output"], case["reference"]),
                        "initial_status": generated["initial_status"],
                        "repairs_used": generated["repairs_used"],
                        "xml_validation": xml_status,
                        "python_syntax": syntax_status,
                        "latency_seconds": generated["latency_seconds"],
                        "model_label": generated["model_label"],
                        "report": generated["report"],
                    })
                except Exception as exc:
                    errors.append(f"{target}, case {case_index}: {exc}")

        return {
            "summary": summarize_evaluation_rows(rows) if rows else [],
            "rows": rows,
            "errors": errors,
        }

    @application.get("/api/examples/training")
    def bundled_training() -> dict[str, Any]:
        train_path = EXAMPLES_DIR / "opensim_train_50.jsonl"
        if not train_path.is_file():
            raise HTTPException(status_code=404, detail="Bundled training dataset not found.")
        raw = train_path.read_bytes()
        conversations, notes = parse_training_jsonl(raw)
        return {"count": len(conversations), "sample": conversations[0], "notes": notes}

    @application.post("/api/training/validate")
    def validate_training_upload(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = _read_bounded_upload(file, MAX_TRAINING_FILE_BYTES, "Training archive")
        try:
            conversations, notes = parse_training_jsonl(raw)
        except (ValueError, UnicodeDecodeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "count": len(conversations),
            "sample": conversations[0],
            "notes": notes,
            "raw_jsonl": raw.decode("utf-8-sig"),
        }

    @application.post("/api/training/run")
    def run_training(req: TrainRequest) -> dict[str, Any]:
        settings, _ = _load_settings_safe()
        if req.use_bundled:
            train_path = EXAMPLES_DIR / "opensim_train_50.jsonl"
            if not train_path.is_file():
                raise HTTPException(status_code=404, detail="Bundled training dataset not found.")
            raw_bytes = train_path.read_bytes()
        elif req.training_jsonl and req.training_jsonl.strip():
            raw_bytes = req.training_jsonl.encode("utf-8")
        else:
            raise HTTPException(status_code=400, detail="Provide training JSONL examples or use the bundled dataset.")

        try:
            conversations, _ = parse_training_jsonl(raw_bytes)
            with _inference_lock:
                model_manager.release()
                output_dir, metrics = train_qlora_adapter(
                    conversations,
                    epochs=req.epochs,
                    learning_rate=req.learning_rate,
                    max_length=req.max_length,
                    model_cache_dir=settings["model_cache_dir"],
                )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (OSError, ImportError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        return {
            "adapter_dir": str(output_dir),
            "metrics": metrics,
            "adapters": _adapter_entries(settings["adapter_search_paths"]),
        }

    @application.get("/api/settings")
    def get_settings_endpoint() -> dict[str, Any]:
        settings, settings_error = _load_settings_safe()
        return {"settings": settings, "settings_error": settings_error}

    @application.put("/api/settings")
    def update_settings_endpoint(req: SettingsRequest) -> dict[str, Any]:
        try:
            updated = save_app_settings(req.model_dump())
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with _inference_lock:
            model_manager.release()
        return {
            "settings": updated,
            "adapters": _adapter_entries(updated["adapter_search_paths"]),
        }

    @application.post("/api/adapters/import")
    def import_adapter_endpoint(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = _read_bounded_upload(file, MAX_ADAPTER_ZIP_UNCOMPRESSED_BYTES, "Adapter archive")
        try:
            imported_dir = import_adapter_zip(raw, MODEL_DIR / "adapters")
        except (ValueError, zipfile.BadZipFile, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        settings, _ = _load_settings_safe()
        return {
            "name": imported_dir.name,
            "path": str(imported_dir),
            "adapters": _adapter_entries(settings["adapter_search_paths"]),
        }

    assets_dir = WEB_DIST_DIR / "assets"
    if assets_dir.is_dir():
        application.mount("/assets", StaticFiles(directory=str(assets_dir)), name="web-assets")

    @application.get("/{full_path:path}", include_in_schema=False)
    def serve_frontend(full_path: str):
        if full_path == "api" or full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found.")
        index_file = WEB_DIST_DIR / "index.html"
        if not index_file.is_file():
            return JSONResponse(
                status_code=503,
                content={
                    "detail": "React frontend bundle not found at web/dist/index.html. Run `npm run build` in web/ or use the Vite dev server."
                },
            )
        dist_root = WEB_DIST_DIR.resolve()
        if full_path:
            candidate = (dist_root / full_path).resolve()
            if candidate.is_relative_to(dist_root) and candidate.is_file():
                return FileResponse(candidate)
        return FileResponse(index_file)

    return application


app = create_app()
