import re
import time
from pathlib import Path
from typing import Any

from .config import MODEL_CACHE, MODEL_ID
from .hardware import inspect_hardware


SYSTEM_INSTRUCTION = (
    "You are OpenSim-Coder, a biomechanics research coding assistant specialized in OpenSim 4.6 and human musculoskeletal models. "
    "Understand anatomical body segments and frames, joints and generalized coordinates, muscle-tendon parameters and path-point attachments, "
    "forces and actuators, markers, inverse kinematics, forward dynamics, and the OpenSim Python API. "
    "For .osim output, use authentic OpenSim 4.6 serialized component structures and valid class properties and socket paths; do not invent "
    "XML tags, component classes, connectees, anatomical measurements, muscle parameters, marker locations, or input file paths. "
    "Use SI units for model lengths and masses and radians for rotational coordinate values in model files. Distinguish rotational from "
    "translational coordinates. For muscle GeometryPath definitions, require at least two valid path points. "
    "Use only values and data supplied by the user. If required model details are missing, identify them and do not fabricate a plausible model. "
    "For Python, use the OpenSim 4.6 `opensim` API, state assumptions, and never claim code was executed unless it was. "
    "Do not make clinical diagnoses or present output as clinically validated."
)


def _native_bf16_supported() -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 8 and torch.cuda.is_bf16_supported()


def extract_code_block(text: str, artifact_type: str = "") -> str:
    """Extract code or XML from Markdown fences/preamble while preserving plain responses."""
    raw = text.strip()
    fence_match = re.search(r"```(?:[a-zA-Z0-9_-]+)?[ \t]*\r?\n(.*?)```", raw, re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z0-9_-]*[ \t]*\r?\n?", "", raw).rstrip("`").strip()
    if artifact_type == "OpenSim 4.6 .osim model XML":
        for pattern in (
            r"(<(?:\?xml|OpenSimDocument)\b.*?</OpenSimDocument>)",
            r"(<Model\b.*?</Model>)",
            r"(<(?:\?xml|OpenSimDocument|Model)\b.*)",
        ):
            xml_match = re.search(pattern, raw, re.DOTALL)
            if xml_match:
                return xml_match.group(1).strip()
    return raw


def load_model(
    adapter_path: str | Path | None = None,
    use_4bit: bool = True,
    model_cache_dir: str | Path | None = None,
    merge_adapter: bool = False,
) -> tuple[Any, Any, str]:
    """Load the requested Hugging Face model and, optionally, a local PEFT adapter."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    hardware = inspect_hardware()
    quantize = hardware.cuda_available and use_4bit
    dtype = torch.float16 if hardware.cuda_available else torch.float32
    cache_dir = Path(model_cache_dir or MODEL_CACHE).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)
    adapter = None
    if adapter_path:
        adapter = Path(adapter_path).resolve()
        if (
            not adapter.is_dir()
            or not (adapter / "adapter_config.json").is_file()
            or not any((adapter / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin"))
        ):
            raise ValueError(
                f"LoRA adapter is missing adapter_config.json or adapter weights: {adapter}"
            )

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID,
            cache_dir=str(cache_dir),
            use_fast=True,
        )
        load_kwargs: dict[str, Any] = {
            "cache_dir": str(cache_dir),
            "low_cpu_mem_usage": True,
        }
        if quantize:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=(
                    torch.bfloat16 if _native_bf16_supported() else torch.float16
                ),
            )
            load_kwargs["device_map"] = "auto"
        else:
            load_kwargs["torch_dtype"] = dtype
            if hardware.cuda_available:
                load_kwargs["device_map"] = {"": 0}

        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)
        if not quantize and not hardware.cuda_available:
            model.to("cpu")

        if adapter is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
            if merge_adapter and not quantize:
                model = model.merge_and_unload()

        model.eval()
        return tokenizer, model, hardware.device
    except torch.cuda.OutOfMemoryError as exc:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise RuntimeError(
            "CUDA ran out of memory while loading Qwen2.5-Coder-3B-Instruct. "
            "Enable 4-bit loading, close other GPU workloads, or use a GPU with more memory."
        ) from exc
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise RuntimeError(
                "Model loading ran out of memory. Try 4-bit GPU loading or a machine with more RAM/VRAM."
            ) from exc
        raise


def generate_code(
    prompt: str,
    tokenizer: Any,
    model: Any,
    max_new_tokens: int = 700,
    temperature: float = 0.2,
) -> str:
    """Run actual local model inference and return only newly generated text."""
    import torch

    if not prompt.strip():
        raise ValueError("Enter a task before generating code.")
    if not 1 <= max_new_tokens <= 2048:
        raise ValueError("max_new_tokens must be between 1 and 2048.")

    messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": prompt.strip()},
    ]
    if not getattr(tokenizer, "chat_template", None):
        raise RuntimeError("The selected tokenizer has no chat template; cannot format Qwen messages safely.")
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(rendered, return_tensors="pt")
    input_length = inputs["input_ids"].shape[1]
    if input_length > 24_000:
        raise ValueError(
            f"The task is too long ({input_length} tokens). Keep the prompt below 24,000 tokens so the model has room to respond."
        )
    input_device = model.get_input_embeddings().weight.device
    inputs = inputs.to(input_device)

    try:
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "repetition_penalty": 1.05,
            "pad_token_id": tokenizer.eos_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if temperature > 0:
            gen_kwargs["temperature"] = temperature
        with torch.inference_mode():
            output = model.generate(**inputs, **gen_kwargs)
    except torch.cuda.OutOfMemoryError as exc:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise RuntimeError(
            "CUDA ran out of memory during generation. Reduce the output limit or use 4-bit loading."
        ) from exc
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise RuntimeError(
                "Generation ran out of memory. Reduce the output limit or free GPU/RAM memory."
            ) from exc
        raise

    prompt_length = inputs["input_ids"].shape[1]
    return tokenizer.decode(output[0, prompt_length:], skip_special_tokens=True).strip()


def generate_with_repair(
    prompt: str,
    artifact_type: str,
    tokenizer: Any,
    model: Any,
    *,
    max_new_tokens: int = 700,
    temperature: float = 0.2,
    max_repairs: int = 1,
) -> tuple[str, Any, float, int, str]:
    """Generate code/XML, extract fenced blocks, and optionally run static-feedback repair."""
    from .validation import validate_generated_output

    start = time.perf_counter()
    raw = generate_code(prompt, tokenizer, model, max_new_tokens=max_new_tokens, temperature=temperature)
    total_latency = time.perf_counter() - start
    cleaned = extract_code_block(raw, artifact_type)
    report = validate_generated_output(cleaned, artifact_type)
    initial_status = report.status if report is not None else "N/A"
    repairs_used = 0

    def _needs_repair(rep: Any) -> bool:
        if rep is None:
            return False
        if artifact_type == "OpenSim 4.6 .osim model XML":
            return rep.status in {"FAIL", "WARN"}
        return any(chk.status == "FAIL" for chk in rep.checks)

    while repairs_used < max_repairs and _needs_repair(report):
        findings = "\n".join(
            f"- {chk.status} ({chk.name}): {'; '.join(chk.details)}"
            for chk in report.checks
            if chk.status in {"FAIL", "WARN"}
        )
        repair_prompt = (
            f"{prompt}\n\nPrevious draft:\n{cleaned}\n\n"
            f"Static validation diagnostics:\n{findings}\n\n"
            "Fix only these issues while preserving user-supplied names, values, and paths. "
            "Do not invent missing data."
        )
        t_retry = time.perf_counter()
        raw = generate_code(repair_prompt, tokenizer, model, max_new_tokens=max_new_tokens, temperature=temperature)
        total_latency += time.perf_counter() - t_retry
        cleaned = extract_code_block(raw, artifact_type)
        report = validate_generated_output(cleaned, artifact_type)
        repairs_used += 1

    return cleaned, report, total_latency, repairs_used, initial_status


EXAMPLE_PROMPTS: dict[str, str] = {
    "Model XML · anatomical segments and joints": (
        "Create an OpenSim 4.6 lower-limb model using only the segment anthropometry, inertial properties, "
        "joint definitions, coordinate ranges, frames, and attachment data I provide. List any required missing values; "
        "do not invent geometry or parameters."
    ),
    "Model XML · muscle-tendon path": (
        "Add the muscle-tendon components described in my specification to an OpenSim 4.6 model. Use the provided "
        "muscle class, force and fiber/tendon parameters, parent frames, and at least two path points per muscle. "
        "Identify missing attachment or parameter data instead of guessing."
    ),
    "Model XML · actuators and markers": (
        "Configure the requested OpenSim 4.6 force/actuator components and experimental markers using only the "
        "coordinates, frames, bounds, and marker locations I provide. Preserve valid component connections and report missing data."
    ),
    "Python API · inverse kinematics": (
        "Write an OpenSim 4.6 Python API script to run inverse kinematics for the model and marker trajectory files "
        "whose paths and marker weights I provide. Save the requested motion output. Do not invent paths or claim the script ran."
    ),
    "Python API · forward dynamics": (
        "Write an OpenSim 4.6 Python API script to run forward dynamics with the model, controls, initial states, "
        "external loads, and time interval I provide. Use only those paths and settings, and do not claim the simulation ran."
    ),
}

BENCHMARK_REFERENCE: list[dict[str, Any]] = [
    {
        "model": "Base Model (Qwen2.5-Coder-3B)",
        "cases": 5,
        "exact_match_pct": 0.0,
        "first_try_pass_pct": 40.0,
        "xml_pass_pct": 0.0,
        "python_syntax_pct": 100.0,
        "repairs_used": 2,
        "mean_latency_s": 12.05,
    },
    {
        "model": "Fine-Tuned (QLoRA 50 examples, merged fp16)",
        "cases": 5,
        "exact_match_pct": 100.0,
        "first_try_pass_pct": 100.0,
        "xml_pass_pct": 100.0,
        "python_syntax_pct": 100.0,
        "repairs_used": 0,
        "mean_latency_s": 6.38,
    },
]


def build_generation_prompt(artifact_type: str, task: str) -> str:
    """Build domain-grounded prompt rules paired with the user's OpenSim task."""
    shared_domain_rules = (
        "Biomechanics task: use OpenSim 4.6 terminology and preserve anatomical body-segment, frame, joint, coordinate, "
        "muscle-tendon, force/actuator, and marker relationships from the request. Do not infer missing subject-specific "
        "anthropometry, attachment points, marker coordinates, control data, or file paths. Use radians for rotational "
        "coordinates and distinguish them from translational coordinates."
    )
    instructions = {
        "OpenSim 4.6 .osim model XML": (
            "Target artifact: an OpenSim 4.6 .osim model. Use the OpenSimDocument/Model serialization and the appropriate "
            "BodySet, JointSet, ForceSet, and MarkerSet component collections. Use real OpenSim component class/property names "
            "and valid frame sockets; do not emit generic or legacy XML. Muscle GeometryPaths need at least two valid path points. "
            "Use only specified measurements and connections. Return XML only when the specification is sufficient; otherwise "
            "return a concise list of required missing inputs and no fabricated or incomplete XML."
        ),
        "OpenSim 4.6 Python API script": (
            "Target artifact: an executable Python script using the OpenSim 4.6 Python API. Return Python code only. "
            "Use the official `opensim` Python module (for example, `import opensim as osim`) and version-appropriate API calls "
            "for musculoskeletal model operations, inverse kinematics, or forward dynamics as requested. Use only provided model, "
            "motion, marker, controls, states, external-load, and output paths. Do not claim the script has been run."
        ),
        "General Python code": "Target artifact: practical Python code for biomechanics. Return code and state any required missing inputs; do not fabricate data.",
        "Natural language explanation": "Target artifact: a concise biomechanics explanation. Do not invent code execution or validation results.",
    }
    if artifact_type not in instructions:
        raise ValueError(f"Unsupported artifact_type: {artifact_type}")
    return f"{shared_domain_rules}\n\n{instructions[artifact_type]}\n\nUser request:\n{task}"
