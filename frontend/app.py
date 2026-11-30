from __future__ import annotations

import csv
import gc
import io
import json
import statistics
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opensim_coder.config import ADAPTER_DIR, EXAMPLES_DIR, MODEL_DIR, MODEL_ID
from opensim_coder.evaluation import (
    extract_validation_statuses,
    normalized_exact_match,
    parse_benchmark_jsonl,
    summarize_evaluation_rows,
)
from opensim_coder.finetuning import train_qlora_adapter
from opensim_coder.hardware import inspect_hardware
from opensim_coder.model import (
    BENCHMARK_REFERENCE,
    EXAMPLE_PROMPTS,
    build_generation_prompt,
    extract_code_block,
    generate_code,
    generate_with_repair,
    load_model,
)
from opensim_coder.settings import (
    DEFAULT_SETTINGS,
    available_adapters,
    import_adapter_zip,
    is_adapter_directory,
    load_app_settings,
    save_app_settings,
)
from opensim_coder.training_data import parse_training_jsonl
from opensim_coder.validation import ValidationReport, validate_generated_output
from opensim_coder.xml_validation import validate_xml


st.set_page_config(
    page_title="OpenSim-Coder",
    page_icon="🦿",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def cached_model(adapter_path: str, use_4bit: bool, model_cache_dir: str):
    return load_model(
        adapter_path=adapter_path or None,
        use_4bit=use_4bit,
        model_cache_dir=model_cache_dir,
    )


def release_model_cache() -> None:
    cached_model.clear()
    st.session_state.pop("loaded_model_key", None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def apply_theme() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
        :root { --ink:#0B1220; --panel:#152236; --line:#263950; --blue:#4C8DFF; --cyan:#43D9E6; --white:#EAF1FA; --muted:#91A4BC; }
        html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
        .stApp { background:var(--ink); color:var(--white); }
        [data-testid="stSidebar"] { background:#0D1727; border-right:1px solid var(--line); }
        [data-testid="stSidebar"] > div:first-child { padding-top:1.2rem; }
        h1,h2,h3 { color:var(--white); letter-spacing:-.025em; }
        h1 { font-size:2.05rem; font-weight:600; }
        h2 { font-size:1.35rem; font-weight:600; }
        p, label, li { color:#C8D5E5; }
        code, pre, textarea, .stCode { font-family:'JetBrains Mono',monospace !important; }
        .brand-mark { font-size:1.05rem; font-weight:700; letter-spacing:-.03em; color:var(--white); }
        .brand-mark span { color:var(--cyan); }
        .brand-sub { margin-top:.25rem; color:var(--muted); font-size:.78rem; }
        .page-intro { border-bottom:1px solid var(--line); padding:0 0 1.15rem; margin-bottom:1.35rem; }
        .page-intro p { color:var(--muted); margin:.35rem 0 0; max-width:64rem; }
        .status-line { color:var(--muted); font-size:.82rem; line-height:1.6; }
        .status-dot { color:var(--cyan); font-weight:700; }
        div[data-testid="stMetric"] { background:var(--panel); border:1px solid var(--line); padding:1rem; border-radius:8px; }
        div[data-testid="stMetricLabel"] { color:var(--muted); }
        div[data-testid="stMetricValue"] { color:var(--white); }
        .stButton > button[kind="primary"] { background:var(--blue); border:1px solid var(--blue); color:#07101E; font-weight:700; }
        .stButton > button { border-radius:6px; }
        .stButton > button:focus-visible, button:focus-visible, input:focus-visible, textarea:focus-visible { outline:3px solid var(--cyan) !important; outline-offset:2px; }
        .stTextArea textarea, .stTextInput input { background:#0E1929; color:var(--white); border:1px solid var(--line); }
        [data-testid="stFileUploader"] { background:#0E1929; border:1px dashed #37506D; border-radius:8px; padding:.3rem; }
        .mono-note { color:var(--muted); font-family:'JetBrains Mono',monospace; font-size:.74rem; }
        @media (max-width: 850px) { h1 { font-size:1.7rem; } }
        @media (prefers-reduced-motion: reduce) { *, *::before, *::after { scroll-behavior:auto !important; transition:none !important; animation:none !important; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def intro(title: str, description: str) -> None:
    st.markdown(
        f'<div class="page-intro"><h1>{title}</h1><p>{description}</p></div>',
        unsafe_allow_html=True,
    )


def get_settings() -> dict:
    if "app_settings" not in st.session_state:
        try:
            st.session_state.app_settings = load_app_settings()
            st.session_state.settings_error = ""
        except ValueError as exc:
            st.session_state.app_settings = DEFAULT_SETTINGS.copy()
            st.session_state.settings_error = str(exc)
    return st.session_state.app_settings


def render_sidebar() -> tuple[str, str, str, bool, bool, dict]:
    hardware = inspect_hardware()
    settings = get_settings()
    with st.sidebar:
        st.markdown('<div class="brand-mark">OpenSim<span>-Coder</span></div>', unsafe_allow_html=True)
        st.markdown('<div class="brand-sub">Local biomechanics coding workbench</div>', unsafe_allow_html=True)
        st.divider()
        page = st.radio(
            "Workspace",
            ["Dashboard", "XML Generator", "Python Generator", "Model Comparison", "Evaluation", "Settings"],
            label_visibility="visible",
        )
        st.divider()
        st.markdown("**Runtime**")
        st.markdown(
            f'<div class="status-line"><span class="status-dot">●</span> {hardware.device_name}<br>'
            f'{hardware.device.upper()} · {hardware.total_memory_gb or "—"} GB memory</div>',
            unsafe_allow_html=True,
        )
        model_mode = st.radio("Inference model", ["Base Model", "Fine-Tuned Model"], horizontal=True)
        st.session_state.model_mode = model_mode
        adapters = available_adapters(settings["adapter_search_paths"])
        adapter_path = ""
        adapter_available = model_mode == "Base Model"
        if model_mode == "Fine-Tuned Model":
            if adapters:
                adapter_options = {}
                for path in adapters:
                    try:
                        label = path.relative_to(ROOT).as_posix()
                    except ValueError:
                        label = str(path)
                    adapter_options[label] = str(path)
                selected_adapter = st.selectbox("LoRA adapter", list(adapter_options))
                adapter_path = adapter_options[selected_adapter]
                adapter_available = True
                st.success(f"Adapter found: `{Path(adapter_path)}`")
            else:
                st.warning("No LoRA adapter found in the configured model paths. Fine-Tuned Model inference is disabled.")
                adapter_available = False

        use_4bit = bool(settings["use_4bit"] and hardware.cuda_available and hardware.qlora_available)
        if hardware.cuda_available and hardware.qlora_available:
            use_4bit = st.checkbox("4-bit model loading", value=use_4bit)
        elif hardware.cuda_available:
            st.warning("bitsandbytes is unavailable; inference will use the unquantized GPU model.")
        else:
            st.caption("CPU inference uses float32. QLoRA training needs a supported CUDA GPU.")

        cache_dir = settings["model_cache_dir"]
        model_key = (adapter_path, use_4bit, cache_dir)
        if st.button("Load model", use_container_width=True, disabled=not adapter_available):
            with st.spinner("Downloading or loading Qwen weights…"):
                try:
                    if st.session_state.get("loaded_model_key") != model_key:
                        release_model_cache()
                    cached_model(adapter_path, use_4bit, cache_dir)
                    st.session_state.loaded_model_key = model_key
                    st.success("Model loaded.")
                except Exception as exc:
                    st.error(f"Model load failed: {exc}")
        if adapter_available and st.session_state.get("loaded_model_key") == model_key:
            st.success(f"{model_mode} ready for inference")
        else:
            st.caption("Model weights load on demand.")
        st.caption(MODEL_ID)
    return page, model_mode, adapter_path, use_4bit, adapter_available, settings


def obtain_model(adapter_path: str, use_4bit: bool, settings: dict):
    cache_dir = settings["model_cache_dir"]
    key = (adapter_path, use_4bit, cache_dir)
    if st.session_state.get("loaded_model_key") != key:
        release_model_cache()
        with st.spinner("Loading the real Hugging Face model into this session…"):
            bundle = cached_model(adapter_path, use_4bit, cache_dir)
        st.session_state.loaded_model_key = key
        return bundle
    return cached_model(adapter_path, use_4bit, cache_dir)


def generate_once(
    prompt: str,
    adapter_path: str,
    use_4bit: bool,
    settings: dict,
    artifact_type: str = "",
) -> tuple[str, float, str]:
    tokenizer, model, device = obtain_model(adapter_path, use_4bit, settings)
    start = time.perf_counter()
    output = generate_code(
        prompt,
        tokenizer,
        model,
        max_new_tokens=settings["max_new_tokens"],
        temperature=settings["temperature"],
    )
    elapsed = time.perf_counter() - start
    cleaned = extract_code_block(output, artifact_type) if artifact_type else output
    adapter_label = f" ({Path(adapter_path).name})" if adapter_path else ""
    mode = "Fine-Tuned Model" if adapter_path else "Base Model"
    return cleaned, elapsed, f"{MODEL_ID} · {mode}{adapter_label} · {device}"


def load_example_prompt(example_key: str, task_key: str) -> None:
    selected = st.session_state[example_key]
    if selected in EXAMPLE_PROMPTS:
        st.session_state[task_key] = EXAMPLE_PROMPTS[selected]


def render_generator_page(
    title: str,
    description: str,
    artifact_type: str,
    adapter_path: str,
    use_4bit: bool,
    adapter_available: bool,
    settings: dict,
    output_key: str,
) -> None:
    intro(title, description)
    if st.session_state.get("settings_error"):
        st.warning(f"Saved settings could not be read: {st.session_state.settings_error}. Defaults are active.")
    left, right = st.columns([1.05, 0.95], gap="large")
    with left:
        task_key = f"{output_key}_task"
        example_key = f"{output_key}_example"
        if artifact_type == "OpenSim 4.6 .osim model XML":
            examples = list(EXAMPLE_PROMPTS)[:3]
        else:
            examples = list(EXAMPLE_PROMPTS)[3:]
        st.selectbox(
            "Biomechanics example prompt",
            ["Choose an example"] + examples,
            key=example_key,
            on_change=load_example_prompt,
            args=(example_key, task_key),
        )
        with st.form(f"{output_key}_form"):
            task = st.text_area(
                "Describe the OpenSim or biomechanics task",
                height=170,
                max_chars=6000,
                key=task_key,
                placeholder="Specify anatomy, frames, parameters, units, inputs, and desired outputs. Use an example above to start.",
            )
            context = st.text_area(
                "Relevant code, XML, or error message (optional)",
                height=140,
                max_chars=25000,
                placeholder="Paste only the context needed for this task.",
            )
            st.caption(
                f"Default generation settings: {settings['max_new_tokens']} tokens · temperature {settings['temperature']:.2f}"
            )
            auto_repair = st.checkbox(
                "Auto-repair once if static checks find issues",
                value=True,
                key=f"{output_key}_auto_repair",
            )
            submitted = st.form_submit_button(
                f"Generate with {'Fine-Tuned' if adapter_path else 'Base'} Model",
                type="primary",
                use_container_width=True,
                disabled=(st.session_state.get("model_mode") == "Fine-Tuned Model" and not adapter_available),
            )
        if submitted:
            if not task.strip():
                st.warning("Add a natural-language instruction before generating.")
            else:
                st.session_state.pop(output_key, None)
                prompt = build_generation_prompt(artifact_type, task.strip())
                if context.strip():
                    prompt += "\n\nContext supplied by the user:\n" + context.strip()
                with st.spinner("Loading the selected model and generating…"):
                    try:
                        tokenizer, model, device = obtain_model(adapter_path, use_4bit, settings)
                        adapter_label = f" ({Path(adapter_path).name})" if adapter_path else ""
                        mode = "Fine-Tuned Model" if adapter_path else "Base Model"
                        model_label = f"{MODEL_ID} · {mode}{adapter_label} · {device}"
                        output, report, latency, repairs_used, initial_status = generate_with_repair(
                            prompt,
                            artifact_type,
                            tokenizer,
                            model,
                            max_new_tokens=settings["max_new_tokens"],
                            temperature=settings["temperature"],
                            max_repairs=1 if auto_repair else 0,
                        )
                        st.session_state[output_key] = {
                            "output": output,
                            "artifact_type": artifact_type,
                            "latency": latency,
                            "model": model_label,
                            "report": report,
                            "repairs_used": repairs_used,
                            "initial_status": initial_status,
                            "validation_error": None,
                        }
                    except Exception as exc:
                        st.error(f"Generation failed: {exc}")

    with right:
        record = st.session_state.get(output_key)
        if not record:
            st.subheader("Generated output")
            st.write("No output yet. Generation uses actual local Hugging Face inference; the first run downloads model weights.")
        else:
            render_output_record(record)


def render_output_record(record: dict) -> None:
    artifact_type = record["artifact_type"]
    st.subheader("Generated output")
    st.caption(f"Actual inference · {record['model']}")
    language, extension, mime = output_format(artifact_type)
    st.code(record["output"], language=language)
    st.download_button(
        f"Download generated draft (.{extension})",
        data=record["output"].encode("utf-8"),
        file_name=f"opensim_coder_output.{extension}",
        mime=mime,
        key=f"download_{id(record)}",
        use_container_width=True,
    )
    st.metric("Inference latency (model load excluded)", f"{record['latency']:.2f} s")
    if record.get("repairs_used"):
        st.caption(f"Auto-repair ran once (initial static status: {record.get('initial_status', '—')}).")
    render_generated_validation(record.get("report"), record.get("validation_error"))


def output_format(artifact_type: str) -> tuple[str, str, str]:
    return {
        "OpenSim 4.6 .osim model XML": ("xml", "osim", "application/xml"),
        "OpenSim 4.6 Python API script": ("python", "py", "text/x-python"),
        "General Python code": ("python", "py", "text/x-python"),
        "Natural language explanation": ("text", "txt", "text/plain"),
    }.get(artifact_type, ("text", "txt", "text/plain"))


def render_generated_validation(report: ValidationReport | None, error: str | None) -> None:
    st.subheader("Automated validation")
    if error:
        st.error(f"Validation could not complete: {error}. The output has not passed validation.")
        return
    if report is None:
        st.info("No automated validation applies to this output type.")
        return
    st.caption(f"Checks for: {report.artifact_type}")

    if report.status == "FAIL":
        st.error("FAIL — one or more applicable checks failed. The output is not validated.")
    elif report.status == "WARN":
        st.warning("WARNING — review the findings. The output is not confirmed valid.")
    else:
        st.success("PASS — all applicable static checks passed. This is not an OpenSim runtime validation.")

    for check in report.checks:
        title = f"{check.status} · {check.name}"
        with st.expander(title, expanded=check.status in {"FAIL", "WARN"}):
            for detail in check.details:
                st.write(detail)


def render_xml_validation() -> None:
    intro(
        "Inspect an OpenSim XML file",
        "Check XML well-formedness with a hardened lxml parser, inspect basic OpenSim structure, and optionally validate against an XSD you provide.",
    )
    xml_file = st.file_uploader("OpenSim XML file", type=["xml"], key="xml_upload")
    xsd_file = st.file_uploader("Optional XML Schema (XSD)", type=["xsd", "xml"], key="xsd_upload")
    if xml_file is not None:
        try:
            initial_text = xml_file.getvalue().decode("utf-8")
        except UnicodeDecodeError:
            st.error("The uploaded file is not UTF-8 text and cannot be shown in the editor.")
            initial_text = ""
    else:
        initial_text = ""
    if st.session_state.get("xml_source_name") != (xml_file.name if xml_file else None):
        st.session_state.xml_editor = initial_text
        st.session_state.xml_source_name = xml_file.name if xml_file else None

    xml_text = st.text_area(
        "XML content",
        key="xml_editor",
        height=360,
        placeholder="Upload a model file or paste XML here.",
    )
    if st.button("Validate XML", type="primary", disabled=not bool(xml_text.strip())):
        xsd_bytes = xsd_file.getvalue() if xsd_file else None
        result = validate_xml(xml_text.encode("utf-8"), xsd_bytes)
        st.session_state.xml_validation_result = result

    result = st.session_state.get("xml_validation_result")
    if result:
        if result.passed and result.schema_valid is True:
            st.success("XML is well-formed and valid against the supplied XSD.")
        elif result.passed:
            st.success("XML is well-formed. Schema validity was not established.")
        else:
            st.error("XML validation found errors.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Well-formed", "Yes" if result.well_formed else "No")
        c2.metric("XSD check", "Not supplied" if result.schema_valid is None else ("Valid" if result.schema_valid else "Invalid"))
        c3.metric("Elements", result.element_count)
        st.write(f"**Root element:** `{result.root_element or '—'}`")
        st.write(f"**OpenSim `<Model>` found:** {'Yes' if result.open_sim_model_found else 'No'}")
        for message in result.errors:
            st.error(message)
        for message in result.warnings:
            st.warning(message)
        st.caption("A well-formed file is not automatically a valid or executable OpenSim model. No universal OpenSim XSD is bundled.")


def render_finetuning(settings: dict) -> None:
    st.divider()
    st.subheader("Fine-tune a LoRA adapter")
    st.write("Train a real 4-bit QLoRA adapter from local JSONL examples. This requires a supported CUDA GPU and bitsandbytes.")
    hardware = inspect_hardware()
    col_a, col_b = st.columns([1.1, 0.9], gap="large")
    with col_a:
        st.subheader("Training data")
        st.write("Upload UTF-8 JSONL with at least two instruction/answer examples, or load the bundled OpenSim 4.6 starter dataset.")
        bundled_train = EXAMPLES_DIR / "opensim_train_50.jsonl"
        use_bundled_train = bundled_train.is_file() and st.checkbox(
            "Use bundled 50-example OpenSim 4.6 starter dataset",
            value=False,
            key="use_bundled_train",
        )
        training_file = None if use_bundled_train else st.file_uploader("Training examples (.jsonl)", type=["jsonl"], key="training_jsonl")
        raw_training_bytes = bundled_train.read_bytes() if use_bundled_train else (training_file.getvalue() if training_file else None)
        if raw_training_bytes:
            try:
                conversations, notes = parse_training_jsonl(raw_training_bytes)
                st.success(f"Validated {len(conversations)} training examples.")
                for note in notes:
                    st.caption(note)
                with st.expander("Preview first normalized example"):
                    st.json(conversations[0])
            except (ValueError, UnicodeDecodeError) as exc:
                conversations = None
                st.error(str(exc))
        else:
            conversations = None

        with st.form("training_form"):
            epochs = st.select_slider("Epochs", options=[1, 2, 3, 4, 5], value=1)
            learning_rate = st.select_slider(
                "Learning rate",
                options=[1e-4, 2e-4, 5e-4],
                value=2e-4,
                format_func=lambda value: f"{value:.0e}",
            )
            max_length = st.select_slider("Sequence length", options=[512, 768, 1024, 1536, 2048], value=1024)
            train_clicked = st.form_submit_button(
                "Train QLoRA adapter",
                type="primary",
                use_container_width=True,
                disabled=not hardware.qlora_available or conversations is None,
            )
        if not hardware.cuda_available:
            st.warning("No CUDA GPU detected. Inference may still run on CPU; QLoRA training is unavailable.")
        elif not hardware.qlora_available:
            st.warning("CUDA is available, but bitsandbytes did not load. QLoRA training is unavailable until it is fixed.")

        if train_clicked and conversations:
            try:
                release_model_cache()
                with st.spinner("Downloading the base model and training the adapter locally…"):
                    output_path, metrics = train_qlora_adapter(
                        conversations,
                        epochs=epochs,
                        learning_rate=learning_rate,
                        max_length=max_length,
                        model_cache_dir=settings["model_cache_dir"],
                    )
                st.session_state.last_adapter = str(output_path)
                st.success(f"Adapter saved to `{output_path.relative_to(ROOT)}`")
                st.json(metrics)
            except Exception as exc:
                st.error(f"Training failed: {exc}")
    with col_b:
        st.subheader("Runtime requirements")
        st.metric("Accelerator", hardware.device_name)
        st.metric("CUDA memory", f"{hardware.total_memory_gb} GB" if hardware.total_memory_gb else "Not available")
        st.metric("QLoRA ready", "Yes" if hardware.qlora_available else "No")
        st.markdown("**What training saves**")
        st.write("A PEFT adapter and training metrics under `outputs/adapters/`. The base model remains unchanged.")
        st.warning("Training data and generated adapters stay on this machine. Use data you are authorized to train on; avoid identifiable participant data.")
        if st.session_state.get("last_adapter"):
            st.info("The new adapter appears in the Model weights selector after the next rerun.")


def render_dashboard(settings: dict, model_mode: str, adapter_path: str, use_4bit: bool) -> None:
    intro("OpenSim-Coder", "A local scientific coding workspace for OpenSim 4.6 XML, Python API scripts, model comparison, and validation.")
    hardware = inspect_hardware()
    adapter_count = len(available_adapters(settings["adapter_search_paths"]))
    loaded = st.session_state.get("loaded_model_key")
    expected_key = (adapter_path, use_4bit, settings["model_cache_dir"])
    model_status = "Loaded for this session" if loaded == expected_key else "Not loaded"
    cols = st.columns(4)
    cols[0].metric("Base model", "Qwen2.5-Coder-3B")
    cols[1].metric("Runtime", hardware.device_name)
    cols[2].metric("LoRA adapters", adapter_count)
    cols[3].metric("Model status", model_status)
    if st.session_state.get("settings_error"):
        st.warning(f"Saved settings could not be read: {st.session_state.settings_error}. Defaults are active.")
    st.markdown("### Project overview")
    overview = [
        {"Workspace": "XML Generator", "What it does": "Generate requested anatomical model components and check bodies, joints, coordinates, muscles, markers, actuators, and units."},
        {"Workspace": "Python Generator", "What it does": "Generate OpenSim 4.6 API scripts for model work, inverse kinematics, or forward dynamics; parse syntax without execution."},
        {"Workspace": "Model Comparison", "What it does": "Run the same request against the base and selected LoRA model; compare measured latency and checks."},
        {"Workspace": "Evaluation", "What it does": "Evaluate actual generations against user-provided reference JSONL; no benchmark outputs are fabricated."},
    ]
    st.table(overview)
    with st.expander("Verified Colab Free Tier T4 benchmark reference (5 held-out tasks)"):
        st.table([
            {
                "Model": row["model"],
                "Exact-match": f"{row['exact_match_pct']:.1f}%",
                "First-try pass": f"{row['first_try_pass_pct']:.1f}%",
                "XML pass": f"{row['xml_pass_pct']:.1f}%",
                "Python syntax": f"{row['python_syntax_pct']:.1f}%",
                "Mean latency": f"{row['mean_latency_s']:.2f} s",
            }
            for row in BENCHMARK_REFERENCE
        ])
        st.caption("Measured in Google Colab Free Tier T4 GPU using OpenSim_Coder_Colab.ipynb across 5 held-out OpenSim 4.6 tasks.")
    st.caption(f"Model: `{MODEL_ID}` · cache: `{settings['model_cache_dir']}` · active selection: {model_mode}")
    st.info("A passing static validation report is not a guarantee that OpenSim will load or simulate a model. Generated code is never executed by the app.")
    st.link_button("Open Qwen model card", "https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct")


def render_settings(settings: dict) -> None:
    intro("Settings", "Configure local model storage, adapter discovery, and default generation parameters.")
    st.markdown(f"**Base model**\n\n`{MODEL_ID}`")
    if st.session_state.get("settings_error"):
        st.warning(f"Saved settings could not be read: {st.session_state.settings_error}. Defaults are active until saved.")
    if st.session_state.pop("settings_saved", False):
        st.success("Settings saved.")

    with st.form("app_settings_form"):
        model_cache_dir = st.text_input("Hugging Face model cache path", value=settings["model_cache_dir"])
        adapter_paths_text = st.text_area(
            "Adapter search paths (one folder per line)",
            value="\n".join(settings["adapter_search_paths"]),
            height=120,
            help="Each folder may contain an adapter directly or child adapter folders.",
        )
        max_new_tokens = st.slider("Default maximum generated tokens", 32, 2048, settings["max_new_tokens"], step=32)
        temperature = st.slider("Default temperature", 0.0, 1.0, float(settings["temperature"]), step=0.05)
        use_4bit = st.checkbox("Use 4-bit loading when CUDA and bitsandbytes are available", value=bool(settings["use_4bit"]))
        save = st.form_submit_button("Save settings", type="primary")
    if save:
        new_settings = {
            "model_cache_dir": model_cache_dir,
            "adapter_search_paths": [line.strip() for line in adapter_paths_text.splitlines() if line.strip()],
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "use_4bit": use_4bit,
        }
        try:
            updated = save_app_settings(new_settings)
            release_model_cache()
            st.session_state.app_settings = updated
            st.session_state.settings_error = ""
            st.session_state.settings_saved = True
            st.rerun()
        except (ValueError, OSError) as exc:
            st.error(f"Settings were not saved: {exc}")

    st.divider()
    st.subheader("Import LoRA adapter (.zip from Colab)")
    st.write("Upload a zipped PEFT adapter exported from `OpenSim_Coder_Colab.ipynb` to install it under `models/adapters/`.")
    adapter_zip = st.file_uploader("Adapter archive (.zip)", type=["zip"], key="adapter_zip_upload")
    if adapter_zip and st.button("Import adapter archive", key="import_adapter_btn"):
        try:
            imported_dir = import_adapter_zip(adapter_zip.getvalue(), MODEL_DIR / "adapters")
            st.success(f"Imported adapter to `{imported_dir.relative_to(ROOT)}`. Select **Fine-Tuned Model** in the sidebar to use it.")
        except (ValueError, zipfile.BadZipFile, OSError) as exc:
            st.error(f"Adapter import failed: {exc}")

    render_finetuning(settings)


def render_model_comparison(adapter_path: str, adapter_available: bool, use_4bit: bool, settings: dict) -> None:
    intro("Model Comparison", "Send one identical task to the base model and a selected LoRA adapter; compare actual outputs and measured inference latency.")
    if not adapter_available or not adapter_path:
        st.warning("A complete LoRA adapter is not available in the configured model paths. Add one to enable a base-versus-fine-tuned comparison.")
        return
    with st.form("comparison_form"):
        artifact_type = st.selectbox("Artifact type", ["OpenSim 4.6 .osim model XML", "OpenSim 4.6 Python API script", "General Python code"])
        task = st.text_area("Shared natural-language task", height=130, max_chars=6000)
        context = st.text_area("Shared context (optional)", height=100, max_chars=20000)
        reference = st.text_area("Expected reference output (optional; enables exact-match accuracy)", height=130, max_chars=20000)
        compare = st.form_submit_button("Run both models", type="primary", use_container_width=True)
    if compare:
        if not task.strip():
            st.warning("Enter the shared task first.")
        else:
            prompt = build_generation_prompt(artifact_type, task.strip())
            if context.strip():
                prompt += "\n\nContext supplied by the user:\n" + context.strip()
            runs = []
            errors = []
            for label, path in [("Base Model", ""), ("Fine-Tuned Model", adapter_path)]:
                release_model_cache()
                try:
                    with st.spinner(f"Running actual inference with {label}…"):
                        output, latency, model_label = generate_once(
                            prompt, path, use_4bit, settings, artifact_type=artifact_type
                        )
                    report = validate_generated_output(output, artifact_type)
                    runs.append({
                        "label": label,
                        "output": output,
                        "latency": latency,
                        "model": model_label,
                        "validation": report,
                        "exact_match": normalized_exact_match(output, reference) if reference.strip() else None,
                    })
                except Exception as exc:
                    errors.append(f"{label}: {exc}")
            st.session_state.comparison_runs = runs
            st.session_state.comparison_errors = errors
            st.session_state.comparison_artifact = artifact_type
            st.session_state.comparison_has_reference = bool(reference.strip())

    for message in st.session_state.get("comparison_errors", []):
        st.error(message)
    runs = st.session_state.get("comparison_runs", [])
    if runs:
        columns = st.columns(len(runs))
        for column, run in zip(columns, runs):
            with column:
                st.subheader(run["label"])
                st.caption(run["model"])
                st.metric("Inference latency · model load excluded", f"{run['latency']:.2f} s")
                if run["exact_match"] is not None:
                    st.metric("Reference exact match", "Yes" if run["exact_match"] else "No")
                st.code(run["output"], language=output_format(st.session_state.comparison_artifact)[0])
                extension = output_format(st.session_state.comparison_artifact)[1]
                st.download_button(
                    f"Download {run['label']} draft",
                    run["output"].encode("utf-8"),
                    file_name=f"{run['label'].lower().replace(' ', '_')}.{extension}",
                    mime=output_format(st.session_state.comparison_artifact)[2],
                    key=f"compare_download_{run['label']}",
                )
                render_generated_validation(run["validation"], None)
        if len(runs) == 2:
            delta = runs[1]["latency"] - runs[0]["latency"]
            st.caption(f"Measured fine-tuned minus base inference latency: {delta:+.2f} seconds. Model loading time is excluded.")
    if st.session_state.get("comparison_has_reference", False):
        st.caption("Exact match is whitespace-normalized string equality against the reference; it is not semantic correctness.")


def render_evaluation(adapter_path: str, adapter_available: bool, use_4bit: bool, settings: dict) -> None:
    intro("Evaluation", "Measure XML checks, Python syntax, exact-match accuracy against references, and inference latency from real model runs.")
    st.write("Upload UTF-8 JSONL with `prompt`, `reference` (or `expected`), and `artifact_type` (`osim`, `python`, or `general_python`), or run the bundled 5-case held-out benchmark.")
    bundled_bench = EXAMPLES_DIR / "opensim_benchmark_5.jsonl"
    use_bundled_bench = bundled_bench.is_file() and st.checkbox(
        "Use bundled 5-case OpenSim 4.6 held-out benchmark",
        value=False,
        key="use_bundled_bench",
    )
    benchmark_file = None if use_bundled_bench else st.file_uploader("Labeled benchmark JSONL", type=["jsonl"], key="evaluation_benchmark")
    raw_bench_bytes = bundled_bench.read_bytes() if use_bundled_bench else (benchmark_file.getvalue() if benchmark_file else None)
    cases = None
    if raw_bench_bytes:
        try:
            cases = parse_benchmark_jsonl(raw_bench_bytes)
            st.success(f"Loaded {len(cases)} labeled benchmark cases.")
            with st.expander("Preview first case"):
                st.json(cases[0])
        except (ValueError, UnicodeDecodeError) as exc:
            st.error(str(exc))

    model_targets = ["Base Model"] + (["Fine-Tuned Model"] if adapter_available and adapter_path else [])
    if len(model_targets) == 1:
        st.info("No fine-tuned adapter is available. Evaluation can run against the base model only.")
    include_finetuned = len(model_targets) == 2 and st.checkbox("Also evaluate the selected fine-tuned adapter", value=True)
    selected_targets = model_targets if include_finetuned else ["Base Model"]
    run = st.button("Run benchmark with actual inference", type="primary", disabled=cases is None, use_container_width=True)
    if run and cases:
        st.session_state.evaluation_rows = []
        st.session_state.evaluation_errors = []
        all_rows: list[dict] = []
        errors: list[str] = []
        total = len(cases) * len(selected_targets)
        progress = st.progress(0.0, text="Starting benchmark…")
        completed = 0
        for target in selected_targets:
            path = adapter_path if target == "Fine-Tuned Model" else ""
            release_model_cache()
            for case_index, case in enumerate(cases, start=1):
                prompt = build_generation_prompt(case["artifact_type"], case["prompt"])
                try:
                    with st.spinner(f"{target}: case {case_index} of {len(cases)}…"):
                        prediction, latency, model_label = generate_once(
                            prompt, path, use_4bit, settings, artifact_type=case["artifact_type"]
                        )
                    report = validate_generated_output(prediction, case["artifact_type"])
                    exact = normalized_exact_match(prediction, case["reference"])
                    xml_status, syntax_status = extract_validation_statuses(report, case["artifact_type"])
                    all_rows.append({
                        "model": target,
                        "case": case_index,
                        "artifact_type": case["artifact_type"],
                        "exact_match": exact,
                        "latency_seconds": latency,
                        "xml_validation": xml_status,
                        "python_syntax": syntax_status,
                        "output": prediction,
                        "reference": case["reference"],
                        "model_label": model_label,
                        "report": report,
                    })
                except Exception as exc:
                    errors.append(f"{target}, case {case_index}: {exc}")
                completed += 1
                progress.progress(completed / total, text=f"Completed {completed} of {total} model/case runs")
        st.session_state.evaluation_rows = all_rows
        st.session_state.evaluation_errors = errors

    for message in st.session_state.get("evaluation_errors", []):
        st.error(message)
    rows = st.session_state.get("evaluation_rows", [])
    if rows:
        aggregated = summarize_evaluation_rows(rows)
        summary = [
            {
                "Model": item["model"],
                "Completed cases": item["cases"],
                "Reference exact-match accuracy": f"{item['exact_match_pct']:.1f}%",
                "XML full-check pass rate": (
                    f"{item['xml_pass_pct']:.1f}% ({item['xml_cases']} XML)" if item["xml_cases"] else "N/A"
                ),
                "Python syntax pass rate": (
                    f"{item['python_syntax_pct']:.1f}% ({item['python_cases']} scripts)" if item["python_cases"] else "N/A"
                ),
                "Mean inference latency": f"{item['mean_latency_s']:.2f} s",
            }
            for item in aggregated
        ]
        st.table(summary)
        chart_rows = [
            {
                "Model": item["model"],
                "Exact-match (%)": item["exact_match_pct"],
                "XML pass (%)": item["xml_pass_pct"] or 0.0,
                "Python syntax (%)": item["python_syntax_pct"] or 0.0,
                "Mean latency (s)": item["mean_latency_s"],
            }
            for item in aggregated
        ]
        chart_df = pd.DataFrame(chart_rows).set_index("Model")
        c_left, c_right = st.columns(2)
        with c_left:
            st.caption("Accuracy & static validation pass rates (%)")
            st.bar_chart(chart_df[["Exact-match (%)", "XML pass (%)", "Python syntax (%)"]])
        with c_right:
            st.caption("Mean inference latency (s)")
            st.bar_chart(chart_df[["Mean latency (s)"]])

        csv_buf = io.StringIO()
        writer = csv.DictWriter(
            csv_buf,
            fieldnames=["model", "case", "artifact_type", "exact_match", "xml_validation", "python_syntax", "latency_seconds", "model_label"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in writer.fieldnames})
        json_export = json.dumps(
            [{"model": r["model"], "case": r["case"], "artifact_type": r["artifact_type"], "exact_match": r["exact_match"], "xml_validation": r["xml_validation"], "python_syntax": r["python_syntax"], "latency_seconds": r["latency_seconds"], "output": r["output"]} for r in rows],
            indent=2,
        )
        dl1, dl2 = st.columns(2)
        dl1.download_button("Download results (CSV)", csv_buf.getvalue().encode("utf-8"), file_name="opensim_coder_eval.csv", mime="text/csv", use_container_width=True)
        dl2.download_button("Download results (JSON)", json_export.encode("utf-8"), file_name="opensim_coder_eval.json", mime="application/json", use_container_width=True)
        st.caption("Exact match is whitespace-normalized output equality, not semantic correctness. Latency excludes model loading and first-time downloads. XML pass rate requires every configured static XML check to pass.")
        for row in rows:
            with st.expander(f"{row['model']} · case {row['case']} · exact match {'yes' if row['exact_match'] else 'no'} · {row['latency_seconds']:.2f}s"):
                st.write("**Prompt**", cases[row["case"] - 1]["prompt"] if cases else "Prompt not retained")
                st.write("**Reference**")
                st.code(row["reference"], language=output_format(row["artifact_type"])[0])
                st.write("**Generated output**")
                st.code(row["output"], language=output_format(row["artifact_type"])[0])
                render_generated_validation(row["report"], None)


apply_theme()
page, model_mode, selected_adapter, use_4bit, adapter_available, app_settings = render_sidebar()
if page == "Dashboard":
    render_dashboard(app_settings, model_mode, selected_adapter, use_4bit)
elif page == "XML Generator":
    render_generator_page(
        "XML Generator",
        "Specify anatomical segments, joints, muscle paths, markers, and actuators for an OpenSim 4.6 model. Generated XML receives static checks; missing values are not invented.",
        "OpenSim 4.6 .osim model XML",
        selected_adapter,
        use_4bit,
        adapter_available,
        app_settings,
        "xml_generation",
    )
    with st.expander("Validate an existing XML file"):
        render_xml_validation()
elif page == "Python Generator":
    artifact_type = st.selectbox(
        "Script type",
        ["OpenSim 4.6 Python API script", "General Python code"],
    )
    render_generator_page(
        "Python Generator",
        "Generate OpenSim 4.6 Python API scripts for model configuration, inverse kinematics, and forward dynamics. Syntax is checked automatically; scripts are never executed here.",
        artifact_type,
        selected_adapter,
        use_4bit,
        adapter_available,
        app_settings,
        "python_generation",
    )
elif page == "Model Comparison":
    render_model_comparison(selected_adapter, adapter_available, use_4bit, app_settings)
elif page == "Evaluation":
    render_evaluation(selected_adapter, adapter_available, use_4bit, app_settings)
else:
    render_settings(app_settings)
