<div align="center">

<img src="web/public/favicon.svg" width="56" height="56" alt="OpenSim-Coder icon" />

# OpenSim-Coder

**Domain-tuned `Qwen2.5-Coder-3B` workbench for OpenSim 4.6 `.osim` XML & Python synthesis with 4-bit QLoRA, hardened static guardrails, FastAPI, and React.**

[![CI](https://github.com/Yashyc27/Opensim_Coder/actions/workflows/ci.yml/badge.svg)](https://github.com/Yashyc27/Opensim_Coder/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![React 19](https://img.shields.io/badge/React-19-20232A?logo=react&logoColor=61DAFB)
![TypeScript](https://img.shields.io/badge/TypeScript-5.8-3178C6?logo=typescript&logoColor=white)
[![Model](https://img.shields.io/badge/Model-Qwen2.5--Coder--3B-6D28D9?logo=huggingface&logoColor=white)](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct)

[Benchmark Results](#benchmark-results) · [Architecture](#architecture) · [Workbench Pages](#workbench-pages) · [Quickstart](#quickstart) · [API & Structure](#api-overview) · [Validation Scope](#validation-scope-safety--licensing)

</div>

<p align="center">
  <img src="docs/dashboard.png" width="880" alt="OpenSim-Coder Workbench Dashboard showing top navigation, hardware diagnostics, and session status" />
</p>

> Uses real Hugging Face inference (`transformers` + `peft` + `bitsandbytes`). No mocked LLM generations, paid external APIs, or automatic execution of generated Python scripts.

---

## Benchmark Results

Evaluated blindly on **Google Colab Free Tier (`15 GB` T4 GPU)** across **`5` unseen OpenSim 4.6 tasks** (`2` `.osim` XML models, `2` OpenSim Python API scripts, `1` biomechanics math helper; zero overlap with the `50` training examples) using [OpenSim_Coder_Colab.ipynb](OpenSim_Coder_Colab.ipynb) with merged `float16` weights:

| Highlight | Base Model (`Qwen2.5-Coder-3B`) | Fine-Tuned (`50`-ex QLoRA, `fp16`) | Delta |
|---|---:|---:|---:|
| **Exact-Match Accuracy** | `0.0%` | **`100.0%`** | **`+100.0 pts`** |
| **First-Try Static Pass** | `40.0%` | **`100.0%`** | **`+60.0 pts`** |
| **Mean Inference Latency** | `12.05 s` | **`6.38 s`** | **`-47.1%`** |

| Model Configuration | Cases | Exact-Match | First-Try Pass | XML Pass | Python Syntax | Repairs Used | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Base Model** (`Qwen2.5-Coder-3B`) | 5 | 0.0% | 40.0% | 0.0% | 100.0% | 2 | 12.05 s |
| **Fine-Tuned Model** (`50`-ex QLoRA, merged `fp16`) | 5 | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0** | **6.38 s** |

<details>
<summary><strong>What changed after fine-tuning: XML schema recovery &amp; API precision</strong></summary>

- **OpenSim 4.6 `.osim` Serialization:** Zero-shot Base outputs used invalid attribute-heavy XML (`<Body Name="..." Mass="..." MassCenter="-0.2 0 0"/>`) missing `<objects>` wrappers and `<socket_parent_frame>` sockets. Fine-tuning recovered exact `<OpenSimDocument Version="40600">` component trees on the first try.
- **Hallucinated API Elimination:** Stopped non-existent OpenSim 4.6 calls (`osim.Motion`, `osim.Trajectory`, `.setPathPoints()`), passing static AST + API checks with `0` repair retries.
- **Latency Reduction:** Folding LoRA weights with `merge_and_unload()` cut mean generation latency per case from `12.05 s` to `6.38 s`.

</details>

---

## Architecture

```mermaid
flowchart LR
    UI["React 19 + TypeScript + GSAP SPA<br/>(web/ or Vite Dev Server)"] -->|"/api/* JSON & Multipart"| API["FastAPI Server<br/>(opensim_coder.api)"]
    API --> P["Domain Prompt Builder<br/>(SI units, radians, OpenSim 4.6 rules)"]
    P --> M["Qwen2.5-Coder-3B-Instruct<br/>(Base or QLoRA Adapter)"]
    M --> E["extract_code_block()<br/>(Strip Markdown fences & preamble)"]
    E --> V["Static Guardrails<br/>(Hardened lxml XML + Python ast + API check)"]
    V -->|"FAIL / XML WARN (up to 1 retry)"| R["Diagnostic Repair Prompt"]
    R --> M
    V -->|"PASS / Final Report"| UI
```

---

## Workbench Pages

OpenSim-Coder is organized into six client-routed workspace pages sharing a persistent top bar to switch between `Base Model` and discovered `Fine-Tuned` LoRA adapters and monitor runtime hardware/backend status:

### 1. Dashboard (`/`)

Entry workspace displaying active model selection (`Base Model` or selected LoRA adapter), local hardware diagnostics (`CPU` or CUDA GPU detection), discovered adapter count, and `Model Session Cache` controls (including manual weight unload via `/api/model/unload`). Also includes a scrollable `Workspaces` quick-launch strip and the reference Colab Free Tier T4 benchmark charts.

<p align="center">
  <img src="docs/dashboard.png" width="860" alt="Dashboard page showing Workbench hero, hardware diagnostics strip, and workspace quick links" />
</p>

### 2. XML Studio (`/xml`)

Synthesizes `OpenSim 4.6 .osim model XML` from biomechanics preset templates or custom natural-language specifications (plus optional snippet/trace context) with single-retry auto-repair (`generate_with_repair()`). Outputs receive deterministic static validation across `XML syntax`, `OpenSim structure`, `Biomechanics components`, `Muscle parameters` (`GeometryPath >= 2` path points), and `Degree/radian review`, alongside a collapsible standalone `.osim` / `.xml` + optional `.xsd` file inspector.

<p align="center">
  <img src="docs/xml-studio.png" width="860" alt="XML Studio page with biomechanics preset selector, task input, and validation panel" />
</p>

### 3. Python Studio (`/python`)

Generates either `OpenSim 4.6 Python API script` code (inverse kinematics, forward dynamics, analysis) or `General Python code` from presets or custom prompts without ever executing untrusted output. Runs static `ast.parse` verification, detects non-existent OpenSim API calls (`_INVALID_OPENSIM_CALLS`, such as `osim.Motion()`, `osim.Trajectory()`, and `.setPathPoints()`), surfaces radian conversion notes, and supports single-retry diagnostic repair.

<p align="center">
  <img src="docs/python-studio.png" width="860" alt="Python Studio page with target script type selector, prompt inputs, and AST verification status" />
</p>

### 4. Comparison (`/compare`)

Evaluates one shared prompt, optional context, artifact type, and optional repair pass sequentially on both Base `Qwen2.5-Coder-3B` and a selected LoRA adapter side by side. When an optional reference output is supplied, computes whitespace-normalized `EXACT MATCH` / `MISMATCH` badges alongside latency deltas (`Fine-Tuned minus Base`, load excluded) and full validation breakdowns for both runs.

<p align="center">
  <img src="docs/comparison.png" width="860" alt="Model Comparison page for side-by-side Base vs. Fine-Tuned inference and latency comparison" />
</p>

### 5. Evaluation Bench (`/evaluation`)

Runs reproducible inference across either the bundled 5-case OpenSim 4.6 held-out benchmark (`opensim_benchmark_5.jsonl`, zero training overlap) or uploaded custom `.jsonl` suites with a collapsible case preview. Produces aggregated summary tables, validation and latency bar charts, expandable per-case reference vs. generated code diffs, and `CSV` / `JSON` exports.

<p align="center">
  <img src="docs/evaluation.png" width="860" alt="Evaluation Bench page with bundled benchmark toggle, custom JSONL uploader, and benchmark runner" />
</p>

### 6. Settings & QLoRA (`/settings`)

Configures and persists Hugging Face cache paths, LoRA adapter search directories, generation parameters (`max_new_tokens` 32 to 2048, `temperature` 0.00 to 1.00), and 4-bit NF4 loading preferences. Also provides safe Colab LoRA `.zip` archive import into `models/adapters/` (with Zip-Slip path-traversal and `250 MB` uncompressed size limits), training `.jsonl` dataset validation, and local 4-bit QLoRA training controls on CUDA hardware.

<p align="center">
  <img src="docs/settings.png" width="860" alt="Settings & QLoRA page for decoding preferences, Colab adapter import, and local fine-tuning" />
</p>

### Built-In Security & Guardrails

- **Hardened XML Parsing (`lxml`):** Disables external entities (`resolve_entities=False`), DTD loading (`load_dtd=False`), network fetches (`no_network=True`), and huge trees (`huge_tree=False`).
- **Safe Adapter & Upload Boundaries:** `import_adapter_zip()` rejects path traversal (`Zip-Slip`) and enforces a `250 MB` uncompressed ceiling; `resolve_authorized_adapter()` restricts loaded weights strictly to configured adapter directories.
- **No Code Execution:** Generated scripts and `.osim` files are checked statically without importing or executing untrusted LLM output.

---

## Quickstart

### 1. Local Setup & Verification

Requires **Python 3.10+** and **Node.js 20+** (tested with Python `3.14` and Node `26`):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Run all offline unit and FastAPI security tests (`15` tests, no GPU or network required):

```powershell
python -m unittest discover -s tests -v
```

### 2. Run the Full-Stack App

**Single-Server Production Mode** (`http://127.0.0.1:8000` UI + `/api/docs` Swagger):

```powershell
cd web
npm install
npm run build
cd ..
$env:PYTHONPATH="src"
uvicorn opensim_coder.api:app --host 127.0.0.1 --port 8000
```

**Development Mode** (`http://127.0.0.1:5173` Vite HMR proxying `/api/*` to FastAPI):

```powershell
# Terminal 1 — FastAPI API
$env:PYTHONPATH="src"
uvicorn opensim_coder.api:app --reload --port 8000

# Terminal 2 — React Dev Server
cd web
npm run dev
```

### 3. Train on Google Colab Free Tier (`T4 GPU`)

1. Open [OpenSim_Coder_Colab.ipynb](OpenSim_Coder_Colab.ipynb) in Google Colab and switch to **Runtime → Change runtime type → T4 GPU**.
2. Run all cells to fine-tune a 4-bit QLoRA adapter on the `50` curated examples (`MAX_SEQ_LENGTH = 1024`, `r=8`, `alpha=16`), run merged `fp16` benchmarking, and inspect comparative charts.
3. Enable `DOWNLOAD_ADAPTER_ZIP = True` to export the adapter `.zip`, then import it locally via **Settings → Import Colab LoRA Adapter (.zip)**.

---

## API Overview

<details>
<summary><strong>FastAPI Endpoints (<code>src/opensim_coder/api.py</code>)</strong></summary>

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Service health check and built React bundle status |
| `GET` | `/api/overview` | Accelerator info, settings, discovered adapters, presets & benchmark data |
| `POST` | `/api/model/unload` | Release cached Hugging Face weights from RAM/VRAM |
| `POST` | `/api/generate` | Generate `.osim` XML or Python with optional static-feedback auto-repair |
| `POST` | `/api/xml/validate` | Hardened `lxml` well-formedness, optional XSD, and OpenSim 4.6 checks |
| `POST` | `/api/compare` | Side-by-side inference comparing Base Model vs. selected LoRA adapter |
| `GET` | `/api/examples/benchmark` | Load bundled 5-case disjoint held-out benchmark (`opensim_benchmark_5.jsonl`) |
| `POST` | `/api/evaluate/parse` | Validate uploaded custom benchmark `.jsonl` files |
| `POST` | `/api/evaluate` | Run full benchmark evaluation and return aggregated summary rows |
| `GET` | `/api/examples/training` | Summarize bundled 50-example starter training corpus |
| `POST` | `/api/training/validate` | Validate uploaded `.jsonl` training conversations before QLoRA |
| `POST` | `/api/training/run` | Launch local 4-bit QLoRA adapter training (requires CUDA + `bitsandbytes`) |
| `GET` / `PUT` | `/api/settings` | Read or persist cache paths, search directories, and decoding settings |
| `POST` | `/api/adapters/import` | Safely extract Colab-exported `.zip` PEFT LoRA weights |

</details>

<details>
<summary><strong>Project Layout</strong></summary>

```text
.github/workflows/ci.yml              Automated Python unit/API CI & React production build check
data/
  examples/
    opensim_train_50.jsonl            50 curated OpenSim 4.6 training examples
    opensim_benchmark_5.jsonl         5 held-out benchmark tasks (zero train overlap)
  uploads/                            Local upload scratch directory (gitignored)
docs/
  dashboard.png                       Dashboard page screenshot
  xml-studio.png                      XML Studio page screenshot
  python-studio.png                   Python Studio page screenshot
  comparison.png                      Model Comparison page screenshot
  evaluation.png                      Evaluation Bench page screenshot
  settings.png                        Settings & QLoRA page screenshot
src/opensim_coder/
  api.py                              FastAPI REST API & production SPA server
  config.py                           Paths, model ID, and upload/sequence limits
  evaluation.py                       Benchmark JSONL parser, summarizer & exact match
  finetuning.py                       4-bit QLoRA training pipeline (transformers v4/v5)
  hardware.py                         CUDA, VRAM, and bitsandbytes inspection
  model.py                            HF loading, prompts, LoRA merging & repair loop
  settings.py                         Persistent settings, adapter discovery & zip importer
  training_data.py                    Instruction/chat JSONL parser & validator
  validation.py                       OpenSim 4.6 XML/muscle/unit & Python AST/API checks
  xml_validation.py                   Hardened lxml & optional XSD validator
tests/
  test_api.py                         FastAPI integration & security boundary tests
  test_opensim_coder.py               Core validation, dataset & QLoRA unit tests
web/                                  React 19 + TypeScript + Vite + GSAP frontend
OpenSim_Coder_Colab.ipynb             Google Colab Free Tier T4 fine-tuning & eval notebook
OpenSim_Coder_Expt8_Presentation.pptx Experiment 8 bright-theme presentation deck
pyproject.toml                        PEP 621 package metadata
requirements.txt                      Python runtime dependencies
```

</details>

---

## Validation Scope, Safety & Licensing

> [!IMPORTANT]
> Passing `lxml` and `ast.parse` static checks confirms structural well-formedness, OpenSim 4.6 XML conventions/units, and valid Python syntax; it does **not** guarantee that a generated model runs error-free inside the C++/Python OpenSim simulation engine.

- **Data Governance:** Use only synthetic or authorized de-identified biomechanics data when fine-tuning adapters locally or in Colab.
- **Model License:** Powered by [Qwen/Qwen2.5-Coder-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct). Review its license terms prior to redistribution or commercial deployment.
