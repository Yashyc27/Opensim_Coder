# OpenSim-Coder

**OpenSim-Coder** is a full-stack domain-specific coding workbench for **OpenSim 4.6** biomechanics powered by a **FastAPI REST backend**, a **React + TypeScript frontend**, **`Qwen/Qwen2.5-Coder-3B-Instruct`**, **4-bit QLoRA fine-tuning**, and **hardened `lxml` / `ast` static validation**.

It uses real Hugging Face inference (`transformers` + `peft` + `bitsandbytes`). There are no mocked generations, paid APIs, or automatic code execution.

---

## Measured Colab Free Tier Benchmark (`T4 GPU`, `5` Held-Out Tasks)

Evaluated blindly across `5` unseen tasks (`2` `.osim` XML models, `2` OpenSim Python API scripts, `1` biomechanics math function; zero overlap with the `50` training examples) in `float16` on Google Colab Free Tier (`15 GB` T4 GPU) using [OpenSim_Coder_Colab.ipynb](OpenSim_Coder_Colab.ipynb):

| Model | Cases | Exact-Match (%) | First-Try Pass (%) | XML Pass (%) | Python Syntax (%) | Repairs Used | Mean Latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Base Model** (`Qwen2.5-Coder-3B`) | 5 | 0.0% | 40.0% | 0.0% | 100.0% | 2 | 12.05 s |
| **Fine-Tuned Model** (`50`-ex QLoRA, merged `fp16`) | 5 | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0** | **6.38 s** |

- **XML Schema Recovery:** Base Model emitted invalid attribute-style XML (`<Body Name="..." Mass="..." MassCenter="-0.2 0 0"/>`) without `<objects>` or `<socket_parent_frame>`, whereas the Fine-Tuned Model emitted valid OpenSim 4.6 `<OpenSimDocument Version="40600">` XML with exact parameters.
- **API & Latency Gains:** Fine-tuning eliminated hallucinated calls (`osim.Motion`, `setPathPoints()`), raised first-try static pass rate by **`+60.0` percentage points**, and reduced mean inference latency by **`47.1%`** (`12.05s → 6.38s`) after folding LoRA weights via `merge_and_unload()`.

---

## System Architecture

```mermaid
flowchart LR
    UI["React + TypeScript SPA<br/>(web/ or Vite Dev Server)"] -->|"/api/* JSON & Multipart"| API["FastAPI Server<br/>(opensim_coder.api)"]
    API --> P["Domain Prompt Builder<br/>(SI units, radians, OpenSim 4.6 rules)"]
    P --> M["Qwen2.5-Coder-3B-Instruct<br/>(Base or QLoRA Adapter)"]
    M --> E["extract_code_block()<br/>(Strip Markdown fences & preamble)"]
    E --> V["Static Guardrails<br/>(Hardened lxml XML + Python ast + API check)"]
    V -->|"FAIL / XML WARN (up to 1 retry)"| R["Diagnostic Repair Prompt"]
    R --> M
    V -->|"PASS / Final Report"| UI
```

---

## Key Features

- **Production Full-Stack Website (`web/` + `src/opensim_coder/api.py`):**
  - **Dashboard:** Runtime accelerator status, active model/adapter cache management, workspace navigation, and verified Colab Free Tier T4 benchmark charts.
  - **XML Studio:** Generate OpenSim 4.6 `.osim` XML, auto-repair once on static warnings/errors, or inspect existing XML/XSD files with hardened `lxml` (`resolve_entities=False`, `no_network=True`).
  - **Python Studio:** Generate OpenSim 4.6 Python API or biomechanics scripts verified statically with `ast.parse` and hallucinated-API call checks without code execution.
  - **Model Comparison & Evaluation Bench:** Compare Base vs. Fine-Tuned models side by side, run the bundled 5-case held-out benchmark (`data/examples/opensim_benchmark_5.jsonl`) or custom JSONL, inspect interactive charts, and export CSV/JSON reports.
  - **Settings & QLoRA Adapters:** Persist decoding/cache preferences, safely import Colab LoRA `.zip` archives (`import_adapter_zip()` with Zip-Slip & 250 MB guards), or run local 4-bit QLoRA fine-tuning on CUDA.
- **Legacy Streamlit Fallback (`frontend/app.py`):** Still supported using the same shared `opensim_coder` core package.
- **Google Colab Free Tier Pipeline (`OpenSim_Coder_Colab.ipynb`):**
  - End-to-end 16-cell notebook for Free Tier T4 GPUs: dependency install, `50`-example QLoRA training (`MAX_SEQ_LENGTH = 1024`, `r=8`, `alpha=16`), merged `float16` evaluation, comparison charts, and `.zip` adapter export.

---

## Project Layout

```text
.github/workflows/ci.yml              Automated unittest CI on Python 3.11 & 3.12
data/
  examples/
    opensim_train_50.jsonl            50 curated OpenSim 4.6 training examples
    opensim_benchmark_5.jsonl         5 held-out benchmark tasks (zero train overlap)
  uploads/                            Local upload scratch directory (gitignored)
frontend/
  app.py                              Optional Streamlit fallback UI
src/opensim_coder/
  api.py                              FastAPI REST backend & production SPA server
  config.py                           Paths, model ID, and byte/example limits
  evaluation.py                       Benchmark parser, summarizer & normalized exact match
  finetuning.py                       4-bit QLoRA training pipeline (transformers v4/v5)
  hardware.py                         CUDA, VRAM, and bitsandbytes detection
  model.py                            HF loading, prompts, LoRA merging & repair loop
  settings.py                         Persistent settings, adapter discovery & zip importer
  training_data.py                    Instruction/chat JSONL parser & validator
  validation.py                       OpenSim 4.6 XML/muscle/unit & Python AST/API checks
  xml_validation.py                   Hardened lxml & optional XSD validator
tests/
  test_api.py                         FastAPI integration & security tests
  test_opensim_coder.py               Core validation, dataset & QLoRA unit tests
web/                                  React + TypeScript + Vite production frontend
OpenSim_Coder_Colab.ipynb             Google Colab Free Tier notebook
OpenSim_Coder_Expt8_Presentation.pptx Experiment 8 bright-theme presentation deck
pyproject.toml                        PEP 621 package configuration
requirements.txt                      Runtime dependencies
```

---

## Quickstart

### 1. Local Installation & Tests

Use Python 3.10 or newer:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Run the automated test suite (runs without GPU or internet access):

```powershell
python -m unittest discover -s tests -v
```

Build and run the **React + FastAPI production website** (single server on `http://127.0.0.1:8000`):

```powershell
cd web
npm install
npm run build
cd ..
$env:PYTHONPATH="src"
uvicorn opensim_coder.api:app --host 127.0.0.1 --port 8000
```

Or run in **development mode** with Vite hot-reload (`http://127.0.0.1:5173` proxying `/api/*` to FastAPI):

```powershell
# Terminal 1: FastAPI API
$env:PYTHONPATH="src"
uvicorn opensim_coder.api:app --reload --port 8000

# Terminal 2: React Dev Server
cd web
npm run dev
```

*(Optional Streamlit fallback: `streamlit run frontend/app.py`)*

### 2. Training in Google Colab Free Tier (`T4 GPU`)

1. Open `OpenSim_Coder_Colab.ipynb` in Google Colab and select **Runtime → Change runtime type → T4 GPU**.
2. Run all cells to train a 4-bit QLoRA adapter on the `50` curated examples (or upload your own `.jsonl`) and run the merged `float16` evaluation.
3. Set `DOWNLOAD_ADAPTER_ZIP = True` to download the adapter `.zip`, then import it into your local app via **Settings → Import LoRA adapter (.zip from Colab)**.

---

## Validation Scope, Safety & Licensing

- **Static checks != runtime verification:** Passing `lxml` and `ast.parse` checks confirms well-formedness, OpenSim 4.6 structure/units, and Python syntax; it does not prove a model simulates cleanly in the OpenSim 4.6 C++/Python runtime. Generated scripts are never executed automatically by this application.
- **Data governance:** Use only synthetic or authorized de-identified biomechanics data.
- **Model license:** Base model is [Qwen/Qwen2.5-Coder-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct). Review its license before redistribution or commercial use.
