import json
import statistics
from typing import Any

MAX_BENCHMARK_BYTES = 2 * 1024 * 1024
MAX_BENCHMARK_CASES = 20
ARTIFACT_TYPES = {
    "osim": "OpenSim 4.6 .osim model XML",
    "xml": "OpenSim 4.6 .osim model XML",
    "python": "OpenSim 4.6 Python API script",
    "general_python": "General Python code",
}


def parse_benchmark_jsonl(file_bytes: bytes) -> list[dict[str, str]]:
    if not file_bytes:
        raise ValueError("Benchmark file is empty.")
    if len(file_bytes) > MAX_BENCHMARK_BYTES:
        raise ValueError("Benchmark file exceeds the 2 MB limit.")
    cases: list[dict[str, str]] = []
    for line_number, line in enumerate(file_bytes.decode("utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row: Any = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {line_number}: invalid JSON ({exc.msg}).") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Line {line_number}: each benchmark record must be an object.")
        prompt = row.get("prompt")
        reference = row.get("reference", row.get("expected"))
        artifact_type = ARTIFACT_TYPES.get(str(row.get("artifact_type", "python")).lower())
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Line {line_number}: prompt must be a non-empty string.")
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError(f"Line {line_number}: reference (or expected) must be a non-empty string.")
        if artifact_type is None:
            raise ValueError(f"Line {line_number}: artifact_type must be osim, xml, python, or general_python.")
        cases.append({"prompt": prompt.strip(), "reference": reference.strip(), "artifact_type": artifact_type})
        if len(cases) > MAX_BENCHMARK_CASES:
            raise ValueError(f"Benchmark is limited to {MAX_BENCHMARK_CASES} cases per run.")
    if not cases:
        raise ValueError("No benchmark cases were found.")
    return cases


def normalized_exact_match(prediction: str, reference: str) -> bool:
    """Whitespace-normalized exact match; intentionally not semantic accuracy."""
    return " ".join(prediction.split()) == " ".join(reference.split())


def extract_validation_statuses(report: Any, artifact_type: str) -> tuple[str, str]:
    """Return (xml_status, python_syntax) summary statuses from a ValidationReport."""
    syntax_status = "N/A"
    xml_status = "N/A"
    if not report:
        return xml_status, syntax_status
    for check in report.checks:
        if check.name == "Python syntax":
            syntax_status = check.status
        if check.name in {"XML syntax", "OpenSim structure", "Muscle parameters", "Degree/radian review"}:
            if check.name == "XML syntax" and check.status == "FAIL":
                xml_status = "FAIL"
            elif xml_status != "FAIL" and check.status == "FAIL":
                xml_status = "FAIL"
            elif xml_status == "N/A" and check.status in {"PASS", "WARN"}:
                xml_status = check.status
    if artifact_type == "OpenSim 4.6 .osim model XML":
        xml_status = report.status
    return xml_status, syntax_status


def summarize_evaluation_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate evaluation run metrics per model for tables, charts, and API responses."""
    summaries: list[dict[str, Any]] = []
    for target in dict.fromkeys(row["model"] for row in rows):
        subset = [row for row in rows if row["model"] == target]
        xml_rows = [row for row in subset if row["artifact_type"] == "OpenSim 4.6 .osim model XML"]
        py_rows = [row for row in subset if row["artifact_type"] != "OpenSim 4.6 .osim model XML"]
        summaries.append({
            "model": target,
            "cases": len(subset),
            "exact_match_pct": round(100 * sum(bool(r["exact_match"]) for r in subset) / len(subset), 1),
            "xml_pass_pct": round(100 * sum(r["xml_validation"] == "PASS" for r in xml_rows) / len(xml_rows), 1) if xml_rows else None,
            "xml_cases": len(xml_rows),
            "python_syntax_pct": round(100 * sum(r["python_syntax"] == "PASS" for r in py_rows) / len(py_rows), 1) if py_rows else None,
            "python_cases": len(py_rows),
            "mean_latency_s": round(statistics.mean(r["latency_seconds"] for r in subset), 2),
        })
    return summaries
