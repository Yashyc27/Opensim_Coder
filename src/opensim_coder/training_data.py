import json
from typing import Any

from .config import MAX_TRAINING_EXAMPLES, MAX_TRAINING_FILE_BYTES


def parse_training_jsonl(file_bytes: bytes) -> tuple[list[list[dict[str, str]]], list[str]]:
    """Parse instruction/output or chat-message JSONL into validated conversations."""
    if not file_bytes:
        raise ValueError("The JSONL file is empty.")
    if len(file_bytes) > MAX_TRAINING_FILE_BYTES:
        raise ValueError("Training file exceeds the 20 MB upload limit.")

    conversations: list[list[dict[str, str]]] = []
    errors: list[str] = []
    lines = file_bytes.decode("utf-8-sig").splitlines()
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record: Any = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {line_number}: invalid JSON ({exc.msg}).")
            continue
        if not isinstance(record, dict):
            errors.append(f"Line {line_number}: each JSONL record must be an object.")
            continue

        messages = record.get("messages")
        if messages is None and isinstance(record.get("instruction"), str) and isinstance(record.get("output"), str):
            user_content = record["instruction"].strip()
            extra = record.get("input", "")
            if isinstance(extra, str) and extra.strip():
                user_content = f"{user_content}\n\nContext:\n{extra.strip()}"
            messages = [
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": record["output"].strip()},
            ]

        if not isinstance(messages, list) or len(messages) < 2:
            errors.append(f"Line {line_number}: provide a messages array or instruction/output fields.")
            continue

        normalized: list[dict[str, str]] = []
        valid = True
        for message in messages:
            if not isinstance(message, dict):
                valid = False
                break
            role, content = message.get("role"), message.get("content")
            if role not in {"system", "user", "assistant"} or not isinstance(content, str) or not content.strip():
                valid = False
                break
            normalized.append({"role": role, "content": content.strip()})
        if not valid or normalized[-1]["role"] != "assistant" or not any(m["role"] == "user" for m in normalized):
            errors.append(f"Line {line_number}: messages need valid roles, a user turn, and a final assistant answer.")
            continue
        conversations.append(normalized)
        if len(conversations) > MAX_TRAINING_EXAMPLES:
            raise ValueError(f"Training file exceeds the {MAX_TRAINING_EXAMPLES} example limit.")

    if errors:
        raise ValueError("\n".join(errors[:20]))
    if len(conversations) < 2:
        raise ValueError("Provide at least 2 valid examples to start adapter training.")
    return conversations, ["Use synthetic or de-identified data. Uploaded examples are processed locally and are not sent to a hosted inference API."]
