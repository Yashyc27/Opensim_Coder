import json
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from .config import ADAPTER_DIR, MODEL_CACHE, MODEL_ID
from .hardware import inspect_hardware


def _extract_token_ids(encoded: Any) -> list[int]:
    """Normalize transformers v4 (list[int]) and v5 (BatchEncoding) outputs."""
    if hasattr(encoded, "get") and "input_ids" in encoded:
        encoded = encoded["input_ids"]
    elif hasattr(encoded, "input_ids"):
        encoded = encoded.input_ids
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    return [int(token) for token in encoded]


class CausalConversationDataset(torch.utils.data.Dataset):
    def __init__(self, conversations: list[list[dict[str, str]]], tokenizer: Any, max_length: int):
        self.examples: list[dict[str, list[int]]] = []
        for messages in conversations:
            prompt_messages = messages[:-1]
            prompt_ids = _extract_token_ids(
                tokenizer.apply_chat_template(
                    prompt_messages,
                    tokenize=True,
                    add_generation_prompt=True,
                )
            )
            full_ids = _extract_token_ids(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=False,
                )
            )
            full_ids = full_ids[:max_length]
            prompt_length = min(len(prompt_ids), len(full_ids))
            if len(full_ids) <= prompt_length:
                continue
            labels = [-100] * prompt_length + full_ids[prompt_length:]
            self.examples.append({"input_ids": full_ids, "labels": labels})
        if not self.examples:
            raise ValueError("No assistant answer tokens remain after applying the sequence-length limit.")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.examples[index]


class CausalPaddingCollator:
    def __init__(self, tokenizer: Any):
        self.pad_token_id = tokenizer.pad_token_id
        if self.pad_token_id is None:
            self.pad_token_id = tokenizer.eos_token_id
        if self.pad_token_id is None:
            raise ValueError("Tokenizer needs a pad or EOS token for batching.")

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_length = max(len(item["input_ids"]) for item in features)
        input_ids = torch.full((len(features), max_length), self.pad_token_id, dtype=torch.long)
        labels = torch.full((len(features), max_length), -100, dtype=torch.long)
        attention_mask = torch.zeros((len(features), max_length), dtype=torch.long)
        for row, item in enumerate(features):
            length = len(item["input_ids"])
            input_ids[row, :length] = torch.tensor(item["input_ids"], dtype=torch.long)
            labels[row, :length] = torch.tensor(item["labels"], dtype=torch.long)
            attention_mask[row, :length] = 1
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


def train_qlora_adapter(
    conversations: list[list[dict[str, str]]],
    epochs: int = 1,
    learning_rate: float = 2e-4,
    max_length: int = 1024,
    model_cache_dir: str | Path | None = None,
) -> tuple[Path, dict[str, float | int]]:
    """Fine-tune a Qwen adapter with 4-bit QLoRA on a CUDA GPU."""
    hardware = inspect_hardware()
    if not hardware.cuda_available:
        raise RuntimeError("QLoRA training needs a CUDA GPU with bitsandbytes. CPU-only adapter training is disabled.")
    if not hardware.qlora_available:
        raise RuntimeError("bitsandbytes is unavailable or failed to load. Install the required GPU-compatible build.")
    if not 1 <= epochs <= 5:
        raise ValueError("Choose between 1 and 5 training epochs.")
    if not 256 <= max_length <= 2048:
        raise ValueError("Sequence length must be between 256 and 2048 tokens.")

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    run_name = datetime.now().strftime("qwen-coder-qlora-%Y%m%d-%H%M%S")
    run_dir = ADAPTER_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    cache_dir = Path(model_cache_dir or MODEL_CACHE).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)

    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=str(cache_dir), use_fast=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            cache_dir=str(cache_dir),
            quantization_config=quantization,
            torch_dtype=compute_dtype,
            device_map={"": torch.cuda.current_device()},
            low_cpu_mem_usage=True,
        )
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        adapter_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        )
        model = get_peft_model(model, adapter_config)

        dataset = CausalConversationDataset(conversations, tokenizer, max_length)
        training_args = TrainingArguments(
            output_dir=str(run_dir / "checkpoints"),
            num_train_epochs=epochs,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            learning_rate=learning_rate,
            logging_steps=1,
            save_strategy="epoch",
            save_total_limit=1,
            optim="paged_adamw_8bit",
            fp16=compute_dtype == torch.float16,
            bf16=compute_dtype == torch.bfloat16,
            gradient_checkpointing=True,
            report_to="none",
            remove_unused_columns=False,
            dataloader_pin_memory=True,
        )
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            data_collator=CausalPaddingCollator(tokenizer),
            processing_class=tokenizer,
        )
        result = trainer.train()
        model.config.use_cache = True
        model.save_pretrained(run_dir)
        tokenizer.save_pretrained(run_dir)
        metrics = {key: value for key, value in result.metrics.items() if isinstance(value, (float, int))}
        metrics["examples_used"] = len(dataset)
        with (run_dir / "training_metrics.json").open("w", encoding="utf-8") as file:
            json.dump(metrics, file, indent=2)
        del trainer, model
        torch.cuda.empty_cache()
        return run_dir, metrics
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        raise RuntimeError(
            "CUDA ran out of memory during QLoRA. Reduce sequence length, close other GPU workloads, or use a larger GPU."
        ) from exc
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            torch.cuda.empty_cache()
            raise RuntimeError("QLoRA training ran out of memory. Reduce sequence length or use a larger GPU.") from exc
        raise
