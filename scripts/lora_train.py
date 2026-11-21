"""Qwen3 8B bf16 LoRA trial trainer (Unsloth / TRL).

Hard rules (代码评审):
- Read training JSONL only from data/train/ (any other path, closed-book
  file, or holdout file aborts).
- Run ``holdout.py check`` first; a failure aborts.
- Wall-clock cost guard at ¥6.8/h from --start-time / LORA_INSTANCE_START.
  Save the adapter and power off (shutdown -h now, or LORA_POWEROFF_CMD)
  before the ¥60 cap, with a safety margin. Also a hard max-steps / max-hours.

On AutoDL: /root/miniconda3/bin/python3, torch 2.8.0+cu128, data at
/root/autodl-tmp. Prefer the official unsloth/unsloth image.

This file does not import torch or unsloth at module level, so guards can
be unit-tested without a GPU. The train() body is only reached when the
guards pass.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lora_guards import (  # noqa: E402
    DEFAULT_MAX_HOURS,
    DEFAULT_MAX_STEPS,
    HARD_CAP_CNY,
    RATE_CNY_PER_HOUR,
    ROOT,
    SAFETY_MARGIN_CNY,
    START_ENV,
    CostGuard,
    TrainDataError,
    HoldoutCheckError,
    assert_train_path,
    halt_training,
    list_train_files,
    parse_start_time,
    require_holdout_clean,
)

BASE_MODEL = "Qwen/Qwen3-8B"
MAX_SEQ = 2048
LORA_R = 16
LORA_ALPHA = 16
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
DEFAULT_EPOCHS = 2
DEFAULT_OUT = "data/train_runs/lora_qwen3_8b"
SYSTEM_PROMPT = (
    "You are a careful amateur-radio tutor. Answer the question, then explain "
    "briefly. Do not invent regulation numbers or values."
)


def load_train_records(paths: list[Path]) -> list[dict]:
    rows = []
    for path in paths:
        assert_train_path(path)
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise TrainDataError("training JSONL files are empty")
    return rows


def record_to_messages(rec: dict) -> list[dict]:
    question = (rec.get("question") or rec.get("stem") or "").strip()
    answer = (rec.get("answer") or "").strip()
    expl = (rec.get("explanation") or "").strip()
    assistant = answer if not expl else f"{answer}\n\n{expl}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
        {"role": "assistant", "content": assistant},
    ]


def prepare(root: Path, start_time: str | None, args) -> tuple[list[dict], CostGuard, list[Path]]:
    """Run every pre-train guard. Call this from tests with a fake start time."""
    require_holdout_clean(root)
    files = list_train_files(root)
    records = load_train_records(files)
    start = parse_start_time(start_time or os.environ.get(START_ENV))
    guard = CostGuard(
        start,
        rate_cny_per_hour=args.rate if hasattr(args, "rate") else RATE_CNY_PER_HOUR,
        cap_cny=args.cap_cny if hasattr(args, "cap_cny") else HARD_CAP_CNY,
        margin_cny=args.margin_cny if hasattr(args, "margin_cny") else SAFETY_MARGIN_CNY,
        max_hours=args.max_hours if hasattr(args, "max_hours") else DEFAULT_MAX_HOURS,
        max_steps=args.max_steps if hasattr(args, "max_steps") else DEFAULT_MAX_STEPS,
        poweroff_cmd=getattr(args, "poweroff_cmd", None),
        poweroff=not getattr(args, "no_poweroff", False),
    )
    if guard.should_stop(step=0):
        raise SystemExit(f"refusing to start: {guard.stopped_reason}")
    return records, guard, files


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Qwen3 8B bf16 LoRA trial (data/train only)")
    p.add_argument("--start-time", default=os.environ.get(START_ENV, ""),
                   help="instance start (ISO-8601 or epoch); billing clock")
    p.add_argument("--out", default=os.environ.get("LORA_OUT", DEFAULT_OUT))
    p.add_argument("--epochs", type=float, default=DEFAULT_EPOCHS)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rate", type=float, default=RATE_CNY_PER_HOUR)
    p.add_argument("--cap-cny", type=float, default=HARD_CAP_CNY)
    p.add_argument("--margin-cny", type=float, default=SAFETY_MARGIN_CNY)
    p.add_argument("--max-hours", type=float, default=DEFAULT_MAX_HOURS)
    p.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    p.add_argument("--poweroff-cmd", default=None, help="override shutdown command (AutoDL may differ)")
    p.add_argument("--no-poweroff", action="store_true", help="save and stop but do not run shutdown")
    p.add_argument("--dry-run", action="store_true", help="run guards only, do not load the model")
    return p.parse_args(argv)


def train(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    records, guard, files = prepare(ROOT, args.start_time or None, args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "n_records": len(records), "files": [str(f) for f in files],
        "base_model": BASE_MODEL, "lora_r": LORA_R, "lora_alpha": LORA_ALPHA,
        "max_seq": MAX_SEQ, "epochs": args.epochs, "packing": True,
        "start": guard.start.isoformat(), "rate": guard.rate, "cap_cny": guard.cap,
    }
    (out / "run_config.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.dry_run:
        print(json.dumps({"dry_run": True, "n_records": len(records), "out": str(out)}, ensure_ascii=False))
        return 0

    # Heavy imports only after the guards have passed.
    # Expected environment: unsloth/unsloth image, or AutoDL torch 2.8.0+cu128.
    from unsloth import FastLanguageModel  # type: ignore
    from trl import SFTConfig, SFTTrainer  # type: ignore

    model, tokenizer = FastLanguageModel.from_pretrained(
        BASE_MODEL, max_seq_length=MAX_SEQ, dtype=None, load_in_4bit=False,
    )
    model = FastLanguageModel.get_peft_model(
        model, r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0,
        target_modules=list(TARGET_MODULES), bias="none",
        use_gradient_checkpointing="unsloth",
    )

    texts = []
    for rec in records:
        messages = record_to_messages(rec)
        texts.append(tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, enable_thinking=False,
        ))

    saved = {"done": False}

    def save_adapter() -> None:
        if saved["done"]:
            return
        model.save_pretrained(str(out / "adapter"))
        tokenizer.save_pretrained(str(out / "adapter"))
        saved["done"] = True

    class GuardCallback:
        def on_step_end(self, args_, state, control, **kwargs):
            if halt_training(guard, save_adapter, step=int(state.global_step)):
                control.should_training_stop = True
            return control

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=texts,
        args=SFTConfig(
            output_dir=str(out / "trainer"),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=8,
            gradient_accumulation_steps=2,
            learning_rate=args.lr,
            logging_steps=5,
            save_steps=50,
            bf16=True,
            max_seq_length=MAX_SEQ,
            packing=True,
            seed=20261120,
            max_steps=args.max_steps,
        ),
        callbacks=[GuardCallback()],
    )
    try:
        trainer.train()
    finally:
        save_adapter()
        # If we halted for budget, power-off already ran inside halt_training.
        if guard.stopped_reason and not guard.poweroff_ran:
            guard.power_off()
    print(json.dumps({"saved": str(out / "adapter"), "stopped": guard.stopped_reason}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(train())
