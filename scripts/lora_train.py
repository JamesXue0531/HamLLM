"""Qwen3 8B bf16 LoRA trial trainer (Unsloth on GPU; plain PEFT for the CPU smoke test).

Hard rules (代码评审):
- Read training JSONL only from data/train/ (any other path, closed-book
  file, or holdout file aborts).
- Run ``holdout.py check`` first; a failure aborts.
- Records are rendered with the shared format in ``lora_format.py``
  (lettered choices, ``Answer: X`` first) — the same one eval uses.
- Schedule = ``num_train_epochs``; ``SFTConfig.max_steps`` stays -1. A hard
  step cap of 2 × the expected steps (computed from the real dataset: rows,
  or packed rows with --packing) is enforced by the guard callback only, and
  training refuses to start if the trainer plans more steps than that cap
  (round 10 #1).
- Packing is off by default: without flash-attention, TRL packing lets
  examples attend to each other (TRL warns about cross-contamination).
- Wall-clock cost guard at ¥6.8/h from a timezone-aware --start-time; the
  cap can never exceed ¥60. Save and power off before the cap.
- The whole run (model download/load, trainer init, training) is inside
  try/finally: the adapter is saved if a model exists, and the machine is
  powered off on exit when --poweroff-on-exit is yes (auto = yes on AutoDL).
  For a session that also runs eval, use scripts/lora_pipeline.py, which
  arms an independent watchdog first and powers off after eval.

Heavy imports (torch / transformers / trl / peft / unsloth) happen only after
the guards pass, so the guards are unit-testable without them.
"""
from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import holdout  # noqa: E402
import lora_format  # noqa: E402
from lora_guards import (  # noqa: E402
    HARD_CAP_CNY,
    RATE_CNY_PER_HOUR,
    ROOT,
    SAFETY_MARGIN_CNY,
    START_ENV,
    CostGuard,
    TrainDataError,
    assert_train_path,
    expected_steps,
    halt_training,
    is_autodl,
    list_train_files,
    packed_sequences,
    parse_start_time,
    require_holdout_clean,
    step_cap,
)

BASE_MODEL = "Qwen/Qwen3-8B"
SMOKE_MODEL = "trl-internal-testing/tiny-Qwen3ForCausalLM"
MAX_SEQ = 2048
LORA_R = 16
LORA_ALPHA = 16
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
DEFAULT_EPOCHS = 2
MAX_EPOCHS = 3
PER_DEVICE_BATCH = 8
GRAD_ACCUM = 2
DEFAULT_OUT = "data/train_runs/lora_qwen3_8b"
SEED = 20261120


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_train_records(paths: list[Path], root: Path = ROOT) -> list[dict]:
    rows = []
    for path in paths:
        assert_train_path(path, root)
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise TrainDataError("training JSONL files are empty")
    return rows


def load_seeds(root: Path | None = None) -> dict[str, dict]:
    base = Path(root) if root is not None else ROOT
    out: dict[str, dict] = {}
    for rel in ("data/seeds/fcc_part97.jsonl", "data/seeds/cn_crac.jsonl"):
        p = base / rel
        if p.exists():
            for s in holdout.load_jsonl(p):
                out[s["id"]] = s
    if not out and holdout.NCVEC_SEEDS.exists():
        for s in holdout.load_jsonl(holdout.NCVEC_SEEDS):
            out[s["id"]] = s
    return out


def build_examples(records: list[dict], seeds: dict[str, dict],
                   crac_raw: Path | None = None) -> tuple[list[list[dict]], dict]:
    """Shared-format messages for every record; drop prompts whose added
    official choices overlap holdout text. Raises if any record cannot be
    formatted (no silent letter guessing)."""
    index = holdout.build_content_index(crac_raw=crac_raw)
    keys = holdout.holdout_keys()
    examples, dropped, errors = [], [], []
    for rec in records:
        if holdout.leak_keys({"seed_id": rec.get("seed_id")}, keys):
            raise TrainDataError(f"{rec.get('id')}: seed is a holdout item")
        try:
            msgs = lora_format.record_to_messages(rec, seeds)
        except lora_format.FormatError as exc:
            errors.append(str(exc))
            continue
        if holdout.content_leaks({"prompt": msgs[1]["content"]}, index):
            dropped.append(rec.get("id"))
            continue
        examples.append(msgs)
    if errors:
        raise TrainDataError(f"{len(errors)} records could not be formatted: {errors[:3]}")
    if not examples:
        raise TrainDataError("no training examples after formatting")
    mc_gold_dist: dict[str, int] = {}
    crac_single_gold_dist: dict[str, int] = {}
    for rec, msgs in zip((r for r in records if r.get("id") not in set(dropped)), examples):
        content = msgs[-1]["content"]
        if content.startswith("Answer: "):
            key = lora_format.extract_letters(content)
            mc_gold_dist[key] = mc_gold_dist.get(key, 0) + 1
            if str(rec.get("seed_id") or "").startswith("cn-crac-") and len(key) == 1:
                crac_single_gold_dist[key] = crac_single_gold_dist.get(key, 0) + 1
    stats = {
        "n_records": len(records),
        "n_examples": len(examples),
        "n_mc": sum(1 for m in examples if m[-1]["content"].startswith("Answer: ")),
        "mc_gold_dist": dict(sorted(mc_gold_dist.items())),
        "crac_single_gold_dist": dict(sorted(crac_single_gold_dist.items())),
        "dropped_choice_overlap_with_holdout": dropped,
    }
    return examples, stats


# ---------------------------------------------------------------------------
# Version-robust TRL arguments (round 10 #8)
# ---------------------------------------------------------------------------

def sft_config_kwargs(config_fields: set[str], *, out: Path, epochs: float, lr: float,
                      on_cpu: bool, max_seq: int = MAX_SEQ, packing: bool = False,
                      per_device_batch: int = PER_DEVICE_BATCH, grad_accum: int = GRAD_ACCUM) -> dict:
    """Arguments for ``SFTConfig`` using the field names this TRL has.

    ``max_steps`` is always -1 so ``num_train_epochs`` sets the schedule.
    """
    kw = dict(
        output_dir=str(out / "trainer"),
        num_train_epochs=float(epochs),
        max_steps=-1,
        per_device_train_batch_size=per_device_batch,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        logging_steps=1 if on_cpu else 5,
        save_strategy="epoch",
        save_total_limit=2,
        bf16=not on_cpu,
        seed=SEED,
        report_to="none",
        packing=packing,
        dataset_text_field="text",
    )
    if "max_length" in config_fields:
        kw["max_length"] = max_seq
    elif "max_seq_length" in config_fields:  # TRL < 0.20
        kw["max_seq_length"] = max_seq
    else:
        raise RuntimeError("SFTConfig has neither max_length nor max_seq_length")
    if on_cpu:
        if "use_cpu" in config_fields:
            kw["use_cpu"] = True
        kw["save_strategy"] = "no"
    missing = [k for k in kw if k not in config_fields]
    if missing:
        raise RuntimeError(f"SFTConfig does not accept {missing}; check the pinned TRL version")
    return kw


def trainer_tokenizer_kwarg(trainer_params: set[str], tokenizer) -> dict:
    if "processing_class" in trainer_params:
        return {"processing_class": tokenizer}
    if "tokenizer" in trainer_params:  # TRL < 0.12
        return {"tokenizer": tokenizer}
    raise RuntimeError("SFTTrainer accepts neither processing_class nor tokenizer")


def make_guard_callback(base_cls, guard: CostGuard, save_fn, hard_step_cap: int):
    """A ``transformers.TrainerCallback`` subclass (base passed in for testing)."""

    class GuardCallback(base_cls):
        planned_steps: int | None = None

        def on_train_begin(self, args_, state, control, **kwargs):
            self.planned_steps = int(state.max_steps)
            if state.max_steps > hard_step_cap:
                guard.stopped_reason = (
                    f"planned {state.max_steps} steps > hard cap {hard_step_cap}; refusing to train"
                )
                control.should_training_stop = True
            return control

        def on_step_end(self, args_, state, control, **kwargs):
            if halt_training(guard, save_fn, step=int(state.global_step)):
                control.should_training_stop = True
            return control

    return GuardCallback


# ---------------------------------------------------------------------------
# Guards and CLI
# ---------------------------------------------------------------------------

def prepare(root: Path, start_time: str | None, args) -> tuple[list[list[dict]], dict, CostGuard, list[Path]]:
    """Every pre-train guard. No heavy imports."""
    if args.epochs <= 0 or args.epochs > MAX_EPOCHS:
        raise SystemExit(f"--epochs must be in (0, {MAX_EPOCHS}]")
    start = parse_start_time(start_time or os.environ.get(START_ENV))
    guard = CostGuard(
        start,
        rate_cny_per_hour=args.rate,
        cap_cny=args.cap_cny,
        margin_cny=args.margin_cny,
        max_hours=args.max_hours,
        poweroff_cmd=args.poweroff_cmd,
        poweroff=not args.no_poweroff,
    )
    if guard.should_stop(step=0):
        raise SystemExit(f"refusing to start: {guard.stopped_reason}")
    crac_raw = Path(args.crac_raw) if getattr(args, "crac_raw", "") else None
    require_holdout_clean(root, crac_raw=crac_raw)
    files = list_train_files(root)
    records = load_train_records(files, root)
    examples, stats = build_examples(records, load_seeds(root), crac_raw=crac_raw)
    return examples, stats, guard, files


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Qwen3 8B bf16 LoRA trial (data/train only)")
    p.add_argument("--start-time", default=os.environ.get(START_ENV, ""),
                   help="instance start with timezone, e.g. 2026-11-21T11:00:00+08:00, or epoch seconds")
    p.add_argument("--root", default=str(ROOT), help="repo root (tests use a temp copy)")
    p.add_argument("--out", default=os.environ.get("LORA_OUT", DEFAULT_OUT))
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--backend", choices=("unsloth", "peft"), default="unsloth")
    p.add_argument("--cpu", action="store_true", help="CPU smoke run: plain PEFT, fp32, no bf16")
    p.add_argument("--smoke-steps", type=int, default=0,
                   help="stop after N optimizer steps via the guard callback "
                        "(CPU or GPU; a GPU smoke run does not power off on exit "
                        "unless --poweroff-on-exit yes is given)")
    p.add_argument("--epochs", type=float, default=DEFAULT_EPOCHS)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=PER_DEVICE_BATCH,
                   help="per-device train batch size (default 8)")
    p.add_argument("--grad-accum", type=int, default=GRAD_ACCUM,
                   help="gradient accumulation steps (default 2)")
    p.add_argument("--lora-r", type=int, default=LORA_R, help="LoRA rank (default 16)")
    p.add_argument("--lora-alpha", type=int, default=LORA_ALPHA, help="LoRA alpha (default 16)")
    p.add_argument("--crac-raw", default="", help="optional path to gitignored crac-all.txt")
    p.add_argument("--max-seq", type=int, default=MAX_SEQ)
    p.add_argument("--packing", action="store_true", help="pack examples (only with flash-attention)")
    p.add_argument("--rate", type=float, default=RATE_CNY_PER_HOUR)
    p.add_argument("--cap-cny", type=float, default=HARD_CAP_CNY, help="<= 60, can only be lowered")
    p.add_argument("--margin-cny", type=float, default=SAFETY_MARGIN_CNY)
    p.add_argument("--max-hours", type=float, default=None, help="<= cap / rate (≈ 8.8 h)")
    p.add_argument("--poweroff-cmd", default=None, help="override shutdown command")
    p.add_argument("--no-poweroff", action="store_true", help="never run the shutdown command (tests, CPU)")
    p.add_argument("--poweroff-on-exit", choices=("auto", "yes", "no"), default="auto",
                   help="power off after training ends or crashes "
                        "(auto: yes on AutoDL; auto with --smoke-steps does not power off, "
                        "so a smoke run can be followed by the real run)")
    p.add_argument("--dry-run", action="store_true", help="run guards only, do not load the model")
    args = p.parse_args(argv)
    if args.smoke_steps < 0:
        p.error("--smoke-steps must be >= 0")
    if args.batch_size <= 0 or args.grad_accum <= 0:
        p.error("--batch-size and --grad-accum must be > 0")
    if args.lora_r <= 0 or args.lora_alpha <= 0:
        p.error("--lora-r and --lora-alpha must be > 0")
    if args.cpu:
        args.backend = "peft"
        args.no_poweroff = True
    return args


def poweroff_on_exit(args) -> bool:
    if args.no_poweroff:
        return False
    if args.poweroff_on_exit == "yes":
        return True
    if args.poweroff_on_exit == "no":
        return False
    # auto: on AutoDL, except a smoke run leaves the machine up for the real run
    if getattr(args, "smoke_steps", 0):
        return False
    return is_autodl()


def load_model(args):
    """(model, tokenizer) with LoRA attached."""
    lora_r = getattr(args, "lora_r", LORA_R)
    lora_alpha = getattr(args, "lora_alpha", LORA_ALPHA)
    if args.backend == "unsloth":
        from unsloth import FastLanguageModel  # type: ignore

        model, tokenizer = FastLanguageModel.from_pretrained(
            args.model, max_seq_length=args.max_seq, dtype=None, load_in_4bit=False,
        )
        model = FastLanguageModel.get_peft_model(
            model, r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0,
            target_modules=list(TARGET_MODULES), bias="none",
            use_gradient_checkpointing="unsloth", random_state=SEED,
        )
        return model, tokenizer
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.float32 if args.cpu else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.model, **dtype_kwarg(dtype))
    model = get_peft_model(model, LoraConfig(
        r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0, bias="none",
        target_modules=list(TARGET_MODULES), task_type="CAUSAL_LM",
    ))
    return model, tokenizer


def dtype_kwarg(dtype) -> dict:
    """``dtype=`` on transformers >= 4.56 (``torch_dtype`` is deprecated there)."""
    import transformers

    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


def render_texts(tokenizer, examples: list[list[dict]]) -> list[str]:
    return [
        tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        for m in examples
    ]


def library_versions() -> dict:
    out = {}
    for name in ("torch", "transformers", "trl", "peft", "datasets", "accelerate", "unsloth"):
        try:
            out[name] = __import__(name).__version__
        except Exception:  # noqa: BLE001 - optional packages
            out[name] = None
    return out


def train(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    root = Path(args.root).resolve()
    examples, stats, guard, files = prepare(root, args.start_time or None, args)
    out = Path(args.out)
    if not out.is_absolute():
        out = root / out
    out.mkdir(parents=True, exist_ok=True)
    per_device_batch = getattr(args, "batch_size", PER_DEVICE_BATCH)
    grad_accum = getattr(args, "grad_accum", GRAD_ACCUM)
    lora_r = getattr(args, "lora_r", LORA_R)
    lora_alpha = getattr(args, "lora_alpha", LORA_ALPHA)
    meta = {
        **stats, "files": [str(f) for f in files], "base_model": args.model, "backend": args.backend,
        "lora_r": lora_r, "lora_alpha": lora_alpha, "batch_size": per_device_batch, "grad_accum": grad_accum,
        "max_seq": args.max_seq, "epochs": args.epochs,
        "packing": args.packing, "start": guard.start.isoformat(), "rate": guard.rate, "cap_cny": guard.cap,
        "guard_deadline": guard.deadline().isoformat(), "max_hours": guard.max_hours,
    }
    if args.dry_run:
        print(json.dumps({"dry_run": True, **meta}, ensure_ascii=False, default=str))
        return 0

    state = {"model": None, "tokenizer": None, "saved": False}

    def save_adapter() -> None:
        if state["saved"] or state["model"] is None:
            return
        state["model"].save_pretrained(str(out / "adapter"))
        state["tokenizer"].save_pretrained(str(out / "adapter"))
        state["saved"] = True

    try:
        model, tokenizer = load_model(args)
        state.update(model=model, tokenizer=tokenizer)
        if guard.should_stop(step=0):
            raise SystemExit(f"stopped after model load: {guard.stopped_reason}")

        from datasets import Dataset
        from transformers import TrainerCallback
        from trl import SFTConfig, SFTTrainer

        texts = render_texts(tokenizer, examples)
        lengths = [len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in texts]
        n_seq = packed_sequences(lengths, args.max_seq) if args.packing else len(texts)
        exp = expected_steps(n_seq, per_device_batch, grad_accum, args.epochs)
        cap = step_cap(exp)  # 2 × expected: the planned schedule must fit under it
        guard.max_steps = min(cap, args.smoke_steps) if args.smoke_steps else cap
        meta.update(n_tokens=sum(lengths), packed_sequences_est=n_seq, expected_steps=exp,
                    hard_step_cap=cap, versions=library_versions())
        (out / "run_config.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        config_fields = {f.name for f in dataclasses.fields(SFTConfig)}
        cfg = SFTConfig(**sft_config_kwargs(
            config_fields, out=out, epochs=args.epochs, lr=args.lr, on_cpu=args.cpu, max_seq=args.max_seq,
            packing=args.packing, per_device_batch=per_device_batch, grad_accum=grad_accum,
        ))
        trainer_params = set(inspect.signature(SFTTrainer.__init__).parameters)
        callback_cls = make_guard_callback(TrainerCallback, guard, save_adapter, cap)
        trainer = SFTTrainer(
            model=model,
            args=cfg,
            train_dataset=Dataset.from_dict({"text": texts}),
            callbacks=[callback_cls()],
            **trainer_tokenizer_kwarg(trainer_params, tokenizer),
        )
        result = trainer.train()
        if guard.stopped_reason and guard.stopped_reason.startswith("planned"):
            raise SystemExit(guard.stopped_reason)
        save_adapter()
        summary = {
            "saved": str(out / "adapter"), "stopped": guard.stopped_reason,
            "global_step": int(trainer.state.global_step), "planned_steps": int(trainer.state.max_steps),
            "expected_steps": exp, "hard_step_cap": cap,
            "train_loss": float(getattr(result, "training_loss", float("nan"))),
            "spent_cny_est": round(guard.spent_cny(), 2),
        }
        (out / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False))
        return 0
    finally:
        try:
            save_adapter()
        finally:
            if poweroff_on_exit(args) and not guard.poweroff_ran:
                guard.power_off()


if __name__ == "__main__":
    raise SystemExit(train())
