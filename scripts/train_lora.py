"""Fine-tune Qwen2-VL bằng LoRA trên split train của ReceiptVQA (Kaggle/Colab GPU).

Cách dùng (notebook Kaggle, sau khi clone repo):
    # chạy thử: 60 ảnh, 3 bước (trước đó: !pip uninstall -y -q torchao, xem README)
    !python scripts/train_lora.py --data-root /kaggle/input --limit-images 60 \\
        --max-steps 3 --output-dir /kaggle/working/lora_smoke
    # chạy thật (tự tiếp tục từ <output-dir>/last nếu có)
    !python scripts/train_lora.py --data-root /kaggle/input \\
        --output-dir /kaggle/working/vision_lora_v1

Đầu ra:
- `<output-dir>/last/`: adapter + trạng thái optimizer, lưu mỗi `save_steps` để tiếp tục.
- `<output-dir>/final/`: adapter cuối + `train_config.yaml` (prompt, max_pixels) cho đánh giá.
- `results/<experiment>/train_<thời điểm>.json`: đường loss tổng hợp, thời gian, bộ nhớ.
Chỉ train trên split train; dev/test bị từ chối.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vision.data import ReceiptVQADataset, fit_pixels, locate_receiptvqa  # noqa: E402
from vision.train_data import (  # noqa: E402
    IGNORE_INDEX,
    Conversation,
    conversation_messages,
    group_conversations,
    mask_labels,
)

DEFAULT_DATA_ROOT = ROOT / "data" / "_downloads" / "receiptvqa"
STATE_FILE = "trainer_state.pt"


def parse_args() -> argparse.Namespace:
    """Tham số dòng lệnh; giá trị không truyền thì lấy từ config."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "vision_lora.yaml")
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--output-dir", type=Path, help="ghi đè train.output_dir")
    p.add_argument("--limit-images", type=int, help="chỉ dùng N ảnh (chạy thử)")
    p.add_argument("--max-steps", type=int, help="dừng sau N bước tối ưu")
    p.add_argument("--time-budget-hours", type=float)
    p.add_argument("--no-resume", action="store_true", help="bỏ qua <output-dir>/last")
    # Cho kiểm thử trên CPU với mô hình nhỏ; chạy thật không cần
    p.add_argument("--model-path", help="ghi đè model.base (vd mô hình tí hon để test)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", help="ghi đè model.dtype")
    return p.parse_args()


class ConversationDataset:
    """Dataset kiểu map cho DataLoader: trả (ảnh đã thu nhỏ, tin nhắn chat)."""

    def __init__(
        self, convs: list[Conversation], images: Any, prompt: str, max_pixels: int
    ) -> None:
        self.convs, self.images, self.prompt, self.max_pixels = convs, images, prompt, max_pixels

    def __len__(self) -> int:
        return len(self.convs)

    def __getitem__(self, idx: int) -> tuple[Any, list[dict[str, Any]]]:
        c = self.convs[idx]
        image = fit_pixels(self.images.load(c.filename, c.image_id), self.max_pixels)
        return image, conversation_messages(c, self.prompt)


class Collator:
    """Gộp batch: chat template -> processor -> nhãn chỉ ở câu trả lời assistant."""

    def __init__(self, processor: Any) -> None:
        self.processor = processor
        tok = processor.tokenizer
        self.header = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
        self.end_id = tok.convert_tokens_to_ids("<|im_end|>")

    def __call__(self, batch: list[tuple[Any, list[dict[str, Any]]]]) -> dict[str, Any]:
        import torch

        images = [b[0] for b in batch]
        texts = [
            self.processor.apply_chat_template(b[1], tokenize=False, add_generation_prompt=False)
            for b in batch
        ]
        inputs = self.processor(text=texts, images=images, padding=True, return_tensors="pt")
        labels = [
            mask_labels(row.tolist(), self.header, self.end_id) for row in inputs["input_ids"]
        ]
        labels_t = torch.tensor(labels)
        labels_t[inputs["attention_mask"] == 0] = IGNORE_INDEX
        inputs["labels"] = labels_t
        return dict(inputs)


def build_model(cfg: dict[str, Any], model_path: str, dtype: Any, device: str, resume: Path | None):
    """Base model đóng băng + LoRA (mới hoặc nạp từ checkpoint để tiếp tục)."""
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import Qwen2VLForConditionalGeneration

    kwargs: dict[str, Any] = {"torch_dtype": dtype, "attn_implementation": "sdpa"}
    if cfg["model"].get("load_in_4bit"):
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
        )
        kwargs["device_map"] = {"": device}
    model = Qwen2VLForConditionalGeneration.from_pretrained(model_path, **kwargs)
    if not cfg["model"].get("load_in_4bit"):
        model = model.to(device)
    # transformers 5.x đọc use_cache ở config con của LLM: tắt cả hai để khỏi cảnh báo mỗi bước
    for c in (model.config, getattr(model.config, "text_config", None)):
        if c is not None:
            c.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    if cfg["train"].get("gradient_checkpointing"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    if resume is not None:
        model = PeftModel.from_pretrained(model, str(resume), is_trainable=True)
    else:
        lora = cfg["lora"]
        model = get_peft_model(
            model,
            LoraConfig(
                r=lora["r"],
                lora_alpha=lora["alpha"],
                lora_dropout=lora["dropout"],
                target_modules=lora["target_modules"],
                task_type="CAUSAL_LM",
            ),
        )
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # trọng số LoRA giữ fp32 cho ổn định khi train fp16
    return model


def save_checkpoint(model: Any, path: Path, state: dict[str, Any], train_cfg: dict[str, Any]):
    """Lưu adapter + trạng thái train (ghi vào thư mục tạm rồi đổi tên để không hỏng khi bị cắt)."""
    import shutil

    import torch

    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    model.save_pretrained(str(tmp))
    torch.save(state, tmp / STATE_FILE)
    (tmp / "train_config.yaml").write_text(
        yaml.safe_dump(train_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    if path.exists():
        shutil.rmtree(path)
    tmp.rename(path)


def main() -> int:
    """Train LoRA, lưu checkpoint định kỳ, ghi log tổng hợp ra results/."""
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    tcfg, mcfg, dcfg = cfg["train"], cfg["model"], cfg["data"]
    if dcfg["split"] != "train":
        raise SystemExit("Chỉ được train trên split train")

    import torch
    import transformers
    from transformers import AutoProcessor, get_cosine_schedule_with_warmup

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Cần GPU (chạy trên Kaggle/Colab)")
    dtype = getattr(torch, args.dtype or mcfg["dtype"])
    use_amp = device == "cuda" and dtype == torch.float16
    model_path = args.model_path or mcfg["base"]
    out_dir = (args.output_dir or ROOT / tcfg["output_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    last_dir = out_dir / "last"
    resume = last_dir if (last_dir / STATE_FILE).exists() and not args.no_resume else None
    budget_s = 3600 * (args.time_budget_hours or tcfg["time_budget_hours"])
    torch.manual_seed(cfg["seed"])

    # --- dữ liệu
    limit = args.limit_images if args.limit_images is not None else dcfg["limit_images"]
    data_cfg = locate_receiptvqa(args.data_root)
    ds = ReceiptVQADataset.from_config(data_cfg, "train", limit_images=limit, seed=cfg["seed"])
    convs = group_conversations(ds.samples, dcfg["max_turns"], cfg["seed"])
    processor = AutoProcessor.from_pretrained(
        model_path, min_pixels=mcfg["min_pixels"], max_pixels=mcfg["max_pixels"]
    )
    processor.tokenizer.padding_side = "right"
    train_ds = ConversationDataset(convs, ds.images, mcfg["prompt"], mcfg["max_pixels"])
    collate = Collator(processor)

    micro_per_epoch = len(train_ds) // tcfg["batch_size"]
    if micro_per_epoch < tcfg["grad_accum"]:
        raise SystemExit(
            f"Chỉ có {micro_per_epoch} hội thoại < grad_accum={tcfg['grad_accum']}: tăng số ảnh"
        )
    steps_per_epoch = max(1, micro_per_epoch // tcfg["grad_accum"])
    total_steps = steps_per_epoch * tcfg["epochs"]
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    print(
        f"ảnh={len(ds.image_ids())} câu hỏi={len(ds)} hội thoại={len(convs)} "
        f"bước tối ưu={total_steps} (mỗi epoch {steps_per_epoch})"
    )

    # --- mô hình + tối ưu
    model = build_model(cfg, model_path, dtype, device, resume)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"tham số train: {n_train:,} / {n_all:,} ({100 * n_train / n_all:.2f}%)")
    optimizer = torch.optim.AdamW(trainable, lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, math.ceil(tcfg["warmup_ratio"] * total_steps), total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    step, epoch, micro_done, log = 0, 0, 0, []
    if resume is not None:
        state = torch.load(resume / STATE_FILE, map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        step, epoch, micro_done, log = (
            state["step"],
            state["epoch"],
            state["micro_done"],
            state["log"],
        )
        print(f"tiếp tục từ bước {step} (epoch {epoch}, đã qua {micro_done} hội thoại)")

    train_cfg_out = {**cfg, "model": {**mcfg, "base": model_path, "dtype": str(dtype)[6:]}}
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    model.train()
    stop_reason = "done"
    running, n_running, t_log = 0.0, 0, time.perf_counter()

    def state_dict() -> dict[str, Any]:
        return {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "step": step,
            "epoch": epoch,
            "micro_done": micro_done,
            "log": log,
        }

    while step < total_steps and epoch < tcfg["epochs"]:
        # thứ tự cố định theo (seed, epoch) để tiếp tục giữa chừng vẫn đúng
        order = torch.randperm(
            len(train_ds), generator=torch.Generator().manual_seed(cfg["seed"] + epoch)
        ).tolist()
        loader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(train_ds, order[micro_done * tcfg["batch_size"] :]),
            batch_size=tcfg["batch_size"],
            shuffle=False,
            num_workers=dcfg["num_workers"],
            collate_fn=collate,
            persistent_workers=False,
        )
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(**batch, use_cache=False).loss / tcfg["grad_accum"]
            scaler.scale(loss).backward()
            running += loss.item() * tcfg["grad_accum"]
            n_running += 1
            micro_done += 1
            if micro_done % tcfg["grad_accum"] != 0:
                continue
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, tcfg["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1
            elapsed = time.perf_counter() - t_start
            # in ngay vài bước đầu để thấy tốc độ, sau đó mỗi log_steps
            if step <= 3 or step % tcfg["log_steps"] == 0 or step == total_steps:
                sec_step = (time.perf_counter() - t_log) / max(1, n_running) * tcfg["grad_accum"]
                entry = {
                    "step": step,
                    "loss": running / max(1, n_running),
                    "lr": scheduler.get_last_lr()[0],
                    "sec_per_step": sec_step,
                }
                log.append(entry)
                eta_h = sec_step * (total_steps - step) / 3600
                print(
                    f"bước {step}/{total_steps} loss={entry['loss']:.4f} "
                    f"lr={entry['lr']:.2e} {sec_step:.1f}s/bước còn ~{eta_h:.1f}h",
                    flush=True,
                )
                running, n_running, t_log = 0.0, 0, time.perf_counter()
            if step % tcfg["save_steps"] == 0:
                save_checkpoint(model, last_dir, state_dict(), train_cfg_out)
                print(f"  lưu checkpoint -> {last_dir}", flush=True)
            if step >= total_steps:
                break
            if elapsed > budget_s:
                stop_reason = "time_budget"
                break
        if stop_reason == "time_budget":
            break
        if step < total_steps:
            epoch += 1
            micro_done = 0
            optimizer.zero_grad(set_to_none=True)  # bỏ gradient lẻ cuối epoch

    save_checkpoint(model, last_dir, state_dict(), train_cfg_out)
    finished = stop_reason == "done"
    if finished:
        final_dir = out_dir / "final"
        model.save_pretrained(str(final_dir))
        (final_dir / "train_config.yaml").write_text(
            yaml.safe_dump(train_cfg_out, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
        print(f"adapter cuối -> {final_dir}")
    else:
        print(f"Hết thời gian ở bước {step}/{total_steps}: chạy lại cùng lệnh để tiếp tục.")

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    res_dir = ROOT / cfg["results_dir"]
    res_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "experiment": cfg["experiment"],
        "date_utc": stamp,
        "status": stop_reason,
        "n_images": len(ds.image_ids()),
        "n_questions": len(ds),
        "n_conversations": len(convs),
        "limit_images": limit,
        "steps": step,
        "total_steps": total_steps,
        "train_hours_this_run": (time.perf_counter() - t_start) / 3600,
        "trainable_params": n_train,
        "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1024**3 if device == "cuda" else 0,
        "config": train_cfg_out,
        "env": {
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else device,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "python": platform.python_version(),
        },
        "log": log,
    }
    out = res_dir / f"train_{stamp}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"log tổng hợp -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
