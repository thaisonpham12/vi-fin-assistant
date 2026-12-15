"""Chạy chatbot Gradio (agent + VLM nếu có GPU + RAG).

Cách dùng:
    uv run python scripts/run_chat.py                        # máy local, mở http://127.0.0.1:7860
    !python scripts/run_chat.py --adapter $ADAPTER --share   # Kaggle: in ra link *.gradio.live
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serving.app import DEFAULT_CONFIG, build_default_agent  # noqa: E402
from serving.chat_ui import build_ui  # noqa: E402


def main() -> int:
    """Dựng agent theo configs/serving.yaml rồi mở giao diện chat."""
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--adapter", type=Path, help="ghi đè đường dẫn LoRA trong config")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="tạo link công khai tạm thời (Gradio)")
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    agent, info = build_default_agent(args.config, adapter=args.adapter)
    print(f"backend: {info}")
    demo = build_ui(agent, info, max_turns=cfg.get("chat", {}).get("max_history_turns", 6))
    demo.queue(default_concurrency_limit=1)  # một GPU: xử lý tuần tự từng yêu cầu
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
