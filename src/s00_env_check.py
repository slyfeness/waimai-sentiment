from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).absolute().parents[1]
DATASET = "XiangPan/waimai_10k"
MIN_FREE_BYTES = 20 * 1024**3


def hardware(output: Path) -> None:
    import torch

    print("OS:", platform.platform(), platform.freedesktop_os_release().get("PRETTY_NAME"))
    print("Python:", sys.version)
    print("Executable:", sys.executable)
    print("nvidia-smi:", flush=True)
    subprocess.run(["nvidia-smi"], check=True)
    print("GPU inventory:", flush=True)
    subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv"],
        check=True,
    )
    available = torch.cuda.is_available()
    count = torch.cuda.device_count()
    print("torch.__version__:", torch.__version__)
    print("torch.version.cuda:", torch.version.cuda)
    print("torch.cuda.is_available():", available)
    print("torch.cuda.device_count():", count)
    cards = []
    if available:
        for index in range(count):
            properties = torch.cuda.get_device_properties(index)
            free, total = torch.cuda.mem_get_info(index)
            card = dict(index=index, name=properties.name, total_bytes=total, free_bytes=free,
                        available=free >= MIN_FREE_BYTES and "A800" in properties.name)
            cards.append(card)
            print(f"CUDA {index}: {properties.name}, {total / 2**30:.2f} GiB total, {free / 2**30:.2f} GiB free")
    fonts = subprocess.run(["fc-list", ":lang=zh", "--format", "%{file}\n"], text=True,
                           capture_output=True, check=False)
    print("fc-list :lang=zh:", fonts.stdout.strip() or "(no system CJK fonts)")
    builtin = output.parent.parent.parent / "assets/fonts/NotoSansCJKsc-Regular.otf"
    candidates = [*dict.fromkeys(fonts.stdout.splitlines()), str(builtin), str(builtin.with_name("NotoSansCJK-Regular.ttc"))]
    font = None
    from matplotlib.ft2font import FT2Font

    for path in candidates:
        if Path(path).is_file():
            try:
                face = FT2Font(path)
                if all(face.get_char_index(ord(character)) for character in "中文外卖正面负面"):
                    font = path
                    break
            except (OSError, RuntimeError, ValueError):
                continue
    print("Verified CJK font:", font)
    passing = (3, 10) <= sys.version_info[:2] <= (3, 12) and available and font and any(c["available"] for c in cards)
    result = dict(python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
                  cuda_available=available, cards=cards, cjk_font=font, passed=bool(passing))
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not passing:
        raise SystemExit(1)


def dataset() -> None:
    from datasets import load_dataset

    result = load_dataset(DATASET)
    print(f"datasets.load_dataset({DATASET!r}) OK. Splits: {', '.join(result)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("check", choices=["hardware", "dataset"])
    parser.add_argument("--output", type=Path, default=ROOT / "results/logs/env_hardware.json")
    args = parser.parse_args()
    if args.check == "hardware":
        hardware(args.output)
    else:
        dataset()


if __name__ == "__main__":
    main()
