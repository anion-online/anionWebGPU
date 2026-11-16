"""Мерцание моделей на роликах (Э31).

    python flicker.py имя=путь [имя=путь ...] [--frames 24]

Модели — как у `pilot_eval.py` (ONNX SUC или чекпойнт `.pt`). Ролики:
`bench/ref/kodik-like-overlord.mp4` с 30 с и клипы по 3 с из «Гоблина»
AniLibria, уменьшенные до 720p и пережатые в 1000 кбит/с с настройками Kodik
(`data/anilibria_probe/goblin-reborn/clips/<t>.mp4`, Э28).

Для пары соседних кадров берутся пиксели, где вход стоит на месте (max |Δ|
по RGB ≤ 3 уровней, вход растянут ближайшим соседом ×2), и считается
средний max |Δ| по RGB соседних выходов — как в Э25, но на всём кадре:
- кадр — все такие пиксели;
- фон   — из них только без контуров: модуль Собеля яркости входа,
          растянутого бикубикой, меньше 16 уровней в окне 9×9.
Строка «вход» — то же для бикубики: сколько шума сжатия в самом ролике.
Меньше — спокойнее; выдуманная фактура, которая ложится на шум по-своему
в каждом кадре, поднимает «фон».
"""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from train import load_any, to_tensor

ROOT = Path(__file__).parent
STILL = 3 / 255
EDGE = 16 / 255


def clips() -> list[tuple[Path, float]]:
    goblin = sorted((ROOT / "data" / "anilibria_probe" / "goblin-reborn" / "clips").glob("[0-9][0-9][0-9][0-9].mp4"))
    return [(ROOT.parent / "bench" / "ref" / "kodik-like-overlord.mp4", 30.0)] + [(p, 0.0) for p in goblin]


def decode(path: Path, start: float, frames: int) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(path), "-frames:v", str(frames),
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 720, 1280, 3)


def masks(prev: torch.Tensor, cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    still = (cur - prev).abs().amax(1, keepdim=True) <= STILL
    still = F.interpolate(still.float(), scale_factor=2, mode="nearest") > 0.5
    up = F.interpolate(cur, scale_factor=2, mode="bicubic").clamp(0, 1)
    y = 0.2126 * up[:, :1] + 0.7152 * up[:, 1:2] + 0.0722 * up[:, 2:]
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=y.dtype, device=y.device).view(1, 1, 3, 3) / 4
    g = torch.hypot(F.conv2d(y, kx, padding=1), F.conv2d(y, kx.transpose(-1, -2), padding=1))
    edge = F.max_pool2d(g, 9, stride=1, padding=4) >= EDGE
    return still, still & ~edge


def main() -> None:
    args = sys.argv[1:]
    frames = 24
    if "--frames" in args:
        i = args.index("--frames")
        frames = int(args[i + 1])
        del args[i : i + 2]
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    models = {"вход": None} | {a.split("=", 1)[0]: load_any(Path(a.split("=", 1)[1])).to(device) for a in args}
    sums = {name: np.zeros(4) for name in models}  # Σ кадр, n кадр, Σ фон, n фон
    with torch.no_grad():
        for path, start in clips():
            video = decode(path, start, frames)
            prev_in = None
            prev_out: dict[str, torch.Tensor] = {}
            for frame in video:
                x = to_tensor(frame, device)[None]
                outs = {
                    name: (F.interpolate(x, scale_factor=2, mode="bicubic") if m is None else m(x)).clamp(0, 1)
                    for name, m in models.items()
                }
                if prev_in is not None:
                    still, bg = masks(prev_in, x)
                    for name, out in outs.items():
                        d = (out - prev_out[name]).abs().amax(1, keepdim=True) * 255
                        sums[name] += [d[still].sum().item(), still.sum().item(), d[bg].sum().item(), bg.sum().item()]
                prev_in, prev_out = x, outs
    clip_count = len(clips())
    print(f"роликов {clip_count}, кадров на ролик {frames}; доля фона среди статики "
          f"{sums['вход'][3] / max(1, sums['вход'][1]):.2f}")
    print(f"{'модель':14s} {'кадр':>6s} {'фон':>6s}")
    for name, s in sums.items():
        print(f"{name:14s} {s[0] / max(1, s[1]):6.3f} {s[2] / max(1, s[3]):6.3f}")


if __name__ == "__main__":
    main()
