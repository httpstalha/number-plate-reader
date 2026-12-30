"""Offline evaluation on seeded SYNTHETIC plates only.

Generates a fixed-seed synthetic set (clean, augmented, and cluttered-scene
plates), reads every plate back with the template-matching pipeline, and
reports exact-match accuracy and character accuracy. These numbers describe
performance on generated images in the same font family — they are NOT a
claim about real camera photos, which would need a labelled real dataset.

Run from the repo root: ``python eval/run_eval.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from number_plate_reader.generator import generate_dataset  # noqa: E402
from number_plate_reader.ocr import read_plate  # noqa: E402

SETS = [
    ("clean plates", dict(count=40, seed=1000, augment=False)),
    ("augmented plates (noise/rotation/blur/light)", dict(count=60, seed=2000, augment=True)),
    ("cluttered gate scenes", dict(count=40, seed=3000, augment=True, scene_every=1)),
]


def evaluate(name: str, **kwargs) -> tuple[int, int, int, int]:
    dataset = generate_dataset(**kwargs)
    exact = char_correct = char_total = 0
    for image, plate in dataset:
        result = read_plate(image)
        exact += result.text == plate
        truth = plate.replace("-", "")
        guess = result.text.replace("-", "")
        char_total += len(truth)
        char_correct += sum(1 for a, b in zip(truth, guess) if a == b)
    print(f"{name}: exact-match {exact}/{len(dataset)} "
          f"({exact / len(dataset):.1%}), character accuracy "
          f"{char_correct}/{char_total} ({char_correct / max(1, char_total):.1%})")
    return exact, len(dataset), char_correct, char_total


def main() -> int:
    print("Synthetic-only evaluation (seeded, offline, no real photos)\n")
    totals = [0, 0, 0, 0]
    for name, kwargs in SETS:
        for i, value in enumerate(evaluate(name, **kwargs)):
            totals[i] += value
    exact, count, char_correct, char_total = totals
    print(f"\nOverall: exact-match {exact}/{count} ({exact / count:.1%}), "
          f"character accuracy {char_correct}/{char_total} "
          f"({char_correct / char_total:.1%})")
    # Regression guard: the synthetic pipeline should stay strong. This is a
    # floor for CI, not a real-world accuracy claim.
    ok = exact / count >= 0.80
    print("PASS  synthetic exact-match above 80% floor" if ok
          else "FAIL  synthetic exact-match below 80% floor")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
