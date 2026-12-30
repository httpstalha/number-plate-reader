"""Offline CLI for the number plate reader.

Examples:
    number-plate-reader generate --plate LEA-1234 --out plate.png
    number-plate-reader read plate.png
    number-plate-reader parse LEA-1234
    number-plate-reader log
    number-plate-reader demo --seed 7
"""

from __future__ import annotations

import argparse
import sys

from .generator import generate_plate
from .ocr import read_plate
from .parsing import parse_plate
from .sample import DEMO_NOW, build_demo_log


def _cmd_generate(args) -> int:
    image, plate = generate_plate(args.plate, seed=args.seed,
                                  augment=args.augment, scene=args.scene)
    image.save(args.out)
    print(f"Plate {plate} ki synthetic tasveer {args.out} mein save ho gayi.")
    return 0


def _cmd_read(args) -> int:
    result = read_plate(args.image)
    if not result.text:
        print("Tasveer mein koi plate nahi parhi gayi.")
        return 1
    print(f"Parhi gayi plate: {result.text}  (confidence {result.confidence:.0%})")
    print(result.roman_urdu_summary())
    if args.verbose:
        for char in result.characters:
            top = ", ".join(f"{t.char}:{t.score:.2f}" for t in char.top_k[:3])
            print(f"  {char.char}  bbox={char.bbox}  top: {top}")
    return 0


def _cmd_parse(args) -> int:
    parsed = parse_plate(args.plate)
    print(f"Plate: {parsed.formatted}  pattern: {parsed.pattern}  "
          f"valid: {'yes' if parsed.valid else 'no'}  city: {parsed.city or '-'}")
    print(parsed.roman_urdu_summary())
    return 0 if parsed.valid else 1


def _cmd_log(_args) -> int:
    log = build_demo_log()
    stats = log.analytics(now=DEMO_NOW)
    print("Gate log (sample data)")
    print(f"Total entries: {stats['total_entries']}  andar gaariyan: "
          f"{stats['currently_inside']}  overstay: {stats['overstays']}")
    print(f"Average stay: {stats['average_stay_minutes']:.0f} minute  "
          f"peak entry hour: {stats['peak_entry_hour']}:00")
    for item in stats["most_frequent_plates"]:
        print(f"  {item['plate']}: {item['visits']} dafa aayi")
    for record in log.overstays(now=DEMO_NOW):
        print(f"  OVERSTAY {record.plate} — {record.entry_time:%H:%M} se andar hai")
    return 0


def _cmd_demo(args) -> int:
    image, plate = generate_plate(seed=args.seed, augment=True, scene=args.scene)
    result = read_plate(image)
    print(f"Asli plate (synthetic): {plate}")
    print(f"Parhi gayi plate:       {result.text}  (confidence {result.confidence:.0%})")
    print(result.roman_urdu_summary())
    return 0 if result.text == plate else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="number-plate-reader",
                                     description="Offline Pakistani number plate reader")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="generate a synthetic plate image")
    gen.add_argument("--plate", default=None)
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--out", default="plate.png")
    gen.add_argument("--augment", action="store_true")
    gen.add_argument("--scene", action="store_true")
    gen.set_defaults(func=_cmd_generate)

    read = sub.add_parser("read", help="read a plate from an image file")
    read.add_argument("image")
    read.add_argument("--verbose", action="store_true")
    read.set_defaults(func=_cmd_read)

    parse = sub.add_parser("parse", help="parse/validate plate text")
    parse.add_argument("plate")
    parse.set_defaults(func=_cmd_parse)

    log = sub.add_parser("log", help="show the sample gate log analytics")
    log.set_defaults(func=_cmd_log)

    demo = sub.add_parser("demo", help="generate a synthetic plate and read it back")
    demo.add_argument("--seed", type=int, default=7)
    demo.add_argument("--scene", action="store_true")
    demo.set_defaults(func=_cmd_demo)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
