"""Offline Python and command-line entry points for LLM Viewer."""
import argparse
import csv
import json
from pathlib import Path

from catalog import MODELS, parse_config
from devices import DEVICES
from inference import BIT_WIDTHS, DEFAULTS, analyze


class Analyzer:
    def __init__(self, model, hardware="nvidia_H100_SXM"):
        self.hardware = hardware
        if model in MODELS:
            self.model = MODELS[model]
        else:
            path = Path(model)
            if path.is_dir():
                path = path / "config.json"
            self.model = parse_config(json.loads(path.read_text(encoding="utf-8")))

    def generate(self, **settings):
        unknown = settings.keys() - DEFAULTS.keys()
        if unknown:
            raise ValueError("Unknown settings: " + ", ".join(sorted(unknown)))
        return analyze(dict(hardware=self.hardware, **settings), self.model)

    def sweep(self, field, values, **fixed):
        return [self.generate(**{**fixed, field: value}) for value in values]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["models", "hardware", "analyze"])
    parser.add_argument("--model", default="facebook/opt-125m", help="Preset ID or local config path")
    parser.add_argument("--hardware", default="nvidia_H100_SXM")
    parser.add_argument("--csv", type=Path, help="Write per-operator estimates to this file")
    parser.add_argument("--full", action="store_true", help="Include layer traces in JSON")
    hints = {"kernel_launch_us": "Exposed launch overhead in microseconds per local operator (default: 1; 0 disables)",
             "link_gbps": "One-way bandwidth per rank in GB/s",
             "link_us": "Startup latency per collective or hop in microseconds",
             "overlap": "Fraction of the shorter compute or link interval hidden (0–1)",
             "stage": "prefill, decode or chat"}
    for field, default in DEFAULTS.items():
        flag = "--" + field.replace("_", "-")
        if field.endswith("_bits"):
            parser.add_argument(flag, type=float, choices=BIT_WIDTHS, default=default)
        elif field == "flash":
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=True)
        else:
            kind = float if field.endswith(("efficiency", "gbps", "us", "overlap")) else type(default)
            parser.add_argument(flag, type=kind, default=default, help=hints.get(field))
    args = parser.parse_args()
    if args.command != "analyze":
        print(*list(MODELS if args.command == "models" else DEVICES), sep="\n")
        return
    try:
        analyzer = Analyzer(args.model, args.hardware)
        result = analyzer.generate(**{key: getattr(args, key) for key in DEFAULTS})
        if args.csv:
            with args.csv.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["group", "repeat", "operator", "ops", "bytes", "seconds", "bound"])
                for group in result["layers"]:
                    for op in group["ops"]:
                        writer.writerow([group["name"], group["count"], op["name"], op["flops"],
                                         op["bytes"], op["seconds"], op["bound"]])
        if not args.full:
            result.pop("layers")
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
