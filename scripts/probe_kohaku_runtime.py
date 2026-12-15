"""Read-only compatibility probe; makes no CUDA allocations or installation changes."""
from importlib import import_module
from inspect import getfile
from pathlib import Path
import argparse
import json
import sys

REQUIRED = {
    "kohakumoss_data.dataset": ["MossDataset.occurrence_caption", "MossDataset.priority_variants"],
    "kohakumoss.memory.apply": ["quantize_model"],
    "kohakumoss.quant.convert": ["make_base"],
    "kohakumoss.training.knobs": ["KNOWN", "check"],
}

def main():
    args = argparse.ArgumentParser()
    args.add_argument("--trainer-root", type=Path, required=True)
    root = args.parse_args().trainer_root.resolve()
    if not (root / "scripts/train/moss.py").is_file():
        print(json.dumps({"compatible": False, "errors": ["Missing native entry script"]}))
        return 1
    errors = []
    for name, members in REQUIRED.items():
        try:
            mod = import_module(name)
            if not Path(getfile(mod)).resolve().is_relative_to(root):
                errors.append(f"{name} imported from a different trainer")
            for key in members:
                val = mod
                for part in key.split("."):
                    val = getattr(val, part, None)
                if val is None:
                    errors.append(f"{name}: missing {key}")
        except (ImportError, OSError, TypeError, RuntimeError) as exc:
            errors.append(f"{name}: {exc}")
    print(json.dumps({"compatible": not errors, "errors": errors}))
    return int(bool(errors))

if __name__ == "__main__":
    sys.exit(main())