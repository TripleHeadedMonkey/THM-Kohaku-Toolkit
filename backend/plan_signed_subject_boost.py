"""Create a signed-subject update plan with the native trainer's actual image order."""
import argparse
import json
from pathlib import Path
import random
import re

from run_signed_subject_boost import preflight, read

def build_slots(stems, bank, *, names, signed, overlap, seed):
    slots = []
    if min(names, signed, overlap) < 0 or not names >= overlap <= signed:
        raise ValueError("Name-only, signed and overlap counts do not form a valid schedule")
    for index, stem in enumerate(stems, 1):
        if stem not in bank:
            raise ValueError(f"Missing caption-bank record for {stem}")
        slots.append(dict(update=index, stem=stem, name_only=False, signed_negative=False))
    rng = random.Random(seed)
    eligible = [i for i, row in enumerate(slots)
                if re.fullmatch(r"/@[a-z0-9_]+/\s*", bank[row["stem"]].get("name") or "")]
    if names > len(eligible) or signed - overlap > len(slots) - names:
        raise ValueError("Not enough eligible updates for the requested name-only or signed counts")
    named = set(rng.sample(eligible, names))
    negative = set(rng.sample(sorted(named), overlap))
    negative.update(rng.sample([i for i in range(len(slots)) if i not in named], signed - overlap))
    for i, row in enumerate(slots):
        row.update(name_only=i in named, signed_negative=i in negative)
    return slots

def train_order(knobs, steps):
    import torch
    from kohakumoss.training import entry
    _, _, loader = entry._data(knobs, entry.layout_of(knobs), 0, 1, torch.device("cpu"))
    ds = loader.dataset
    for i in range(steps):
        item, = ds.planner.plan(i, 0, 1).items
        yield Path(ds.catalog[item.row_id].locator).stem

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "caption-bank", "output"):
        p.add_argument("--"+key, required=True, type=Path)
    p.add_argument("--name-only", default=0, type=int, help="Number of name-only updates")
    p.add_argument("--signed", default=0, type=int, help="Number of signed-loss updates")
    p.add_argument("--overlap", default=0, type=int, help="Signed updates that are also name-only")
    p.add_argument("--seed", default=0, type=int)
    a = p.parse_args()
    if a.output.exists():
        p.error("Output plan already exists; choose a different path")
    from kohakumoss.training.knobs import check
    from subject_boost_runtime import validate_subject_boost_config
    cfg = read(a.config)
    dataset = Path(cfg["DATASETS"][0]["path"]).resolve(strict=True)
    validate_subject_boost_config(cfg, dataset)
    if cfg.get("RESUME") or cfg.get("INIT_FROM") or not 0 <= a.signed <= cfg["STEPS"] or not (a.signed or a.name_only):
        p.error("Generate a plan for a fresh run with at least one name-only or signed update")
    bank = {q.stem: read(q) for q in a.caption_bank.glob("*.json")}
    slots = build_slots(train_order(check(cfg.copy()), cfg["STEPS"]), bank, names=a.name_only,
                        signed=a.signed, overlap=a.overlap, seed=a.seed)
    preflight(cfg, bank, slots)
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(slots, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"Created plan for {len(slots)} updates; no training or rendering started.")

if __name__ == "__main__":
    main()
