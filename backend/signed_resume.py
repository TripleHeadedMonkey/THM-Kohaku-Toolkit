"""Validate explicit, non-destructive continuation of a signed recipe."""
import hashlib
import json
import re
from pathlib import Path

KEY = "signed_subject_inputs_v1"
CONTRAST = "positive_contrast_schedule_v1"
FILES = ("state.json", "trainable.safetensors", "optim.pt", "rng.0.pt")

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def input_identity(cfg, bank, plan, dataset, plan_path, masks, targets):
    # Keep the same schedule horizon; only the output identity and resume source vary.
    settings = {k: v for k, v in cfg.items() if k not in {"RUN_NAME", "RESUME", "OUTPUT_DIR"}}
    stems = {row["stem"] for row in plan}
    assets = {p.name: digest(p) for p in sorted(dataset.iterdir())
              if p.is_file() and (p.name[:-9] if p.name.endswith(".name.txt") else p.stem) in stems}
    payload = dict(config=settings, captions={k: bank[k] for k in sorted(stems) if k in bank},
                   assets=assets, weights=digest(cfg["WEIGHTS"]), plan=digest(plan_path),
                   masks=digest(masks) if masks is not None else None, targets=digest(targets) if targets is not None else None)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode("utf-8")).hexdigest()

def resume_offset(cfg, total, identity):
    arg = cfg.get("RESUME")
    if not arg:
        return 0
    source = Path(arg)
    if not source.is_absolute() or not re.fullmatch(r"step_\d{8}", source.name):
        raise ValueError("Signed resume requires an explicit absolute step checkpoint path.")
    if not all((source / f).is_file() and (source / f).stat().st_size for f in FILES):
        raise ValueError("Signed resume requires complete model, optimizer and RNG checkpoint files.")
    st = json.loads((source / "state.json").read_text(encoding="utf-8"))
    step = st.get("step")
    if (type(step) is not int or not 0 < step < total or source.name != f"step_{step:08d}"
        or st.get("samples") != step or st.get("loader", {}).get("start") != step or st.get("world") != 1):
        raise ValueError("Checkpoint does not match the pending signed update schedule.")
    if (st.get(CONTRAST) or {}).get(KEY) != identity:
        raise ValueError("Signed resume input fingerprints differ or were not recorded; use the same recipe inputs.")
    return step

def audit_summary(rows, plan, start):
    routes = [r for r in rows if r["kind"] == "route"]
    signed = [r for r in rows if r["kind"] == "signed"]
    expected = plan[start:]
    got = [(r["update"], r["stem"], r["name_only"], r["signed"]) for r in routes]
    wanted = [(r["update"], r["stem"], r["name_only"], r["signed_negative"]) for r in expected]
    if got != wanted or [r["update"] for r in signed] != [r["update"] for r in expected if r["signed_negative"]]:
        raise ValueError("Execution audit does not match the committed signed update suffix.")
    return {"route": len(routes), "signed": len(signed)}
