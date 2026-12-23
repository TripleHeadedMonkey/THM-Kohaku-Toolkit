"""Manifest-only discovery for trusted, locally installed training components."""
import hashlib
import json
import math
import os
import re
from pathlib import Path

from skins.aitk_errors import UnsupportedSettings

KINDS = {"optimizer": "optimizers", "scheduler": "schedulers",
         "timestep": "timesteps", "weighting": "weightings", "loss": "losses",
         "caption": "captions", "dataset": "datasets", "planner": "planners", "mask": "masks", "conditioning": "conditioning", "update": "updates", "adapter": "adapters", "full_weight": "full_weights"}
NAME = re.compile(r"custom_[a-z][a-z0-9_]{0,47}\Z")
FIELD = re.compile(r"[a-z][a-z0-9_]{0,47}\Z")
RESERVED = {"component_sha256", "lr", "betas", "eps", "weight_decay", "device",
            "groups", "params", "mode", "start", "end", "warmup", "value",
            "min_value", "init_value", "step_size", "fused", "name", "masked", "token_mse", "path", "txt_as", "template", "source",
            "catalog", "geometry", "seed", "flip", "caption_variants", "text_len", "batching", "overlong",
            "max_tokens", "max_samples", "batch_size", "balance", "reference_tokens"}

def is_custom(name):
    return isinstance(name, str) and name.startswith("custom_")

def component_root():
    value = os.environ.get("KOHAKU_CUSTOM_COMPONENTS", "").strip()
    if value:
        root = Path(value).expanduser()
        if not root.is_absolute():
            raise UnsupportedSettings("KOHAKU_CUSTOM_COMPONENTS must be an absolute host directory")
        return root
    return Path(__file__).resolve().parents[1] / "custom_components"

def _linked(path):
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()

def _value(field, spec, value):
    kind = spec["type"]
    if kind == "integer":
        ok = type(value) is int
    elif kind == "number":
        ok = type(value) in (int, float) and math.isfinite(value)
    elif kind == "boolean":
        ok = type(value) is bool
    elif kind == "text":
        ok = isinstance(value,str) and len(value)<=4096
    else:
        ok = isinstance(value, str) and value in spec["choices"]
    if not ok or ("min" in spec and value < spec["min"]) or ("max" in spec and value > spec["max"]):
        raise UnsupportedSettings(f"Invalid custom component setting: {field}")
    return value

def read_component(kind, name, *, root=None):
    if kind not in KINDS or not isinstance(name, str) or not NAME.fullmatch(name):
        raise UnsupportedSettings("Invalid custom component name or kind")
    root = component_root() if root is None else Path(root)
    group, folder = root / KINDS[kind], root / KINDS[kind] / name
    manifest, source = folder / "component.json", folder / "implementation.py"
    if any(_linked(p) for p in (root, group, folder, manifest, source)):
        raise UnsupportedSettings(f"Custom component {name} must not use symbolic links or junctions")
    try:
        if manifest.stat().st_size > 65536 or source.stat().st_size > 1048576:
            raise ValueError("component file exceeds size limit")
        raw, code = manifest.read_bytes(), source.read_bytes()
        spec = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise UnsupportedSettings(f"Cannot read custom {kind} {name}: {exc}") from exc
    if (not isinstance(spec, dict) or set(spec) - {"api", "name", "kind", "label", "description", "fields", "state_bytes"}
            or type(spec.get("api")) is not int or spec["api"] != 1 or spec.get("name") != name or spec.get("kind") != kind
            or not isinstance(spec.get("label"), str) or not 0 < len(spec["label"]) <= 100
            or not isinstance(spec.get("description", ""), str)):
        raise UnsupportedSettings(f"Invalid v1 manifest for {name}")
    if kind == "optimizer":
        if type(spec.get("state_bytes")) is not int or not 0 <= spec["state_bytes"] <= 64:
            raise UnsupportedSettings(f"{name} needs state_bytes between 0 and 64")
    elif "state_bytes" in spec:
        raise UnsupportedSettings("Only optimizer manifests have state_bytes")
    fields = spec.get("fields")
    if not isinstance(fields, dict) or len(fields) > 32:
        raise UnsupportedSettings("Custom fields must be an object of at most 32 entries")
    for field, rule in fields.items():
        if (not isinstance(field,str) or not FIELD.fullmatch(field) or field in RESERVED or
                (kind=="adapter" and field in {"lora_name","org_module","lora_dim","alpha","dropout","rank_dropout",
                  "module_dropout","multiplier","network_module","use_tucker","bypass_mode","weight_decompose",
                  "wd_on_out","rescaled","train_norm","conv_lora_dim","conv_alpha","use_scalar","rs_lora"}) or
                not isinstance(rule,dict) or set(rule) - {"type","label","default","min","max","choices"} or
                rule.get("type") not in ("number","integer","boolean","choice","text") or
                not isinstance(rule.get("label"),str) or "default" not in rule):
            raise UnsupportedSettings(f"Invalid manifest field: {field}")
        if rule["type"] == "choice":
            choices=rule.get("choices")
            if not isinstance(choices,list) or not choices or not all(isinstance(v,str) for v in choices):
                raise UnsupportedSettings(f"Invalid choices for {field}")
        elif "choices" in rule:
            raise UnsupportedSettings(f"Unexpected choices for {field}")
        if any(k in rule for k in ("min","max")):
            if rule["type"] not in ("integer","number") or any(k in rule and
                    (type(rule[k]) not in (int,float) or not math.isfinite(rule[k])) for k in ("min","max")):
                raise UnsupportedSettings(f"Invalid bounds for {field}")
            if rule.get("min", -math.inf)>rule.get("max", math.inf):
                raise UnsupportedSettings(f"Reversed bounds for {field}")
        _value(field,rule,rule["default"])
    spec["sha256"] = hashlib.sha256(hashlib.sha256(raw).digest()+hashlib.sha256(code).digest()).hexdigest()
    return spec, code, source

def custom_settings(kind, name, supplied, *, root=None):
    spec, _, _ = read_component(kind, name, root=root)
    if not isinstance(supplied, dict) or set(supplied)-set(spec["fields"])-{"component_sha256"}:
        raise UnsupportedSettings(f"Unknown custom {kind} settings for {name}")
    if "component_sha256" in supplied and supplied["component_sha256"]!=spec["sha256"]:
        raise UnsupportedSettings(f"Custom {kind} {name} changed since selection; refresh and explicitly select its new version")
    return {**{field: _value(field, rule, supplied.get(field, rule["default"]))
               for field, rule in spec["fields"].items()}, "component_sha256": spec["sha256"]}

def catalog(root=None):
    root = component_root() if root is None else Path(root)
    components, errors = [], []
    for kind, group in KINDS.items():
        folder = root/group
        if _linked(root) or _linked(folder):
            errors.append(f"Custom {kind} folder must not be a link")
            continue
        if not folder.is_dir():
            continue
        for child in sorted(folder.iterdir()):
            if not NAME.fullmatch(child.name):
                continue
            try:
                spec, _, _ = read_component(kind, child.name, root=root)
                components.append(spec)
            except UnsupportedSettings as exc:
                errors.append(str(exc))
    return {"components":components, "errors":errors}

if __name__ == "__main__":
    print(json.dumps(catalog(), ensure_ascii=True))
