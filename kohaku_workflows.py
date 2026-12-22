"""Read-only workflow decisions for the local Toolkit. No queue or trainer calls."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
CATALOG = Path(__file__).with_name("workflow_options.json")
SCHEMA = "kohaku.workflow-options.v1"


def get_catalog():
    return json.loads(CATALOG.read_text(encoding="utf-8"))


def skill_path(workflow):
    return f".agents/skills/kohaku-{workflow}/SKILL.md"


def options_for(catalog, workflow):
    card = catalog[workflow]
    return {"id": workflow, "skill": skill_path(workflow), **card}


def response(catalog, action, workflow=None, choice=None):
    value = {"schema": SCHEMA, "action": action, "read_only": True}
    if action == "list":
        value["workflows"] = [
            {"id": k, "label": v["label"], "skill": skill_path(k)}
            for k, v in catalog.items()
        ]
    else:
        value["workflow"] = options_for(catalog, workflow)
    if action == "recommend":
        balance = catalog[workflow]["simple"]
        if balance["choice"] is None:
            return {**value, "selected": None, "mode": "simple",
                    "status": "needs_scope", "next": balance["reason"]}
        value = response(catalog, "plan", workflow, balance["choice"])
        value.update(action="recommend", mode="simple", reason=balance["reason"],
                     next="Use the linked skill and normal checks. If the user already requested execution, "
                          "proceed without routine optional questions. Stop for an unmet prerequisite, "
                          "an unsupported workflow, or unresolved scope. Never change the stated goal.")
        return value
    if action == "plan":
        selected = next((o for o in value["workflow"]["options"] if o["id"] == choice), None)
        if selected is None:
            raise ValueError(f"Unknown option {choice!r} for {workflow!r}")
        value["selected"] = selected
        value["next"] = (
            "Not runnable in this release; explain the gap before offering a supported alternative."
            if selected["status"] == "planned"
            else "Read the linked skill, verify prerequisites and preview or validate before changing anything."
        )
        value["runtime_estimate"] = None
    return value


def show(value):
    action = value["action"]
    if action == "list":
        for idx, item in enumerate(value["workflows"], 1):
            print(f'{idx:2}. {item["label"]} ({item["id"]})')
        return
    workflow = value["workflow"]
    print(f'\n{workflow["label"]}')
    if action == "describe":
        print(workflow["prompt"])
    options = [value["selected"]] if action in {"plan", "recommend"} and value.get("selected") else ([] if action == "recommend" else workflow["options"])
    for idx, item in enumerate(options, 1):
        print(f'{idx}. {item["label"]} [{item["status"]}]')
        print(f'   What changes: {item["effect"]}')
        print(f'   Time: {item["time"]}')
        print(f'   Trade-off: {item["tradeoff"]}')
        if item["needs"]:
            print(f'   Needs: {item["needs"]}')
    print(f'Skill: {workflow["skill"]}')
    if action in {"plan", "recommend"}:
        if value.get("reason"):
            print(f'Why this choice: {value["reason"]}')
        print(value["next"])
        print("Nothing was changed or queued.")


def choose(prompt, keys):
    while True:
        try:
            raw = input(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return "quit"
        if raw in {"back", "quit"} or raw in keys:
            return raw
        if raw.isdecimal() and len(raw) <= 4 and 1 <= int(raw) <= len(keys):
            return keys[int(raw) - 1]
        print("Use a number, an option ID, 'back', or 'quit'.")


def guide(catalog):
    print("Kohaku run guide. Explore without changing a job.")
    while True:
        print("\n1. Simple: a balanced default, no routine settings questions.")
        print("2. Advanced: compare options and walk through the settings.")
        mode = choose("Choose Simple or Advanced (or quit): ", ["simple", "advanced"])
        if mode == "quit":
            return
        if mode == "back":
            continue
        while True:
            show(response(catalog, "list"))
            workflow = choose("Choose a workflow (or back/quit): ", list(catalog))
            if workflow == "quit":
                return
            if workflow == "back":
                break
            if mode == "simple":
                show(response(catalog, "recommend", workflow))
                continue
            while True:
                value = response(catalog, "describe", workflow)
                show(value)
                selected = choose("Choose an option (or back/quit): ", [o["id"] for o in value["workflow"]["options"]])
                if selected == "quit":
                    return
                if selected == "back":
                    break
                plan = response(catalog, "plan", workflow, selected)
                answers = {}
                if plan["selected"]["status"] != "planned":
                    for question in value["workflow"]["questions"]:
                        print(f'{question["label"]}: {question["prompt"]}')
                        try:
                            answer = input("Answer (Enter to defer, back/quit): ").strip()
                        except (EOFError, KeyboardInterrupt):
                            return
                        if answer.lower() in {"back", "quit"}:
                            if answer.lower() == "quit":
                                return
                            break
                        answers[question["label"]] = answer or "(deferred)"
                    else:
                        show(plan)
                        for label, answer in answers.items():
                            print(f"  {label}: {answer}")
                        continue
                    continue
                show(plan)


def main(argv=None):
    catalog = get_catalog()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("text", "json"), default="text")
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("list", "guide", "describe", "plan", "recommend"):
        cmd = commands.add_parser(action)
        if action in ("describe", "plan", "recommend"):
            cmd.add_argument("workflow", choices=tuple(catalog))
        if action == "plan":
            cmd.add_argument("choice")
    args = parser.parse_args(argv)
    if args.action == "guide":
        if args.format == "json":
            parser.error("guide is interactive; use list, describe, recommend, or plan for JSON")
        guide(catalog)
        return
    try:
        value = response(catalog, args.action, getattr(args, "workflow", None), getattr(args, "choice", None))
    except ValueError as exc:
        parser.error(str(exc))
    if args.format == "json":
        print(json.dumps(value, ensure_ascii=True, indent=2))
    else:
        show(value)


if __name__ == "__main__":
    main()
