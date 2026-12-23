"""Translate selected dataset-local and job-wide data components, not their code."""
from custom_components import is_custom, custom_settings
from skins.aitk_errors import UnsupportedSettings


def apply_dataset_components(raw, translated, errors, *, priority_requested, edit_mode):
    for kind,field,params in (
        ("dataset","dataset_component","dataset_component_params"),
        ("caption","caption_component","caption_component_params"),
    ):
        name=raw.get(field)
        supplied=raw.get(params)
        if name is None:
            if supplied:
                errors.append(f"Custom {kind} settings require a selected component")
            continue
        if not is_custom(name):
            errors.append(f"Choose a custom {kind} component or leave it unset")
            continue
        if edit_mode or priority_requested:
            errors.append(f"Custom {kind} components require ordinary folder captions without Edit or caption priority")
            continue
        try:
            options=custom_settings(kind,name,supplied or {})
        except UnsupportedSettings as exc:
            errors.append(str(exc))
            continue
        if kind=="dataset":
            if translated.get("source")!="folder":
                errors.append("Custom dataset source replaces the native ordinary folder source; it cannot replace another specialized source")
            else:
                translated.update(source=name,**options)
        elif "caption" in translated:
            errors.append("Custom caption template replaces fallback, trigger and tag-processing templates; configure those inside the component if needed")
        else:
            translated["caption"]={"template":name,**options}


def apply_planner_component(train,draft,errors):
    name=train.get("planner_component")
    supplied=train.get("planner_component_params")
    if name is None:
        if supplied:
            errors.append("Custom planner settings require a selected custom planner")
        return
    if not is_custom(name):
        errors.append("Choose a custom planner or leave it unset")
        return
    if draft.get("PLANNER_KWARGS") or draft.get("RESOLUTION_MODE","resize")!="resize":
        errors.append("Custom planner replaces the standard native planner; do not also select a specialized dataset grid")
        return
    try:
        options=custom_settings("planner",name,supplied or {})
    except UnsupportedSettings as exc:
        errors.append(str(exc))
        return
    draft.update(RESOLUTION_MODE=name,PLANNER_KWARGS=options)


def selected_data_components(raw_train,datasets):
    return bool(is_custom(raw_train.get("planner_component")) or any(
        is_custom(d.get(field)) for d in datasets for field in ("dataset_component","caption_component")))
