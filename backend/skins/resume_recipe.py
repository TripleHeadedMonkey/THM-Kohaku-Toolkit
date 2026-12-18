"""Optional strict comparison of the translated training knobs on checkpoint resume."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path

KEY='aitk_resume_recipe_v1'
CONTROL_HISTORY='aitk_resume_controls_v1'
ASSETS='aitk_resume_asset_stats_v1'
SAFE_CONTROLS={'grad_clip':'trainer.GRAD_CLIP','loss_cap':'adapter.loss_cap'}

OUTPUT_ONLY={'KEEP_LAST','CHECKPOINT_EXPORT','FINAL_CHECKPOINT','SAVE_FORMAT','LOG_EVERY','METRICS_LEVEL'}

PREVIEW_ONLY={
    'SAMPLE','SAMPLE_EVERY','SAMPLE_AT_START','SAMPLE_SHIFT','SAMPLE_PROMPTS',
    'SAMPLE_NEGATIVE','SAMPLE_SEEDS','SAMPLE_SIZE','SAMPLE_STEPS','SAMPLE_CFG',
    'SAMPLE_SKIP_LAYERS','SAMPLE_BATCH','SAMPLE_COLUMNS','EDIT_SAMPLE_IMAGES',
}


def path_value(value):
    if isinstance(value,Path):
        return str(value)
    raise TypeError(f'Cannot fingerprint {type(value).__name__}')


def resume_recipe(settings,compat):
    fingerprint={}
    # Default to guarding new training knobs as they are added. Only settings
    # that do not determine training updates are deliberately excluded.
    ignored={'OUTPUT_DIR','RUN_NAME','CACHE_DIR','RESUME','STEPS',
             'SAVE_EVERY','METRICS_EVERY','VALIDATE_EVERY','ALLOW_GROUPED_CAPTION_REASSIGN','ALLOW_RESUME_ATTENTION_CHANGE'} | PREVIEW_ONLY | OUTPUT_ONLY
    compat_ignored={'preview_format','strict_resume_recipe','resume_lr_override','resume_control_changes','adapter_export_dtype','adapter_export_style','ema_artifacts',
                    'periodic_preview_start','preview_options','validation_items_active',
                    'first_preview','preview_on_resume','official_moss_edit_preview','official_moss_edit_vision_preview',
                    'full_base_lr_resume'}
    fields=sorted(set(settings)-ignored)
    compat_fields=sorted(set(compat)-compat_ignored)
    for knobs,fields,label in ((settings,fields,'trainer'),(compat,compat_fields,'adapter')):
        for k in fields:
            if k in knobs:
                payload=json.dumps(knobs[k],sort_keys=True,separators=(',',':'),allow_nan=False,default=path_value)
                fingerprint[f'{label}.{k}']=sha256(payload.encode()).hexdigest()
    return fingerprint


class RecipeParts:
    def __init__(self,inner,recipe,strict,controls=(),assets=None,grouped_swap=None,attention_change=False):
        self.inner,self.recipe,self.strict=inner,recipe,strict
        self.controls=tuple(controls)
        self.applied=[]
        self.assets=assets
        self.grouped_swap=grouped_swap
        self.attention_change=attention_change

    def __getattr__(self,name):
        return getattr(self.inner,name)

    def current(self):
        if callable(self.recipe):
            self.recipe=self.recipe()
        return self.recipe

    def __call__(self,state):
        payload=self.inner(state)
        if self.strict:
            fields={**payload['state'],KEY:self.current()}
            if self.assets:
                fields[ASSETS]=self.assets
            if self.applied:
                fields[CONTROL_HISTORY]=self.applied
            return {**payload,'state':fields}
        return payload

    def restore(self,payload,state):
        metadata=payload.get('state',{})
        saved=metadata.get(KEY)
        if ASSETS in metadata:
            from skins.checkpoint_assets import require_same_assets
            prior=metadata[ASSETS]
            if not isinstance(prior,dict):
                raise ValueError('Saved strict checkpoint asset fingerprint is not a mapping')
            require_same_assets(prior,self.assets or {})
        if saved is not None:
            if not isinstance(saved,dict):
                raise ValueError('Saved strict resume recipe is not a mapping')
            # Older signatures included some output-only controls. Keep every
            # actual training check while allowing artifact changes.
            saved={k:v for k,v in saved.items()
                   if k not in {f'trainer.{name}' for name in PREVIEW_ONLY | OUTPUT_ONLY}}
            current=self.current()
            changed=sorted(k for k in set(saved)|set(current)
                           if k not in saved or k not in current or saved[k]!=current[k])
            permit={SAFE_CONTROLS[key]:key for key in self.controls}
            if self.attention_change:
                permit['trainer.TRAIN_ATTENTION_BACKEND']='training_attention_backend'
            grouped_key='trainer.GROUPED_CAPTION_VIEWS'
            if grouped_key in changed and self.grouped_swap is not None:
                from kohakumoss.training.grouped_checkpoint import KEY as NATIVE_GROUPED_KEY, require_same_grouped_recipe
                require_same_grouped_recipe(metadata.get(NATIVE_GROUPED_KEY), self.grouped_swap, allow_reassign=True)
                permit[grouped_key]='grouped_caption_reassign'
            blocked=[field for field in changed if field not in permit]
            if blocked:
                raise ValueError('Strict resume differs in: '+', '.join(blocked)+'. Use the saved training settings or start a new run.')
            self.applied=[permit[field] for field in changed if field in permit]
            if self.applied:
                from kohakumoss_common.log import get_logger
                get_logger(__name__).info('Explicit checkpoint control changes: '+', '.join(self.applied))
            # Keep the protection when a job toggles the checkbox off after saving.
            self.strict=True
        if saved is None and self.strict:
            raise ValueError('Checkpoint has no strict resume recipe; training settings cannot be verified. Resume without strict mode only after checking the original settings, or start a new run.')
        return self.inner.restore(payload,state)


@contextmanager
def strict_resume_recipe(entry,settings,compat):
    from skins.checkpoint_assets import fingerprint_assets
    old=entry._parts

    grouped_swap=None
    if settings.get('ALLOW_GROUPED_CAPTION_REASSIGN') is True:
        from kohakumoss.training.grouped_checkpoint import grouped_recipe
        grouped_swap=grouped_recipe(settings.get('GROUPED_CAPTION_VIEWS'), settings.get('SIZE_STEP',16))

    def parts(ctx,live,names):
        return RecipeParts(old(ctx,live,names),lambda: resume_recipe(settings,compat),bool(compat.get('strict_resume_recipe')),
                           compat.get('resume_control_changes',()),fingerprint_assets(settings),grouped_swap=grouped_swap,
                           attention_change=settings.get('ALLOW_RESUME_ATTENTION_CHANGE') is True)

    entry._parts=parts
    try:
        yield
    finally:
        entry._parts=old
