"""Scoped checkpoint recipe hook. Preserve v1 metadata for existing checkpoints."""
from signed_resume import KEY as RESUME_KEY


def checkpoint_recipe_hook(recipe, sha, plan_path, identity_hash, target_manifest, c):
 # These v1 keys/values are legacy checkpoint protocol, not feature settings.
 # The signed input identity includes the real job schedule.
 def identity(self):
  return (recipe(self) or {})|{'lovecraft_subject_schedule':sha(plan_path), RESUME_KEY:identity_hash,
          'signed_targets_manifest':sha(target_manifest) if target_manifest is not None else None,
          'caption_mapping':('full 40; rotate action/scene 20; rotate form/mode 40; verified name-only slots' if c.get('CAPTION_PRIORITY_SCHEDULE') else 'native ordinary captions; exact captions for scheduled slots')}
 return identity
