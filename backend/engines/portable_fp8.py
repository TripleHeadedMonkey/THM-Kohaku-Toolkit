"""Allow Kohaku's eager FP8-storage path on CUDA devices without FP8 GEMMs.

The native quantized-linear binder already falls back to dequantizing weight-only
FP8 linears when no hardware kernel supports the format. This compatibility shim
only relaxes the profile guard for that path; FP8 compute modes remain guarded.
"""
from contextlib import contextmanager


@contextmanager
def portable_fp8(enabled):
    if not enabled:
        yield
        return
    from kohakumoss.memory import profiles
    original = profiles.validate

    def validate(plan, trainable_base=False, inference=False, device=None):
        problems = original(plan, trainable_base, inference, device)
        if plan.base_precision == 'fp8' and not trainable_base:
            prefix = "base_precision 'fp8' needs fp8 GEMMs (sm89+), not "
            problems = [problem for problem in problems if not problem.startswith(prefix)]
        return problems

    profiles.validate = validate
    try:
        yield
    finally:
        profiles.validate = original
