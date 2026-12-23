"""Run the published CPU regression tests; never start a queue or load model weights."""
from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BASIC = (
    "test_core.py", "test_plugins.py", "test_job_store.py",
    "test_checkpoint_assets.py", "test_compile_profile.py",
    "test_native_location.py", "test_host_settings.py", "test_preview_options.py",
    "test_aitk_asset_resolver.py", "test_moss_starter_assets.py", "test_ui_launcher.py", "test_aitk_outputs.py",
    "test_kohaku_features.py", "test_detector_environment.py", "test_contrast_schedule_bridge.py", "test_timestep_config.py", "test_aitk_schedule_config.py",
)
RUNTIME = (
    "test_offloading.py", "test_aitk_bridge.py", "test_ai_element_boost.py", "test_arc_edit.py", "test_isolated_profile_acceptance.py",
    "test_stock_weight_only_int8.py", "test_resume_recipe.py", "test_validation_items.py",
    "test_caption_source.py", "test_caption_priority_trigger.py", "test_caption_fallback.py",
    "test_dataset_resolutions.py", "test_preview_schedule.py", "test_custom_components.py", "test_scheduled_hooks.py",
)

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", action="store_true",
                        help="Also run CPU cases requiring the pinned KohakuMossTrainer environment.")
    args = parser.parse_args()
    checks = BASIC + (RUNTIME if args.runtime else ())
    failed = []
    with TemporaryDirectory(prefix="thm-kohaku-tests-") as folder:
        for case in checks:
            flags = ["-B"] if case in RUNTIME else ["-B", "-S"]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                       TRANSFORMERS_OFFLINE="1", HF_HOME=str(Path(folder) / "hf"),
                       TORCH_HOME=str(Path(folder) / "torch"), TMP=folder, TEMP=folder,
                       TMPDIR=folder, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
            for key in ("PYTHONPATH", "PYTHONHOME"):
                env.pop(key, None)
            cmd = [sys.executable, *flags, str(HERE / "run_isolated_cpu_suite.py"), "--case", case]
            try:
                result = subprocess.run(cmd, cwd=folder, env=env, timeout=120,
                                        capture_output=True, text=True, encoding="utf-8", errors="replace")
            except subprocess.TimeoutExpired:
                failed.append(case)
                print(f"FAIL {case}: timed out", flush=True)
                continue
            if result.returncode == 0 and "CPU_CASE_RESULT=" in result.stdout:
                print(f"PASS {case}", flush=True)
            else:
                failed.append(case)
                print(f"FAIL {case}\n{result.stdout}{result.stderr}", flush=True)
    print(f"{len(checks) - len(failed)}/{len(checks)} Python test modules passed.")
    return int(bool(failed))

if __name__ == "__main__":
    raise SystemExit(main())
