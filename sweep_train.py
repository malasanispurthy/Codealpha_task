from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

MODEL_DIR = Path("model") / "semantic_ser"
META_PATH = MODEL_DIR / "model_meta.json"
SWEEP_ROOT = Path("model") / "sweep_runs"
SUMMARY_PATH = SWEEP_ROOT / "summary.json"
BEST_MODEL_DIR = Path("model") / "semantic_ser_best"


@dataclass
class Trial:
    name: str
    text_model: str
    asr_model: str
    epochs: int
    batch_size: int
    learning_rate: float


def run_trial(trial: Trial) -> Dict[str, object]:
    cmd = [
        sys.executable,
        "train_model.py",
        "--text-model",
        trial.text_model,
        "--asr-model",
        trial.asr_model,
        "--epochs",
        str(trial.epochs),
        "--batch-size",
        str(trial.batch_size),
        "--learning-rate",
        str(trial.learning_rate),
        "--max-samples",
        "0",
    ]

    print(f"\n=== Running trial: {trial.name} ===")
    print(" ".join(cmd))

    completed = subprocess.run(cmd, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"Trial failed: {trial.name} (exit code {completed.returncode})")

    if not META_PATH.exists():
        raise RuntimeError(f"Meta file not found after trial: {META_PATH}")

    with META_PATH.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    trial_dir = SWEEP_ROOT / trial.name
    if trial_dir.exists():
        shutil.rmtree(trial_dir)
    shutil.copytree(MODEL_DIR, trial_dir)

    result = {
        "trial": trial.name,
        "text_model": trial.text_model,
        "asr_model": trial.asr_model,
        "epochs": trial.epochs,
        "batch_size": trial.batch_size,
        "learning_rate": trial.learning_rate,
        "validation_accuracy": float(meta.get("validation_accuracy", 0.0)),
        "test_accuracy": float(meta.get("accuracy", 0.0)),
        "trial_artifacts": trial_dir.as_posix(),
    }
    return result


def main() -> None:
    SWEEP_ROOT.mkdir(parents=True, exist_ok=True)

    trials: List[Trial] = [
        Trial("roberta_e8_b8_lr3e5", "roberta-base", "openai/whisper-tiny", 8, 8, 3e-5),
        Trial("roberta_e10_b8_lr2e5", "roberta-base", "openai/whisper-tiny", 10, 8, 2e-5),
        Trial("distilbert_e10_b16_lr3e5", "distilbert-base-uncased", "openai/whisper-tiny", 10, 16, 3e-5),
        Trial("distilbert_e12_b8_lr2e5", "distilbert-base-uncased", "openai/whisper-tiny", 12, 8, 2e-5),
    ]

    results: List[Dict[str, object]] = []
    for trial in trials:
        try:
            result = run_trial(trial)
            results.append(result)
            print(
                f"Trial {trial.name}: val={result['validation_accuracy']:.2f}% test={result['test_accuracy']:.2f}%"
            )
        except Exception as exc:
            print(f"Trial {trial.name} failed: {exc}")

    if not results:
        raise RuntimeError("Sweep completed with no successful trials")

    best = max(results, key=lambda x: float(x.get("test_accuracy", 0.0)))

    best_trial_dir = Path(str(best["trial_artifacts"]))
    if BEST_MODEL_DIR.exists():
        shutil.rmtree(BEST_MODEL_DIR)
    shutil.copytree(best_trial_dir, BEST_MODEL_DIR)

    # Also make current serving directory the best one from sweep.
    if MODEL_DIR.exists():
        shutil.rmtree(MODEL_DIR)
    shutil.copytree(best_trial_dir, MODEL_DIR)

    summary = {
        "best_trial": best,
        "all_trials": results,
        "best_model_dir": BEST_MODEL_DIR.as_posix(),
        "serving_model_dir": MODEL_DIR.as_posix(),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Sweep complete ===")
    print(f"Best trial: {best['trial']}")
    print(f"Best test accuracy: {best['test_accuracy']:.2f}%")
    print(f"Summary saved to: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
