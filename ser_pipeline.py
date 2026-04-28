from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import numpy as np

TARGET_SR = 16000
EMOTIONS = ["happy", "sad", "angry", "fear", "surprise", "neutral", "disgust"]


def load_audio_bytes(audio_bytes: bytes, sr: int = TARGET_SR) -> Tuple[np.ndarray, int]:
    y, out_sr = librosa.load(io.BytesIO(audio_bytes), sr=sr, mono=True)
    if y.size == 0:
        raise ValueError("No audio content found")
    return y, out_sr


def preprocess_audio(y: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    if y.size == 0:
        return y

    # Pre-emphasis reduces low-frequency bias and improves ASR/acoustic stability.
    y = librosa.effects.preemphasis(y)

    # Keep only voiced segments (simple VAD-like segmentation using energy threshold).
    intervals = librosa.effects.split(y, top_db=30)
    if len(intervals) > 0:
        y = np.concatenate([y[start:end] for start, end in intervals])

    y, _ = librosa.effects.trim(y, top_db=25)
    if y.size == 0:
        return y

    # Volume normalization.
    y = librosa.util.normalize(y)
    return y.astype(np.float32)


def extract_acoustic_features(y: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    y = preprocess_audio(y, sr)
    if y.size == 0:
        raise ValueError("Audio signal is empty after preprocessing")

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
    rms = librosa.feature.rms(y=y)

    feat = np.concatenate(
        [
            np.mean(mfcc, axis=1),
            np.std(mfcc, axis=1),
            np.mean(chroma, axis=1),
            np.std(chroma, axis=1),
            np.mean(mel, axis=1),
            np.std(mel, axis=1),
            np.array([float(np.mean(rms)), float(np.std(rms))], dtype=np.float32),
        ],
        axis=0,
    )
    return feat.astype(np.float32)


def get_asr_pipeline(model_name: str = "openai/whisper-small"):
    # Lazy import to keep app startup fast if semantic model is not available.
    from transformers import pipeline

    device = -1
    try:
        import torch

        if torch.cuda.is_available():
            device = 0
    except Exception:
        device = -1

    return pipeline(
        task="automatic-speech-recognition",
        model=model_name,
        chunk_length_s=30,
        device=device,
    )


def transcribe_audio(asr_pipe, y: np.ndarray, sr: int = TARGET_SR) -> str:
    y = preprocess_audio(y, sr)
    if y.size == 0:
        return ""

    result = asr_pipe({"array": y, "sampling_rate": sr})
    if isinstance(result, dict):
        text = str(result.get("text", "")).strip()
        return text
    return str(result).strip()


def save_json(path: Path, data: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_json(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
        return {}
    except Exception:
        return {}


def safe_softmax(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr)
    exps = np.exp(shifted)
    denom = np.sum(exps)
    if not np.isfinite(denom) or denom <= 0:
        return np.ones_like(arr, dtype=np.float64) / float(arr.shape[0])
    return exps / denom


def normalize_probs(probs: np.ndarray) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    arr = np.clip(arr, 1e-9, None)
    s = arr.sum()
    if not np.isfinite(s) or s <= 0:
        return np.ones_like(arr, dtype=np.float64) / float(arr.shape[0])
    return arr / s


def empty_probability_map() -> Dict[str, float]:
    return {emotion: 0.0 for emotion in EMOTIONS}
