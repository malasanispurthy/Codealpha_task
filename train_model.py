from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import librosa
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from ser_pipeline import EMOTIONS, TARGET_SR, extract_acoustic_features, get_asr_pipeline, save_json, transcribe_audio

RAVDESS_ROOT = Path("data/raw/ravdess")
EMODB_ROOT = Path("data/raw/emodb/wav")
MODEL_DIR = Path("model") / "semantic_ser"
TEXT_MODEL_DIR = MODEL_DIR / "bert_emotion_model"
TOKENIZER_DIR = MODEL_DIR / "bert_tokenizer"
ACOUSTIC_MODEL_PATH = MODEL_DIR / "acoustic_model.pkl"
FUSION_MODEL_PATH = MODEL_DIR / "fusion_model.pkl"
LABEL_ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"
META_PATH = MODEL_DIR / "model_meta.json"
TRANSCRIPT_CACHE_PATH = MODEL_DIR / "transcript_cache.json"

RAVDESS_MAP = {
    "01": "neutral",
    "02": "neutral",  # calm -> neutral for 7-class target schema
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
    "08": "surprise",
}

EMODB_MAP = {
    "W": "angry",
    "L": "neutral",  # boredom -> neutral
    "E": "disgust",
    "A": "fear",
    "F": "happy",
    "T": "sad",
    "N": "neutral",
}


class TextEmotionDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 128) -> None:
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding=False,
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in encoded.items()}
        item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return item


class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights: Optional[torch.Tensor] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        outputs = model(**inputs)

        if labels is None or self.class_weights is None:
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs.loss
            return (loss, outputs) if return_outputs else loss

        logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
        loss_fct = nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def label_from_ravdess(path: Path) -> Optional[str]:
    parts = path.stem.split("-")
    if len(parts) < 3:
        return None
    return RAVDESS_MAP.get(parts[2])


def label_from_emodb(path: Path) -> Optional[str]:
    match = re.match(r"^\d{2}[ab]\d{2}([A-Z])[a-z]$", path.stem)
    if not match:
        return None
    return EMODB_MAP.get(match.group(1))


def collect_file_records() -> List[Dict[str, object]]:
    if not RAVDESS_ROOT.exists():
        raise FileNotFoundError(f"RAVDESS path not found: {RAVDESS_ROOT}")
    if not EMODB_ROOT.exists():
        raise FileNotFoundError(f"EMO-DB path not found: {EMODB_ROOT}")

    records: List[Dict[str, object]] = []

    for wav in sorted(RAVDESS_ROOT.rglob("*.wav")):
        label = label_from_ravdess(wav)
        if label in EMOTIONS:
            records.append({"path": wav.as_posix(), "label": label, "dataset": "RAVDESS"})

    for wav in sorted(EMODB_ROOT.rglob("*.wav")):
        label = label_from_emodb(wav)
        if label in EMOTIONS:
            records.append({"path": wav.as_posix(), "label": label, "dataset": "EMO-DB"})

    if not records:
        raise RuntimeError("No valid audio samples found from RAVDESS/EMO-DB")
    return records


def limit_records(records: List[Dict[str, object]], max_samples: int, seed: int) -> List[Dict[str, object]]:
    if max_samples <= 0 or len(records) <= max_samples:
        return records

    grouped: Dict[str, List[Dict[str, object]]] = {emotion: [] for emotion in EMOTIONS}
    for rec in records:
        label = str(rec.get("label", "")).lower()
        if label in grouped:
            grouped[label].append(rec)

    rng = random.Random(seed)
    for emotion in EMOTIONS:
        rng.shuffle(grouped[emotion])

    # Keep class balance as much as possible by round-robin sampling.
    selected: List[Dict[str, object]] = []
    pointers = {emotion: 0 for emotion in EMOTIONS}
    while len(selected) < max_samples:
        added_any = False
        for emotion in EMOTIONS:
            idx = pointers[emotion]
            if idx < len(grouped[emotion]):
                selected.append(grouped[emotion][idx])
                pointers[emotion] += 1
                added_any = True
                if len(selected) >= max_samples:
                    break
        if not added_any:
            break

    return selected


def load_transcript_cache() -> Dict[str, str]:
    if not TRANSCRIPT_CACHE_PATH.exists():
        return {}
    try:
        data = json.loads(TRANSCRIPT_CACHE_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items()}
    except Exception:
        return {}
    return {}


def save_transcript_cache(cache: Dict[str, str]) -> None:
    TRANSCRIPT_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    TRANSCRIPT_CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def build_features(records: List[Dict[str, object]], asr_model: str) -> Dict[str, object]:
    asr = get_asr_pipeline(asr_model)
    cache = load_transcript_cache()

    acoustic_feats: List[np.ndarray] = []
    transcripts: List[str] = []
    labels: List[str] = []
    used_records: List[Dict[str, object]] = []

    total = len(records)
    for i, rec in enumerate(records, start=1):
        path = Path(str(rec["path"]))
        try:
            y, sr = librosa.load(path.as_posix(), sr=TARGET_SR, mono=True)
            feature = extract_acoustic_features(y, sr)

            cache_key = path.as_posix()
            transcript = cache.get(cache_key, "").strip()
            if not transcript:
                transcript = transcribe_audio(asr, y, sr)
                cache[cache_key] = transcript

            transcript = transcript.strip() or "[unintelligible speech]"

            acoustic_feats.append(feature)
            transcripts.append(transcript)
            labels.append(str(rec["label"]))
            used_records.append(rec)

            if i % 50 == 0 or i == total:
                print(f"Processed {i}/{total} audio files...")
        except Exception:
            continue

    save_transcript_cache(cache)

    if not acoustic_feats:
        raise RuntimeError("No valid training samples after feature extraction/transcription")

    return {
        "x_acoustic": np.asarray(acoustic_feats, dtype=np.float32),
        "texts": transcripts,
        "labels": np.asarray(labels),
        "records": used_records,
    }


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="weighted", zero_division=0)
    return {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def predict_text_probs(model, tokenizer, texts: List[str], batch_size: int = 16) -> np.ndarray:
    model.eval()
    probs: List[np.ndarray] = []

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            encoded = tokenizer(chunk, truncation=True, padding=True, max_length=128, return_tensors="pt")
            outputs = model(**encoded)
            logits = outputs.logits.detach().cpu().numpy()
            exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
            chunk_probs = exp / np.sum(exp, axis=1, keepdims=True)
            probs.append(chunk_probs.astype(np.float32))

    return np.vstack(probs)


def select_best_model(
    candidates: List[Tuple[str, object]],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> Tuple[str, object, float, float]:
    best_name = ""
    best_model = None
    best_score = -1.0
    best_f1 = -1.0

    for name, model in candidates:
        print(f"Training {name}...")
        model.fit(x_train, y_train)
        predictions = model.predict(x_val)
        score = accuracy_score(y_val, predictions)
        _, _, f1, _ = precision_recall_fscore_support(y_val, predictions, average="weighted", zero_division=0)
        print(f"  {name} validation accuracy: {score * 100:.2f}% | weighted F1: {f1:.4f}")

        if score > best_score or (score == best_score and f1 > best_f1):
            best_name = name
            best_model = model
            best_score = score
            best_f1 = f1

    if best_model is None:
        raise RuntimeError("No candidate model could be trained")

    print(f"Selected best model: {best_name} ({best_score * 100:.2f}% validation accuracy)")
    return best_name, best_model, best_score, best_f1


def train(args: argparse.Namespace) -> None:
    print("Collecting dataset records from RAVDESS and EMO-DB...")
    records = collect_file_records()
    records = limit_records(records, max_samples=args.max_samples, seed=args.seed)
    print(f"Using {len(records)} audio samples for this run")

    print(f"Extracting acoustic features and Whisper transcripts with {args.asr_model}...")
    prepared = build_features(records, asr_model=args.asr_model)
    x_acoustic = prepared["x_acoustic"]
    texts = prepared["texts"]
    labels = prepared["labels"]

    counts = Counter(labels.tolist())
    print("Class distribution:")
    for emotion in EMOTIONS:
        print(f"  {emotion:8s}: {counts.get(emotion, 0)}")

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(labels)

    idx = np.arange(len(y))
    train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)
    train_idx, val_idx = train_test_split(train_idx, test_size=0.2, random_state=42, stratify=y[train_idx])

    tokenizer = AutoTokenizer.from_pretrained(args.text_model)
    text_model = AutoModelForSequenceClassification.from_pretrained(
        args.text_model,
        num_labels=len(label_encoder.classes_),
    )

    train_dataset = TextEmotionDataset([texts[i] for i in train_idx], [int(y[i]) for i in train_idx], tokenizer)
    val_dataset = TextEmotionDataset([texts[i] for i in val_idx], [int(y[i]) for i in val_idx], tokenizer)

    training_args = TrainingArguments(
        output_dir=(MODEL_DIR / "trainer_output").as_posix(),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1",
        greater_is_better=True,
        logging_steps=50,
        report_to="none",
        save_total_limit=1,
        seed=args.seed,
        data_seed=args.seed,
    )

    class_weights = None
    trainer_cls = Trainer
    trainer_kwargs: Dict[str, object] = {}

    if args.use_class_weights:
        train_counts = np.bincount(y[train_idx], minlength=len(label_encoder.classes_)).astype(np.float64)
        train_counts = np.clip(train_counts, 1.0, None)
        class_weights_np = train_counts.sum() / (len(train_counts) * train_counts)
        class_weights = torch.tensor(class_weights_np, dtype=torch.float32)

        print("Text class weights:")
        for index, class_name in enumerate(label_encoder.classes_):
            print(f"  {class_name:8s}: {class_weights_np[index]:.4f}")

        trainer_cls = WeightedTrainer
        trainer_kwargs["class_weights"] = class_weights

    trainer = trainer_cls(
        model=text_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        **trainer_kwargs,
    )

    print("Training semantic text model (DistilBERT/RoBERTa class)...")
    trainer.train()

    text_model = trainer.model
    text_probs_train = predict_text_probs(text_model, tokenizer, [texts[i] for i in train_idx])
    text_probs_val = predict_text_probs(text_model, tokenizer, [texts[i] for i in val_idx])
    text_probs_test = predict_text_probs(text_model, tokenizer, [texts[i] for i in test_idx])

    acoustic_candidates = [
        (
            "acoustic_mlp",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "mlp",
                        MLPClassifier(
                            hidden_layer_sizes=(256, 128),
                            activation="relu",
                            alpha=1e-4,
                            learning_rate_init=1e-3,
                            max_iter=500,
                            early_stopping=True,
                            random_state=42,
                        ),
                    ),
                ]
            ),
        ),
        (
            "acoustic_random_forest",
            RandomForestClassifier(
                n_estimators=400,
                max_depth=None,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            ),
        ),
        (
            "acoustic_extra_trees",
            ExtraTreesClassifier(
                n_estimators=500,
                max_depth=None,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
        (
            "acoustic_svc",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "svc",
                        SVC(
                            kernel="rbf",
                            C=5.0,
                            gamma="scale",
                            class_weight="balanced",
                            probability=True,
                            random_state=42,
                        ),
                    ),
                ]
            ),
        ),
    ]

    acoustic_name, acoustic_model, acoustic_val_score, acoustic_val_f1 = select_best_model(
        acoustic_candidates,
        x_acoustic[train_idx],
        y[train_idx],
        x_acoustic[val_idx],
        y[val_idx],
    )
    acoustic_probs_train = acoustic_model.predict_proba(x_acoustic[train_idx])
    acoustic_probs_val = acoustic_model.predict_proba(x_acoustic[val_idx])
    acoustic_probs_test = acoustic_model.predict_proba(x_acoustic[test_idx])

    fusion_train = np.hstack([text_probs_train, acoustic_probs_train])
    fusion_val = np.hstack([text_probs_val, acoustic_probs_val])
    fusion_test = np.hstack([text_probs_test, acoustic_probs_test])

    fusion_candidates = [
        (
            "fusion_logistic",
            LogisticRegression(max_iter=4000, solver="lbfgs", class_weight="balanced"),
        ),
        (
            "fusion_random_forest",
            RandomForestClassifier(
                n_estimators=500,
                max_depth=None,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            ),
        ),
        (
            "fusion_extra_trees",
            ExtraTreesClassifier(
                n_estimators=800,
                max_depth=None,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
        (
            "fusion_mlp",
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                alpha=1e-4,
                learning_rate_init=5e-4,
                max_iter=1000,
                early_stopping=True,
                random_state=42,
            ),
        ),
        (
            "fusion_svc",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "svc",
                        SVC(
                            kernel="rbf",
                            C=2.0,
                            gamma="scale",
                            class_weight="balanced",
                            probability=True,
                            random_state=42,
                        ),
                    ),
                ]
            ),
        ),
    ]

    fusion_name, fusion_model, fusion_val_score, fusion_val_f1 = select_best_model(
        fusion_candidates,
        fusion_train,
        y[train_idx],
        fusion_val,
        y[val_idx],
    )

    val_pred = fusion_model.predict(fusion_val)
    test_pred = fusion_model.predict(fusion_test)

    val_acc = accuracy_score(y[val_idx], val_pred) * 100
    test_acc = accuracy_score(y[test_idx], test_pred) * 100

    y_test_labels = label_encoder.inverse_transform(y[test_idx])
    y_pred_labels = label_encoder.inverse_transform(test_pred)

    print(f"Validation Accuracy (fusion): {val_acc:.2f}%")
    print(f"Test Accuracy (fusion): {test_acc:.2f}%")
    print("Classification Report (fusion on test):")
    print(classification_report(y_test_labels, y_pred_labels, labels=EMOTIONS, zero_division=0))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    text_model.save_pretrained(TEXT_MODEL_DIR)
    tokenizer.save_pretrained(TOKENIZER_DIR)
    joblib.dump(acoustic_model, ACOUSTIC_MODEL_PATH)
    joblib.dump(fusion_model, FUSION_MODEL_PATH)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)

    meta = {
        "project": "Semantic Speech Emotion Recognition",
        "model": "Whisper + Transformer Text + Acoustic/Fusion Model Selection",
        "target_emotions": EMOTIONS,
        "text_model": args.text_model,
        "asr_model": args.asr_model,
        "sample_rate": TARGET_SR,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "accuracy": round(float(test_acc), 2),
        "validation_accuracy": round(float(val_acc), 2),
        "selected_models": {
            "acoustic": acoustic_name,
            "fusion": fusion_name,
        },
        "selected_validation_scores": {
            "acoustic": round(float(acoustic_val_score * 100), 2),
            "fusion": round(float(fusion_val_score * 100), 2),
        },
        "datasets": ["RAVDESS", "EMO-DB"],
        "features": {
            "audio": ["mfcc", "chroma", "mel_spectrogram", "rms"],
            "text": "transformer embeddings from transcript",
        },
        "artifact_paths": {
            "text_model": TEXT_MODEL_DIR.as_posix(),
            "tokenizer": TOKENIZER_DIR.as_posix(),
            "acoustic_model": ACOUSTIC_MODEL_PATH.as_posix(),
            "fusion_model": FUSION_MODEL_PATH.as_posix(),
            "label_encoder": LABEL_ENCODER_PATH.as_posix(),
            "transcript_cache": TRANSCRIPT_CACHE_PATH.as_posix(),
        },
    }
    save_json(META_PATH, meta)

    print(f"Saved text model: {TEXT_MODEL_DIR}")
    print(f"Saved tokenizer: {TOKENIZER_DIR}")
    print(f"Saved acoustic model: {ACOUSTIC_MODEL_PATH}")
    print(f"Saved fusion model: {FUSION_MODEL_PATH}")
    print(f"Saved label encoder: {LABEL_ENCODER_PATH}")
    print(f"Saved metadata: {META_PATH}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train semantic-first multimodal speech emotion recognition model")
    parser.add_argument("--text-model", default="distilbert-base-uncased", help="Hugging Face text model checkpoint")
    parser.add_argument("--asr-model", default="openai/whisper-small", help="Hugging Face ASR model checkpoint")
    parser.add_argument("--epochs", type=int, default=6, help="Number of transformer fine-tuning epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Training/eval batch size")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="AdamW learning rate")
    parser.add_argument("--max-samples", type=int, default=0, help="Limit total audio samples for faster training (0 = all)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sample limiting")
    parser.add_argument("--use-class-weights", action="store_true", help="Apply class-weighted loss for text model training")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
