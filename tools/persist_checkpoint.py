from transformers import AutoModelForSequenceClassification, AutoTokenizer
from pathlib import Path
import sys

CHECKPOINT = Path("model/semantic_ser/trainer_output/checkpoint-632")
TEXT_DIR = Path("model/semantic_ser/bert_emotion_model")
TOKEN_DIR = Path("model/semantic_ser/bert_tokenizer")

print("Loading model from:", CHECKPOINT)
model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT.as_posix())
print("Loaded model; saving to:", TEXT_DIR)
TEXT_DIR.mkdir(parents=True, exist_ok=True)
# Force PyTorch serialization to avoid safetensors serialization errors on Windows
try:
	model.save_pretrained(TEXT_DIR.as_posix(), safe_serialization=False)
except TypeError:
	# Older transformers may not support the safe_serialization flag
	model.save_pretrained(TEXT_DIR.as_posix())

print("Copying tokenizer files")
tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT.as_posix())
TOKEN_DIR.mkdir(parents=True, exist_ok=True)
tokenizer.save_pretrained(TOKEN_DIR.as_posix())

print("Persisted model and tokenizer")
