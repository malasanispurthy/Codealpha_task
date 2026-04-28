# Semantic Speech Emotion Recognition Using Deep Learning + Speech Processing

A semantic-first, multimodal web platform that predicts emotion from spoken audio by prioritizing sentence meaning and using acoustic cues as support.

## Features

- Upload .wav/.mp3 audio files
- Live microphone recording and waveform visualization
- Semantic-first prediction API (Whisper transcription + Transformer text model)
- Acoustic support branch (MFCC/Chroma/Mel/RMS features)
- Fusion classifier for multimodal inference
- Fallback prediction flow if semantic artifacts are not available
- Visualization dashboard (probability bars, accuracy chart, confusion matrix)
- Team and contact sections
- Downloadable prediction history report

## Tech Stack

- Frontend: HTML5, CSS3, JavaScript, Chart.js
- Backend: Python Flask
- Audio/ML: librosa, numpy, torch, transformers, scikit-learn

## Project Structure

- app.py
- requirements.txt
- templates/index.html
- static/css/style.css
- static/js/script.js
- static/assets/confusion-matrix-placeholder.svg
- model/semantic_ser/ (generated multimodal artifacts)

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

   pip install -r requirements.txt

3. Run Flask app:

   python app.py

4. Open browser:

   http://127.0.0.1:5000

## Train Semantic-First Model

1. Place archives in project root:

   - 1188976.zip
   - emo-db.zip

2. Extract the required audio datasets:

   - EMO-DB:
     Expand-Archive -Path emo-db.zip -DestinationPath data/raw/emodb -Force
   - RAVDESS speech subset from 1188976.zip:
     tar -xf 1188976.zip -C data/raw/ravdess_pkg Audio_Speech_Actors_01-24.zip
     Expand-Archive -Path data/raw/ravdess_pkg/Audio_Speech_Actors_01-24.zip -DestinationPath data/raw/ravdess -Force

3. Train multimodal model:

   python train_model.py --text-model distilbert-base-uncased --epochs 3 --batch-size 8 --learning-rate 5e-5 --asr-model openai/whisper-tiny --max-samples 280

4. Run automated hyperparameter sweep and auto-pick best model:

   python sweep_train.py

4. Output artifacts:

   - model/semantic_ser/bert_emotion_model/
   - model/semantic_ser/bert_tokenizer/
   - model/semantic_ser/acoustic_model.pkl
   - model/semantic_ser/fusion_model.pkl
   - model/semantic_ser/label_encoder.pkl
   - model/semantic_ser/model_meta.json
   - model/semantic_ser/transcript_cache.json

The Flask backend auto-detects these artifacts and uses them for semantic-first prediction.

## Validated Training Run

The latest completed retrain used the following configuration:

- Text model: `distilbert-base-uncased`
- ASR model: `openai/whisper-tiny`
- Samples: 280 balanced audio clips
- Epochs: 3
- Batch size: 8
- Learning rate: 5e-5

Measured results:

- Validation accuracy: 28.89%
- Test accuracy: 51.79%

The app is currently serving the saved artifacts from this run.

## Model Integration Notes

- Primary architecture: Audio -> DSP -> Whisper transcript -> Transformer emotion model -> Fusion with acoustic model
- Target classes:
   happy, sad, angry, fear, surprise, neutral, disgust
- API response includes transcript and confidence probabilities.

## Datasets for Training

- RAVDESS
- TESS
- EMO-DB

## API Endpoints

- GET /api/health
- POST /api/predict (multipart form-data with key audio)

## GPU Training Notes

- If CUDA is available, Whisper ASR will automatically run on GPU.
- If CUDA is not available, training and ASR run on CPU without changes.
