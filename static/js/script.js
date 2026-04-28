const state = {
  selectedFile: null,
  recordedBlob: null,
  mediaRecorder: null,
  chunks: [],
  stream: null,
  audioContext: null,
  analyser: null,
  waveformId: null,
  charts: {}
};

const emotionEmoji = {
  happy: "😄",
  sad: "😢",
  angry: "😠",
  fear: "😨",
  surprise: "😲",
  neutral: "😐",
  disgust: "🤢"
};

const el = {
  dropzone: document.getElementById("dropzone"),
  audioFile: document.getElementById("audioFile"),
  fileName: document.getElementById("fileName"),
  uploadPredictBtn: document.getElementById("uploadPredictBtn"),
  startRecordBtn: document.getElementById("startRecordBtn"),
  stopRecordBtn: document.getElementById("stopRecordBtn"),
  livePredictBtn: document.getElementById("livePredictBtn"),
  jumpLiveBtn: document.getElementById("jumpLiveBtn"),
  emotionLabel: document.getElementById("emotionLabel"),
  confidenceLabel: document.getElementById("confidenceLabel"),
  emotionEmoji: document.getElementById("emotionEmoji"),
  pitchStat: document.getElementById("pitchStat"),
  energyStat: document.getElementById("energyStat"),
  frequencyStat: document.getElementById("frequencyStat"),
  audioPreview: document.getElementById("audioPreview"),
  historyBody: document.getElementById("historyBody"),
  waveformCanvas: document.getElementById("waveformCanvas"),
  toast: document.getElementById("toast"),
  contactForm: document.getElementById("contactForm")
};

function showToast(message, isError = false) {
  el.toast.textContent = message;
  el.toast.style.borderColor = isError ? "rgba(255, 93, 122, 0.8)" : "rgba(22, 224, 255, 0.8)";
  el.toast.classList.add("show");
  setTimeout(() => el.toast.classList.remove("show"), 2400);
}

function createCharts() {
  const probCtx = document.getElementById("probabilityChart").getContext("2d");
  const accuracyCtx = document.getElementById("accuracyChart").getContext("2d");

  state.charts.probability = new Chart(probCtx, {
    type: "bar",
    data: {
      labels: ["Happy", "Sad", "Angry", "Fear", "Surprise", "Neutral", "Disgust"],
      datasets: [
        {
          label: "Probability",
          data: [0, 0, 0, 0, 0, 0, 0],
          borderWidth: 1,
          borderRadius: 8,
          backgroundColor: [
            "rgba(34, 211, 238, 0.75)",
            "rgba(59, 130, 246, 0.75)",
            "rgba(239, 68, 68, 0.75)",
            "rgba(251, 191, 36, 0.75)",
            "rgba(196, 181, 253, 0.75)",
            "rgba(147, 197, 253, 0.75)",
            "rgba(132, 204, 22, 0.75)"
          ]
        }
      ]
    },
    options: {
      animation: { duration: 850 },
      scales: {
        y: {
          beginAtZero: true,
          max: 100,
          ticks: { color: "#d2def1" },
          grid: { color: "rgba(255,255,255,0.08)" }
        },
        x: {
          ticks: { color: "#d2def1" },
          grid: { display: false }
        }
      },
      plugins: {
        legend: {
          labels: { color: "#ecf5ff" }
        }
      }
    }
  });

  state.charts.accuracy = new Chart(accuracyCtx, {
    type: "doughnut",
    data: {
      labels: ["Accuracy", "Error"],
      datasets: [
        {
          data: [86, 14],
          backgroundColor: ["rgba(65, 118, 255, 0.8)", "rgba(255, 255, 255, 0.12)"],
          borderWidth: 0
        }
      ]
    },
    options: {
      cutout: "68%",
      animation: { duration: 850 },
      plugins: {
        legend: {
          labels: { color: "#ecf5ff" }
        }
      }
    }
  });
}

function setFile(file) {
  state.selectedFile = file;
  el.fileName.textContent = file ? file.name : "Drag and drop audio here, or click to browse";
}

function bindUpload() {
  el.audioFile.addEventListener("change", (event) => {
    const file = event.target.files[0];
    if (!file) {
      return;
    }
    setFile(file);
  });

  ["dragenter", "dragover"].forEach((eventName) => {
    el.dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      el.dropzone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((eventName) => {
    el.dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      el.dropzone.classList.remove("drag-over");
    });
  });

  el.dropzone.addEventListener("drop", (event) => {
    const file = event.dataTransfer.files[0];
    if (file) {
      setFile(file);
    }
  });
}

async function startRecording() {
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    state.mediaRecorder = new MediaRecorder(state.stream);
    state.chunks = [];

    state.mediaRecorder.ondataavailable = (event) => {
      if (event.data.size > 0) {
        state.chunks.push(event.data);
      }
    };

    state.mediaRecorder.onstop = async () => {
      try {
        const webmBlob = new Blob(state.chunks, { type: "audio/webm" });
        state.recordedBlob = await convertBlobToWav(webmBlob);
        el.livePredictBtn.disabled = false;
        renderAudioPreview(state.recordedBlob);
        showToast("Live recording captured");
      } catch (error) {
        state.recordedBlob = null;
        el.livePredictBtn.disabled = true;
        showToast("Could not convert live recording to WAV", true);
      }
    };

    state.mediaRecorder.start();
    setupWaveform(state.stream);

    el.startRecordBtn.disabled = true;
    el.stopRecordBtn.disabled = false;
    el.livePredictBtn.disabled = true;
    showToast("Recording started");
  } catch (error) {
    showToast("Microphone access was denied", true);
  }
}

function stopRecording() {
  if (!state.mediaRecorder) {
    return;
  }

  state.mediaRecorder.stop();
  state.stream.getTracks().forEach((track) => track.stop());
  cancelAnimationFrame(state.waveformId);

  if (state.audioContext) {
    state.audioContext.close();
    state.audioContext = null;
  }

  el.startRecordBtn.disabled = false;
  el.stopRecordBtn.disabled = true;
}

function setupWaveform(stream) {
  const canvas = el.waveformCanvas;
  const ctx = canvas.getContext("2d");

  state.audioContext = new AudioContext();
  const source = state.audioContext.createMediaStreamSource(stream);
  state.analyser = state.audioContext.createAnalyser();
  state.analyser.fftSize = 2048;
  source.connect(state.analyser);

  const bufferLength = state.analyser.fftSize;
  const dataArray = new Uint8Array(bufferLength);

  const draw = () => {
    state.waveformId = requestAnimationFrame(draw);
    state.analyser.getByteTimeDomainData(dataArray);

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#16e0ff";
    ctx.beginPath();

    const sliceWidth = canvas.width / bufferLength;
    let x = 0;

    for (let i = 0; i < bufferLength; i += 1) {
      const v = dataArray[i] / 128.0;
      const y = (v * canvas.height) / 2;
      if (i === 0) {
        ctx.moveTo(x, y);
      } else {
        ctx.lineTo(x, y);
      }
      x += sliceWidth;
    }

    ctx.lineTo(canvas.width, canvas.height / 2);
    ctx.stroke();
  };

  draw();
}

function renderAudioPreview(audioBlobOrFile) {
  const url = URL.createObjectURL(audioBlobOrFile);
  el.audioPreview.innerHTML = "";

  const audio = document.createElement("audio");
  audio.controls = true;
  audio.src = url;
  el.audioPreview.appendChild(audio);
}

async function analyzeAudio(audioFile, sourceType) {
  const formData = new FormData();
  formData.append("audio", audioFile, audioFile.name || "recorded_audio.webm");
  formData.append("source", sourceType);

  el.uploadPredictBtn.disabled = true;
  el.livePredictBtn.disabled = true;

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      body: formData
    });

    const result = await response.json();

    if (!response.ok || !result.success) {
      throw new Error(result.error || "Prediction failed");
    }

    updateResult(result);
    saveToHistory(result);
    showToast("Prediction complete");
    document.getElementById("result").scrollIntoView({ behavior: "smooth" });
  } catch (error) {
    showToast(error.message || "Failed to analyze audio", true);
  } finally {
    el.uploadPredictBtn.disabled = false;
    el.livePredictBtn.disabled = !state.recordedBlob;
  }
}

function updateResult(result) {
  const emotion = (result.predicted_emotion || "neutral").toLowerCase();
  const confidence = Number(result.confidence || 0);
  el.emotionLabel.textContent = `Predicted Emotion: ${capitalize(emotion)}`;
  el.confidenceLabel.textContent = `Confidence: ${confidence.toFixed(2)}%`;
  el.emotionEmoji.textContent = emotionEmoji[emotion] || "🤖";

  const stats = result.voice_stats || {};
  el.pitchStat.textContent = `${Number(stats.pitch_hz || 0).toFixed(2)} Hz`;
  el.energyStat.textContent = `${Number(stats.energy || 0).toFixed(4)}`;
  el.frequencyStat.textContent = `${Number(stats.frequency_hz || 0).toFixed(2)} Hz`;

  const probs = result.probabilities || {};
  const labels = ["happy", "sad", "angry", "fear", "surprise", "neutral", "disgust"];
  const data = labels.map((label) => Number(probs[label] || 0));
  state.charts.probability.data.datasets[0].data = data;
  state.charts.probability.update();

  const accuracy = Number(result.model_info?.accuracy || 86);
  state.charts.accuracy.data.datasets[0].data = [accuracy, Math.max(0, 100 - accuracy)];
  state.charts.accuracy.update();
}

function saveToHistory(result) {
  const current = JSON.parse(localStorage.getItem("ver-history") || "[]");
  // Ensure only the canonical emotion label is stored (strip any transcript or extra text)
  const rawEmotion = String(result.predicted_emotion || "").toLowerCase();
  const known = ["happy", "sad", "angry", "fear", "surprise", "neutral", "disgust"];
  let emotionLabel = rawEmotion;
  for (const k of known) {
    if (rawEmotion.includes(k)) {
      emotionLabel = k;
      break;
    }
  }

  current.unshift({
    timestamp: new Date().toISOString(),
    emotion: emotionLabel,
    confidence: result.confidence
  });
  const trimmed = current.slice(0, 10);
  localStorage.setItem("ver-history", JSON.stringify(trimmed));
  renderHistoryTable(trimmed);
}

function renderHistoryTable(items) {
  if (!items.length) {
    el.historyBody.innerHTML = '<tr><td colspan="3" class="history-empty">No predictions yet.</td></tr>';
    return;
  }

  el.historyBody.innerHTML = items
    .map((item) => {
      const time = new Date(item.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
      const emotion = capitalize(String(item.emotion || "neutral"));
      const confidence = `${Number(item.confidence || 0).toFixed(2)}%`;
      return `<tr><td>${time}</td><td>${emotion}</td><td>${confidence}</td></tr>`;
    })
    .join("");
}

async function downloadReport() {
  const current = JSON.parse(localStorage.getItem("ver-history") || "[]");
  if (!current.length) {
    showToast("No predictions to include in report", true);
    return;
  }

  const lines = [
    "Voice Emotion Recognition Report",
    "Generated: " + new Date().toLocaleString(),
    "",
    ...current.map((item, index) => `${index + 1}. ${item.emotion} | ${Number(item.confidence).toFixed(2)}% | ${item.timestamp}`)
  ];

  const blob = new Blob([lines.join("\n")], { type: "text/plain" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "voice-emotion-report.txt";
  a.click();
  URL.revokeObjectURL(url);
}

function bindInteractions() {
  el.uploadPredictBtn.addEventListener("click", async () => {
    if (!state.selectedFile) {
      showToast("Select an audio file first", true);
      return;
    }
    renderAudioPreview(state.selectedFile);
    await analyzeAudio(state.selectedFile, "upload");
  });

  el.startRecordBtn.addEventListener("click", startRecording);
  el.stopRecordBtn.addEventListener("click", stopRecording);

  el.livePredictBtn.addEventListener("click", async () => {
    if (!state.recordedBlob) {
      showToast("No recorded audio found", true);
      return;
    }

    const file = new File([state.recordedBlob], "live_recording.webm", { type: "audio/webm" });
    await analyzeAudio(file, "live");
  });

  el.jumpLiveBtn.addEventListener("click", () => {
    document.getElementById("livePanel").scrollIntoView({ behavior: "smooth", block: "center" });
  });

  if (el.contactForm) {
    el.contactForm.addEventListener("submit", (event) => {
      event.preventDefault();
      showToast("Message received. We will contact you soon.");
      el.contactForm.reset();
    });
  }

  document.addEventListener("keydown", (event) => {
    if (event.ctrlKey && event.key.toLowerCase() === "d") {
      event.preventDefault();
      downloadReport();
    }
  });
}

function setupRevealAnimations() {
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("visible");
        }
      });
    },
    { threshold: 0.16 }
  );

  document.querySelectorAll(".reveal").forEach((item) => observer.observe(item));
}

function capitalize(value) {
  return value.charAt(0).toUpperCase() + value.slice(1);
}

function convertBlobToWav(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = async () => {
      try {
        const context = new (window.AudioContext || window.webkitAudioContext)();
        const arrayBuffer = reader.result;
        const audioBuffer = await context.decodeAudioData(arrayBuffer);
        const wavArrayBuffer = audioBufferToWav(audioBuffer);
        const wavBlob = new Blob([wavArrayBuffer], { type: "audio/wav" });
        await context.close();
        resolve(wavBlob);
      } catch (error) {
        reject(error);
      }
    };
    reader.onerror = reject;
    reader.readAsArrayBuffer(blob);
  });
}

function audioBufferToWav(audioBuffer) {
  const numChannels = audioBuffer.numberOfChannels;
  const sampleRate = audioBuffer.sampleRate;
  const format = 1;
  const bitDepth = 16;

  const samples = interleaveChannels(audioBuffer);
  const blockAlign = (numChannels * bitDepth) / 8;
  const byteRate = sampleRate * blockAlign;
  const dataSize = samples.length * 2;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  writeString(view, 0, "RIFF");
  view.setUint32(4, 36 + dataSize, true);
  writeString(view, 8, "WAVE");
  writeString(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, format, true);
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitDepth, true);
  writeString(view, 36, "data");
  view.setUint32(40, dataSize, true);

  floatTo16BitPCM(view, 44, samples);
  return buffer;
}

function interleaveChannels(audioBuffer) {
  const numChannels = audioBuffer.numberOfChannels;
  const length = audioBuffer.length * numChannels;
  const result = new Float32Array(length);
  const channels = [];

  for (let i = 0; i < numChannels; i += 1) {
    channels.push(audioBuffer.getChannelData(i));
  }

  let index = 0;
  for (let i = 0; i < audioBuffer.length; i += 1) {
    for (let ch = 0; ch < numChannels; ch += 1) {
      result[index] = channels[ch][i];
      index += 1;
    }
  }

  return result;
}

function floatTo16BitPCM(output, offset, input) {
  let pos = offset;
  for (let i = 0; i < input.length; i += 1) {
    const sample = Math.max(-1, Math.min(1, input[i]));
    output.setInt16(pos, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
    pos += 2;
  }
}

function writeString(view, offset, string) {
  for (let i = 0; i < string.length; i += 1) {
    view.setUint8(offset + i, string.charCodeAt(i));
  }
}

function createReportButton() {
  const button = document.createElement("button");
  button.className = "btn btn-ghost";
  button.textContent = "Download Report";
  button.addEventListener("click", downloadReport);

  const parent = document.querySelector(".result-section .section-title");
  parent.appendChild(button);
}

function init() {
  bindUpload();
  bindInteractions();
  createCharts();
  setupRevealAnimations();
  createReportButton();
  renderHistoryTable(JSON.parse(localStorage.getItem("ver-history") || "[]"));
}

init();
