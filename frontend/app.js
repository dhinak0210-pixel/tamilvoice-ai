(() => {
  "use strict";

  const API_BASE = String(window.TAMILVOICE_API_BASE || "").replace(/\/+$/, "");

  function apiUrl(path) {
    return `${API_BASE}${path}`;
  }

  const state = {
    mode: "transcribe",
    audioBlob: null,
    audioName: "",
    audioUrl: null,
    mediaRecorder: null,
    mediaStream: null,
    recordedChunks: [],
    timerInterval: null,
    recordStartMs: 0,
    lastResult: null,
    maxUploadMb: 25,
  };

  const els = {
    themeToggleBtn: document.getElementById("themeToggleBtn"),
    limitHint: document.getElementById("limitHint"),
    modeTabs: Array.from(document.querySelectorAll(".mode-tab")),
    inputHeading: document.getElementById("inputHeading"),
    audioInputPanel: document.getElementById("audioInputPanel"),
    textInputPanel: document.getElementById("textInputPanel"),
    dropZone: document.getElementById("dropZone"),
    audioFileInput: document.getElementById("audioFileInput"),
    recordBtn: document.getElementById("recordBtn"),
    stopRecordBtn: document.getElementById("stopRecordBtn"),
    recordTimer: document.getElementById("recordTimer"),
    recorderStatus: document.getElementById("recorderStatus"),
    audioPreviewBox: document.getElementById("audioPreviewBox"),
    audioFileName: document.getElementById("audioFileName"),
    audioFileSize: document.getElementById("audioFileSize"),
    clearAudioBtn: document.getElementById("clearAudioBtn"),
    audioPlayer: document.getElementById("audioPlayer"),
    tamilTextInput: document.getElementById("tamilTextInput"),
    sampleTextBtn: document.getElementById("sampleTextBtn"),
    charCount: document.getElementById("charCount"),
    modelSelectorGroup: document.getElementById("modelSelectorGroup"),
    modelSizeSelect: document.getElementById("modelSizeSelect"),
    strategySelectorGroup: document.getElementById("strategySelectorGroup"),
    strategySelect: document.getElementById("strategySelect"),
    resetBtn: document.getElementById("resetBtn"),
    submitBtn: document.getElementById("submitBtn"),
    loadingBanner: document.getElementById("loadingBanner"),
    loadingText: document.getElementById("loadingText"),
    errorBanner: document.getElementById("errorBanner"),
    errorText: document.getElementById("errorText"),
    dismissErrorBtn: document.getElementById("dismissErrorBtn"),
    resultsSection: document.getElementById("resultsSection"),
    metaPills: document.getElementById("metaPills"),
    tamilOutputCard: document.getElementById("tamilOutputCard"),
    tamilOutputText: document.getElementById("tamilOutputText"),
    englishOutputCard: document.getElementById("englishOutputCard"),
    englishOutputText: document.getElementById("englishOutputText"),
    whisperDirectBox: document.getElementById("whisperDirectBox"),
    whisperDirectText: document.getElementById("whisperDirectText"),
    segmentsCard: document.getElementById("segmentsCard"),
    segmentsList: document.getElementById("segmentsList"),
    copyTamilBtn: document.getElementById("copyTamilBtn"),
    copyEnglishBtn: document.getElementById("copyEnglishBtn"),
    downloadTxtBtn: document.getElementById("downloadTxtBtn"),
    downloadJsonBtn: document.getElementById("downloadJsonBtn"),
  };

  function applyTheme(theme) {
    const resolved = theme === "dark" ? "dark" : "light";
    document.documentElement.dataset.theme = resolved;
    if (els.themeToggleBtn) {
      els.themeToggleBtn.textContent = resolved === "dark" ? "Light Mode" : "Dark Mode";
      els.themeToggleBtn.setAttribute("aria-pressed", String(resolved === "dark"));
    }
    try {
      localStorage.setItem("tamilvoice_theme", resolved);
    } catch (_err) {
      // Ignore storage errors in restricted contexts
    }
  }

  function initTheme() {
    let saved = "light";
    try {
      saved = localStorage.getItem("tamilvoice_theme") || "light";
    } catch (_err) {
      saved = "light";
    }
    applyTheme(saved);
  }

  function resetAll() {
    clearAudioSelection();
    els.tamilTextInput.value = "";
    els.charCount.textContent = "0 / 5000";
    els.resultsSection.hidden = true;
    state.lastResult = null;
    hideError();
    if (!state.mediaRecorder || state.mediaRecorder.state === "inactive") {
      els.recorderStatus.textContent = "Ready to record Tamil speech";
    }
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function formatTimer(ms) {
    const totalSec = Math.floor(ms / 1000);
    const mins = String(Math.floor(totalSec / 60)).padStart(2, "0");
    const secs = String(totalSec % 60).padStart(2, "0");
    return `${mins}:${secs}`;
  }

  function showError(message) {
    els.errorText.textContent = message;
    els.errorBanner.hidden = false;
  }

  function hideError() {
    els.errorBanner.hidden = true;
    els.errorText.textContent = "";
  }

  function setLoading(isLoading, message = "Processing request locally...") {
    els.loadingText.textContent = message;
    els.loadingBanner.hidden = !isLoading;
    els.submitBtn.disabled = isLoading;
  }

  function setAudioSelection(blob, name) {
    if (state.audioUrl) {
      URL.revokeObjectURL(state.audioUrl);
    }
    state.audioBlob = blob;
    state.audioName = name;
    state.audioUrl = URL.createObjectURL(blob);

    els.audioFileName.textContent = name;
    els.audioFileSize.textContent = `(${formatBytes(blob.size)})`;
    els.audioPlayer.src = state.audioUrl;
    els.audioPreviewBox.hidden = false;
    hideError();
  }

  function clearAudioSelection() {
    if (state.audioUrl) {
      URL.revokeObjectURL(state.audioUrl);
    }
    state.audioBlob = null;
    state.audioName = "";
    state.audioUrl = null;
    els.audioFileInput.value = "";
    els.audioPlayer.removeAttribute("src");
    els.audioPlayer.load();
    els.audioPreviewBox.hidden = true;
  }

  function switchMode(mode) {
    state.mode = mode;
    state.lastResult = null;
    els.resultsSection.hidden = true;
    hideError();

    els.modeTabs.forEach((tab) => {
      const isActive = tab.dataset.mode === mode;
      tab.classList.toggle("active", isActive);
      tab.setAttribute("aria-selected", String(isActive));
    });

    const isTextMode = mode === "translate_text";
    els.audioInputPanel.hidden = isTextMode;
    els.textInputPanel.hidden = !isTextMode;
    els.limitHint.hidden = isTextMode;
    els.modelSelectorGroup.hidden = isTextMode;
    els.strategySelectorGroup.hidden = mode !== "translate_audio";

    if (mode === "transcribe") {
      els.inputHeading.textContent = "Audio Input — Tamil Transcription";
      els.submitBtn.textContent = "Transcribe Audio";
    } else if (mode === "translate_audio") {
      els.inputHeading.textContent = "Audio Input — Tamil Speech to English";
      els.submitBtn.textContent = "Translate Speech";
    } else {
      els.inputHeading.textContent = "Text Input — Tamil to English";
      els.submitBtn.textContent = "Translate Text";
    }
  }

  async function checkHealth() {
    try {
      const res = await fetch(apiUrl("/api/health"));
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await parseApiResponse(res);
      state.maxUploadMb = data.max_upload_mb || 25;
      els.limitHint.textContent = `Max ${state.maxUploadMb} MB \u2022 WAV, MP3, OGG, WEBM, FLAC, M4A`;
    } catch (_err) {
      // Keep default upload limit hint if health check fails
    }
  }

  function pickRecorderMimeType() {
    if (typeof MediaRecorder === "undefined") return "";
    const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/ogg"];
    for (const mime of candidates) {
      if (MediaRecorder.isTypeSupported(mime)) return mime;
    }
    return "";
  }

  async function startRecording() {
    hideError();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || typeof MediaRecorder === "undefined") {
      showError("Browser microphone recording is not supported here. Please upload an audio file instead.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mimeType = pickRecorderMimeType();
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);

      state.mediaStream = stream;
      state.mediaRecorder = recorder;
      state.recordedChunks = [];

      recorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          state.recordedChunks.push(event.data);
        }
      };

      recorder.onerror = () => {
        clearInterval(state.timerInterval);
        state.timerInterval = null;
        els.recordBtn.hidden = false;
        els.stopRecordBtn.hidden = true;
        els.recorderStatus.textContent = "Recording failed. Please try again.";
        if (state.mediaStream) {
          state.mediaStream.getTracks().forEach((track) => track.stop());
          state.mediaStream = null;
        }
        state.mediaRecorder = null;
        state.recordedChunks = [];
        showError("Microphone recording encountered an error.");
      };

      recorder.onstop = () => {
        clearInterval(state.timerInterval);
        const type = recorder.mimeType || "audio/webm";
        const ext = type.includes("ogg") ? ".ogg" : ".webm";
        const blob = new Blob(state.recordedChunks, { type });
        setAudioSelection(blob, `mic_recording${ext}`);
        els.recorderStatus.textContent = "Recording captured. Ready to process.";
        els.recordBtn.hidden = false;
        els.stopRecordBtn.hidden = true;
        if (state.mediaStream) {
          state.mediaStream.getTracks().forEach((track) => track.stop());
          state.mediaStream = null;
        }
      };

      recorder.start();
      state.recordStartMs = Date.now();
      els.recordTimer.textContent = "00:00";
      state.timerInterval = setInterval(() => {
        els.recordTimer.textContent = formatTimer(Date.now() - state.recordStartMs);
      }, 250);

      els.recordBtn.hidden = true;
      els.stopRecordBtn.hidden = false;
      els.recorderStatus.textContent = "Recording in progress...";
    } catch (err) {
      showError(`Microphone access denied or unavailable: ${err.message || err}`);
    }
  }

  function stopRecording() {
    if (state.mediaRecorder && state.mediaRecorder.state !== "inactive") {
      state.mediaRecorder.stop();
    }
  }

  function renderResults(data) {
    state.lastResult = data;
    els.resultsSection.hidden = false;

    const pills = [];
    if (data.duration_sec !== undefined) pills.push(`Audio: ${Number(data.duration_sec).toFixed(2)}s`);
    if (data.processing_time_sec !== undefined) pills.push(`Time: ${Number(data.processing_time_sec).toFixed(2)}s`);
    if (data.model_used) pills.push(`ASR: ${data.model_used}`);
    if (data.asr_model_used) pills.push(`ASR: ${data.asr_model_used}`);
    if (data.translation_model_used) pills.push(`MT: ${data.translation_model_used}`);
    els.metaPills.replaceChildren();
    pills.forEach((text) => {
      const span = document.createElement("span");
      span.className = "meta-pill";
      span.textContent = text;
      els.metaPills.appendChild(span);
    });

    const trimmedTamil = (data.tamil_text || "").trim();
    const trimmedEnglish = (data.english_text || "").trim();
    const emptyAudioResult =
      (data.mode === "transcribe" && !trimmedTamil) ||
      (data.mode === "translate_audio" && !trimmedTamil && !trimmedEnglish);

    if (emptyAudioResult) {
      els.tamilOutputCard.hidden = false;
      els.tamilOutputText.textContent = "No speech detected in the audio.";
      els.englishOutputCard.hidden = true;
      els.englishOutputText.textContent = "";
    } else {
      const hasTamil = Boolean(trimmedTamil);
      els.tamilOutputCard.hidden = !hasTamil;
      els.tamilOutputText.textContent = data.tamil_text || "";

      const hasEnglish = Boolean(trimmedEnglish);
      els.englishOutputCard.hidden = !hasEnglish;
      els.englishOutputText.textContent = data.english_text || "";
    }

    if (data.whisper_direct_english) {
      els.whisperDirectBox.hidden = false;
      els.whisperDirectText.textContent = data.whisper_direct_english;
    } else {
      els.whisperDirectBox.hidden = true;
      els.whisperDirectText.textContent = "";
    }

    const segments = Array.isArray(data.segments) ? data.segments : [];
    els.segmentsList.replaceChildren();
    if (segments.length > 0) {
      els.segmentsCard.hidden = false;
      segments.forEach((seg) => {
        const li = document.createElement("li");
        li.className = "segment-item";

        const timeDiv = document.createElement("div");
        timeDiv.className = "segment-time";
        timeDiv.textContent = `${Number(seg.start).toFixed(2)}s \u2192 ${Number(seg.end).toFixed(2)}s`;
        li.appendChild(timeDiv);

        const taText = seg.tamil_text || seg.text;
        if (taText) {
          const pTa = document.createElement("div");
          pTa.textContent = taText;
          li.appendChild(pTa);
        }
        if (seg.english_text) {
          const pEn = document.createElement("div");
          pEn.style.color = "var(--text-muted)";
          pEn.textContent = seg.english_text;
          li.appendChild(pEn);
        }
        els.segmentsList.appendChild(li);
      });
    } else {
      els.segmentsCard.hidden = true;
    }
  }

  async function parseApiResponse(res) {
    const raw = await res.text();
    let data = null;
    if (raw) {
      try {
        data = JSON.parse(raw);
      } catch (_err) {
        data = null;
      }
    }
    if (!res.ok) {
      const detail = data && typeof data.detail === "string" ? data.detail : "";
      throw new Error(detail || `Request failed (${res.status} ${res.statusText || "Error"}).`);
    }
    if (!data) {
      throw new Error("Received empty or invalid response from server.");
    }
    return data;
  }

  async function fetchWithTimeout(url, options, timeoutMs = 120000) {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), timeoutMs);
    try {
      return await fetch(url, { ...options, signal: controller.signal });
    } catch (err) {
      if (err && err.name === "AbortError") {
        throw new Error("Request timed out. The server may still be downloading a model or stopped.");
      }
      throw err;
    } finally {
      window.clearTimeout(timer);
    }
  }

  async function submitRequest() {
    hideError();

    if (state.mode === "translate_text") {
      const text = els.tamilTextInput.value.trim();
      if (!text) {
        showError("Please enter Tamil text to translate.");
        return;
      }
      setLoading(true, "Translating Tamil text to English...");
      try {
        const res = await fetchWithTimeout(apiUrl("/api/translate/text"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text, source_lang: "ta", target_lang: "en" }),
        });
        const data = await parseApiResponse(res);
        renderResults(data);
      } catch (err) {
        showError(err.message || "Request failed.");
      } finally {
        setLoading(false);
      }
      return;
    }

    if (!state.audioBlob) {
      showError("Please upload an audio file or record from your microphone first.");
      return;
    }

    const maxBytes = state.maxUploadMb * 1024 * 1024;
    if (state.audioBlob.size > maxBytes) {
      showError(`File exceeds ${state.maxUploadMb} MB limit.`);
      return;
    }

    const formData = new FormData();
    formData.append("file", state.audioBlob, state.audioName || "audio.wav");
    formData.append("model_size", els.modelSizeSelect.value);

    const endpoint = apiUrl(
      state.mode === "transcribe" ? "/api/transcribe" : "/api/translate/audio"
    );
    if (state.mode === "translate_audio") {
      formData.append("strategy", els.strategySelect.value);
    }

    setLoading(
      true,
      state.mode === "transcribe"
        ? "Transcribing Tamil speech..."
        : "Transcribing & translating speech to English..."
    );

    try {
      const res = await fetchWithTimeout(endpoint, { method: "POST", body: formData }, 300000);
      const data = await parseApiResponse(res);
      renderResults(data);
    } catch (err) {
      showError(err.message || "Audio processing failed.");
    } finally {
      setLoading(false);
    }
  }

  async function copyText(text, btn, defaultLabel) {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      btn.textContent = "Copied!";
      setTimeout(() => {
        btn.textContent = defaultLabel;
      }, 1500);
    } catch (_err) {
      showError("Clipboard permission denied.");
    }
  }

  function downloadFile(content, filename, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  // Event wiring
  els.modeTabs.forEach((tab) => {
    tab.addEventListener("click", () => switchMode(tab.dataset.mode));
  });

  els.dropZone.addEventListener("click", () => els.audioFileInput.click());
  els.dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      els.audioFileInput.click();
    }
  });

  els.dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.dropZone.classList.add("drag-over");
  });
  els.dropZone.addEventListener("dragleave", () => {
    els.dropZone.classList.remove("drag-over");
  });
  els.dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.dropZone.classList.remove("drag-over");
    const file = e.dataTransfer?.files?.[0];
    if (file) setAudioSelection(file, file.name);
  });

  els.audioFileInput.addEventListener("change", () => {
    const file = els.audioFileInput.files?.[0];
    if (file) setAudioSelection(file, file.name);
  });

  els.clearAudioBtn.addEventListener("click", clearAudioSelection);
  els.recordBtn.addEventListener("click", startRecording);
  els.stopRecordBtn.addEventListener("click", stopRecording);

  els.tamilTextInput.addEventListener("input", () => {
    els.charCount.textContent = `${els.tamilTextInput.value.length} / 5000`;
  });

  els.sampleTextBtn.addEventListener("click", () => {
    els.tamilTextInput.value = "வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?";
    els.charCount.textContent = `${els.tamilTextInput.value.length} / 5000`;
  });

  els.resetBtn.addEventListener("click", resetAll);
  els.submitBtn.addEventListener("click", submitRequest);
  els.dismissErrorBtn.addEventListener("click", hideError);

  if (els.themeToggleBtn) {
    els.themeToggleBtn.addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      applyTheme(next);
    });
  }

  els.copyTamilBtn.addEventListener("click", () =>
    copyText(els.tamilOutputText.textContent, els.copyTamilBtn, "Copy Tamil")
  );
  els.copyEnglishBtn.addEventListener("click", () =>
    copyText(els.englishOutputText.textContent, els.copyEnglishBtn, "Copy English")
  );

  els.downloadTxtBtn.addEventListener("click", () => {
    if (!state.lastResult) return;
    const parts = [];
    if (state.lastResult.tamil_text) parts.push(`Tamil:\n${state.lastResult.tamil_text}`);
    if (state.lastResult.english_text) parts.push(`English:\n${state.lastResult.english_text}`);
    if (state.lastResult.whisper_direct_english) {
      parts.push(`Whisper Direct English:\n${state.lastResult.whisper_direct_english}`);
    }
    downloadFile(parts.join("\n\n"), "tamilvoice_result.txt", "text/plain;charset=utf-8");
  });

  els.downloadJsonBtn.addEventListener("click", () => {
    if (!state.lastResult) return;
    downloadFile(
      JSON.stringify(state.lastResult, null, 2),
      "tamilvoice_result.json",
      "application/json;charset=utf-8"
    );
  });

  initTheme();
  switchMode("transcribe");
  checkHealth();
})();
