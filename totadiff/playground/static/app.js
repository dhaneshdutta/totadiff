document.addEventListener("DOMContentLoaded", () => {
  const navBtns = document.querySelectorAll(".nav-btn");
  const panes = document.querySelectorAll(".pane");

  const metricLatency = document.getElementById("metric-latency");
  const metricTps = document.getElementById("metric-tps");
  const metricConf = document.getElementById("metric-conf");
  const metricDevice = document.getElementById("metric-device");

  navBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      navBtns.forEach((b) => b.classList.remove("active"));
      panes.forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const target = document.getElementById(btn.getAttribute("data-tab"));
      if (target) target.classList.add("active");
    });
  });

  async function fetchServerHealth() {
    try {
      const resp = await fetch("/health");
      if (resp.ok) {
        const data = await resp.json();
        if (metricDevice) {
          const dev = (data.device || "cpu").toUpperCase();
          const quant = data.is_quantized ? "INT4" : "FP32";
          metricDevice.innerText = `${dev} // ${quant}`;
        }
        const specParams = document.getElementById("spec-params");
        const specQuant = document.getElementById("spec-quant");
        if (specParams && data.parameters) {
          specParams.innerText = `${data.parameters.toLocaleString()} (${(data.parameters / 1e6).toFixed(1)}M)`;
        }
        if (specQuant && data.is_quantized !== undefined) {
          specQuant.innerText = data.is_quantized ? "4-Bit INT4 Container (.tota)" : "FP32 Unquantized (.pt)";
        }
      }
    } catch (e) {
      console.warn("Could not query telemetry:", e);
    }
  }
  fetchServerHealth();

  function updateMetrics(latencyMs, tps, conf) {
    if (metricLatency) metricLatency.innerText = `${latencyMs.toFixed(1)} MS`;
    if (metricTps) metricTps.innerText = `${tps.toFixed(0)} TOK/S`;
    if (metricConf) {
      metricConf.innerText = `${(conf * 100).toFixed(0)}%`;
      if (conf >= 0.8) {
        metricConf.style.color = "#ffffff";
      } else if (conf >= 0.6) {
        metricConf.style.color = "#aaaaaa";
      } else {
        metricConf.style.color = "#666666";
      }
    }
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  const codeEditor = document.getElementById("code-editor");
  const ghostLayer = document.getElementById("ghost-layer");
  const lineNumbers = document.getElementById("line-numbers");
  const selectSteps = document.getElementById("select-steps");
  const selectTokens = document.getElementById("select-tokens");
  const checkSingleLine = document.getElementById("check-single-line");
  const btnClearCode = document.getElementById("btn-clear-code");
  const codeTrajectorySteps = document.getElementById("code-trajectory-steps");
  const codeStepIndicator = document.getElementById("code-step-indicator");

  let currentCodeGhost = "";
  let codeDebounceTimer = null;

  const CODE_PRESETS = {
    "python-fib": "def fibonacci(n: int) -> int:\n    if n <= 0:\n        return 0\n    elif n == 1:\n        return 1\n    return ",
    "python-quick": "def quicksort(arr: list) -> list:\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[0]\n    less = [x for x in arr[1:] if x <= pivot]\n    greater = ",
    "python-class": "class DataBuffer:\n    def __init__(self, capacity: int = 1024):\n        self.capacity = capacity\n        self.buffer = ",
    "python-try": "try:\n    response = client.fetch_data(endpoint)\n    data = response.json()\nexcept ",
    "python-loop": "active_users = []\nfor user in database.get_all():\n    if user.is_active:\n        ",
    "js-fetch": "async function loadUserProfile(userId) {\n    const url = `/api/v1/users/${userId}`;\n    try {\n        const res = await fetch(url);\n        ",
  };

  function updateCodeLineNumbers() {
    if (!codeEditor || !lineNumbers) return;
    const lines = codeEditor.value.split("\n").length;
    lineNumbers.innerHTML = Array.from({ length: lines }, (_, i) => {
      const num = i + 1;
      return num < 10 ? `0${num}` : `${num}`;
    }).join("<br>");
  }

  function clearCodeGhost() {
    currentCodeGhost = "";
    if (ghostLayer) ghostLayer.innerHTML = "";
  }

  function renderCodeGhost(prefix, ghost) {
    if (!ghostLayer) return;
    if (!ghost) {
      ghostLayer.innerHTML = "";
      return;
    }
    ghostLayer.innerHTML = `${escapeHtml(prefix)}<span class="ghost-text">${escapeHtml(ghost)}</span>`;
  }

  async function triggerCodeAutocomplete() {
    if (!codeEditor) return;
    const cursor = codeEditor.selectionStart;
    const text = codeEditor.value;
    const prefix = text.substring(0, cursor);
    const suffix = text.substring(cursor);

    if (prefix.trim().length === 0) {
      clearCodeGhost();
      return;
    }

    const steps = parseInt(selectSteps.value, 10);
    const tokens = parseInt(selectTokens.value, 10);
    const stopAtNewline = checkSingleLine ? checkSingleLine.checked : true;

    try {
      const resp = await fetch("/api/complete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prefix: prefix,
          suffix: suffix,
          max_tokens: tokens,
          num_steps: steps,
          temperature: 0.0,
          stop_at_newline: stopAtNewline,
          return_trajectory: true,
        }),
      });

      if (!resp.ok) return;

      const data = await resp.json();
      currentCodeGhost = data.completion || "";

      updateMetrics(data.latency_ms, data.tokens_per_sec, data.confidence);
      renderCodeGhost(prefix, currentCodeGhost);

      if (data.trajectory && data.trajectory.length > 0) {
        renderCodeTrajectory(data.trajectory);
      }
    } catch (err) {
      console.warn("Autocomplete error:", err);
    }
  }

  function renderCodeTrajectory(steps) {
    if (!codeTrajectorySteps) return;
    if (codeStepIndicator) codeStepIndicator.innerText = `${steps.length - 1 < 10 ? "0" : ""}${steps.length - 1} STEPS`;
    codeTrajectorySteps.innerHTML = "";

    steps.forEach((stepText, idx) => {
      const row = document.createElement("div");
      row.className = "step-row";

      const badge = document.createElement("div");
      badge.className = "step-badge";
      badge.innerHTML = `<span>STAGE ${idx < 10 ? "0" : ""}${idx}</span><span>${idx === 0 ? "ALL [MASK] SPAN" : (idx === steps.length - 1 ? "100% UNMASKED" : "PARALLEL DEMASK")}</span>`;

      const code = document.createElement("div");
      code.className = "step-code";
      code.innerText = stepText.trim().length > 0 ? stepText : "[ALL MASKED]";

      row.appendChild(badge);
      row.appendChild(code);
      codeTrajectorySteps.appendChild(row);
    });
  }

  if (codeEditor) {
    codeEditor.addEventListener("keydown", (e) => {
      if (e.key === "Tab" && currentCodeGhost) {
        e.preventDefault();
        const cursor = codeEditor.selectionStart;
        const text = codeEditor.value;
        const newText = text.substring(0, cursor) + currentCodeGhost + text.substring(cursor);
        codeEditor.value = newText;
        codeEditor.selectionStart = codeEditor.selectionEnd = cursor + currentCodeGhost.length;
        clearCodeGhost();
        updateCodeLineNumbers();
        return;
      }

      if (e.key === "Escape") {
        clearCodeGhost();
        return;
      }

      if (e.ctrlKey && e.code === "Space") {
        e.preventDefault();
        triggerCodeAutocomplete();
        return;
      }
    });

    codeEditor.addEventListener("input", () => {
      updateCodeLineNumbers();
      clearTimeout(codeDebounceTimer);
      codeDebounceTimer = setTimeout(triggerCodeAutocomplete, 60);
    });
  }

  document.querySelectorAll(".brut-preset[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-preset");
      if (CODE_PRESETS[key] && codeEditor) {
        codeEditor.value = CODE_PRESETS[key];
        codeEditor.selectionStart = codeEditor.selectionEnd = codeEditor.value.length;
        codeEditor.focus();
        updateCodeLineNumbers();
        triggerCodeAutocomplete();
      }
    });
  });

  if (btnClearCode && codeEditor) {
    btnClearCode.addEventListener("click", () => {
      codeEditor.value = "";
      clearCodeGhost();
      updateCodeLineNumbers();
      if (codeTrajectorySteps) {
        codeTrajectorySteps.innerHTML = `<div class="empty-state"><span class="empty-ascii">[ STANDBY ]</span><p>Type code in the editor to inspect real-time parallel unmasking stages.</p></div>`;
      }
    });
  }

  const writingEditor = document.getElementById("writing-editor");
  const writingGhostLayer = document.getElementById("writing-ghost-layer");
  const writingTaskSelect = document.getElementById("writing-task-select");
  const btnRunWriting = document.getElementById("btn-run-writing");
  const btnClearWriting = document.getElementById("btn-clear-writing");
  const writingResultBox = document.getElementById("writing-result-box");
  const writingStatusLabel = document.getElementById("writing-status-label");

  let currentWritingGhost = "";
  let writingDebounceTimer = null;

  const WRITING_PRESETS = {
    "email-followup": "Hi Sarah,\n\nThanks for sending over the project timeline. I took a look at the proposed launch dates, and I believe we should ",
    "fill-transition": "Our engineering team completed the core diffusion infilling benchmarks. [MASK] we are now ready to deploy the model directly on edge devices.",
    "typo-repair": "We are thrilled to ~anounce~ our new ~releaze~ with ultra low ~latensy~ on mobile devices.",
    "pr-summary": "### Summary of Changes\n- Integrated Walsh-Hadamard fast transform for O(N log N) MLP\n- Implemented bidirectional diffusion infilling to support ",
  };

  document.querySelectorAll(".brut-preset.writing-preset").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-wpreset");
      if (WRITING_PRESETS[key] && writingEditor) {
        writingEditor.value = WRITING_PRESETS[key];
        writingEditor.selectionStart = writingEditor.selectionEnd = writingEditor.value.length;
        writingEditor.focus();
        
        if (key === "fill-transition") {
          writingTaskSelect.value = "fill-blanks";
        } else if (key === "typo-repair") {
          writingTaskSelect.value = "denoise";
        } else {
          writingTaskSelect.value = "smart-compose";
        }

        runWritingTask();
      }
    });
  });

  async function triggerWritingGhost() {
    if (!writingEditor || writingTaskSelect.value !== "smart-compose") return;
    const cursor = writingEditor.selectionStart;
    const text = writingEditor.value;
    const prefix = text.substring(0, cursor);
    const suffix = text.substring(cursor);

    if (prefix.trim().length === 0) {
      if (writingGhostLayer) writingGhostLayer.innerHTML = "";
      currentWritingGhost = "";
      return;
    }

    try {
      const resp = await fetch("/api/smart_compose", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prefix: prefix,
          suffix: suffix,
          max_tokens: 16,
          num_steps: 4,
          temperature: 0.0,
          stop_at_sentence: true,
        }),
      });

      if (!resp.ok) return;
      const data = await resp.json();
      currentWritingGhost = data.completion || "";

      updateMetrics(data.latency_ms, data.tokens_per_sec, data.confidence);

      if (writingGhostLayer) {
        if (!currentWritingGhost) {
          writingGhostLayer.innerHTML = "";
        } else {
          writingGhostLayer.innerHTML = `${escapeHtml(prefix)}<span class="ghost-text">${escapeHtml(currentWritingGhost)}</span>`;
        }
      }
    } catch (e) {
      console.warn("Smart compose ghost error:", e);
    }
  }

  async function runWritingTask() {
    if (!writingEditor) return;
    const text = writingEditor.value;
    const task = writingTaskSelect.value;

    if (!text.trim()) {
      writingResultBox.innerHTML = `<span class="empty-state-text">// Buffer empty. Enter text or choose a preset.</span>`;
      return;
    }

    if (writingStatusLabel) writingStatusLabel.innerText = "DIFFUSING...";

    try {
      if (task === "smart-compose") {
        const cursor = writingEditor.selectionStart;
        const prefix = text.substring(0, cursor);
        const suffix = text.substring(cursor);

        const resp = await fetch("/api/smart_compose", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            prefix: prefix,
            suffix: suffix,
            max_tokens: 16,
            num_steps: 4,
          }),
        });
        const data = await resp.json();
        updateMetrics(data.latency_ms, data.tokens_per_sec, data.confidence);
        writingResultBox.innerHTML = `<div style="font-family:var(--font-mono); font-size:0.7rem; color:var(--text-muted); margin-bottom:0.4rem;">[ COMPOSER INFILL ]</div><div style="color:var(--text-pure);">${escapeHtml(prefix)}<span class="writing-infilled-span">${escapeHtml(data.completion)}</span>${escapeHtml(suffix)}</div>`;
      } else if (task === "fill-blanks") {
        const resp = await fetch("/api/fill_blanks", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            template: text,
            tokens_per_blank: 8,
            num_steps: 4,
          }),
        });
        const data = await resp.json();
        updateMetrics(data.latency_ms, data.tokens_per_sec, data.confidence);
        writingResultBox.innerHTML = `<div style="font-family:var(--font-mono); font-size:0.7rem; color:var(--text-muted); margin-bottom:0.4rem;">[ INFILLED TEMPLATE ]</div><div>${escapeHtml(data.filled_text)}</div><div style="margin-top:0.6rem; font-family:var(--font-mono); font-size:0.7rem; color:var(--text-secondary);">INFILLED SPAN: <span class="writing-infilled-span">${escapeHtml(data.infilled_span)}</span></div>`;
      } else if (task === "denoise") {
        const resp = await fetch("/api/denoise", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            text: text,
            num_steps: 4,
          }),
        });
        const data = await resp.json();
        updateMetrics(data.latency_ms || 35, data.tokens_per_sec || 200, data.confidence || 0.85);
        writingResultBox.innerHTML = `<div style="font-family:var(--font-mono); font-size:0.7rem; color:var(--text-muted); margin-bottom:0.4rem;">[ RESTORED OUTPUT ]</div><div style="color:var(--text-pure); font-weight:600;">${escapeHtml(data.filled_text || data.denoised_text || "")}</div>`;
      }

      if (writingStatusLabel) writingStatusLabel.innerText = "COMPLETED";
    } catch (e) {
      if (writingStatusLabel) writingStatusLabel.innerText = "ERROR";
      writingResultBox.innerHTML = `<span style="color:#ffffff; background:#333; padding:2px 6px;">[DIFFUSION FAILED: ${escapeHtml(e.message)}]</span>`;
    }
  }

  if (writingEditor) {
    writingEditor.addEventListener("input", () => {
      clearTimeout(writingDebounceTimer);
      writingDebounceTimer = setTimeout(triggerWritingGhost, 75);
    });

    writingEditor.addEventListener("keydown", (e) => {
      if (e.key === "Tab" && currentWritingGhost && writingTaskSelect.value === "smart-compose") {
        e.preventDefault();
        const cursor = writingEditor.selectionStart;
        const text = writingEditor.value;
        writingEditor.value = text.substring(0, cursor) + currentWritingGhost + text.substring(cursor);
        writingEditor.selectionStart = writingEditor.selectionEnd = cursor + currentWritingGhost.length;
        if (writingGhostLayer) writingGhostLayer.innerHTML = "";
        currentWritingGhost = "";
        return;
      }

      if (e.ctrlKey && e.key === "Enter") {
        e.preventDefault();
        runWritingTask();
      }
    });
  }

  if (btnRunWriting) {
    btnRunWriting.addEventListener("click", runWritingTask);
  }

  if (btnClearWriting && writingEditor) {
    btnClearWriting.addEventListener("click", () => {
      writingEditor.value = "";
      if (writingGhostLayer) writingGhostLayer.innerHTML = "";
      currentWritingGhost = "";
      writingResultBox.innerHTML = `<span class="empty-state-text">// Buffer cleared.</span>`;
    });
  }

  const trajPrefix = document.getElementById("traj-prefix");
  const trajSuffix = document.getElementById("traj-suffix");
  const trajTokens = document.getElementById("traj-tokens");
  const trajSteps = document.getElementById("traj-steps");
  const btnRunTraj = document.getElementById("btn-run-trajectory");
  const trajSlider = document.getElementById("traj-slider");
  const currentStepBadge = document.getElementById("current-step-badge");
  const tokensFlowContainer = document.getElementById("tokens-flow-container");
  const allStepsList = document.getElementById("all-steps-list");
  const sliderTicks = document.getElementById("slider-ticks");

  let recordedTrajectory = [];
  let currentFinalConfidence = 0.85;

  async function runTrajectoryVisualization() {
    if (!trajPrefix) return;
    const prefix = trajPrefix.value;
    const suffix = trajSuffix.value;
    const tokens = parseInt(trajTokens.value, 10);
    const steps = parseInt(trajSteps.value, 10);

    tokensFlowContainer.innerHTML = `<span class="empty-state-text">// RUNNING ${steps} REVERSE DIFFUSION PASSES...</span>`;

    try {
      const resp = await fetch("/api/complete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prefix: prefix,
          suffix: suffix,
          max_tokens: tokens,
          num_steps: steps,
          temperature: 0.0,
          return_trajectory: true,
        }),
      });

      if (!resp.ok) throw new Error("API invocation failed");
      const data = await resp.json();
      recordedTrajectory = data.trajectory || [];
      currentFinalConfidence = data.confidence || 0.85;

      updateMetrics(data.latency_ms, data.tokens_per_sec, data.confidence);

      const numStepsExecuted = recordedTrajectory.length - 1;
      trajSlider.min = 0;
      trajSlider.max = numStepsExecuted;
      trajSlider.value = numStepsExecuted;

      sliderTicks.innerHTML = "";
      for (let i = 0; i <= numStepsExecuted; i++) {
        const tick = document.createElement("span");
        tick.innerText = i === 0 ? "T=1.0 (MASK)" : (i === numStepsExecuted ? `STEP ${i < 10 ? "0" : ""}${i} (CLEAN)` : `STEP ${i < 10 ? "0" : ""}${i}`);
        sliderTicks.appendChild(tick);
      }

      renderTrajectoryAtStep(numStepsExecuted);
      renderAllStepsChronological(recordedTrajectory);
    } catch (e) {
      tokensFlowContainer.innerHTML = `<span style="color:#fff; background:#444; padding:2px 6px;">[DIFFUSION FAILED: ${escapeHtml(e.message)}]</span>`;
    }
  }

  function renderTrajectoryAtStep(stepIdx) {
    if (!recordedTrajectory || recordedTrajectory.length === 0) return;
    const stepText = recordedTrajectory[stepIdx] || "";
    const isFinal = stepIdx === recordedTrajectory.length - 1;

    currentStepBadge.innerText = `STEP ${stepIdx < 10 ? "0" : ""}${stepIdx} / ${recordedTrajectory.length - 1 < 10 ? "0" : ""}${recordedTrajectory.length - 1} (${isFinal ? "CRYSTALLIZED CLEAN" : (stepIdx === 0 ? "INITIAL MASK SPAN" : "PARTIAL UNMASKING")})`;

    tokensFlowContainer.innerHTML = "";

    const prefPill = document.createElement("div");
    prefPill.className = "token-cell cell-anchor";
    prefPill.innerText = trajPrefix.value;
    tokensFlowContainer.appendChild(prefPill);

    if (stepIdx === 0 || !stepText.trim()) {
      const maskPill = document.createElement("div");
      maskPill.className = "token-cell cell-mask";
      maskPill.innerText = `[${trajTokens.value} MASK TOKENS]`;
      tokensFlowContainer.appendChild(maskPill);
    } else {
      const words = stepText.split(/(\s+)/);
      words.forEach((w) => {
        if (!w) return;
        const pill = document.createElement("div");
        pill.className = `token-cell ${currentFinalConfidence >= 0.8 ? "cell-high" : "cell-med"}`;
        pill.innerText = w;
        tokensFlowContainer.appendChild(pill);
      });
    }

    if (trajSuffix.value) {
      const suffPill = document.createElement("div");
      suffPill.className = "token-cell cell-anchor";
      suffPill.innerText = trajSuffix.value;
      tokensFlowContainer.appendChild(suffPill);
    }
  }

  function renderAllStepsChronological(steps) {
    allStepsList.innerHTML = "";
    steps.forEach((text, i) => {
      const row = document.createElement("div");
      row.className = "step-row";

      const badge = document.createElement("div");
      badge.className = "step-badge";
      badge.innerHTML = `<span>STAGE ${i < 10 ? "0" : ""}${i} // ${steps.length - 1 < 10 ? "0" : ""}${steps.length - 1}</span><span>${i === 0 ? "ALL MASKED [M]" : (i === steps.length - 1 ? "100% CRYSTALLIZED" : "PARALLEL RESOLUTION")}</span>`;

      const code = document.createElement("div");
      code.className = "step-code";
      code.innerText = text.trim().length > 0 ? text : "[ALL MASKED]";

      row.appendChild(badge);
      row.appendChild(code);
      allStepsList.appendChild(row);
    });
  }

  if (trajSlider) {
    trajSlider.addEventListener("input", () => {
      renderTrajectoryAtStep(parseInt(trajSlider.value, 10));
    });
  }

  if (btnRunTraj) {
    btnRunTraj.addEventListener("click", runTrajectoryVisualization);
  }

  const btnCopyContinue = document.getElementById("btn-copy-continue");
  const codeContinueJson = document.getElementById("code-continue-json");
  const btnCopyCurl = document.getElementById("btn-copy-curl");
  const codeCurl = document.getElementById("code-curl");

  function copyToClipboard(button, text) {
    navigator.clipboard.writeText(text).then(() => {
      const oldText = button.innerText;
      button.innerText = "[ COPIED! ]";
      button.style.background = "#ffffff";
      button.style.color = "#000000";
      setTimeout(() => {
        button.innerText = oldText;
        button.style.background = "";
        button.style.color = "";
      }, 1800);
    });
  }

  if (btnCopyContinue && codeContinueJson) {
    btnCopyContinue.addEventListener("click", () => {
      copyToClipboard(btnCopyContinue, codeContinueJson.innerText);
    });
  }

  if (btnCopyCurl && codeCurl) {
    btnCopyCurl.addEventListener("click", () => {
      copyToClipboard(btnCopyCurl, codeCurl.innerText);
    });
  }
});
