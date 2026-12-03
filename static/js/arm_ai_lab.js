/**
 * arm_ai_lab.js
 * Laboratorio Visual Interactivo en Tiempo Real para el Brazo Robotico 3D:
 *   1. Red Neuronal Convolucional 2D (CNN): Camara RGB 32x32, Saliencia y Mapas Conv1/Conv2.
 *   2. Machine Learning Clasico: Velocimetro de Riesgo SLA (RF vs Logistica) y Energia.
 *   3. Deep Learning (MLP 4 capas): Grafo neuronal activo (20->96->96->48->8) y control 3D.
 *   4. Modal de Resultados de Ejecucion: Curvas por epoca y Matrices de Confusion en Canvas.
 */

document.addEventListener("DOMContentLoaded", () => {
  const labCard = document.getElementById("armAiLabCard");
  if (!labCard) return;

  const ui = {
    btnTopScan: document.getElementById("armBtnScanCnn"),
    btnJumpLab: document.getElementById("armBtnJumpLab"),
    btnTopMetrics: document.getElementById("armBtnAiMetrics"),
    btnLabPipeline: document.getElementById("aiLabRunPipelineBtn"),
    btnToggleAll: document.getElementById("aiLabToggleAllBtn"),
    btnLabMetrics: document.getElementById("aiLabOpenMetricsBtn"),
    btnJumpTop: document.getElementById("aiLabJumpTopBtn"),
    scanHud: document.getElementById("armCnnScanHud"),
    panelsGrid: document.getElementById("aiLabPanelsGrid"),
    stagePanes: labCard.querySelectorAll("[data-ai-pane]"),
    rubricJumpBtns: document.querySelectorAll("#sectionBrazo [data-arm-jump]"),

    // Modo Antes vs Ahora y muestra en banda
    modeAiBtn: document.getElementById("armModeAiBtn"),
    modeClassicBtn: document.getElementById("armModeClassicBtn"),
    sampleBtns: document.querySelectorAll("#sectionBrazo [data-cnn-cls]"),
    binChips: document.querySelectorAll("#armBinsLegend [data-bin-cargo]"),
    btnRandomWaste: document.getElementById("armBtnRandomWaste"),
    btnPresetClean: document.getElementById("aiCnnPresetClean"),
    btnPresetStress: document.getElementById("aiCnnPresetStress"),
    btnSync3d: document.getElementById("aiCnnSync3dBtn"),
    cnnLatency: document.getElementById("aiCnnLatency"),
    cnnOverlayLabel: document.getElementById("aiCnnOverlayLabel"),
    cnnInputCanvas: document.getElementById("aiCnnInputCanvas"),
    cnnMapsCanvas: document.getElementById("aiCnnMapsCanvas"),
    cnnAngle: document.getElementById("aiCnnAngle"),
    cnnAngleVal: document.getElementById("aiCnnAngleVal"),
    cnnNoise: document.getElementById("aiCnnNoise"),
    cnnNoiseVal: document.getElementById("aiCnnNoiseVal"),
    cnnOcclusion: document.getElementById("aiCnnOcclusion"),
    cnnSaliency: document.getElementById("aiCnnSaliency"),
    cnnProbs: document.getElementById("aiCnnProbs"),
    cnnCompareBox: document.getElementById("aiCnnCompareBox"),

    // ML
    mlLatency: document.getElementById("aiMlLatency"),
    mlGaugeCanvas: document.getElementById("aiMlGaugeCanvas"),
    mlRiskBadge: document.getElementById("aiMlRiskBadge"),
    mlPredEnergy: document.getElementById("aiMlPredEnergy"),
    mlPredBar: document.getElementById("aiMlPredBar"),
    mlActualEnergy: document.getElementById("aiMlActualEnergy"),
    mlActualBar: document.getElementById("aiMlActualBar"),
    mlFeatureBars: document.getElementById("aiMlFeatureBars"),

    // DL
    dlLatency: document.getElementById("aiDlLatency"),
    dlNetCanvas: document.getElementById("aiDlNetCanvas"),
    dlActionsGrid: document.getElementById("aiDlActionsGrid"),
    dlVsBox: document.getElementById("aiDlVsBox"),
    dlApplyBtn: document.getElementById("aiDlApplyBtn"),

    // Stepper en vivo
    stepper: document.getElementById("aiPipelineStepper"),
    stepCnnText: document.getElementById("aiStepCnnStatus"),
    stepMlText: document.getElementById("aiStepMlStatus"),
    stepDlText: document.getElementById("aiStepDlStatus"),

    // Graficas inline en la seccion 3 (Resultados de Ejecucion)
    inlineKpiStrip: document.getElementById("aiInlineKpiStrip"),
    inlineChartCnnHistory: document.getElementById("aiInlineChartCnnHistory"),
    inlineChartCnnConfusion: document.getElementById("aiInlineChartCnnConfusion"),
    inlineChartDlHistory: document.getElementById("aiInlineChartDlHistory"),
    inlineChartMlSummary: document.getElementById("aiInlineChartMlSummary"),

    // Modal Metricas
    metricsModal: document.getElementById("armAiMetricsModal"),
    metricsClose: document.getElementById("armAiMetricsClose"),
    metricsKpiStrip: document.getElementById("aiMetricsKpiStrip"),
    chartCnnHistory: document.getElementById("aiChartCnnHistory"),
    chartCnnConfusion: document.getElementById("aiChartCnnConfusion"),
    chartDlHistory: document.getElementById("aiChartDlHistory"),
    chartMlSummary: document.getElementById("aiChartMlSummary"),
    metricsInterpretation: document.getElementById("aiMetricsInterpretation")
  };

  const aiState = {
    systemMode: "ai", // "ai" | "classic"
    activeSeed: 101,
    classIndex: 0,
    stressCursorByClass: [0, 0, 0],
    extraColorJitter: null,
    lastVision: null,
    lastAudit: null,
    lastArmEnergy: null,
    lastArmFound: null,
    metricsCache: null,
    visionSeq: 0,
    auditSeq: 0,
    visionAbort: null,
    auditAbort: null,
    sliderDebounceTimer: null,
    scanTimer: null,
    lastFocusedEl: null
  };

  const CARGO_TO_CLASS = {
    battery_module: 0,
    door_panel: 1,
    ecu_sensor: 2
  };

  const CLASS_TO_CARGO = ["battery_module", "door_panel", "ecu_sensor"];

  const BIN_SHORT_NAMES = {
    battery_module: "Boveda Litio",
    door_panel: "Cont. Cortantes",
    ecu_sensor: "Camara Plomo"
  };

  const COLOR_HEX_TO_INT = {
    "#38bdf8": 0x38bdf8,
    "#f59e0b": 0xf59e0b,
    "#10b981": 0x10b981
  };

  const STRESS_PROFILES_BY_CLASS = [
    [
      { seed: 1, angle: 60, noise: 22 },
      { seed: 3, angle: 130, noise: 26 },
      { seed: 6, angle: 235, noise: 32 },
      { seed: 7, angle: 270, noise: 20 },
      { seed: 9, angle: 340, noise: 24 },
      { seed: 12, angle: 90, noise: 30 }
    ],
    [
      { seed: 4, angle: 165, noise: 28 },
      { seed: 9, angle: 340, noise: 24 },
      { seed: 11, angle: 55, noise: 28 },
      { seed: 12, angle: 90, noise: 30 },
      { seed: 15, angle: 195, noise: 22 },
      { seed: 16, angle: 230, noise: 24 }
    ],
    [
      { seed: 3, angle: 130, noise: 26 },
      { seed: 4, angle: 165, noise: 28 },
      { seed: 5, angle: 200, noise: 30 },
      { seed: 6, angle: 235, noise: 32 },
      { seed: 13, angle: 125, noise: 32 },
      { seed: 14, angle: 160, noise: 20 }
    ]
  ];

  function pickNextStressProfile(clsIdx) {
    const list = STRESS_PROFILES_BY_CLASS[clsIdx] || STRESS_PROFILES_BY_CLASS[0];
    const cur = aiState.stressCursorByClass[clsIdx] || 0;
    const picked = list[cur % list.length];
    aiState.stressCursorByClass[clsIdx] = (cur + 1) % list.length;
    return picked;
  }

  function syncPresetButtonsActive(activeBtn) {
    [ui.btnRandomWaste, ui.btnPresetClean, ui.btnPresetStress].forEach((b) => {
      if (b) b.classList.toggle("active", b === activeBtn);
    });
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function isDark() {
    const t = document.documentElement.getAttribute("data-theme");
    if (t === "dark") return true;
    if (t === "light") return false;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  }

  function selectInspectorStage(stepKey) {
    if (ui.stepper) {
      ui.stepper.querySelectorAll("[data-ai-step]").forEach((btn) => {
        const active = btn.getAttribute("data-ai-step") === stepKey;
        btn.classList.toggle("is-selected", active);
        btn.setAttribute("aria-selected", String(active));
      });
    }
    ui.stagePanes.forEach((pane) => {
      pane.classList.toggle("is-stage-visible", pane.getAttribute("data-ai-pane") === stepKey);
    });
    if (stepKey === "cnn" && aiState.lastVision) {
      drawCnnVisionCanvases(aiState.lastVision);
    } else if (stepKey === "ml" && aiState.lastAudit && aiState.lastAudit.ml_audit) {
      drawMlGauge(aiState.lastAudit.ml_audit.rf_safe_probability, aiState.lastAudit.ml_audit.lr_safe_probability);
    } else if (stepKey === "dl" && aiState.lastAudit && aiState.lastAudit.dl_controller) {
      drawDlNetworkGraph(aiState.lastAudit.dl_controller);
    } else if (stepKey === "cspace" && window.ArmTwinBridge && typeof window.ArmTwinBridge.redrawCspace === "function") {
      window.ArmTwinBridge.redrawCspace();
    }
  }

  function setStepperStage(stepKey, mode, text) {
    if (ui.stepper) {
      const item = ui.stepper.querySelector(`[data-ai-step="${stepKey}"]`);
      if (item) {
        item.classList.remove("is-active", "is-done", "is-warn");
        if (mode === "active") item.classList.add("is-active");
        else if (mode === "warn") item.classList.add("is-warn");
        else item.classList.add("is-done");
      }
    }
    const textEl = stepKey === "cnn" ? ui.stepCnnText : stepKey === "ml" ? ui.stepMlText : ui.stepDlText;
    if (textEl && text) textEl.textContent = text;
  }

  function flashArmCardFeedback() {
    const armCard = document.getElementById("robotArmCard");
    if (!armCard) return;
    armCard.classList.remove("arm-sync-flash");
    void armCard.offsetWidth;
    armCard.classList.add("arm-sync-flash");
    setTimeout(() => armCard.classList.remove("arm-sync-flash"), 950);
  }

  function scrollToElementSafe(targetEl) {
    if (!targetEl) return;
    if (typeof window.scrollPageToElement === "function") {
      window.scrollPageToElement(targetEl, true);
      return;
    }
    const topNav = document.getElementById("topNavBar");
    const navH = topNav ? Math.ceil(topNav.getBoundingClientRect().height) : 64;
    const curY = window.scrollY || document.documentElement.scrollTop || document.body.scrollTop || 0;
    const y = Math.max(0, Math.round(curY + targetEl.getBoundingClientRect().top - navH - 14));
    window.scrollTo({ top: y, behavior: "smooth" });
  }

  function scrollToArmStage() {
    // En movil/tablet (< 980px), aterrizar directamente en la escena 3D en vez de quedar arriba en los botones
    const dualStage = document.querySelector("#robotArmCard .arm-dual-stage");
    const armCard = document.getElementById("robotArmCard");
    const target = (window.innerWidth < 980 && dualStage) ? dualStage : armCard;
    scrollToElementSafe(target);
  }

  function activationColor(val) {
    const v = Math.max(0, Math.min(1, val));
    if (v < 0.35) {
      const t = v / 0.35;
      return [
        Math.round(15 + t * 18),
        Math.round(23 + t * 88),
        Math.round(52 + t * 92)
      ];
    }
    if (v < 0.72) {
      const t = (v - 0.35) / 0.37;
      return [
        Math.round(33 + t * 47),
        Math.round(111 + t * 79),
        Math.round(144 - t * 42)
      ];
    }
    const t = (v - 0.72) / 0.28;
    return [
      Math.round(80 + t * 170),
      Math.round(190 + t * 42),
      Math.round(102 - t * 68)
    ];
  }

  // =========================================================================
  // 1. RENDERIZADO DE CAMARA CENITAL + SALIENCIA + MAPAS CONV1 / CONV2
  // =========================================================================
  function drawCnnVisionCanvases(vision) {
    if (!vision || !ui.cnnInputCanvas || !ui.cnnMapsCanvas) return;
    const ctxIn = ui.cnnInputCanvas.getContext("2d");
    const w = ui.cnnInputCanvas.width;
    const h = ui.cnnInputCanvas.height;
    const N = vision.rgb_grid.length;
    const cellW = w / N;
    const cellH = h / N;
    const showSal = ui.cnnSaliency && ui.cnnSaliency.checked;

    if (ui.cnnOverlayLabel) {
      ui.cnnOverlayLabel.textContent = showSal ? "Camara + Saliencia" : "Solo Camara RGB";
    }

    ctxIn.clearRect(0, 0, w, h);
    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        let [r, g, b] = vision.rgb_grid[y][x];
        if (showSal && vision.saliency_grid && vision.saliency_grid[y]) {
          const s = vision.saliency_grid[y][x] || 0;
          if (s > 0.28) {
            const alpha = Math.min(0.68, (s - 0.28) * 0.92);
            r = Math.round(r * (1 - alpha) + 250 * alpha);
            g = Math.round(g * (1 - alpha) + (s > 0.65 ? 204 : 90) * alpha);
            b = Math.round(b * (1 - alpha) + 35 * alpha);
          }
        }
        ctxIn.fillStyle = `rgb(${r},${g},${b})`;
        ctxIn.fillRect(Math.floor(x * cellW), Math.floor(y * cellH), Math.ceil(cellW), Math.ceil(cellH));
      }
    }

    ctxIn.strokeStyle = "rgba(56, 189, 248, 0.78)";
    ctxIn.lineWidth = 1.5;
    const m = 12;
    const L = 14;
    ctxIn.beginPath();
    ctxIn.moveTo(m, m + L); ctxIn.lineTo(m, m); ctxIn.lineTo(m + L, m);
    ctxIn.moveTo(w - m - L, m); ctxIn.lineTo(w - m, m); ctxIn.lineTo(w - m, m + L);
    ctxIn.moveTo(m, h - m - L); ctxIn.lineTo(m, h - m); ctxIn.lineTo(m + L, h - m);
    ctxIn.moveTo(w - m - L, h - m); ctxIn.lineTo(w - m, h - m); ctxIn.lineTo(w - m, h - m - L);
    ctxIn.stroke();

    const ctxMap = ui.cnnMapsCanvas.getContext("2d");
    const mw = ui.cnnMapsCanvas.width;
    const mh = ui.cnnMapsCanvas.height;
    ctxMap.fillStyle = "#0b1120";
    ctxMap.fillRect(0, 0, mw, mh);

    const scale = mw / 160;
    const drawTileRow = (maps, yOffset, rowLabel) => {
      ctxMap.fillStyle = "#94a3b8";
      ctxMap.font = `600 ${Math.round(9 * scale)}px 'IBM Plex Mono', monospace`;
      ctxMap.fillText(rowLabel, 6 * scale, (yOffset + 10) * scale);

      const tileSize = 33 * scale;
      const gap = 5 * scale;
      const startX = 6 * scale;
      const startY = (yOffset + 15) * scale;

      (maps || []).slice(0, 4).forEach((mp, idx) => {
        const tx = startX + idx * (tileSize + gap);
        const grid = mp.grid;
        const gN = grid.length;
        const px = tileSize / gN;
        for (let r = 0; r < gN; r++) {
          for (let c = 0; c < gN; c++) {
            const [cr, cg, cb] = activationColor(grid[r][c]);
            ctxMap.fillStyle = `rgb(${cr},${cg},${cb})`;
            ctxMap.fillRect(Math.floor(tx + c * px), Math.floor(startY + r * px), Math.ceil(px), Math.ceil(px));
          }
        }
        ctxMap.strokeStyle = "rgba(148, 163, 184, 0.42)";
        ctxMap.lineWidth = Math.max(1, 0.8 * scale);
        ctxMap.strokeRect(tx, startY, tileSize, tileSize);

        ctxMap.fillStyle = "#cbd5e1";
        ctxMap.font = `500 ${Math.round(8 * scale)}px 'IBM Plex Mono', monospace`;
        ctxMap.fillText(`F#${mp.filter_index}`, tx + 2 * scale, startY + tileSize + 10 * scale);
      });
    };

    drawTileRow(vision.conv1_maps, 4, "CONV1 (16x16 · Bordes)");
    drawTileRow(vision.conv2_maps, 82, "CONV2 (8x8 · Morfologia)");
  }

  function renderCnnPanel(vision) {
    aiState.lastVision = vision;
    if (ui.cnnLatency) ui.cnnLatency.textContent = `${vision.inference_time_ms} ms`;
    drawCnnVisionCanvases(vision);

    if (ui.cnnProbs) {
      ui.cnnProbs.innerHTML = vision.probabilities.map((p) => {
        const pct = (p.probability * 100).toFixed(1);
        return `
          <div class="ai-prob-row">
            <div class="ai-prob-head">
              <span>${escapeHtml(p.name)}</span>
              <strong>${pct}%</strong>
            </div>
            <div class="ai-prob-track">
              <div class="ai-prob-fill" style="width:${Math.max(2, pct)}%; background:${escapeHtml(p.color_hex)}"></div>
            </div>
          </div>
        `;
      }).join("");
    }

    if (ui.cnnCompareBox) {
      const rb = vision.rule_baseline;
      const cnnOk = vision.is_correct ? "Acierto" : "Desvio";
      const ruleOk = rb.is_correct
        ? `Reglas de color tambien acertaron (${escapeHtml(rb.predicted_name)})`
        : `<strong style="color:var(--crimson)">Reglas fijas por color FALLARON (${escapeHtml(rb.predicted_name)})</strong>`;
      ui.cnnCompareBox.innerHTML =
        `<strong>CNN: ${escapeHtml(vision.predicted_name)} (${(vision.confidence * 100).toFixed(1)}% · ${cnnOk})</strong><br>` +
        `Contraste deductivo: ${ruleOk}.<br>` +
        `<span>Protocolo social: ${escapeHtml(vision.hazard_profile.containment_protocol)}.</span>`;
    }
    setStepperStage("cnn", vision.is_correct ? "done" : "warn", `${vision.predicted_name} (${(vision.confidence * 100).toFixed(0)}%)`);
  }

  function updateSliderLabelsOnly() {
    const angle = parseFloat(ui.cnnAngle ? ui.cnnAngle.value : 25) || 0;
    const noisePct = parseFloat(ui.cnnNoise ? ui.cnnNoise.value : 8) || 0;
    if (ui.cnnAngleVal) ui.cnnAngleVal.textContent = `${Math.round(angle)}°`;
    if (ui.cnnNoiseVal) ui.cnnNoiseVal.textContent = `${Math.round(noisePct)}%`;
  }

  async function requestCnnVision(seedOverride = null) {
    const seq = ++aiState.visionSeq;
    updateSliderLabelsOnly();

    if (aiState.visionAbort) {
      aiState.visionAbort.abort();
    }
    const ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
    aiState.visionAbort = ctrl;

    const angle = parseFloat(ui.cnnAngle ? ui.cnnAngle.value : 25) || 0;
    const noisePct = parseFloat(ui.cnnNoise ? ui.cnnNoise.value : 8) || 0;
    const occlusion = Boolean(ui.cnnOcclusion && ui.cnnOcclusion.checked);
    const jitter = aiState.extraColorJitter !== null
      ? aiState.extraColorJitter
      : Math.min(0.16, 0.03 + (noisePct / 100.0) * 0.35);

    try {
      const bodyPayload = {
        class_index: aiState.classIndex,
        angle_deg: angle,
        noise_level: noisePct / 100.0,
        color_jitter: jitter,
        occlusion
      };
      const effSeed = seedOverride !== null ? seedOverride : aiState.activeSeed;
      if (effSeed !== null && effSeed !== undefined) bodyPayload.seed = effSeed;

      const resp = await fetch("/api/arm/ai/vision", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(bodyPayload),
        signal: ctrl ? ctrl.signal : undefined
      });
      const json = await resp.json();
      if (seq !== aiState.visionSeq || json.status !== "success") return null;
      renderCnnPanel(json.data);
      return json.data;
    } catch (err) {
      return null;
    }
  }

  function scheduleDebouncedVision() {
    aiState.extraColorJitter = null;
    updateSliderLabelsOnly();
    if (aiState.sliderDebounceTimer) clearTimeout(aiState.sliderDebounceTimer);
    aiState.sliderDebounceTimer = setTimeout(() => {
      requestCnnVision();
    }, 75);
  }

  // =========================================================================
  // 2. RENDERIZADO DE MACHINE LEARNING CLASICO (GAUGE + ENERGIA + IMPORTANCIAS)
  // =========================================================================
  function drawMlGauge(rfSafeProb, lrSafeProb) {
    if (!ui.mlGaugeCanvas) return;
    const ctx = ui.mlGaugeCanvas.getContext("2d");
    const w = ui.mlGaugeCanvas.width;
    const h = ui.mlGaugeCanvas.height;
    ctx.clearRect(0, 0, w, h);

    const cx = w / 2;
    const cy = h - 18;
    const rOuter = 86;
    const rInner = 66;
    const dark = isDark();

    ctx.lineCap = "round";
    ctx.lineWidth = 12;
    ctx.strokeStyle = dark ? "rgba(255,255,255,0.10)" : "rgba(30,42,51,0.10)";
    ctx.beginPath();
    ctx.arc(cx, cy, rOuter, Math.PI, 0, false);
    ctx.stroke();

    ctx.lineWidth = 7;
    ctx.beginPath();
    ctx.arc(cx, cy, rInner, Math.PI, 0, false);
    ctx.stroke();

    const rfAngle = Math.PI + Math.max(0.02, Math.min(1, rfSafeProb)) * Math.PI;
    ctx.lineWidth = 12;
    ctx.strokeStyle = rfSafeProb >= 0.7 ? "#2F6F63" : rfSafeProb >= 0.42 ? "#C98A3E" : "#9E3838";
    ctx.beginPath();
    ctx.arc(cx, cy, rOuter, Math.PI, rfAngle, false);
    ctx.stroke();

    const lrAngle = Math.PI + Math.max(0.02, Math.min(1, lrSafeProb)) * Math.PI;
    ctx.lineWidth = 7;
    ctx.strokeStyle = "#6366f1";
    ctx.beginPath();
    ctx.arc(cx, cy, rInner, Math.PI, lrAngle, false);
    ctx.stroke();

    ctx.fillStyle = dark ? "#E8E4D8" : "#1E2A33";
    ctx.font = "700 20px 'IBM Plex Mono', monospace";
    ctx.textAlign = "center";
    ctx.fillText(`${(rfSafeProb * 100).toFixed(1)}%`, cx, cy - 22);

    ctx.fillStyle = dark ? "#A9B0AC" : "#4B5A61";
    ctx.font = "500 10px 'IBM Plex Sans', sans-serif";
    ctx.fillText(`RF Viabilidad SLA · Logistica ${(lrSafeProb * 100).toFixed(0)}%`, cx, cy - 5);
  }

  function renderMlPanel(mlData, actualTotalEnergy = null, armFound = true) {
    if (!mlData) return;
    if (ui.mlLatency) ui.mlLatency.textContent = `${mlData.inference_time_ms} ms`;
    drawMlGauge(mlData.rf_safe_probability, mlData.lr_safe_probability);

    if (ui.mlRiskBadge) {
      ui.mlRiskBadge.textContent = mlData.risk_badge;
      ui.mlRiskBadge.className = "ai-ml-risk-pill";
      if (mlData.risk_level === "medium") ui.mlRiskBadge.classList.add("is-medium");
      else if (mlData.risk_level === "high") ui.mlRiskBadge.classList.add("is-high");
    }
    setStepperStage(
      "ml",
      mlData.risk_level === "high" ? "warn" : "done",
      `SLA ${(mlData.rf_safe_probability * 100).toFixed(0)}% · ${(mlData.predicted_total_energy || 0).toFixed(0)} u.`
    );

    const predE = mlData.predicted_total_energy || 0;
    const realE = actualTotalEnergy !== null ? actualTotalEnergy : aiState.lastArmEnergy;
    const maxRef = Math.max(predE, (armFound && realE) ? realE : 0, 120);

    if (ui.mlPredEnergy) ui.mlPredEnergy.textContent = `${predE.toFixed(1)} u.`;
    if (ui.mlPredBar) ui.mlPredBar.style.width = `${Math.min(100, Math.round((predE / maxRef) * 100))}%`;

    if (ui.mlActualBar) ui.mlActualBar.classList.remove("is-failed");

    if (armFound === false) {
      if (ui.mlActualEnergy) ui.mlActualEnergy.textContent = "Detenido (fallo de ruta)";
      if (ui.mlActualBar) {
        ui.mlActualBar.classList.add("is-failed");
        ui.mlActualBar.style.width = "100%";
      }
    } else if (realE !== null && realE !== undefined && realE > 0) {
      const errAbs = Math.abs(predE - realE).toFixed(1);
      if (ui.mlActualEnergy) ui.mlActualEnergy.textContent = `${Number(realE).toFixed(1)} u. (Dif. ${errAbs})`;
      if (ui.mlActualBar) ui.mlActualBar.style.width = `${Math.min(100, Math.round((realE / maxRef) * 100))}%`;
    } else {
      if (ui.mlActualEnergy) ui.mlActualEnergy.textContent = "En espera de ciclo";
      if (ui.mlActualBar) ui.mlActualBar.style.width = "0%";
    }

    if (ui.mlFeatureBars && mlData.feature_breakdown) {
      const topFeats = mlData.feature_breakdown.slice(0, 5);
      const maxImp = Math.max(...topFeats.map((f) => f.rf_importance), 0.01);
      ui.mlFeatureBars.innerHTML = topFeats.map((f) => {
        const wPct = Math.max(6, Math.round((f.rf_importance / maxImp) * 100));
        return `
          <div class="ai-feat-item">
            <div class="ai-feat-head">
              <span>${escapeHtml(f.label)}</span>
              <code>Imp ${(f.rf_importance * 100).toFixed(1)}% · Val ${f.normalized_value.toFixed(2)}</code>
            </div>
            <div class="ai-feat-track"><div class="ai-feat-fill" style="width:${wPct}%"></div></div>
          </div>
        `;
      }).join("");
    }
  }

  // =========================================================================
  // 3. RENDERIZADO DE GRAFO NEURONAL PROFUNDO (MLP 20 -> 96 -> 96 -> 48 -> 8)
  // =========================================================================
  function drawDlNetworkGraph(dlData) {
    if (!ui.dlNetCanvas) return;
    const ctx = ui.dlNetCanvas.getContext("2d");
    const w = ui.dlNetCanvas.width;
    const h = ui.dlNetCanvas.height;
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, w, h);

    if (!dlData || !dlData.reachable || !dlData.layers) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "500 12px 'IBM Plex Sans', sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Objetivo bloqueado o fuera de alcance", w / 2, h / 2);
      return;
    }

    const cols = [
      { key: "input", title: "In (20)", vals: dlData.layers.input },
      { key: "hidden1", title: "H1 (96)", vals: dlData.layers.hidden1 },
      { key: "hidden2", title: "H2 (96)", vals: dlData.layers.hidden2 },
      { key: "hidden3", title: "H3 (48)", vals: dlData.layers.hidden3 },
      { key: "output", title: "Out (8)", vals: dlData.layers.output }
    ];

    const padX = 28;
    const topY = 24;
    const botY = h - 12;
    const colStep = (w - padX * 2) / (cols.length - 1);

    const coords = cols.map((col, cIdx) => {
      const x = padX + cIdx * colStep;
      const n = col.vals.length;
      return col.vals.map((v, rIdx) => {
        const y = topY + ((rIdx + 0.5) / n) * (botY - topY);
        return { x, y, v };
      });
    });

    for (let c = 0; c < coords.length - 1; c++) {
      const left = coords[c];
      const right = coords[c + 1];
      for (let i = 0; i < left.length; i++) {
        for (let j = 0; j < right.length; j++) {
          const strength = Math.abs(left[i].v) * Math.abs(right[j].v);
          if (strength < 0.08) continue;
          const alpha = Math.min(0.55, strength * 0.52);
          ctx.strokeStyle = c === coords.length - 2
            ? `rgba(99, 102, 241, ${alpha})`
            : `rgba(56, 189, 248, ${alpha * 0.75})`;
          ctx.lineWidth = 0.6 + strength * 1.1;
          ctx.beginPath();
          ctx.moveTo(left[i].x, left[i].y);
          ctx.lineTo(right[j].x, right[j].y);
          ctx.stroke();
        }
      }
    }

    cols.forEach((col, cIdx) => {
      const nodes = coords[cIdx];
      ctx.fillStyle = "#94a3b8";
      ctx.font = "600 9px 'IBM Plex Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText(col.title, padX + cIdx * colStep, 13);

      nodes.forEach((nd) => {
        const mag = Math.min(1, Math.abs(nd.v));
        ctx.beginPath();
        ctx.arc(nd.x, nd.y, cIdx === 4 ? 4.4 : 3.4, 0, Math.PI * 2);
        if (cIdx === 4) {
          ctx.fillStyle = mag > 0.35 ? "#fbbf24" : "#334155";
        } else if (nd.v < 0) {
          ctx.fillStyle = `rgb(${Math.round(60 + 160 * mag)}, 85, 115)`;
        } else {
          ctx.fillStyle = `rgb(${Math.round(30 + 50 * mag)}, ${Math.round(130 + 115 * mag)}, ${Math.round(160 + 85 * mag)})`;
        }
        ctx.fill();
        ctx.strokeStyle = "rgba(255,255,255,0.45)";
        ctx.lineWidth = 0.7;
        ctx.stroke();
      });
    });
  }

  function renderDlPanel(dlData) {
    if (!dlData) return;
    if (ui.dlLatency && dlData.total_inspect_ms !== undefined) {
      ui.dlLatency.textContent = `${dlData.total_inspect_ms} ms`;
    }
    drawDlNetworkGraph(dlData);

    if (!dlData.reachable) {
      if (ui.dlActionsGrid) ui.dlActionsGrid.innerHTML = "";
      if (ui.dlVsBox) ui.dlVsBox.textContent = dlData.reason || "Objetivo fuera de alcance.";
      setStepperStage("dl", "warn", "Objetivo bloqueado");
      return;
    }

    if (ui.dlActionsGrid && dlData.actions) {
      ui.dlActionsGrid.innerHTML = dlData.actions.map((act) => {
        const cls = act.is_selected ? "ai-dl-act-chip is-winner" : "ai-dl-act-chip";
        return `
          <div class="${cls}">
            <span>${escapeHtml(act.label)}</span>
            <strong>${(act.probability * 100).toFixed(1)}%</strong>
          </div>
        `;
      }).join("");
    }

    if (ui.dlVsBox && dlData.comparison) {
      const { scope_label: scopeLabel, dl, astar } = dlData.comparison;
      const modeLabel = dl.pure_neural
        ? "100% Neuronal"
        : `Hibrido (${dl.neural_steps} MLP + ${dl.shield_steps} escudo)`;
      const dlTotE = dl.total_loaded_energy !== undefined ? dl.total_loaded_energy : dl.energy;
      const asTotE = astar.total_loaded_energy !== undefined ? astar.total_loaded_energy : astar.energy;
      ui.dlVsBox.innerHTML =
        `<strong>${escapeHtml(scopeLabel || "Mision")} · DL (${modeLabel}):</strong> ${dl.nodes_expanded} posturas, Energia <strong>${dlTotE}</strong> (${dl.time_ms} ms)<br>` +
        `<strong>Referencia A* exacta:</strong> ${astar.nodes_expanded} posturas, Energia <strong>${asTotE}</strong> (${astar.time_ms} ms)`;
      setStepperStage("dl", "done", `${dl.nodes_expanded} posturas · ${dl.time_ms} ms`);
    }
  }

  async function refreshSceneAudit(sceneDetail = null) {
    const seq = ++aiState.auditSeq;
    const bridge = window.ArmTwinBridge;
    const snap = sceneDetail || (bridge ? bridge.getSceneSnapshot() : null);
    if (!snap || !snap.waypoints || !snap.waypoints.length) return;

    if (snap.lastResult) {
      aiState.lastArmFound = Boolean(snap.lastResult.found);
      aiState.lastArmEnergy = snap.lastResult.found ? snap.lastResult.total_loaded_energy : null;
    }

    if (aiState.auditAbort) {
      aiState.auditAbort.abort();
    }
    const ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
    aiState.auditAbort = ctrl;

    try {
      const resp = await fetch("/api/arm/ai/audit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          start_deg: snap.startDeg,
          waypoints: snap.waypoints,
          obstacles: snap.obstacles,
          cargo_id: snap.cargoId,
          had_unexpected: snap.unexpectedActive
        }),
        signal: ctrl ? ctrl.signal : undefined
      });
      const json = await resp.json();
      if (seq !== aiState.auditSeq || json.status !== "success") return;
      aiState.lastAudit = json.data;
      renderMlPanel(json.data.ml_audit, aiState.lastArmEnergy, aiState.lastArmFound !== false);
      renderDlPanel(json.data.dl_controller);
    } catch (err) {
      // Silencioso al cancelar vuelo anterior
    }
  }

  // =========================================================================
  // 4. EJECUCION DEL PIPELINE COMPLETO CON ESCANER LASER 3D
  // =========================================================================
  async function executeFullAiScanAndMove(seedOverride = null) {
    const bridge = window.ArmTwinBridge;
    const snap = bridge ? bridge.getSceneSnapshot() : null;
    const origTopText = ui.btnTopScan ? ui.btnTopScan.textContent : "";
    const origLabText = ui.btnLabPipeline ? ui.btnLabPipeline.textContent : "";
    const effectiveSeed = seedOverride !== null ? seedOverride : aiState.activeSeed;

    [ui.btnTopScan, ui.btnLabPipeline].forEach((b) => {
      if (b) {
        b.classList.add("is-scanning");
        b.disabled = true;
      }
    });
    if (ui.btnTopScan) ui.btnTopScan.textContent = "Escaneando en 3D...";
    if (ui.btnLabPipeline) ui.btnLabPipeline.textContent = "Ejecutando...";

    setStepperStage("cnn", "active", aiState.systemMode === "ai" ? "Escaneando con CNN 2D..." : "Leyendo umbral RGB...");
    setStepperStage("ml", "active", aiState.systemMode === "ai" ? "Auditando carga..." : "Sin modelo ML...");
    setStepperStage("dl", "active", aiState.systemMode === "ai" ? "Calculando red MLP..." : "Busqueda clasica...");

    if (ui.scanHud) {
      ui.scanHud.textContent = aiState.systemMode === "ai"
        ? "Escaner Optico CNN 2D: Clasificando residuo peligroso sin contacto..."
        : "Modo Base Sin IA: Evaluando color promedio RGB sin red convolucional...";
      ui.scanHud.hidden = false;
    }
    if (bridge) bridge.trigger3DCnnScan(aiState.systemMode === "ai" ? 0x38bdf8 : 0xf59e0b, 1800);

    try {
      const angle = parseFloat(ui.cnnAngle ? ui.cnnAngle.value : 30) || 30;
      const noisePct = parseFloat(ui.cnnNoise ? ui.cnnNoise.value : 8) || 8;
      const occlusion = Boolean(ui.cnnOcclusion && ui.cnnOcclusion.checked);
      const jitter = aiState.extraColorJitter !== null
        ? aiState.extraColorJitter
        : Math.min(0.16, 0.03 + (noisePct / 100.0) * 0.35);

      const payload = {
        class_index: aiState.classIndex,
        angle_deg: angle,
        noise_level: noisePct / 100.0,
        color_jitter: jitter,
        occlusion,
        start_deg: snap ? snap.startDeg : [170, 15],
        waypoints: snap ? snap.waypoints : null,
        obstacles: snap ? snap.obstacles : null,
        had_unexpected: snap ? snap.unexpectedActive : false
      };
      if (effectiveSeed !== null && effectiveSeed !== undefined) {
        payload.seed = effectiveSeed;
      }

      const resp = await fetch("/api/arm/ai/pipeline", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const json = await resp.json();
      if (json.status === "success") {
        const { vision_cnn: v, ml_audit: ml, dl_controller: dl, recommended_cargo_id: recCargo } = json.data;
        const trueCargoId = CLASS_TO_CARGO[aiState.classIndex] || "battery_module";
        renderCnnPanel(v);
        renderMlPanel(ml, aiState.lastArmEnergy, aiState.lastArmFound !== false);
        renderDlPanel(dl);

        if (aiState.systemMode === "classic") {
          const rb = v.rule_baseline;
          const ruleCargoId = CLASS_TO_CARGO[rb.predicted_class] || "door_panel";
          const wrongBin = !rb.is_correct;
          const targetBinName = BIN_SHORT_NAMES[ruleCargoId] || "Contenedor";

          setStepperStage("cnn", wrongBin ? "warn" : "done", wrongBin ? `Fallo Regla -> ${rb.predicted_name}` : `Regla RGB -> ${rb.predicted_name}`);
          setStepperStage("ml", "warn", "Sin prediccion ML");
          setStepperStage("dl", "warn", "Busqueda Ciega BFS");

          if (bridge) bridge.trigger3DCnnScan(wrongBin ? 0xef4444 : 0xf59e0b, 1600);

          const alertMsg = wrongBin
            ? `FALLO SIN IA: La regla de color confundio ${v.true_name} con ${rb.predicted_name} por suciedad/oclusion y la deposito en ${targetBinName} (Riesgo quimico/termico). Activa Con IA Integrada.`
            : null;

          if (ui.scanHud) {
            ui.scanHud.textContent = wrongBin
              ? `ERROR SIN CNN: Confundio ${v.true_name} -> enviando a ${targetBinName} equivocado`
              : `Modo Sin IA: Regla RGB acerto en limpio -> Busqueda BFS hacia ${targetBinName}`;
          }

          if (window.showAppToast) {
            window.showAppToast(
              wrongBin
                ? `Fallo Sin IA: Regla de color se equivoco de contenedor (${targetBinName}).`
                : `Modo Base Sin IA: Busqueda BFS hacia ${targetBinName}.`,
              wrongBin ? "error" : "warn"
            );
          }

          if (bridge && typeof bridge.applyTriageDecision === "function") {
            await bridge.applyTriageDecision({
              actualCargoId: trueCargoId,
              routedCargoId: ruleCargoId,
              algorithm: "bfs",
              misclassifiedAlert: alertMsg
            });
          }
        } else {
          const cnnCargoId = recCargo || v.predicted_cargo_id || trueCargoId;
          const targetBinName = BIN_SHORT_NAMES[cnnCargoId] || "Contenedor Seguro";
          const hexInt = COLOR_HEX_TO_INT[v.hazard_profile.color_hex] || 0x38bdf8;
          if (bridge) bridge.trigger3DCnnScan(hexInt, 1600);

          setStepperStage("cnn", "done", `${v.predicted_name} (${(v.confidence * 100).toFixed(0)}%) -> ${targetBinName}`);

          if (ui.scanHud) {
            ui.scanHud.textContent =
              `CNN 2D: ${v.predicted_name} (${(v.confidence * 100).toFixed(1)}%) -> ${targetBinName} · ` +
              `ML: ${ml.predicted_total_energy} u. · Red Profunda en accion`;
          }

          if (window.showAppToast) {
            window.showAppToast(`IA Autonoma: ${v.predicted_name} clasificado y enviado a ${targetBinName}.`);
          }
          flashArmCardFeedback();

          if (bridge && typeof bridge.applyTriageDecision === "function") {
            await bridge.applyTriageDecision({
              actualCargoId: trueCargoId,
              routedCargoId: cnnCargoId,
              algorithm: "dl_net",
              misclassifiedAlert: null
            });
          } else if (bridge) {
            await bridge.applyDetectedCargoAndRun(cnnCargoId, "dl_net");
          }
        }
      } else if (window.showAppToast) {
        window.showAppToast("No se pudo completar el escaneo en Python.", "error");
      }
    } catch (err) {
      if (window.showAppToast) {
        window.showAppToast("Error de conexion al ejecutar el escaneo.", "error");
      }
    } finally {
      [ui.btnTopScan, ui.btnLabPipeline].forEach((b) => {
        if (b) {
          b.classList.remove("is-scanning");
          b.disabled = false;
        }
      });
      if (ui.btnTopScan && origTopText) ui.btnTopScan.textContent = origTopText;
      if (ui.btnLabPipeline && origLabText) ui.btnLabPipeline.textContent = origLabText;
      if (aiState.scanTimer) clearTimeout(aiState.scanTimer);
      aiState.scanTimer = setTimeout(() => {
        if (ui.scanHud) ui.scanHud.hidden = true;
      }, 4600);
    }
  }

  // =========================================================================
  // 5. MODAL DE GRAFICAS DE ENTRENAMIENTO Y MATRICES DE CONFUSION
  // =========================================================================
  function drawEpochDualChart(canvas, history, accKey, acc2Key, colorPrimary, colorSecondary) {
    if (!canvas || !history || !history.length) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const dark = isDark();
    ctx.clearRect(0, 0, w, h);

    const pad = { l: 42, r: 38, t: 22, b: 28 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    ctx.strokeStyle = dark ? "rgba(255,255,255,0.10)" : "rgba(30,42,51,0.10)";
    ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g++) {
      const y = pad.t + (g / 4) * ph;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + pw, y);
      ctx.stroke();

      ctx.fillStyle = dark ? "#94a3b8" : "#64748b";
      ctx.font = "500 9px 'IBM Plex Mono', monospace";
      ctx.textAlign = "right";
      ctx.fillText(`${100 - g * 25}%`, pad.l - 5, y + 3);
    }

    const maxLoss = Math.max(...history.map((d) => Math.max(d.train_loss || 0, d.val_loss || 0)), 0.5);
    const xOf = (i) => pad.l + (i / Math.max(1, history.length - 1)) * pw;
    const yAcc = (v) => pad.t + (1 - Math.max(0, Math.min(1, v))) * ph;
    const yLoss = (v) => pad.t + (1 - Math.max(0, Math.min(1, v / maxLoss))) * ph;

    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = "#9E3838";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    history.forEach((d, i) => {
      const x = xOf(i);
      const y = yLoss(d.val_loss);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();

    if (acc2Key) {
      ctx.strokeStyle = colorSecondary;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      history.forEach((d, i) => {
        const x = xOf(i);
        const y = yAcc(d[acc2Key]);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    ctx.strokeStyle = colorPrimary;
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    history.forEach((d, i) => {
      const x = xOf(i);
      const y = yAcc(d[accKey]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.font = "600 9.5px 'IBM Plex Sans', sans-serif";
    ctx.textAlign = "left";
    ctx.fillStyle = colorPrimary;
    ctx.fillText(`Val Acc (${(history[history.length - 1][accKey] * 100).toFixed(1)}%)`, pad.l + 4, 14);
    if (acc2Key) {
      ctx.fillStyle = colorSecondary;
      ctx.fillText(`Top-2 / Train (${(history[history.length - 1][acc2Key] * 100).toFixed(1)}%)`, pad.l + 128, 14);
    }
    ctx.fillStyle = "#9E3838";
    ctx.fillText(`Loss (${history[history.length - 1].val_loss.toFixed(3)})`, w - pad.r - 82, 14);

    ctx.fillStyle = dark ? "#94a3b8" : "#64748b";
    ctx.textAlign = "center";
    ctx.fillText(`Epoca 1 -> ${history.length}`, pad.l + pw / 2, h - 7);
  }

  function drawConfusionHeatmap(canvas, cnnMetrics) {
    if (!canvas || !cnnMetrics || !cnnMetrics.confusion_matrix) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const dark = isDark();
    ctx.clearRect(0, 0, w, h);

    const cm = cnnMetrics.confusion_matrix;
    const labels = ["Litio 18kg", "Chatarra", "Placa RAEE"];
    const gridSize = 148;
    const gx = 74;
    const gy = 30;
    const cell = gridSize / 3;
    const maxVal = Math.max(...cm.flat(), 1);

    for (let r = 0; r < 3; r++) {
      ctx.fillStyle = dark ? "#cbd5e1" : "#334155";
      ctx.font = "600 9px 'IBM Plex Sans', sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(labels[r], gx - 6, gy + r * cell + cell / 2 + 3);

      ctx.textAlign = "center";
      ctx.fillText(labels[r], gx + r * cell + cell / 2, gy - 7);

      for (let c = 0; c < 3; c++) {
        const val = cm[r][c];
        const ratio = val / maxVal;
        ctx.fillStyle = r === c
          ? `rgba(47, 111, 99, ${0.18 + ratio * 0.72})`
          : val > 0
            ? `rgba(158, 56, 56, ${0.12 + ratio * 0.65})`
            : (dark ? "rgba(255,255,255,0.03)" : "rgba(30,42,51,0.03)");
        ctx.fillRect(gx + c * cell, gy + r * cell, cell - 2, cell - 2);

        ctx.fillStyle = (ratio > 0.5 || dark) ? "#ffffff" : "#1E2A33";
        ctx.font = "700 12px 'IBM Plex Mono', monospace";
        ctx.fillText(String(val), gx + c * cell + cell / 2, gy + r * cell + cell / 2 + 4);
      }
    }

    const bx = 248;
    const bw = w - bx - 18;
    ctx.textAlign = "left";
    ctx.fillStyle = dark ? "#E8E4D8" : "#1E2A33";
    ctx.font = "700 10.5px 'IBM Plex Sans', sans-serif";
    ctx.fillText("CNN vs. Reglas Fijas", bx, 46);

    const bars = [
      { label: "CNN 2D (Convolucional)", val: cnnMetrics.test_accuracy, col: "#2F6F63" },
      { label: "F1-Score Macro CNN", val: cnnMetrics.test_f1_macro, col: "#0284c7" },
      { label: "Reglas Color (If-Else)", val: cnnMetrics.rule_baseline_accuracy, col: "#9E3838" }
    ];

    bars.forEach((b, idx) => {
      const y = 68 + idx * 42;
      ctx.fillStyle = dark ? "#cbd5e1" : "#4B5A61";
      ctx.font = "500 9.5px 'IBM Plex Sans', sans-serif";
      ctx.fillText(`${b.label}: ${(b.val * 100).toFixed(1)}%`, bx, y);

      ctx.fillStyle = dark ? "rgba(255,255,255,0.08)" : "rgba(30,42,51,0.08)";
      ctx.fillRect(bx, y + 6, bw, 11);
      ctx.fillStyle = b.col;
      ctx.fillRect(bx, y + 6, bw * b.val, 11);
    });
  }

  function drawMlComparisonChart(canvas, mlMetrics) {
    if (!canvas || !mlMetrics) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const dark = isDark();
    ctx.clearRect(0, 0, w, h);

    const rf = mlMetrics.random_forest_classifier;
    const lr = mlMetrics.logistic_regression_classifier;
    const rfReg = mlMetrics.random_forest_energy_regressor;
    const ridge = mlMetrics.ridge_energy_baseline;

    const groups = [
      { name: "Exactitud SLA", a: rf.accuracy, b: lr.accuracy, aLbl: "RF", bLbl: "Logit" },
      { name: "F1-Score SLA", a: rf.f1, b: lr.f1, aLbl: "RF", bLbl: "Logit" },
      { name: "ROC-AUC", a: rf.roc_auc, b: lr.roc_auc, aLbl: "RF", bLbl: "Logit" },
      { name: "Energia R²", a: Math.max(0, rfReg.r2), b: Math.max(0, ridge.r2), aLbl: "RF Reg", bLbl: "Ridge" }
    ];

    const leftX = 104;
    const barMaxW = w - leftX - 54;
    groups.forEach((g, i) => {
      const y = 22 + i * 45;
      ctx.fillStyle = dark ? "#E8E4D8" : "#1E2A33";
      ctx.font = "600 9.5px 'IBM Plex Sans', sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(g.name, leftX - 8, y + 14);

      ctx.fillStyle = "#2F6F63";
      ctx.fillRect(leftX, y, barMaxW * g.a, 11);
      ctx.fillStyle = dark ? "#cbd5e1" : "#334155";
      ctx.font = "600 8.5px 'IBM Plex Mono', monospace";
      ctx.textAlign = "left";
      ctx.fillText(`${g.aLbl} ${(g.a * 100).toFixed(1)}%`, leftX + barMaxW * g.a + 5, y + 9);

      ctx.fillStyle = "#C98A3E";
      ctx.fillRect(leftX, y + 14, barMaxW * g.b, 10);
      ctx.fillStyle = dark ? "#94a3b8" : "#64748b";
      ctx.fillText(`${g.bLbl} ${(g.b * 100).toFixed(1)}%`, leftX + barMaxW * g.b + 5, y + 23);
    });
  }

  async function loadAndRenderInlineMetrics() {
    if (!aiState.metricsCache) {
      try {
        const resp = await fetch("/api/arm/ai/metrics");
        const json = await resp.json();
        if (json.status === "success") aiState.metricsCache = json.data;
      } catch (err) {
        return;
      }
    }
    const m = aiState.metricsCache;
    if (!m || !m.trained) return;

    if (ui.inlineKpiStrip) {
      ui.inlineKpiStrip.innerHTML = `
        <div class="ai-metric-kpi-card">
          <span>1. CNN 2D (Vision Artificial)</span>
          <strong>${(m.cnn.test_accuracy * 100).toFixed(2)}%</strong>
          <small>Exactitud en test (N=${m.cnn.test_samples}) vs ${(m.cnn.rule_baseline_accuracy * 100).toFixed(1)}% reglas color</small>
        </div>
        <div class="ai-metric-kpi-card">
          <span>2. ML Clasificador SLA (RF)</span>
          <strong>${(m.ml.random_forest_classifier.accuracy * 100).toFixed(2)}%</strong>
          <small>ROC-AUC ${m.ml.random_forest_classifier.roc_auc.toFixed(3)} · N=${m.ml.dataset_total} misiones</small>
        </div>
        <div class="ai-metric-kpi-card">
          <span>3. ML Regresor de Energia</span>
          <strong>R² = ${m.ml.random_forest_energy_regressor.r2.toFixed(3)}</strong>
          <small>Error medio MAE ${m.ml.random_forest_energy_regressor.mae} u. con masa fisica (5 a 18 kg)</small>
        </div>
        <div class="ai-metric-kpi-card">
          <span>4. Deep Learning (MLP 4 Capas)</span>
          <strong>${(m.dl.test_top2_accuracy * 100).toFixed(1)}% Top-2</strong>
          <small>Top-1 ${(m.dl.test_top1_accuracy * 100).toFixed(1)}% · ${m.dl.dataset_transitions.toLocaleString()} estados optimos</small>
        </div>
      `;
    }

    drawEpochDualChart(ui.inlineChartCnnHistory, m.cnn.history, "val_acc", "train_acc", "#2F6F63", "#38bdf8");
    drawConfusionHeatmap(ui.inlineChartCnnConfusion, m.cnn);
    drawEpochDualChart(ui.inlineChartDlHistory, m.dl.history, "val_acc", "val_top2_acc", "#6366f1", "#10b981");
    drawMlComparisonChart(ui.inlineChartMlSummary, m.ml);
  }

  async function openMetricsModal() {
    if (!ui.metricsModal) return;
    ["armCompareModal", "armLogModal"].forEach((id) => {
      const other = document.getElementById(id);
      if (other && other.classList.contains("open")) {
        other.classList.remove("open");
        other.setAttribute("aria-hidden", "true");
      }
    });

    aiState.lastFocusedEl = document.activeElement;
    ui.metricsModal.classList.add("open");
    ui.metricsModal.setAttribute("aria-hidden", "false");
    if (window.syncGlobalModalLock) window.syncGlobalModalLock();
    requestAnimationFrame(() => {
      if (ui.metricsClose) ui.metricsClose.focus();
    });

    if (!aiState.metricsCache) {
      try {
        const resp = await fetch("/api/arm/ai/metrics");
        const json = await resp.json();
        if (json.status === "success") aiState.metricsCache = json.data;
      } catch (err) {
        return;
      }
    }

    const m = aiState.metricsCache;
    if (!m || !m.trained) return;

    if (ui.metricsKpiStrip) {
      ui.metricsKpiStrip.innerHTML = `
        <div class="ai-metric-kpi-card">
          <span>CNN 2D Exactitud Test</span>
          <strong>${(m.cnn.test_accuracy * 100).toFixed(2)}%</strong>
          <small>vs ${(m.cnn.rule_baseline_accuracy * 100).toFixed(1)}% reglas de color (N=${m.cnn.test_samples})</small>
        </div>
        <div class="ai-metric-kpi-card">
          <span>ML Random Forest SLA</span>
          <strong>${(m.ml.random_forest_classifier.accuracy * 100).toFixed(2)}%</strong>
          <small>ROC-AUC ${m.ml.random_forest_classifier.roc_auc.toFixed(3)} · N=${m.ml.dataset_total} misiones</small>
        </div>
        <div class="ai-metric-kpi-card">
          <span>ML Regresor Energia</span>
          <strong>R² ${m.ml.random_forest_energy_regressor.r2.toFixed(3)}</strong>
          <small>Error MAE ${m.ml.random_forest_energy_regressor.mae} u. con carga fisica</small>
        </div>
        <div class="ai-metric-kpi-card">
          <span>Deep Learning MLP</span>
          <strong>${(m.dl.test_top2_accuracy * 100).toFixed(1)}% Top-2</strong>
          <small>Top-1 ${(m.dl.test_top1_accuracy * 100).toFixed(1)}% · ${m.dl.dataset_transitions.toLocaleString()} estados</small>
        </div>
      `;
    }

    drawEpochDualChart(ui.chartCnnHistory, m.cnn.history, "val_acc", "train_acc", "#2F6F63", "#38bdf8");
    drawConfusionHeatmap(ui.chartCnnConfusion, m.cnn);
    drawEpochDualChart(ui.chartDlHistory, m.dl.history, "val_acc", "val_top2_acc", "#6366f1", "#10b981");
    drawMlComparisonChart(ui.chartMlSummary, m.ml);

    if (ui.metricsInterpretation) {
      ui.metricsInterpretation.innerHTML =
        `<strong>Interpretacion sintetica de los resultados:</strong> ` +
        `1) La <strong>CNN 2D</strong> supera por amplio margen al clasificador deductivo por color porque sus filtros convolucionales extraen morfologia espacial invariante (las 4 celdas cilindricas de litio, el marco hueco del chasis y el anillo de pines RAEE) resistiendo polvo, tinte y oclusion parcial. ` +
        `2) En <strong>Machine Learning clasico</strong>, Random Forest supera a Regresion Logistica y Ridge al capturar interacciones no lineales entre el porcentaje bloqueado del C-Space, la distancia angular y el torque de la masa (5 a 18 kg). ` +
        `3) En <strong>Deep Learning</strong>, la red MLP de 4 capas resuelve el 100% de las misiones con hasta 95.7% menos posturas exploradas que A* (cumpliendo holgadamente el SLA &le; 900).`;
    }
  }

  function closeMetricsModal(restoreFocus = false) {
    if (!ui.metricsModal || !ui.metricsModal.classList.contains("open")) return;
    ui.metricsModal.classList.remove("open");
    ui.metricsModal.setAttribute("aria-hidden", "true");
    if (window.syncGlobalModalLock) window.syncGlobalModalLock();
    if (restoreFocus && aiState.lastFocusedEl && typeof aiState.lastFocusedEl.focus === "function") {
      aiState.lastFocusedEl.focus();
      aiState.lastFocusedEl = null;
    }
  }

  // =========================================================================
  // ENLACE DE CONTROLES INTERACTIVOS Y ATAJOS DE USABILIDAD
  // =========================================================================
  ui.rubricJumpBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.getAttribute("data-arm-jump");
      const targetEl = targetId ? document.getElementById(targetId) : null;
      if (targetEl) scrollToElementSafe(targetEl);
    });
  });

  if (ui.stepper) {
    ui.stepper.querySelectorAll("[data-ai-step]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.getAttribute("data-ai-step");
        if (!key) return;
        if (ui.panelsGrid && !ui.panelsGrid.classList.contains("is-tabbed-mode")) {
          ui.panelsGrid.classList.add("is-tabbed-mode");
          if (ui.btnToggleAll) {
            ui.btnToggleAll.setAttribute("aria-pressed", "false");
            ui.btnToggleAll.textContent = "Ver las 3 etapas juntas";
          }
        }
        selectInspectorStage(key);
      });
    });
  }

  if (ui.btnToggleAll && ui.panelsGrid) {
    ui.btnToggleAll.addEventListener("click", () => {
      const nowTabbed = ui.panelsGrid.classList.toggle("is-tabbed-mode");
      const showingAll = !nowTabbed;
      ui.btnToggleAll.setAttribute("aria-pressed", String(showingAll));
      ui.btnToggleAll.textContent = showingAll ? "Ver etapa por etapa" : "Ver las 3 etapas juntas";
      if (showingAll) {
        if (aiState.lastVision) drawCnnVisionCanvases(aiState.lastVision);
        if (aiState.lastAudit && aiState.lastAudit.ml_audit) {
          drawMlGauge(aiState.lastAudit.ml_audit.rf_safe_probability, aiState.lastAudit.ml_audit.lr_safe_probability);
        }
        if (aiState.lastAudit && aiState.lastAudit.dl_controller) {
          drawDlNetworkGraph(aiState.lastAudit.dl_controller);
        }
      }
    });
  }

  function setSystemMode(nextMode) {
    aiState.systemMode = nextMode === "classic" ? "classic" : "ai";
    if (ui.modeAiBtn) ui.modeAiBtn.classList.toggle("active", aiState.systemMode === "ai");
    if (ui.modeClassicBtn) ui.modeClassicBtn.classList.toggle("active", aiState.systemMode === "classic");
    executeFullAiScanAndMove(aiState.activeSeed);
  }

  if (ui.modeAiBtn) ui.modeAiBtn.addEventListener("click", () => setSystemMode("ai"));
  if (ui.modeClassicBtn) ui.modeClassicBtn.addEventListener("click", () => setSystemMode("classic"));

  ui.sampleBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      aiState.classIndex = parseInt(btn.dataset.cnnCls, 10) || 0;
      ui.sampleBtns.forEach((b) => b.classList.toggle("active", parseInt(b.dataset.cnnCls, 10) === aiState.classIndex));
      if (ui.cnnOcclusion && ui.cnnOcclusion.checked && aiState.extraColorJitter !== null) {
        const prof = pickNextStressProfile(aiState.classIndex);
        aiState.activeSeed = prof.seed;
        if (ui.cnnAngle) ui.cnnAngle.value = String(prof.angle);
        if (ui.cnnNoise) ui.cnnNoise.value = String(prof.noise);
        updateSliderLabelsOnly();
      } else {
        aiState.activeSeed = 200 + Math.floor(Math.random() * 9000);
      }
      executeFullAiScanAndMove(aiState.activeSeed);
    });
  });

  ui.binChips.forEach((chip) => {
    chip.addEventListener("click", () => {
      const cargoKey = chip.getAttribute("data-bin-cargo");
      const clsIdx = CARGO_TO_CLASS[cargoKey];
      if (clsIdx === undefined) return;
      aiState.classIndex = clsIdx;
      ui.sampleBtns.forEach((b) => b.classList.toggle("active", parseInt(b.dataset.cnnCls, 10) === clsIdx));
      if (ui.cnnOcclusion && ui.cnnOcclusion.checked && aiState.extraColorJitter !== null) {
        const prof = pickNextStressProfile(clsIdx);
        aiState.activeSeed = prof.seed;
        if (ui.cnnAngle) ui.cnnAngle.value = String(prof.angle);
        if (ui.cnnNoise) ui.cnnNoise.value = String(prof.noise);
        updateSliderLabelsOnly();
      } else {
        aiState.activeSeed = 200 + Math.floor(Math.random() * 9000);
      }
      executeFullAiScanAndMove(aiState.activeSeed);
    });
  });

  if (ui.btnRandomWaste) {
    ui.btnRandomWaste.addEventListener("click", () => {
      const nextCls = Math.floor(Math.random() * 3);
      const nextSeed = 200 + Math.floor(Math.random() * 9500);
      const nextAngle = Math.floor(Math.random() * 72) * 5;
      const nextNoise = 4 + Math.floor(Math.random() * 16) * 2;
      const nextOcc = Math.random() < 0.45;

      aiState.classIndex = nextCls;
      aiState.activeSeed = nextSeed;
      aiState.extraColorJitter = null;

      ui.sampleBtns.forEach((b) => b.classList.toggle("active", parseInt(b.dataset.cnnCls, 10) === nextCls));
      if (ui.cnnAngle) ui.cnnAngle.value = String(nextAngle);
      if (ui.cnnNoise) ui.cnnNoise.value = String(nextNoise);
      if (ui.cnnOcclusion) ui.cnnOcclusion.checked = nextOcc;
      updateSliderLabelsOnly();
      syncPresetButtonsActive(ui.btnRandomWaste);
      executeFullAiScanAndMove(aiState.activeSeed);
    });
  }

  if (ui.btnPresetClean) {
    ui.btnPresetClean.addEventListener("click", () => {
      const cleanAngle = Math.floor(Math.random() * 72) * 5;
      const cleanNoise = [2, 4, 6, 8][Math.floor(Math.random() * 4)];
      aiState.extraColorJitter = 0.01;
      aiState.activeSeed = 200 + Math.floor(Math.random() * 9000);
      if (ui.cnnAngle) ui.cnnAngle.value = String(cleanAngle);
      if (ui.cnnNoise) ui.cnnNoise.value = String(cleanNoise);
      if (ui.cnnOcclusion) ui.cnnOcclusion.checked = false;
      updateSliderLabelsOnly();
      syncPresetButtonsActive(ui.btnPresetClean);
      executeFullAiScanAndMove(aiState.activeSeed);
    });
  }

  if (ui.btnPresetStress) {
    ui.btnPresetStress.addEventListener("click", () => {
      // Condiciones adversas variadas por clase donde suciedad + oclusion rompe reglas fijas pero la CNN acierta
      const prof = pickNextStressProfile(aiState.classIndex);
      aiState.extraColorJitter = 0.22;
      aiState.activeSeed = prof.seed;
      if (ui.cnnAngle) ui.cnnAngle.value = String(prof.angle);
      if (ui.cnnNoise) ui.cnnNoise.value = String(prof.noise);
      if (ui.cnnOcclusion) ui.cnnOcclusion.checked = true;
      updateSliderLabelsOnly();
      syncPresetButtonsActive(ui.btnPresetStress);
      executeFullAiScanAndMove(aiState.activeSeed);
    });
  }

  if (ui.btnSync3d) {
    ui.btnSync3d.addEventListener("click", () => {
      executeFullAiScanAndMove(aiState.activeSeed);
      scrollToArmStage();
    });
  }

  [ui.cnnAngle, ui.cnnNoise].forEach((slider) => {
    if (slider) slider.addEventListener("input", scheduleDebouncedVision);
  });
  if (ui.cnnOcclusion) {
    ui.cnnOcclusion.addEventListener("change", () => {
      aiState.extraColorJitter = null;
      requestCnnVision();
    });
  }
  if (ui.cnnSaliency) {
    ui.cnnSaliency.addEventListener("change", () => {
      if (aiState.lastVision) drawCnnVisionCanvases(aiState.lastVision);
    });
  }

  if (ui.btnTopScan) {
    ui.btnTopScan.addEventListener("click", () => {
      if (window.innerWidth < 980) {
        scrollToArmStage();
      }
      executeFullAiScanAndMove(aiState.activeSeed);
    });
  }
  if (ui.btnLabPipeline) {
    ui.btnLabPipeline.addEventListener("click", () => {
      scrollToArmStage();
      executeFullAiScanAndMove();
    });
  }

  if (ui.btnJumpLab) {
    ui.btnJumpLab.addEventListener("click", () => scrollToElementSafe(labCard));
  }
  if (ui.btnJumpTop) {
    ui.btnJumpTop.addEventListener("click", () => scrollToArmStage());
  }

  if (ui.dlApplyBtn) {
    ui.dlApplyBtn.addEventListener("click", () => {
      if (window.ArmTwinBridge) {
        window.ArmTwinBridge.runWithAlgorithm("dl_net");
        scrollToArmStage();
        flashArmCardFeedback();
        if (window.showAppToast) {
          window.showAppToast("Controlador Red Profunda (MLP 4 capas) activado en Celda 3D.");
        }
      }
    });
  }

  if (ui.btnTopMetrics) ui.btnTopMetrics.addEventListener("click", openMetricsModal);
  if (ui.btnLabMetrics) ui.btnLabMetrics.addEventListener("click", openMetricsModal);
  if (ui.metricsClose) ui.metricsClose.addEventListener("click", () => closeMetricsModal(true));
  if (ui.metricsModal) {
    if (window.bindSafeBackdropClose) {
      window.bindSafeBackdropClose(ui.metricsModal, () => closeMetricsModal(true));
    } else {
      ui.metricsModal.addEventListener("click", (e) => {
        if (e.target === ui.metricsModal) closeMetricsModal(true);
      });
    }
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && ui.metricsModal && ui.metricsModal.classList.contains("open")) {
      e.preventDefault();
      closeMetricsModal(true);
    }
  });

  window.addEventListener("armSceneUpdated", (e) => {
    const detail = e.detail || {};
    if (detail.cargoId && CARGO_TO_CLASS[detail.cargoId] !== undefined) {
      const mapped = CARGO_TO_CLASS[detail.cargoId];
      if (aiState.classIndex !== mapped) {
        aiState.classIndex = mapped;
        aiState.extraColorJitter = null;
        ui.sampleBtns.forEach((b) => b.classList.toggle("active", parseInt(b.dataset.cnnCls, 10) === mapped));
        requestCnnVision();
      }
    }
    refreshSceneAudit(detail);
  });

  // =========================================================================
  // STEPPER EN TIEMPO REAL: ARRASTRE (ML/DL RECALCULAN) Y MOVIMIENTO (PASO A PASO)
  // =========================================================================
  function setStepLive(stepKey, on) {
    if (!ui.stepper) return;
    const item = ui.stepper.querySelector(`[data-ai-step="${stepKey}"]`);
    if (item) item.classList.toggle("is-live", Boolean(on));
  }

  window.addEventListener("armScenePreview", (e) => {
    const detail = e.detail || {};
    setStepLive("ml", true);
    setStepLive("dl", true);
    if (ui.stepMlText) ui.stepMlText.textContent = "Recalculando riesgo en vivo...";
    if (ui.stepDlText) ui.stepDlText.textContent = "Red MLP reevaluando celda...";
    refreshSceneAudit(detail).finally(() => {
      setStepLive("ml", false);
      setStepLive("dl", false);
    });
  });

  window.addEventListener("armMotionLive", (e) => {
    const d = e.detail || {};
    const isDl = d.algorithm === "dl_net";
    const ctrlName = isDl ? "MLP" : "Busqueda";
    const ml = aiState.lastAudit && aiState.lastAudit.ml_audit;
    const predE = ml ? Number(ml.predicted_total_energy || 0) : 0;

    if (d.phase === "exploring") {
      setStepLive("dl", true);
      setStepLive("ml", false);
      if (ui.stepDlText) {
        ui.stepDlText.textContent =
          `${ctrlName} evaluando ${d.explored}/${d.totalExp} posturas · Etapa ${d.stageIdx + 1}/${d.totalStages}`;
      }
    } else if (d.phase === "moving") {
      setStepLive("dl", true);
      setStepLive("ml", true);
      if (ui.stepDlText) {
        ui.stepDlText.textContent =
          `${ctrlName}: ${d.action} · Paso ${d.step}/${d.totalSteps} (${d.deg[0]}°, ${d.deg[1]}°)`;
      }
      if (ui.stepMlText) {
        ui.stepMlText.textContent = predE > 0
          ? `Energia ${d.liveEnergy.toFixed(1)} / ${predE.toFixed(0)} u. predichas${d.carrying ? ` · ${d.weightKg} kg` : ""}`
          : `Energia ${d.liveEnergy.toFixed(1)} u.${d.carrying ? ` · ${d.weightKg} kg` : ""}`;
      }
      if (ui.mlActualEnergy && ui.mlActualBar) {
        const maxRef = Math.max(predE, Number(d.totalEnergy || 0), 120);
        ui.mlActualBar.classList.remove("is-failed");
        ui.mlActualEnergy.textContent = `${d.liveEnergy.toFixed(1)} u. (en movimiento)`;
        ui.mlActualBar.style.width = `${Math.min(100, Math.round((d.liveEnergy / maxRef) * 100))}%`;
      }
    } else if (d.phase === "done" || d.phase === "failed") {
      setStepLive("dl", false);
      setStepLive("ml", false);
      if (aiState.lastAudit) {
        if (d.phase === "done" && d.liveEnergy) {
          aiState.lastArmEnergy = d.liveEnergy;
          aiState.lastArmFound = true;
        } else if (d.phase === "failed") {
          aiState.lastArmFound = false;
        }
        renderMlPanel(aiState.lastAudit.ml_audit, aiState.lastArmEnergy, aiState.lastArmFound !== false);
        renderDlPanel(aiState.lastAudit.dl_controller);
      }
    }
  });

  const themeBtn = document.getElementById("btnThemeToggle");
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      setTimeout(() => {
        if (aiState.lastAudit) {
          renderMlPanel(aiState.lastAudit.ml_audit, aiState.lastArmEnergy, aiState.lastArmFound !== false);
        }
        if (aiState.metricsCache) {
          loadAndRenderInlineMetrics();
        }
        if (ui.metricsModal && ui.metricsModal.classList.contains("open") && aiState.metricsCache) {
          openMetricsModal();
        }
      }, 60);
    });
  }

  setTimeout(() => {
    requestCnnVision();
    refreshSceneAudit();
    loadAndRenderInlineMetrics();
  }, 120);
});
