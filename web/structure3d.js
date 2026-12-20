/* KokumiLei P1 / P1.5 3D Docking & Explicit-Water Physical Filter Frontend Controller
 * - Live capability probe (Stage A RDKit / Local Vina / Local GPU OpenMM MD)
 * - Async job submission & polling with smooth progress bar
 * - 3-Column Layout: Narrow Input Rail | Center 3Dmol.js Complex Viewer | Right Publication-Grade MD Charts & Bridges
 * - Interactive 3Dmol.js hCaSR 5K5S VFT complex viewer:
 *     * Explicit TIP3P water shell (8 A) highlighting bridge waters & 3.5 A first-shell waters
 *     * One-click full dodecahedron explicit-water box + 0.15 M Na+/Cl- ions + full 5K5S VFT domain
 *     * 3D dashed direct H-bonds & ligand-H2O-receptor water-bridge lines
 *     * Smooth 0-24 ps MD trajectory playback & frame slider with preserved camera orientation
 * - Publication-grade SVG charts (Water/Bridges, Pocket/Anchor RMSD, MM-GBSA, VFT Lobe Opening)
 *     * Monotone cubic splines, safe/alert threshold bands, hover tooltips, click-to-jump, SVG & 3x PNG export
 */

(function () {
  const s3d = {
    initialized: false,
    caps: null,
    libP15: [],
    libP1: [],
    libMd30: [],
    libTab: "md30",
    profile: "balanced",
    strictSar: false,
    chartTab: "water", // "water" (Water + RMSD) | "energy" (MM-GBSA + Lobe)
    inputMode: "sequence",
    currentResult: null,
    currentJobId: null,
    currentCliffTag: null,
    pollTimer: null,
    viewer: null,
    showSurface: false,
    showTrpRef: true,
    showLabels: true,
    showHbonds: true,
    waterMode: "shell", // "shell" | "box" | "off"
    frameIdx: 0,
    isPlaying: false,
    playTimer: null,
    playSpeed: 1,
    fullVftPdb: null,
    fullVftLoading: false,
    lastViewKind: null, // "pocket" | "box"
    lastMoleculeKey: null,
    lastChartsMeta: { top: null, bot: null },
    // Streaming 3D Batch Funnel state
    batchFile: null,
    batchId: null,
    batchData: null,
    batchPollTimer: null,
    batchFilter: "ALL",
    batchSelectedSet: new Set(),
    batchActiveIdx: null,
    batchAutoLoadedFirst: false,
  };

  const $ = (id) => document.getElementById(id);
  const lang = () => (window.KOKUMILEI_STATE_LANG ? window.KOKUMILEI_STATE_LANG() : (localStorage.getItem("kokumilei_lang_v1") || "zh"));
  const isZh = () => lang() === "zh";

  const VERDICT_META = {
    pass_all_4: {
      zh: ["🟢 三层绿灯通过 · 优先合成验证", "badge-green", "tier-green", "已通过冻结连续分 (comp2/comp3) 或 30 ns × 3 平衡态物理滤网与收敛 QC，支持经典 γ-Glu VFT 闭态激活。"],
      en: ["🟢 3-Tier Green Pass · Priority Synthesis Lead", "badge-green", "tier-green", "Passed frozen continuous score (comp2/comp3) and/or 30 ns x 3 equilibrium MD gates + convergence QC."],
    },
    pass_stage_a: {
      zh: ["Stage A 绿灯 (comp2 ≥ +0.50) · 可进 MD 精修", "badge-blue", "tier-blue", "N-端锚定出射角与构象张力综合分 comp2 落在绿灯区；建议对关键候选补跑 24 ps 或 30 ns × 3 显式水 MD 精判。"],
      en: ["Stage A Green (comp2 ≥ +0.50) · Ready for MD", "badge-blue", "tier-blue", "Frozen Stage A composite comp2 passes green cutoff; run 24 ps or 30 ns x 3 explicit-water MD for top leads."],
    },
    borderline_stress: {
      zh: ["🟡 黄灯灰区复核 · 边界应力或收敛警示", "badge-amber", "tier-amber", "落在连续分灰区、存在中度物理应力或轨迹收敛漂移（QC_DRIFT_WARN），建议对照同母核参比后决策。"],
      en: ["🟡 Amber Review · Borderline Stress or Drift QC", "badge-amber", "tier-amber", "Falls in the amber review band due to moderate physical stress or convergence drift QC; inspect against parent reference."],
    },
    cliff_alert: {
      zh: ["🔴 红灯物理淘汰 · 高风险 2D 悬崖假阳性", "badge-red", "tier-red", "检测到脱锚、构象应变/张力校正结合能恶化或 VFT 瓣膜反激活张开，高概率属于 2D 假阳性悬崖。"],
      en: ["🔴 Red Cliff Alert · High-Risk 2D False Positive", "badge-red", "tier-red", "Detected anchor collapse, elevated strain/net energy penalty, or VFT lobe opening — high-risk 2D false positive."],
    },
    non_gamma_caution: {
      zh: ["非 γ-Glu 骨架提示 · 谨慎套用 γ-锚点门槛", "badge-orange", "tier-orange", "当前分子为 α-肽而非经典 γ-谷氨酰骨架。P1.5 实测表明非 γ 活性肽（如 α-LD）可采用不同结合模式，本滤网门槛主要校准于 γ-Glu 系列。"],
      en: ["Non-γ Scaffold Notice · Distinct Binding Mode", "badge-orange", "tier-orange", "Query is an α-peptide rather than a γ-glutamyl scaffold. As shown by active α-LD, non-γ peptides can use alternative modes outside the γ-Glu VFT calibration."],
    },
    anchor_blocked: {
      zh: ["⚠ N-端游离两性头基缺失/受阻", "badge-red", "tier-red", "未检测到可与 hCaSR 晶体 L-Trp 锚点结合的游离 N-端氨基头基（例如 N-端被糖基化、酰化或环化封闭），经典正构锚定路径受阻。"],
      en: ["⚠ Free N-Terminal Headgroup Blocked / Absent", "badge-red", "tier-red", "No canonical free N-terminal headgroup detected (e.g., N-glycosylated or N-acylated); canonical L-Trp orthosteric anchoring is sterically blocked."],
    },
  };

  function esc(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function hasExplicitWater(res) {
    return Boolean(res && res.explicit_water && Array.isArray(res.explicit_water.frames) && res.explicit_water.frames.length > 0);
  }

  function stopPlayback() {
    if (s3d.playTimer) {
      clearInterval(s3d.playTimer);
      s3d.playTimer = null;
    }
    s3d.isPlaying = false;
    updatePlayButtonUI();
  }

  function updatePlayButtonUI() {
    const btn = $("btn3dPlay");
    if (!btn) return;
    const zh = isZh();
    btn.classList.toggle("is-playing", s3d.isPlaying);
    btn.textContent = s3d.isPlaying ? (zh ? "⏸ 暂停" : "⏸ Pause") : (zh ? "▶ 播放" : "▶ Play");
  }

  function updateToolbarStates() {
    const hasW = hasExplicitWater(s3d.currentResult);
    const modeGrp = $("s3dWaterModeGroup");
    const hbBtn = $("btn3dToggleHbonds");
    if (modeGrp) {
      modeGrp.classList.toggle("hidden", !hasW);
      modeGrp.querySelectorAll(".seg-btn").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-wmode") === s3d.waterMode);
      });
    }
    if (hbBtn) {
      hbBtn.classList.toggle("hidden", !hasW);
      hbBtn.classList.toggle("is-active", s3d.showHbonds);
    }
    const surfBtn = $("btn3dToggleSurf");
    if (surfBtn) surfBtn.classList.toggle("is-active", s3d.showSurface);
    const trpBtn = $("btn3dToggleTrp");
    if (trpBtn) trpBtn.classList.toggle("is-active", s3d.showTrpRef);
    const lblBtn = $("btn3dToggleLabels");
    if (lblBtn) lblBtn.classList.toggle("is-active", s3d.showLabels);
  }

  async function ensureFullVftPdb() {
    if (s3d.fullVftPdb) return s3d.fullVftPdb;
    if (s3d.fullVftLoading) return null;
    s3d.fullVftLoading = true;
    try {
      const resp = await fetch("/api/3d/assets/vft-receptor");
      if (resp.ok) {
        s3d.fullVftPdb = await resp.text();
      }
    } catch (err) {
      console.error("Failed to fetch full 5K5S VFT PDB:", err);
    } finally {
      s3d.fullVftLoading = false;
    }
    return s3d.fullVftPdb;
  }

  function renderCapabilities() {
    const c = s3d.caps;
    if (!c) return;
    const strip = $("s3dCapStrip");
    const zh = isZh();
    const pills = [
      `<span class="cap-pill is-ready">● Stage A RDKit ${zh ? "就绪" : "Ready"}</span>`,
      c.vina_local
        ? `<span class="cap-pill is-ready">● Vina ${zh ? "本地就绪" : "Local Ready"}</span>`
        : `<span class="cap-pill is-fallback">○ Vina ${zh ? "云端精简" : "Optional"}</span>`,
      c.stage_b_gpu_md
        ? `<span class="cap-pill is-ready">● GPU MD: ${esc(c.gpu_name)}</span>`
        : `<span class="cap-pill is-fallback">○ GPU MD: ${zh ? "云端降级" : "CPU Cloud"}</span>`,
    ];
    strip.innerHTML = pills.join("");

    const radioB = $("s3dRadioB");
    const optB = $("s3dOptB");
    const descB = $("s3dStageBDesc");
    if (!c.stage_b_gpu_md) {
      radioB.disabled = true;
      optB.classList.add("is-disabled");
      if (radioB.checked) {
        document.querySelector('input[name="s3dStage"][value="stage_a"]').checked = true;
        updateStageRadioVisuals();
      }
      descB.textContent = zh
        ? `当前环境未检测到 GPU/OpenMM（${c.md_status_note}），已自动降级为 Stage A + 预计算显式水 MD 缓存库。`
        : `No GPU/OpenMM detected (${c.md_status_note}); fallen back to Stage A + precomputed explicit-water MD cache.`;
    } else {
      radioB.disabled = false;
      optB.classList.remove("is-disabled");
      descB.textContent = zh
        ? `已解锁本地显卡 ${c.gpu_name}（~75 秒异步）：TIP3P 显式水诱导契合 MD + 水壳/水盒轨迹 + 4 分量 MM-GBSA`
        : `Local GPU unlocked (${c.gpu_name}, ~75 s async): TIP3P explicit-water MD + trajectory/box + 4-comp MM-GBSA`;
    }

    const vinaRow = $("s3dVinaRow");
    if (vinaRow) vinaRow.classList.toggle("hidden", !c.vina_local);
    const batchVinaRow = $("s3dBatchVinaRow");
    if (batchVinaRow) batchVinaRow.classList.toggle("hidden", !c.vina_local);
    updateBatchStageBButton();
  }

  function updateStageRadioVisuals() {
    const val = document.querySelector('input[name="s3dStage"]:checked')?.value || "stage_a";
    $("s3dOptA").classList.toggle("is-selected", val === "stage_a");
    $("s3dOptB").classList.toggle("is-selected", val === "stage_b_md");
  }

  function updateBatchSpeedVisuals() {
    const val = document.querySelector('input[name="s3dBatchConfs"]:checked')?.value || "48";
    $("s3dSpeedFastOpt")?.classList.toggle("is-selected", val === "48");
    $("s3dSpeedStdOpt")?.classList.toggle("is-selected", val === "84");
  }

  function updateBatchLineCounter() {
    const txt = ($("s3dBatchText")?.value || "").replace(/\r\n/g, "\n");
    const lines = txt.split("\n").map((s) => s.trim()).filter((s) => s && !s.startsWith("#"));
    const n = lines.length;
    const pill = $("s3dBatchLineCount");
    if (pill) {
      pill.textContent = `${n} / 100`;
      pill.classList.toggle("is-over", n > 100);
    }
  }

  function switchS3dInputMode(mode) {
    s3d.inputMode = mode;
    $("s3dModeSeqBtn").classList.toggle("active", mode === "sequence");
    $("s3dModeSmiBtn").classList.toggle("active", mode === "smiles");
    $("s3dModeBatchBtn")?.classList.toggle("active", mode === "batch");
    $("s3dSeqPanel").classList.toggle("hidden", mode !== "sequence");
    $("s3dSmiPanel").classList.toggle("hidden", mode !== "smiles");
    $("s3dBatchPanel")?.classList.toggle("hidden", mode !== "batch");
    $("s3dSingleControls")?.classList.toggle("hidden", mode === "batch");
    $("s3dErrorBox").classList.add("hidden");
    const btnTxt = $("btnRun3dText");
    if (btnTxt) {
      const zh = isZh();
      btnTxt.textContent = mode === "batch"
        ? (zh ? "开始批量 Stage A 初筛" : "Run Batch Stage A Filter")
        : (zh ? "运行 3D 物理滤网" : "Run 3D Physical Filter");
    }
  }

  async function init3DPage() {
    if (!s3d.initialized) {
      s3d.initialized = true;
      wire3DEvents();
      await Promise.all([loadCapabilities(), load3DLibrary()]);
      if (!s3d.currentResult && s3d.libP15.length) {
        await loadPrecomputedCliff("cliff_18");
      }
    } else if (s3d.viewer) {
      setTimeout(() => { try { s3d.viewer.resize(); s3d.viewer.render(); } catch (_) {} }, 80);
    }
  }

  async function loadCapabilities() {
    try {
      const resp = await fetch("/api/3d/capabilities");
      if (!resp.ok) return;
      const data = await resp.json();
      s3d.caps = data.capabilities;
      renderCapabilities();
    } catch (err) {
      console.error("3D capabilities error:", err);
    }
  }

  async function load3DLibrary() {
    try {
      const qs = `profile=${encodeURIComponent(s3d.profile)}&strict_sar_parent=${s3d.strictSar ? "true" : "false"}`;
      const resp = await fetch(`/api/3d/library?${qs}`);
      if (!resp.ok) return;
      const data = await resp.json();
      s3d.libP15 = data.p15_cliff || [];
      s3d.libP1 = data.p1_docking || [];
      s3d.libMd30 = data.md30_benchmark || [];
      renderLibraryTable();
    } catch (err) {
      console.error("3D library error:", err);
    }
  }

  async function loadPrecomputedCliff(cliffTag) {
    stopPlayback();
    $("s3dErrorBox").classList.add("hidden");
    try {
      const qs = `profile=${encodeURIComponent(s3d.profile)}&strict_sar_parent=${s3d.strictSar ? "true" : "false"}`;
      const resp = await fetch(`/api/3d/library/cliff/${encodeURIComponent(cliffTag)}?${qs}`);
      if (!resp.ok) return;
      const data = await resp.json();
      s3d.currentJobId = null;
      s3d.currentCliffTag = cliffTag;
      s3d.batchActiveIdx = null;
      s3d.currentResult = data.result;
      if (data.result.sample_id) {
        switchS3dInputMode("sequence");
        $("s3dSeqInput").value = data.result.sample_id.replace(/^LIT-/, "");
      }
      render3DResult(data.result);
      renderLibraryTable();
    } catch (err) {
      $("s3dErrorBox").textContent = String(err);
      $("s3dErrorBox").classList.remove("hidden");
    }
  }

  async function submit3DJob(overridePayload = null) {
    stopPlayback();
    clearInterval(s3d.pollTimer);
    $("s3dErrorBox").classList.add("hidden");

    const stage = document.querySelector('input[name="s3dStage"]:checked')?.value || "stage_a";
    const preferCache = $("s3dPreferCache").checked;
    const useVina = $("s3dUseVina").checked && Boolean(s3d.caps?.vina_local);

    const payload = overridePayload || (s3d.inputMode === "smiles"
      ? {
          mode: "smiles",
          smiles: $("s3dSmiInput").value.trim(),
          label: $("s3dSmiLabel").value.trim() || null,
          stage,
          use_vina: useVina,
          prefer_precomputed: preferCache,
        }
      : {
          mode: "sequence",
          sequence: $("s3dSeqInput").value.trim(),
          stage,
          use_vina: useVina,
          prefer_precomputed: preferCache,
        });

    const btn = $("btnRun3d");
    btn.disabled = true;
    const progCard = $("s3dProgressCard");
    progCard.classList.remove("hidden");
    setProgress(4, payload.stage === "stage_b_md" ? "Stage A + GPU MD" : "Stage A", isZh() ? "正在提交任务..." : "Submitting 3D job...");

    try {
      const resp = await fetch("/api/3d/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || "Failed to submit 3D job.");
      }

      s3d.currentJobId = data.job_id;
      s3d.currentCliffTag = null;
      if (data.status === "done") {
        await pollJobOnce(data.job_id);
        return;
      }

      s3d.pollTimer = setInterval(() => pollJobOnce(data.job_id), 900);
    } catch (err) {
      btn.disabled = false;
      progCard.classList.add("hidden");
      $("s3dErrorBox").textContent = String(err.message || err);
      $("s3dErrorBox").classList.remove("hidden");
    }
  }

  async function pollJobOnce(jobId) {
    try {
      const resp = await fetch(`/api/3d/jobs/${encodeURIComponent(jobId)}`);
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Job polling failed.");

      setProgress(data.pct || 0, data.stage === "stage_b_md" ? "Stage A + B GPU MD" : "Stage A Fast Filter", data.message || "");
      if (data.status === "done") {
        clearInterval(s3d.pollTimer);
        $("btnRun3d").disabled = false;
        setTimeout(() => $("s3dProgressCard").classList.add("hidden"), 900);
        s3d.currentResult = data.result;
        s3d.currentCliffTag = data.result?.cliff_tag || null;
        render3DResult(data.result);
        renderLibraryTable();
      } else if (data.status === "error") {
        clearInterval(s3d.pollTimer);
        $("btnRun3d").disabled = false;
        $("s3dProgressCard").classList.add("hidden");
        $("s3dErrorBox").textContent = data.error || data.message || "3D job failed.";
        $("s3dErrorBox").classList.remove("hidden");
      }
    } catch (err) {
      clearInterval(s3d.pollTimer);
      $("btnRun3d").disabled = false;
      $("s3dProgressCard").classList.add("hidden");
      $("s3dErrorBox").textContent = String(err.message || err);
      $("s3dErrorBox").classList.remove("hidden");
    }
  }

  function setProgress(pct, stageLbl, msg) {
    $("s3dProgressStage").textContent = stageLbl;
    $("s3dProgressPct").textContent = `${Math.max(0, Math.min(100, pct))}%`;
    $("s3dProgressFill").style.width = `${Math.max(0, Math.min(100, pct))}%`;
    $("s3dProgressMsg").textContent = msg;
  }

  // ==================== FRAME PDB / SDF / WATER BUILDERS ====================

  function fmtFixed(val, width, dec) {
    const s = Number(val).toFixed(dec);
    return s.length >= width ? s.slice(0, width) : s.padStart(width, " ");
  }

  function buildFramePocketPdb(templatePdb, flatXyz) {
    const lines = templatePdb.split("\n");
    let atomIdx = 0;
    const out = new Array(lines.length);
    for (let i = 0; i < lines.length; i++) {
      const ln = lines[i];
      if (ln.startsWith("ATOM  ") || ln.startsWith("HETATM")) {
        const b = atomIdx * 3;
        if (b + 2 < flatXyz.length) {
          out[i] = ln.slice(0, 30) + fmtFixed(flatXyz[b], 8, 3) + fmtFixed(flatXyz[b + 1], 8, 3) + fmtFixed(flatXyz[b + 2], 8, 3) + ln.slice(54);
        } else {
          out[i] = ln;
        }
        atomIdx++;
      } else {
        out[i] = ln;
      }
    }
    return out.join("\n");
  }

  function buildFrameLigandSdf(templateSdf, flatXyz) {
    const lines = templateSdf.split("\n");
    const nAtoms = Math.floor(flatXyz.length / 3);
    for (let i = 0; i < nAtoms; i++) {
      const lnIdx = 4 + i;
      if (lnIdx >= lines.length) break;
      const b = i * 3;
      lines[lnIdx] = fmtFixed(flatXyz[b], 10, 4) + fmtFixed(flatXyz[b + 1], 10, 4) + fmtFixed(flatXyz[b + 2], 10, 4) + lines[lnIdx].slice(30);
    }
    return lines.join("\n");
  }

  function buildShellWatersPdb(watersArr) {
    const lines = [];
    const conects = [];
    let serial = 1;
    for (let i = 0; i < watersArr.length; i++) {
      const w = watersArr[i];
      const tier = w[9];
      const resSeq = ((w[10] || (i + 1)) % 9999) || 1;
      const ch = tier === 2 ? "B" : (tier === 1 ? "F" : "W");
      const rStr = String(resSeq).padStart(4, " ");

      const sO = serial++;
      const sH1 = serial++;
      const sH2 = serial++;

      lines.push(`HETATM${String(sO).padStart(5, " ")}  O   HOH ${ch}${rStr}    ${fmtFixed(w[0], 8, 3)}${fmtFixed(w[1], 8, 3)}${fmtFixed(w[2], 8, 3)}  1.00  0.00           O`);
      lines.push(`HETATM${String(sH1).padStart(5, " ")}  H1  HOH ${ch}${rStr}    ${fmtFixed(w[3], 8, 3)}${fmtFixed(w[4], 8, 3)}${fmtFixed(w[5], 8, 3)}  1.00  0.00           H`);
      lines.push(`HETATM${String(sH2).padStart(5, " ")}  H2  HOH ${ch}${rStr}    ${fmtFixed(w[6], 8, 3)}${fmtFixed(w[7], 8, 3)}${fmtFixed(w[8], 8, 3)}  1.00  0.00           H`);
      conects.push(`CONECT${String(sO).padStart(5, " ")}${String(sH1).padStart(5, " ")}${String(sH2).padStart(5, " ")}`);
    }
    lines.push(...conects, "END");
    return lines.join("\n");
  }

  function buildIonsPdb(ionsArr) {
    const lines = [];
    for (let i = 0; i < ionsArr.length; i++) {
      const [x, y, z, code] = ionsArr[i];
      const serial = String(i + 1).padStart(5, " ");
      const resSeq = String((i + 1) % 9999).padStart(4, " ");
      const elem = code === "NA" ? "Na" : "Cl";
      const aname = code === "NA" ? "NA  " : "CL  ";
      const rname = code === "NA" ? " NA" : " CL";
      lines.push(`HETATM${serial} ${aname}${rname} I${resSeq}    ${fmtFixed(x, 8, 3)}${fmtFixed(y, 8, 3)}${fmtFixed(z, 8, 3)}  1.00  0.00          ${elem.padStart(2, " ")}`);
    }
    lines.push("END");
    return lines.join("\n");
  }

  function buildBulkWatersPdb(flatO) {
    const n = Math.floor(flatO.length / 3);
    const lines = new Array(n + 1);
    for (let i = 0; i < n; i++) {
      const b = i * 3;
      const serial = String((i % 99999) + 1).padStart(5, " ");
      const resSeq = String((i % 9999) + 1).padStart(4, " ");
      lines[i] = `HETATM${serial}  O   HOH S${resSeq}    ${fmtFixed(flatO[b], 8, 3)}${fmtFixed(flatO[b + 1], 8, 3)}${fmtFixed(flatO[b + 2], 8, 3)}  1.00  0.00           O`;
    }
    lines[n] = "END";
    return lines.join("\n");
  }

  // ==================== MAIN RESULT & TELEMETRY RENDERER ====================

  function render3DResult(res) {
    if (!res) return;
    const zh = isZh();
    $("s3dEmptyState").classList.add("hidden");
    $("s3dResultWrap").classList.remove("hidden");

    const v = res.verdict || {};
    const meta = (VERDICT_META[v.verdict_code] || VERDICT_META.borderline_stress)[zh ? "zh" : "en"];
    $("s3dVerdictBanner").className = `tier-banner ${meta[2]}`;
    $("s3dVerdictBadge").className = `tier-badge ${meta[1]}`;
    $("s3dVerdictBadge").textContent = meta[0];
    $("s3dResultTitle").textContent = res.label || "Query";

    const hasW = hasExplicitWater(res);
    const srcLabels = {
      precomputed_p15_library: hasW
        ? (zh ? "P1.5 预计算库 · 含显式水轨迹" : "P1.5 Cache · Explicit-Water MD")
        : (zh ? "P1.5 预计算基准库 (秒载)" : "P1.5 Precomputed Cache"),
      live_stage_a: zh ? `Stage A 实时计算 (${res.elapsed_s}s)` : `Live Stage A (${res.elapsed_s}s)`,
      live_stage_b_md: zh ? `Stage A+B GPU 显式水 MD (${res.elapsed_s}s)` : `Live Stage A+B GPU MD (${res.elapsed_s}s)`,
    };
    const layerLabel = v.decision_layer === "L3_MD30"
      ? (zh ? " · L3 30ns×3 精判" : " · L3 30ns×3")
      : v.decision_layer === "L2_COMP3_24PS"
        ? " · L2 comp3"
        : v.decision_layer === "L2_COMP2_STAGE_A"
          ? " · L2 comp2"
          : "";
    $("s3dSourcePill").textContent = (srcLabels[res.source] || res.source) + layerLabel;

    let descText = (zh ? v.recommendation_zh : v.recommendation_en) || meta[3];
    if (v.rescued_by_md30) {
      descText = (zh ? "[30ns×3 救援翻案] " : "[Rescued by 30ns×3 MD] ") + descText;
    } else if (v.caught_by_md30) {
      descText = (zh ? "[30ns×3 精准截获] " : "[Caught by 30ns×3 MD] ") + descText;
    }
    $("s3dVerdictDesc").textContent = descText;

    // 4-Light Cards (Stage A + 24ps diagnostic telemetry; operational decision uses comp2/comp3 & 30ns MD)
    const lights = v.lights || {};
    const lightDefs = [
      ["anc_cb_cos", zh ? "① Cβ 侧链出射对齐" : "① Cβ Exit Alignment", "", zh ? "参考 ≥ 0.95 (μ=0.953)" : "Ref ≥ 0.95 (μ=0.953)"],
      ["anc_strain_kcal", zh ? "② 锚定构象内应变" : "② Anchored Strain", " kcal/mol", zh ? "参考 ≤ 18.0 (μ=20.6)" : "Ref ≤ 18.0 (μ=20.6)"],
      ["md_pocket_rmsd_A", zh ? "③ 24ps 口袋畸变" : "③ 24ps Pocket RMSD", " Å", zh ? "24ps ≤ 1.08 Å (μ=1.073)" : "24ps ≤ 1.08 Å (μ=1.073)"],
      ["md_nt_rmsd_final", zh ? "④ 24ps 末端锚定漂移" : "④ 24ps Final ntRMSD", " Å", zh ? "24ps 参考 ≤ 1.00 Å" : "24ps Ref ≤ 1.00 Å"],
    ];
    const dotColors = { green: "#16a34a", amber: "#d97706", red: "#dc2626", pending: "#94a3b8" };
    $("s3dLightsGrid").innerHTML = lightDefs.map(([key, title, unitStr, thr]) => {
      const item = lights[key] || { value: null, status: "pending" };
      const st = item.status || "pending";
      const valStr = item.value !== null && item.value !== undefined ? `${item.value}${unitStr}` : (zh ? "待 Stage B" : "Stage B");
      return `
        <div class="light-card st-${st}">
          <div class="light-head">
            <span>${esc(title)}</span>
            <span class="traffic-dot" style="background:${dotColors[st] || dotColors.pending}"></span>
          </div>
          <div class="light-val">${esc(valStr)}</div>
          <div class="light-thresh mono">${esc(thr)}</div>
        </div>
      `;
    }).join("");

    // Layer 3: 30 ns x 3 Equilibrium MD & Convergence QC Panel
    const md30Strip = $("s3dMd30Strip");
    const l3 = v.three_tier?.layer3_md30 || null;
    const pdelta = res.pair_delta || v.three_tier?.layer3b_pair_delta || null;
    if (md30Strip) {
      if (l3) {
        const l3Lights = l3.lights || {};
        const qc = l3.qc || {};
        const qcChip = qc.qc_pass
          ? `<span class="status-chip chip-green">${zh ? "收敛 QC 通过" : "QC Pass"} (ΔdG=${qc.half_drift_dG_kcal ?? "—"})</span>`
          : `<span class="status-chip chip-amber">⚠ ${zh ? "收敛漂移降级" : "QC Drift Warn"} (${esc((qc.qc_flags || []).join("; "))})</span>`;
        const sarLvl = pdelta?.sar_cliff_level;
        const sarChip = sarLvl && sarLvl !== "SELF_REF" && sarLvl !== "NO_REF"
          ? `<span class="status-chip ${sarLvl === "CLIFF_SEVERE" ? "chip-red" : sarLvl === "CLIFF_MODERATE" ? "chip-amber" : "chip-green"}">${zh ? "SAR 参比" : "SAR"} vs ${esc(pdelta.ref_name)}: ${esc(sarLvl)}</span>`
          : (sarLvl === "SELF_REF" ? `<span class="status-chip chip-green">${zh ? "母核标杆参比" : "Parent Benchmark"}</span>` : "");
        const cells = [
          ["dual_anchor_occ", zh ? "30ns 双锚占据率" : "30ns Dual Anchor", "", l3Lights.dual_anchor_occ],
          ["nt_rmsd_mean_A", zh ? "30ns N端漂移" : "30ns N-term RMSD", " Å", l3Lights.nt_rmsd_mean_A],
          ["dG_plus_strain_kcal", zh ? "30ns ΔG+Strain" : "30ns ΔG+Strain", " kcal", l3Lights.dG_plus_strain_kcal],
          ["lobe_open_dA", zh ? "30ns VFT 瓣膜张开" : "30ns VFT Lobe Δ", " Å", l3Lights.lobe_open_dA],
          ["anc_strain_guard", zh ? "预组织张力护栏" : "Strain Guard", " kcal", l3Lights.anc_strain_guard],
        ];
        const m30m = l3.metrics || {};
        const dpStr = pdelta?.delta_parent?.d_dG_plus_strain_kcal != null
          ? `Δ_parent=${pdelta.delta_parent.d_dG_plus_strain_kcal >= 0 ? "+" : ""}${pdelta.delta_parent.d_dG_plus_strain_kcal} kcal`
          : "";
        const profTag = l3.profile || s3d.profile || "balanced";
        md30Strip.innerHTML = `
          <div class="md30-strip-head">
            <span>${zh ? `Layer 3 · 30 ns × 3 无约束显式水 MD 精判（10–30 ns 窗口，${profTag} 档）` : `Layer 3 · 30 ns × 3 Unrestrained Explicit-Water MD (10–30 ns, ${profTag})`}</span>
            <div class="md30-badges">
              <span class="meta-pill mono">comp30=${l3.comp30_full != null ? (l3.comp30_full >= 0 ? "+" : "") + l3.comp30_full.toFixed(2) : "—"}</span>
              ${qcChip}
              ${sarChip}
            </div>
          </div>
          <div class="md30-grid">
            ${cells.map(([, title, unitStr, item]) => {
              const st = item?.status || "pending";
              const valStr = item?.value != null ? `${item.value}${unitStr}` : "—";
              return `<div class="md30-cell st-${st}">
                <div class="md30-cell-k"><span>${esc(title)}</span><span class="traffic-dot" style="background:${dotColors[st] || dotColors.pending}"></span></div>
                <div class="md30-cell-v mono">${esc(valStr)}</div>
                <div class="md30-cell-t mono">${esc(item?.threshold || "")}</div>
              </div>`;
            }).join("")}
            <div class="md30-cell st-pending">
              <div class="md30-cell-k"><span>${zh ? "30ns 口袋 RMSD (参考)" : "30ns Pocket RMSD"}</span></div>
              <div class="md30-cell-v mono">${m30m.md30_pocket_rmsd_mean_A != null ? `${m30m.md30_pocket_rmsd_mean_A.toFixed(3)} Å` : "—"}</div>
              <div class="md30-cell-t mono">${esc(dpStr || (zh ? "仅作配对 Δ 参考" : "Paired Δ ref only"))}</div>
            </div>
          </div>
        `;
        md30Strip.classList.remove("hidden");
      } else {
        md30Strip.innerHTML = "";
        md30Strip.classList.add("hidden");
      }
    }

    // Secondary Biophysical Telemetry
    const sa = res.stage_a || {};
    const sb = res.stage_b || null;
    const pills = [];
    if (res.casr_y !== undefined) {
      pills.push([zh ? "实测 hCaSR" : "Assay hCaSR", res.casr_y === 1 ? (zh ? "活性 (+)" : "Active (+)") : (zh ? "无活性 (−)" : "Inactive (−)")]);
    }
    if (v.comp2 !== null && v.comp2 !== undefined) {
      pills.push(["L2 comp2 (Stage A)", `${v.comp2 >= 0 ? "+" : ""}${Number(v.comp2).toFixed(2)} (${v.comp2_light})`]);
    }
    if (v.comp3 !== null && v.comp3 !== undefined) {
      pills.push(["L2 comp3 (A+24ps)", `${v.comp3 >= 0 ? "+" : ""}${Number(v.comp3).toFixed(2)} (${v.comp3_light})`]);
    }
    if (sa.ens_local_vina !== null && sa.ens_local_vina !== undefined) {
      pills.push([zh ? "锚定 Vina" : "Anchored Vina", `${sa.ens_local_vina} kcal/mol`]);
    }
    if (sa.ens_clash_pen !== null && sa.ens_clash_pen !== undefined) {
      pills.push([zh ? "初始刚性碰撞" : "Rigid Clash Pen", `${sa.ens_clash_pen}`]);
    }
    if (sb) {
      if (sb.md_pocket_waters_35A !== null && sb.md_pocket_waters_35A !== undefined) {
        pills.push([zh ? "口袋显式水 (3.5 Å)" : "Pocket H₂O (3.5 Å)", `${sb.md_pocket_waters_35A} H₂O`]);
      }
      pills.push(["24ps MM-GBSA ΔG", `${sb.dG_MMGBSA_kcal} kcal/mol`]);
      pills.push(["24ps MM-GBSA+Strain", `${sb.dG_MMGBSA_plus_strain} kcal/mol`]);
      pills.push(["ΔE_vdW", `${sb.dE_vdw_kcal}`]);
      pills.push(["ΔG_GB_desolv", `${sb.dG_GB_desolv_kcal}`]);
      pills.push([zh ? "24ps 双锚占有率" : "24ps Dual Anchor", `${Math.round(sb.md_dual_anchor_occ * 100)}%`]);
      pills.push([zh ? "24ps VFT 张开" : "24ps VFT Lobe Δ", `${sb.md_lobe_open_dA >= 0 ? "+" : ""}${sb.md_lobe_open_dA} Å`]);
    }
    $("s3dTelemetryStrip").innerHTML = pills
      .map(([k, val]) => `<div class="tele-pill">${esc(k)}<strong>${esc(val)}</strong></div>`)
      .join("");

    $("s3dCaveatBox").textContent = l3
      ? (zh
          ? "三层口径说明：Layer 2 采用发现集 γ-27 冻结标准化连续分 comp2/comp3（零重叠外部集 n=38 AUROC=0.745）；Layer 3 采用 30 ns × 3 平衡态物理底线 + 收敛漂移 QC（单轨迹原始 MM-GBSA 不作独立判据，同母核 Δ 默认作 SAR 顾问提示）。"
          : "3-tier calibration note: Layer 2 uses frozen γ-27 continuous comp2/comp3 (external n=38 AUROC=0.745); Layer 3 enforces 30 ns x 3 equilibrium physical gates + drift QC (raw MM-GBSA is never used alone; matched-pair Δ is SAR advisory).")
      : (sb
          ? (zh
              ? "机理提示：Layer 2 已切换为冻结 γ-27 连续分 comp3（GREEN ≥ +0.50 / RED < −0.50，外部验证 AUROC=0.745），替代旧 24 ps 硬阈值；关键先导可进一步导出至 WSL2/云端跑 30 ns × 3 精判。"
              : "Biophysics note: Layer 2 uses frozen γ-27 comp3 (GREEN ≥ +0.50 / RED < −0.50, external AUROC=0.745) replacing legacy 24 ps hard cutoffs; run 30 ns x 3 MD via CLI/cloud bundle for final lead refinement.")
          : (zh
              ? "当前显示 Layer 2A Stage A 快速锚定滤网（comp2 冻结标准分，双受体 5K5S + 7M3G）；如需查看 TIP3P 显式水模型与 24 ps comp3，请在本地 GPU 环境下运行 Stage B。"
              : "Showing fast Layer 2A Stage A dual-receptor filter (frozen comp2); run Stage B GPU explicit-water MD for TIP3P water shell and 24 ps comp3."));

    // 3Dmol.js Viewer + Right Analytics Rail
    const vCard = $("s3dViewerCard");
    const split = $("s3dWorkspaceSplit");
    const aCard = $("s3dAnalyticsCard");
    if (res.receptor_pocket_pdb && res.ligand_sdf) {
      vCard.classList.remove("hidden");

      const molKey = `${res.source || ""}|${res.cliff_tag || ""}|${res.label || ""}|${hasW ? res.explicit_water.n_frames : 0}`;
      const isNewMol = molKey !== s3d.lastMoleculeKey;
      s3d.lastMoleculeKey = molKey;

      const showAnalytics = hasW && res.explicit_water.frames.length > 1;
      const layoutChanged = split.classList.contains("has-analytics") !== showAnalytics;
      split.classList.toggle("has-analytics", showAnalytics);
      aCard.classList.toggle("hidden", !showAnalytics);

      if (hasW) {
        const nFrames = res.explicit_water.frames.length;
        if (isNewMol || s3d.frameIdx >= nFrames) {
          s3d.frameIdx = nFrames - 1;
          s3d.waterMode = "shell";
        }
        const slider = $("s3dFrameSlider");
        slider.min = "0";
        slider.max = String(nFrames - 1);
        slider.value = String(s3d.frameIdx);
      } else {
        s3d.frameIdx = 0;
      }

      updateExplicitWaterPanels(res);
      updateToolbarStates();
      render3DMolComplex(res, { resetCamera: isNewMol, forceResize: layoutChanged });
    } else {
      vCard.classList.add("hidden");
      aCard.classList.add("hidden");
      split.classList.remove("has-analytics");
    }
  }

  function updateExplicitWaterPanels(res) {
    const zh = isZh();
    const hasW = hasExplicitWater(res);
    const metaPill = $("s3dWaterMetaPill");
    const trajBar = $("s3dTrajBar");
    const bridgeBar = $("s3dBridgeSummary");
    const noWaterBanner = $("s3dNoWaterBanner");
    const boxHud = $("s3dBoxHud");

    if (hasW) {
      const ew = res.explicit_water;
      const box = ew.solvent_box || {};
      metaPill.classList.remove("hidden");
      metaPill.textContent = `TIP3P · ${(box.n_waters_total || 0).toLocaleString()} H₂O · ${ew.ionic_strength_M || 0.15} M NaCl · ${ew.n_frames} ${zh ? "帧" : "frames"}`;

      trajBar.classList.toggle("hidden", ew.frames.length <= 1);
      noWaterBanner.classList.add("hidden");

      updateFrameReadouts(res);
      renderMdCharts(res);

      if (s3d.waterMode === "box" && box.n_waters_total) {
        boxHud.classList.remove("hidden");
        boxHud.innerHTML = zh
          ? `<strong>十二面体 TIP3P 显式水盒</strong> · ${box.n_waters_total.toLocaleString()} H₂O · ${box.n_na} Na⁺ / ${box.n_cl} Cl⁻ · ${(box.n_atoms_total || 0).toLocaleString()} 原子<div class="hud-sub">口袋 8 Å 内为全原子 H-O-H 水壳；外围展示 ${box.n_waters_shown.toLocaleString()} 个均匀采样体相水</div>`
          : `<strong>Dodecahedron TIP3P Solvent Box</strong> · ${box.n_waters_total.toLocaleString()} H₂O · ${box.n_na} Na⁺ / ${box.n_cl} Cl⁻ · ${(box.n_atoms_total || 0).toLocaleString()} atoms<div class="hud-sub">All-atom H-O-H pocket shell (8 Å) + ${box.n_waters_shown.toLocaleString()} uniform bulk H₂O beads</div>`;
      } else {
        boxHud.classList.add("hidden");
      }
    } else {
      metaPill.classList.add("hidden");
      trajBar.classList.add("hidden");
      bridgeBar.classList.add("hidden");
      boxHud.classList.add("hidden");

      noWaterBanner.classList.remove("hidden");
      const gpuReady = Boolean(s3d.caps?.stage_b_gpu_md);
      const upBtn = $("btn3dUpgradeMd");
      upBtn.classList.toggle("hidden", !gpuReady);
      $("s3dNoWaterText").textContent = gpuReady
        ? (zh
            ? "当前视图为无显式水坐标的锚定构象；点击右侧按钮即可调用本机 GPU 实时运行 Stage B，生成 TIP3P 口袋水壳、水桥氢键、十二面体水盒与 0–24 ps 动态轨迹。"
            : "Current view has no explicit-water coordinates yet; click right to run live local GPU Stage B MD and generate the TIP3P water shell, water bridges, dodecahedron box, and 0–24 ps trajectory.")
        : (zh
            ? "当前为 Stage A 锚定构象（无显式水坐标）；下方 28 条 P1.5 悬崖基准肽均已内置完整显式水与十二面体水盒缓存，无 GPU 也可点击秒看。"
            : "Current view is a Stage A anchored pose (no explicit water yet); all 28 P1.5 cliff benchmark peptides below ship with full explicit-water & dodecahedron box caches usable without a GPU.");
    }

    updateViewerLegend(hasW);
  }

  function updateFrameReadouts(res) {
    if (!hasExplicitWater(res)) return;
    const zh = isZh();
    const ew = res.explicit_water;
    const fr = ew.frames[s3d.frameIdx] || ew.frames[ew.frames.length - 1];
    const m = fr.metrics || {};

    $("s3dFrameSlider").value = String(s3d.frameIdx);
    $("s3dFrameTimeLbl").textContent = `${Number(fr.time_ps).toFixed(1)} ps (${s3d.frameIdx + 1}/${ew.frames.length})`;

    const pktWarn = m.pocket_rmsd_A > 1.08 ? " is-warn" : "";
    const ntWarn = m.nt_rmsd_A > 1.00 ? " is-warn" : "";
    $("s3dFrameStats").innerHTML = [
      `<span class="fstat-chip is-water">${zh ? "3.5Å 水" : "3.5Å H₂O"}<strong>${m.waters_35A ?? 0}</strong></span>`,
      `<span class="fstat-chip is-water">${zh ? "水桥" : "Bridges"}<strong>${m.bridge_waters ?? 0}</strong></span>`,
      `<span class="fstat-chip">${zh ? "直连氢键" : "H-Bonds"}<strong>${m.direct_hbonds ?? 0}</strong></span>`,
      `<span class="fstat-chip${ntWarn}">${zh ? "N-端漂移" : "ntRMSD"}<strong>${Number(m.nt_rmsd_A ?? 0).toFixed(2)} Å</strong></span>`,
      `<span class="fstat-chip${pktWarn}">${zh ? "口袋畸变" : "pktRMSD"}<strong>${Number(m.pocket_rmsd_A ?? 0).toFixed(2)} Å</strong></span>`,
    ].join("");

    // Render structured H-bond & water-bridge details in right analytics rail
    const bridgeBar = $("s3dBridgeSummary");
    const bridges = fr.water_bridges || [];
    const hbs = fr.direct_hbonds || [];
    if (bridges.length || hbs.length) {
      bridgeBar.classList.remove("hidden");
      const bContent = bridges.length
        ? bridges.slice(0, 5).map((b) =>
            `<span class="bridge-tag">💧 ${esc(b.rec_res)}.${esc(b.rec_atom)}–H₂O–${esc(b.lig_atom)} (${b.d_wr}/${b.d_lw}Å)</span>`
          ).join("") + (bridges.length > 5 ? `<span class="muted-text" style="font-size:10.5px;">+${bridges.length - 5}</span>` : "")
        : `<span class="muted-text" style="font-size:11px;">${zh ? "当前帧无 3.5 Å 内单水分子桥" : "No 3.5 Å single-water bridges in this frame"}</span>`;

      const anchorHbs = hbs.filter((h) => h.is_anchor);
      const showList = (anchorHbs.length ? anchorHbs : hbs).slice(0, 6);
      const hContent = showList.length
        ? showList.map((h) =>
            `<span class="hbond-tag">⚡ ${esc(h.rec_res)}.${esc(h.rec_atom)}–${esc(h.lig_atom)} (${h.dist}Å)</span>`
          ).join("") + (hbs.length > showList.length ? `<span class="muted-text" style="font-size:10.5px;">+${hbs.length - showList.length}</span>` : "")
        : `<span class="muted-text" style="font-size:11px;">${zh ? "当前帧无 ≤3.5 Å 直连氢键" : "No direct H-bonds ≤3.5 Å"}</span>`;

      bridgeBar.innerHTML = `
        <div class="bridge-group">
          <div class="bridge-group-label">${zh ? `当前帧水桥氢键 (${Number(fr.time_ps).toFixed(0)} ps · ${bridges.length})` : `Water Bridges (${Number(fr.time_ps).toFixed(0)} ps · ${bridges.length})`}</div>
          <div class="bridge-pill-list">${bContent}</div>
        </div>
        <div class="bridge-group">
          <div class="bridge-group-label">${zh ? `当前帧直连氢键 (${hbs.length})` : `Direct H-Bonds (${hbs.length})`}</div>
          <div class="bridge-pill-list">${hContent}</div>
        </div>
      `;
    } else {
      bridgeBar.classList.add("hidden");
    }
  }

  function updateViewerLegend(hasW) {
    const zh = isZh();
    const el = $("s3dViewerLegend");
    if (!el) return;
    if (!hasW || s3d.waterMode === "off") {
      el.textContent = zh
        ? "青色棍状：5K5S 关键锚定残基 (Thr145/Ser147/Ala168/Ser170/Tyr218/Glu297) · 灰细线：共晶 L-Trp 参考 · 橙色球棍：当前配体" + (hasW && s3d.showHbonds ? " · 金色虚线：直连氢键" : "")
        : "Teal sticks: 5K5S canonical anchors · Gray wireframe: crystal L-Trp ref · Orange ball-stick: query ligand" + (hasW && s3d.showHbonds ? " · Gold dashes: direct H-bonds" : "");
      return;
    }
    if (s3d.waterMode === "box") {
      el.textContent = zh
        ? "灰白卡通：完整 5K5S VFT 双叶结构域 · 蓝框：十二面体水盒 · 淡蓝微球：TIP3P 体相水 · 紫球：Na⁺ · 绿球：Cl⁻ · 橙色：口袋内配体与全原子水壳"
        : "Light cartoon: full 5K5S VFT domain · Blue wireframe: dodecahedron PBC box · Pale beads: bulk TIP3P · Violet: Na⁺ · Green: Cl⁻ · Orange: ligand & pocket shell";
      return;
    }
    el.textContent = zh
      ? "青棍：6 个 VFT 锚定残基 · 橙球棍：配体 · 深蓝 H₂O：水桥水 · 天蓝 H₂O：3.5 Å 第一水化层 · 淡蓝：8 Å 口袋水壳 · 金虚线：直连氢键 · 蓝虚线：水桥"
      : "Teal sticks: 6 VFT anchors · Orange: ligand · Deep-blue H₂O: bridge water · Sky-blue H₂O: 3.5 Å shell · Pale blue: 8 Å shell · Gold dashes: direct H-bonds · Blue dashes: water bridges";
  }

  // ==================== PUBLICATION-GRADE VECTOR SVG CHARTS + TOOLTIPS + SVG/PNG EXPORT ====================

  function monotoneCubicPath(xs, ys) {
    const n = xs.length;
    if (n === 0) return "";
    if (n === 1) return `M ${xs[0].toFixed(2)},${ys[0].toFixed(2)}`;
    if (n === 2) return `M ${xs[0].toFixed(2)},${ys[0].toFixed(2)} L ${xs[1].toFixed(2)},${ys[1].toFixed(2)}`;

    // Fritsch-Carlson monotone cubic interpolation (zero overshoot)
    const d = new Array(n - 1);
    const h = new Array(n - 1);
    for (let i = 0; i < n - 1; i++) {
      h[i] = Math.max(1e-6, xs[i + 1] - xs[i]);
      d[i] = (ys[i + 1] - ys[i]) / h[i];
    }
    const m = new Array(n);
    m[0] = d[0];
    m[n - 1] = d[n - 2];
    for (let i = 1; i < n - 1; i++) {
      if (d[i - 1] * d[i] <= 0) {
        m[i] = 0;
      } else {
        const w1 = 2 * h[i] + h[i - 1];
        const w2 = h[i] + 2 * h[i - 1];
        m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
      }
    }
    for (let i = 0; i < n - 1; i++) {
      if (Math.abs(d[i]) < 1e-9) {
        m[i] = 0;
        m[i + 1] = 0;
      } else {
        const a = m[i] / d[i];
        const b = m[i + 1] / d[i];
        const s = a * a + b * b;
        if (s > 9) {
          const tau = 3 / Math.sqrt(s);
          m[i] = tau * a * d[i];
          m[i + 1] = tau * b * d[i];
        }
      }
    }

    let path = `M ${xs[0].toFixed(2)},${ys[0].toFixed(2)}`;
    for (let i = 0; i < n - 1; i++) {
      const dx = h[i] / 3;
      const c1x = xs[i] + dx;
      const c1y = ys[i] + m[i] * dx;
      const c2x = xs[i + 1] - dx;
      const c2y = ys[i + 1] - m[i + 1] * dx;
      path += ` C ${c1x.toFixed(2)},${c1y.toFixed(2)} ${c2x.toFixed(2)},${c2y.toFixed(2)} ${xs[i + 1].toFixed(2)},${ys[i + 1].toFixed(2)}`;
    }
    return path;
  }

  function linearPath(xs, ys) {
    return xs.map((x, i) => `${i === 0 ? "M" : "L"} ${x.toFixed(2)},${ys[i].toFixed(2)}`).join(" ");
  }

  function markerGlyph(shape, cx, cy, r, fill, strokeW) {
    const x = cx.toFixed(2);
    const y = cy.toFixed(2);
    if (shape === "diamond") {
      const d = (r * 1.28).toFixed(2);
      const pts = `${x},${(cy - r * 1.28).toFixed(2)} ${(cx + r * 1.28).toFixed(2)},${y} ${x},${(cy + r * 1.28).toFixed(2)} ${(cx - r * 1.28).toFixed(2)},${y}`;
      return `<polygon points="${pts}" fill="${fill}" stroke="#ffffff" stroke-width="${strokeW}"/>`;
    }
    if (shape === "square") {
      const s = r * 1.75;
      return `<rect x="${(cx - s / 2).toFixed(2)}" y="${(cy - s / 2).toFixed(2)}" width="${s.toFixed(2)}" height="${s.toFixed(2)}" rx="1.2" fill="${fill}" stroke="#ffffff" stroke-width="${strokeW}"/>`;
    }
    return `<circle cx="${x}" cy="${y}" r="${r.toFixed(2)}" fill="${fill}" stroke="#ffffff" stroke-width="${strokeW}"/>`;
  }

  function buildPublicationChartSvg(cfg, opts = {}) {
    const standalone = Boolean(opts.standalone);
    const W = 468;
    const titleExtraH = standalone ? 24 : 0;
    const H = 204 + titleExtraH;
    const padL = 50;
    const padR = 16;
    const padT = 28 + titleExtraH;
    const padB = 38;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const times = cfg.times;
    const tMin = cfg.tMin ?? 0;
    const tMax = Math.max(cfg.tMax ?? times[times.length - 1], 1);
    const yMin = cfg.yMin;
    const yMax = cfg.yMax;
    const xOf = (t) => padL + ((t - tMin) / Math.max(1e-6, tMax - tMin)) * plotW;
    const yOf = (v) => padT + plotH - ((Math.max(yMin, Math.min(yMax, v)) - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;

    const uid = cfg.uid;
    const fontSans = "Inter, 'PingFang SC', 'Microsoft YaHei', -apple-system, sans-serif";
    const fontMono = "'JetBrains Mono', Consolas, monospace";

    const p = [];
    p.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="font-family:${fontSans};">`);
    p.push("<defs>");
    cfg.series.forEach((s, si) => {
      if (s.gradient) {
        p.push(
          `<linearGradient id="grad_${uid}_${si}" x1="0" y1="0" x2="0" y2="1">` +
          `<stop offset="0%" stop-color="${s.color}" stop-opacity="${s.gradTop ?? 0.22}"/>` +
          `<stop offset="100%" stop-color="${s.color}" stop-opacity="0.01"/>` +
          `</linearGradient>`
        );
      }
    });
    p.push(`<clipPath id="clip_${uid}"><rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}"/></clipPath>`);
    p.push("</defs>");

    // Pure white canvas background
    p.push(`<rect x="0" y="0" width="${W}" height="${H}" fill="#ffffff"/>`);

    // Standalone publication title bar (for SVG / PNG export)
    if (standalone && cfg.exportTitle) {
      p.push(`<text x="${padL}" y="19" font-size="12.5" font-weight="700" fill="#0f243a">${esc(cfg.exportTitle)}</text>`);
    }

    // Subtle plot background
    p.push(`<rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#fcfdff"/>`);

    // Semantic threshold background bands (clipped cleanly to plot box)
    (cfg.bands || []).forEach((b) => {
      const yTop = yOf(Math.min(yMax, b.to));
      const yBot = yOf(Math.max(yMin, b.from));
      if (yBot > yTop) {
        p.push(`<rect x="${padL}" y="${yTop.toFixed(2)}" width="${plotW}" height="${(yBot - yTop).toFixed(2)}" fill="${b.fill}" opacity="${b.opacity ?? 0.65}" clip-path="url(#clip_${uid})"/>`);
      }
    });

    // Horizontal gridlines & Y ticks
    cfg.yTicks.forEach((val) => {
      const y = yOf(val);
      p.push(`<line x1="${padL}" y1="${y.toFixed(2)}" x2="${W - padR}" y2="${y.toFixed(2)}" stroke="#e6edf5" stroke-width="0.9" stroke-dasharray="2.5,2.5"/>`);
      p.push(`<line x1="${(padL - 4).toFixed(2)}" y1="${y.toFixed(2)}" x2="${padL}" y2="${y.toFixed(2)}" stroke="#64748b" stroke-width="1.1"/>`);
      p.push(`<text x="${(padL - 7).toFixed(2)}" y="${(y + 3.5).toFixed(2)}" font-size="10" fill="#475569" text-anchor="end" style="font-family:${fontMono};">${esc(cfg.yFmt(val))}</text>`);
    });

    // Vertical light gridlines & X ticks (0, 4, 8, 12, 16, 20, 24 ps)
    const xTicks = cfg.xTicks || [0, 4, 8, 12, 16, 20, 24];
    xTicks.forEach((tk) => {
      if (tk >= tMin - 0.01 && tk <= tMax + 0.01) {
        const x = xOf(tk);
        if (tk > tMin) {
          p.push(`<line x1="${x.toFixed(2)}" y1="${padT}" x2="${x.toFixed(2)}" y2="${(padT + plotH).toFixed(2)}" stroke="#eef3f8" stroke-width="0.8"/>`);
        }
        p.push(`<line x1="${x.toFixed(2)}" y1="${(padT + plotH).toFixed(2)}" x2="${x.toFixed(2)}" y2="${(padT + plotH + 4).toFixed(2)}" stroke="#64748b" stroke-width="1.1"/>`);
        p.push(`<text x="${x.toFixed(2)}" y="${(padT + plotH + 16).toFixed(2)}" font-size="10" fill="#475569" text-anchor="middle" style="font-family:${fontMono};">${tk}</text>`);
      }
    });

    // Clean L-frame axes (publication style)
    p.push(`<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${(padT + plotH).toFixed(2)}" stroke="#475569" stroke-width="1.25"/>`);
    p.push(`<line x1="${padL}" y1="${(padT + plotH).toFixed(2)}" x2="${(W - padR).toFixed(2)}" y2="${(padT + plotH).toFixed(2)}" stroke="#475569" stroke-width="1.25"/>`);

    // Axis titles
    const yMid = padT + plotH / 2;
    p.push(`<text x="14" y="${yMid.toFixed(1)}" font-size="10.5" font-weight="600" fill="#334155" text-anchor="middle" transform="rotate(-90 14 ${yMid.toFixed(1)})">${esc(cfg.yLabel)}</text>`);
    p.push(`<text x="${(padL + plotW / 2).toFixed(1)}" y="${(H - 6).toFixed(1)}" font-size="10.5" font-weight="600" fill="#334155" text-anchor="middle">${esc(cfg.xLabel)}</text>`);

    // Reference / Threshold dashed lines (labels drawn on top after data series for crisp readability)
    (cfg.thresholds || []).forEach((thr) => {
      if (thr.val >= yMin && thr.val <= yMax) {
        const y = yOf(thr.val);
        p.push(`<line x1="${padL}" y1="${y.toFixed(2)}" x2="${(W - padR).toFixed(2)}" y2="${y.toFixed(2)}" stroke="${thr.color}" stroke-width="1.2" stroke-dasharray="${thr.dash || "5,3"}" opacity="0.82"/>`);
      }
    });

    // Data series (gradient fill + path + crisp markers)
    cfg.series.forEach((s, si) => {
      const validPts = [];
      for (let i = 0; i < times.length; i++) {
        const val = s.values[i];
        if (val !== null && val !== undefined && !Number.isNaN(val)) {
          validPts.push({ idx: i, t: times[i], v: val, x: xOf(times[i]), y: yOf(val) });
        }
      }
      if (!validPts.length) return;
      const xs = validPts.map((pt) => pt.x);
      const ys = validPts.map((pt) => pt.y);
      const lineD = s.smooth ? monotoneCubicPath(xs, ys) : linearPath(xs, ys);

      if (s.gradient && validPts.length >= 2) {
        const baseY = yOf(s.areaBase !== undefined ? s.areaBase : yMin);
        const areaD = `${lineD} L ${xs[xs.length - 1].toFixed(2)},${baseY.toFixed(2)} L ${xs[0].toFixed(2)},${baseY.toFixed(2)} Z`;
        p.push(`<path d="${areaD}" fill="url(#grad_${uid}_${si})" clip-path="url(#clip_${uid})"/>`);
      }

      p.push(`<path d="${lineD}" fill="none" stroke="${s.color}" stroke-width="${s.strokeW || 2.3}" stroke-linecap="round" stroke-linejoin="round"${s.dash ? ` stroke-dasharray="${s.dash}"` : ""} clip-path="url(#clip_${uid})"/>`);

      validPts.forEach((pt) => {
        const isAct = !standalone && pt.idx === cfg.activeIdx;
        if (isAct) {
          p.push(`<circle cx="${pt.x.toFixed(2)}" cy="${pt.y.toFixed(2)}" r="7.2" fill="${s.color}" opacity="0.20"/>`);
        }
        p.push(markerGlyph(s.shape || "circle", pt.x, pt.y, isAct ? 4.4 : 3.2, s.color, isAct ? 1.8 : 1.4));
      });
    });

    // Threshold white-backed pill labels drawn cleanly above data series
    (cfg.thresholds || []).forEach((thr) => {
      if (thr.val >= yMin && thr.val <= yMax && thr.label) {
        const y = yOf(thr.val);
        const ly = thr.labelPos === "below" ? y + 12.5 : y - 4.5;
        const approxW = Array.from(thr.label).reduce((acc, ch) => acc + (ch.charCodeAt(0) > 127 ? 9.2 : 5.6), 0) + 10;
        const rx = W - padR - approxW - 2;
        const ry = ly - 9.2;
        p.push(`<rect x="${rx.toFixed(1)}" y="${ry.toFixed(1)}" width="${approxW.toFixed(1)}" height="12.6" rx="3" fill="#ffffff" fill-opacity="0.93" stroke="${thr.color}" stroke-opacity="0.40" stroke-width="0.75"/>`);
        p.push(`<text x="${(W - padR - 7).toFixed(1)}" y="${ly.toFixed(1)}" font-size="8.8" font-weight="700" fill="${thr.color}" text-anchor="end" style="font-family:${fontMono};">${esc(thr.label)}</text>`);
      }
    });

    // Top-left inline legend bar (crisp swatches + labels)
    let legX = padL + 2;
    const legY = titleExtraH + 15;
    cfg.series.forEach((s) => {
      p.push(`<line x1="${legX}" y1="${legY}" x2="${legX + 16}" y2="${legY}" stroke="${s.color}" stroke-width="2.4"${s.dash ? ` stroke-dasharray="${s.dash}"` : ""} stroke-linecap="round"/>`);
      p.push(markerGlyph(s.shape || "circle", legX + 8, legY, 3.0, s.color, 1.1));
      p.push(`<text x="${legX + 21}" y="${legY + 3.5}" font-size="10.5" font-weight="600" fill="#1e293b">${esc(s.label)}</text>`);
      legX += Math.max(122, s.label.length * 9 + 46);
    });

    // Active playhead vertical indicator & hover crosshair (interactive mode only)
    if (!standalone) {
      const actT = times[cfg.activeIdx] ?? times[times.length - 1];
      const ax = xOf(actT);
      p.push(`<line x1="${ax.toFixed(2)}" y1="${padT}" x2="${ax.toFixed(2)}" y2="${(padT + plotH).toFixed(2)}" stroke="#0f243a" stroke-width="1.35" stroke-dasharray="3,2.5" opacity="0.72"/>`);
      p.push(`<polygon points="${(ax - 4).toFixed(1)},${(padT - 1).toFixed(1)} ${(ax + 4).toFixed(1)},${(padT - 1).toFixed(1)} ${ax.toFixed(1)},${(padT + 5).toFixed(1)}" fill="#0f243a"/>`);

      // Dynamic hover guide line (hidden until mouseenter)
      p.push(`<line class="chart-hover-line" x1="${ax.toFixed(2)}" y1="${padT}" x2="${ax.toFixed(2)}" y2="${(padT + plotH).toFixed(2)}" stroke="#0284c7" stroke-width="1.2" opacity="0"/>`);

      // Interactive vertical hit strips per frame
      const stepW = plotW / Math.max(1, times.length - 1);
      times.forEach((t, idx) => {
        const cx = xOf(t);
        const rx = Math.max(padL, cx - stepW / 2);
        const rw = Math.min(W - padR, cx + stepW / 2) - rx;
        p.push(`<rect class="md-chart-hit" data-fidx="${idx}" data-cx="${cx.toFixed(2)}" x="${rx.toFixed(2)}" y="${padT}" width="${Math.max(10, rw).toFixed(2)}" height="${plotH}" fill="transparent" style="cursor:pointer"/>`);
      });
    }

    p.push("</svg>");
    return p.join("");
  }

  function wireInteractiveChart(containerEl, cfg) {
    const zh = isZh();
    const hoverLine = containerEl.querySelector(".chart-hover-line");
    let tooltip = containerEl.querySelector(".pub-chart-tooltip");
    if (!tooltip) {
      tooltip = document.createElement("div");
      tooltip.className = "pub-chart-tooltip hidden";
      containerEl.appendChild(tooltip);
    }

    const svgEl = containerEl.querySelector("svg");
    const hideHover = () => {
      if (hoverLine) hoverLine.setAttribute("opacity", "0");
      tooltip.classList.add("hidden");
    };

    containerEl.querySelectorAll(".md-chart-hit").forEach((rect) => {
      rect.addEventListener("mouseenter", () => {
        const idx = parseInt(rect.getAttribute("data-fidx"), 10);
        const cx = parseFloat(rect.getAttribute("data-cx"));
        if (hoverLine && !Number.isNaN(cx)) {
          hoverLine.setAttribute("x1", cx.toFixed(2));
          hoverLine.setAttribute("x2", cx.toFixed(2));
          hoverLine.setAttribute("opacity", "0.68");
        }
        const t = cfg.times[idx];
        const rowsHtml = cfg.series.map((s) => {
          const val = s.values[idx];
          const valStr = (val === null || val === undefined || Number.isNaN(val))
            ? (zh ? "平衡态 (N/A)" : "Equil. (N/A)")
            : `${s.fmt ? s.fmt(val) : val}${s.unit ? " " + s.unit : ""}`;
          return `<div class="tt-row"><span><span class="tt-dot" style="background:${s.color}"></span>${esc(s.label)}</span><strong class="mono">${esc(valStr)}</strong></div>`;
        }).join("");

        tooltip.innerHTML = `<div class="tt-head">t = ${t.toFixed(1)} ps (${idx + 1}/${cfg.times.length})</div>${rowsHtml}<div class="tt-hint">${zh ? "点击跳转至该帧" : "Click to jump to frame"}</div>`;
        tooltip.classList.remove("hidden");

        // Clamp horizontal tooltip position inside chart card
        const pct = Math.max(20, Math.min(80, (cx / 468) * 100));
        tooltip.style.left = `${pct}%`;
      });

      rect.addEventListener("click", () => {
        const idx = parseInt(rect.getAttribute("data-fidx"), 10);
        if (!Number.isNaN(idx)) {
          stopPlayback();
          jumpToFrame(idx);
        }
      });
    });

    if (svgEl) {
      svgEl.addEventListener("mouseleave", hideHover);
    }
  }

  function makeNiceTicks(minV, maxV, count = 4, integerOnly = false) {
    if (integerOnly) {
      const span = Math.max(1, Math.ceil(maxV) - Math.floor(minV));
      const step = span <= 5 ? 1 : (span <= 10 ? 2 : Math.ceil(span / 4));
      const ticks = [];
      for (let v = Math.floor(minV); v <= Math.ceil(maxV) + 0.001; v += step) {
        ticks.push(v);
      }
      return ticks;
    }
    const rawStep = (maxV - minV) / Math.max(1, count);
    const pow = Math.pow(10, Math.floor(Math.log10(Math.max(1e-6, rawStep))));
    const norm = rawStep / pow;
    const niceNorm = norm <= 1.2 ? 1 : (norm <= 2.2 ? 2 : (norm <= 3.5 ? 2.5 : (norm <= 6 ? 5 : 10)));
    const step = niceNorm * pow;
    const start = Math.floor(minV / step) * step;
    const ticks = [];
    for (let v = start; v <= maxV + step * 0.05; v += step) {
      if (v >= minV - 1e-6 && v <= maxV + 1e-6) {
        ticks.push(Number(v.toFixed(4)));
      }
    }
    return ticks.length >= 2 ? ticks : [minV, (minV + maxV) / 2, maxV];
  }

  function renderMdCharts(res) {
    if (!hasExplicitWater(res)) return;
    const frames = res.explicit_water.frames;
    if (frames.length < 2) return;
    const zh = isZh();
    const pepTag = (res.sample_id || res.label || "Peptide").split(" ")[0];

    const times = frames.map((f) => Number(f.time_ps));
    const curM = frames[s3d.frameIdx]?.metrics || {};
    const meanOf = (arr) => {
      const ok = arr.filter((v) => v !== null && v !== undefined && !Number.isNaN(v));
      return ok.length ? ok.reduce((a, b) => a + b, 0) / ok.length : 0;
    };

    let topCfg, botCfg;
    if (s3d.chartTab === "energy") {
      // Tab 2: MM-GBSA dG + VFT Lobe Opening
      const dgArr = frames.map((f) => (f.metrics?.dG_mmgbsa !== null && f.metrics?.dG_mmgbsa !== undefined ? Number(f.metrics.dG_mmgbsa) : null));
      const dgValid = dgArr.filter((v) => v !== null);
      const dgMean = meanOf(dgValid);
      const dgSd = dgValid.length > 1
        ? Math.sqrt(dgValid.reduce((acc, v) => acc + (v - dgMean) ** 2, 0) / (dgValid.length - 1))
        : 0;
      const dgMinRaw = dgValid.length ? Math.min(...dgValid) : -45;
      const dgMaxRaw = dgValid.length ? Math.max(...dgValid) : -15;
      const dgPad = Math.max(3, (dgMaxRaw - dgMinRaw) * 0.24);
      const dgYMin = Math.floor((dgMinRaw - dgPad) / 5) * 5;
      const dgYMax = Math.ceil((dgMaxRaw + dgPad) / 5) * 5;

      $("s3dChartTopTitle").textContent = zh ? "单帧 OBC2 MM-GBSA 结合能演化 (2–24 ps)" : "Single-Trajectory OBC2 MM-GBSA ΔG (2–24 ps)";
      $("s3dChartTopStat").textContent = curM.dG_mmgbsa != null
        ? (zh ? `当前: ${curM.dG_mmgbsa.toFixed(1)} · 均值: ${dgMean.toFixed(1)} ± ${dgSd.toFixed(1)} kcal/mol` : `Cur: ${curM.dG_mmgbsa.toFixed(1)} · Mean: ${dgMean.toFixed(1)} ± ${dgSd.toFixed(1)} kcal/mol`)
        : (zh ? `平衡态(0 ps) · 生产均值: ${dgMean.toFixed(1)} ± ${dgSd.toFixed(1)} kcal/mol` : `Equil (0 ps) · Prod Mean: ${dgMean.toFixed(1)} ± ${dgSd.toFixed(1)} kcal/mol`);

      topCfg = {
        uid: "mmgbsa",
        slug: `${pepTag}_MMGBSA_0_24ps`,
        exportTitle: `${pepTag} · OBC2 MM-GBSA ΔG Evolution (2–24 ps)`,
        times,
        tMin: 0,
        tMax: times[times.length - 1],
        yMin: dgYMin,
        yMax: dgYMax,
        yTicks: makeNiceTicks(dgYMin, dgYMax, 4, false),
        yFmt: (v) => v.toFixed(0),
        yLabel: "ΔG (kcal/mol)",
        xLabel: zh ? "无约束 MD 生产时间 (ps)" : "Unrestrained MD Time (ps)",
        activeIdx: s3d.frameIdx,
        bands: dgSd > 0 ? [{ from: dgMean - dgSd, to: dgMean + dgSd, fill: "#dbeafe", opacity: 0.55 }] : [],
        thresholds: [{ val: dgMean, color: "#1d4ed8", dash: "4,3", label: `${zh ? "均值" : "Mean"} ${dgMean.toFixed(1)}` }],
        series: [
          {
            values: dgArr,
            color: "#16324f",
            label: "ΔG_MMGBSA",
            unit: "kcal/mol",
            fmt: (v) => v.toFixed(2),
            smooth: true,
            gradient: false,
            shape: "circle",
          },
        ],
      };

      const lobeArr = frames.map((f) => Number(f.metrics?.lobe_open_dA ?? 0));
      const lobeMean = meanOf(lobeArr);
      const lMinRaw = Math.min(-0.25, ...lobeArr);
      const lMaxRaw = Math.max(0.35, ...lobeArr);
      const lYMin = Math.floor((lMinRaw - 0.12) * 5) / 5;
      const lYMax = Math.ceil((lMaxRaw + 0.14) * 5) / 5;

      $("s3dChartBotTitle").textContent = zh ? "VFT 捕蝇草双叶张开度演化 (LB1–LB2 ΔLobe)" : "VFT Venus-Flytrap Lobe Opening (ΔLobe)";
      $("s3dChartBotStat").textContent = zh
        ? `当前: ${(curM.lobe_open_dA >= 0 ? "+" : "")}${Number(curM.lobe_open_dA ?? 0).toFixed(2)} Å · 均值: ${(lobeMean >= 0 ? "+" : "")}${lobeMean.toFixed(2)} Å`
        : `Cur: ${(curM.lobe_open_dA >= 0 ? "+" : "")}${Number(curM.lobe_open_dA ?? 0).toFixed(2)} Å · Mean: ${(lobeMean >= 0 ? "+" : "")}${lobeMean.toFixed(2)} Å`;

      botCfg = {
        uid: "lobe",
        slug: `${pepTag}_VFT_LobeOpen_0_24ps`,
        exportTitle: `${pepTag} · hCaSR VFT Lobe Opening ΔLobe (0–24 ps)`,
        times,
        tMin: 0,
        tMax: times[times.length - 1],
        yMin: lYMin,
        yMax: lYMax,
        yTicks: makeNiceTicks(lYMin, lYMax, 4, false),
        yFmt: (v) => (v > 0 ? `+${v.toFixed(2)}` : v.toFixed(2)),
        yLabel: "ΔLobe (Å)",
        xLabel: zh ? "无约束 MD 生产时间 (ps)" : "Unrestrained MD Time (ps)",
        activeIdx: s3d.frameIdx,
        bands: [
          { from: lYMin, to: 0, fill: "#ecfdf5", opacity: 0.65 },
          { from: 0.2, to: lYMax, fill: "#fff1f2", opacity: 0.62 },
        ],
        thresholds: [
          { val: 0.0, color: "#475569", dash: "4,3", label: zh ? "5K5S 闭态 0.00 Å" : "Closed 5K5S 0.00 Å", labelPos: "below" },
        ],
        series: [
          {
            values: lobeArr,
            color: "#0f766e",
            label: zh ? "双叶张开 ΔLobe" : "Lobe Opening ΔLobe",
            unit: "Å",
            fmt: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(3)}`,
            smooth: true,
            gradient: true,
            areaBase: 0,
            gradTop: 0.18,
            shape: "diamond",
          },
        ],
      };
    } else {
      // Tab 1 (Default): Explicit Water / Bridges + Pocket / N-Term RMSD
      const w35 = frames.map((f) => Number(f.metrics?.waters_35A ?? 0));
      const wBr = frames.map((f) => Number(f.metrics?.bridge_waters ?? 0));
      const w35Mean = meanOf(w35.slice(1));
      const wMax = Math.max(4, Math.ceil(Math.max(...w35, ...wBr) + 1));

      $("s3dChartTopTitle").textContent = zh ? "口袋显式水与水桥动态演化 (0–24 ps)" : "Pocket Explicit Water & Bridges (0–24 ps)";
      $("s3dChartTopStat").textContent = zh
        ? `当前: ${curM.waters_35A ?? 0} 水 / ${curM.bridge_waters ?? 0} 桥 · 均值: ${w35Mean.toFixed(1)} H₂O`
        : `Cur: ${curM.waters_35A ?? 0} H₂O / ${curM.bridge_waters ?? 0} Br · Mean: ${w35Mean.toFixed(1)}`;

      topCfg = {
        uid: "water",
        slug: `${pepTag}_ExplicitWater_0_24ps`,
        exportTitle: `${pepTag} · Explicit Pocket Water & Water Bridges (0–24 ps)`,
        times,
        tMin: 0,
        tMax: times[times.length - 1],
        yMin: 0,
        yMax: wMax,
        yTicks: makeNiceTicks(0, wMax, 4, true),
        yFmt: (v) => String(Math.round(v)),
        yLabel: zh ? "水分子数 (N)" : "Water Count (N)",
        xLabel: zh ? "无约束 MD 生产时间 (ps)" : "Unrestrained MD Time (ps)",
        activeIdx: s3d.frameIdx,
        bands: [],
        thresholds: [],
        series: [
          {
            values: w35,
            color: "#0284c7",
            label: zh ? "3.5 Å 紧邻水 (H₂O)" : "3.5 Å First-Shell H₂O",
            unit: "H₂O",
            fmt: (v) => String(Math.round(v)),
            smooth: false,
            gradient: true,
            gradTop: 0.22,
            shape: "circle",
          },
          {
            values: wBr,
            color: "#0d9488",
            label: zh ? "水桥 H₂O (Bridge)" : "Bridge H₂O",
            unit: "H₂O",
            fmt: (v) => String(Math.round(v)),
            smooth: false,
            gradient: false,
            dash: "5,3",
            shape: "diamond",
          },
        ],
      };

      const pkt = frames.map((f) => Number(f.metrics?.pocket_rmsd_A ?? 0));
      const nt = frames.map((f) => Number(f.metrics?.nt_rmsd_A ?? 0));
      const rMax = Math.max(1.6, Math.ceil((Math.max(...pkt, ...nt) + 0.25) * 4) / 4);

      $("s3dChartBotTitle").textContent = zh ? "VFT 口袋畸变与 N-端锚定漂移 (0–24 ps)" : "VFT Pocket Distortion & N-Term Drift (0–24 ps)";
      $("s3dChartBotStat").textContent = zh
        ? `当前: 口袋 ${Number(curM.pocket_rmsd_A ?? 0).toFixed(2)} Å · 锚定 ${Number(curM.nt_rmsd_A ?? 0).toFixed(2)} Å`
        : `Cur: Pkt ${Number(curM.pocket_rmsd_A ?? 0).toFixed(2)} Å · N-Term ${Number(curM.nt_rmsd_A ?? 0).toFixed(2)} Å`;

      botCfg = {
        uid: "rmsd",
        slug: `${pepTag}_Pocket_Anchor_RMSD_0_24ps`,
        exportTitle: `${pepTag} · VFT Pocket Distortion & N-Term Anchor RMSD (0–24 ps)`,
        times,
        tMin: 0,
        tMax: times[times.length - 1],
        yMin: 0,
        yMax: rMax,
        yTicks: makeNiceTicks(0, rMax, 4, false),
        yFmt: (v) => v.toFixed(1),
        yLabel: "RMSD (Å)",
        xLabel: zh ? "无约束 MD 生产时间 (ps)" : "Unrestrained MD Time (ps)",
        activeIdx: s3d.frameIdx,
        bands: [
          { from: 0, to: 1.0, fill: "#ecfdf5", opacity: 0.72 },
          { from: 1.08, to: rMax, fill: "#fff1f2", opacity: 0.62 },
        ],
        thresholds: [
          { val: 1.08, color: "#d97706", dash: "5,3", label: zh ? "口袋阈值 1.08 Å" : "Pkt thr 1.08 Å", labelPos: "above" },
          { val: 1.0, color: "#4f46e5", dash: "3,3", label: zh ? "锚定阈值 1.00 Å" : "N-Term 1.00 Å", labelPos: "below" },
        ],
        series: [
          {
            values: pkt,
            color: "#d97706",
            label: zh ? "VFT 口袋畸变" : "VFT Pocket RMSD",
            unit: "Å",
            fmt: (v) => v.toFixed(3),
            smooth: true,
            gradient: false,
            shape: "circle",
          },
          {
            values: nt,
            color: "#4f46e5",
            label: zh ? "N-端锚定漂移" : "N-Term Drift",
            unit: "Å",
            fmt: (v) => v.toFixed(3),
            smooth: true,
            gradient: true,
            gradTop: 0.14,
            shape: "diamond",
          },
        ],
      };
    }

    s3d.lastChartsMeta = { top: topCfg, bot: botCfg };

    const topWrap = $("s3dWaterChartBox");
    const botWrap = $("s3dRmsdChartBox");
    topWrap.innerHTML = buildPublicationChartSvg(topCfg, { standalone: false });
    botWrap.innerHTML = buildPublicationChartSvg(botCfg, { standalone: false });
    wireInteractiveChart(topWrap, topCfg);
    wireInteractiveChart(botWrap, botCfg);
  }

  function exportChart(slot, format) {
    const cfg = s3d.lastChartsMeta[slot];
    if (!cfg) return;
    const svgText = buildPublicationChartSvg(cfg, { standalone: true });
    const safeName = (cfg.slug || "KokumiLei_MD_Chart").replace(/[^A-Za-z0-9._-]+/g, "_");

    if (format === "svg") {
      const blob = new Blob([svgText], { type: "image/svg+xml;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `KokumiLei_${safeName}.svg`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      return;
    }

    // 3x Retina high-DPI PNG export on pure white background
    const scale = 3;
    const svgBlob = new Blob([svgText], { type: "image/svg+xml;charset=utf-8" });
    const svgUrl = URL.createObjectURL(svgBlob);
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = img.width * scale;
      canvas.height = img.height * scale;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.scale(scale, scale);
      ctx.drawImage(img, 0, 0);
      URL.revokeObjectURL(svgUrl);
      canvas.toBlob((pngBlob) => {
        if (!pngBlob) return;
        const pngUrl = URL.createObjectURL(pngBlob);
        const a = document.createElement("a");
        a.href = pngUrl;
        a.download = `KokumiLei_${safeName}.png`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(pngUrl);
      }, "image/png");
    };
    img.onerror = () => URL.revokeObjectURL(svgUrl);
    img.src = svgUrl;
  }

  // ==================== 3DMOL.JS INTERACTIVE COMPLEX & EXPLICIT-WATER RENDERER ====================

  async function render3DMolComplex(res, opts = {}) {
    const container = $("mol3dCanvas");
    if (!window.$3Dmol) {
      container.innerHTML = `<div class="viewer-fallback"><strong>${
        isZh() ? "3Dmol.js 离线未加载" : "3Dmol.js unavailable offline"
      }</strong><p class="muted-text">${
        isZh() ? "您仍可点击右上角「下载复合物 PDB / 下载配体 SDF」并在 PyMOL 或 ChimeraX 中打开查看。" : "You can still download the .PDB complex or .SDF ligand above to inspect in PyMOL / ChimeraX."
      }</p></div>`;
      return;
    }

    const hasW = hasExplicitWater(res);
    const viewKind = (hasW && s3d.waterMode === "box") ? "box" : "pocket";
    const needReset = Boolean(opts.resetCamera) || !s3d.viewer || (s3d.lastViewKind !== viewKind);

    if (viewKind === "box" && !s3d.fullVftPdb) {
      await ensureFullVftPdb();
    }

    let savedView = null;
    if (!s3d.viewer || !container.querySelector("canvas")) {
      container.innerHTML = "";
      s3d.viewer = window.$3Dmol.createViewer(container, { backgroundColor: "#f8fafc" });
    } else {
      if (!needReset) {
        try { savedView = s3d.viewer.getView(); } catch (_) { savedView = null; }
      }
      if (opts.forceResize) {
        try { s3d.viewer.resize(); } catch (_) {}
      }
      s3d.viewer.removeAllModels();
      s3d.viewer.removeAllShapes();
      s3d.viewer.removeAllLabels();
      s3d.viewer.removeAllSurfaces();
    }

    const viewer = s3d.viewer;
    const anchorResis = [145, 147, 168, 170, 218, 297];

    let pocketPdb = res.receptor_pocket_pdb;
    let ligandSdf = res.ligand_sdf;
    let curFrame = null;
    if (hasW) {
      const ew = res.explicit_water;
      curFrame = ew.frames[s3d.frameIdx] || ew.frames[ew.frames.length - 1];
      if (ew.pocket_template_pdb && curFrame.pocket_xyz) {
        pocketPdb = buildFramePocketPdb(ew.pocket_template_pdb, curFrame.pocket_xyz);
      }
      if (ew.ligand_template_sdf && curFrame.ligand_xyz) {
        ligandSdf = buildFrameLigandSdf(ew.ligand_template_sdf, curFrame.ligand_xyz);
      }
    }

    // 1. Receptor layer
    let recModel = null;
    if (viewKind === "box" && s3d.fullVftPdb) {
      const fullModel = viewer.addModel(s3d.fullVftPdb, "pdb");
      fullModel.setStyle({}, { cartoon: { color: "#94a3b8", opacity: 0.72 } });
      fullModel.setStyle(
        { resi: anchorResis },
        { cartoon: { color: "#0f766e" }, stick: { colorscheme: "cyanCarbon", radius: 0.17 } }
      );
      recModel = fullModel;
    } else {
      recModel = viewer.addModel(pocketPdb, "pdb");
      recModel.setStyle({}, { cartoon: { color: "#cbd5e1", opacity: 0.85 } });
      recModel.setStyle(
        { resi: anchorResis },
        { cartoon: { color: "#0f766e" }, stick: { colorscheme: "cyanCarbon", radius: 0.16 } }
      );
      if (s3d.showSurface && !s3d.isPlaying) {
        viewer.addSurface(window.$3Dmol.SurfaceType.VDW, { opacity: 0.20, color: "#94a3b8" }, { model: recModel });
      }
    }

    if (s3d.showLabels && viewKind !== "box") {
      const lblMap = { 145: "Thr145", 147: "Ser147", 168: "Ala168", 170: "Ser170", 218: "Tyr218", 297: "Glu297" };
      anchorResis.forEach((rid) => {
        const atoms = recModel.selectedAtoms({ resi: rid, atom: "CA" });
        if (atoms && atoms.length) {
          viewer.addLabel(lblMap[rid], {
            position: atoms[0],
            backgroundColor: "rgba(15, 36, 58, 0.78)",
            fontColor: "#ffffff",
            fontSize: 11,
            borderRadius: 4,
            inFront: true,
          });
        }
      });
    }

    // 2. Crystal L-Trp reference
    if (s3d.showTrpRef && res.native_trp_pdb && viewKind !== "box") {
      const trpModel = viewer.addModel(res.native_trp_pdb, "pdb");
      trpModel.setStyle({}, { line: { color: "#64748b", linewidth: 2.5 } });
    }

    // 3. Query peptide ligand
    const ligModel = viewer.addModel(ligandSdf, "sdf");
    ligModel.setStyle({}, {
      stick: { colorscheme: "orangeCarbon", radius: viewKind === "box" ? 0.30 : 0.24 },
      sphere: { colorscheme: "orangeCarbon", scale: viewKind === "box" ? 0.34 : 0.26 },
    });

    // 4. Explicit TIP3P Pocket Water Shell
    if (hasW && curFrame && s3d.waterMode !== "off" && Array.isArray(curFrame.waters) && curFrame.waters.length) {
      const wPdb = buildShellWatersPdb(curFrame.waters);
      const wModel = viewer.addModel(wPdb, "pdb");

      wModel.setStyle({ chain: "W" }, { stick: { radius: 0.085, color: "#7dd3fc", opacity: 0.48 } });
      wModel.setStyle(
        { chain: "W", elem: "O" },
        {
          stick: { radius: 0.085, color: "#7dd3fc", opacity: 0.48 },
          sphere: { radius: 0.20, color: "#38bdf8", opacity: 0.45 },
        }
      );

      wModel.setStyle(
        { chain: "F" },
        {
          stick: { radius: 0.12, color: "#38bdf8" },
          sphere: { radius: 0.16, color: "#f8fafc" },
        }
      );
      wModel.setStyle(
        { chain: "F", elem: "O" },
        {
          stick: { radius: 0.12, color: "#38bdf8" },
          sphere: { radius: 0.34, color: "#0284c7" },
        }
      );

      wModel.setStyle(
        { chain: "B" },
        {
          stick: { radius: 0.15, color: "#2563eb" },
          sphere: { radius: 0.20, color: "#ffffff" },
        }
      );
      wModel.setStyle(
        { chain: "B", elem: "O" },
        {
          stick: { radius: 0.15, color: "#2563eb" },
          sphere: { radius: 0.44, color: "#1d4ed8" },
        }
      );
    }

    // 5. Full Dodecahedron Solvent Box + Na+/Cl- Ions + Bulk TIP3P Water Cloud
    let boxBoundsModel = null;
    if (viewKind === "box" && res.explicit_water?.solvent_box) {
      const box = res.explicit_water.solvent_box;
      if (Array.isArray(box.polyhedron_edges)) {
        box.polyhedron_edges.forEach(([a, b]) => {
          viewer.addCylinder({
            start: { x: a[0], y: a[1], z: a[2] },
            end: { x: b[0], y: b[1], z: b[2] },
            radius: 0.24,
            color: "#0284c7",
            opacity: 0.58,
            fromCap: 1,
            toCap: 1,
          });
        });
      }
      if (Array.isArray(box.ions) && box.ions.length) {
        if (!box._cachedIonsPdb) box._cachedIonsPdb = buildIonsPdb(box.ions);
        const ionModel = viewer.addModel(box._cachedIonsPdb, "pdb");
        ionModel.setStyle({ resn: "NA" }, { sphere: { color: "#7c3aed", radius: 1.25, opacity: 0.92 } });
        ionModel.setStyle({ resn: "CL" }, { sphere: { color: "#16a34a", radius: 1.45, opacity: 0.92 } });
      }
      if (Array.isArray(box.bulk_waters_o) && box.bulk_waters_o.length) {
        if (!box._cachedBulkPdb) box._cachedBulkPdb = buildBulkWatersPdb(box.bulk_waters_o);
        boxBoundsModel = viewer.addModel(box._cachedBulkPdb, "pdb");
        boxBoundsModel.setStyle({}, { sphere: { color: "#38bdf8", radius: 0.62, opacity: 0.22 } });
      }
    }

    // 6. 3D Dashed Direct H-Bonds & Water-Bridge Lines
    if (hasW && curFrame && s3d.showHbonds) {
      if (Array.isArray(curFrame.direct_hbonds)) {
        curFrame.direct_hbonds.forEach((hb) => {
          viewer.addCylinder({
            start: { x: hb.p1[0], y: hb.p1[1], z: hb.p1[2] },
            end: { x: hb.p2[0], y: hb.p2[1], z: hb.p2[2] },
            radius: hb.is_anchor ? 0.085 : 0.055,
            color: hb.is_anchor ? "#d97706" : "#f59e0b",
            opacity: hb.is_anchor ? 0.95 : 0.65,
            dashed: true,
            dashLength: 0.24,
            gapLength: 0.18,
          });
        });
      }
      if (s3d.waterMode !== "off" && Array.isArray(curFrame.water_bridges)) {
        curFrame.water_bridges.forEach((wb) => {
          viewer.addCylinder({
            start: { x: wb.lig_p[0], y: wb.lig_p[1], z: wb.lig_p[2] },
            end: { x: wb.wat_p[0], y: wb.wat_p[1], z: wb.wat_p[2] },
            radius: 0.09,
            color: "#0284c7",
            opacity: 0.95,
            dashed: true,
            dashLength: 0.22,
            gapLength: 0.16,
          });
          viewer.addCylinder({
            start: { x: wb.wat_p[0], y: wb.wat_p[1], z: wb.wat_p[2] },
            end: { x: wb.rec_p[0], y: wb.rec_p[1], z: wb.rec_p[2] },
            radius: 0.09,
            color: "#0284c7",
            opacity: 0.95,
            dashed: true,
            dashLength: 0.22,
            gapLength: 0.16,
          });
        });
      }
    }

    s3d.lastViewKind = viewKind;

    if (savedView && !needReset) {
      try {
        viewer.setView(savedView);
      } catch (_) {
        viewer.zoomTo({ model: ligModel });
      }
    } else if (viewKind === "box") {
      viewer.zoomTo(boxBoundsModel ? { model: boxBoundsModel } : {}, 240);
      viewer.zoom(1.06);
    } else {
      viewer.zoomTo({ model: ligModel }, 220);
      viewer.zoom(0.76);
    }
    viewer.render();
    // Ensure crisp canvas dimensions after CSS grid reflow
    requestAnimationFrame(() => { try { viewer.resize(); viewer.render(); } catch (_) {} });
  }

  function jumpToFrame(idx) {
    if (!hasExplicitWater(s3d.currentResult)) return;
    const n = s3d.currentResult.explicit_water.frames.length;
    s3d.frameIdx = ((idx % n) + n) % n;
    updateFrameReadouts(s3d.currentResult);
    renderMdCharts(s3d.currentResult);
    render3DMolComplex(s3d.currentResult, { resetCamera: false });
  }

  function togglePlayback() {
    if (!hasExplicitWater(s3d.currentResult)) return;
    const n = s3d.currentResult.explicit_water.frames.length;
    if (n <= 1) return;
    if (s3d.isPlaying) {
      stopPlayback();
      return;
    }
    if (s3d.frameIdx >= n - 1) {
      s3d.frameIdx = 0;
      jumpToFrame(0);
    }
    s3d.isPlaying = true;
    updatePlayButtonUI();
    const intervalMs = s3d.playSpeed === 2 ? 240 : 480;
    s3d.playTimer = setInterval(() => {
      if (!hasExplicitWater(s3d.currentResult)) {
        stopPlayback();
        return;
      }
      const next = (s3d.frameIdx + 1) % s3d.currentResult.explicit_water.frames.length;
      jumpToFrame(next);
    }, intervalMs);
  }

  // ==================== BENCHMARK LIBRARY TABLE ====================

  function renderLibraryTable() {
    const zh = isZh();
    const head = $("s3dLibHead");
    const body = $("s3dLibBody");
    const q = ($("s3dLibSearch")?.value || "").trim().toLowerCase();

    if (s3d.libTab === "md30") {
      head.innerHTML = `<tr>
        <th>${zh ? "编号" : "Sample"}</th>
        <th>${zh ? "序列" : "Peptide"}</th>
        <th>${zh ? "实测" : "Assay"}</th>
        <th>L2 comp3</th>
        <th>${zh ? "双锚占据" : "Dual Occ"}</th>
        <th>${zh ? "30ns N端 (Å)" : "ntRMSD"}</th>
        <th>${zh ? "30ns ΔG+Str" : "ΔG+Strain"}</th>
        <th>${zh ? "瓣膜张开 (Å)" : "Lobe Δ"}</th>
        <th>${zh ? "收敛 QC" : "Drift QC"}</th>
        <th>${zh ? "SAR 参比 Δ" : "SAR Δ"}</th>
        <th>${zh ? "三层最终裁决" : "3-Tier Verdict"}</th>
      </tr>`;

      const filtered = s3d.libMd30.filter((r) =>
        !q || `${r.sample_id} ${r.residues} ${r.cliff_family} ${r.cohort_role}`.toLowerCase().includes(q)
      );
      body.innerHTML = filtered.map((r) => {
        const m = r.md30 || {};
        const v = r.verdict || {};
        const fl = v.final_light || "amber";
        const chipCls = fl === "green" ? "chip-green" : fl === "red" ? "chip-red" : "chip-amber";
        let chipTxt = fl === "green" ? (zh ? "🟢 绿灯推荐" : "🟢 Green")
          : fl === "red" ? (zh ? "🔴 红灯淘汰" : "🔴 Red")
          : (zh ? "🟡 灰区复核" : "🟡 Amber");
        if (v.rescued_by_md30) chipTxt += zh ? " · 救援" : " · Rescue";
        else if (v.caught_by_md30) chipTxt += zh ? " · 截获" : " · Caught";
        const qcHtml = v.qc_pass === false
          ? `<span class="status-chip chip-amber">WARN (${Number(m.md30_half_drift_dG_kcal ?? 0).toFixed(1)})</span>`
          : `<span class="status-chip chip-green">PASS</span>`;
        const sar = v.sar_cliff_level || "—";
        const sarCls = sar === "CLIFF_SEVERE" ? "chip-red" : sar === "CLIFF_MODERATE" ? "chip-amber" : "chip-green";
        const activeRow = s3d.currentCliffTag === r.cliff_tag ? " is-active-row" : "";
        return `<tr class="clickable-row${activeRow}" data-cliff="${esc(r.cliff_tag)}">
          <td class="mono"><strong>${esc(r.sample_id)}</strong></td>
          <td class="mono">${esc(r.residues)}</td>
          <td>${r.casr_y === 1 ? '<span class="status-chip chip-green">+</span>' : '<span class="status-chip chip-red">− (2D-FP)</span>'}</td>
          <td class="mono">${r.comp3 != null ? `${r.comp3 >= 0 ? "+" : ""}${Number(r.comp3).toFixed(2)}` : "—"}</td>
          <td class="mono">${m.md30_dual_anchor_occ_mean != null ? Number(m.md30_dual_anchor_occ_mean).toFixed(2) : "—"}</td>
          <td class="mono">${m.md30_nt_rmsd_mean_A != null ? Number(m.md30_nt_rmsd_mean_A).toFixed(2) : "—"}</td>
          <td class="mono">${m.md30_dG_plus_strain_mean_kcal != null ? Number(m.md30_dG_plus_strain_mean_kcal).toFixed(1) : "—"}</td>
          <td class="mono">${m.md30_lobe_open_mean_dA != null ? `${m.md30_lobe_open_mean_dA >= 0 ? "+" : ""}${Number(m.md30_lobe_open_mean_dA).toFixed(2)}` : "—"}</td>
          <td>${qcHtml}</td>
          <td><span class="status-chip ${sarCls}">${esc(sar)}</span></td>
          <td><span class="status-chip ${chipCls}">${esc(chipTxt)}</span></td>
        </tr>`;
      }).join("");

      body.querySelectorAll("tr[data-cliff]").forEach((tr) => {
        tr.addEventListener("click", () => loadPrecomputedCliff(tr.getAttribute("data-cliff")));
      });
    } else if (s3d.libTab === "p15") {
      head.innerHTML = `<tr>
        <th>${zh ? "编号" : "Sample"}</th>
        <th>${zh ? "序列" : "Peptide"}</th>
        <th>${zh ? "悬崖类型 / 角色" : "Cliff Family"}</th>
        <th>${zh ? "实测" : "Assay"}</th>
        <th>Cβ cos</th>
        <th>${zh ? "应变 (kcal)" : "Strain"}</th>
        <th>${zh ? "24ps 口袋 (Å)" : "24ps Pkt"}</th>
        <th>L2 comp3</th>
        <th>${zh ? "3.5Å 水" : "H₂O"}</th>
        <th>30ns ΔG+Str</th>
        <th>${zh ? "三层裁决" : "3-Tier Verdict"}</th>
      </tr>`;

      const filtered = s3d.libP15.filter((r) =>
        !q || `${r.sample_id} ${r.residues} ${r.cliff_family} ${r.cohort_role}`.toLowerCase().includes(q)
      );
      body.innerHTML = filtered.map((r) => {
        const v = r.verdict || {};
        const fl = v.final_light || "amber";
        const chipCls = fl === "green" ? "chip-green" : fl === "red" ? "chip-red" : "chip-amber";
        const chipTxt = fl === "green" ? (zh ? "🟢 绿灯" : "🟢 Green")
          : fl === "red" ? (zh ? "🔴 红灯" : "🔴 Red")
          : (zh ? "🟡 灰区" : "🟡 Amber");
        const activeRow = s3d.currentCliffTag === r.cliff_tag ? " is-active-row" : "";
        const waterBadge = r.has_water_cache
          ? `<span class="water-cache-badge" title="${zh ? "内置完整显式水模型与 24 ps 动态轨迹" : "Built-in explicit-water MD trajectory"}">💧${zh ? "水轨" : "MD"}</span>`
          : "";
        const m30dgs = r.md30?.md30_dG_plus_strain_mean_kcal;
        return `<tr class="clickable-row${activeRow}" data-cliff="${esc(r.cliff_tag)}">
          <td class="mono"><strong>${esc(r.sample_id)}</strong>${waterBadge}</td>
          <td class="mono">${esc(r.residues)}</td>
          <td>${esc(r.cliff_family)}</td>
          <td>${r.casr_y === 1 ? '<span class="status-chip chip-green">+</span>' : '<span class="status-chip chip-red">− (2D-FP)</span>'}</td>
          <td class="mono">${r.anc_cb_cos.toFixed(3)}</td>
          <td class="mono">${r.anc_strain_kcal.toFixed(1)}</td>
          <td class="mono">${r.md_pocket_rmsd_A.toFixed(2)}</td>
          <td class="mono">${r.comp3 != null ? `${r.comp3 >= 0 ? "+" : ""}${Number(r.comp3).toFixed(2)}` : "—"}</td>
          <td class="mono">${Number(r.md_pocket_waters_35A ?? 0).toFixed(1)}</td>
          <td class="mono">${m30dgs != null ? Number(m30dgs).toFixed(1) : r.dG_MMGBSA_plus_strain.toFixed(1)}</td>
          <td><span class="status-chip ${chipCls}">${esc(chipTxt)}</span></td>
        </tr>`;
      }).join("");

      body.querySelectorAll("tr[data-cliff]").forEach((tr) => {
        tr.addEventListener("click", () => loadPrecomputedCliff(tr.getAttribute("data-cliff")));
      });
    } else {
      head.innerHTML = `<tr>
        <th>${zh ? "编号" : "Sample"}</th>
        <th>${zh ? "序列" : "Peptide"}</th>
        <th>${zh ? "化学系列" : "Series"}</th>
        <th>${zh ? "实测" : "Assay"}</th>
        <th>5K5S VFT Vina</th>
        <th>7M3G VFT Vina</th>
        <th>7TM H43 Vina</th>
        <th>VFT−7TM ΔΔG</th>
        <th>Top-1 ntRMSD (Å)</th>
      </tr>`;
      const filtered = s3d.libP1.filter((r) =>
        !q || `${r.sample_id} ${r.residues} ${r.series}`.toLowerCase().includes(q)
      );
      body.innerHTML = filtered.map((r) => `<tr>
        <td class="mono"><strong>${esc(r.sample_id)}</strong></td>
        <td class="mono">${esc(r.residues)}</td>
        <td>${esc(r.series)}</td>
        <td>${r.casr_y === 1 ? '<span class="status-chip chip-green">+</span>' : '<span class="status-chip chip-red">−</span>'}</td>
        <td class="mono">${r.vft_5k5s_vina.toFixed(2)}</td>
        <td class="mono">${r.vft_7m3g_vina.toFixed(2)}</td>
        <td class="mono">${r.tm7_h43_vina.toFixed(2)}</td>
        <td class="mono">${r.vft_minus_7tm.toFixed(2)}</td>
        <td class="mono">${r.top1_nt_rmsd.toFixed(2)}</td>
      </tr>`).join("");
    }
  }

  function downloadCurrentStructure(fmt) {
    if (s3d.batchId && s3d.batchActiveIdx !== null && !s3d.currentJobId && !s3d.currentCliffTag) {
      window.location.href = `/api/3d/batch/jobs/${encodeURIComponent(s3d.batchId)}/item/${s3d.batchActiveIdx}/download?fmt=${fmt}`;
      return;
    }
    if (s3d.currentJobId) {
      window.location.href = `/api/3d/jobs/${encodeURIComponent(s3d.currentJobId)}/download?fmt=${fmt}`;
      return;
    }
    if (s3d.currentCliffTag) {
      window.location.href = `/api/3d/library/cliff/${encodeURIComponent(s3d.currentCliffTag)}/download?fmt=${fmt}`;
      return;
    }
    const res = s3d.currentResult;
    if (!res) return;
    const text = fmt === "sdf" ? res.ligand_sdf : res.complex_pdb;
    if (!text) return;
    const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `KokumiLei_5K5S.${fmt}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  // ==================== STREAMING 3D BATCH FUNNEL (STAGE A -> OPTIONAL TOP-K STAGE B) ====================

  const SAMPLE_BATCH_3D_TEXT = [
    "γ-EVG",
    "γ-EVC",
    "γ-EAG",
    "γ-EVW",
    "γ-EVY",
    "g-E-dV-G",
    "a-EV",
    "γ-EVL",
  ].join("\n");

  function fmtEta(sec) {
    const s = Math.max(0, Math.round(Number(sec || 0)));
    if (s < 60) return `${s}s`;
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return `${m}m ${rem}s`;
  }

  function setBatchFile(file) {
    s3d.batchFile = file || null;
    const row = $("s3dBatchFileRow");
    const nameEl = $("s3dBatchFileName");
    if (!row || !nameEl) return;
    if (s3d.batchFile) {
      nameEl.textContent = s3d.batchFile.name;
      row.classList.remove("hidden");
    } else {
      nameEl.textContent = "";
      row.classList.add("hidden");
      if ($("s3dBatchFileInput")) $("s3dBatchFileInput").value = "";
    }
  }

  function updateBatchStageBButton() {
    const btn = $("btn3dBatchRunStageB");
    if (!btn) return;
    const zh = isZh();
    const bd = s3d.batchData;
    const gpuReady = Boolean(s3d.caps?.stage_b_gpu_md);
    const aRunning = bd?.status === "running";
    const bRunning = bd?.stage_b_queue?.status === "running";

    // Keep only eligible checked indices (done_a & anchor_found & no explicit water yet)
    const eligible = [];
    if (bd && Array.isArray(bd.items)) {
      s3d.batchSelectedSet.forEach((idx) => {
        const it = bd.items[idx];
        if (it && it.status === "done_a" && it.anchor_found && !it.has_explicit_water) {
          eligible.push(idx);
        }
      });
    }
    const nSel = eligible.length;
    btn.textContent = zh ? `💧 Stage B 显式水 MD (${nSel})` : `💧 Stage B MD (${nSel})`;
    btn.disabled = nSel === 0 || aRunning || bRunning || !gpuReady;
    if (!gpuReady) {
      btn.title = zh ? "当前为无 GPU 环境，无法实时运行 Stage B 显式水 MD" : "Local GPU required for live Stage B MD";
    } else {
      btn.title = zh ? "对勾选项排队运行 Stage B GPU 显式水 MD（约 75s/肽）" : "Queue checked Stage A leads for GPU explicit-water MD (~75s/peptide)";
    }
  }

  async function submit3DBatchJob(structuredItemsOverride = null) {
    stopPlayback();
    clearInterval(s3d.batchPollTimer);
    $("s3dErrorBox").classList.add("hidden");

    const text = ($("s3dBatchText")?.value || "").trim();
    const nConfs = parseInt(document.querySelector('input[name="s3dBatchConfs"]:checked')?.value || "48", 10);
    const useVina = Boolean($("s3dBatchUseVina")?.checked && s3d.caps?.vina_local);
    const preferCache = Boolean($("s3dBatchPreferCache")?.checked ?? true);

    if (!structuredItemsOverride && !text && !s3d.batchFile) {
      $("s3dErrorBox").textContent = isZh()
        ? "请先在批量文本框粘贴肽序列/SMILES，或上传 .csv/.xlsx/.txt/.fasta 文件。"
        : "Please paste sequences/SMILES or upload a batch file first.";
      $("s3dErrorBox").classList.remove("hidden");
      return;
    }

    const btn = $("btnRun3d");
    btn.disabled = true;

    try {
      let resp;
      if (s3d.batchFile && !structuredItemsOverride) {
        const fd = new FormData();
        fd.append("file", s3d.batchFile);
        fd.append("text", text);
        fd.append("n_confs", String(nConfs));
        fd.append("use_vina", useVina ? "true" : "false");
        fd.append("prefer_precomputed", preferCache ? "true" : "false");
        resp = await fetch("/api/3d/batch/upload", { method: "POST", body: fd });
      } else {
        const body = structuredItemsOverride
          ? { items: structuredItemsOverride, n_confs: nConfs, use_vina: useVina, prefer_precomputed: preferCache }
          : { text, n_confs: nConfs, use_vina: useVina, prefer_precomputed: preferCache };
        resp = await fetch("/api/3d/batch/jobs", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
      }

      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || "Failed to start 3D batch job.");
      }

      s3d.batchId = data.batch_id;
      s3d.batchFilter = "ALL";
      s3d.batchSelectedSet = new Set();
      s3d.batchActiveIdx = null;
      s3d.batchAutoLoadedFirst = false;

      $("s3dBatchCard").classList.remove("hidden");
      await pollBatchOnce(data.batch_id);
      s3d.batchPollTimer = setInterval(() => pollBatchOnce(data.batch_id), 650);
    } catch (err) {
      btn.disabled = false;
      $("s3dErrorBox").textContent = String(err.message || err);
      $("s3dErrorBox").classList.remove("hidden");
    }
  }

  async function pollBatchOnce(batchId) {
    try {
      const resp = await fetch(`/api/3d/batch/jobs/${encodeURIComponent(batchId)}`);
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Batch polling failed.");

      const prevItems = s3d.batchData?.items || [];
      s3d.batchData = data;
      renderBatchCard();

      // Auto-load the first completed item into the 3D viewer once so users see live visual feedback immediately
      if (!s3d.batchAutoLoadedFirst) {
        const firstDone = (data.items || []).find((it) => it.status === "done_a" || it.status === "done_b");
        if (firstDone) {
          s3d.batchAutoLoadedFirst = true;
          loadBatchItemDetail(firstDone.index);
        }
      } else if (s3d.batchActiveIdx !== null) {
        // If the currently inspected row just upgraded from Stage A -> Stage B explicit-water MD, auto-refresh viewer!
        const prevRow = prevItems[s3d.batchActiveIdx];
        const curRow = data.items?.[s3d.batchActiveIdx];
        if (prevRow && curRow && prevRow.status !== "done_b" && curRow.status === "done_b") {
          loadBatchItemDetail(s3d.batchActiveIdx);
        }
      }

      const aRunning = data.status === "running";
      const bRunning = data.stage_b_queue?.status === "running";
      if (!aRunning && !bRunning) {
        clearInterval(s3d.batchPollTimer);
        s3d.batchPollTimer = null;
        $("btnRun3d").disabled = false;
      }
    } catch (err) {
      clearInterval(s3d.batchPollTimer);
      s3d.batchPollTimer = null;
      $("btnRun3d").disabled = false;
      $("s3dErrorBox").textContent = String(err.message || err);
      $("s3dErrorBox").classList.remove("hidden");
    }
  }

  async function loadBatchItemDetail(idx) {
    if (!s3d.batchId) return;
    try {
      const resp = await fetch(`/api/3d/batch/jobs/${encodeURIComponent(s3d.batchId)}/item/${idx}`);
      if (!resp.ok) return;
      const data = await resp.json();
      stopPlayback();
      s3d.currentJobId = null;
      s3d.currentCliffTag = null;
      s3d.batchActiveIdx = idx;
      s3d.currentResult = data.result;
      render3DResult(data.result);
      renderBatchCard();
    } catch (err) {
      console.error("Failed to load 3D batch item:", err);
    }
  }

  async function cancelActiveBatch() {
    if (!s3d.batchId) return;
    try {
      await fetch(`/api/3d/batch/jobs/${encodeURIComponent(s3d.batchId)}/cancel`, { method: "POST" });
      await pollBatchOnce(s3d.batchId);
    } catch (err) {
      console.error("Cancel batch error:", err);
    }
  }

  async function submitBatchStageBFunnel() {
    if (!s3d.batchId || !s3d.batchData) return;
    const indices = [];
    s3d.batchSelectedSet.forEach((idx) => {
      const it = s3d.batchData.items[idx];
      if (it && it.status === "done_a" && it.anchor_found && !it.has_explicit_water) {
        indices.push(idx);
      }
    });
    if (!indices.length) return;
    $("s3dErrorBox").classList.add("hidden");
    try {
      const resp = await fetch(`/api/3d/batch/jobs/${encodeURIComponent(s3d.batchId)}/stage-b`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ item_indices: indices }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Failed to queue Stage B MD.");
      s3d.batchSelectedSet.clear();
      clearInterval(s3d.batchPollTimer);
      await pollBatchOnce(s3d.batchId);
      s3d.batchPollTimer = setInterval(() => pollBatchOnce(s3d.batchId), 1100);
    } catch (err) {
      $("s3dErrorBox").textContent = String(err.message || err);
      $("s3dErrorBox").classList.remove("hidden");
    }
  }

  function renderBatchCard() {
    const bd = s3d.batchData;
    const card = $("s3dBatchCard");
    if (!bd || !card) return;
    const zh = isZh();
    card.classList.remove("hidden");

    const aRunning = bd.status === "running";
    const sbq = bd.stage_b_queue || {};
    const bRunning = sbq.status === "running";

    // Header badges & summary
    const dedupStr = bd.n_duplicates_removed > 0 ? (zh ? ` · 去重 ${bd.n_duplicates_removed}` : ` · dedup ${bd.n_duplicates_removed}`) : "";
    const cacheStr = bd.n_cached > 0 ? (zh ? ` · 缓存秒载 ${bd.n_cached}` : ` · cached ${bd.n_cached}`) : "";
    $("s3dBatchMetaBadge").textContent = `${bd.n_done}/${bd.n_total}${cacheStr}${dedupStr}`;
    $("s3dBatchSubStatus").textContent = zh
      ? `点击已完成行立即在下方查看 3D 复合物与三层裁决；勾选通过 Stage A (comp2) 的候选后可排队跑 24 ps Stage B (comp3)。`
      : `Click any finished row to inspect its 3D complex & 3-tier verdict; check Stage A (comp2) leads to queue 24 ps Stage B (comp3).`;

    $("btn3dBatchStop").classList.toggle("hidden", !aRunning && !bRunning);
    updateBatchStageBButton();

    // Live Progress Strip (Stage A or Stage B queue)
    const progWrap = $("s3dBatchProgBarWrap");
    if (aRunning) {
      progWrap.classList.remove("hidden");
      const pct = Math.round((bd.n_done / Math.max(1, bd.n_total)) * 100);
      $("s3dBatchProgLabel").textContent = zh
        ? `Stage A 批量初筛 (${bd.n_confs} 构象${bd.use_vina ? " + Vina" : ""}) · 正在计算：${bd.current_label || "..."}`
        : `Stage A Batch (${bd.n_confs} confs${bd.use_vina ? " + Vina" : ""}) · Computing: ${bd.current_label || "..."}`;
      $("s3dBatchProgEta").textContent = `${pct}% · ${zh ? "预计剩余" : "ETA"} ~${fmtEta(bd.eta_s)}`;
      $("s3dBatchProgFill").style.width = `${pct}%`;
    } else if (bRunning) {
      progWrap.classList.remove("hidden");
      const overallPct = Math.round(((sbq.n_done + (sbq.item_pct || 0) / 100) / Math.max(1, sbq.n_total)) * 100);
      $("s3dBatchProgLabel").textContent = sbq.item_message || (zh ? `Stage B GPU 显式水 MD 队列 (${sbq.n_done}/${sbq.n_total})` : `Stage B GPU MD Queue (${sbq.n_done}/${sbq.n_total})`);
      $("s3dBatchProgEta").textContent = `${sbq.n_done}/${sbq.n_total} · ${zh ? "剩余" : "ETA"} ~${fmtEta(sbq.eta_s)}`;
      $("s3dBatchProgFill").style.width = `${Math.min(100, overallPct)}%`;
    } else {
      progWrap.classList.add("hidden");
    }

    // Parse error strip
    const errBox = $("s3dBatchParseErr");
    if (bd.parse_errors && bd.parse_errors.length) {
      errBox.classList.remove("hidden");
      errBox.innerHTML = (zh ? `跳过 ${bd.parse_errors.length} 条解析失败输入：` : `Skipped ${bd.parse_errors.length} invalid rows: `)
        + bd.parse_errors.slice(0, 5).map((e) => `Row ${e.row} (${esc(e.input_raw)}): ${esc(e.error)}`).join(" | ");
    } else {
      errBox.classList.add("hidden");
    }

    // Filter pills
    const items = bd.items || [];
    const cntBy = (vc) => items.filter((it) => it.verdict_code === vc).length;
    const filterDefs = [
      ["ALL", `${zh ? "全部" : "All"} (${items.length})`],
      ["pass_all_4", `${zh ? "🟢 绿灯通过" : "🟢 Green"} (${cntBy("pass_all_4")})`],
      ["pass_stage_a", `${zh ? "Stage A 绿" : "Stage A Green"} (${cntBy("pass_stage_a")})`],
      ["borderline_stress", `${zh ? "🟡 灰区复核" : "🟡 Amber"} (${cntBy("borderline_stress")})`],
      ["cliff_alert", `${zh ? "🔴 红灯淘汰" : "🔴 Red"} (${cntBy("cliff_alert")})`],
      ["anchor_blocked", `${zh ? "⚠ N-端受阻" : "⚠ Blocked"} (${cntBy("anchor_blocked")})`],
    ];
    const fBar = $("s3dBatchFilters");
    fBar.innerHTML = filterDefs.map(([k, lbl]) =>
      `<button type="button" class="filter-pill${s3d.batchFilter === k ? " active" : ""}" data-bflt="${k}">${esc(lbl)}</button>`
    ).join("");
    fBar.querySelectorAll("button[data-bflt]").forEach((b) => {
      b.addEventListener("click", () => {
        s3d.batchFilter = b.getAttribute("data-bflt");
        renderBatchCard();
      });
    });

    // Table header & rows
    $("s3dBatchHead").innerHTML = `<tr>
      <th style="width:28px;"></th>
      <th>${zh ? "编号" : "ID"}</th>
      <th>${zh ? "肽 / 分子" : "Peptide"}</th>
      <th>${zh ? "状态 / 来源" : "Status"}</th>
      <th>Cβ cos</th>
      <th>${zh ? "应变" : "Strain"}</th>
      <th>L2 comp2/3</th>
      <th>${zh ? "24ps 口袋" : "24ps Pkt"}</th>
      <th>${zh ? "30ns ΔG+Str" : "30ns ΔG+S"}</th>
      <th>${zh ? "三层裁决" : "3-Tier Verdict"}</th>
    </tr>`;

    const verdictChip = (it) => {
      const vc = it.verdict_code;
      if (!vc) return `<span class="muted-text">—</span>`;
      if (vc === "pass_all_4") return `<span class="status-chip chip-green">${zh ? "🟢 绿灯通过" : "🟢 Green"}</span>`;
      if (vc === "pass_stage_a") return `<span class="status-chip chip-blue">${zh ? "Stage A 绿" : "Stage A"}</span>`;
      if (vc === "cliff_alert") return `<span class="status-chip chip-red">${zh ? "🔴 红灯淘汰" : "🔴 Alert"}</span>`;
      if (vc === "anchor_blocked") return `<span class="status-chip chip-red">${zh ? "N-端受阻" : "Blocked"}</span>`;
      if (vc === "non_gamma_caution") return `<span class="status-chip chip-amber">${zh ? "非γ提示" : "Non-γ"}</span>`;
      return `<span class="status-chip chip-amber">${zh ? "🟡 灰区复核" : "🟡 Amber"}</span>`;
    };

    const statusBadge = (it) => {
      const st = it.status;
      if (st === "queued") return `<span class="status-chip chip-queued">${zh ? "排队中" : "Queued"}</span>`;
      if (st === "running_a") return `<span class="status-chip chip-running">⟳ Stage A...</span>`;
      if (st === "queued_b") return `<span class="status-chip chip-queued">💧 ${zh ? "待跑 MD" : "Queued MD"}</span>`;
      if (st === "running_b") return `<span class="status-chip chip-running">💧 ${zh ? "GPU MD 中..." : "Running MD..."}</span>`;
      if (st === "cancelled") return `<span class="status-chip chip-queued">${zh ? "已停止" : "Stopped"}</span>`;
      if (st === "error") return `<span class="status-chip chip-red">${zh ? "失败" : "Error"}</span>`;
      if (st === "done_b") {
        const tag = it.source === "precomputed_p15_library" ? (zh ? "P1.5 缓存" : "P1.5 Cache") : "GPU MD";
        return `<span class="water-cache-badge" style="margin-left:0;">💧 ${tag}</span>`;
      }
      return `<span class="muted-text mono" style="font-size:10.5px;">Stage A (${it.elapsed_s ?? 0}s)</span>`;
    };

    const filtered = items.filter((it) => s3d.batchFilter === "ALL" || it.verdict_code === s3d.batchFilter);
    const body = $("s3dBatchBody");
    body.innerHTML = filtered.map((it) => {
      const done = it.status === "done_a" || it.status === "done_b";
      const canSelectB = it.status === "done_a" && it.anchor_found && !it.has_explicit_water;
      const checked = s3d.batchSelectedSet.has(it.index) ? " checked" : "";
      const activeCls = s3d.batchActiveIdx === it.index ? " is-active-row" : "";
      const rowCls = done ? `clickable-row${activeCls}` : "";
      return `<tr class="${rowCls}" data-bidx="${it.index}">
        <td>${canSelectB ? `<input type="checkbox" class="batch3d-chk" data-bchk="${it.index}"${checked} />` : (it.has_explicit_water ? `<span title="Explicit-water MD ready">💧</span>` : "")}</td>
        <td class="mono">${esc(it.query_id)}</td>
        <td class="mono"><strong>${esc(it.label)}</strong></td>
        <td>${statusBadge(it)}</td>
        <td class="mono">${it.anc_cb_cos != null ? Number(it.anc_cb_cos).toFixed(3) : "—"}</td>
        <td class="mono">${it.anc_strain_kcal != null ? Number(it.anc_strain_kcal).toFixed(1) : "—"}</td>
        <td class="mono">${it.comp3 != null ? `c3:${it.comp3 >= 0 ? "+" : ""}${Number(it.comp3).toFixed(2)}` : (it.comp2 != null ? `c2:${it.comp2 >= 0 ? "+" : ""}${Number(it.comp2).toFixed(2)}` : "—")}</td>
        <td class="mono">${it.md_pocket_rmsd_A != null ? Number(it.md_pocket_rmsd_A).toFixed(2) : "—"}</td>
        <td class="mono">${it.md30_dG_plus_strain != null ? Number(it.md30_dG_plus_strain).toFixed(1) : "—"}</td>
        <td>${verdictChip(it)}</td>
      </tr>`;
    }).join("");

    body.querySelectorAll("input[data-bchk]").forEach((chk) => {
      chk.addEventListener("click", (e) => e.stopPropagation());
      chk.addEventListener("change", (e) => {
        const idx = parseInt(chk.getAttribute("data-bchk"), 10);
        if (e.target.checked) s3d.batchSelectedSet.add(idx);
        else s3d.batchSelectedSet.delete(idx);
        updateBatchStageBButton();
      });
    });

    body.querySelectorAll("tr.clickable-row[data-bidx]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const idx = parseInt(tr.getAttribute("data-bidx"), 10);
        if (!Number.isNaN(idx)) loadBatchItemDetail(idx);
      });
    });
  }

  // ==================== EVENT WIRING ====================

  function wire3DEvents() {
    $("s3dModeSeqBtn").addEventListener("click", () => switchS3dInputMode("sequence"));
    $("s3dModeSmiBtn").addEventListener("click", () => switchS3dInputMode("smiles"));
    $("s3dModeBatchBtn")?.addEventListener("click", () => switchS3dInputMode("batch"));
    document.querySelectorAll('input[name="s3dStage"]').forEach((r) => r.addEventListener("change", updateStageRadioVisuals));
    document.querySelectorAll('input[name="s3dBatchConfs"]').forEach((r) => r.addEventListener("change", updateBatchSpeedVisuals));

    // Batch text input & file upload controls
    $("s3dBatchText")?.addEventListener("input", updateBatchLineCounter);
    $("btn3dBatchExample")?.addEventListener("click", () => {
      $("s3dBatchText").value = SAMPLE_BATCH_3D_TEXT;
      updateBatchLineCounter();
    });
    $("btn3dBatchClear")?.addEventListener("click", () => {
      $("s3dBatchText").value = "";
      setBatchFile(null);
      updateBatchLineCounter();
    });
    const dz = $("s3dBatchDropZone");
    const fi = $("s3dBatchFileInput");
    if (dz && fi) {
      dz.addEventListener("click", (e) => {
        if (e.target.id !== "btn3dBatchClearFile") fi.click();
      });
      fi.addEventListener("change", () => {
        if (fi.files && fi.files[0]) setBatchFile(fi.files[0]);
      });
      dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
      dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
      dz.addEventListener("drop", (e) => {
        e.preventDefault();
        dz.classList.remove("dragover");
        if (e.dataTransfer?.files?.[0]) setBatchFile(e.dataTransfer.files[0]);
      });
    }
    $("btn3dBatchClearFile")?.addEventListener("click", (e) => {
      e.stopPropagation();
      setBatchFile(null);
    });

    // Batch funnel action bar buttons
    $("btn3dBatchStop")?.addEventListener("click", cancelActiveBatch);
    $("btn3dBatchSelectPass")?.addEventListener("click", () => {
      const items = s3d.batchData?.items || [];
      items.forEach((it) => {
        if (it.status === "done_a" && it.anchor_found && !it.has_explicit_water &&
            (it.verdict_code === "pass_stage_a" || it.verdict_code === "borderline_stress")) {
          s3d.batchSelectedSet.add(it.index);
        }
      });
      renderBatchCard();
    });
    $("btn3dBatchClearSel")?.addEventListener("click", () => {
      s3d.batchSelectedSet.clear();
      renderBatchCard();
    });
    $("btn3dBatchRunStageB")?.addEventListener("click", submitBatchStageBFunnel);
    $("btn3dBatchExportXlsx")?.addEventListener("click", () => {
      if (s3d.batchId) window.location.href = `/api/3d/batch/jobs/${encodeURIComponent(s3d.batchId)}/export?fmt=xlsx`;
    });
    $("btn3dBatchExportCsv")?.addEventListener("click", () => {
      if (s3d.batchId) window.location.href = `/api/3d/batch/jobs/${encodeURIComponent(s3d.batchId)}/export?fmt=csv`;
    });
    $("btn3dBatchClose")?.addEventListener("click", () => {
      $("s3dBatchCard")?.classList.add("hidden");
    });

    document.querySelectorAll(".s3d-preset").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tag = btn.getAttribute("data-cliff");
        if ($("s3dPreferCache").checked && tag) {
          loadPrecomputedCliff(tag);
        } else {
          switchS3dInputMode("sequence");
          $("s3dSeqInput").value = btn.getAttribute("data-seq");
          submit3DJob();
        }
      });
    });

    $("btnRun3d").addEventListener("click", () => {
      if (s3d.inputMode === "batch") submit3DBatchJob();
      else submit3DJob();
    });

    // Water mode segmented switcher
    document.querySelectorAll("#s3dWaterModeGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextMode = btn.getAttribute("data-wmode");
        if (!nextMode || nextMode === s3d.waterMode) return;
        s3d.waterMode = nextMode;
        updateToolbarStates();
        if (s3d.currentResult) {
          updateExplicitWaterPanels(s3d.currentResult);
          render3DMolComplex(s3d.currentResult, { resetCamera: true });
        }
      });
    });

    // Analytics panel chart tab switcher
    $("tabChartWater").addEventListener("click", () => {
      s3d.chartTab = "water";
      $("tabChartWater").classList.add("active");
      $("tabChartEnergy").classList.remove("active");
      if (s3d.currentResult) renderMdCharts(s3d.currentResult);
    });
    $("tabChartEnergy").addEventListener("click", () => {
      s3d.chartTab = "energy";
      $("tabChartEnergy").classList.add("active");
      $("tabChartWater").classList.remove("active");
      if (s3d.currentResult) renderMdCharts(s3d.currentResult);
    });

    // Chart SVG / 3x PNG export buttons
    $("btnExportTopSvg").addEventListener("click", () => exportChart("top", "svg"));
    $("btnExportTopPng").addEventListener("click", () => exportChart("top", "png"));
    $("btnExportBotSvg").addEventListener("click", () => exportChart("bot", "svg"));
    $("btnExportBotPng").addEventListener("click", () => exportChart("bot", "png"));

    $("btn3dToggleHbonds").addEventListener("click", () => {
      s3d.showHbonds = !s3d.showHbonds;
      updateToolbarStates();
      if (s3d.currentResult) {
        updateViewerLegend(hasExplicitWater(s3d.currentResult));
        render3DMolComplex(s3d.currentResult, { resetCamera: false });
      }
    });

    $("btn3dResetView").addEventListener("click", () => {
      if (s3d.currentResult) render3DMolComplex(s3d.currentResult, { resetCamera: true });
    });
    $("btn3dToggleSurf").addEventListener("click", () => {
      s3d.showSurface = !s3d.showSurface;
      updateToolbarStates();
      if (s3d.currentResult) render3DMolComplex(s3d.currentResult, { resetCamera: false });
    });
    $("btn3dToggleTrp").addEventListener("click", () => {
      s3d.showTrpRef = !s3d.showTrpRef;
      updateToolbarStates();
      if (s3d.currentResult) render3DMolComplex(s3d.currentResult, { resetCamera: false });
    });
    $("btn3dToggleLabels").addEventListener("click", () => {
      s3d.showLabels = !s3d.showLabels;
      updateToolbarStates();
      if (s3d.currentResult) render3DMolComplex(s3d.currentResult, { resetCamera: false });
    });
    $("btn3dDlPdb").addEventListener("click", () => downloadCurrentStructure("pdb"));
    $("btn3dDlSdf").addEventListener("click", () => downloadCurrentStructure("sdf"));

    // Trajectory playback controls
    $("btn3dPlay").addEventListener("click", togglePlayback);
    $("btn3dPrevFrame").addEventListener("click", () => {
      stopPlayback();
      jumpToFrame(s3d.frameIdx - 1);
    });
    $("btn3dNextFrame").addEventListener("click", () => {
      stopPlayback();
      jumpToFrame(s3d.frameIdx + 1);
    });
    $("btn3dSpeed").addEventListener("click", () => {
      s3d.playSpeed = s3d.playSpeed === 1 ? 2 : 1;
      $("btn3dSpeed").textContent = `${s3d.playSpeed}×`;
      if (s3d.isPlaying) {
        stopPlayback();
        togglePlayback();
      }
    });
    $("s3dFrameSlider").addEventListener("input", (e) => {
      stopPlayback();
      const idx = parseInt(e.target.value, 10);
      if (!Number.isNaN(idx)) jumpToFrame(idx);
    });

    // One-click upgrade to Stage B GPU explicit-water MD
    $("btn3dUpgradeMd").addEventListener("click", () => {
      const res = s3d.currentResult;
      if (!res || !s3d.caps?.stage_b_gpu_md) return;
      const radioB = $("s3dRadioB");
      if (radioB && !radioB.disabled) {
        radioB.checked = true;
        updateStageRadioVisuals();
      }
      if (res.smiles) {
        submit3DJob({
          mode: "smiles",
          smiles: res.smiles,
          label: res.label || res.sample_id || "Query",
          stage: "stage_b_md",
          use_vina: Boolean($("s3dUseVina")?.checked && s3d.caps?.vina_local),
          prefer_precomputed: false,
        });
      } else {
        submit3DJob();
      }
    });

    const setLibTab = (tabKey) => {
      s3d.libTab = tabKey;
      $("tabLibMd30")?.classList.toggle("active", tabKey === "md30");
      $("tabLibP15")?.classList.toggle("active", tabKey === "p15");
      $("tabLibP1")?.classList.toggle("active", tabKey === "p1");
      renderLibraryTable();
    };
    $("tabLibMd30")?.addEventListener("click", () => setLibTab("md30"));
    $("tabLibP15")?.addEventListener("click", () => setLibTab("p15"));
    $("tabLibP1")?.addEventListener("click", () => setLibTab("p1"));
    $("s3dLibSearch").addEventListener("input", renderLibraryTable);

    // Risk Profile & Strict-SAR Switcher (live re-evaluation via backend Single Source of Truth)
    const applyProfileChange = async () => {
      await load3DLibrary();
      if (s3d.currentCliffTag) {
        await loadPrecomputedCliff(s3d.currentCliffTag);
      }
    };
    document.querySelectorAll("#s3dProfileGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const nextProf = btn.getAttribute("data-prof");
        if (!nextProf || nextProf === s3d.profile) return;
        s3d.profile = nextProf;
        document.querySelectorAll("#s3dProfileGroup .seg-btn").forEach((b) =>
          b.classList.toggle("active", b.getAttribute("data-prof") === s3d.profile)
        );
        const sel = $("evMdProfile");
        if (sel) sel.value = s3d.profile;
        await applyProfileChange();
      });
    });
    $("s3dStrictSarToggle")?.addEventListener("change", async (e) => {
      s3d.strictSar = Boolean(e.target.checked);
      await applyProfileChange();
    });

    // Online 30 ns x 3 MD Evaluator Drawer (POST /api/3d/evaluate-md30)
    const fillEvalForm = (d) => {
      if ($("evMdSid")) $("evMdSid").value = d.sid;
      if ($("evMdLen")) $("evMdLen").value = d.len;
      if ($("evMdCb")) $("evMdCb").value = d.cb;
      if ($("evMdStrain")) $("evMdStrain").value = d.strain;
      if ($("evMdPkt24")) $("evMdPkt24").value = d.pkt24 ?? "";
      if ($("evMdOcc")) $("evMdOcc").value = d.occ;
      if ($("evMdNt")) $("evMdNt").value = d.nt;
      if ($("evMdPkt30")) $("evMdPkt30").value = d.pkt30;
      if ($("evMdDgs")) $("evMdDgs").value = d.dgs;
      if ($("evMdLobe")) $("evMdLobe").value = d.lobe;
      if ($("evMdDriftDg")) $("evMdDriftDg").value = d.driftDg;
      if ($("evMdDriftPkt")) $("evMdDriftPkt").value = d.driftPkt;
    };
    const runOnlineMd30Eval = async () => {
      const outBox = $("s3dMd30EvalOut");
      if (!outBox) return;
      const num = (id) => {
        const raw = ($(id)?.value ?? "").trim();
        return raw === "" ? null : Number(raw);
      };
      const payload = {
        sample_id: ($("evMdSid")?.value || "Query").trim(),
        residue_len: num("evMdLen") || 3,
        anc_cb_cos: num("evMdCb"),
        anc_strain_kcal: num("evMdStrain"),
        md_pocket_rmsd_24ps_A: num("evMdPkt24"),
        md30: {
          n_reps: 3,
          md30_dual_anchor_occ_mean: num("evMdOcc"),
          md30_nt_rmsd_mean_A: num("evMdNt"),
          md30_pocket_rmsd_mean_A: num("evMdPkt30"),
          md30_dG_plus_strain_mean_kcal: num("evMdDgs"),
          md30_lobe_open_mean_dA: num("evMdLobe"),
          md30_half_drift_dG_kcal: num("evMdDriftDg"),
          md30_half_drift_pkt_A: num("evMdDriftPkt"),
        },
        profile: $("evMdProfile")?.value || "balanced",
        ref_peptide: $("evMdRef")?.value || "auto",
        strict_sar_parent: Boolean($("evMdStrictSar")?.checked),
      };
      try {
        const resp = await fetch("/api/3d/evaluate-md30", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await resp.json();
        if (!resp.ok || !data.ok) throw new Error(data.detail || "Evaluation failed");
        const v = data.verdict;
        const l3 = v.three_tier?.layer3_md30 || {};
        const pd = data.pair_delta || {};
        const dp = pd.delta_parent || {};
        const zh = isZh();
        const fl = v.final_light || "amber";
        const flTxt = fl === "green" ? (zh ? "🟢 绿灯优先推荐" : "🟢 GREEN PRIORITY")
          : fl === "red" ? (zh ? "🔴 红灯物理淘汰" : "🔴 RED REJECT")
          : (zh ? "🟡 黄灯灰区复核" : "🟡 AMBER REVIEW");
        const tags = [];
        if (v.rescued_by_md30) tags.push(zh ? "30ns 救援翻案" : "Rescued by 30ns");
        if (v.caught_by_md30) tags.push(zh ? "30ns 精准截获" : "Caught by 30ns");
        if (l3.qc?.qc_downgraded_green) tags.push(zh ? "收敛 QC 阻止判绿" : "QC Drift Downgrade");
        if (v.three_tier?.sar_escalated) tags.push(zh ? "SAR 严判升级" : "SAR Escalated");
        const reasons = [...(l3.red_reasons || []), ...(l3.amber_reasons || []), ...(l3.qc?.qc_flags || [])];
        outBox.className = `md30-eval-out is-${fl}`;
        outBox.innerHTML = `
          <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;">
            <div>
              <strong>${esc(payload.sample_id)}</strong>
              <span class="status-chip ${fl === "green" ? "chip-green" : fl === "red" ? "chip-red" : "chip-amber"}" style="margin-left:6px;">${esc(flTxt)}</span>
              ${tags.map((t) => `<span class="meta-pill mono" style="margin-left:4px;">${esc(t)}</span>`).join("")}
            </div>
            <div class="mono" style="font-size:11.5px;">
              comp2=${v.comp2 != null ? (v.comp2 >= 0 ? "+" : "") + v.comp2.toFixed(2) : "—"} ·
              comp3=${v.comp3 != null ? (v.comp3 >= 0 ? "+" : "") + v.comp3.toFixed(2) : "—"} ·
              comp30=${v.comp30_full != null ? (v.comp30_full >= 0 ? "+" : "") + v.comp30_full.toFixed(2) : "—"} ·
              QC=${v.qc_pass ? "PASS" : "WARN"} ·
              SAR(${esc(pd.ref_name || "none")})=${esc(pd.sar_cliff_level || "—")}
              ${dp.d_dG_plus_strain_kcal != null ? ` (ΔdG+S=${dp.d_dG_plus_strain_kcal >= 0 ? "+" : ""}${dp.d_dG_plus_strain_kcal})` : ""}
            </div>
          </div>
          <div class="muted-text mt-6" style="font-size:12px;">${esc(zh ? v.recommendation_zh : v.recommendation_en)}</div>
          ${reasons.length ? `<div class="mono mt-6" style="font-size:11px;color:#b45309;">${esc(reasons.join(" | "))}</div>` : ""}
        `;
        outBox.classList.remove("hidden");
      } catch (err) {
        outBox.className = "md30-eval-out is-red";
        outBox.textContent = String(err);
        outBox.classList.remove("hidden");
      }
    };
    $("btnRunMd30Eval")?.addEventListener("click", runOnlineMd30Eval);
    $("btnEvalDemoRescue")?.addEventListener("click", () => {
      fillEvalForm({ sid: "g-EM", len: 2, cb: 0.837, strain: 2.23, pkt24: 1.12, occ: 0.963, nt: 0.715, pkt30: 1.341, dgs: -29.31, lobe: 0.22, driftDg: 1.16, driftPkt: 0.032 });
      runOnlineMd30Eval();
    });
    $("btnEvalDemoCatch")?.addEventListener("click", () => {
      fillEvalForm({ sid: "g-EMG", len: 3, cb: 1.000, strain: 7.60, pkt24: 0.99, occ: 0.983, nt: 1.056, pkt30: 1.391, dgs: -27.53, lobe: 0.54, driftDg: 4.11, driftPkt: 0.14 });
      runOnlineMd30Eval();
    });
    $("btnEvalDemoQc")?.addEventListener("click", () => {
      fillEvalForm({ sid: "g-EV-βAla", len: 3, cb: 0.984, strain: 15.56, pkt24: 1.14, occ: 1.000, nt: 0.795, pkt30: 1.315, dgs: -24.95, lobe: 0.428, driftDg: 10.51, driftPkt: 0.103 });
      runOnlineMd30Eval();
    });
    $("btnEvalDemoNew")?.addEventListener("click", () => {
      fillEvalForm({ sid: "γ-EVC", len: 3, cb: 0.990, strain: 6.0, pkt24: "", occ: 0.99, nt: 0.85, pkt30: 1.22, dgs: -34.0, lobe: 0.18, driftDg: 1.8, driftPkt: 0.05 });
      runOnlineMd30Eval();
    });

    // Keep 3Dmol canvas properly sized on window resize
    window.addEventListener("resize", () => {
      if (s3d.viewer && $("page-structure3d")?.classList.contains("active")) {
        try { s3d.viewer.resize(); s3d.viewer.render(); } catch (_) {}
      }
    });
  }

  window.Structure3DUI = {
    onEnterPage: init3DPage,
    onLeavePage: stopPlayback,
    onLanguageChange: () => {
      if (!s3d.initialized) return;
      renderCapabilities();
      updatePlayButtonUI();
      switchS3dInputMode(s3d.inputMode);
      if (s3d.batchData) renderBatchCard();
      if (s3d.currentResult) render3DResult(s3d.currentResult);
      renderLibraryTable();
      const ph = $("s3dLibSearch");
      if (ph) ph.placeholder = isZh() ? "按编号、序列或悬崖类型筛选..." : "Filter by ID, sequence, or cliff family...";
    },
    receiveBatchFromPredict: async (items) => {
      await init3DPage();
      if (!Array.isArray(items) || !items.length) return;
      switchS3dInputMode("batch");
      setBatchFile(null);
      $("s3dBatchText").value = items.map((it) => {
        const tok = (it.label && it.sequence && !it.label.includes("Glc")) ? it.label : (it.smiles || it.sequence || "");
        return it.query_id ? `${it.query_id},${tok}` : tok;
      }).join("\n");
      updateBatchLineCounter();
      await submit3DBatchJob(items);
    },
    receiveFromPredict: async (pred) => {
      await init3DPage();
      const s = pred?.structure;
      if (!s) return;
      switchS3dInputMode("smiles");
      $("s3dSmiLabel").value = s.compact_label || "";
      $("s3dSmiInput").value = s.isomeric_smiles || "";
      await submit3DJob({
        mode: "smiles",
        smiles: s.isomeric_smiles,
        label: s.compact_label,
        stage: "stage_a",
        use_vina: Boolean(s3d.caps?.vina_local),
        prefer_precomputed: true,
      });
    },
  };
})();
