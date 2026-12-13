/* KokumiLei P1 / P1.5 3D Docking & Physical Filter Frontend Controller
 * - Live capability probe (Stage A RDKit / Local Vina / Local GPU OpenMM MD)
 * - Async job submission & polling with smooth progress bar
 * - Interactive 3Dmol.js hCaSR 5K5S VFT complex viewer (anchors, surface, crystal L-Trp ref)
 * - Instant precomputed P1.5 (28 cliff) & P1 (114 docking) searchable explorer
 * - Direct .PDB complex & .SDF ligand download
 */

(function () {
  const s3d = {
    initialized: false,
    caps: null,
    libP15: [],
    libP1: [],
    libTab: "p15",
    inputMode: "sequence",
    currentResult: null,
    currentJobId: null,
    currentCliffTag: null,
    pollTimer: null,
    viewer: null,
    showSurface: false,
    showTrpRef: true,
    showLabels: true,
  };

  const $ = (id) => document.getElementById(id);
  const lang = () => (window.KOKUMILEI_STATE_LANG ? window.KOKUMILEI_STATE_LANG() : (localStorage.getItem("kokumilei_lang_v1") || "zh"));
  const isZh = () => lang() === "zh";

  const VERDICT_META = {
    pass_all_4: {
      zh: ["4/4 全部绿灯 · 推荐合成验证", "badge-green", "tier-green", "Cβ 出射对齐、构象内应变、显式水 VFT 口袋畸变与末端锚定漂移全部落在理想区间，物理结构支持经典 γ-Glu 闭态激活模式。"],
      en: ["4/4 All Green · Priority Synthesis Lead", "badge-green", "tier-green", "Cβ exit vector, conformer strain, explicit-water VFT pocket distortion, and final anchor drift all pass validated P1.5 criteria."],
    },
    pass_stage_a: {
      zh: ["Stage A 双灯绿灯 · 可进入 Stage B 显式水 MD", "badge-blue", "tier-blue", "N-端锚定对齐与构象内应变均通过 Stage A 筛查；本地 GPU 环境下建议再跑 Stage B 显式水 MD 核查口袋畸变与脱锚风险。"],
      en: ["Stage A Passed · Ready for Stage B MD", "badge-blue", "tier-blue", "Anchored Cβ alignment and conformer strain pass Stage A; run Stage B GPU explicit-water MD when available to check pocket distortion and anchor retention."],
    },
    borderline_stress: {
      zh: ["🟡 边界应力提示 · 建议谨慎复核", "badge-amber", "tier-amber", "至少一项物理指标落在边界黄灯区，存在轻度诱导契合畸变或构象张力，建议与同系参照对比后决定。"],
      en: ["🟡 Borderline Stress · Review Carefully", "badge-amber", "tier-amber", "One or more physical filter metrics fall in the amber zone; compare against matched active analogs before synthesis."],
    },
    cliff_alert: {
      zh: ["🔴 物理应力预警 · 高概率 2D 悬崖假阳性", "badge-red", "tier-red", "检测到显著构象内应变、侧链偏角、VFT 口袋撑歪或末端脱锚警报——该模式在 P1.5 队列中 15/15 命中无活性悬崖假阳性！"],
      en: ["🔴 Physical Cliff Alert · High-Risk 2D False Positive", "badge-red", "tier-red", "Elevated conformer strain, Cβ misalignment, VFT pocket distortion, or anchor drift detected — this stress profile flagged 15/15 hard inactive cliffs."],
    },
    non_gamma_caution: {
      zh: ["非 γ-Glu 骨架提示 · 谨慎套用 γ-锚点门槛", "badge-orange", "tier-orange", "当前分子为 α-肽而非经典 γ-谷氨酰骨架。P1.5 实测表明非 γ 活性肽（如 α-LD）可采用不同结合模式，本滤网四灯门槛主要校准于 γ-Glu 系列。"],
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

  function renderCapabilities() {
    const c = s3d.caps;
    if (!c) return;
    const strip = $("s3dCapStrip");
    const zh = isZh();
    const pills = [
      `<span class="cap-pill is-ready">● Stage A RDKit ${zh ? "就绪" : "Ready"}</span>`,
      c.vina_local
        ? `<span class="cap-pill is-ready">● Vina ${zh ? "本地就绪" : "Local Ready"}</span>`
        : `<span class="cap-pill is-fallback">○ Vina ${zh ? "云端精简模式" : "Optional"}</span>`,
      c.stage_b_gpu_md
        ? `<span class="cap-pill is-ready">● GPU MD: ${esc(c.gpu_name)}</span>`
        : `<span class="cap-pill is-fallback">○ GPU MD: ${zh ? "无 GPU 自动降级" : "CPU Cloud Fallback"}</span>`,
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
        ? `当前环境未检测到 GPU/OpenMM（${c.md_status_note}），已自动降级为全环境可用的 Stage A 快速滤网与 28 肽预计算 MD 库。`
        : `No GPU/OpenMM detected (${c.md_status_note}); gracefully fallen back to Stage A + 28-peptide precomputed MD cache.`;
    } else {
      radioB.disabled = false;
      optB.classList.remove("is-disabled");
      descB.textContent = zh
        ? `已解锁本地显卡 ${c.gpu_name}（~75 秒异步）：TIP3P 显式水诱导契合 MD + VFT 口袋畸变 + 末端漂移 + 4 分量 MM-GBSA`
        : `Local GPU unlocked (${c.gpu_name}, ~75 s async): TIP3P explicit-water MD + pocket distortion + anchor drift + 4-comp MM-GBSA`;
    }

    const vinaRow = $("s3dVinaRow");
    if (vinaRow) vinaRow.classList.toggle("hidden", !c.vina_local);
  }

  function updateStageRadioVisuals() {
    const val = document.querySelector('input[name="s3dStage"]:checked')?.value || "stage_a";
    $("s3dOptA").classList.toggle("is-selected", val === "stage_a");
    $("s3dOptB").classList.toggle("is-selected", val === "stage_b_md");
  }

  function switchS3dInputMode(mode) {
    s3d.inputMode = mode;
    $("s3dModeSeqBtn").classList.toggle("active", mode === "sequence");
    $("s3dModeSmiBtn").classList.toggle("active", mode === "smiles");
    $("s3dSeqPanel").classList.toggle("hidden", mode !== "sequence");
    $("s3dSmiPanel").classList.toggle("hidden", mode !== "smiles");
    $("s3dErrorBox").classList.add("hidden");
  }

  async function init3DPage() {
    if (!s3d.initialized) {
      s3d.initialized = true;
      wire3DEvents();
      await Promise.all([loadCapabilities(), load3DLibrary()]);
      // Load gold-standard γ-EVG benchmark immediately for rich first impression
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
      const resp = await fetch("/api/3d/library");
      if (!resp.ok) return;
      const data = await resp.json();
      s3d.libP15 = data.p15_cliff || [];
      s3d.libP1 = data.p1_docking || [];
      renderLibraryTable();
    } catch (err) {
      console.error("3D library error:", err);
    }
  }

  async function loadPrecomputedCliff(cliffTag) {
    $("s3dErrorBox").classList.add("hidden");
    try {
      const resp = await fetch(`/api/3d/library/cliff/${encodeURIComponent(cliffTag)}`);
      if (!resp.ok) return;
      const data = await resp.json();
      s3d.currentJobId = null;
      s3d.currentCliffTag = cliffTag;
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
    setProgress(4, stage === "stage_b_md" ? "Stage A + GPU MD" : "Stage A", isZh() ? "正在提交任务..." : "Submitting 3D job...");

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

    const srcLabels = {
      precomputed_p15_library: zh ? "P1.5 预计算基准库 (秒载)" : "P1.5 Precomputed Cache",
      live_stage_a: zh ? `Stage A 实时计算 (${res.elapsed_s}s)` : `Live Stage A (${res.elapsed_s}s)`,
      live_stage_b_md: zh ? `Stage A+B GPU 显式水 MD (${res.elapsed_s}s)` : `Live Stage A+B GPU MD (${res.elapsed_s}s)`,
    };
    $("s3dSourcePill").textContent = srcLabels[res.source] || res.source;
    $("s3dVerdictDesc").textContent = meta[3];

    // 4-Light Cards
    const lights = v.lights || {};
    const lightDefs = [
      ["anc_cb_cos", zh ? "① Cβ 侧链出射对齐" : "① Cβ Exit Alignment", "", zh ? "阈值 ≥ 0.95" : "Pass ≥ 0.95"],
      ["anc_strain_kcal", zh ? "② 锚定构象内应变" : "② Anchored Strain", " kcal/mol", zh ? "阈值 ≤ 18.0" : "Pass ≤ 18.0"],
      ["md_pocket_rmsd_A", zh ? "③ 显式水口袋畸变" : "③ MD Pocket Distortion", " Å", zh ? "阈值 ≤ 1.08 Å" : "Pass ≤ 1.08 Å"],
      ["md_nt_rmsd_final", zh ? "④ 末端锚定漂移" : "④ Final Anchor Drift", " Å", zh ? "阈值 ≤ 1.00 Å" : "Pass ≤ 1.00 Å"],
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

    // Secondary Biophysical Telemetry
    const sa = res.stage_a || {};
    const sb = res.stage_b || null;
    const pills = [];
    if (res.casr_y !== undefined) {
      pills.push([zh ? "实测 hCaSR" : "Assay hCaSR", res.casr_y === 1 ? (zh ? "活性 (+)" : "Active (+)") : (zh ? "无活性 (−)" : "Inactive (−)")]);
    }
    if (sa.ens_local_vina !== null && sa.ens_local_vina !== undefined) {
      pills.push([zh ? "锚定 Vina" : "Anchored Vina", `${sa.ens_local_vina} kcal/mol`]);
    }
    if (sa.ens_clash_pen !== null && sa.ens_clash_pen !== undefined) {
      pills.push([zh ? "初始刚性碰撞" : "Rigid Clash Pen", `${sa.ens_clash_pen}`]);
    }
    if (sb) {
      pills.push(["MM-GBSA ΔG", `${sb.dG_MMGBSA_kcal} kcal/mol`]);
      pills.push(["MM-GBSA + Strain", `${sb.dG_MMGBSA_plus_strain} kcal/mol`]);
      pills.push(["ΔE_vdW", `${sb.dE_vdw_kcal}`]);
      pills.push(["ΔG_GB_desolv", `${sb.dG_GB_desolv_kcal}`]);
      pills.push([zh ? "MD 双锚定占有率" : "MD Dual Anchor", `${Math.round(sb.md_dual_anchor_occ * 100)}%`]);
      pills.push([zh ? "VFT 捕蝇草张开" : "VFT Lobe Δ", `${sb.md_lobe_open_dA >= 0 ? "+" : ""}${sb.md_lobe_open_dA} Å`]);
    }
    $("s3dTelemetryStrip").innerHTML = pills
      .map(([k, val]) => `<div class="tele-pill">${esc(k)}<strong>${esc(val)}</strong></div>`)
      .join("");

    $("s3dCaveatBox").textContent = sb
      ? (zh
          ? "机理提示：单轨迹原始 MM-GBSA 会抵消受体畸变与配体应变，因此排雷请优先看上方四灯结构应力（AUROC 0.73–0.84）与 MM-GBSA+Strain。"
          : "Biophysics note: single-trajectory raw MM-GBSA cancels ligand strain and receptor distortion; rely primarily on the 4 structural stress lights and MM-GBSA+Strain.")
      : (zh
          ? "当前显示 Stage A 快速锚定滤网结果（双受体 5K5S + 7M3G）；如需测量柔性口袋畸变与显式水脱锚漂移，请在本地 GPU 环境下运行 Stage B。"
          : "Showing fast Stage A dual-receptor (5K5S + 7M3G) filter; run Stage B GPU explicit-water MD to measure pocket distortion and unrestrained anchor drift.");

    // 3Dmol.js Viewer
    const vCard = $("s3dViewerCard");
    if (res.receptor_pocket_pdb && res.ligand_sdf) {
      vCard.classList.remove("hidden");
      render3DMolComplex(res);
    } else {
      vCard.classList.add("hidden");
    }
  }

  function render3DMolComplex(res) {
    const container = $("mol3dCanvas");
    if (!window.$3Dmol) {
      container.innerHTML = `<div class="viewer-fallback"><strong>${
        isZh() ? "3Dmol.js 离线未加载" : "3Dmol.js unavailable offline"
      }</strong><p class="muted-text">${
        isZh() ? "您仍可点击右上角「下载复合物 PDB / 下载配体 SDF」并在 PyMOL 或 ChimeraX 中打开查看。" : "You can still download the .PDB complex or .SDF ligand above to inspect in PyMOL / ChimeraX."
      }</p></div>`;
      return;
    }

    container.innerHTML = "";
    const viewer = window.$3Dmol.createViewer(container, { backgroundColor: "#f8fafc" });
    s3d.viewer = viewer;

    // Model 0: 5K5S VFT 15 A pocket receptor
    const recModel = viewer.addModel(res.receptor_pocket_pdb, "pdb");
    recModel.setStyle({}, { cartoon: { color: "#cbd5e1", opacity: 0.85 } });

    const anchorResis = [145, 147, 168, 170, 218, 297];
    recModel.setStyle(
      { resi: anchorResis },
      { cartoon: { color: "#0f766e" }, stick: { colorscheme: "cyanCarbon", radius: 0.16 } }
    );

    if (s3d.showSurface) {
      viewer.addSurface(window.$3Dmol.SurfaceType.VDW, { opacity: 0.22, color: "#94a3b8" }, { model: recModel });
    }

    if (s3d.showLabels) {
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

    // Model 1 (optional): Crystal L-Trp orthosteric reference
    if (s3d.showTrpRef && res.native_trp_pdb) {
      const trpModel = viewer.addModel(res.native_trp_pdb, "pdb");
      trpModel.setStyle({}, { line: { color: "#64748b", linewidth: 2.5 } });
    }

    // Model 2: Docked / MD query peptide ligand (vivid orange/element sticks)
    const ligModel = viewer.addModel(res.ligand_sdf, "sdf");
    ligModel.setStyle({}, { stick: { colorscheme: "orangeCarbon", radius: 0.24 }, sphere: { colorscheme: "orangeCarbon", scale: 0.26 } });

    viewer.zoomTo({ model: ligModel }, 250);
    viewer.zoom(0.82);
    viewer.render();
  }

  function renderLibraryTable() {
    const zh = isZh();
    const head = $("s3dLibHead");
    const body = $("s3dLibBody");
    const q = ($("s3dLibSearch")?.value || "").trim().toLowerCase();

    if (s3d.libTab === "p15") {
      head.innerHTML = `<tr>
        <th>${zh ? "编号" : "Sample"}</th>
        <th>${zh ? "序列" : "Peptide"}</th>
        <th>${zh ? "悬崖类型 / 角色" : "Cliff Family"}</th>
        <th>${zh ? "实测" : "Assay"}</th>
        <th>Cβ cos</th>
        <th>${zh ? "应变 (kcal)" : "Strain"}</th>
        <th>${zh ? "口袋畸变 (Å)" : "Pkt RMSD"}</th>
        <th>${zh ? "末端漂移 (Å)" : "Final ntRMSD"}</th>
        <th>MM-GBSA+Str</th>
        <th>${zh ? "四灯判定" : "4-Light Verdict"}</th>
      </tr>`;

      const filtered = s3d.libP15.filter((r) =>
        !q || `${r.sample_id} ${r.residues} ${r.cliff_family} ${r.cohort_role}`.toLowerCase().includes(q)
      );
      body.innerHTML = filtered.map((r) => {
        const vc = r.verdict?.verdict_code || "";
        const chipCls = vc === "pass_all_4" ? "chip-green" : vc === "cliff_alert" ? "chip-red" : "chip-amber";
        const chipTxt = vc === "pass_all_4" ? (zh ? "4/4 绿灯" : "4/4 Pass")
          : vc === "cliff_alert" ? (zh ? `预警 (${r.verdict.n_red}红)` : `Alert (${r.verdict.n_red}R)`)
          : vc === "non_gamma_caution" ? (zh ? "非γ提示" : "Non-γ")
          : (zh ? "边界" : "Border");
        const activeRow = s3d.currentCliffTag === r.cliff_tag ? " is-active-row" : "";
        return `<tr class="clickable-row${activeRow}" data-cliff="${esc(r.cliff_tag)}">
          <td class="mono"><strong>${esc(r.sample_id)}</strong></td>
          <td class="mono">${esc(r.residues)}</td>
          <td>${esc(r.cliff_family)}</td>
          <td>${r.casr_y === 1 ? '<span class="status-chip chip-green">+</span>' : '<span class="status-chip chip-red">− (2D-FP)</span>'}</td>
          <td class="mono">${r.anc_cb_cos.toFixed(3)}</td>
          <td class="mono">${r.anc_strain_kcal.toFixed(1)}</td>
          <td class="mono">${r.md_pocket_rmsd_A.toFixed(2)}</td>
          <td class="mono">${r.md_nt_rmsd_final.toFixed(2)}</td>
          <td class="mono">${r.dG_MMGBSA_plus_strain.toFixed(1)}</td>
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
    if (s3d.currentJobId) {
      window.location.href = `/api/3d/jobs/${encodeURIComponent(s3d.currentJobId)}/download?fmt=${fmt}`;
      return;
    }
    if (s3d.currentCliffTag) {
      window.location.href = `/api/3d/library/cliff/${encodeURIComponent(s3d.currentCliffTag)}/download?fmt=${fmt}`;
      return;
    }
    // Fallback client-side blob download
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

  function wire3DEvents() {
    $("s3dModeSeqBtn").addEventListener("click", () => switchS3dInputMode("sequence"));
    $("s3dModeSmiBtn").addEventListener("click", () => switchS3dInputMode("smiles"));
    document.querySelectorAll('input[name="s3dStage"]').forEach((r) => r.addEventListener("change", updateStageRadioVisuals));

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

    $("btnRun3d").addEventListener("click", () => submit3DJob());
    $("btn3dResetView").addEventListener("click", () => { if (s3d.currentResult) render3DMolComplex(s3d.currentResult); });
    $("btn3dToggleSurf").addEventListener("click", () => { s3d.showSurface = !s3d.showSurface; if (s3d.currentResult) render3DMolComplex(s3d.currentResult); });
    $("btn3dToggleTrp").addEventListener("click", () => { s3d.showTrpRef = !s3d.showTrpRef; if (s3d.currentResult) render3DMolComplex(s3d.currentResult); });
    $("btn3dToggleLabels").addEventListener("click", () => { s3d.showLabels = !s3d.showLabels; if (s3d.currentResult) render3DMolComplex(s3d.currentResult); });
    $("btn3dDlPdb").addEventListener("click", () => downloadCurrentStructure("pdb"));
    $("btn3dDlSdf").addEventListener("click", () => downloadCurrentStructure("sdf"));

    $("tabLibP15").addEventListener("click", () => {
      s3d.libTab = "p15";
      $("tabLibP15").classList.add("active");
      $("tabLibP1").classList.remove("active");
      renderLibraryTable();
    });
    $("tabLibP1").addEventListener("click", () => {
      s3d.libTab = "p1";
      $("tabLibP1").classList.add("active");
      $("tabLibP15").classList.remove("active");
      renderLibraryTable();
    });
    $("s3dLibSearch").addEventListener("input", renderLibraryTable);
  }

  window.Structure3DUI = {
    onEnterPage: init3DPage,
    onLanguageChange: () => {
      if (!s3d.initialized) return;
      renderCapabilities();
      if (s3d.currentResult) render3DResult(s3d.currentResult);
      renderLibraryTable();
      const ph = $("s3dLibSearch");
      if (ph) ph.placeholder = isZh() ? "按编号、序列或悬崖类型筛选..." : "Filter by ID, sequence, or cliff family...";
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
