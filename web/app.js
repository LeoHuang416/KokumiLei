/* KokumiLei Frontend Controller
 * Features:
 *  - Multi-page navigation (Dual-Track Predict / Modified Peptides Roadmap / Methods & AD)
 *  - Fine-grained interactive Peptide Residue Pill Editor (gamma-Glu + L/D toggles)
 *  - Collapsible batch file screening (.csv/.xlsx/.txt/.fasta) + Excel/CSV export
 *  - Dual-Track Scorecard with embedded RDKit 2D SVG & 3-color Tanimoto AD traffic light
 *  - Collapsible browser-persisted prediction history rail (localStorage)
 *  - Instant ZH / EN bilingual switching
 */

const STORAGE_KEY = "kokumilei_history_v1";
const LANG_KEY = "kokumilei_lang_v1";
const MAX_HISTORY = 50;
const SAMPLE_GLYCO_SMILES = "CC(C)[C@H](NC(=O)CC[C@H](NC1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O)C(=O)O)C(=O)NCC(=O)O";

const state = {
  lang: localStorage.getItem(LANG_KEY) || "zh",
  page: "predict",
  inputMode: "sequence",
  parsed: null,
  explicitGamma: null, // null => let parser infer from sequence text; array => override from pill clicks
  explicitD: null,
  currentPrediction: null,
  batchData: null,
  batchFilter: "ALL",
  batchStratumFilter: "ALL",
  selectedBatchRowIdx: null,
  selectedFile: null,
  history: [],
  activeHistoryId: null,
  methodsData: null,
  roadmapData: null,
};

const $ = (id) => document.getElementById(id);

function dict() {
  return window.KOKUMILEI_I18N[state.lang] || window.KOKUMILEI_I18N.zh;
}

function t(key) {
  return dict()[key] || key;
}

function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.add("hidden"), 2300);
}

/* ==================== LANGUAGE & NAVIGATION ==================== */
function applyLanguage() {
  document.documentElement.lang = state.lang === "zh" ? "zh-CN" : "en";
  $("btnLangZh").classList.toggle("active", state.lang === "zh");
  $("btnLangEn").classList.toggle("active", state.lang === "en");

  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (dict()[key]) el.textContent = dict()[key];
  });

  if (state.parsed) renderParseStatus(state.parsed);
  if (state.currentPrediction) renderScorecard(state.currentPrediction);
  if (state.batchData) renderBatchPanel();
  renderHistoryList();
  if (state.roadmapData) renderRoadmapPage();
  if (state.methodsData) renderMethodsPage();
  if (window.Structure3DUI) window.Structure3DUI.onLanguageChange();
}

window.KOKUMILEI_STATE_LANG = () => state.lang;

function switchPage(pageName) {
  state.page = pageName;
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.page === pageName);
  });
  document.querySelectorAll(".page-view").forEach((sec) => {
    sec.classList.toggle("active", sec.id === `page-${pageName}`);
  });
  if (pageName === "structure3d" && window.Structure3DUI) window.Structure3DUI.onEnterPage();
  if (pageName !== "structure3d" && window.Structure3DUI && window.Structure3DUI.onLeavePage) window.Structure3DUI.onLeavePage();
  if (pageName === "conjugate" && !state.roadmapData) loadRoadmap();
  if (pageName === "methods" && !state.methodsData) loadMethods();
}

function switchInputMode(mode) {
  state.inputMode = mode;
  $("modeSeqBtn").classList.toggle("active", mode === "sequence");
  $("modeSmiBtn").classList.toggle("active", mode === "smiles");
  $("sequenceInputPanel").classList.toggle("hidden", mode !== "sequence");
  $("smilesInputPanel").classList.toggle("hidden", mode !== "smiles");
  $("inputError").classList.add("hidden");
}

/* ==================== FINE-GRAINED RESIDUE PILL EDITOR ==================== */
let parseTimer = null;

function scheduleLiveParse() {
  clearTimeout(parseTimer);
  parseTimer = setTimeout(() => runLiveParse(), 180);
}

async function runLiveParse() {
  const seq = $("seqInput").value.trim();
  if (!seq) {
    state.parsed = null;
    $("residuePills").innerHTML = "";
    $("parseStatus").innerHTML = "";
    return;
  }

  const payload = {
    mode: "sequence",
    sequence: seq,
    gamma_sites: state.explicitGamma,
    d_sites: state.explicitD,
  };

  try {
    const resp = await fetch("/api/parse", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) {
      state.parsed = null;
      $("residuePills").innerHTML = "";
      $("parseStatus").className = "parse-status is-error";
      $("parseStatus").textContent = data.detail || "Invalid sequence";
      return;
    }
    state.parsed = data.structure;
    renderResiduePills(state.parsed);
    renderParseStatus(state.parsed);
  } catch (err) {
    $("parseStatus").className = "parse-status is-error";
    $("parseStatus").textContent = String(err);
  }
}

function renderResiduePills(s) {
  const container = $("residuePills");
  container.innerHTML = "";
  const gammaSet = new Set(s.gamma_sites);
  const dSet = new Set(s.d_sites);
  const gammaElig = new Set(s.gamma_eligible_sites);
  const chiralSet = new Set(s.chiral_sites);

  s.tokens.forEach((tok, idx) => {
    const pos = idx + 1;
    const isGamma = gammaSet.has(pos);
    const isD = dSet.has(pos);

    const tile = document.createElement("div");
    tile.className = `res-tile${isGamma ? " is-gamma" : ""}${isD ? " is-d" : ""}`;

    const posEl = document.createElement("span");
    posEl.className = "res-pos";
    posEl.textContent = pos;

    const codeEl = document.createElement("span");
    codeEl.className = "res-code";
    codeEl.textContent = tok;

    const toggles = document.createElement("div");
    toggles.className = "res-toggles";

    if (gammaElig.has(pos)) {
      const gBtn = document.createElement("button");
      gBtn.type = "button";
      gBtn.className = `pill-toggle${isGamma ? " active-gamma" : ""}`;
      gBtn.textContent = isGamma ? "γ" : "α";
      gBtn.title = state.lang === "zh" ? "点击切换 α / γ-谷氨酰键" : "Toggle α / γ-glutamyl bond";
      gBtn.addEventListener("click", () => toggleGammaSite(pos));
      toggles.appendChild(gBtn);
    }

    if (chiralSet.has(pos)) {
      const dBtn = document.createElement("button");
      dBtn.type = "button";
      dBtn.className = `pill-toggle${isD ? " active-d" : ""}`;
      dBtn.textContent = isD ? "D" : "L";
      dBtn.title = state.lang === "zh" ? "点击切换 L / D 立体构型" : "Toggle L / D stereoisomer";
      dBtn.addEventListener("click", () => toggleDSite(pos));
      toggles.appendChild(dBtn);
    }

    tile.append(posEl, codeEl, toggles);
    container.appendChild(tile);
  });
}

function renderParseStatus(s) {
  const el = $("parseStatus");
  el.className = "parse-status";
  const lenHint = s.residue_len > 5
    ? `<span class="ood-hint">${t("oodLenNotice")}</span>`
    : `<span>${t("inDomainLenNotice")}</span>`;
  el.innerHTML = `
    <div class="mono"><strong>${escapeHtml(s.canonical_label)}</strong></div>
    <div class="parse-meta-line mono">
      <span>${s.formula}</span>
      <span>MW ${s.mol_wt.toFixed(1)} Da</span>
      <span>${s.residue_len} aa</span>
    </div>
    <div>${lenHint}</div>
  `;
}

function toggleGammaSite(pos) {
  if (!state.parsed) return;
  const set = new Set(state.parsed.gamma_sites);
  if (set.has(pos)) set.delete(pos);
  else set.add(pos);
  // Keep raw clean residues in input when user overrides sites via pills
  state.explicitGamma = Array.from(set).sort((a, b) => a - b);
  state.explicitD = [...state.parsed.d_sites];
  runLiveParse();
}

function toggleDSite(pos) {
  if (!state.parsed) return;
  const set = new Set(state.parsed.d_sites);
  if (set.has(pos)) set.delete(pos);
  else set.add(pos);
  state.explicitD = Array.from(set).sort((a, b) => a - b);
  state.explicitGamma = [...state.parsed.gamma_sites];
  runLiveParse();
}

/* ==================== SINGLE PREDICTION ==================== */
async function runSinglePrediction(opts = {}) {
  const btn = $("btnPredict");
  const errBox = $("inputError");
  errBox.classList.add("hidden");

  let payload;
  if (opts.overridePayload) {
    payload = opts.overridePayload;
  } else if (state.inputMode === "smiles") {
    payload = {
      mode: "smiles",
      smiles: $("smilesInput").value.trim(),
      label: $("smilesLabelInput").value.trim() || null,
      include_svg: true,
    };
  } else {
    payload = {
      mode: "sequence",
      sequence: $("seqInput").value.trim(),
      gamma_sites: state.explicitGamma,
      d_sites: state.explicitD,
      include_svg: true,
    };
  }

  btn.disabled = true;
  const origLabel = btn.querySelector("[data-i18n]").textContent;
  btn.querySelector("[data-i18n]").textContent = t("runningPredict");

  try {
    const resp = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) {
      errBox.textContent = data.detail || "Prediction failed.";
      errBox.classList.remove("hidden");
      return;
    }

    state.currentPrediction = data.prediction;
    renderScorecard(data.prediction);

    if (!opts.skipHistory) {
      addHistoryEntry(data.prediction);
    }
  } catch (err) {
    errBox.textContent = String(err);
    errBox.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.querySelector("[data-i18n]").textContent = t("btnRunPredict");
  }
}

/* ==================== RENDER DUAL-TRACK SCORECARD ==================== */
function renderScorecard(pred) {
  const d = dict();
  const s = pred.structure;
  const ta = pred.track_a;
  const tb = pred.track_b;
  const ev = pred.evidence;

  $("emptyState").classList.add("hidden");
  $("scorecardContent").classList.remove("hidden");

  // 1. Priority Tier Banner & Evidence Badge
  const tierMeta = d.tiers[pred.tier] || {
    label: pred.tier,
    cls: "badge-slate",
    banner: "tier-slate",
    rationale: "",
  };
  const banner = $("tierBanner");
  banner.className = `tier-banner ${tierMeta.banner}`;

  const badge = $("tierBadge");
  badge.className = `tier-badge ${tierMeta.cls}`;
  badge.textContent = tierMeta.label;

  $("resultPeptideTitle").textContent = s.compact_label;
  $("tierRationale").textContent = tierMeta.rationale;

  const evBadge = $("evidenceBadge");
  const evLinks = $("evidenceLinks");
  if (ev && ev.matched && d.evidence[ev.code]) {
    evBadge.classList.remove("hidden");
    evBadge.textContent = `${d.evidence[ev.code]}${ev.sample_id ? ` (${ev.sample_id})` : ""}`;
    if (ev.dois && ev.dois.length > 0) {
      evLinks.classList.remove("hidden");
      const hasPatent = ev.dois.some((raw) => /^(US|EP|WO|JP|CN)\d+/i.test(raw));
      const refLbl = hasPatent ? (state.lang === "zh" ? "文献/专利:" : "Ref:") : "DOI:";
      evLinks.innerHTML = `<span>${refLbl}</span>` + ev.dois.map((raw) => {
        const isPatent = /^(US|EP|WO|JP|CN)\d+/i.test(raw);
        const href = raw.startsWith("http")
          ? raw
          : isPatent
            ? `https://patents.google.com/patent/${raw}`
            : `https://doi.org/${raw}`;
        const short = raw.replace(/^https?:\/\//, "").slice(0, 42);
        return `<a class="doi-link" href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer">${escapeHtml(short)}</a>`;
      }).join("");
    } else {
      evLinks.classList.add("hidden");
    }
  } else {
    evBadge.classList.add("hidden");
    evLinks.classList.add("hidden");
  }

  // 2. 2D SVG Molecular Structure
  $("molSvgBox").innerHTML = pred.svg || "";
  const hasGamma = (pred.physchem_brief && pred.physchem_brief.gamma_glu_motif > 0);
  $("gammaLegend").classList.toggle("hidden", !hasGamma);

  $("molMetaGrid").innerHTML = [
    [t("metaFormula"), s.formula],
    [t("metaMw"), s.mol_wt.toFixed(2)],
    [t("metaHeavy"), s.heavy_atoms],
    [t("metaLen"), s.residue_len !== null ? `${s.residue_len} aa` : "SMILES"],
    [t("metaGamma"), s.gamma_sites.length ? s.gamma_sites.join(", ") : t("noneVal")],
    [t("metaD"), s.d_sites.length ? s.d_sites.join(", ") : t("noneVal")],
  ].map(([k, v]) => `<div class="meta-cell"><span>${escapeHtml(k)}</span><strong>${escapeHtml(String(v))}</strong></div>`).join("");

  // 3. Track A hCaSR Card + Optional In-Domain pEC50 + 3-Color AD Traffic Light
  $("trackAProb").textContent = ta.casr_prob.toFixed(3);
  const pec50El = $("trackAPec50Sub");
  if (pec50El) {
    if (ta.pred_pec50 !== null && ta.pred_pec50 !== undefined) {
      pec50El.textContent = `pEC50 ${ta.pred_pec50.toFixed(2)} (~${ta.pred_ec50_uM} µM)`;
      pec50El.classList.remove("hidden");
    } else {
      pec50El.textContent = "";
      pec50El.classList.add("hidden");
    }
  }
  $("trackABar").style.width = `${Math.max(2, Math.min(100, ta.casr_prob * 100))}%`;

  const adMeta = d.adStatus[ta.ad_code] || { label: ta.ad_code, explain: "" };
  const adBox = $("adBox");
  adBox.className = `ad-box ad-${ta.ad_light}`;
  $("adLightDot").className = `traffic-dot dot-${ta.ad_light}`;
  $("adStatusText").textContent = adMeta.label;
  $("adMetricsText").textContent = `Tanimoto ${ta.ad_tanimoto.toFixed(2)}${s.residue_len !== null ? ` · ${s.residue_len} aa` : ""}`;
  $("adExplainText").textContent = adMeta.explain;

  // 4. Track B Human Sensory PU Card (Deconfounded Dual-Stratum B-γ / B-α)
  const isGammaB = tb.stratum === "gamma" || (tb.branch && tb.branch.includes("gamma"));
  const topPctVal = Math.max(0.1, tb.top_percent).toFixed(1);
  const pctVal = (tb.sensory_pct * 100).toFixed(1);
  const withinTopVal = Math.max(0.1, tb.within_stratum_top_percent ?? tb.top_percent).toFixed(1);
  const branchTag = isGammaB ? "B-γ" : "B-α";
  $("trackBTopPct").textContent = `Top ${topPctVal}%`;
  $("trackBPctSub").textContent = (state.lang === "zh" ? `同长第 ${pctVal} 百分位` : `L-matched ${pctVal}th pct`) + ` · ${branchTag}`;
  $("trackBBar").style.width = `${Math.max(2, Math.min(100, tb.sensory_pct * 100))}%`;
  $("trackBRawScore").textContent = tb.sensory_pu_score.toFixed(3);
  $("trackBWithinPct").textContent = (isGammaB ? (state.lang === "zh" ? "γ全池 " : "γ pool ") : (state.lang === "zh" ? "α全池 " : "α pool ")) + `Top ${withinTopVal}%`;
  $("trackBAdSim").textContent = tb.ad_tanimoto.toFixed(2);

  const stBox = $("trackBStratumBox");
  if (stBox) {
    stBox.className = `stratum-box ${isGammaB ? "is-gamma" : "is-alpha"}`;
    const badgeEl = $("trackBBranchBadge");
    badgeEl.className = `branch-chip mono ${isGammaB ? "is-gamma" : "is-alpha"}`;
    badgeEl.textContent = isGammaB ? "B-γ · pos_sidechain_32" : "B-α · intensive_28";
    const posN = tb.stratum_pos_n ?? (isGammaB ? 49 : 41);
    const bgN = tb.stratum_bg_n ?? (isGammaB ? 431 : 844);
    const lmBgN = tb.length_matched_bg_n ?? bgN;
    const qLen = tb.query_len_used ?? s.residue_len;
    const lenNoteZh = qLen ? `L=${qLen} 同长参考池 ${lmBgN} 条` : `同长参考池 ${lmBgN} 条`;
    const lenNoteEn = qLen ? `${lmBgN} L=${qLen} matched refs` : `${lmBgN} length-matched refs`;
    $("trackBStratumTitle").textContent = isGammaB
      ? (state.lang === "zh" ? "自动识别为 γ-谷氨酰肽（去混淆 B-γ）" : "Auto-routed: γ-Glutamyl Peptide (Deconfounded B-γ)")
      : (state.lang === "zh" ? "自动识别为 α / 非 γ 肽（去混淆 B-α）" : "Auto-routed: α / Non-γ Peptide (Deconfounded B-α)");
    $("trackBStratumExplain").textContent = isGammaB
      ? (state.lang === "zh"
          ? `由 B-γ 去混淆侧链模型评分（32 维纯侧链/手性特征，参照 ${posN} 条 γ-感官阳性与 ${bgN} 条未见天然 L-γ-Glu 诱饵，当前按 ${lenNoteZh} 校准；活性悬崖排雷请结合 Track A 与 3D 物理滤网）。`
          : `Scored by deconfounded B-γ specialist (32-dim sidechain/chirality features; ${posN} γ-positives vs ${bgN} natural L-γ-Glu decoys, calibrated on ${lenNoteEn}; combine with Track A & 3D filter for cliffs).`)
      : (state.lang === "zh"
          ? `由 B-α 长度去混淆模型评分（28 维长度归一化理化/组成特征 + 长度分层 PU，剥离肽长混杂 ρ=+0.55→+0.05；参照 ${posN} 条 α-阳性与 ${bgN} 条 α-背景，当前按 ${lenNoteZh} 校准）。`
          : `Scored by length-deconfounded B-α specialist (28-dim intensive features + length-stratified PU, length ρ reduced +0.55→+0.05; ${posN} α-positives vs ${bgN} α-background, calibrated on ${lenNoteEn}).`);
  }

  // 5. Technical Details Drawer
  const pb = pred.physchem_brief || {};
  const chipsHtml = Object.entries(pb)
    .map(([k, v]) => `<span class="physchem-chip mono">${escapeHtml(k)}: <strong>${v}</strong></span>`)
    .join("");
  const warnHtml = (s.warnings || []).length
    ? `<div class="inline-error">${s.warnings.map(escapeHtml).join("<br/>")}</div>`
    : "";

  $("techDetailsBody").innerHTML = `
    <div><strong>Canonical:</strong> <span class="mono">${escapeHtml(s.canonical_label)}</span></div>
    <div><strong>Isomeric SMILES:</strong><div class="smiles-strip mono">${escapeHtml(s.isomeric_smiles)}</div></div>
    <div><strong>InChIKey:</strong> <span class="mono">${escapeHtml(s.inchikey)}</span></div>
    <div class="physchem-chips">${chipsHtml}</div>
    ${warnHtml}
  `;
}

/* ==================== BATCH UPLOAD & INTERACTIVE TABLE ==================== */
function initBatchHandlers() {
  const dropZone = $("dropZone");
  const fileInput = $("batchFileInput");

  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setBatchFile(e.dataTransfer.files[0]);
    }
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      setBatchFile(fileInput.files[0]);
    }
  });

  $("btnRunBatch").addEventListener("click", runBatchUpload);
  $("btnExportXlsx").addEventListener("click", () => exportResults(state.batchData.results, "xlsx"));
  $("btnExportCsv").addEventListener("click", () => exportResults(state.batchData.results, "csv"));
  $("btnCloseBatch").addEventListener("click", () => {
    $("batchResultsCard").classList.add("hidden");
  });
}

function setBatchFile(file) {
  state.selectedFile = file;
  $("selectedFileName").textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
  $("selectedFileName").classList.remove("hidden");
  $("btnRunBatch").disabled = false;
  $("batchError").classList.add("hidden");
}

async function runBatchUpload() {
  if (!state.selectedFile) return;
  const btn = $("btnRunBatch");
  const errBox = $("batchError");
  errBox.classList.add("hidden");
  btn.disabled = true;
  btn.textContent = t("runningBatch");

  const form = new FormData();
  form.append("file", state.selectedFile);

  try {
    const resp = await fetch("/api/batch", { method: "POST", body: form });
    const data = await resp.json();
    if (!resp.ok) {
      errBox.textContent = data.detail || "Batch prediction failed.";
      errBox.classList.remove("hidden");
      return;
    }
    state.batchData = data;
    state.batchFilter = "ALL";
    state.batchStratumFilter = "ALL";
    state.selectedBatchRowIdx = null;
    renderBatchPanel();

    // Auto-preview first ranked row in the scorecard below (with 2D SVG)
    if (data.results && data.results.length > 0) {
      selectBatchRow(0);
    }
  } catch (err) {
    errBox.textContent = String(err);
    errBox.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = t("btnRunBatch");
  }
}

function renderBatchPanel() {
  const b = state.batchData;
  if (!b) return;
  const d = dict();

  $("batchResultsCard").classList.remove("hidden");
  $("batchFileBadge").textContent = b.filename || "batch";
  $("batchSummaryStats").textContent = state.lang === "zh"
    ? `共提交 ${b.total_submitted} 条 · 成功 ${b.n_success} 条 · 失败 ${b.n_errors} 条（点击任意行即可在下方查看 2D 结构与评分卡）`
    : `Submitted ${b.total_submitted} · Succeeded ${b.n_success} · Errors ${b.n_errors} (click any row to inspect 2D structure & scorecard)`;

  // Stratum filter pills (γ-peptide B-γ vs α-peptide B-α)
  const stBar = $("batchStratumFilters");
  if (stBar) {
    const sc = b.stratum_counts || {
      gamma: b.results.filter((x) => x.track_b?.stratum === "gamma").length,
      alpha: b.results.filter((x) => x.track_b?.stratum !== "gamma").length,
    };
    const stPills = [
      { key: "ALL", label: `${t("stratumAll")} (${b.n_success})` },
      { key: "gamma", label: `${t("stratumGamma")} (${sc.gamma || 0})` },
      { key: "alpha", label: `${t("stratumAlpha")} (${sc.alpha || 0})` },
    ];
    stBar.innerHTML = "";
    stPills.forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `filter-pill${state.batchStratumFilter === p.key ? " active" : ""}`;
      btn.textContent = p.label;
      btn.addEventListener("click", () => {
        state.batchStratumFilter = p.key;
        renderBatchPanel();
      });
      stBar.appendChild(btn);
    });
  }

  // Tier filter pills
  const filterBar = $("batchTierFilters");
  const pills = [{ key: "ALL", label: `${t("allTiers")} (${b.n_success})` }];
  Object.entries(b.tier_counts || {}).forEach(([tierKey, cnt]) => {
    const short = (d.tiers[tierKey]?.label || tierKey).split("·")[0].trim();
    pills.push({ key: tierKey, label: `${short} (${cnt})` });
  });
  filterBar.innerHTML = "";
  pills.forEach((p) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `filter-pill${state.batchFilter === p.key ? " active" : ""}`;
    btn.textContent = p.label;
    btn.addEventListener("click", () => {
      state.batchFilter = p.key;
      renderBatchPanel();
    });
    filterBar.appendChild(btn);
  });

  // Table rows
  const tbody = $("batchTableBody");
  tbody.innerHTML = "";
  b.results.forEach((r, idx) => {
    const rowStratum = r.track_b?.stratum === "gamma" ? "gamma" : "alpha";
    if (state.batchStratumFilter !== "ALL" && rowStratum !== state.batchStratumFilter) return;
    if (state.batchFilter !== "ALL" && r.tier !== state.batchFilter) return;
    const tierMeta = d.tiers[r.tier] || { label: r.tier, cls: "badge-slate" };
    const tr = document.createElement("tr");
    tr.className = `clickable-row${state.selectedBatchRowIdx === idx ? " selected-row" : ""}`;
    const bCls = rowStratum === "gamma" ? "is-gamma" : "is-alpha";
    const bTxt = rowStratum === "gamma" ? "B-γ" : "B-α";
    const wTop = Math.max(0.1, r.track_b.within_stratum_top_percent ?? r.track_b.top_percent).toFixed(1);
    tr.innerHTML = `
      <td class="mono">${escapeHtml(r.query_id || `Q${idx + 1}`)}</td>
      <td class="mono"><strong>${escapeHtml(r.structure.compact_label)}</strong></td>
      <td><span class="branch-chip mono ${bCls}">${bTxt}</span></td>
      <td><span class="tier-badge ${tierMeta.cls}">${escapeHtml(tierMeta.label)}</span></td>
      <td class="mono">${r.track_a.casr_prob.toFixed(3)}</td>
      <td><span class="traffic-dot dot-${r.track_a.ad_light}" style="display:inline-block;margin-right:5px;"></span><span class="mono">${r.track_a.ad_tanimoto.toFixed(2)}</span></td>
      <td class="mono">Top ${Math.max(0.1, r.track_b.top_percent).toFixed(1)}%${rowStratum === "gamma" ? ` <small style="color:var(--text-muted)">(γ:${wTop}%)</small>` : ""}</td>
    `;
    tr.addEventListener("click", () => selectBatchRow(idx));
    tbody.appendChild(tr);
  });

  const errBox = $("batchErrorBox");
  if (b.errors && b.errors.length > 0) {
    errBox.classList.remove("hidden");
    errBox.innerHTML = b.errors
      .slice(0, 8)
      .map((e) => `Row ${e.row} (${escapeHtml(e.query_id)}): ${escapeHtml(e.error)}`)
      .join("<br/>");
  } else {
    errBox.classList.add("hidden");
  }
}

async function selectBatchRow(idx) {
  const r = state.batchData?.results?.[idx];
  if (!r) return;
  state.selectedBatchRowIdx = idx;
  renderBatchPanel();

  // Fetch full prediction with 2D SVG for the selected row
  const s = r.structure;
  const payload = s.input_mode === "sequence" && s.residues
    ? {
        mode: "sequence",
        sequence: s.residues,
        gamma_sites: s.gamma_sites,
        d_sites: s.d_sites,
        include_svg: true,
      }
    : {
        mode: "smiles",
        smiles: s.isomeric_smiles,
        label: r.query_id || s.compact_label,
        include_svg: true,
      };
  await runSinglePrediction({ overridePayload: payload, skipHistory: true });
}

async function exportResults(results, format) {
  if (!results || results.length === 0) return;
  try {
    const resp = await fetch("/api/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ format, results }),
    });
    if (!resp.ok) return;
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = format === "csv" ? "KokumiLei_predictions.csv" : "KokumiLei_predictions.xlsx";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  } catch (err) {
    console.error(err);
  }
}

/* ==================== HISTORY RAIL (localStorage) ==================== */
function loadHistory() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    state.history = raw ? JSON.parse(raw) : [];
  } catch {
    state.history = [];
  }
  renderHistoryList();
}

function saveHistory() {
  try {
    // Store compact predictions without giant SVG payloads to keep localStorage fast & small
    const compact = state.history.slice(0, MAX_HISTORY).map((h) => ({
      ...h,
      prediction: { ...h.prediction, svg: null },
    }));
    localStorage.setItem(STORAGE_KEY, JSON.stringify(compact));
  } catch {
    // Ignore storage quota errors
  }
}

function addHistoryEntry(pred) {
  const id = `${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
  const smi = pred.structure.isomeric_smiles;
  // Deduplicate identical consecutive/previous molecule by moving it to top
  state.history = state.history.filter((item) => item.prediction.structure.isomeric_smiles !== smi);
  state.history.unshift({
    id,
    ts: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    prediction: pred,
  });
  state.history = state.history.slice(0, MAX_HISTORY);
  state.activeHistoryId = id;
  saveHistory();
  renderHistoryList();
}

function renderHistoryList() {
  const list = $("historyList");
  const d = dict();
  $("historyCount").textContent = String(state.history.length);

  if (state.history.length === 0) {
    list.innerHTML = `<div class="history-empty">${escapeHtml(t("historyEmpty"))}</div>`;
    return;
  }

  list.innerHTML = "";
  state.history.forEach((item) => {
    const p = item.prediction;
    const tierMeta = d.tiers[p.tier] || { label: p.tier, banner: "tier-slate" };
    const dotMap = {
      "tier-green": "dot-green",
      "tier-amber": "dot-amber",
      "tier-orange": "dot-amber",
      "tier-red": "dot-red",
      "tier-blue": "dot-green",
      "tier-slate": "dot-amber",
    };

    const card = document.createElement("div");
    card.className = `history-item${state.activeHistoryId === item.id ? " active-item" : ""}`;
    card.innerHTML = `
      <div class="hist-top">
        <span class="hist-seq" title="${escapeHtml(p.structure.compact_label)}">${escapeHtml(p.structure.compact_label)}</span>
        <button class="hist-del" type="button" title="Delete">×</button>
      </div>
      <div class="hist-tier-dot">
        <span class="traffic-dot ${dotMap[tierMeta.banner] || "dot-amber"}" style="width:7px;height:7px;"></span>
        <span>${escapeHtml(tierMeta.label.split("·")[0].trim())}</span>
        <span style="margin-left:auto;color:var(--text-muted);font-weight:400;">${escapeHtml(item.ts)}</span>
      </div>
      <div class="hist-metrics mono">
        <span>CaSR ${p.track_a.casr_prob.toFixed(2)}</span>
        <span>PU Top ${Math.max(0.1, p.track_b.top_percent).toFixed(1)}%</span>
      </div>
    `;

    card.querySelector(".hist-del").addEventListener("click", (e) => {
      e.stopPropagation();
      state.history = state.history.filter((h) => h.id !== item.id);
      saveHistory();
      renderHistoryList();
    });

    card.addEventListener("click", async () => {
      state.activeHistoryId = item.id;
      renderHistoryList();
      const s = p.structure;
      // Restore left input builder state
      if (s.input_mode === "sequence" && s.residues) {
        switchInputMode("sequence");
        $("seqInput").value = s.residues;
        state.explicitGamma = [...s.gamma_sites];
        state.explicitD = [...s.d_sites];
        await runLiveParse();
        await runSinglePrediction({
          overridePayload: {
            mode: "sequence",
            sequence: s.residues,
            gamma_sites: s.gamma_sites,
            d_sites: s.d_sites,
            include_svg: true,
          },
          skipHistory: true,
        });
      } else {
        switchInputMode("smiles");
        $("smilesInput").value = s.isomeric_smiles;
        $("smilesLabelInput").value = s.compact_label;
        await runSinglePrediction({
          overridePayload: {
            mode: "smiles",
            smiles: s.isomeric_smiles,
            label: s.compact_label,
            include_svg: true,
          },
          skipHistory: true,
        });
      }
    });

    list.appendChild(card);
  });
}

/* ==================== PAGES 2 & 3 LOADERS ==================== */
async function loadRoadmap() {
  try {
    const resp = await fetch("/api/conjugate/roadmap");
    if (!resp.ok) return;
    state.roadmapData = await resp.json();
    renderRoadmapPage();
  } catch (err) {
    console.error(err);
  }
}

function renderRoadmapPage() {
  const r = state.roadmapData;
  if (!r) return;
  const isZh = state.lang === "zh";

  $("conjugateAxesGrid").innerHTML = r.design_axes.map((ax) => `
    <div class="card axis-card">
      <h3>${escapeHtml(isZh ? ax.zh : ax.en)}</h3>
      <ul>${(isZh ? ax.items_zh : ax.items_en).map((it) => `<li>${escapeHtml(it)}</li>`).join("")}</ul>
    </div>
  `).join("");

  $("conjugateEndpointsGrid").innerHTML = r.planned_endpoints.map((ep) => `
    <div class="endpoint-tile">
      <div class="endpoint-code">${escapeHtml(ep.code)}</div>
      <div class="endpoint-name">${escapeHtml(isZh ? ep.zh : ep.en)}</div>
    </div>
  `).join("");

  $("conjugateNoteText").textContent = isZh ? r.note_zh : r.note_en;
}

async function loadMethods() {
  try {
    const resp = await fetch("/api/methods");
    if (!resp.ok) return;
    state.methodsData = await resp.json();
    renderMethodsPage();
  } catch (err) {
    console.error(err);
  }
}

function renderMethodsPage() {
  const m = state.methodsData;
  if (!m) return;
  const isZh = state.lang === "zh";

  const a = m.track_a;
  $("methodsTrackAMetrics").innerHTML = [
    ["Outer AP", a.ap.toFixed(3)],
    ["Outer AUROC", a.auroc.toFixed(3)],
    ["MCC", a.mcc.toFixed(3)],
    ["Brier", a.brier.toFixed(3)],
    ["HEK pEC50 ρ", a.pec50_spearman ? a.pec50_spearman.toFixed(3) : "--"],
    [isZh ? "训练集 n" : "Train n", `${a.n_train} (${a.n_active}+/${a.n_inactive}-)`],
  ].map(([k, v]) => `<div class="metric-box"><span>${escapeHtml(k)}</span><strong>${escapeHtml(String(v))}</strong></div>`).join("");

  const b = m.track_b;
  const alphaRhoStr =
    b.alpha_length_rho !== undefined
      ? `${b.alpha_length_rho >= 0 ? "+" : ""}${b.alpha_length_rho.toFixed(2)}`
      : "--";
  $("methodsTrackBMetrics").innerHTML = [
    [isZh ? "去混淆 LOSO" : "Deconf. LOSO", b.overall_auroc.toFixed(3)],
    [isZh ? "B-γ (L≥3 诱饵)" : "B-γ (L≥3 Decoy)", (b.gamma_l3plus_auroc ?? b.gamma_auroc).toFixed(3)],
    [isZh ? "B-α (L≥4 同长)" : "B-α (L≥4 LM)", (b.alpha_l4plus_auroc ?? b.non_gamma_auroc).toFixed(3)],
    [isZh ? "B-α 长度 ρ" : "B-α Length ρ", alphaRhoStr],
    ["EF@10%", `${b.ef_top10pct}×`],
    [isZh ? "未见γ-CaSR+ L≥3" : "Unseen γ-CaSR+ L≥3", `${b.gamma_casr_active_l3_pct ?? b.orthogonal_casr_active_pct}%`],
  ].map(([k, v]) => `<div class="metric-box"><span>${escapeHtml(k)}</span><strong>${escapeHtml(String(v))}</strong></div>`).join("");

  const m3dGrid = $("methods3DMetrics");
  if (m3dGrid) {
    m3dGrid.innerHTML = [
      [isZh ? "外部 n=38 comp2" : "Ext n=38 comp2", "0.729 (p=0.008)"],
      [isZh ? "外部 n=38 comp3" : "Ext n=38 comp3", "0.745 (p=0.005)"],
      [isZh ? "γ-65 级联特异度" : "γ-65 Cascade Spec", "61.8% → 82.4%"],
      [isZh ? "30ns×3 总模拟量" : "30ns×3 Total MD", "84 traj / 2.77 μs"],
      [isZh ? "配对 ΔG+Strain" : "Matched ΔG+Str", "14/15 (p=2.1e-4)"],
      [isZh ? "三层 Balanced 档" : "3-Tier Balanced", "BAcc 0.825 · NPV 91.7%"],
    ].map(([k, v]) => `<div class="metric-box"><span>${escapeHtml(k)}</span><strong>${escapeHtml(String(v))}</strong></div>`).join("");
  }

  const m3dBody = $("md30ThresholdBody");
  if (m3dBody) {
    const tRows = isZh
      ? [
          ["Layer 2 · 冻结连续分 (comp2 / comp3)", "GREEN ≥ +0.50 | AMBER [−0.50, +0.50) | RED < −0.50", "二值级联口径: p_2D ≥ 0.610 & comp3 ≥ 0.0", "基于发现集 γ-27 冻结 μ/σ，消除旧 24 ps 硬阈值外部灵敏度崩塌（5.3%）"],
          ["Layer 3 · 30ns 双锚占据率 (dual_anchor_occ)", "G ≥ 0.90 | A 0.70–0.90 | R < 0.70", "High-Spec: G ≥ 0.95 / R < 0.75 · High-Recall: R < 0.65", "硬脱锚一票否决（0/12 活性 < 0.70，截获 g-EVY、g-dE-V、a-E-dV-G）"],
          ["Layer 3 · 30ns N-端漂移 (nt_rmsd_mean)", "G ≤ 1.35 Å | A 1.35–1.45 | R > 1.45 Å", "High-Spec: G ≤ 1.15 / R > 1.35 · High-Recall: R > 1.50", "正构 L-Trp 头基位点稳定性底线（0/12 活性 > 1.34 Å）"],
          ["Layer 3 · 30ns 张力校正结合能 (ΔG+Strain)", "G ≤ −22.0 | A −22 ~ −12 | R > −12.0 kcal/mol", "High-Spec: G ≤ −24 / R > −15 · High-Recall: R > −10", "克服大芳环原始 MM-GBSA 虚高，14/15 配对悬崖方向一致"],
          ["Layer 3 · 30ns VFT 瓣膜张开 (lobe_open Δ)", "G ≤ +0.45 Å | A 0.45–0.50 | R > +0.50 Å", "High-Spec: G ≤ +0.35 / R > +0.48 · High-Recall: R > +0.55", "捕捉闭态反激活张开悬崖（精准截获 g-EMG、g-EK、a-E-dV-G）"],
          ["Layer 3 · 收敛性漂移 QC (half_drift)", "ΔdG > 5.0 kcal/mol 或 ΔPkt > 0.25 Å → 禁止判绿", "三档通用（自动降级 AMBER + QC_DRIFT_WARN）", "防止未收敛轨迹误拿绿灯（如 g-EV-βAla 漂移 10.51 kcal/mol）"],
          ["Layer 3B · 同母核参比 Δ (SAR Advisory)", "CLIFF_SEVERE: Δ(ΔG+S) ≥ +15 或 Δnt ≥ +0.45 或 Δocc ≤ −0.25", "默认作 SAR 顾问提示；勾选 SAR 严判 / --strict-sar-parent 时升级", "兼顾 g-EVG/g-EV 母核优化与 γ-12 活性中位基线，避免误杀中等活性兄弟肽"],
        ]
      : [
          ["Layer 2 · Frozen Composite (comp2 / comp3)", "GREEN ≥ +0.50 | AMBER [−0.50, +0.50) | RED < −0.50", "Binary cascade: p_2D ≥ 0.610 & comp3 ≥ 0.0", "Frozen γ-27 μ/σ fixes legacy 24 ps hard-cutoff failure (5.3% external sens)"],
          ["Layer 3 · 30ns Dual Anchor Occ", "G ≥ 0.90 | A 0.70–0.90 | R < 0.70", "High-Spec: G ≥ 0.95 / R < 0.75 · High-Recall: R < 0.65", "Hard unbinding veto (0/12 actives < 0.70; catches g-EVY, g-dE-V, a-E-dV-G)"],
          ["Layer 3 · 30ns N-Term RMSD", "G ≤ 1.35 Å | A 1.35–1.45 | R > 1.45 Å", "High-Spec: G ≤ 1.15 / R > 1.35 · High-Recall: R > 1.50", "Orthosteric headgroup retention floor (0/12 actives > 1.34 Å)"],
          ["Layer 3 · 30ns ΔG_MM-GBSA + Strain", "G ≤ −22.0 | A −22 to −12 | R > −12.0 kcal/mol", "High-Spec: G ≤ −24 / R > −15 · High-Recall: R > −10", "Corrects bulky-aromatic raw MM-GBSA bias; 14/15 matched cliffs confirmed"],
          ["Layer 3 · 30ns VFT Lobe Opening Δ", "G ≤ +0.45 Å | A 0.45–0.50 | R > +0.50 Å", "High-Spec: G ≤ +0.35 / R > +0.48 · High-Recall: R > +0.55", "Detects clamshell anti-activation opening (catches g-EMG, g-EK, a-E-dV-G)"],
          ["Layer 3 · Convergence Drift QC", "ΔdG > 5.0 kcal/mol or ΔPkt > 0.25 Å → blocks GREEN", "All profiles (auto-downgrades to AMBER + QC_DRIFT_WARN)", "Prevents unconverged trajectories from false-green pass (e.g. g-EV-βAla)"],
          ["Layer 3B · Matched-Pair SAR Δ", "CLIFF_SEVERE: Δ(ΔG+S) ≥ +15 or Δnt ≥ +0.45 or Δocc ≤ −0.25", "Advisory by default; escalates with Strict SAR / --strict-sar-parent", "Dual-baseline (parent ref + γ-12 active median) avoids false-rejecting moderate actives"],
        ];
    m3dBody.innerHTML = tRows
      .map(([c1, c2, c3, c4]) => `<tr><td><strong>${escapeHtml(c1)}</strong></td><td class="mono">${escapeHtml(c2)}</td><td class="mono">${escapeHtml(c3)}</td><td>${escapeHtml(c4)}</td></tr>`)
      .join("");
  }

  const rules = isZh
    ? [
        ["🟢 域内高可信", "Tanimoto ≥ 0.55 且残基长度 ≤ 5", "Track A 受体概率与定量 HEK-293 pEC50 可信度高，可与 Track B 联合划定 Tier 1"],
        ["🟡 边界相似", "0.40 ≤ Tanimoto < 0.55 且长度 ≤ 5", "存在一定骨架外推，不纳入严格 Tier 1；若 CaSR ≥ 0.80 则归入边界先导档（Tier 2 · Borderline AD）"],
        ["🔴 超出适用域", "Tanimoto < 0.40 或长度 > 5", "Track A 仅作提示（隐藏定量 pEC50），长肽/新修饰肽优先依据 Track B 感官排序"],
        ["Tier 1 双轨高优", "感官 PU Top 15% + 域内 + CaSR ≥ 0.65", "最高优先级推荐合成与感官/受体验证"],
        ["Tier 2 边界机制先导", "边界相似（黄灯）+ 长度 ≤ 5 + CaSR ≥ 0.80", "高于 SVM-571 远端基线（~0.775）的新骨架短肽线索，避免硬阈值悬崖漏检，建议谨慎验证"],
        ["Hold 隔离项", "命中实测 hCaSR 无活性或跨体系冲突", "显式隔离以防误推，需先澄清感官终点"],
      ]
    : [
        ["🟢 In-Domain", "Tanimoto ≥ 0.55 & length ≤ 5 aa", "High Track A confidence (probability + HEK-293 pEC50); eligible for Dual-Track Tier 1"],
        ["🟡 Borderline", "0.40 ≤ Tanimoto < 0.55 & length ≤ 5 aa", "Moderate structural novelty; excluded from strict Tier 1, promoted to Borderline AD Lead if CaSR ≥ 0.80"],
        ["🔴 Out-of-Domain", "Tanimoto < 0.40 or length > 5 aa", "Do not extrapolate Track A (pEC50 suppressed); prioritize Track B sensory ranking"],
        ["Tier 1 High Priority", "Sensory Top 15% + In-Domain + CaSR ≥ 0.65", "Top-priority experimental synthesis & validation lead"],
        ["Tier 2 Borderline Lead", "Borderline AD (amber) + len ≤ 5 + CaSR ≥ 0.80", "High-probability novel-scaffold short peptide above SVM-571 far-field baseline (~0.775); verify cautiously"],
        ["Hold / Conflict", "Matches experimental CaSR-inactive or conflict", "Explicitly isolated pending sensory clarification"],
      ];

  $("adRulesBody").innerHTML = rules
    .map(([a1, a2, a3]) => `<tr><td><strong>${escapeHtml(a1)}</strong></td><td class="mono">${escapeHtml(a2)}</td><td>${escapeHtml(a3)}</td></tr>`)
    .join("");
}

/* ==================== UTILITIES & EVENT WIRING ==================== */
function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function initEvents() {
  // Multi-page nav
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchPage(btn.dataset.page));
  });

  // Language toggle
  $("btnLangZh").addEventListener("click", () => {
    state.lang = "zh";
    localStorage.setItem(LANG_KEY, "zh");
    applyLanguage();
  });
  $("btnLangEn").addEventListener("click", () => {
    state.lang = "en";
    localStorage.setItem(LANG_KEY, "en");
    applyLanguage();
  });

  // Mode switch
  $("modeSeqBtn").addEventListener("click", () => switchInputMode("sequence"));
  $("modeSmiBtn").addEventListener("click", () => switchInputMode("smiles"));

  // Sequence text typing resets explicit pill overrides so shorthand like γ-EVG syncs cleanly
  $("seqInput").addEventListener("input", () => {
    state.explicitGamma = null;
    state.explicitD = null;
    scheduleLiveParse();
  });

  $("btnClearSeq").addEventListener("click", () => {
    $("seqInput").value = "";
    state.explicitGamma = null;
    state.explicitD = null;
    runLiveParse();
    $("seqInput").focus();
  });

  // Pill quick actions
  $("btnAllAlpha").addEventListener("click", () => {
    if (!state.parsed) return;
    state.explicitGamma = [];
    state.explicitD = [...state.parsed.d_sites];
    runLiveParse();
  });
  $("btnNtermGamma").addEventListener("click", () => {
    if (!state.parsed) return;
    const set = new Set(state.parsed.gamma_sites);
    if (state.parsed.gamma_eligible_sites.includes(1)) set.add(1);
    state.explicitGamma = Array.from(set).sort((a, b) => a - b);
    state.explicitD = [...state.parsed.d_sites];
    runLiveParse();
  });
  $("btnAllL").addEventListener("click", () => {
    if (!state.parsed) return;
    state.explicitD = [];
    state.explicitGamma = [...state.parsed.gamma_sites];
    runLiveParse();
  });

  // Nonstandard residue quick chips
  document.querySelectorAll("[data-insert]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tok = btn.getAttribute("data-insert");
      $("seqInput").value = ($("seqInput").value.trim() || "γ-E") + tok;
      state.explicitGamma = state.parsed ? [...state.parsed.gamma_sites] : null;
      state.explicitD = state.parsed ? [...state.parsed.d_sites] : null;
      runLiveParse();
    });
  });

  // Curated benchmark example buttons
  document.querySelectorAll(".example-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      switchInputMode("sequence");
      const seq = btn.dataset.seq;
      const g = btn.dataset.gamma ? btn.dataset.gamma.split(",").map(Number) : [];
      const d = btn.dataset.d ? btn.dataset.d.split(",").map(Number) : [];
      $("seqInput").value = seq;
      state.explicitGamma = g;
      state.explicitD = d;
      await runLiveParse();
      await runSinglePrediction();
    });
  });

  // Sample glycosylated SMILES
  $("btnSampleGlyco").addEventListener("click", () => {
    $("smilesLabelInput").value = "N-Glc-γ-EVG";
    $("smilesInput").value = SAMPLE_GLYCO_SMILES;
  });

  // Jump from Roadmap page to SMILES test
  $("btnTryGlycoNow").addEventListener("click", async () => {
    switchPage("predict");
    switchInputMode("smiles");
    $("smilesLabelInput").value = "N-Glc-γ-EVG";
    $("smilesInput").value = SAMPLE_GLYCO_SMILES;
    await runSinglePrediction();
  });

  // Jump from Page 01 Scorecard straight to Page 02 3D Physical Filter
  const btn3dJump = $("btnSendTo3d");
  if (btn3dJump) {
    btn3dJump.addEventListener("click", async () => {
      if (!state.currentPrediction) return;
      switchPage("structure3d");
      if (window.Structure3DUI) {
        await window.Structure3DUI.receiveFromPredict(state.currentPrediction);
      }
    });
  }

  // Jump from Page 01 Batch Screening Table straight to Page 02 3D Batch Funnel (Plan D, capped at 100)
  const btn3dBatchJump = $("btnSendBatchTo3d");
  if (btn3dBatchJump) {
    btn3dBatchJump.addEventListener("click", async () => {
      const results = state.batchData?.results || [];
      if (!results.length) return;
      const filtered = results.filter((r) => {
        const rowStratum = r.track_b?.stratum === "gamma" ? "gamma" : "alpha";
        if (state.batchStratumFilter !== "ALL" && rowStratum !== state.batchStratumFilter) return false;
        if (state.batchFilter !== "ALL" && r.tier !== state.batchFilter) return false;
        return Boolean(r.structure?.isomeric_smiles);
      });
      if (!filtered.length) {
        showToast(state.lang === "zh" ? "当前筛选条件下暂无可送入 3D 的候选肽" : "No filtered peptides available to send to 3D.");
        return;
      }
      const tierRank = {
        Tier1_DualTrack_HighPriority: 1,
        Confirmed_Sensory_Positive: 2,
        Tier2_CaSR_High_MechanismLead: 3,
        Tier2_SensoryPU_High_CheckCaSR: 4,
        Tier2_BorderlineAD_CaSR_Lead: 5,
        Tier3_LowerPriority: 6,
      };
      const sorted = [...filtered].sort((a, b) => (tierRank[a.tier] || 9) - (tierRank[b.tier] || 9));
      const capped = sorted.slice(0, 100);
      if (sorted.length > 100) {
        showToast(
          state.lang === "zh"
            ? `已按优先级截取前 100 条（原 ${sorted.length} 条）送入 3D 物理滤网`
            : `Sent top 100 priority leads (out of ${sorted.length}) to 3D Physical Filter`
        );
      } else {
        showToast(
          state.lang === "zh"
            ? `已将 ${capped.length} 条双轨筛选候选送入 3D 物理滤网排雷`
            : `Sent ${capped.length} Dual-Track candidates to 3D Physical Filter`
        );
      }
      const payloadItems = capped.map((r, idx) => ({
        query_id: r.query_id || `DT${idx + 1}`,
        label: r.structure.compact_label,
        sequence: r.structure.residues || r.structure.compact_label,
        smiles: r.structure.isomeric_smiles,
      }));
      switchPage("structure3d");
      if (window.Structure3DUI && window.Structure3DUI.receiveBatchFromPredict) {
        await window.Structure3DUI.receiveBatchFromPredict(payloadItems);
      }
    });
  }

  // Predict CTA + Ctrl+Enter shortcut
  $("btnPredict").addEventListener("click", () => runSinglePrediction());
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && state.page === "predict") {
      runSinglePrediction();
    }
  });

  // SVG download & SMILES copy
  $("btnDownloadSvg").addEventListener("click", () => {
    if (!state.currentPrediction?.svg) return;
    const blob = new Blob([state.currentPrediction.svg], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const safeName = (state.currentPrediction.structure.compact_label || "peptide").replace(/[^A-Za-z0-9_-]+/g, "_");
    a.href = url;
    a.download = `${safeName}_2D.svg`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    showToast(t("toastDownloadedSvg"));
  });

  $("btnCopySmiles").addEventListener("click", async () => {
    const smi = state.currentPrediction?.structure?.isomeric_smiles;
    if (!smi) return;
    await navigator.clipboard.writeText(smi);
    showToast(t("toastCopiedSmiles"));
  });

  $("btnCopyBibtex").addEventListener("click", async () => {
    await navigator.clipboard.writeText($("bibtexBlock").textContent);
    showToast(t("toastCopiedBibtex"));
  });

  // History controls
  $("btnToggleHistory").addEventListener("click", () => {
    const grid = $("workbenchGrid");
    const collapsed = grid.classList.toggle("history-collapsed");
    $("btnToggleHistory").textContent = collapsed ? "«" : "»";
  });

  $("btnClearHistory").addEventListener("click", () => {
    state.history = [];
    state.activeHistoryId = null;
    saveHistory();
    renderHistoryList();
    showToast(t("toastHistoryCleared"));
  });

  $("btnExportHistory").addEventListener("click", () => {
    if (!state.history.length) return;
    exportResults(
      state.history.map((h, idx) => ({ ...h.prediction, query_id: `H${idx + 1}` })),
      "csv"
    );
  });

  initBatchHandlers();
}

/* ==================== BOOTSTRAP ==================== */
async function bootstrap() {
  initEvents();
  loadHistory();
  applyLanguage();
  await runLiveParse();
  // Auto-run initial benchmark reference (γ-EVG) so users immediately see a rich scorecard on first load
  await runSinglePrediction({ skipHistory: true });
}

document.addEventListener("DOMContentLoaded", bootstrap);
