/* Bilingual ZH / EN dictionary for KokumiLei */

window.KOKUMILEI_I18N = {
  zh: {
    brandSub: "双轨 Kokumi 肽预测服务器 · hCaSR 机制 + 人体感官 PU + 3D 物理滤网",
    navPredict: "母肽双轨预测",
    navStructure3d: "3D 物理滤网",
    navConjugate: "基团修饰预测",
    navMethods: "方法与模型",
    badgeSoon: "规划中",
    btnSendTo3d: "3D 物理复核 →",

    inputTitle: "肽序列输入与位点辅助",
    modeSequence: "肽序列",
    seqLabel: "输入序列（支持单字母、三字母及 γ-/D- 简写）",
    pillEditorTitle: "残基位点辅助（点选 γ / D）",
    btnAllAlpha: "全 α",
    btnNtermGamma: "N端 γ",
    btnResetL: "全 L",
    nonstdLabel: "插入常见非标准残基",
    examplesLabel: "科研对照示例",
    exPosRef: "阳性参考",
    exAlphaCtrl: "α-异构对照",
    exTier1: "高优候选",
    exLongNonGamma: "非γ长肽",
    exCondNeg: "条件阴性",

    smilesNameLabel: "分子名称（选填）",
    smilesFieldLabel: "异构体 SMILES（支持糖基化、酰化及任意修饰肽）",
    btnSampleGlyco: "载入 N-葡萄糖基 γ-EVG 示例",
    btnRunPredict: "运行双轨预测",
    runningPredict: "正在计算双轨特征与模型...",

    batchTitle: "批量文件预测",
    batchDesc: "自动识别 sequence / residues、gamma_sites、d_sites 与 smiles 列（单次最多 500 条）。",
    dropText: "点击选择或拖拽文件到此处",
    btnRunBatch: "开始批量预测",
    runningBatch: "正在批量推理...",
    dlCsvTemplate: "下载 CSV 模板",
    batchResultTitle: "批量筛选结果",
    exportXlsx: "导出 Excel",
    exportCsv: "导出 CSV",
    thId: "编号",
    thPeptide: "肽结构",
    thBranch: "肽型分支",
    thTier: "综合评级",
    thCasr: "CaSR 概率",
    thAd: "适用域",
    thPu: "感官 PU 分位",
    allTiers: "全部",
    stratumAll: "全部肽型",
    stratumGamma: "γ-肽 (B-γ)",
    stratumAlpha: "α-肽 (B-α)",

    emptyTitle: "准备就绪 · 等待双轨预测",
    emptyDesc: "在左侧输入肽序列或切换残基 γ-Glu / D-构型位点，点击「运行双轨预测」即可生成 2D 分子结构与双轨评估评分卡。",
    mol2dTitle: "2D 分子结构",
    btnDownloadSvg: "下载 SVG",
    btnCopySmiles: "复制 SMILES",
    gammaLegendText: "浅蓝高亮区域为检测到的 γ-谷氨酰连接片段",
    trackATitle: "hCaSR 受体激活预测 (RBF-SVM · 571d)",
    trackBTitle: "人体感官解耦双层 PU 排序 (B-γ / B-α)",
    cutoff065: "参考阈值 0.65",
    cutoffTop15: "Top 15% 线",
    puRawLabel: "PU 原始得分",
    withinStratumLabel: "同肽型池内排名",
    sensorySimLabel: "同层感官阳性相似度",
    techDetailsTitle: "展开结构解析与物化描述符详情",

    historyTitle: "历史记录",
    exportShort: "导出",
    clearShort: "清空",
    historyEmpty: "暂无预测记录。运行预测后会自动保存在本地浏览器中。",

    metaFormula: "分子式",
    metaMw: "分子量 (Da)",
    metaHeavy: "重原子数",
    metaLen: "残基长度",
    metaGamma: "γ-键位点",
    metaD: "D-构型位点",
    noneVal: "无",
    oodLenNotice: "长度 > 5 aa：Track A 将标为超域（仍输出 Track B 感官排序）",
    inDomainLenNotice: "长度 ≤ 5 aa：处于 Track A hCaSR 典型建模长度范围",

    tiers: {
      Tier1_DualTrack_HighPriority: {
        label: "Tier 1 · 双轨高优先",
        cls: "badge-green",
        banner: "tier-green",
        rationale: "人体感官 PU 位列前 15% 且处于 hCaSR 适用域内的高概率活性候选，建议优先开展合成与验证。"
      },
      Tier2_SensoryPU_High_CheckCaSR: {
        label: "Tier 2 · 感官高分（待查受体）",
        cls: "badge-blue",
        banner: "tier-blue",
        rationale: "人体感官 PU 排名前 15%，但 Track A 概率中等或超出 hCaSR 适用域（如长肽/新骨架），建议以感官为主导复核。"
      },
      Tier2_CaSR_High_MechanismLead: {
        label: "Tier 2 · CaSR 机制先导",
        cls: "badge-amber",
        banner: "tier-amber",
        rationale: "处于 hCaSR 适用域内且预测激活概率 ≥ 0.65，具备较强受体机制线索，建议验证人体感官厚味终点。"
      },
      Tier2_BorderlineAD_CaSR_Lead: {
        label: "Tier 2 · 边界适用域 CaSR 先导",
        cls: "badge-orange",
        banner: "tier-orange",
        rationale: "处于 hCaSR 边界相似区（0.40 ≤ Tanimoto < 0.55，长度 ≤ 5 aa）但预测激活概率 ≥ 0.80（显著高于远端基线 ~0.775），存在一定新骨架外推风险，建议作为次级机制线索谨慎验证。"
      },
      Tier3_LowerPriority: {
        label: "Tier 3 · 较低优先",
        cls: "badge-slate",
        banner: "tier-slate",
        rationale: "未同时达到双轨高优阈值，可作为对照或次级筛选序列。"
      },
      Hold_CaSR_Inactive_or_Conflict: {
        label: "Hold · 实测无活性或存在冲突",
        cls: "badge-red",
        banner: "tier-red",
        rationale: "命中审计库中实测 hCaSR 无活性或跨体系冲突记录，在未明确感官终点前不建议优先投入。"
      },
      Confirmed_Sensory_Positive: {
        label: "已核参考 · 人体感官阳性",
        cls: "badge-green",
        banner: "tier-green",
        rationale: "该分子精确命中全文核实的人体感官 kokumi 阳性文献记录（下方仍保留模型原始双轨输出供比对）。"
      },
      Confirmed_Sensory_Cond_Negative: {
        label: "已核参考 · 条件性感官阴性",
        cls: "badge-red",
        banner: "tier-red",
        rationale: "该分子命中全文核实的条件性无 kokumi 感官记录（留出审计对照），请注意单剂量与基质掩盖条件。"
      }
    },

    adStatus: {
      in_casr_training_data: {
        label: "域内 · 命中 hCaSR 实测库",
        explain: "该异构体存在于 Track A 实测训练集中（Tanimoto = 1.00），受体预测具有直接结构参照。"
      },
      in_domain: {
        label: "域内高可信（In-Domain）",
        explain: "满足 Tanimoto ≥ 0.55 且长度 ≤ 5 aa，与已知 hCaSR 实测肽化学空间高度覆盖。"
      },
      borderline_similarity: {
        label: "边界相似（谨慎参考）",
        explain: "长度符合范围，但最高手性 Morgan Tanimoto 介于 0.40–0.55，存在一定骨架外推风险。"
      },
      out_of_domain_length: {
        label: "超出 hCaSR 适用域（长度 > 5）",
        explain: "Track A 实测集几乎全部为 2–5 肽，长肽的 hCaSR 概率仅供参考，建议主要依据 Track B 感官排序。"
      },
      out_of_domain_similarity: {
        label: "超出 hCaSR 适用域（低结构相似）",
        explain: "最高 Tanimoto < 0.40，与现有 hCaSR 实测化学空间差异显著，切勿盲目外推受体概率。"
      }
    },

    evidence: {
      confirmed_sensory_positive: "文献库命中：全文人体感官阳性",
      conditional_sensory_negative: "文献库命中：条件性感官阴性",
      casr_active_tested: "文献库命中：实测 hCaSR 活性（感官待核）",
      casr_inactive_tested: "文献库命中：实测 hCaSR 无活性",
      inter_assay_casr_conflict: "文献库命中：hCaSR 跨体系冲突",
      abstract_or_patent_unverified: "文献库命中：摘要/专利线索（全文待核）",
      unlabeled_library_member: "文献库命中：未标注背景/候选库成员"
    },

    roadmapPill: "v0.2 模块架构预留 · 糖基化与其他基团修饰",
    conjTitle: "修饰肽（糖基化 / 酚酸 / 酰基等）厚味变化与多活性预测",
    conjLead: "本页面预留为未来基团偶联与修饰肽专属工作台。系统将以规范手性 Isomeric SMILES 与 InChIKey 为唯一主键，显式区分肽端接入位置、基团端点及开闭环构型，评估修饰后的 ΔCaSR、ΔKokumi 与新增生物活性。",
    btnTryGlycoNow: "在当前双轨工作台中用 SMILES 试测糖基化肽 →",
    conjAxesTitle: "三大核心化学建模维度",
    conjEndpointsTitle: "规划预测终点（配对 Δ 变化 + 新增功能活性）",
    conjNoteTitle: "架构扩展说明",

    methodsTitle: "双轨建模框架、验证基准与适用边界",
    methodsLead: "KokumiLei 将「hCaSR 受体激活机理（Track A，含二元分类 + 定量 HEK-293 pEC50）」与「人体感官厚味解耦双层 PU 排序（Track B：B-γ / B-α 自动路由）」严格分离，共享 SMILES 原生 571 维特征（23 维 RDKit 理化与官能团 SMARTS + 36 维位置感知肽骨架特征 + 512 维手性 Morgan 指纹）及 Tanimoto 适用域门控。",
    mTrackATitle: "纯实测 hCaSR 活性模型（RBF-SVM 571d + HEK-293 pEC50）",
    mTrackADesc: "基于 114 个无跨体系冲突的实测 hCaSR 化学体（80 阳性 / 34 阴性，101 个序列组），5×4 嵌套分组交叉验证达到 AP=0.903 / AUROC=0.857 / Brier=0.131 / MCC=0.604；纯 L-异构体 AUROC=0.829；并附带基于 36 条统一 HEK-293 定量 EC50 肽的 ExtraTrees (phys_pos_59) 回归支线（GroupKFold Spearman ρ=0.745, R²=0.469, MAE=0.666，仅在域内绿灯展示）。",
    mTrackBTitle: "人体感官解耦双层 PU 排序（B-γ + B-α）",
    mTrackBDesc: "基于跨 19 项研究的 90 条全文核实人体感官阳性与 935 条未标注背景肽，按 SMILES 原生 γ-Glu 基序自动解耦为 B-γ（phys_pos_59）与 B-α（physchem_23）双支线（另留出 5 项研究的 12 条条件感官阴性做零伪阴性审计）。19 研究 LOSO 全集 PU-AUROC=0.795（EF@10%=6.0×，γ-肽 0.972，非 γ 肽跃升至 0.583），α-层零伪阴性实测 AUROC 达 0.759（p=0.0082），正交盲验未见 CaSR 活性中位分位达 94.7%。",
    adRuleTitle: "适用域（Applicability Domain）与分级门控标准",
    thRuleItem: "分级 / 状态",
    thRuleCond: "判定条件",
    thRuleGuide: "实验建议",
    citeTitle: "使用边界与引用说明",
    copyBibtex: "复制引用",
    limitationsText: "局限提示：Track A 训练集以 2–5 肽为主，长度 > 5 或 Tanimoto < 0.55 的肽会自动触发适用域红/黄警示，请勿盲目外推受体概率；人体感官阴性样本仍稀缺，任何高优先候选均应经感官评价或 hCaSR 细胞实验复核。",
    footerLeft: "KokumiLei · SMILES 原生双轨 Kokumi 肽预测服务器",

    toastCopiedSmiles: "已复制标准化 SMILES",
    toastCopiedBibtex: "已复制 BibTeX 引用",
    toastDownloadedSvg: "已下载 2D 分子结构 SVG",
    toastHistoryCleared: "已清空历史记录",

    s3dTitle: "3D 对接与物理滤网控制面板",
    s3dSub: "P1 刚性基准 + P1.5 N-端锚定与显式水 MD 悬崖拦截",
    s3dSeqLabel: "肽序列（支持 γ-/D- 简写及非标准残基）",
    s3dSmiLabel: "异构体 SMILES（支持任意修饰/糖基化肽）",
    s3dPresetLabel: "悬崖对照快捷示例（点击秒查或重算）",
    s3dStageLabel: "选择物理滤网深度",
    s3dStageAName: "Stage A · N-端锚定快速滤网",
    s3dStageADesc: "全环境可用（~5–15 秒）：双受体 5K5S/7M3G Cβ 对齐 + 构象内应变 + 锚定打分",
    s3dStageBName: "Stage A + B · GPU 显式水 MD 深度滤网",
    s3dStageBDesc: "本地 GPU 解锁（~75 秒异步）：TIP3P 显式水诱导契合 + 口袋畸变 + 末端漂移 + 4 分量 MM-GBSA",
    s3dPreferCache: "命中 28 条预计算悬崖库时优先秒载（取消勾选可强制实时重算）",
    s3dUseVina: "启用本地 AutoDock Vina 锚定局部打分",
    s3dRunBtn: "运行 3D 物理滤网",
    s3dRunningBtn: "正在后台执行 3D 物理模拟...",
    s3dEmptyTitle: "选择左侧示例、输入任意肽，或点击下方 28 肽悬崖库行立即查看 3D 复合物",
    s3dEmptyDesc: "针对 2D 机器学习最难分辨的位阻、骨架、手性与去溶剂化活性悬崖，通过 N-端头基锚定与显式水诱导契合 MD 进行送样前四灯物理排雷。",
    s3dViewerTitle: "hCaSR 5K5S VFT 正构口袋 3D 交互复合物视图",
    s3dBtnReset: "重置视角",
    s3dBtnSurface: "切换口袋表面",
    s3dBtnTrp: "L-Trp 锚点参考",
    s3dBtnLabels: "锚定残基标签",
    s3dBtnDlPdb: "下载复合物 PDB",
    s3dBtnDlSdf: "下载配体 SDF",
    s3dWaterShell: "💧 口袋水壳",
    s3dWaterBox: "🧊 完整水盒+离子",
    s3dWaterOff: "隐藏水",
    s3dBtnHbonds: "氢键/水桥",
    s3dUpgradeMdBtn: "💧 运行 Stage B 显式水 MD",
    s3dAnalyticsTitle: "MD 演化曲线与水桥明细",
    s3dChartTabWater: "显式水 / 稳定性",
    s3dChartTabEnergy: "MM-GBSA / 张开度",
    s3dChartWaterTitle: "口袋显式水与水桥动态演化 (0–24 ps)",
    s3dChartRmsdTitle: "VFT 口袋畸变与 N-端锚定漂移 (0–24 ps)",
    s3dChartClickHint: "点击时间点可跳转帧",
    s3dLibTitle: "预计算 3D 基准库检索（点击 28 肽行瞬间加载 3D 复合物）",
    s3dTabP15: "P1.5 悬崖肽深度库 (28)",
    s3dTabP1: "P1 全库刚性对接表 (114)",
    s3dSearchPh: "按编号、序列或悬崖类型筛选...",
    s3dLegendText: "青色棍状：5K5S 关键锚定残基 (Thr145/Ser147/Ala168/Ser170/Tyr218/Glu297) · 灰细线：共晶 L-Trp 参考 · 彩色球棍：当前配体"
  },

  en: {
    brandSub: "Dual-Track Kokumi Peptide Server · hCaSR + Sensory PU + 3D Physical Filter",
    navPredict: "Dual-Track Predict",
    navStructure3d: "3D Physical Filter",
    navConjugate: "Modified Peptides",
    navMethods: "Methods & AD",
    badgeSoon: "Roadmap",
    btnSendTo3d: "3D Physical Audit →",

    inputTitle: "Peptide Sequence Builder",
    modeSequence: "Sequence",
    seqLabel: "Sequence (1-letter, 3-letter, or γ-/D- shorthand)",
    pillEditorTitle: "Residue Helper (toggle γ / D)",
    btnAllAlpha: "All α",
    btnNtermGamma: "N-term γ",
    btnResetL: "All L",
    nonstdLabel: "Insert Nonstandard Residue",
    examplesLabel: "Curated Benchmark Examples",
    exPosRef: "Pos Ref",
    exAlphaCtrl: "α-Isomer",
    exTier1: "Tier 1 Lead",
    exLongNonGamma: "Non-γ Long",
    exCondNeg: "Cond. Neg",

    smilesNameLabel: "Molecule Name (optional)",
    smilesFieldLabel: "Isomeric SMILES (supports glycosylated or modified peptides)",
    btnSampleGlyco: "Load N-Glucosylated γ-EVG Example",
    btnRunPredict: "Run Dual-Track Prediction",
    runningPredict: "Computing features & dual-track scores...",

    batchTitle: "Batch File Screening",
    batchDesc: "Auto-detects sequence/residues, gamma_sites, d_sites, and smiles columns (max 500 rows).",
    dropText: "Click to browse or drag & drop file here",
    btnRunBatch: "Run Batch Screening",
    runningBatch: "Running batch inference...",
    dlCsvTemplate: "CSV Template",
    batchResultTitle: "Batch Screening Results",
    exportXlsx: "Export Excel",
    exportCsv: "Export CSV",
    thId: "ID",
    thPeptide: "Peptide",
    thBranch: "Stratum",
    thTier: "Priority Tier",
    thCasr: "CaSR Prob",
    thAd: "AD Status",
    thPu: "Sensory PU",
    allTiers: "All",
    stratumAll: "All Strata",
    stratumGamma: "γ-Peptides (B-γ)",
    stratumAlpha: "α-Peptides (B-α)",

    emptyTitle: "Ready for Dual-Track Prediction",
    emptyDesc: "Enter a peptide sequence on the left or toggle residue γ-Glu / D-sites, then click Run Dual-Track Prediction to inspect the 2D structure and dual-track scorecard.",
    mol2dTitle: "2D Molecular Structure",
    btnDownloadSvg: "Download SVG",
    btnCopySmiles: "Copy SMILES",
    gammaLegendText: "Soft navy highlight marks detected γ-glutamyl linkage motif",
    trackATitle: "hCaSR Receptor Activation (RBF-SVM · 571d)",
    trackBTitle: "Decoupled Dual-Stratum Sensory PU (B-γ / B-α)",
    cutoff065: "Cutoff 0.65",
    cutoffTop15: "Top 15% Line",
    puRawLabel: "Raw PU Score",
    withinStratumLabel: "Within-Stratum Rank",
    sensorySimLabel: "Same-Stratum Sensory Sim.",
    techDetailsTitle: "Expand Structure & Physicochemical Descriptor Details",

    historyTitle: "History",
    exportShort: "Export",
    clearShort: "Clear",
    historyEmpty: "No predictions yet. Single predictions are saved locally in your browser.",

    metaFormula: "Formula",
    metaMw: "MW (Da)",
    metaHeavy: "Heavy Atoms",
    metaLen: "Length",
    metaGamma: "γ-Sites",
    metaD: "D-Sites",
    noneVal: "None",
    oodLenNotice: "Length > 5 aa: Track A flagged Out-of-Domain (rely primarily on Track B)",
    inDomainLenNotice: "Length ≤ 5 aa: within typical Track A hCaSR modeling range",

    tiers: {
      Tier1_DualTrack_HighPriority: {
        label: "Tier 1 · Dual-Track High Priority",
        cls: "badge-green",
        banner: "tier-green",
        rationale: "Top-15% human sensory PU rank combined with high in-domain hCaSR probability (≥ 0.65). Recommended for priority validation."
      },
      Tier2_SensoryPU_High_CheckCaSR: {
        label: "Tier 2 · High Sensory PU (Check CaSR)",
        cls: "badge-blue",
        banner: "tier-blue",
        rationale: "Top-15% sensory PU rank, while Track A is out-of-domain (e.g., long non-γ peptide) or moderate. Prioritize sensory verification."
      },
      Tier2_CaSR_High_MechanismLead: {
        label: "Tier 2 · CaSR Mechanism Lead",
        cls: "badge-amber",
        banner: "tier-amber",
        rationale: "High in-domain hCaSR probability (≥ 0.65) providing a receptor mechanism lead; verify human sensory kokumi endpoint."
      },
      Tier2_BorderlineAD_CaSR_Lead: {
        label: "Tier 2 · Borderline AD CaSR Lead",
        cls: "badge-orange",
        banner: "tier-orange",
        rationale: "High hCaSR probability (≥ 0.80, clearly above far-field baseline ~0.775) in the borderline AD band (0.40 ≤ Tanimoto < 0.55, len ≤ 5 aa). Promising novel-scaffold lead; verify cautiously."
      },
      Tier3_LowerPriority: {
        label: "Tier 3 · Lower Priority",
        cls: "badge-slate",
        banner: "tier-slate",
        rationale: "Below primary Track A and Track B prioritization cutoffs."
      },
      Hold_CaSR_Inactive_or_Conflict: {
        label: "Hold · CaSR Inactive or Conflict",
        cls: "badge-red",
        banner: "tier-red",
        rationale: "Matches an experimentally hCaSR-inactive or inter-assay conflicting record in the audited registry."
      },
      Confirmed_Sensory_Positive: {
        label: "Curated Ref · Confirmed Sensory Positive",
        cls: "badge-green",
        banner: "tier-green",
        rationale: "Exact match to a full-text confirmed human sensory kokumi positive (model scores retained below for reference)."
      },
      Confirmed_Sensory_Cond_Negative: {
        label: "Curated Ref · Conditional Sensory Negative",
        cls: "badge-red",
        banner: "tier-red",
        rationale: "Exact match to a full-text conditional no-kokumi record (held-out audit negative; note dose and matrix caveats)."
      }
    },

    adStatus: {
      in_casr_training_data: {
        label: "In-Domain · In hCaSR Training Set",
        explain: "Exact isomeric match in the curated Track A hCaSR assay dataset (Tanimoto = 1.00)."
      },
      in_domain: {
        label: "In-Domain (High Confidence)",
        explain: "Satisfies Tanimoto ≥ 0.55 and residue length ≤ 5 aa relative to experimental hCaSR peptides."
      },
      borderline_similarity: {
        label: "Borderline Similarity (Caution)",
        explain: "Length is within range, but max chiral Morgan Tanimoto lies in 0.40–0.55; treat receptor probability cautiously."
      },
      out_of_domain_length: {
        label: "Out-of-Domain (Length > 5 aa)",
        explain: "Track A hCaSR assays cover 2–5 aa peptides; do not extrapolate receptor probability to long peptides—use Track B."
      },
      out_of_domain_similarity: {
        label: "Out-of-Domain (Low Similarity)",
        explain: "Max Tanimoto < 0.40 vs. hCaSR training chemistry; avoid blind extrapolation on Track A."
      }
    },

    evidence: {
      confirmed_sensory_positive: "Curated DB: Full-Text Human Sensory Positive",
      conditional_sensory_negative: "Curated DB: Conditional Sensory Negative",
      casr_active_tested: "Curated DB: Experimental hCaSR Active",
      casr_inactive_tested: "Curated DB: Experimental hCaSR Inactive",
      inter_assay_casr_conflict: "Curated DB: Inter-Assay hCaSR Conflict",
      abstract_or_patent_unverified: "Curated DB: Abstract/Patent Clue (Unverified)",
      unlabeled_library_member: "Curated DB: Unlabeled Reference Library Peptide"
    },

    roadmapPill: "v0.2 MODULE ARCHITECTURE · GLYCOSYLATION & CONJUGATION",
    conjTitle: "Modified & Conjugated Peptides (ΔKokumi, ΔCaSR & Multi-Activity)",
    conjLead: "Reserved workspace for upcoming peptide-group conjugation models. Uses canonical Isomeric SMILES and InChIKey to explicitly encode attachment site, modifier linkage, and open-chain vs. cyclic stereochemistry.",
    btnTryGlycoNow: "Test a Glycosylated Peptide SMILES in Dual-Track Predict →",
    conjAxesTitle: "Three Core Chemical Modeling Axes",
    conjEndpointsTitle: "Planned Prediction Endpoints (Paired Δ + Bioactivity Gain)",
    conjNoteTitle: "Modular Extension Note",

    methodsTitle: "Dual-Track Methodology, Validation & Applicability Domain",
    methodsLead: "KokumiLei strictly decouples hCaSR receptor activation (Track A binary + quantitative HEK-293 pEC50) from human sensory kokumi ranking (Track B Decoupled Dual-Stratum PU: B-γ / B-α auto-routed), sharing SMILES-native 571-dim features (23 RDKit physchem/SMARTS + 36 position-aware peptide descriptors + 512 chiral Morgan bits) and Tanimoto AD gating.",
    mTrackATitle: "Pure Experimental hCaSR Model (RBF-SVM 571d + HEK-293 pEC50)",
    mTrackADesc: "Trained on 114 conflict-free assayed hCaSR chemical entities (80 active / 34 inactive, 101 sequence groups), reaching 5×4 nested grouped CV AP=0.903, AUROC=0.857, Brier=0.131, MCC=0.604 (L-isomer AUROC=0.829). Includes a quantitative HEK-293 pEC50 regressor (ExtraTrees on phys_pos_59, n=36 uniform assays, GroupKFold Spearman ρ=0.745, R²=0.469, MAE=0.666; displayed only in green AD).",
    mTrackBTitle: "Decoupled Dual-Stratum Sensory PU (B-γ + B-α)",
    mTrackBDesc: "Trained on 90 full-text human sensory positives across 19 studies and 935 unlabeled peptides, auto-routed by SMILES-native γ-Glu motif into B-γ (phys_pos_59) and B-α (physchem_23) specialists (with 12 conditional sensory negatives across 5 studies held out for zero-pseudo-negative auditing). 19-study LOSO achieves PU-AUROC=0.795 (EF@10%=6.0×, γ=0.972, non-γ=0.583), alpha-stratum zero-pseudo-negative AUROC=0.759 (p=0.0082), and unseen CaSR-active median percentile 94.7%.",
    adRuleTitle: "Applicability Domain & Dual-Track Tiering Criteria",
    thRuleItem: "Tier / Status",
    thRuleCond: "Quantitative Rule",
    thRuleGuide: "Experimental Guidance",
    citeTitle: "Scope Limitations & Citation",
    copyBibtex: "Copy BibTeX",
    limitationsText: "Scope note: Track A training data predominantly covers 2–5 aa peptides; queries with length > 5 or Tanimoto < 0.55 trigger amber/red AD warnings and must not be blindly extrapolated. Human sensory negatives remain scarce; experimentally verify top candidates.",
    footerLeft: "KokumiLei · SMILES-Native Dual-Track Kokumi Peptide Server",

    toastCopiedSmiles: "Canonical SMILES copied to clipboard",
    toastCopiedBibtex: "BibTeX citation copied",
    toastDownloadedSvg: "Downloaded 2D molecular SVG",
    toastHistoryCleared: "Prediction history cleared",

    s3dTitle: "3D Docking & Physical Filter Control",
    s3dSub: "P1 Rigid Benchmark + P1.5 N-Term Anchoring & Explicit-Water MD Cliff Guard",
    s3dSeqLabel: "Peptide Sequence (supports γ-/D- shorthand & nonstandard residues)",
    s3dSmiLabel: "Isomeric SMILES (supports modified / glycosylated peptides)",
    s3dPresetLabel: "Curated Cliff Benchmark Presets (instant lookup or live run)",
    s3dStageLabel: "Physical Filter Depth",
    s3dStageAName: "Stage A · Fast N-Term Anchored Filter",
    s3dStageADesc: "Runs everywhere (~5–15 s): 5K5S/7M3G Cβ alignment + conformer strain + optional Vina score",
    s3dStageBName: "Stage A + B · GPU Explicit-Water MD Deep Filter",
    s3dStageBDesc: "Auto-unlocked on local GPU (~75 s async): TIP3P induced-fit MD + pocket distortion + anchor drift + 4-comp MM-GBSA",
    s3dPreferCache: "Instant-load verified 28-peptide P1.5 benchmark cache when matched (uncheck to force live recompute)",
    s3dUseVina: "Include local AutoDock Vina anchored local scoring",
    s3dRunBtn: "Run 3D Physical Filter",
    s3dRunningBtn: "Running 3D physical simulation...",
    s3dEmptyTitle: "Pick a preset, enter any peptide, or click a benchmark row below to inspect its 3D complex",
    s3dEmptyDesc: "Resolves hard 2D steric, backbone, L/D chirality, and polar desolvation activity cliffs via N-terminal headgroup anchoring and explicit-water induced-fit MD.",
    s3dViewerTitle: "Interactive hCaSR 5K5S VFT Orthosteric Complex Viewer",
    s3dBtnReset: "Reset View",
    s3dBtnSurface: "Toggle Surface",
    s3dBtnTrp: "L-Trp Anchor Ref",
    s3dBtnLabels: "Anchor Labels",
    s3dBtnDlPdb: "Download PDB",
    s3dBtnDlSdf: "Download SDF",
    s3dWaterShell: "💧 Pocket Shell",
    s3dWaterBox: "🧊 Full Box + Ions",
    s3dWaterOff: "Hide Water",
    s3dBtnHbonds: "H-Bonds / Bridges",
    s3dUpgradeMdBtn: "💧 Run Stage B Explicit-Water MD",
    s3dAnalyticsTitle: "MD Dynamics & Water Bridges",
    s3dChartTabWater: "Water / RMSD",
    s3dChartTabEnergy: "MM-GBSA / Lobe",
    s3dChartWaterTitle: "Pocket Explicit Water & Bridges (0–24 ps)",
    s3dChartRmsdTitle: "VFT Pocket Distortion & N-Term Drift (0–24 ps)",
    s3dChartClickHint: "Click any point to jump frame",
    s3dLibTitle: "Precomputed 3D Benchmark Explorer (click any P1.5 cliff row for instant 3D view)",
    s3dTabP15: "P1.5 Cliff MD/MM-GBSA (28)",
    s3dTabP1: "P1 Rigid Docking Library (114)",
    s3dSearchPh: "Filter by ID, sequence, or cliff family...",
    s3dLegendText: "Teal sticks: 5K5S canonical anchors (Thr145/Ser147/Ala168/Ser170/Tyr218/Glu297) · Gray wireframe: crystal L-Trp ref · Colored sticks: query ligand"
  }
};
