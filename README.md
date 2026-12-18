---
title: KokumiLei
emoji: 🧪
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# KokumiLei — Dual-Track Kokumi Peptide Prediction Server

**双轨 Kokumi 肽在线预测服务器与本地脚本工具（Track A hCaSR 激活机理 + Track B 人体感官 PU 排序）**

[English](#overview) · [中文说明](#中文简介)

---

## Overview

**KokumiLei** is an open-source, SMILES-native web server and CLI screening tool built on a **Dual-Track Kokumi Peptide Modeling Framework** that strictly decouples receptor mechanism from human sensory perception:

- **Track A (`hCaSR` Receptor Activation — RBF-SVM 571d + HEK-293 `pEC50`)**: Trained on **114** conflict-free experimentally assayed hCaSR chemical entities (80 active / 34 inactive, 101 sequence groups; incorporating `US8420144B2`/`EP2415359B1` nonstandard residues & depsipeptides) using **571-dim SMILES-native features** (23 RDKit physicochemical/SMARTS + **36 position-aware peptide backbone/P1–P3/C-term descriptors** + 512-bit chiral Morgan fingerprints). Nested grouped CV: **AP = 0.903**, **AUROC = 0.857**, **Brier = 0.131**, **MCC = 0.604** (L-isomer AUROC = **0.829**); includes an in-domain quantitative **HEK-293 `pEC50` ExtraTrees regressor** (`phys_pos_59`, n = 36 uniform assays, 5-fold GroupKFold **Spearman ρ = 0.745**, **R² = 0.469**, **MAE = 0.666**).
- **Track B (Human Sensory Kokumi Ranking — Deconfounded Dual-Stratum PU `B-γ` / `B-α`)**: Trained on **90** full-text confirmed human sensory positives across **19 studies** (49 γ-peptides / 41 non-γ α-peptides), automatically routed by SMILES-native `gamma_glu_motif` into two confounder-controlled specialists with strictly length-matched within-stratum percentile calibration:
  - **`B-γ` (`G3_MatchedGamma_PosSC_RF`, `pos_sidechain_32`)**: Eliminates cross-scaffold confounding against **431** unseen natural L-γ-Glu decoys (`L=2..5`, strictly excluding all corpus SMILES/sequences) using 32-dim pure sidechain/chirality position-aware features + length-stratified PU bagging — **10-study length-matched LOSO PU-AUROC = 0.954** (`L≥3`: **0.916**, Wilcoxon vs length/MW null `p = 2.04e-5`), placing unseen `γ-CaSR+` (`L≥3`) leads at **88.8%** median percentile (`AUC = 0.793`, `p = 2.97e-10`).
  - **`B-α` (`A3_LenMatched_Intensive28_RF`, `intensive_28`)**: Eliminates peptide-length confounding across **844** unlabeled α-peptides via exact length-stratified PU bagging and 28-dim length-normalized intensive physchem/AA composition features (reducing length Spearman `ρ` from `+0.55` to **`+0.05`**) — **length-matched LOSO PU-AUROC = 0.575** (`L≥4`: **0.651**, Wilcoxon vs length null `p = 0.0008`).
  - **Combined 19-study length-matched LOSO**: **PU-AUROC = 0.781**, **EF@10% = 5.56×** (with **12** single-peptide conditional sensory negatives across **5 studies** held out for transparent length-stratified auditing).
- **Applicability Domain (AD) Gating & Curated Evidence Registry**: Every prediction reports chiral-Morgan **Max Tanimoto** similarity with a three-state traffic light (`In-Domain` ≥ 0.55 / `Borderline` 0.40–0.55 / `Out-of-Domain` < 0.40 or len > 5), includes a dedicated `Tier2_BorderlineAD_CaSR_Lead` tier (`CaSR ≥ 0.80` in amber AD, safely above the SVM-571 far-field asymptote `~0.775`), suppresses quantitative `pEC50` outside green AD, ships **20** Phase 0 matched modified/glycopeptide/depsipeptide pairs (`data/modified_peptide_pairs.tsv`), and exports a P1 3D docking manifest (`data/casr_docking_manifest.csv`) for hCaSR PDB `5K5S`/`7M3G`.

### Key Features

- **Interactive Peptide Sequence Builder**: Supports 1-letter, 3-letter IUPAC, shorthand (`γ-EVG`, `g-EEEY`, `GSH`, `g-dE-V-G`), and curated nonstandard residues (`[Nva]`, `[Abu]`, `[Orn]`, `[β-Ala]`, `[Cys(SMe)]`, `[Val-NH2]`), with per-residue click toggles for **α/γ-Glu linkages** and **L/D stereoisomers**, plus direct **SMILES mode** for glycosylated or chemically modified peptides.
- **P1 / P1.5 3D Docking & Explicit-Water Physical Filter Workbench (`02 · 3D Physical Filter`)**:
  - **Works everywhere (Local & Cloud/Docker)**: Built-in **114-peptide P1 rigid docking library** (`5K5S_VFT` / `7M3G_VFT` / `7M3G_7TM`) + **28-peptide P1.5 cliff MD/MM-GBSA library** with **full gzip-compressed explicit TIP3P water trajectories (0–24 ps, 13 frames) & dodecahedron solvent boxes** (`data/structure_3d/md_water_cache/`), live multithreaded C++ MMFF94s **Stage A Fast Physical Filter** (pH 7.4 zwitterion ETKDGv3 + MMFF94s + dual-receptor Kabsch N-terminal anchoring → `anc_cb_cos` & `anc_strain_kcal`), **streaming 3D Batch Funnel Workbench** (up to **100** unique peptides via multi-line text, `.csv/.xlsx/.txt/.fasta` upload, or one-click transfer from `01 · Dual-Track Predict`, with canonical SMILES deduplication, instant cache hits, live cancel, row-by-row inspection, and styled Excel/CSV export), three-column workspace featuring an interactive **3Dmol.js** complex viewer (toggleable **8 Å pocket water shell**, **full rhombic dodecahedron water box + 0.15 M Na⁺/Cl⁻ ions**, **3D dashed H-bonds & water bridges**, and `0–24 ps` trajectory playback), publication-grade interactive SVG evolution charts with hover tooltips and **SVG / 3× PNG export**, and one-click `.PDB`/`.SDF` download.
  - **Auto-unlocks on local GPU/Vina**: Automatically detects local `AutoDock Vina + Meeko` (anchored scoring) and local `OpenMM + OpenFF Sage 2.2.1 + NAGL + PDBFixer` GPU (`CUDA`/`OpenCL`) to run asynchronous **Stage B Explicit-Water TIP3P MD + 4-Component OBC2 MM-GBSA** (both single-molecule and selective **Top-K Batch Funnel GPU Queue** upgrading checked Stage A rows in place), while gracefully degrading on CPU-only Docker / Hugging Face Spaces without bloating container images.
- **Publication-Grade 2D Structure SVG**: Real-time RDKit 2D molecular rendering with stereo wedges and highlighted γ-glutamyl motifs, downloadable as SVG.
- **Collapsible Batch Screening**: Upload `.csv`, `.xlsx`, `.txt`, or `.fasta` (up to 500 peptides per batch), filter by Dual-Track Priority Tier, click any row to inspect its 2D structure and scorecard, and export color-coded Excel (`.xlsx`) or CSV.
- **Multi-Page Modular Architecture**: Includes browser-persisted prediction history, a Methods & Validation page, and a reserved `v0.2` modular slot (`routers/conjugate.py`) for upcoming glycosylated / group-conjugated peptide prediction (`ΔKokumi`, `ΔCaSR`, and multi-bioactivity).
- **Bilingual UI (中文 / EN)**: Instant client-side language switching.

---

## Quick Start (Local Web Server & CLI)

### 1. Install Dependencies (Python 3.11+)

```bash
git clone https://github.com/LeoHuang416/KokumiLei.git
cd KokumiLei
pip install -r requirements.txt
```

### 2. Launch Local Web Server

```bash
python app.py
```

Your browser will automatically open at `http://127.0.0.1:8000` (pass `--port 8080` or `--no-browser` if needed).

> **Cross-version note**: Pre-packaged `.joblib` files are included in `models/`. If your local `scikit-learn` version differs from the build environment, `KokumiLei` automatically rebuilds deterministic models from `data/` in ~1 second on startup (or run `python models/refit_models.py` manually).

### 3. Command-Line Batch Script

```bash
# Single peptide prediction (JSON output)
python predict_cli.py --seq "γ-EVG"
python predict_cli.py --seq "EEEY" --gamma 1,2,3

# Direct SMILES (e.g., glycosylated peptide)
python predict_cli.py --smiles "CC(C)[C@H](NC(=O)CC[C@H](NC1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O)C(=O)O)C(=O)NCC(=O)O"

# Batch file screening -> styled Excel report
python predict_cli.py --input data/sample_batch.csv --output predictions.xlsx
```

### 4. REST API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/api/parse` | Parse peptide shorthand or SMILES into canonical stereochemical metadata |
| `POST` | `/api/predict` | Single-molecule Dual-Track prediction + 2D RDKit SVG |
| `POST` | `/api/batch` | Multipart upload (`.csv`/`.xlsx`/`.txt`/`.fasta`) batch prediction |
| `POST` | `/api/export` | Export prediction payload to styled `.xlsx` or `.csv` |
| `GET` | `/api/methods` | Verified nested CV / LOSO metrics and AD thresholds |
| `GET` | `/api/3d/capabilities` | Detect Stage A RDKit, local AutoDock Vina, and local GPU OpenMM MD readiness |
| `GET` | `/api/3d/library` | Retrieve precomputed P1 (114-peptide) and P1.5 (28-cliff MD/MM-GBSA + explicit-water cache flags) benchmarks |
| `GET` | `/api/3d/assets/vft-receptor` | Serve full `5K5S` Chain A VFT domain PDB (residues 20–530) for full dodecahedron solvent-box view |
| `POST` | `/api/3d/jobs` | Launch asynchronous Stage A fast filter or Stage A+B GPU explicit-water MD job |
| `POST` | `/api/3d/batch/jobs` | Launch cancelable streaming 3D Stage A batch funnel job (up to 100 unique molecules, text or Dual-Track transfer) |
| `POST` | `/api/3d/batch/upload` | Launch streaming 3D batch funnel job from `.csv`/`.xlsx`/`.txt`/`.fasta` upload (+ optional text) |
| `POST` | `/api/3d/batch/jobs/{batch_id}/stage-b` | Queue selected Stage A batch leads into sequential GPU Stage B explicit-water MD |
| `GET` | `/api/3d/batch/jobs/{batch_id}/export` | Export 3D batch screening results as styled `.xlsx` or `.csv` |
| `GET` | `/api/3d/jobs/{job_id}` | Poll live job progress (`0–100%`), 4-light verdict, and 3D complex payload |
| `GET` | `/api/3d/jobs/{job_id}/download` | Download `.pdb` (5K5S pocket + ligand complex) or `.sdf` ligand pose |
| `GET` | `/api/conjugate/roadmap` | Reserved v0.2 modified/glycosylated peptide module contract |

---

## Free Online Deployment (Hugging Face Spaces / Render)

This repository includes a Hugging Face Spaces YAML header in `README.md` and a ready-to-build `Dockerfile` (port `7860`):

1. **Hugging Face Spaces (Recommended, Free 2 vCPU / 16 GB RAM)**:
   - Create a new Space → choose **Docker (Blank)** → connect/sync this GitHub repository (or push directly to the Space remote).
   - Spaces builds the Docker image, deterministically fits models inside the container, and serves the public HTTPS app automatically.
2. **Render**:
   - Create a new **Web Service** → link this GitHub repo → select **Docker** runtime → deploy.

---

## Repository Structure

```text
KokumiLei/
├── app.py                  # FastAPI web server & local launcher
├── predict_cli.py          # Standalone CLI prediction script
├── Dockerfile              # Ready for Hugging Face Spaces / Render
├── requirements.txt
├── core/
│   ├── features.py         # 23 RDKit physchem + 36 pos-aware (32 sidechain) + 28 intensive + 512 chiral Morgan + AD
│   ├── peptide_parser.py   # Stereochemical peptide sequence -> Isomeric SMILES builder
│   ├── predictor.py        # Dual-Track inference engine, pEC50, evidence lookup & 2D SVG renderer
│   ├── structure3d.py      # P1/P1.5 3D engine (Stage A RDKit, optional local Vina & GPU OpenMM MD)
│   └── batch_io.py         # CSV/XLSX/TXT/FASTA ingestion & styled Excel/CSV export
├── routers/
│   ├── dual_track.py       # Active Dual-Track API endpoints
│   ├── structure3d.py      # 3D docking, physical filter async jobs, precomputed library & PDB/SDF export
│   └── conjugate.py        # Reserved v0.2 router for glycosylated/modified peptides
├── models/
│   ├── casr_model.joblib
│   ├── casr_pec50_model.joblib
│   ├── sensory_pu_model.joblib
│   └── refit_models.py     # Deterministic cross-version model refit script
├── scripts/
│   └── precompute_water_cache.py  # Batch GPU generator for compressed explicit-water MD caches
├── data/                   # Audited open datasets, P1/P1.5 3D assets & 28 gzip explicit-water MD caches
└── web/                    # Zero-build bilingual academic multi-column frontend (RDKit 2D + 3Dmol.js)
```

---

## 中文简介

**KokumiLei** 是面向厚味（Kokumi）肽筛选的双轨预测网页与命令行脚本工具：

- **轨道 A（Track A｜纯实测 hCaSR 激活预测，RBF-SVM `combined_571` + 定量 HEK-293 `pEC50`）**：基于 **114** 条无跨体系冲突的实测 hCaSR 化学体（80 阳 / 34 阴，101 序列组），新增 **36 维 SMILES 原生位置感知肽特征**（总 571 维），嵌套分组交叉验证 **AP = 0.903、AUROC = 0.857、Brier = 0.131、MCC = 0.604**（纯 L-异构体 AUROC = **0.829**）；并附带基于 36 条统一 HEK-293 `EC50` 肽的 `ExtraTrees (phys_pos_59)` 定量回归（GroupKFold **Spearman ρ = 0.745、R² = 0.469、MAE = 0.666**，仅在域内绿灯展示）。
- **轨道 B（Track B｜人体感官去混淆双层 PU 排序，`PU_Deconfounded_DualStratum`）**：基于跨 **19 项研究**的 **90 条全文人体感官阳性**（49 γ / 41 α），按 SMILES 原生 `gamma_glu_motif` 自动路由并执行严格同长分位校准（另留出 5 项研究的 12 条单肽条件性感官阴性做同长分层审计）：
  - **`B-γ`（`G3_MatchedGamma_PosSC_RF`，`pos_sidechain_32`）**：引入 **431 条**未见天然 L-γ-Glu 诱饵（`L=2..5`）消除跨骨架混杂，32 维纯侧链/手性特征 + 长度分层 PU，严格同长 LOSO **PU-AUROC = 0.954**（`L≥3` 达 **0.916**，Wilcoxon vs 零模型 $p = 2.04 \times 10^{-5}$），未见 γ-CaSR+（`L≥3`）中位分位达 **88.8%**（`AUC = 0.793`）；
  - **`B-α`（`A3_LenMatched_Intensive28_RF`，`intensive_28`）**：基于 **844 条** α-背景肽执行精确长度分层 PU + 28 维长度归一化特征，彻底消除肽长混杂（长度 Spearman $\rho$ 从 `+0.55` 降至 **`+0.05`**），同长 LOSO **PU-AUROC = 0.575**（`L≥4` 达 **0.651**，$p = 0.0008$ vs 长度零模型）；
  - **综合 19 项研究同长 LOSO**：**PU-AUROC = 0.781、Top-10% 富集 5.56×**。
- **核心交互特性**：
  - 精细肽序列位点辅助器：支持点击残基一键切换 **α / γ-谷氨酰键** 与 **L / D 立体构型**，支持常用非标准残基及 SMILES 直接输入；
  - 双轨评分卡内嵌 **RDKit 2D 矢量分子结构图（SVG）**、三色 Tanimoto 适用域警示灯与文献证据库自动比对；
  - 折叠式批量文件上传（`.csv`/`.xlsx`/`.txt`/`.fasta`）+ 分级导出 Excel/CSV + 浏览器本地历史记录；
  - **3D 物理滤网与显式水轨迹工作台（`02 · 3D 物理滤网`）**：采用三栏科研布局，支持 `5K5S` VFT 正构口袋 3D 交互浏览、`💧 口袋水壳 / 🧊 完整十二面体水盒+Na⁺/Cl⁻ 离子` 一键切换、3D 氢键与水桥虚线、0–24 ps MD 轨迹播放与出版级矢量演化曲线（含悬停 Tooltip 与 SVG / 3× PNG 导出）；全部 28 条 P1.5 悬崖基准肽均已预置 gzip 压缩显式水轨迹缓存（云端无 GPU 亦可秒开），本地 GPU 环境自动解锁任意新肽实时 Stage B 显式水 MD；
  - 多页面导航预留 `v0.2` 糖基化/其他基团偶联预测模块接口；支持一键中/英文切换。

## Scope & License

- **Code**: MIT License.
- **Curated Data Provenance**: Derived from public peer-reviewed literature and open supplementary datasets (including CC BY-NC 4.0 sources; see DOIs inside `data/casr_clean.csv` and `data/sensory_pu_corpus.csv`).
- **Scientific Caveat**: Track A covers primarily 2–5 aa peptides; predictions flagged `Out-of-Domain` (`len > 5` or `Tanimoto < 0.55`) must not be blindly extrapolated. Experimental sensory and/or hCaSR verification is always required before downstream conclusions.
