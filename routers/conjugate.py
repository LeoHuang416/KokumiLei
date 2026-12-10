"""Reserved modular router for v0.2 Modified / Glycosylated Peptide Prediction (Delta-Kokumi & Multi-Activity).

Architecture slot ready for:
  - POST /api/conjugate/assemble   (RDKit Reaction SMARTS virtual conjugator: site + linkage + open/cyclic)
  - POST /api/conjugate/predict    (Delta-CaSR, Delta-Kokumi + Antioxidant / ACE / Antimicrobial / Anti-inflammatory)
"""
from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/api/conjugate", tags=["conjugate-roadmap"])


@router.get("/roadmap")
def conjugate_roadmap():
    return {
        "module": "modified_conjugated_peptides",
        "status": "planned_v0.2",
        "design_axes": [
            {
                "key": "site",
                "en": "Peptide Attachment Site",
                "zh": "肽端接入位置",
                "items_en": ["N-terminus (α-NH₂ / γ-Glu NH₂)", "C-terminus (-COOH)", "Side chains (Lys ε-NH₂, Cys -SH, Ser/Thr -OH, Asn, Tyr)"],
                "items_zh": ["N 端（α-氨基 / γ-Glu 游离氨基）", "C 端羧基（酯化 / 酰胺化）", "侧链（Lys ε-NH₂、Cys -SH、Ser/Thr -OH、Asn、Tyr）"],
            },
            {
                "key": "linkage",
                "en": "Modifier Linkage & Endpoint",
                "zh": "基团接入端点与化学键",
                "items_en": ["Amadori / Heyns rearrangement", "C1 α/β-glycosidic & C6 ester/ether", "Phenolic acid amide/ester, short-chain acyl, S-alkyl/thioether"],
                "items_zh": ["Amadori / Heyns 美拉德重排产物", "C1 α/β-糖苷键与 C6 酯/醚连接", "酚酸酰胺/酯、短链脂肪酰基、含硫硫醚修饰"],
            },
            {
                "key": "ring_form",
                "en": "Open-Chain vs. Cyclic Form",
                "zh": "开环 vs. 闭环构型",
                "items_en": ["Open-chain Schiff base / Amadori / polyol / acyl chain", "Cyclic α/β-pyranose, furanose, aromatic/phenolic rings"],
                "items_zh": ["开环：Schiff 碱、开链 Amadori/Heyns、多元醇、脂肪链", "闭环：α/β-吡喃糖、呋喃糖、酚酸/芳环/杂环"],
            },
        ],
        "planned_endpoints": [
            {"code": "delta_casr", "en": "ΔCaSR (Modified vs. Parent)", "zh": "ΔCaSR 受体活性变化"},
            {"code": "delta_kokumi", "en": "ΔKokumi Sensory Direction", "zh": "ΔKokumi 厚味增强/减弱方向"},
            {"code": "antioxidant", "en": "Antioxidant Activity Gain", "zh": "新增抗氧化活性"},
            {"code": "ace_inhibitory", "en": "ACE-Inhibitory Activity", "zh": "新增 ACE 抑制 / 降压活性"},
            {"code": "antimicrobial", "en": "Antimicrobial Activity", "zh": "新增抗菌活性"},
            {"code": "anti_inflammatory", "en": "Anti-Inflammatory Activity", "zh": "新增抗炎活性"},
        ],
        "note_en": (
            "The current SMILES-native 535-dim representation already accepts glycosylated or modified SMILES "
            "via the SMILES toggle in Dual-Track Predict (with Tanimoto applicability-domain gating). "
            "Dedicated paired ΔKokumi & multi-activity models will plug directly into this route."
        ),
        "note_zh": (
            "当前 535 维 SMILES 原生特征已可通过「母肽双轨预测」页的 SMILES 输入模式接受糖基化或修饰肽分子"
            "（并给出 Tanimoto 适用域预警）。后续完成的配对 ΔKokumi 与多活性模型将直接挂载到本路由模块，无需改动界面框架。"
        ),
    }
