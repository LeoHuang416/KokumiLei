"""SMILES-native molecular features and Tanimoto applicability domain for KokumiLei.

Exact parity with dual_track/features.py:
  - 23 RDKit 2D physicochemical + SMARTS functional-group descriptors
  - 512-bit chiral Morgan fingerprints (radius=2, includeChirality=True)
  - Tanimoto applicability-domain proxy
"""
from __future__ import annotations

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors

MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=512, includeChirality=True
)

SMARTS = {
    # Require secondary/tertiary gamma-amide N ([NX3;H1,H0]) so C-terminal Gln (-CONH2) is not falsely matched
    "gamma_glu_motif": Chem.MolFromSmarts("[NX3;H2,H1][CH1](C(=O)[OX2H1])CCC(=O)[NX3;H1,H0]"),
    "amide_bonds": Chem.MolFromSmarts("[CX3](=O)[NX3]"),
    "carboxyl_groups": Chem.MolFromSmarts("[CX3](=O)[OX2H1]"),
    "basic_amines": Chem.MolFromSmarts("[NX3;H2,H1;!$(NC=O);!$(NC(=N)N)]"),
    "guanidinium": Chem.MolFromSmarts("[NX3][CX3](=[NX2])[NX3]"),
    "hydroxyl_non_acid": Chem.MolFromSmarts("[OX2H1;!$([OX2H1]C=O)]"),
    "sulfur_atoms": Chem.MolFromSmarts("[#16]"),
}

PHYSCHEM_NAMES = [
    "mol_wt", "tpsa", "clogp", "mol_mr", "hbd", "hba", "rot_bonds",
    "fsp3", "heavy_atoms", "arom_rings", "aliph_rings", "labute_asa",
    "bertz_ct", "chiral_centers", "chiral_r_count", "chiral_s_count",
    *SMARTS.keys(),
]


def canonical_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def physchem_vector(mol: Chem.Mol) -> np.ndarray:
    chiral = Chem.FindMolChiralCenters(mol, includeUnassigned=False)
    r_cnt = sum(1 for _, cfg in chiral if cfg == "R")
    s_cnt = sum(1 for _, cfg in chiral if cfg == "S")
    vals = [
        Descriptors.MolWt(mol),
        rdMolDescriptors.CalcTPSA(mol),
        Descriptors.MolLogP(mol),
        Descriptors.MolMR(mol),
        Lipinski.NumHDonors(mol),
        Lipinski.NumHAcceptors(mol),
        Lipinski.NumRotatableBonds(mol),
        rdMolDescriptors.CalcFractionCSP3(mol),
        mol.GetNumHeavyAtoms(),
        rdMolDescriptors.CalcNumAromaticRings(mol),
        rdMolDescriptors.CalcNumAliphaticRings(mol),
        rdMolDescriptors.CalcLabuteASA(mol),
        Descriptors.BertzCT(mol),
        len(chiral),
        r_cnt,
        s_cnt,
        *(len(mol.GetSubstructMatches(pat)) for pat in SMARTS.values()),
    ]
    arr = np.asarray(vals, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite descriptor for {Chem.MolToSmiles(mol)}")
    return arr


def morgan_fp(mol: Chem.Mol):
    return MORGAN_GEN.GetFingerprint(mol)


def extract_features_from_mols(mols: list[Chem.Mol]):
    """Return (X_physchem, X_morgan, fps) for pre-parsed RDKit Mol objects."""
    x_phys = np.vstack([physchem_vector(m) for m in mols])
    fps = [morgan_fp(m) for m in mols]
    x_fp = np.vstack([np.asarray(fp, dtype=np.float64) for fp in fps])
    return x_phys, x_fp, fps


def extract_features(smiles_list: list[str]):
    """Return (X_physchem, X_morgan, fps) for an iterable of SMILES."""
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    if any(m is None for m in mols):
        bad = [s for s, m in zip(smiles_list, mols) if m is None]
        raise ValueError(f"Invalid SMILES encountered: {bad[:3]}")
    return extract_features_from_mols(mols)


def max_tanimoto(query_fps, ref_fps) -> np.ndarray:
    """Applicability-domain proxy: max chiral-Morgan Tanimoto similarity to reference set."""
    return np.array([
        max(DataStructs.BulkTanimotoSimilarity(q, ref_fps)) if ref_fps else 0.0
        for q in query_fps
    ], dtype=np.float64)
