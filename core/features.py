"""SMILES-native molecular features and Tanimoto applicability domain for KokumiLei.

Exact parity with dual_track/features.py:
  - 23 RDKit 2D physicochemical + SMARTS functional-group descriptors
  - 36 SMILES-native position-aware peptide backbone/sidechain descriptors (P1/P2/P3/C-term)
  - Deconfounded Track B subsets: 32-dim sidechain/chirality (`pos_sidechain_32`) & 28-dim length-normalized (`intensive_28`)
  - 512-bit chiral Morgan fingerprints (radius=2, includeChirality=True)
  - Tanimoto applicability-domain proxy
"""
from __future__ import annotations

from collections import deque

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

_BB_AMIDE_PAT = Chem.MolFromSmarts(
    "[CX3;R0;!$([CX3](=O)[CH3])](=O)[NX3;H1,H0;!$([N][C](=O)[N]);!$([N][C](=N)[N])]"
)
_BB_PRO_AMIDE_PAT = Chem.MolFromSmarts("[CX3;R0;!$([CX3](=O)[CH3])](=O)[NX3;R;H0]")
_BB_DEPSI_ESTER_PAT = Chem.MolFromSmarts("[CX3;R0](=O)[OX2][CH2,CH1]C(=O)[OX2H1]")
_SULFOXIDE_PAT = Chem.MolFromSmarts("[#16X3](=O)")
_SULFONATE_PAT = Chem.MolFromSmarts("[#16X4](=O)(=O)[OX2H1]")
_IMIDAZOLE_PAT = Chem.MolFromSmarts("c1c[nH]cn1")

PHYSCHEM_NAMES = [
    "mol_wt", "tpsa", "clogp", "mol_mr", "hbd", "hba", "rot_bonds",
    "fsp3", "heavy_atoms", "arom_rings", "aliph_rings", "labute_asa",
    "bertz_ct", "chiral_centers", "chiral_r_count", "chiral_s_count",
    *SMARTS.keys(),
]

POS_FEATURE_NAMES = [
    "pos_chain_len",
    "pos_p1_is_gamma",
    "pos_p1_is_beta",
    "pos_p1_is_alpha",
    "pos_p1_free_nh2",
    "pos_p1_has_alpha_cooh",
    "pos_cterm_spacer_len",
    "pos_cterm_is_free_cooh",
    "pos_cterm_is_ester",
    "pos_any_d_isomer",
    "pos_p1_is_L", "pos_p1_is_D", "pos_p1_sc_heavy", "pos_p1_sc_charged",
    "pos_p2_is_L", "pos_p2_is_D", "pos_p2_sc_heavy", "pos_p2_sc_branch",
    "pos_p2_sc_arom", "pos_p2_sc_acid", "pos_p2_sc_basic", "pos_p2_sc_polar", "pos_p2_sc_sulfoxide",
    "pos_has_p3", "pos_p3_is_L", "pos_p3_is_D", "pos_p3_sc_heavy",
    "pos_p3_sc_branch", "pos_p3_sc_arom", "pos_p3_sc_charged",
    "pos_ct_is_L", "pos_ct_is_D", "pos_ct_sc_heavy", "pos_ct_sc_branch",
    "pos_ct_sc_arom", "pos_ct_sc_charged",
]

PHYS_POS_NAMES = [*PHYSCHEM_NAMES, *POS_FEATURE_NAMES]

# Deconfounded Track B feature subsets (length-invariant / scaffold-invariant)
POS_SIDECHAIN_DROP = {"pos_chain_len", "pos_p1_is_gamma", "pos_p1_is_beta", "pos_p1_is_alpha"}
POS_SIDECHAIN_IDX = [i for i, n in enumerate(POS_FEATURE_NAMES) if n not in POS_SIDECHAIN_DROP]
POS_SIDECHAIN_NAMES = [POS_FEATURE_NAMES[i] for i in POS_SIDECHAIN_IDX]

INTENSIVE_FEATURE_NAMES = [
    "mw_per_res", "tpsa_per_heavy", "clogp_per_res", "mr_per_heavy",
    "hbd_per_res", "hba_per_res", "rot_per_heavy", "fsp3",
    "arom_per_res", "aliph_per_res", "asa_per_heavy", "bertz_per_heavy",
    "carboxyl_per_res", "basic_per_res", "guan_per_res", "oh_per_res", "sulfur_per_res",
    "comp_gravy", "comp_acid", "comp_basic", "comp_hydro", "comp_arom",
    "comp_polar", "comp_pro", "comp_gly", "comp_glu", "comp_vil", "comp_net_chg",
]

_KD_SCALE = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}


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


def _shortest_path_in_set(mol: Chem.Mol, start: int, end: int, allowed: set[int]) -> list[int] | None:
    if start == end:
        return [start]
    q = deque([(start, [start])])
    seen = {start}
    while q:
        u, path = q.popleft()
        for nb in mol.GetAtomWithIdx(u).GetNeighbors():
            v = nb.GetIdx()
            if v in allowed and v not in seen:
                if v == end:
                    return path + [v]
                seen.add(v)
                q.append((v, path + [v]))
    return None


def _get_backbone_bonds(mol: Chem.Mol) -> list[tuple[int, int, int, bool]]:
    found: dict[tuple[int, int], tuple[int, int, int, bool]] = {}
    for pat, is_ester in ((_BB_AMIDE_PAT, False), (_BB_PRO_AMIDE_PAT, False), (_BB_DEPSI_ESTER_PAT, True)):
        for match in mol.GetSubstructMatches(pat):
            c_idx, h_idx = match[0], match[2]
            bond = mol.GetBondBetweenAtoms(c_idx, h_idx)
            if bond is None or bond.IsInRing():
                continue
            key = (c_idx, h_idx)
            if key not in found:
                found[key] = (c_idx, h_idx, bond.GetIdx(), is_ester)
    return list(found.values())


def position_aware_vector(mol: Chem.Mol) -> np.ndarray:
    """SMILES-native 36-dim position-aware peptide backbone/sidechain pharmacophore descriptor."""
    Chem.AssignStereochemistry(mol, cleanIt=False, force=False)
    bb_bonds = _get_backbone_bonds(mol)
    cut_idxs = {b[2] for b in bb_bonds}

    n_atoms = mol.GetNumAtoms()
    visited = [False] * n_atoms
    comp_id = [-1] * n_atoms
    comps: list[set[int]] = []
    for i in range(n_atoms):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        atoms: set[int] = set()
        while stack:
            u = stack.pop()
            atoms.add(u)
            comp_id[u] = len(comps)
            for bond in mol.GetAtomWithIdx(u).GetBonds():
                if bond.GetIdx() in cut_idxs:
                    continue
                v = bond.GetOtherAtomIdx(u)
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        comps.append(atoms)

    out_e: dict[int, list[tuple[int, int, int, bool]]] = {}
    in_e: dict[int, list[tuple[int, int, int, bool]]] = {}
    for c_i, h_i, _, is_e in bb_bonds:
        u, v = comp_id[c_i], comp_id[h_i]
        if u != v:
            out_e.setdefault(u, []).append((v, c_i, h_i, is_e))
            in_e.setdefault(v, []).append((u, c_i, h_i, is_e))

    best_path: list[int] = []

    def dfs(u: int, path: list[int]) -> None:
        nonlocal best_path
        if len(path) > len(best_path):
            best_path = list(path)
        for v, _, _, _ in out_e.get(u, []):
            if v not in path:
                dfs(v, path + [v])

    starts = [i for i in range(len(comps)) if i not in in_e] or list(range(len(comps)))
    for s in starts:
        dfs(s, [s])

    carboxyl_c = {m[0] for m in mol.GetSubstructMatches(SMARTS["carboxyl_groups"])}
    sulfonate_s = {m[0] for m in mol.GetSubstructMatches(_SULFONATE_PAT)}
    sulfoxide_s = {m[0] for m in mol.GetSubstructMatches(_SULFOXIDE_PAT)}
    guan_atoms = {x for m in mol.GetSubstructMatches(SMARTS["guanidinium"]) for x in m}
    imid_atoms = {x for m in mol.GetSubstructMatches(_IMIDAZOLE_PAT) for x in m}

    units = []
    for pos, cid in enumerate(best_path):
        unit_atoms = comps[cid]
        n_in, is_ester_in = None, False
        if pos > 0:
            for v, _, h_i, is_e in out_e.get(best_path[pos - 1], []):
                if v == cid:
                    n_in, is_ester_in = h_i, is_e
                    break
        c_out = None
        if pos + 1 < len(best_path):
            for v, c_i, _, _ in out_e.get(cid, []):
                if v == best_path[pos + 1]:
                    c_out = c_i
                    break

        anchor = n_in
        if anchor is None:
            cands = []
            for idx in unit_atoms:
                at = mol.GetAtomWithIdx(idx)
                if at.GetAtomicNum() == 7 and not at.GetIsAromatic():
                    bonded_co = any(
                        nb.GetAtomicNum() == 6 and any(
                            nb2.GetAtomicNum() == 8
                            and mol.GetBondBetweenAtoms(nb.GetIdx(), nb2.GetIdx()).GetBondTypeAsDouble() == 2.0
                            for nb2 in nb.GetNeighbors()
                        )
                        for nb in at.GetNeighbors()
                    )
                    if not bonded_co and idx not in guan_atoms:
                        cands.append((0, idx))
                    elif at.IsInRing():
                        cands.append((1, idx))
            if cands:
                bp = min(p for p, _ in cands)
                top = [idx for p, idx in cands if p == bp]
                if len(top) > 1:
                    top.sort(
                        key=lambda ni: (
                            -int(
                                any(
                                    any(nb2.GetIdx() in carboxyl_c for nb2 in nb.GetNeighbors())
                                    for nb in mol.GetAtomWithIdx(ni).GetNeighbors()
                                    if nb.GetIdx() in unit_atoms and nb.GetAtomicNum() == 6
                                )
                            ),
                            ni,
                        )
                    )
                anchor = top[0]

        c_alpha, bb_path = None, []
        is_cterm = pos == len(best_path) - 1
        cterm_free_cooh = 0.0
        if anchor is not None and c_out is not None:
            p = _shortest_path_in_set(mol, anchor, c_out, unit_atoms)
            if p and len(p) >= 3:
                bb_path, c_alpha = p, p[1]
        elif anchor is not None:
            term_targets = []
            for idx in unit_atoms:
                if idx in carboxyl_c:
                    term_targets.append((0, idx))
                elif idx in sulfonate_s:
                    term_targets.append((2, idx))
                else:
                    at = mol.GetAtomWithIdx(idx)
                    if at.GetAtomicNum() == 6:
                        on = [nb for nb in at.GetNeighbors() if nb.GetAtomicNum() == 8 and nb.GetIdx() in unit_atoms]
                        nn = [
                            nb for nb in at.GetNeighbors()
                            if nb.GetAtomicNum() == 7 and nb.GetIdx() in unit_atoms and nb.GetTotalNumHs() == 2
                        ]
                        if len(on) == 1 and len(nn) == 1:
                            term_targets.append((1, idx))
            if term_targets:
                term_targets.sort(
                    key=lambda t: (t[0], len(_shortest_path_in_set(mol, anchor, t[1], unit_atoms) or [0] * 99))
                )
                p = _shortest_path_in_set(mol, anchor, term_targets[0][1], unit_atoms)
                if p and len(p) >= 3:
                    bb_path, c_alpha = p, p[1]
                    if term_targets[0][0] == 0:
                        cterm_free_cooh = 1.0
            if c_alpha is None:
                cn = [
                    nb.GetIdx() for nb in mol.GetAtomWithIdx(anchor).GetNeighbors()
                    if nb.GetIdx() in unit_atoms and nb.GetAtomicNum() == 6
                ]
                if cn:
                    c_alpha, bb_path = cn[0], [anchor, cn[0]]

        is_L, is_D = 0.0, 0.0
        if c_alpha is not None:
            ca_at = mol.GetAtomWithIdx(c_alpha)
            if ca_at.HasProp("_CIPCode"):
                cip = ca_at.GetProp("_CIPCode")
                has_beta_s = any(
                    nb.GetIdx() in unit_atoms and nb.GetAtomicNum() == 6 and nb.GetIdx() != c_out
                    and any(nb2.GetAtomicNum() == 16 and nb2.GetIdx() in unit_atoms for nb2 in nb.GetNeighbors())
                    for nb in ca_at.GetNeighbors()
                )
                if is_ester_in or not has_beta_s:
                    is_L, is_D = (1.0, 0.0) if cip == "S" else (0.0, 1.0)
                else:
                    is_L, is_D = (1.0, 0.0) if cip == "R" else (0.0, 1.0)

        bb_excl = set(bb_path)
        if c_out is not None:
            for nb in mol.GetAtomWithIdx(c_out).GetNeighbors():
                if nb.GetIdx() in unit_atoms and nb.GetAtomicNum() == 8:
                    bb_excl.add(nb.GetIdx())
        if is_cterm and bb_path:
            for nb in mol.GetAtomWithIdx(bb_path[-1]).GetNeighbors():
                if nb.GetIdx() in unit_atoms and nb.GetAtomicNum() in (7, 8) and nb.GetDegree() == 1:
                    bb_excl.add(nb.GetIdx())
        has_alpha_cooh = 0.0
        if c_alpha is not None and len(bb_path) >= 4:
            for nb in mol.GetAtomWithIdx(c_alpha).GetNeighbors():
                if nb.GetIdx() in unit_atoms and nb.GetIdx() not in bb_excl and nb.GetIdx() in carboxyl_c:
                    has_alpha_cooh = 1.0
                    bb_excl.add(nb.GetIdx())
                    bb_excl.update(x.GetIdx() for x in nb.GetNeighbors() if x.GetIdx() in unit_atoms and x.GetAtomicNum() == 8)

        sc_atoms = unit_atoms - bb_excl
        sc_heavy = float(len(sc_atoms))
        sc_arom = float(sum(1 for i in sc_atoms if mol.GetAtomWithIdx(i).GetIsAromatic()))
        sc_polar = float(sum(1 for i in sc_atoms if mol.GetAtomWithIdx(i).GetAtomicNum() in (7, 8, 16)))
        sc_branch = 0.0
        for i in sc_atoms:
            at = mol.GetAtomWithIdx(i)
            if at.IsInRing():
                sc_branch += 1.0
            elif at.GetAtomicNum() == 6 and at.GetDegree() >= 3:
                if not any(
                    nb.GetAtomicNum() == 8
                    and mol.GetBondBetweenAtoms(i, nb.GetIdx()).GetBondTypeAsDouble() == 2.0
                    for nb in at.GetNeighbors()
                ):
                    sc_branch += 1.0
        if c_alpha is not None and mol.GetAtomWithIdx(c_alpha).GetDegree() == 4:
            sc_branch += 2.0
        sc_acid = float(len((carboxyl_c | sulfonate_s) & sc_atoms))
        sc_basic = float(bool(guan_atoms & sc_atoms)) + float(bool(imid_atoms & sc_atoms))
        for i in sc_atoms:
            at = mol.GetAtomWithIdx(i)
            if at.GetAtomicNum() == 7 and i not in guan_atoms and i not in imid_atoms and not at.GetIsAromatic():
                bonded_co = any(
                    nb.GetAtomicNum() == 6 and any(
                        nb2.GetAtomicNum() == 8
                        and mol.GetBondBetweenAtoms(nb.GetIdx(), nb2.GetIdx()).GetBondTypeAsDouble() == 2.0
                        for nb2 in nb.GetNeighbors()
                    )
                    for nb in at.GetNeighbors()
                )
                if not bonded_co and not any(nb.GetAtomicNum() == 8 for nb in at.GetNeighbors()):
                    sc_basic += 1.0
        sc_sulfoxide = float(len(sulfoxide_s & sc_atoms))
        free_nh2 = 0.0
        if pos == 0 and anchor is not None:
            at = mol.GetAtomWithIdx(anchor)
            if at.GetAtomicNum() == 7 and at.GetTotalNumHs() >= 2 and not at.GetIsAromatic():
                free_nh2 = 1.0

        units.append({
            "bb_len": max(0, len(bb_path) - 1),
            "is_ester_in": float(is_ester_in),
            "is_L": is_L, "is_D": is_D,
            "sc_heavy": sc_heavy, "sc_branch": sc_branch, "sc_arom": sc_arom,
            "sc_acid": sc_acid, "sc_basic": sc_basic, "sc_polar": sc_polar,
            "sc_sulfoxide": sc_sulfoxide, "has_alpha_cooh": has_alpha_cooh,
            "free_nh2": free_nh2, "cterm_free_cooh": cterm_free_cooh,
        })

    def _zero():
        return {
            k: 0.0 for k in (
                "bb_len", "is_ester_in", "is_L", "is_D", "sc_heavy", "sc_branch", "sc_arom",
                "sc_acid", "sc_basic", "sc_polar", "sc_sulfoxide", "has_alpha_cooh", "free_nh2", "cterm_free_cooh",
            )
        }

    u1 = units[0] if len(units) >= 1 else _zero()
    u2 = units[1] if len(units) >= 2 else _zero()
    u3 = units[2] if len(units) >= 3 else _zero()
    uct = units[-1] if units else _zero()
    any_d = 1.0 if any(u["is_D"] > 0.5 for u in units) else 0.0

    vec = [
        float(len(units)),
        float(u1["bb_len"] == 4 and u1["has_alpha_cooh"] > 0.5),
        float(u1["bb_len"] == 3 and u1["has_alpha_cooh"] > 0.5),
        float(u1["bb_len"] == 2),
        u1["free_nh2"],
        u1["has_alpha_cooh"],
        float(uct["bb_len"]),
        uct["cterm_free_cooh"],
        uct["is_ester_in"],
        any_d,
        u1["is_L"], u1["is_D"], u1["sc_heavy"], u1["sc_acid"] + u1["sc_basic"],
        u2["is_L"], u2["is_D"], u2["sc_heavy"], u2["sc_branch"],
        u2["sc_arom"], u2["sc_acid"], u2["sc_basic"], u2["sc_polar"], u2["sc_sulfoxide"],
        float(len(units) >= 3), u3["is_L"], u3["is_D"], u3["sc_heavy"],
        u3["sc_branch"], u3["sc_arom"], u3["sc_acid"] + u3["sc_basic"],
        uct["is_L"], uct["is_D"], uct["sc_heavy"], uct["sc_branch"],
        uct["sc_arom"], uct["sc_acid"] + uct["sc_basic"],
    ]
    arr = np.asarray(vec, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite position descriptor for {Chem.MolToSmiles(mol)}")
    return arr


def morgan_fp(mol: Chem.Mol):
    return MORGAN_GEN.GetFingerprint(mol)


def extract_features_from_mols(mols: list[Chem.Mol]):
    """Return (X_physchem[23], X_morgan[512], fps) for pre-parsed RDKit Mol objects."""
    x_phys = np.vstack([physchem_vector(m) for m in mols])
    fps = [morgan_fp(m) for m in mols]
    x_fp = np.vstack([np.asarray(fp, dtype=np.float64) for fp in fps])
    return x_phys, x_fp, fps


def extract_all_features_from_mols(mols: list[Chem.Mol]):
    """Return (X_physchem[23], X_pos[36], X_morgan[512], fps) for pre-parsed RDKit Mol objects."""
    x_phys = np.vstack([physchem_vector(m) for m in mols])
    x_pos = np.vstack([position_aware_vector(m) for m in mols])
    fps = [morgan_fp(m) for m in mols]
    x_fp = np.vstack([np.asarray(fp, dtype=np.float64) for fp in fps])
    return x_phys, x_pos, x_fp, fps


def extract_features(smiles_list: list[str]):
    """Return (X_physchem[23], X_morgan[512], fps) for an iterable of SMILES."""
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    if any(m is None for m in mols):
        bad = [s for s, m in zip(smiles_list, mols) if m is None]
        raise ValueError(f"Invalid SMILES encountered: {bad[:3]}")
    return extract_features_from_mols(mols)


def extract_all_features(smiles_list: list[str]):
    """Return (X_physchem[23], X_pos[36], X_morgan[512], fps) for an iterable of SMILES."""
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    if any(m is None for m in mols):
        bad = [s for s, m in zip(smiles_list, mols) if m is None]
        raise ValueError(f"Invalid SMILES encountered: {bad[:3]}")
    return extract_all_features_from_mols(mols)


def intensive_features_from_arrays(x_phys: np.ndarray, x_pos: np.ndarray, residues_list) -> np.ndarray:
    """Compute 28-dim length-normalized intensive physchem + amino-acid composition descriptors."""
    idx = {n: i for i, n in enumerate(PHYSCHEM_NAMES)}
    pidx = {n: i for i, n in enumerate(POS_FEATURE_NAMES)}
    heavy = np.maximum(x_phys[:, idx["heavy_atoms"]], 1.0)
    clen = np.maximum(x_pos[:, pidx["pos_chain_len"]], 1.0)

    rdkit_int = np.column_stack([
        x_phys[:, idx["mol_wt"]] / clen,
        x_phys[:, idx["tpsa"]] / heavy,
        x_phys[:, idx["clogp"]] / clen,
        x_phys[:, idx["mol_mr"]] / heavy,
        x_phys[:, idx["hbd"]] / clen,
        x_phys[:, idx["hba"]] / clen,
        x_phys[:, idx["rot_bonds"]] / heavy,
        x_phys[:, idx["fsp3"]],
        x_phys[:, idx["arom_rings"]] / clen,
        x_phys[:, idx["aliph_rings"]] / clen,
        x_phys[:, idx["labute_asa"]] / heavy,
        x_phys[:, idx["bertz_ct"]] / heavy,
        x_phys[:, idx["carboxyl_groups"]] / clen,
        x_phys[:, idx["basic_amines"]] / clen,
        x_phys[:, idx["guanidinium"]] / clen,
        x_phys[:, idx["hydroxyl_non_acid"]] / clen,
        x_phys[:, idx["sulfur_atoms"]] / clen,
    ])

    comp_rows = []
    for res in residues_list:
        letters = [ch for ch in (res or "") if ch in _KD_SCALE]
        n = max(len(letters), 1)
        gravy = sum(_KD_SCALE[c] for c in letters) / n
        f_acid = sum(c in "DE" for c in letters) / n
        f_basic = sum(c in "KRH" for c in letters) / n
        f_hydro = sum(c in "AILMFVW" for c in letters) / n
        f_arom = sum(c in "FWY" for c in letters) / n
        f_polar = sum(c in "STNQ" for c in letters) / n
        f_pro = sum(c == "P" for c in letters) / n
        f_gly = sum(c == "G" for c in letters) / n
        f_glu = sum(c == "E" for c in letters) / n
        f_vil = sum(c in "VIL" for c in letters) / n
        net_chg = f_basic - f_acid
        comp_rows.append([gravy, f_acid, f_basic, f_hydro, f_arom, f_polar, f_pro, f_gly, f_glu, f_vil, net_chg])
    comp = np.asarray(comp_rows, dtype=np.float64)
    return np.hstack([rdkit_int, comp])


def sidechain_pos_from_array(x_pos: np.ndarray) -> np.ndarray:
    """Return 32-dim sidechain/chirality position-aware features (without chain length or gamma flag)."""
    return x_pos[:, POS_SIDECHAIN_IDX]


def max_tanimoto(query_fps, ref_fps) -> np.ndarray:
    """Applicability-domain proxy: max chiral-Morgan Tanimoto similarity to reference set."""
    return np.array([
        max(DataStructs.BulkTanimotoSimilarity(q, ref_fps)) if ref_fps else 0.0
        for q in query_fps
    ], dtype=np.float64)
