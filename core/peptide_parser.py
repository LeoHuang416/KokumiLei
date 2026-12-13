"""Stereochemical peptide sequence parser and SMILES builder for KokumiLei.

Supports:
  - All 20 canonical L-amino acids (1-letter and 3-letter IUPAC names)
  - Explicit and shorthand gamma-glutamyl bonds (gamma-EVG, g-EVG, gE-gE-Y, g-E-aE-Y, GSH)
  - Explicit and shorthand D-stereoisomers (dE-VG, g-dE-V-G, D-Glu-Val-Gly)
  - Curated nonstandard kokumi residues: [Nva], [Abu], [Orn], [β-Ala], [Tau],
    [Val-NH2], [Val-ol], [Cys(SMe)], [Cys(SNO)]
  - Direct SMILES mode for arbitrary modified or glycosylated peptides
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey

# Monomer SMILES fragments from N-terminus (left) to C-terminal acyl carbon (right).
# Joining monomers and appending C-terminal "O" (carboxyl) or "N" (amide) yields exact
# stereochemical peptide SMILES with zero ring-index collisions.
L_MONOMERS: dict[str, str] = {
    "G": "NCC(=O)",
    "A": "N[C@@H](C)C(=O)",
    "V": "N[C@@H](C(C)C)C(=O)",
    "L": "N[C@@H](CC(C)C)C(=O)",
    "I": "N[C@@H]([C@@H](C)CC)C(=O)",
    "M": "N[C@@H](CCSC)C(=O)",
    "F": "N[C@@H](Cc1ccccc1)C(=O)",
    "W": "N[C@@H](Cc1c[nH]c2ccccc12)C(=O)",
    "P": "N1CCC[C@H]1C(=O)",
    "S": "N[C@@H](CO)C(=O)",
    "T": "N[C@@H]([C@H](O)C)C(=O)",
    "C": "N[C@@H](CS)C(=O)",
    "Y": "N[C@@H](Cc1ccc(O)cc1)C(=O)",
    "N": "N[C@@H](CC(=O)N)C(=O)",
    "Q": "N[C@@H](CCC(=O)N)C(=O)",
    "D": "N[C@@H](CC(=O)O)C(=O)",
    "E": "N[C@@H](CCC(=O)O)C(=O)",
    "K": "N[C@@H](CCCCN)C(=O)",
    "R": "N[C@@H](CCCNC(=N)N)C(=O)",
    "H": "N[C@@H](Cc1c[nH]cn1)C(=O)",
    # Nonstandard residues observed in hCaSR / kokumi literature & patents
    "[Nva]": "N[C@@H](CCC)C(=O)",
    "[Abu]": "N[C@@H](CC)C(=O)",
    "[Orn]": "N[C@@H](CCCN)C(=O)",
    "[β-Ala]": "NCCC(=O)",
    "[tLeu]": "N[C@@H](C(C)(C)C)C(=O)",
    "[Aib]": "NC(C)(C)C(=O)",
    "[Cle]": "NC1(CCCC1)C(=O)",
    "[Pen]": "N[C@@H](C(C)(C)S)C(=O)",
    "[Met(O)]": "N[C@@H](CCS(=O)C)C(=O)",
    "[Cys(SMe)]": "N[C@@H](CSC)C(=O)",
    "[Cys(SEt)]": "N[C@@H](CSCC)C(=O)",
    "[Cys(SPr)]": "N[C@@H](CSCCC)C(=O)",
    "[Cys(SAllyl)]": "N[C@@H](CSCC=C)C(=O)",
    "[Cys(SPe)]": "N[C@@H](CS/C=C/C)C(=O)",
    "[Cys(SMe)(O)]": "N[C@@H](CS(=O)C)C(=O)",
    "[Cys(SEt)(O)]": "N[C@@H](CS(=O)CC)C(=O)",
    "[Cys(SPr)(O)]": "N[C@@H](CS(=O)CCC)C(=O)",
    "[Cys(SAllyl)(O)]": "N[C@@H](CS(=O)CC=C)C(=O)",
    "[Cys(SPe)(O)]": "N[C@@H](CS(=O)/C=C/C)C(=O)",
    "[Cys(SNO)]": "N[C@@H](CSN=O)C(=O)",
}

D_MONOMERS: dict[str, str] = {
    "G": "NCC(=O)",
    "A": "N[C@H](C)C(=O)",
    "V": "N[C@H](C(C)C)C(=O)",
    "L": "N[C@H](CC(C)C)C(=O)",
    "I": "N[C@H]([C@H](C)CC)C(=O)",
    "M": "N[C@H](CCSC)C(=O)",
    "F": "N[C@H](Cc1ccccc1)C(=O)",
    "W": "N[C@H](Cc1c[nH]c2ccccc12)C(=O)",
    "P": "N1CCC[C@@H]1C(=O)",
    "S": "N[C@H](CO)C(=O)",
    "T": "N[C@H]([C@@H](O)C)C(=O)",
    "C": "N[C@H](CS)C(=O)",
    "Y": "N[C@H](Cc1ccc(O)cc1)C(=O)",
    "N": "N[C@H](CC(=O)N)C(=O)",
    "Q": "N[C@H](CCC(=O)N)C(=O)",
    "D": "N[C@H](CC(=O)O)C(=O)",
    "E": "N[C@H](CCC(=O)O)C(=O)",
    "K": "N[C@H](CCCCN)C(=O)",
    "R": "N[C@H](CCCNC(=N)N)C(=O)",
    "H": "N[C@H](Cc1c[nH]cn1)C(=O)",
    "[Nva]": "N[C@H](CCC)C(=O)",
    "[Abu]": "N[C@H](CC)C(=O)",
    "[Orn]": "N[C@H](CCCN)C(=O)",
    "[β-Ala]": "NCCC(=O)",
    "[tLeu]": "N[C@H](C(C)(C)C)C(=O)",
    "[Aib]": "NC(C)(C)C(=O)",
    "[Cle]": "NC1(CCCC1)C(=O)",
    "[Pen]": "N[C@H](C(C)(C)S)C(=O)",
    "[Met(O)]": "N[C@H](CCS(=O)C)C(=O)",
    "[Cys(SMe)]": "N[C@H](CSC)C(=O)",
    "[Cys(SEt)]": "N[C@H](CSCC)C(=O)",
    "[Cys(SPr)]": "N[C@H](CSCCC)C(=O)",
    "[Cys(SAllyl)]": "N[C@H](CSCC=C)C(=O)",
    "[Cys(SPe)]": "N[C@H](CS/C=C/C)C(=O)",
    "[Cys(SMe)(O)]": "N[C@H](CS(=O)C)C(=O)",
    "[Cys(SEt)(O)]": "N[C@H](CS(=O)CC)C(=O)",
    "[Cys(SPr)(O)]": "N[C@H](CS(=O)CCC)C(=O)",
    "[Cys(SAllyl)(O)]": "N[C@H](CS(=O)CC=C)C(=O)",
    "[Cys(SPe)(O)]": "N[C@H](CS(=O)/C=C/C)C(=O)",
    "[Cys(SNO)]": "N[C@H](CSN=O)C(=O)",
}

# C-terminal-only capped/special monomers (already include full C-terminus; do not append "O")
CTERM_ONLY_L: dict[str, str] = {
    "[Tau]": "NCCS(=O)(=O)O",
    "[Val-NH2]": "N[C@@H](C(C)C)C(=O)N",
    "[Val-ol]": "N[C@@H](C(C)C)CO",
    "[GlyA]": "OCC(=O)O",
    "[LacA]": "O[C@@H](C)C(=O)O",
}

CTERM_ONLY_D: dict[str, str] = {
    "[Tau]": "NCCS(=O)(=O)O",
    "[Val-NH2]": "N[C@H](C(C)C)C(=O)N",
    "[Val-ol]": "N[C@H](C(C)C)CO",
    "[GlyA]": "OCC(=O)O",
    "[LacA]": "O[C@H](C)C(=O)O",
}

GAMMA_GLU_L = "N[C@H](C(=O)O)CCC(=O)"
GAMMA_GLU_D = "N[C@@H](C(=O)O)CCC(=O)"

ACHIRAL_TOKENS = {"G", "[β-Ala]", "[Tau]", "[Aib]", "[Cle]", "[GlyA]"}

NONSTANDARD_ALIASES: dict[str, str] = {
    "nva": "[Nva]",
    "abu": "[Abu]",
    "orn": "[Orn]",
    "beta-ala": "[β-Ala]",
    "b-ala": "[β-Ala]",
    "bala": "[β-Ala]",
    "β-ala": "[β-Ala]",
    "tau": "[Tau]",
    "val-nh2": "[Val-NH2]",
    "valnh2": "[Val-NH2]",
    "val-ol": "[Val-ol]",
    "valol": "[Val-ol]",
    "tleu": "[tLeu]",
    "t-leu": "[tLeu]",
    "aib": "[Aib]",
    "cle": "[Cle]",
    "pen": "[Pen]",
    "met(o)": "[Met(O)]",
    "cys(sme)": "[Cys(SMe)]",
    "cys(s-me)": "[Cys(SMe)]",
    "s-me-c": "[Cys(SMe)]",
    "cys(set)": "[Cys(SEt)]",
    "cys(s-et)": "[Cys(SEt)]",
    "cys(spr)": "[Cys(SPr)]",
    "cys(s-pr)": "[Cys(SPr)]",
    "cys(sallyl)": "[Cys(SAllyl)]",
    "cys(s-allyl)": "[Cys(SAllyl)]",
    "cys(spe)": "[Cys(SPe)]",
    "pec": "[Cys(SPe)]",
    "cys(sme)(o)": "[Cys(SMe)(O)]",
    "cys(s-me)(o)": "[Cys(SMe)(O)]",
    "cys(set)(o)": "[Cys(SEt)(O)]",
    "cys(spr)(o)": "[Cys(SPr)(O)]",
    "cys(sallyl)(o)": "[Cys(SAllyl)(O)]",
    "cys(spe)(o)": "[Cys(SPe)(O)]",
    "cys(sno)": "[Cys(SNO)]",
    "s-no-c": "[Cys(SNO)]",
    "glya": "[GlyA]",
    "gly-a": "[GlyA]",
    "laca": "[LacA]",
    "lac-a": "[LacA]",
}

THREE_TO_ONE: dict[str, str] = {
    "gly": "G", "ala": "A", "val": "V", "leu": "L", "ile": "I",
    "met": "M", "phe": "F", "trp": "W", "pro": "P", "ser": "S",
    "thr": "T", "cys": "C", "tyr": "Y", "asn": "N", "gln": "Q",
    "asp": "D", "glu": "E", "lys": "K", "arg": "R", "his": "H",
}

ONE_TO_THREE: dict[str, str] = {v: k.capitalize() for k, v in THREE_TO_ONE.items()}

SUPPORTED_NONSTANDARD = [
    {"token": "[Nva]", "label_en": "L-Norvaline", "label_zh": "正缬氨酸 [Nva]"},
    {"token": "[Abu]", "label_en": "L-2-Aminobutyric acid", "label_zh": "2-氨基丁酸 [Abu]"},
    {"token": "[Orn]", "label_en": "L-Ornithine", "label_zh": "鸟氨酸 [Orn]"},
    {"token": "[β-Ala]", "label_en": "β-Alanine", "label_zh": "β-丙氨酸 [β-Ala]"},
    {"token": "[Cys(SMe)]", "label_en": "S-Methyl-L-Cys", "label_zh": "S-甲基半胱氨酸"},
    {"token": "[Val-NH2]", "label_en": "C-term Val-NH₂", "label_zh": "C端酰胺化缬氨酸"},
]


@dataclass
class ParsedStructure:
    input_mode: str  # "sequence" or "smiles"
    raw_input: str
    residues: str | None
    tokens: list[str]
    residue_len: int | None
    gamma_sites: list[int]
    d_sites: list[int]
    gamma_eligible_sites: list[int]
    chiral_sites: list[int]
    compact_label: str
    canonical_label: str
    isomeric_smiles: str
    inchikey: str
    formula: str
    mol_wt: float
    heavy_atoms: int
    stereo_complete: bool
    warnings: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def _normalize_bracket_token(inner: str) -> str:
    key = inner.strip().lower()
    if key in NONSTANDARD_ALIASES:
        return NONSTANDARD_ALIASES[key]
    if key in THREE_TO_ONE:
        return THREE_TO_ONE[key]
    raise ValueError(
        f"Unsupported bracketed residue [{inner}]. Supported nonstandard residues: "
        "[Nva], [Abu], [Orn], [β-Ala], [Tau], [Val-NH2], [Val-ol], [Cys(SMe)], [Cys(SNO)]."
    )


def _parse_site_list(val) -> list[int]:
    if val is None:
        return []
    if isinstance(val, (list, tuple, set)):
        return sorted({int(x) for x in val if str(x).strip()})
    text = str(val).strip()
    if not text:
        return []
    parts = re.split(r"[|,;\s]+", text)
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        out.append(int(p))
    return sorted(set(out))


def parse_sequence_shorthand(raw: str) -> tuple[list[str], list[int], list[int]]:
    """Parse flexible peptide text into (tokens, inferred_gamma_sites, inferred_d_sites).

    Examples accepted:
      - EVG, EWVPVTK, LL
      - γ-EVG, g-EVG, gamma-EVG, γ-Glu-Val-Gly
      - GSH (alias for γ-ECG)
      - g-E-aE-Y, γE-γE-Y, g-EEEY, g-dE-V-G, a-E-dV-G
      - E[Nva]G, γ-EV[β-Ala], g-E[Val-NH2]
    """
    text = raw.strip()
    if not text:
        raise ValueError("Peptide sequence cannot be empty.")

    # Common named aliases
    low_clean = re.sub(r"\s+", "", text).lower()
    if low_clean in ("gsh", "glutathione"):
        return ["E", "C", "G"], [1], []
    if low_clean in ("hgsh", "homoglutathione"):
        return ["E", "C", "[β-Ala]"], [1], []
    if low_clean in ("s-methylglutathione", "s-methyl-gsh", "smgsh"):
        return ["E", "[Cys(SMe)]", "G"], [1], []
    if low_clean in ("s-allylglutathione", "s-allyl-gsh"):
        return ["E", "[Cys(SAllyl)]", "G"], [1], []

    # Normalize unicode Greek letters & dashes
    norm = (
        text.replace("—", "-")
        .replace("–", "-")
        .replace("−", "-")
        .replace("γ", "g")
        .replace("Γ", "g")
        .replace("α", "a")
        .replace("Α", "a")
    )
    norm = re.sub(r"\bgamma\b", "g", norm, flags=re.IGNORECASE)
    norm = re.sub(r"\balpha\b", "a", norm, flags=re.IGNORECASE)

    tokens: list[str] = []
    gamma_sites: list[int] = []
    d_sites: list[int] = []

    # Detect hyphen/space-delimited 3-letter IUPAC format (split only outside [...])
    parts = [p for p in re.split(r"[\s-]+(?![^\[]*\])", norm) if p]
    looks_three_letter = any(
        re.sub(r"^(?:g|a|d)+", "", p.lower()) in THREE_TO_ONE
        or p.lower() in NONSTANDARD_ALIASES
        for p in parts
    )

    if looks_three_letter:
        pending_gamma = False
        pending_d = False
        for part in parts:
            pl = part.lower()
            if pl == "g":
                pending_gamma = True
                continue
            if pl == "a":
                pending_gamma = False
                continue
            if pl == "d":
                pending_d = True
                continue
            if pl == "l":
                pending_d = False
                continue

            # Handle inline prefixes like gGlu, dVal, g-dGlu
            m_br = re.fullmatch(r"\[([^\[\]]+)\]", part)
            if m_br:
                tok = _normalize_bracket_token(m_br.group(1))
            elif pl in NONSTANDARD_ALIASES:
                tok = NONSTANDARD_ALIASES[pl]
            elif pl in THREE_TO_ONE:
                tok = THREE_TO_ONE[pl]
            else:
                m_pref = re.fullmatch(r"(g|a)?(d|l)?([A-Za-z]{3})", part, flags=re.IGNORECASE)
                if m_pref and m_pref.group(3).lower() in THREE_TO_ONE:
                    if m_pref.group(1) and m_pref.group(1).lower() == "g":
                        pending_gamma = True
                    if m_pref.group(2) and m_pref.group(2).lower() == "d":
                        pending_d = True
                    tok = THREE_TO_ONE[m_pref.group(3).lower()]
                else:
                    # Fallback to single-letter chunk parsing
                    for ch in part:
                        if ch in L_MONOMERS:
                            idx = len(tokens) + 1
                            tokens.append(ch)
                            if pending_gamma and ch == "E":
                                gamma_sites.append(idx)
                                pending_gamma = False
                            if pending_d:
                                d_sites.append(idx)
                                pending_d = False
                        else:
                            raise ValueError(f"Unrecognized peptide segment: {part!r}")
                    continue

            idx = len(tokens) + 1
            tokens.append(tok)
            if pending_gamma:
                if tok == "E":
                    gamma_sites.append(idx)
                pending_gamma = False
            if pending_d:
                d_sites.append(idx)
                pending_d = False
        return tokens, sorted(set(gamma_sites)), sorted(set(d_sites))

    # Compact / mixed 1-letter shorthand format:
    # Examples: "EVG", "g-EVG", "g-E-aE-Y", "g-dE-V-G", "a-E-dV-G", "gE-gE-Y", "E[Nva]G"
    leading_gamma = False
    explicit_alpha_seen = False

    segments = [s for s in re.split(r"[\s-]+(?![^\[]*\])", norm) if s]
    if segments and segments[0].lower() == "g":
        leading_gamma = True
        segments = segments[1:]
    elif segments and segments[0].lower() == "a":
        explicit_alpha_seen = True
        segments = segments[1:]

    seg_idx = 0
    for seg in segments:
        pos = 0
        seg_gamma = False
        seg_alpha = False
        seg_d = False

        # Segment-level prefix like "aE", "aEE", "gE", "dE", "dV"
        while pos < len(seg):
            ch = seg[pos]
            if ch == "[":
                end = seg.find("]", pos)
                if end == -1:
                    raise ValueError(f"Unclosed bracket in sequence: {raw!r}")
                tok = _normalize_bracket_token(seg[pos + 1 : end])
                idx = len(tokens) + 1
                tokens.append(tok)
                if seg_d:
                    d_sites.append(idx)
                    seg_d = False
                seg_gamma = False
                seg_alpha = False
                pos = end + 1
                continue

            if ch == "g" and pos + 1 < len(seg) and seg[pos + 1] in ("E", "e", "d", "D"):
                seg_gamma = True
                pos += 1
                continue
            if ch == "a" and pos + 1 < len(seg) and seg[pos + 1] in ("E", "e", "A", "V", "L", "I", "d", "D"):
                seg_alpha = True
                explicit_alpha_seen = True
                pos += 1
                continue
            if ch == "d" and pos + 1 < len(seg) and (seg[pos + 1].isupper() or seg[pos + 1] == "["):
                seg_d = True
                pos += 1
                continue

            upper = ch.upper()
            if upper in L_MONOMERS:
                idx = len(tokens) + 1
                tokens.append(upper)
                if seg_gamma and upper == "E":
                    gamma_sites.append(idx)
                    seg_gamma = False
                if seg_d:
                    d_sites.append(idx)
                    seg_d = False
                pos += 1
            else:
                raise ValueError(
                    f"Invalid character {ch!r} in peptide sequence {raw!r}. "
                    "Use standard 1-letter amino acids (A-Y), bracketed nonstandard residues (e.g. [Nva]), "
                    "or switch to SMILES mode."
                )
        seg_idx += 1

    # Apply leading g-/γ- shorthand:
    # - For standard γ-Glu-X or γ-Glu-X-Gly (e.g. g-EVG, g-E-aE-Y), mark site 1.
    # - For unhyphenated poly-Glu leading prefix like g-EEY / g-EEEY / g-EEEEY,
    #   mark site 1 unless no explicit alpha segment was given AND there are >=2 consecutive leading Es
    #   followed by a non-E non-G residue? Better: keep clean predictable rule:
    #   leading "g-" marks position 1 if tokens[0] == "E" (and for poly-γ-Glu, user can click pills
    #   or write gE-gE-Y / pass gamma_sites="1|2"). Exception: match Yamamoto notation g-EEY/g-EEEY/g-EEEEY
    #   only when single compact token after g- starts with >=2 E's followed by Y/V/I/M/F? Wait:
    #   g-EEG in Amino 2016 has gamma_sites=[1], while g-EEY in Yamamoto 2020 has [1, 2].
    #   So consistent default = position 1 (user sees pills immediately and can toggle site 2/3 in 1 click!).
    if leading_gamma and tokens and tokens[0] == "E" and 1 not in gamma_sites and len(tokens) >= 2:
        gamma_sites.append(1)

    return tokens, sorted(set(gamma_sites)), sorted(set(d_sites))


def build_peptide_smiles(
    tokens: list[str],
    gamma_sites: list[int],
    d_sites: list[int],
) -> tuple[str, Chem.Mol, list[str]]:
    """Assemble exact stereochemical peptide SMILES & RDKit Mol from tokens + sites."""
    n = len(tokens)
    if n < 2:
        raise ValueError("Peptide must contain at least 2 residues (dipeptide or longer).")
    if n > 60:
        raise ValueError("Peptide length exceeds maximum supported limit of 60 residues.")

    warnings: list[str] = []
    valid_gamma = []
    for pos in sorted(set(gamma_sites)):
        if pos < 1 or pos >= n:
            warnings.append(f"Ignored gamma site {pos}: C-terminal residue cannot form a gamma peptide bond.")
            continue
        if tokens[pos - 1] != "E":
            warnings.append(f"Ignored gamma site {pos}: residue {pos} is {tokens[pos - 1]}, not Glu (E).")
            continue
        valid_gamma.append(pos)

    valid_d = []
    for pos in sorted(set(d_sites)):
        if pos < 1 or pos > n:
            warnings.append(f"Ignored D-site {pos}: out of sequence bounds (1..{n}).")
            continue
        if tokens[pos - 1] in ACHIRAL_TOKENS:
            warnings.append(f"Ignored D-site {pos}: {tokens[pos - 1]} is achiral.")
            continue
        valid_d.append(pos)

    gamma_set = set(valid_gamma)
    d_set = set(valid_d)

    fragments: list[str] = []
    is_capped_cterm = False

    for i, tok in enumerate(tokens, start=1):
        is_last = i == n
        is_d = i in d_set

        if tok in CTERM_ONLY_L:
            if not is_last:
                raise ValueError(f"{tok} can only appear at the C-terminus (last position).")
            fragments.append(CTERM_ONLY_D[tok] if is_d else CTERM_ONLY_L[tok])
            is_capped_cterm = True
            continue

        if tok == "E" and i in gamma_set:
            fragments.append(GAMMA_GLU_D if is_d else GAMMA_GLU_L)
        else:
            table = D_MONOMERS if is_d else L_MONOMERS
            if tok not in table:
                raise ValueError(f"Unsupported residue token: {tok!r}")
            fragments.append(table[tok])

    raw_smi = "".join(fragments) + ("" if is_capped_cterm else "O")
    mol = Chem.MolFromSmiles(raw_smi)
    if mol is None:
        raise ValueError(f"Failed to construct valid RDKit molecule for {''.join(tokens)} (raw={raw_smi}).")
    iso_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    return iso_smi, mol, warnings


def format_labels(tokens: list[str], gamma_sites: list[int], d_sites: list[int]) -> tuple[str, str]:
    """Return (compact_label, canonical_label)."""
    gamma_set = set(gamma_sites)
    d_set = set(d_sites)

    # Compact label
    if not gamma_set and not d_set:
        compact = "".join(tokens)
    elif gamma_set == {1} and not d_set:
        compact = "γ-" + "".join(tokens)
    else:
        pieces = []
        for i, tok in enumerate(tokens, start=1):
            p = ""
            if i in gamma_set:
                p += "γ-"
            if i in d_set:
                p += "D-"
            p += tok
            pieces.append(p)
        compact = "-".join(pieces)

    # Canonical IUPAC-style label
    canon_parts = []
    for i, tok in enumerate(tokens, start=1):
        name = ONE_TO_THREE.get(tok, tok.strip("[]"))
        prefix = ""
        if i in gamma_set:
            prefix += "γ-"
        if i in d_set:
            prefix += "D-"
        elif tok not in ACHIRAL_TOKENS:
            prefix += "L-"
        canon_parts.append(f"{prefix}{name}({i})")
    canonical = "–".join(canon_parts)
    return compact, canonical


def parse_peptide(
    sequence: str,
    gamma_sites=None,
    d_sites=None,
) -> tuple[ParsedStructure, Chem.Mol]:
    """Parse peptide text with optional explicit gamma_sites / d_sites overrides."""
    tokens, inferred_gamma, inferred_d = parse_sequence_shorthand(sequence)

    use_gamma = _parse_site_list(gamma_sites) if gamma_sites is not None else inferred_gamma
    use_d = _parse_site_list(d_sites) if d_sites is not None else inferred_d

    # Filter sites cleanly before building
    n = len(tokens)
    iso_smi, mol, warnings = build_peptide_smiles(tokens, use_gamma, use_d)

    clean_gamma = sorted(p for p in use_gamma if 1 <= p < n and tokens[p - 1] == "E")
    clean_d = sorted(p for p in use_d if 1 <= p <= n and tokens[p - 1] not in ACHIRAL_TOKENS)

    gamma_eligible = [i for i, t in enumerate(tokens, start=1) if t == "E" and i < n]
    chiral_sites = [i for i, t in enumerate(tokens, start=1) if t not in ACHIRAL_TOKENS]

    compact, canonical = format_labels(tokens, clean_gamma, clean_d)
    stereo_info = Chem.FindPotentialStereo(mol)
    stereo_complete = not any(
        s.specified == Chem.StereoSpecified.Unspecified for s in stereo_info
    )

    parsed = ParsedStructure(
        input_mode="sequence",
        raw_input=sequence.strip(),
        residues="".join(tokens),
        tokens=tokens,
        residue_len=n,
        gamma_sites=clean_gamma,
        d_sites=clean_d,
        gamma_eligible_sites=gamma_eligible,
        chiral_sites=chiral_sites,
        compact_label=compact,
        canonical_label=canonical,
        isomeric_smiles=iso_smi,
        inchikey=MolToInchiKey(mol),
        formula=rdMolDescriptors.CalcMolFormula(mol),
        mol_wt=round(float(Descriptors.MolWt(mol)), 2),
        heavy_atoms=int(mol.GetNumHeavyAtoms()),
        stereo_complete=stereo_complete,
        warnings=warnings,
    )
    return parsed, mol


def parse_smiles_input(smiles: str, label: str | None = None) -> tuple[ParsedStructure, Chem.Mol]:
    """Parse arbitrary SMILES string (for modified, glycosylated, or custom peptides)."""
    smi = smiles.strip()
    if not smi:
        raise ValueError("SMILES string cannot be empty.")
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smi!r}")
    iso_smi = Chem.MolToSmiles(mol, isomericSmiles=True)

    stereo_info = Chem.FindPotentialStereo(mol)
    unspecified = [s for s in stereo_info if s.specified == Chem.StereoSpecified.Unspecified]
    stereo_complete = len(unspecified) == 0
    warnings = []
    if not stereo_complete:
        warnings.append(
            f"SMILES contains {len(unspecified)} unspecified stereocenter(s); chiral Morgan features may be less accurate."
        )

    display_name = (label or "").strip() or (iso_smi[:28] + ("…" if len(iso_smi) > 28 else ""))
    parsed = ParsedStructure(
        input_mode="smiles",
        raw_input=smi,
        residues=None,
        tokens=[],
        residue_len=None,
        gamma_sites=[],
        d_sites=[],
        gamma_eligible_sites=[],
        chiral_sites=[],
        compact_label=display_name,
        canonical_label=display_name,
        isomeric_smiles=iso_smi,
        inchikey=MolToInchiKey(mol),
        formula=rdMolDescriptors.CalcMolFormula(mol),
        mol_wt=round(float(Descriptors.MolWt(mol)), 2),
        heavy_atoms=int(mol.GetNumHeavyAtoms()),
        stereo_complete=stereo_complete,
        warnings=warnings,
    )
    return parsed, mol
