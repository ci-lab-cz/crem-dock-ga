import os
import numpy as np
from scipy.spatial.distance import cdist

from rdkit import Chem
import rdkit
# from rdkit.Chem import ChemicalFeatures, rdMolChemicalFeatures as CMF
# import prolif as plf
#
#
# # Find the RDKit install directory and locate BaseFeatures.fdef
# rdkit_dir = os.path.dirname(rdkit.__file__)
# fdef_path = os.path.join(rdkit_dir, "Data", "BaseFeatures.fdef")
#
# # Load the feature factory
# feat_factory = ChemicalFeatures.BuildFeatureFactory(fdef_path)
import prolif as plf
import re


def _decode_smarts_rdkit(smarts: str) -> dict:
    """
    Return {'Z':..., 'charge':..., 'h': explicit_H, 'arom': bool}
    by introspecting the first atom of the SMARTS pattern.
    """
    _H_RE = re.compile(r"H(\d*)")

    mol = Chem.MolFromSmarts(smarts)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMARTS: {smarts}")

    a = mol.GetAtomWithIdx(0)

    # atomic number (0 for wildcard '*')
    Z = a.GetAtomicNum()
    if Z == 0:  # wildcard but we expect hetero; fall back to text
        if smarts.startswith("[O"):
            Z = 8
        elif smarts.startswith("[N"):
            Z = 7
        else:
            raise ValueError("Wildcard SMARTS not supported here")

    charge = a.GetFormalCharge()
    arom = a.GetIsAromatic()

    # explicit-H count from SMARTS text (query atoms store this only as property)
    h_match = _H_RE.search(smarts)
    h = 0 if h_match is None else int(h_match.group(1) or 1)

    return dict(Z=Z, charge=charge, h=h, arom=arom)

def add_react_atom_idx(mol):
    mol = Chem.RWMol(mol)
    for atom in mol.GetAtoms():
        atom_idx = atom.GetIdx()
        atom.SetIntProp("react_atom_idx", atom_idx)
    return mol

# -----------------------------------------------------------------------
# Mutation function that takes a SMARTS fragment
# -----------------------------------------------------------------------
def mutate_atom_type(mol: Chem.Mol, atom_idx: int,
                     smarts: str,
                     keep_ring_aromatic: bool = False) -> Chem.Mol:
    """
    Mutate atom `atom_idx` according to a single-atom SMARTS like "[O-]", "[nH]".
    """
    spec = _decode_smarts_rdkit(smarts)  # <-- automatic decoder
    mol = add_react_atom_idx(mol)

    # core = Chem.RemoveHs(mol)
    rw = Chem.RWMol(mol)
    at = rw.GetAtomWithIdx(atom_idx)
    init_ele = at.GetSymbol()

    # ---------- apply atomic properties ---------------------------------
    at.SetAtomicNum(spec["Z"])
    at.SetFormalCharge(spec["charge"])
    # at.SetNumExplicitHs(spec["h"])
    # at.SetNoImplicit(False)

    # ---------- aromaticity handling ------------------------------------
    if at.GetIsAromatic() or spec["arom"]:
        if keep_ring_aromatic or spec["arom"]:
            at.SetIsAromatic(True)
        else:
            at.SetIsAromatic(False)
            for b in at.GetBonds():
                b.SetIsAromatic(False)

    # ---------- sanitize (no kek) ---------------------------------------
    m = rw.GetMol()
    flags_no_kek = (Chem.SanitizeFlags.SANITIZE_ALL ^
                    Chem.SanitizeFlags.SANITIZE_KEKULIZE)
    try:
        Chem.SanitizeMol(m, flags_no_kek)
    except Exception as e:
        print(f"Sanitization failed after mutating atom {atom_idx} to {smarts}: {e}")

    # ---------- try kekulize, soft-fail ----------------------------------
    try:
        Chem.Kekulize(m, clearAromaticFlags=True)
    except Chem.KekulizeException:
        # fallback: clear local arom and resanitize
        a = m.GetAtomWithIdx(atom_idx)
        a.SetIsAromatic(False)
        for b in a.GetBonds():
            b.SetIsAromatic(False)

    # m = Chem.RemoveHs(m)
    try:
        Chem.SanitizeMol(m)
    except Exception as e:
        print(f"Sanitization failed after prolif-guided mutation: atom {init_ele} to {smarts}: {e}")
        return None
    return m


def apply_mutations(mol, suggestions):
    new_mols_list = []
    for mut_atom_dict in suggestions:
        try:
            new_mol = mutate_atom_type(mol=mol, atom_idx=mut_atom_dict['idx'], smarts=mut_atom_dict['fragment'])
        except Exception as e:
            print('Prolif guided error: {e}')
            continue
        if new_mol:
            new_mols_list.append(new_mol)

    if len(suggestions) > 1:
        all_mut_mol = mol
        for mut_atom_dict in suggestions:
            try:
                all_mut_mol = mutate_atom_type(mol=all_mut_mol, atom_idx=mut_atom_dict['idx'],
                                           smarts=mut_atom_dict['fragment'])
            except Exception as e:
                break
        if all_mut_mol != mol:
            new_mols_list.append(all_mut_mol)

    return new_mols_list

def _suggest_substitution(atom, interaction):
    """
    Return (element_symbol, smarts_fragment, textual_hint)
    atom         : rdkit.Chem.Atom  (current ligand atom)
    interaction  : "HBAcceptor" or "HBDonor"
    """

    # sp_hybrid = (atom.GetHybridization() == Chem.HybridizationType.SP)
    # deg = atom.GetDegree()        # explicit neighbours only
    # formal_ok = atom.GetFormalCharge() == 0
    # val_ok    = atom.GetTotalValence() <= 3   # leaves room for O valence-2
    # Z   = atom.GetAtomicNum()
    # q   = atom.GetFormalCharge()
    # h   = atom.GetTotalNumHs()

    Z = atom.GetAtomicNum()
    deg = atom.GetDegree()  # only heavy neighbours
    h = atom.GetTotalNumHs()
    q = atom.GetFormalCharge()
    v = atom.GetTotalValence()

    if interaction == "HBAcceptor":
        # ---------- acceptor wanted ---------------------------------------------
        is_acceptor_already = (Z in (7, 8) and h == 0 and q <= 0)
        # 0. Skip if already a good acceptor
        if is_acceptor_already:
            return None

        # 1. Carbon with ≤1 heavy neighbour → carboxylate
        if Z == 6 and deg <= 1 and q == 0:
            return ("O", "[O-]", "convert C to carboxylate O-")

        # 2. Carbon with ≤2 heavy neighbours → neutral OH
        if Z == 6 and deg <= 2 and q == 0 and v <= 3:
            return ("O", "[O;H1]", "convert C to hydroxyl")

        # if formal_ok and deg <= 1 and val_ok:
        #     return ("O", "[O-]",  "strong acceptor (carboxylate)")
        # else:
        #     # neutral hydroxyl (needs one hydrogen)
        #     return ("O", "[O;H1]", "neutral OH acceptor")

    if interaction == "HBDonor":
        # ---------- donor wanted -------------------------------------------------
        #     # Prefer strong O- acceptor if valence allows a charge
        #     if atom.GetFormalCharge() == 0 and atom.GetDegree()-atom.GetTotalNumHs() <= 1:
        #         return ("O", "[O-]", "strong acceptor (carboxylate)")
        #     # Otherwise neutral OH tether
        #     return ("O", "[O;H1]", "neutral OH acceptor" )

        arom = atom.GetIsAromatic()
        # 0 ───────── Already a valid donor?  Keep it.
        if (Z == 7 and h >= 1 and v <= 3) or (Z == 8 and h >= 1 and v <= 2):
            return None

        # 1 ───────── Mutate a *terminal or secondary* carbon to NH2
        if Z == 6 and deg <= 1 and v <= 3 and q == 0 and not arom:
            return ("N", "[NH2]", "replace C with NH2 donor")

        # 2 ───────── Add one H to a neutral N that currently has none
        if Z == 7 and h == 0 and q == 0 and v <= 3:
            if arom:
                # hetero-aromatic N (e.g. pyridine) → [nH] keeps π system
                return ("N", "[nH]", "add H to aromatic N")
            return ("N", "[NH]", "add single H to sp³/sp² N")

        # 3 ───────── Add OH onto under-coordinated oxygen
        #    (single-bonded, neutral, no H attached yet, valence ≤ 1)
        if Z == 8 and h == 0 and q == 0 and v <= 1 and not arom:
            return ("O", "[OH]", "add OH donor")

            # ───────── aromatic carbon → aromatic N  ─────────
        if Z == 6 and arom and q == 0 and deg == 3:
            # Option A: keep aromaticity, sp2 N, no hydrogens
            return ("N", "[n]", "aromatic N donor (weak)")

        # ─────────  aromatic carbon → aromatic nH  ────────
        # Only if ring can spare π electrons: here we allow six-rings
        if Z == 6 and arom and q == 0 and deg == 2:
            ring = atom.GetOwningMol().GetRingInfo()
            if any([atom.GetIdx() in ring_atoms and len(ring_atoms) == 6
                    for ring_atoms in ring.AtomRings()]):
                return ("N", "[nH]", "aromatic nH donor (stronger)")

            # five-membered ring: skip to avoid 4π excess
        # # 1  Carbon → NH2 if terminal or secondary
        # if Z == 6 and deg <= 1:
        #     return ("N", "[NH2]", "replace C by NH2 donor")

        # # 2  Nitrogen without hydrogens: add one if valence allows
        # if Z == 7 and h == 0 and q <= 0 and atom.GetTotalValence() <= 3:
        #     # if aromatic, prefer [nH] (keeps ring)
        #     if atom.GetIsAromatic():
        #         return ("N", "[nH]", "aromat-N with H donor")
        #     return ("N", "[NH]", "add single H to N")

        # # 3  Oxygen without hydrogens, single-bonded and neutral
        # if Z == 8 and h == 0 and q == 0 and atom.GetTotalValence() <= 2:
        #     return ("O", "[OH]", "add OH donor")

    # if interaction == "HBDonor":
    #     # Carbon cannot donate → switch to NH or OH
    #     if atom.GetAtomicNum() == 6:
    #         return ("N", "[NH2;H1,H2]", "primary/secondary NH donor")
    #     # If already heteroatom but lacks H, attach one
    #     if atom.GetAtomicNum() in (7, 8) and atom.GetTotalNumHs() == 0:
    #         smarts = "[N;H1]" if atom.GetAtomicNum() == 7 else "[O;H1]"
    #         hint   = "add bound H"
    #         return (atom.GetSymbol(), smarts, hint)
    #     # Otherwise leave as is
    #     return (atom.GetSymbol(), atom.GetSymbol(), "already donor‐like")

    # ---------- fallback -----------------------------------------------------
    return None


def get_busy_ligand_atom_idx(mol, plf_protein):
    # plf_prot = plf.Molecule(Chem.MolFromPDBFile(plif_protein_fname, removeHs=False, sanitize=sanitize_protein))
    # Hydrophobic'
    fp = plf.Fingerprint(['HBDonor', 'HBAcceptor', 'Anionic', 'Cationic', 'CationPi', 'PiCation',
                          'FaceToFace', 'EdgeToFace', 'MetalAcceptor'])
    # fp = plf.Fingerprint(['HBDonor'], vicinity_cutoff=4.5)
    ligand_atom_idxs = []
    protein_atom_idxs = []
    ifp = fp.generate(plf.Molecule.from_rdkit(mol), plf_protein, metadata=True)
    for _, inter_dict in ifp.items():
        print(inter_dict)
        for interaction_name, meta_tuple in inter_dict.items():
            for meta in meta_tuple:
                lig_idx = meta["indices"]["ligand"]
                protein_idxs = meta["parent_indices"]["protein"]
                ligand_atom_idxs.extend(lig_idx)
                protein_atom_idxs.append(protein_idxs)
    # ligand_atom_idxs = set(chain.from_iterable([j['indices']['ligand'] for i in ifp.values() for j in i['HBDonor']]))

    return ligand_atom_idxs, protein_atom_idxs


def get_protein_amino_info(protein_idxs, plf_protein):
    res = []
    for idx in protein_idxs:
        atom = plf_protein.GetAtomWithIdx(idx)
        ele = atom.GetSymbol()
        amino_type = atom.GetPDBResidueInfo().GetResidueName()
        amino_number = atom.GetPDBResidueInfo().GetResidueNumber()
        amino_chain = atom.GetPDBResidueInfo().GetChainId()
        res.append(f'{amino_type}.{amino_number}.{amino_chain}@{ele}.{idx}')
    return res


def find_missing_hbonds_no_angle(mol, protein_pdb, protected_ids, dist=3.5):
    """
    Use ProLIF to find ligand atoms within `dist` Å of a protein donor/acceptor,
    without any angle filtering. Returns list of (atom_idx, suggested_element).
    """
    # — Convert inputs to ProLIF Molecules —
    lig_plf = plf.Molecule.from_rdkit(mol)
    prot_plf = plf.Molecule(
        Chem.MolFromPDBFile(protein_pdb, removeHs=False, sanitize=True)
    )

    occupyied_ligand_idxs, occupyied_protein_idxs = get_busy_ligand_atom_idx(mol=mol,
                                                                             plf_protein=prot_plf)

    # — RDKit’s own donor/acceptor sets —
    # rdkit_d, rdkit_a = _rdkit_hbond_sets(mol)

    # — Build & generate the fingerprint without angle criteria —
    fp = plf.Fingerprint(
        ["HBAcceptor", "HBDonor"],
        parameters={
            # "HBAcceptor": {"acceptor": "[!#1]", "distance": dist},
            # "HBDonor":    {"donor":    "[!#1]-[H]", "distance": dist},
            "HBAcceptor": {"acceptor": "[!#1]", "distance": dist},
            "HBDonor": {"donor": "[!#1]-[H]", "distance": dist},
        },
        vicinity_cutoff=dist + 1.0,
    )
    ifp = fp.generate(lig_plf, prot_plf, metadata=True)

    suggestions = []
    # IFP behaves like a dict: {(lig_res, prot_res): {interaction: (meta,…), …}, …}
    for _, inter_dict in ifp.items():
        # print(inter_dict)
        for interaction_name, meta_tuple in inter_dict.items():
            for meta in meta_tuple:
                lig_idx = meta["indices"]["ligand"][0]
                protein_idxs = meta["parent_indices"]["protein"]
                atom = mol.GetAtomWithIdx(lig_idx)
                if atom.GetIdx() in protected_ids:
                    continue
                ele = atom.GetSymbol()
                if ele in occupyied_ligand_idxs:
                    continue
                if protein_idxs in occupyied_protein_idxs:
                    # print(occupied protein atoms: {protein_idxs}')
                    continue
                suggest_res = _suggest_substitution(atom, interaction_name)
                if suggest_res is None:
                    continue

                protein_atoms = get_protein_amino_info(protein_idxs=protein_idxs, plf_protein=prot_plf)
                elem, smarts, note = suggest_res
                suggestions.append(
                    dict(idx=lig_idx,
                         current=atom.GetSymbol(),
                         dist=meta['distance'],
                         protein_idxs=protein_idxs,
                         protein_atoms=protein_atoms,
                         interaction_type=interaction_name,
                         replace_with=elem,
                         fragment=smarts,
                         rationale=note))

    return suggestions

def run_prolif_guided_mutation(mol, protein_pdb, protected_ids):
    suggestions = find_missing_hbonds_no_angle(mol=mol, protein_pdb=protein_pdb, dist=4.5, protected_ids=protected_ids)
    new_mols = apply_mutations(mol, suggestions)
    return new_mols