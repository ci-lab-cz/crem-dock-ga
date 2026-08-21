import logging
import os
import subprocess
import tempfile
from collections import defaultdict

import numpy as np
try:
    from rdkit.Chem import rdFingerprintGenerator
except ImportError:
    rdFingerprintGenerator = None
from rdkit import DataStructs
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.EnumerateStereoisomers import StereoEnumerationOptions, EnumerateStereoisomers
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import rdFMCS

from user_protected_atoms import get_atom_idxs_for_canon

def get_isomers(mol, maxIsomers=1):
    opts = StereoEnumerationOptions(tryEmbedding=True, maxIsomers=maxIsomers, onlyUnassigned=True)
    # this is a workaround for rdkit issue - if a double bond has STEREOANY it will cause errors at
    # stereoisomer enumeration, we replace STEREOANY with STEREONONE in these cases
    try:
        isomers = tuple(EnumerateStereoisomers(mol, options=opts))
    except RuntimeError:
        # FIX F6: iterate the molecule itself, a Mol is not subscriptable. See FIXES.md
        for bond in mol.GetBonds():
            if bond.GetStereo() == Chem.BondStereo.STEREOANY:
                bond.SetStereo(Chem.rdchem.BondStereo.STEREONONE)
        isomers = tuple(EnumerateStereoisomers(mol, options=opts))
    return isomers


def get_major_tautomer(mol_dict):
    """
    convert child molecules with parent mol names to smiles file, tautomerize and return the same data structure
    as input
    :param mol_dict: {parent_mol: [child_mol1, child_mol2, ...], ...}
    :return:
    """
    data = defaultdict(list)
    parent_mols = {mol.GetProp("_Name"): mol for mol in mol_dict.keys()}
    with tempfile.NamedTemporaryFile(suffix='.smi', mode='w', encoding='utf-8') as tmp:
        fd, output = tempfile.mkstemp()
        try:
            # remove H to avoid problem with kekulization. Ex: "Can't kekulize mol.  Unkekulized atoms: 4 5 7"
            smiles = [f'{Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)}\t{parent_mol.GetProp("_Name")}\n'
                      for parent_mol, mols in mol_dict.items() for mol in mols]
            tmp.writelines([''.join(smiles)])
            tmp.flush()
            cmd_run = ['cxcalc', '-S', '--ignore-error', 'majortautomer', '-f', 'smiles', '-a', 'false', tmp.name]
            with open(output, 'w') as file:
                subprocess.run(cmd_run, stdout=file, text=True)
            for mol in Chem.SDMolSupplier(output):
                if mol:
                    mol_name = mol.GetProp('_Name')
                    stable_tautomer_smi = mol.GetPropsAsDict().get('MAJOR_TAUTOMER', None)
                    if stable_tautomer_smi is not None:
                        data[parent_mols[mol_name]].append(Chem.MolFromSmiles(stable_tautomer_smi))
        finally:
            os.close(fd)
            os.remove(output)
    return data


def get_heavy_atoms_with_all_protected_Hs(mol, protected_ids):
    """
    Return a list of heavy atom indices that have all bound hydrogens protected
    mol:
    protected_ids: 
    """
    protected_set = set(protected_ids)
    heavy_atoms_with_all_protected_h = set()

    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() > 1:
            heavy_idx = atom.GetIdx()
            h_neighbors = [nbr for nbr in atom.GetNeighbors() if nbr.GetAtomicNum() == 1]

            if h_neighbors:
                if all(nbr.GetIdx() in protected_set for nbr in h_neighbors):
                    heavy_atoms_with_all_protected_h.add(heavy_idx)
    return heavy_atoms_with_all_protected_h

def get_Hs_atoms_bound_to_heavy_atom(mol, heavy_idx):
    """
    Return a list of indices of Hs atoms that are bound to a heavy atom
    """
    atom = mol.GetAtomWithIdx(heavy_idx)
    h_neighbors_idxs = [nbr.GetIdx() for nbr in atom.GetNeighbors() if nbr.GetAtomicNum() == 1]
    return h_neighbors_idxs

def neutralize_atoms(mol):
    # https://www.rdkit.org/docs/Cookbook.html#neutralizing-molecules
    pattern = Chem.MolFromSmarts("[+1!h0!$([*]~[-1,-2,-3,-4]),-1!$([*]~[+1,+2,+3,+4])]")
    at_matches = mol.GetSubstructMatches(pattern)
    at_matches_list = [y[0] for y in at_matches]
    if len(at_matches_list) > 0:
        for at_idx in at_matches_list:
            atom = mol.GetAtomWithIdx(at_idx)
            chg = atom.GetFormalCharge()
            hcount = atom.GetTotalNumHs()
            atom.SetFormalCharge(0)
            atom.SetNumExplicitHs(hcount - chg)
            atom.UpdatePropertyCache()
    return mol


def get_mol_ids(mols):
    return [mol.GetProp('_Name') for mol in mols]


def retain_atoms(mol, keep_idx_list):
    """
    Return a new Mol that contains only atoms in keep_idx_list.
    - Preserves conformers and coordinates.
    - Deletes atoms in descending order to avoid reindexing surprises.
    - Returns (frag_mol, old_to_new, new_to_old) index maps.
    """
    keep_set = set(keep_idx_list)

    # Deep copy so we don't mutate the original
    mcopy = Chem.Mol(mol)

    # Tag each atom with its original index so we can recover mapping later
    # for i, a in enumerate(mcopy.GetAtoms()):
    #     a.SetIntProp("_origIdx", i)

    rwm = Chem.RWMol(mcopy)

    # Remove all atoms NOT in keep set (descending order!)
    to_remove = [i for i in range(mcopy.GetNumAtoms()) if i not in keep_set]
    for idx in sorted(to_remove, reverse=True):
        rwm.RemoveAtom(idx)

    frag = rwm.GetMol()
    frag.UpdatePropertyCache()
    return frag


def get_rmsd_for_protected_part(child_mol, parent_mol):
    child_mol = Chem.AddHs(neutralize_atoms(Chem.RemoveHs(child_mol)), addCoords=True)
    parent_mol = Chem.AddHs(neutralize_atoms(Chem.RemoveHs(parent_mol)), addCoords=True)

    child_canon_ids = list(map(int, child_mol.GetProp('protected_user_canon_ids').split(',')))
    parent_canon_ids = list(map(int, parent_mol.GetProp('protected_user_canon_ids').split(',')))

    child_protected_user_ids = set(get_atom_idxs_for_canon(
                mol=child_mol, canon_idxs=child_canon_ids))

    parent_protected_user_ids = set(get_atom_idxs_for_canon(
            mol=parent_mol, canon_idxs=parent_canon_ids))

    if not child_protected_user_ids or not parent_protected_user_ids or \
        (len(child_protected_user_ids) != len(child_canon_ids) or len(parent_protected_user_ids) != len(parent_canon_ids)):
        return float('inf')

    child_frag = retain_atoms(child_mol, keep_idx_list=child_protected_user_ids)
    parent_frag = retain_atoms(parent_mol, keep_idx_list=parent_protected_user_ids)
    match_ids = child_frag.GetSubstructMatches(parent_frag, uniquify=False, useChirality=True, maxMatches=100)
    logging.debug(f'match_ids: {match_ids}')

    best_rms = float('inf')
    for ids in match_ids:
        diff = np.array(child_frag.GetConformer().GetPositions()[ids, ]) - np.array(
            parent_frag.GetConformer().GetPositions())
        rms = np.sqrt((diff ** 2).sum() / len(diff))
        if rms < best_rms:
            best_rms = rms

    return round(best_rms, 3)


def get_rmsd(child_mol, parent_mol):
    """
    Returns best fit rmsd between a common part of child and parent molecules taking into account symmetry of molecules
    :param child_mol: Mol
    :param parent_mol: Mol
    :return:
    """
    child_mol = neutralize_atoms(Chem.RemoveHs(child_mol))
    parent_mol = neutralize_atoms(Chem.RemoveHs(parent_mol))
    match_ids = child_mol.GetSubstructMatches(parent_mol, uniquify=False, useChirality=True, maxMatches=100)
    best_rms = float('inf')

    if not match_ids:
        mcs = rdFMCS.FindMCS([child_mol, parent_mol], threshold=1.0,
                             ringMatchesRingOnly=False, completeRingsOnly=False,
                             matchChiralTag=True)
        if not mcs:
            return float('inf')
        patt = Chem.MolFromSmarts(mcs.smartsString)
        parentMatch, childMatch = parent_mol.GetSubstructMatches(patt, uniquify=False), \
            child_mol.GetSubstructMatches(patt, uniquify=False)
        for ids_parent in parentMatch:
            for ids_child in childMatch:
                diff = (np.array(child_mol.GetConformer().GetPositions()[ids_child,])-np.array(parent_mol.GetConformer().GetPositions()[ids_parent,]))
                rms = np.sqrt((diff ** 2).sum() / len(diff))
                if rms < best_rms:
                    best_rms = rms
    else:
        for ids in match_ids:
            diff = np.array(child_mol.GetConformer().GetPositions()[ids, ]) - np.array(
                parent_mol.GetConformer().GetPositions())
            rms = np.sqrt((diff ** 2).sum() / len(diff))
            if rms < best_rms:
                best_rms = rms
    return round(best_rms, 3)

# def calc_median_diversity(mols):
#     fps = [AllChem.GetMorganFingerprint(m, 2) for m in mols]
#     sim_values = []
#     for n in range(len(fps) - 1):
#         sim_values.extend(DataStructs.BulkTanimotoSimilarity(fps[n], fps[n + 1:]))
#     diversity_values = [1 - i for i in sim_values]
#     return round(np.median(diversity_values), 3)


def calc_tanimoto_similarity(child_mol, parent_mol, radius=2, nbits=2048):
    """
    Calculate Tanimoto similarity between a child molecule and its original parent.
    Hydrogen atoms are removed before fingerprinting.
    """
    if child_mol is None or parent_mol is None:
        return None
    # FIX M6: WARNING -> DEBUG, written per molecule. See FIXES.md
    logging.debug(f'Calc tanimoto vs parent_mol: {parent_mol.GetProp("_Name")}')

    child_fp = AllChem.GetMorganFingerprintAsBitVect(Chem.RemoveHs(child_mol), radius, nBits=nbits, useChirality=True)
    parent_fp = AllChem.GetMorganFingerprintAsBitVect(Chem.RemoveHs(parent_mol), radius, nBits=nbits, useChirality=True)
    return round(DataStructs.TanimotoSimilarity(child_fp, parent_fp), 3)


def get_murcko_scaffold(mol):
    """Return the exact Bemis-Murcko scaffold as canonical SMILES.

    Ringless molecules have the empty scaffold ``''``. ``None`` is reserved for molecules whose
    scaffold could not be calculated, so logging can report rather than silently count failures.
    """
    if mol is None:
        return None
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(Chem.RemoveHs(mol))
        return Chem.MolToSmiles(scaffold, canonical=True)
    except Exception as error:
        logging.debug(f'Could not calculate a Bemis-Murcko scaffold: {error}')
        return None


def get_diversity_scaffold(mol):
    """Return the scaffold key used by the temporary diversity statistics.

    RDKit represents every ringless molecule by the same empty Murcko scaffold. For diversity
    statistics, distinct ringless molecules must not form one artificial cluster, so their canonical
    full-molecule SMILES is used as a tagged key instead.
    """
    scaffold = get_murcko_scaffold(mol)
    if scaffold != '':
        return scaffold
    try:
        smi = Chem.MolToSmiles(Chem.RemoveHs(mol), canonical=True, isomericSmiles=True)
        return f'__ringless__:{smi}'
    except Exception as error:
        logging.debug(f'Could not calculate a diversity key for a ringless molecule: {error}')
        return None
