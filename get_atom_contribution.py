import argparse
import logging
import os
import sqlite3


import re
import sys
import tempfile
import timeit
import subprocess

from rdkit import Chem
from rdkit.Chem import AllChem

from vina import Vina
from easydock import preparation_for_docking, read_input
from easydock import gnina_dock, vina_dock

import user_protected_atoms
from scripts.plif import get_hbdonor_ligand_atom_idx

from multiprocessing import Pool



def rescore_gnina(config, mol=None, ligand_pdbqt_string=None):
    """

    :param config:
    :param mol:
    :param ligand_pdbqt_string:
    :return:  Score of the current pose
    """

    if mol:
        ligand_pdbqt_string = preparation_for_docking.ligand_preparation(mol, boron_replacement=False)

    config =  gnina_dock.__parse_config(config)

    output_fd, output_fname = tempfile.mkstemp(suffix='_masking_output.pdbqt', text=True)
    ligand_fd, ligand_fname = tempfile.mkstemp(suffix='_ligand.pdbqt', text=True)

    try:
        with open(ligand_fname, 'w') as f:
            f.write(ligand_pdbqt_string)

        #TODO make adaptations for vina

        cmd = f'{config["script_file"]} --receptor {config["protein"]} --ligand {ligand_fname} --out {output_fname} ' \
              f'--config {config["protein_setup"]} --exhaustiveness {config["exhaustiveness"]} ' \
              f'--seed {config["seed"]} --dock_scoring {config["dock_scoring"]} ' \
              f'--cpu {config["ncpu"]} --addH False --cnn_scoring {config["cnn_scoring"]} ' \
              f'--cnn {config["cnn"]} --num_modes 1 --score_only'

        # start_time = timeit.default_timer()
        subprocess.run(cmd, shell=True, check=True, capture_output=True,
                       text=True)  # this will trigger CalledProcessError and skip next lines
        # dock_time = round(timeit.default_timer() - start_time, 1)

        score, _ = gnina_dock.__get_pdbqt_and_score(output_fname)
        # output = {'docking_score': score}
                  # 'pdb_block': pdbqt_out,
                  # 'mol_block': '',
                  # 'dock_time': dock_time}

    finally:
        os.close(output_fd)
        os.close(ligand_fd)
        os.unlink(ligand_fname)
        os.unlink(output_fname)

    return score


def rescore_vina(config, mol=None, ligand_pdbqt_string=None):
    """

    :param config:
    :param mol:
    :param ligand_pdbqt_string:
    :return: Score of the current pose

    """

    if mol:
        ligand_pdbqt_string = preparation_for_docking.ligand_preparation(mol, boron_replacement=False)

    config = vina_dock.__parse_config(config)

    v = Vina(sf_name='vina', cpu=config["ncpu"], seed=config["seed"], no_refine=False, verbosity=0)
    v.set_receptor(rigid_pdbqt_filename=config["protein"])
    v.set_ligand_from_string(ligand_pdbqt_string)
    v.compute_vina_maps(center=config["center"], box_size=config['box_size'])
    return v.score()[0]


def mask_atom_by_atom(ligand_pdbqt):
    '''

    :param ligand_pdbqt:
    :return: generator of pdbqt file string for each masked atom
    '''

    ligand_pdbqt_lines = ligand_pdbqt.split('\n')
    # breakpoint()
    ligand_pdbqt_lines = [i for i in ligand_pdbqt_lines if not i.startswith('MODEL') and not i.startswith('ENDMDL') ]
    for n, line in enumerate(ligand_pdbqt_lines):
        if line.startswith('ATOM') or line.startswith('HETATM'):
            atom_id = int(line[6:11])
            atom_name = line[12:16].strip()
            atom_type = line[77:80].strip()

            new_line = line
            new_line = new_line[:12]+' H  '+new_line[16:]
            new_line = new_line[:77]+'H '+new_line[80:]
            assert len(new_line) == len(line)

            tmp_mol = '\n'.join(ligand_pdbqt_lines[:n]+[new_line]+ligand_pdbqt_lines[n+1:])
            yield tmp_mol, (atom_id, atom_name, atom_type)


def mp_masking(pdbqt_terms_tuple, config, plif_protein_fname, scoring):
    """

    :param pdbqt_terms_tuple: (mol_id, pdbqt_block, docking_score)
    :param config: docking config file
    :param plif_protein_fname:
    :param scoring: gnina, smina or vina
    :return:
    """
    res = masking(*pdbqt_terms_tuple, config=config, plif_protein_fname=plif_protein_fname, scoring=scoring.lower())
    return res

def masking(mol_id, pdbqt_block, smi, docking_score_initial, config, plif_protein_fname, scoring):
    """

    :param mol_id:
    :param pdbqt_block:
    :param smi:
    :param docking_score_initial:
    :param config:
    :param plif_protein_fname: pdb of protein with Hs for plifs calculation
    :param scoring: gnina, smina, vina
    :return:
    """
    atom_contributions_dict = {}

    for tmp_pdbqt_with_masked_atom, (atom_id, atom_name, atom_type) in mask_atom_by_atom(pdbqt_block):
        output = None
        if scoring == 'gnina' or scoring == 'smina':
            output = rescore_gnina(ligand_pdbqt_string=tmp_pdbqt_with_masked_atom, config=config)
        if scoring == 'vina':
            output = rescore_vina(ligand_pdbqt_string=tmp_pdbqt_with_masked_atom, config=config)

        if output:
            if scoring == 'gnina':
                atom_contributions_dict[atom_id] = round(docking_score_initial - output, 2)
            else:
                atom_contributions_dict[atom_id] = round(output - docking_score_initial, 2)

    pdbqt_bfactor = get_pdbqt_bfactor(pdbqt_block, atom_contributions_dict)

    mol_atom_contributions_idx_list = get_mol_contrib_list(smi=smi,
                                                           pdbqt_block=pdbqt_block,
                                                           pdbqt_atom_contributions_dict=atom_contributions_dict,
                                                           plif_protein_fname=plif_protein_fname)

    protected_atoms = get_protected_contrib_atom_ids(mol=Chem.AddHs(Chem.MolFromSmiles(smi)),
                                   atom_contrib_list=mol_atom_contributions_idx_list, scoring=scoring, smi=smi)


    return mol_id, pdbqt_bfactor, mol_atom_contributions_idx_list, protected_atoms


def get_pdbqt_bfactor(ligand_pdbqt_block, ligand_atom_weights):
    """

    :param ligand_pdbqt_block:
    :param ligand_atom_weights:
    :return:
    """
    pdb_block_lines = ligand_pdbqt_block.split('\n')
    new_pdb = []
    for line in pdb_block_lines:
        if line.startswith('ATOM') or line.startswith('HETATM'):
            atom_id = int(line[6:11])
            new_line = line[:60] +' '+ str(ligand_atom_weights[int(atom_id)]).rjust(5)+line[66:] #60 66
            assert len(new_line) == len(line)
            new_pdb.append(new_line)
        else:
            new_pdb.append(line)

    new_pdb_string = '\n'.join(new_pdb)
    return new_pdb_string

# TODO mol or mol block instead of smiles
def get_mol_contrib_list(smi, pdbqt_block, pdbqt_atom_contributions_dict, plif_protein_fname):
    """

    :param smi:
    :param pdbqt_block:
    :param pdbqt_atom_contributions_dict:
    :param plif_protein_fname:
    :return: [(mol_atom_idx, canon_idx, atom_symbol, pdbqt_atom_contributions, True/False if atom_id is a HBDonor - to protect important Hs)), ]
    """
    def get_mol_and_pdbqt_match(_smi, _pdbqt_block):
        ref_mol =  Chem.AddHs(Chem.MolFromSmiles(_smi))
        # use meeko
        mol_pdbqt = Chem.MolFromPDBBlock(
            '\n'.join([i[:66] for i in _pdbqt_block.split('ENDMDL')[0].split('\n') if not i.startswith('MODEL')]),
            removeHs=False)

        template_mol_ = Chem.Mol(ref_mol)
        template_mol_ = Chem.RemoveHs(template_mol_)
        template_mol_ = Chem.AddHs(template_mol_, explicitOnly=False,
                                   onlyOnAtoms=[a.GetIdx() for a in template_mol_.GetAtoms() if
                                                a.GetAtomicNum() != 6])

        mol = AllChem.AssignBondOrdersFromTemplate(template_mol_, mol_pdbqt)
        Chem.SanitizeMol(mol)
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True, flagPossibleStereoCenters=True)
        mol_match = ref_mol.GetSubstructMatches(mol)

        assert len(mol_match) == 1
        assert len(mol_match[0]) == len(pdbqt_atom_contributions_dict.keys())

        return mol, ref_mol, mol_match


    mol_atom_contributions_list = []

    pdbqt_mol, ref_mol, mol_match = get_mol_and_pdbqt_match(_smi=smi, _pdbqt_block=pdbqt_block)

    hbdonor_ligand_pdbqt_idxs = get_hbdonor_ligand_atom_idx(mol=pdbqt_mol, plif_protein_fname=plif_protein_fname, sanitize_protein=True)
    # ncpu=1)
    for pdbqt_atom_idx, mol_atom_idx in enumerate(mol_match[0], 1): # start from 1 to align pdbqt format numeration
        canon_idx = user_protected_atoms.get_canon_for_atom_idx(ref_mol, [mol_atom_idx])[0]
        user_protected_atoms.check_canon_atomidx(mol=ref_mol, atom_id=mol_atom_idx, canon_idx=canon_idx)

        mol_atom_contributions_list.append(
            (mol_atom_idx, canon_idx, ref_mol.GetAtomWithIdx(mol_atom_idx).GetSymbol(),
             pdbqt_atom_contributions_dict[pdbqt_atom_idx], pdbqt_atom_idx-1 in hbdonor_ligand_pdbqt_idxs)) # -1 to align rdkit and pdbqt indexing

    mol_atom_contributions_list = sorted(mol_atom_contributions_list, key=lambda x: x[3], reverse=True)
    return mol_atom_contributions_list


def get_protected_contrib_atom_ids(mol, atom_contrib_list, scoring, smi=None):
    """

    :param mol:
    :param atom_contrib_list:
    :param scoring:
    :return:
    """
    to_protect_heavy_ids, to_protect_Hs_ids = [], []

    if not atom_contrib_list:
        return []

    scoring_tresholds_heavy_atom = {'vina': 0.65,
                                    'smina': 0.65,
                                    'gnina': 0.3}

    for (atom_id, canon_idx, atom_name, value, is_hbdonor) in atom_contrib_list:
        atom_id, canon_idx, value = int(atom_id), int(canon_idx), float(value)
        user_protected_atoms.check_canon_atomidx(mol=mol, atom_id=atom_id, canon_idx=canon_idx)
        if atom_name == 'H':
            value = round(value, 2)
            if  value < 0  and is_hbdonor:
                smi_debug = smi if smi else mol.GetProp('__smi')
                logging.debug(f'Negative contrib: {atom_id}, {canon_idx}, {atom_name}, {value}, {is_hbdonor} {smi_debug}')
            if value >= 0 and is_hbdonor:
                # logging.debug(f'{atom_id}, {canon_idx}, {atom_name}, {value}, {is_hbdonor}')
                to_protect_Hs_ids.append(atom_id)
        if atom_name != 'H' and value >= scoring_tresholds_heavy_atom[scoring]:
            to_protect_heavy_ids.append(atom_id)

    protected_ids = to_protect_heavy_ids + to_protect_Hs_ids
    # logging.debug(f'protected_ids: {protected_ids} '
    #               f'atom_contrib_list: {atom_contrib_list}'
    #                   )

    return protected_ids
