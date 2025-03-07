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


from easydock import preparation_for_docking, read_input
from easydock import gnina_dock

import user_protected_atoms

from multiprocessing import Pool

from functools import partial


def rescore_gnina(config, mol=None, ligand_pdbqt=None):

    if mol:
        ligand_pdbqt = preparation_for_docking.ligand_preparation(mol, boron_replacement=False)

    config =  gnina_dock.__parse_config(config)

    output_fd, output_fname = tempfile.mkstemp(suffix='_masking_output.pdbqt', text=True)
    ligand_fd, ligand_fname = tempfile.mkstemp(suffix='_ligand.pdbqt', text=True)

    # output_fname = tempfile.NamedTemporaryFile(suffix='_masking_output.pdbqt', delete=False, dir=os.path.abspath(os.path.curdir))
    # ligand_fname = tempfile.NamedTemporaryFile(suffix='_masking_ligand.pdbqt', delete=False, dir=os.path.abspath(os.path.curdir))
    try:
        with open(ligand_fname, 'w') as f:
            f.write(ligand_pdbqt)

        cmd = f'{config["script_file"]} --receptor {config["protein"]} --ligand {ligand_fname} --out {output_fname} ' \
              f'--config {config["protein_setup"]} --exhaustiveness {config["exhaustiveness"]} ' \
              f'--seed {config["seed"]} --scoring {config["scoring"]} ' \
              f'--cpu {config["ncpu"]} --addH False --cnn_scoring {config["cnn_scoring"]} ' \
              f'--cnn {config["cnn"]} --num_modes 1 --score_only'

        start_time = timeit.default_timer()
        subprocess.run(cmd, shell=True, check=True, capture_output=True,
                       text=True)  # this will trigger CalledProcessError and skip next lines
        dock_time = round(timeit.default_timer() - start_time, 1)

        score, pdbqt_out = gnina_dock.__get_pdbqt_and_score(output_fname)
        output = {'docking_score': score,
                  'pdb_block': pdbqt_out,
                  'mol_block': '',
                  'dock_time': dock_time}

    finally:
        os.close(output_fd)
        os.close(ligand_fd)
        os.unlink(ligand_fname)
        os.unlink(output_fname)

    return output

def mask_atom_by_atom(ligand_pdbqt):
    '''

    :param ligand_pdbqt:
    :return: generator of pdbqt strings for each masked atom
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

def mp_masking(pdbqt_terms_tuple, config):
    """

    :param pdbqt_terms_tuple: (mol_id, pdbqt_block, docking_score)
    :param config: docking config file
    :return:
    """
    res = masking(*pdbqt_terms_tuple, config=config)
    return res

def masking(mol_id, pdbqt_block, smi, docking_score_initial, config, minimize=False):
    """

    :param mol_id:
    :param pdbqt_block:
    :param smi:
    :param docking_score_initial:
    :param config:
    :param minimize: bool. Minimize=True for Vina and Minimize=False for Gnina
    :return:
    """
    atom_contributions_dict = {}
    for tmp_pdbqt_with_masked_atom, (atom_id, atom_name, atom_type) in mask_atom_by_atom(pdbqt_block):
        output = rescore_gnina(ligand_pdbqt=tmp_pdbqt_with_masked_atom, config=config)
        atom_contributions_dict[atom_id] = round(docking_score_initial - output['docking_score'], 2)
        # if minimize: # vina docking score
        #     atom_contributions_dict[atom_id] *= -1

    pdbqt_bfactor = get_pdbqt_bfactor(pdbqt_block, atom_contributions_dict)

    mol_atom_contributions_idx_list = get_mol_pdbqt_match(smi=smi,
                        pdbqt_block=pdbqt_block,
                        pdbqt_atom_contributions_dict=atom_contributions_dict)

    return mol_id, pdbqt_bfactor, mol_atom_contributions_idx_list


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


def get_mol_pdbqt_match(smi, pdbqt_block, pdbqt_atom_contributions_dict):
    """

    :param smi:
    :param pdbqt_block:
    :param pdbqt_atom_contributions_dict:
    :return: [(mol_idx, canon_idx, atom_symbol, pdbqt_atom_contributions)), ]
    """

    mol_atom_contributions_list = []

    ref_mol = Chem.MolFromSmiles(smi)
    ref_mol = Chem.AddHs(ref_mol)

    mol_pdbqt = Chem.MolFromPDBBlock('\n'.join([i[:66] for i in pdbqt_block.split('ENDMDL')[0].split('\n') if not i.startswith('MODEL')]),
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
    for pdbqt_idx, mol_idx in enumerate(mol_match[0], 1):
        canon_idx = user_protected_atoms.get_canon_for_atom_idx(ref_mol, [mol_idx])[0]
        try:
            assert mol_idx == user_protected_atoms.get_atom_idxs_for_canon(ref_mol, [canon_idx])[0]
        except Exception as e:
            logging.exception(f' {e} {mol_idx} {user_protected_atoms.get_atom_idxs_for_canon(ref_mol, [canon_idx])[0]}')
            exit()
        mol_atom_contributions_list.append(
            (mol_idx, canon_idx, ref_mol.GetAtomWithIdx(mol_idx).GetSymbol(), pdbqt_atom_contributions_dict[pdbqt_idx]))

    mol_atom_contributions_list = sorted(mol_atom_contributions_list, key=lambda x: x[3], reverse=True )

    return mol_atom_contributions_list
