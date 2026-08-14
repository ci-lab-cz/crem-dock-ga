# import itertools
import logging
import multiprocessing
import os
import tempfile
import subprocess
import time
import re

from rdkit import Chem
from rdkit.Chem import AllChem

from vina import Vina
# FIX C1: easydock moved these modules into easydock.dock. See FIXES.md
try:
    from easydock.dock import preparation_for_docking
    from easydock.dock import gnina_dock, vina_dock, qvina_dock, vinagpu_dock
except ImportError:
    from easydock import preparation_for_docking
    from easydock import gnina_dock, vina_dock, qvina_dock, vinagpu_dock

import user_protected_atoms
from scripts.plif import get_hbdonor_ligand_atom_idx
import molecules
from multiprocessing import Pool
import sqlite3
from itertools import chain
from functools import partial
import database
from auxiliary import timed, run_with_timeout, _run_in_subprocess

ATOM_CONTRIB_TASK_TIMEOUT = 50
ATOM_CONTRIB_RD_TIMEOUT = 30


def _starmap_with_timeout(pool, func, args_iterable, timeout, task_name):
    """Run pool.apply_async over an iterable of args with per-task timeout."""
    arg_list = list(args_iterable)
    if not arg_list:
        return []

    async_results = [(args, pool.apply_async(func, args=args)) for args in arg_list]
    output = []
    for args, async_result in async_results:
        mol_id = args[0] if args else None
        try:
            res = async_result.get(timeout=timeout)
        except multiprocessing.TimeoutError:
            logging.warning(f'Timeout in {task_name} for mol {mol_id}')
            continue
        except Exception:
            logging.exception(f'Error in {task_name} for mol {mol_id}')
            continue
        if res:
            output.append(res)
    return output

# import multiprocessing, logging; multiprocessing.log_to_stderr(logging.DEBUG)
# @timed
def rescore_gnina(mol=None, config=None, ligand_pdbqt_string=None, ncpu_per_complex=1):
    """

    :param config:
    :param mol:
    :param ligand_pdbqt_string:
    :param ncpu_per_complex:
    :return:  Score of the current pose
    """


    mol_id = None
    if mol:
        ligand_pdbqt_string = preparation_for_docking.ligand_preparation(mol, boron_replacement=False)[0]
        mol_id = mol.GetProp('_Name')
        mol_block =  Chem.MolToMolBlock(mol)
    else:
        mol_block = None


    config = gnina_dock.__parse_config(config)

    output_fd, output_fname = tempfile.mkstemp(suffix='_masking_output.pdbqt', text=True)
    ligand_fd, ligand_fname = tempfile.mkstemp(suffix='_ligand.pdbqt', text=True)

    try:
        with open(ligand_fname, 'w') as f:
            f.write(ligand_pdbqt_string)

        cmd = f'{config["script_file"]} --receptor {config["protein"]} --ligand {ligand_fname} --out {output_fname} ' \
              f'--config {config["protein_setup"]} --exhaustiveness {config["exhaustiveness"]} ' \
              f'--seed {config["seed"]} --scoring {config["scoring"]} ' \
              f'--cpu {ncpu_per_complex} --addH False --cnn_scoring {config["cnn_scoring"]} ' \
              f'--cnn {config["cnn"]} --num_modes 1 --score_only'

        # start_time = timeit.default_timer()
        subprocess.run(cmd, shell=True, check=True, capture_output=True,
                       text=True)  # this will trigger CalledProcessError and skip next lines
        # dock_time = round(timeit.default_timer() - start_time, 1)

        score, pdbqt_out = gnina_dock.__get_pdbqt_and_score(output_fname)

    finally:
        os.close(output_fd)
        os.close(ligand_fd)
        os.unlink(ligand_fname)
        os.unlink(output_fname)

    return mol_id, {'docking_score': score,
                    'mol_block': mol_block,
                    'pdb_block': pdbqt_out}
# @timed
def rescore_qvina(mol=None, config=None, ligand_pdbqt_string=None, ncpu_per_complex=1):
    """

    :param config:
    :param mol:
    :param ligand_pdbqt_string:
    :param ncpu_per_complex:
    :return:  Score of the current pose
    """
    # qvina2 after --score_only returns only log file, but not pdbqt
    def qvina_rescore_get_score(ligand_out_fname):
        with open(ligand_out_fname) as f:
            log_out = f.read()
        pattern = r'Affinity:\s*(-?\d+\.\d+)'
        matches = re.findall(pattern, log_out)
        # match = re.search(r'Affinity:\s*(-?[\d.]+)', log_out)
        if matches:
            score = round(float(matches[0]), 3)
        else:
            score = None
        return score

    # s = time.time()
    mol_id = None
    if mol:
        ligand_pdbqt_string = preparation_for_docking.ligand_preparation(mol, boron_replacement=False)[0]
        mol_id = mol.GetProp('_Name')
        mol_block =  Chem.MolToMolBlock(mol)
    else:
        mol_block = None


    config = qvina_dock.__parse_config(config)

    output_fd, output_fname = tempfile.mkstemp(dir=os.path.abspath('.'), suffix='_masking_output.pdbqt', text=True)
    ligand_fd, ligand_fname = tempfile.mkstemp(dir=os.path.abspath('.'), suffix='_ligand.pdbqt', text=True)
    # print(ligand_fname)

    try:
        with open(ligand_fname, 'w') as f:
            f.write(ligand_pdbqt_string)

        cmd = f'{config["script_file"]} --receptor {config["protein"]} --ligand {ligand_fname} ' \
              f'--config {config["protein_setup"]} --exhaustiveness {config["exhaustiveness"]} ' \
              f'--seed {config["seed"]} ' \
              f'--cpu {ncpu_per_complex} ' \
              f'--num_modes 1 ' \
              f'--score_only > {output_fname}'

        start_time = time.time()
        subprocess.run(cmd, shell=True, check=True, capture_output=True,
                       text=True)  # this will trigger CalledProcessError and skip next lines
        dock_time = round(time.time() - start_time, 1)

        # score, pdbqt_out = qvina_dock.__get_pdbqt_and_score(output_fname)
        score = qvina_rescore_get_score(output_fname)

    finally:
        os.close(output_fd)
        os.close(ligand_fd)
        os.unlink(ligand_fname)
        os.unlink(output_fname)

    # logging.debug(f'finish rescore qvina for in {round(time.time()-s)} s where dock_time is {dock_time} s')
    return mol_id, {'docking_score': score,
                    'mol_block': mol_block,
                    'pdb_block': ligand_pdbqt_string}
# @timed
def rescore_vinagpu(mol=None, config=None, ligand_pdbqt_string=None, ncpu_per_complex=1):
    """

    :param config:
    :param mol:
    :param ligand_pdbqt_string:
    :param ncpu_per_complex:
    :return:  Score of the current pose
    """


    mol_id = None
    if mol:
        ligand_pdbqt_string = preparation_for_docking.ligand_preparation(mol, boron_replacement=False)[0]
        mol_id = mol.GetProp('_Name')
        mol_block =  Chem.MolToMolBlock(mol)
    else:
        mol_block = None


    config = vinagpu_dock.__parse_config(config)

    output_fd, output_fname = tempfile.mkstemp(suffix='_masking_output.pdbqt', text=True)
    ligand_fd, ligand_fname = tempfile.mkstemp(suffix='_ligand.pdbqt', text=True)

    try:
        with open(ligand_fname, 'w') as f:
            f.write(ligand_pdbqt_string)

        cmd = f'{config["script_file"]} --receptor {config["protein"]} --ligand {ligand_fname} --out {output_fname} ' \
              f'--config {config["protein_setup"]} --thread 8000 ' \
              f'--seed {config["seed"]} ' \
              f'--num_modes 1 --score_only'

        # start_time = timeit.default_timer()
        subprocess.run(cmd, shell=True, check=True, capture_output=True,
                       text=True)  # this will trigger CalledProcessError and skip next lines
        # dock_time = round(timeit.default_timer() - start_time, 1)

        score, pdbqt_out = vinagpu_dock.__get_pdbqt_and_score(output_fname)

    finally:
        os.close(output_fd)
        os.close(ligand_fd)
        os.unlink(ligand_fname)
        os.unlink(output_fname)

    return mol_id, {'docking_score': score,
                    'mol_block': mol_block,
                    'pdb_block': pdbqt_out}
# @timed
def rescore_vina(mol=None, config=None, ligand_pdbqt_string=None, ncpu_per_complex=1):
    """

    :param config:
    :param mol:
    :param ligand_pdbqt_string:
    :return: Score of the current pose

    """
    mol_id = None
    if mol:
        ligand_pdbqt_string = preparation_for_docking.ligand_preparation(mol, boron_replacement=False)[0]
        mol_id = mol.GetProp('_Name')
        mol_block =  Chem.MolToMolBlock(mol)
    else:
        mol_block = None


    config = vina_dock.__parse_config(config)

    v = Vina(sf_name='vina', cpu=ncpu_per_complex, seed=config["seed"], no_refine=False, verbosity=0)
    v.set_receptor(rigid_pdbqt_filename=config["protein"])
    v.set_ligand_from_string(ligand_pdbqt_string)
    v.compute_vina_maps(center=config["center"], box_size=config['box_size'])
    return mol_id, {'docking_score': v.score()[0],
                    'mol_block' : mol_block,
                    'pdb_block': ligand_pdbqt_string}

# @timed
def calculate_and_add_to_db_atom_contribution(db_fname, population_replicas, ncpu, config,
                                              plif_protein_fname, dock_scoring,
                                              pool):
    """

    :param db_fname:
    :param population_replicas:
    :param ncpu:
    :param config:
    :param plif_protein_fname:
    :param dock_scoring: gnina or vina
    :return:
    """
    logging.debug(f"atom contrib param: {ncpu}, {config}, {dock_scoring}")

    population_replicas_smiles = list \
        (set([mol.GetProp('__smi') for population in population_replicas for mol in population.chromosomes]))

    conn = sqlite3.connect(db_fname, uri=True, isolation_level='DEFERRED')
    pdbqt_terms_mols_list = []
    try:
        cur = conn.cursor()

        # FIX C3: the pose column is pdb_block or raw_block depending on easydock. See FIXES.md
        raw_block_column = database.get_raw_block_column(conn)
        if raw_block_column is None:
            logging.warning('The output DB has neither a raw_block nor a pdb_block column, so the '
                            'docked poses cannot be read. Atom contribution is skipped.')
            return

        smiles = list(chain.from_iterable(cur.execute(
            f"SELECT smi FROM mols WHERE {raw_block_column} IS NOT NULL AND pdbqt_contribution IS NULL AND smi IN ({','.join('?' * len(population_replicas_smiles))})",
            population_replicas_smiles)))
        logging.debug(f'Length of smiles to calculate contributions: {len(smiles)}')

        if len(smiles) == 0:
            return

        pdbqt_terms_mols_list = database.get_terms(conn=conn,
                                                   smi_list=smiles,
                                                   terms=['id', raw_block_column, 'mol_block', 'docking_score', 'smi'])
        cur.close()
    finally:
        conn.close()
        conn = None

    s1=time.time()

    # ncpu_per_complex = 1
    # dock_in_parallel = max(ncpu // ncpu_per_complex, 1)
    # ncpu_per_complex = max(min(max(ncpu // len(pdbqt_terms_mols_list), 1), ncpu), 1)
    # ncpu_per_complex = min(max(self.ncpu // len(mols), 1), self.ncpu)

    # with multiprocessing.Pool(ncpu) as pool:
    logging.debug('start atom contribution calculation')
    # pool_ncpu = ncpu // ncpu_per_complex
    s = time.time()
    logging.debug('start atom contribution masking calculation')
    masked_pdbqt_with_molid_list = []  # (mol_id, atom_id, pdbqt_with_masked_atom, docking_score_initial)

    # with Pool(min(len(pdbqt_terms_mols_list), ncpu * 3)) as p:
    # FIX F9: skip molecules without a docking score. See FIXES.md
    pdbqt_terms_mols_list = [i for i in pdbqt_terms_mols_list if i[3] is not None]
    if not pdbqt_terms_mols_list:
        logging.warning('No molecule with both a pdb_block and a docking score. '
                        'Atom contribution calculation is skipped.')
        return
    for res in pool.starmap(masking,
                         [(i[0], i[1], float(i[3])) for i in pdbqt_terms_mols_list]):
        if res:
            masked_pdbqt_with_molid_list.extend(res)
    logging.debug(f'end atom contribution masking calculation {round(time.time()-s, 3)}s')
    logging.debug('start atom contribution docking calculation')
    atom_contrib_with_molid_dict = {}  # {mol_id: {atom_id: docking_score_diff}}
    # ncpu_per_complex = max([ncpu // len(masked_pdbqt_with_molid_list), ncpu_per_complex]) #+ 5  # +10
    # sort by pdbqt length
    masked_pdbqt_with_molid_list = sorted(masked_pdbqt_with_molid_list, key=lambda x: len(x[2]), reverse=True)

        # with Pool(ncpu) as p:
    # dock_in_parallel = min(ncpu, len(masked_pdbqt_with_molid_list))
    # ncpu_per_complex = max(ncpu // dock_in_parallel, 1) + 1
    # dock_in_parallel = max(ncpu // ncpu_per_complex, 2)
    # ncpu_per_complex = max(ncpu // dock_in_parallel, 1) + 3

    dock_in_parallel = len(masked_pdbqt_with_molid_list)
    ncpu_per_complex = 1 #max(10, ncpu//dock_in_parallel)

    # with multiprocessing.Pool(dock_in_parallel) as pool:
    # logging.debug(
    #     f'masking data: {len(masked_pdbqt_with_molid_list)}. {ncpu_per_complex} {ncpu} processes: {pool._processes}')
    s = time.time()
    for res in pool.imap_unordered(partial(masking_docking,
                             scoring=dock_scoring, config=config,
                             ncpu_per_complex=ncpu_per_complex),
                         masked_pdbqt_with_molid_list):
            if res:
                mol_id, atom_id, score_diff = res
                if mol_id in atom_contrib_with_molid_dict.keys():
                    atom_contrib_with_molid_dict[mol_id].update({atom_id: score_diff})
                else:
                    atom_contrib_with_molid_dict[mol_id] = {atom_id: score_diff}
    logging.debug(f'end atom contribution docking calculation {len(masked_pdbqt_with_molid_list)}. '
                  f'{ncpu_per_complex} {ncpu} {dock_in_parallel} in {round(time.time()-s, 3)}s')

    logging.debug('start atom contribution from docking calculation')

    s = time.time()
    masking_res_list = []
    for mol_id, pdbqt_block, mol_block, _, smi in pdbqt_terms_mols_list:
        if mol_id not in atom_contrib_with_molid_dict:
            logging.warning(f'Skip atom contribution aggregation: no docking results for mol {mol_id}')
            continue
        masking_res_list.append((mol_id, pdbqt_block, mol_block, smi, atom_contrib_with_molid_dict[mol_id]))

    mol_atom_contribution_res_list = []
    # logging.debug(f'collect masking res in {round(time.time()-s, 3)}')

    mol_atom_contribution_res_list = _starmap_with_timeout(
        pool=pool,
        func=partial(
            get_molidx_atom_contribution,
            plif_protein_fname=plif_protein_fname,
            scoring=dock_scoring),
        args_iterable=masking_res_list,
        timeout=ATOM_CONTRIB_TASK_TIMEOUT,
        task_name='get_molidx_atom_contribution'
    )
    logging.debug(f'end atom contribution from docking calculation in {round(time.time()-s, 3)}s')
    logging.debug(f'end atom contribution calculation in {round(time.time()-s1, 3)}s')


    conn = sqlite3.connect(db_fname)
    try:
        logging.debug('start updating pdbqt contribution to db')
        database.update_pdbqt_contrib_db(conn, pdbqt_contrib_list=mol_atom_contribution_res_list)
        logging.debug('finish updating pdbqt contribution to db')
    finally:
        conn.close()

# @timed
def mask_atoms_by_H(ligand_pdbqt):
    '''

    :param ligand_pdbqt:
    :return: generator of pdbqt file string for each masked atom
    '''

    ligand_pdbqt_lines = ligand_pdbqt.split('\n')
    ligand_pdbqt_lines = [i for i in ligand_pdbqt_lines if not i.startswith('MODEL') and not i.startswith('ENDMDL')]
    for n, line in enumerate(ligand_pdbqt_lines):
        if line.startswith('ATOM') or line.startswith('HETATM'):
            atom_id = int(line[6:11])
            atom_name = line[12:16].strip()
            atom_type = line[77:80].strip()

            new_line = line
            new_line = new_line[:12] + ' H  ' + new_line[16:]
            new_line = new_line[:77] + 'H ' + new_line[80:]
            try:
                assert len(new_line) == len(line)
            except AssertionError as e:
                logging.exception(f'Error with masking: {e}')
                return

            tmp_mol = '\n'.join(ligand_pdbqt_lines[:n] + [new_line] + ligand_pdbqt_lines[n + 1:])
            yield tmp_mol, (atom_id, atom_name, atom_type)

# @timed
def masking_docking(masked_pdbqt_with_molid_tuple,
                    scoring, config, ncpu_per_complex):
    """

    :return:
    """
    mol_id, atom_id, tmp_pdbqt_with_masked_atom, docking_score_initial = masked_pdbqt_with_molid_tuple
    output, score_diff = None, None

    def _rescore():
        res = None
        if scoring == 'gnina' or scoring == 'smina':
            _, res = rescore_gnina(ligand_pdbqt_string=tmp_pdbqt_with_masked_atom,
                                   config=config, ncpu_per_complex=ncpu_per_complex)
        if scoring == 'vina':
            _, res = rescore_vina(ligand_pdbqt_string=tmp_pdbqt_with_masked_atom,
                                  config=config, ncpu_per_complex=ncpu_per_complex)
        if scoring == 'qvina':
            _, res = rescore_qvina(ligand_pdbqt_string=tmp_pdbqt_with_masked_atom,
                                   config=config, ncpu_per_complex=ncpu_per_complex)
        if scoring == 'vina-gpu':
            _, res = rescore_vinagpu(ligand_pdbqt_string=tmp_pdbqt_with_masked_atom,
                                     config=config, ncpu_per_complex=ncpu_per_complex)
        return res

    try:
        output = run_with_timeout(_rescore, timeout=100)
    except TimeoutError:
        logging.warning(f'Timeout in masking_docking for mol {mol_id}, atom {atom_id}')
        return None

    # output = _rescore()
    # FIX F9: a missing score is a failed rescoring, not an error. See FIXES.md
    if output and output.get('docking_score') is not None:
        score = output['docking_score']
        if scoring == 'gnina':
            score_diff = round(docking_score_initial - score, 2)
        else:
            score_diff = round(score - docking_score_initial, 2)
    else:
        logging.warning(f'No docking score returned when masking atom {atom_id} of mol {mol_id}')

    # logging.debug(f"finish masked pdbqt for {mol_id} {len(tmp_pdbqt_with_masked_atom)} {len(tmp_pdbqt_with_masked_atom.splitlines())} in {round(time.time()-s, 3)}s")
    return mol_id, atom_id, score_diff

# @timed
def masking(mol_id, pdbqt_block, docking_score_initial):
    res = []
    for result in mask_atoms_by_H(pdbqt_block):
        if result:
            tmp_pdbqt_with_masked_atom, (atom_id, atom_name, atom_type) = result
            res.append((mol_id, atom_id, tmp_pdbqt_with_masked_atom, docking_score_initial))
    return res

# @timed
def get_molidx_atom_contribution(mol_id, pdbqt_block, mol_block, smi,
                                 atom_contributions_dict, plif_protein_fname, scoring):
    pdbqt_bfactor = get_pdbqt_bfactor(pdbqt_block, atom_contributions_dict)
    mol_from_molblock = Chem.AddHs(Chem.MolFromMolBlock(mol_block, removeHs=False), addCoords=True)

    mol_atom_contributions_idx_list = get_mol_contrib_list(ref_mol=mol_from_molblock,
                                                           pdbqt_block=pdbqt_block,
                                                           pdbqt_atom_contributions_dict=atom_contributions_dict,
                                                           plif_protein_fname=plif_protein_fname,
                                                           mol_id=mol_id)
    if not mol_atom_contributions_idx_list:
        return str(pdbqt_bfactor), None, None, None, mol_id

    protected_mol_atom_ids = _run_in_subprocess(
        get_protected_contrib_mol_atom_ids,
        args=(mol_from_molblock, mol_atom_contributions_idx_list, scoring),
        kwargs={'smi': smi},
        timeout=ATOM_CONTRIB_RD_TIMEOUT,
        task_name='get_protected_contrib_mol_atom_ids',
        mol_id=mol_id)
    if protected_mol_atom_ids is None:
        protected_mol_atom_ids = []

    res = _run_in_subprocess(
        get_protected_contrib_smi_atom_canon_ids,
        args=(mol_from_molblock, smi, protected_mol_atom_ids),
        timeout=ATOM_CONTRIB_RD_TIMEOUT,
        task_name='get_protected_contrib_smi_atom_canon_ids',
        mol_id=mol_id)


    # output = run_with_timeout(_rescore, timeout=120)
    # except TimeoutError:
    #     logging.warning(f'Timeout in masking_docking for mol {mol_id}, atom {atom_id}')
    #     return None
    if res:
        protected_smi_atom_canon_ids, protected_smi_ele_list = res
    else:
        return str(pdbqt_bfactor), None, None, None, mol_id


    return (str(pdbqt_bfactor), str(mol_atom_contributions_idx_list), str(protected_smi_atom_canon_ids),
            str(protected_smi_ele_list), mol_id)


# def masking(mol_id, pdbqt_block): #, mol_block, docking_score_initial, config,
#             #plif_protein_fname, scoring, ncpu_per_complex=1):
#     """
#
#     :param mol_id:
#     :param pdbqt_block:
#     :param mol_block:
#     :param docking_score_initial:
#     :param config:
#     :param plif_protein_fname: pdb of protein with Hs for plifs calculation
#     :param scoring: gnina, smina, vina
#     :param ncpu_per_complex:
#     :return:
#     """
#     # atom_contributions_dict = {}
#     for tmp_pdbqt_with_masked_atom, (atom_id, atom_name, atom_type) in mask_atom_by_atom(pdbqt_block):
#         return tmp_pdbqt_with_masked_atom, atom_id, mol_id
#         # output = None
#         # if scoring == 'gnina' or scoring == 'smina':
#         #     _, output = rescore_gnina(ligand_pdbqt_string=tmp_pdbqt_with_masked_atom, config=config, ncpu_per_complex=ncpu_per_complex)
#         # if scoring == 'vina':
#         #     _, output = rescore_vina(ligand_pdbqt_string=tmp_pdbqt_with_masked_atom, config=config, ncpu_per_complex=ncpu_per_complex)
#         #
#         # if output:
#         #     score = output['docking_score']
#         #     if scoring == 'gnina':
#         #         atom_contributions_dict[atom_id] = round(docking_score_initial - score, 2)
#         #     else:
#         #         atom_contributions_dict[atom_id] = round(score - docking_score_initial, 2)
#
#     # pdbqt_bfactor = get_pdbqt_bfactor(pdbqt_block, atom_contributions_dict)
#     #
#     # mol = Chem.AddHs(Chem.MolFromMolBlock(mol_block, removeHs=False), addCoords=True)
#     #
#     # mol_atom_contributions_idx_list = get_mol_contrib_list(ref_mol=mol,
#     #                                                        pdbqt_block=pdbqt_block,
#     #                                                        pdbqt_atom_contributions_dict=atom_contributions_dict,
#     #                                                        plif_protein_fname=plif_protein_fname,
#     #                                                        mol_id=mol_id)
#     # if not mol_atom_contributions_idx_list:
#     #     return mol_id, pdbqt_bfactor, [], []
#     #
#     # protected_atoms = get_protected_contrib_atom_ids(mol=mol,
#     #                                                  atom_contrib_list=mol_atom_contributions_idx_list, scoring=scoring, smi=mol_block)
#     #
#     # return mol_id, pdbqt_bfactor, mol_atom_contributions_idx_list, protected_atoms

# @timed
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
            contrib = ligand_atom_weights.get(atom_id)
            if contrib is None:
                logging.warning(f'Missing atom contribution for atom {atom_id}; using None')
                contrib = None #0.0
            new_line = line[:60] + ' ' + str(contrib).rjust(5) + line[66:]  # 60 66
            try:
                assert len(new_line) == len(line)
            except AssertionError as e:
                logging.exception(f'pdbqt_factor contribution error: {len(new_line)} != {len(line)} {pdb_block_lines}')
                return None
            new_pdb.append(new_line)
        else:
            new_pdb.append(line)

    new_pdb_string = '\n'.join(new_pdb)
    return new_pdb_string


# TODO ref_mol or mol block instead of smiles
# @timed
def get_mol_contrib_list(ref_mol, pdbqt_block, pdbqt_atom_contributions_dict,
                         plif_protein_fname, mol_id):
    """

    :param ref_mol:
    :param pdbqt_block:
    :param pdbqt_atom_contributions_dict:
    :param plif_protein_fname:
    :return: [(mol_atom_idx, canon_idx, atom_symbol, pdbqt_atom_contributions, True/False if atom_id is a HBDonor - to protect important Hs)), ]
    """

    def get_mol_and_pdbqt_match(_ref_mol, _pdbqt_block):
        # ref_mol =  Chem.AddHs(Chem.MolFromSmiles(_smi))
        # ref_mol =  Chem.AddHs(Chem.MolFromMolBlock(mol_block), )
        # use meeko instead ?

        mol_pdbqt = Chem.MolFromPDBBlock(
            '\n'.join([i[:66] for i in _pdbqt_block.split('ENDMDL')[0].split('\n') if not i.startswith('MODEL')]),
            removeHs=False)

        # try:
        #     pdbqt_mol = PDBQTMolecule(pdbqt_block, is_dlg=False, skip_typing=True, poses_to_read=1)
        #     rdkitmol_list = RDKitMolCreate.from_pdbqt_mol(pdbqt_mol)
        #     rdkit_mol = rdkitmol_list[0]
        # except Exception:
        #     traceback.print_exc()
        #     sys.stderr.write(f"Parsing PDB was failed: {mol_id}\n")
        #     return None

        template_mol_ = Chem.Mol(_ref_mol)
        template_mol_ = Chem.RemoveHs(template_mol_)
        template_mol_ = Chem.AddHs(template_mol_, explicitOnly=False,
                                   onlyOnAtoms=[a.GetIdx() for a in template_mol_.GetAtoms() if
                                                a.GetAtomicNum() != 6], addCoords=True)

        # assign_start = time.time()
        mol = AllChem.AssignBondOrdersFromTemplate(template_mol_, mol_pdbqt)
        # logging.debug(f'AssignBondOrdersFromTemplate took {round(time.time() - assign_start, 3)}s for {mol_id}')
        Chem.SanitizeMol(mol)
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True, flagPossibleStereoCenters=True)

        return mol

    mol_atom_contributions_list = []

    try:
        pdbqt_mol = get_mol_and_pdbqt_match(_ref_mol=ref_mol, _pdbqt_block=pdbqt_block)
    except Exception as e:
        logging.error(f"Parsing atom contributions from PDBQT was failed: {mol_id}. {e}")
        return None

    match_start = time.time()
    mol_match = ref_mol.GetSubstructMatches(pdbqt_mol, maxMatches=2)  # use smi for substract match? for neutralization
    # logging.debug(f'GetSubstructMatches (ref vs pdbqt) took {round(time.time()-match_start, 3)}s for {mol_id}')
    if len(mol_match) != 1 or len(mol_match[0]) != len(pdbqt_atom_contributions_dict.keys()):
        logging.warning(f'Not uniq match between pdbqt and mol: {mol_id} '
                        f'(matches: {len(mol_match)}, pdbqt atoms: {len(pdbqt_atom_contributions_dict)})')
        return None

    hbdonor_start = time.time()
    hbdonor_ligand_pdbqt_idxs = get_hbdonor_ligand_atom_idx(mol=pdbqt_mol, plif_protein_fname=plif_protein_fname,
                                                            sanitize_protein=True)
    logging.debug(f'get_hbdonor_ligand_atom_idx took {round(time.time()-hbdonor_start, 3)}s for {mol_id}')
    # ncpu=1)
    for pdbqt_atom_idx, mol_atom_idx in enumerate(mol_match[0], 1):  # start from 1 to align pdbqt format numeration
        canon_idx = user_protected_atoms.get_canon_for_atom_idx(ref_mol, [mol_atom_idx])[0]
        user_protected_atoms.check_canon_atomidx(mol=ref_mol, atom_id=mol_atom_idx, canon_idx=canon_idx)

        contrib_value = pdbqt_atom_contributions_dict[pdbqt_atom_idx]
        if contrib_value is None:
            logging.warning(f'Atom contribution missing for mol {mol_id} atom {pdbqt_atom_idx}; skipping')
            continue

        mol_atom_contributions_list.append(
            (mol_atom_idx, canon_idx, ref_mol.GetAtomWithIdx(mol_atom_idx).GetSymbol(),
             contrib_value,
             pdbqt_atom_idx - 1 in hbdonor_ligand_pdbqt_idxs))  # -1 to align rdkit and pdbqt indexing

    mol_atom_contributions_list = sorted(mol_atom_contributions_list, key=lambda x: x[3], reverse=True)
    return mol_atom_contributions_list

# @timed
def get_protected_contrib_mol_atom_ids(mol, atom_contrib_list, scoring, smi=None):
    """

    :param mol:
    :param atom_contrib_list:
    :param scoring:
    :return:
    """
    to_protect_heavy_ids, to_protect_Hs_ids = [], []

    if not atom_contrib_list:
        return []

    # 5%
    scoring_tresholds_heavy_atom = {'vina': 0.6,
                                    'qvina': 0.6,
                                    'vina-gpu': None,
                                    'smina': 0.6,
                                    'gnina': 0.4}

    logging.debug(f'atom contrib: {scoring_tresholds_heavy_atom[scoring]}')

    for (atom_id, canon_idx, atom_name, value, is_hbdonor) in atom_contrib_list:
        atom_id, canon_idx, value = int(atom_id), int(canon_idx), float(value)
        user_protected_atoms.check_canon_atomidx(mol=mol, atom_id=atom_id, canon_idx=canon_idx)
        if atom_name == 'H':
            value = round(value, 2)
            # if value < 0 and is_hbdonor:
            #     smi_debug = smi if smi else mol.GetProp('__smi')
            #     logging.debug(
            #         f'Negative contrib: {atom_id}, {canon_idx}, {atom_name}, {value}, {is_hbdonor} {smi_debug}')
                # to_protect_Hs_ids.append(atom_id)
            if value >= 0:
                # logging.debug(f'{atom_id}, {canon_idx}, {atom_name}, {value}, {is_hbdonor}')
                if is_hbdonor or value >= 0.3:
                    to_protect_Hs_ids.append(atom_id)
            # elif value >= 0.3:
            #     to_protect_Hs_ids.append(atom_id)
        if atom_name != 'H' and value >= scoring_tresholds_heavy_atom[scoring]:
            to_protect_heavy_ids.append(atom_id)

    protected_ids = to_protect_heavy_ids + to_protect_Hs_ids
    # logging.debug(f'protected_ids: {protected_ids} '
    #               f'atom_contrib_list: {atom_contrib_list}')

    return protected_ids

# @timed
def get_protected_contrib_smi_atom_canon_ids(mol, smi, protected_mol_ids):
    """

    :param mol:
    :param protected_mol_ids:
    :param smi:
    :return:
    """

    smi_mol = Chem.AddHs(Chem.MolFromSmiles(smi))

    protected_ids_ele = [mol.GetAtomWithIdx(idx).GetSymbol() for idx in protected_mol_ids]
    heavy_atoms_idxs_with_allprotectedHs = molecules.get_heavy_atoms_with_all_protected_Hs(
        mol, protected_mol_ids)

    for i in protected_mol_ids:
        mol.GetAtomWithIdx(i).SetIntProp('__tmp', 1)
    for i in heavy_atoms_idxs_with_allprotectedHs:
        # assert mol_to_mutate_withHs.GetAtomWithIdx(i).
        mol.GetAtomWithIdx(i).SetIntProp('__tmp_protect_all_Hs', 1)

    # neutralization_start = time.time()
    mol_neutralized = Chem.AddHs(molecules.neutralize_atoms(Chem.RemoveHs(mol)), addCoords=True)

    try:
        assert Chem.MolToSmiles(Chem.RemoveHs(mol_neutralized), isomericSmiles=False) == Chem.MolToSmiles(Chem.MolFromSmiles(smi), isomericSmiles=False)
    # except AssertionError as e:
    except Exception as e:
        logging.exception(f' Contribution mol-smi match error: Mol '
         f' does not equal to Smi: {smi} {e}')
        # logging.debug(f'neutralization + SMILES equality check took {round(time.time()-neutralization_start, 3)}s for {smi}')
        return None
    # logging.debug(f'neutralization + SMILES equality check took {round(time.time()-neutralization_start, 3)}s for {smi}')


    protected_ids_after_neutralization = []
    for a in mol_neutralized.GetAtoms():
        if a.HasProp('__tmp') and a.GetIntProp('__tmp'):
            protected_ids_after_neutralization.append(a.GetIdx())
            a.ClearProp('__tmp')
        if a.HasProp('__tmp_protect_all_Hs') and a.GetIntProp('__tmp_protect_all_Hs'):
            Hs_with_heavy_atom_idxs = list \
                (molecules.get_Hs_atoms_bound_to_heavy_atom(mol_neutralized,
                                                            heavy_idx=a.GetIdx()))
            protected_ids_after_neutralization.extend(Hs_with_heavy_atom_idxs)
            a.ClearProp('__tmp_protect_all_Hs')

    protected_ids_after_neutralization = list(set(protected_ids_after_neutralization))
    # # check transfer
    protected_ids_after_neutralization_ele = [mol_neutralized.GetAtomWithIdx(idx).GetSymbol() for idx
                                              in protected_ids_after_neutralization]
    try:
        assert all([i in protected_ids_ele for i in protected_ids_after_neutralization_ele])
    except AssertionError as e:
        logging.exception(f'Atom contribution error. Not corresponded protected_ids_ele before and after neutralization: '
                      f'{protected_ids_ele} and {protected_ids_after_neutralization_ele}'
                        f'for {smi} '
                      f'{e}')
        return None

    # protected_canon_ids_after_neutralization = user_protected_atoms.get_canon_for_atom_idx(mol_neutralized, protected_ids_after_neutralization)

    match_start = time.time()
    mol_match = smi_mol.GetSubstructMatches(mol_neutralized, useChirality=False, maxMatches=2)
    logging.debug(f'GetSubstructMatches (smi vs neutralized) took {round(time.time()-match_start, 3)}s for {smi}')
    try:
        assert len(mol_match) == 1
    except AssertionError as e:
        logging.exception(f'No unique match smi-mol: {smi} for atom contributions '
                      f'{e}')
        return None

    protected_canon_ids_smi = []
    protected_canon_ele_smi = []
    for mol_atom_idx, smi_atom_idx in enumerate(mol_match[0], 0):
        if mol_atom_idx in protected_ids_after_neutralization:
            canon_idx = user_protected_atoms.get_canon_for_atom_idx(smi_mol, [smi_atom_idx])[0]
            user_protected_atoms.check_canon_atomidx(mol=smi_mol, atom_id=smi_atom_idx, canon_idx=canon_idx)
            atom_ele =  smi_mol.GetAtomWithIdx(smi_atom_idx).GetSymbol()
            protected_canon_ids_smi.append(canon_idx)
            protected_canon_ele_smi.append(atom_ele)

    return protected_canon_ids_smi, protected_canon_ele_smi
