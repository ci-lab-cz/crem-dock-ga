import atexit
import inspect
import logging
import os
import sqlite3
import tempfile
import time
from functools import partial
from multiprocessing import Pool
from itertools import chain
import yaml

import pandas as pd
from easydock import database as eadb
from easydock.auxiliary import mol_name_split
from rdkit import Chem
from rdkit.Chem import QED
from rdkit.Chem.Crippen import MolLogP
from rdkit.Chem.Descriptors import MolWt
from rdkit.Chem.rdMolDescriptors import CalcTPSA

from auxiliary import calc_rtb
from molecules import (get_diversity_scaffold, get_isomers, get_rmsd,
                       get_rmsd_for_protected_part, calc_tanimoto_similarity)
from scripts import plif
from user_protected_atoms import get_canon_for_atom_idx, get_protected_canon_ids
# import multiprocessing, logging; multiprocessing.log_to_stderr(logging.DEBUG)
from auxiliary import timed
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')


def create_db(fname, args, args_to_save):
    """
    Creates a DB using the corresponding function from moldock and adds some new columns and a table to it
    :param fname: file name of output DB
    :param args: argparse namespace
    :param args_to_save: list of arg names which values are file names which content should be stored as separate
                         fields in setup table
    :return:
    """
    # FIX C2: easydock changed the create_db/populate_setup_db signatures. See FIXES.md
    if 'args_to_save' in inspect.signature(eadb.create_db).parameters:
        eadb.create_db(fname, args, args_to_save, ('protein', 'protein_setup'), unique_smi=True)
        eadb.populate_setup_db(fname, args, args_to_save, ('protein', 'protein_setup'))
    else:
        eadb.create_db(fname, args, unique_smi=True)
        eadb.populate_setup_db(fname, args)
    conn = sqlite3.connect(fname)
    cur = conn.cursor()
    # cur.execute("PRAGMA journal_mode=WAL")
    cur.execute("ALTER TABLE mols ADD iteration INTEGER")
    cur.execute("ALTER TABLE mols ADD parent_id TEXT")
    cur.execute("ALTER TABLE mols ADD parent_original_id TEXT")
    cur.execute("ALTER TABLE mols ADD mw REAL")
    cur.execute("ALTER TABLE mols ADD rtb INTEGER")
    cur.execute("ALTER TABLE mols ADD logp REAL")
    cur.execute("ALTER TABLE mols ADD tpsa REAL")
    cur.execute("ALTER TABLE mols ADD qed REAL")
    cur.execute("ALTER TABLE mols ADD rmsd REAL")
    cur.execute("ALTER TABLE mols ADD plif_sim REAL")
    cur.execute("ALTER TABLE mols ADD tanimoto REAL")
    cur.execute("ALTER TABLE mols ADD protected_user_canon_ids TEXT DEFAULT NULL")
    cur.execute("ALTER TABLE mols ADD protected_fragment TEXT DEFAULT NULL")
    cur.execute("ALTER TABLE mols ADD protected_contrib_canon_ids TEXT DEFAULT NULL")
    cur.execute("ALTER TABLE mols ADD protected_contrib_ele TEXT DEFAULT NULL")
    cur.execute("ALTER TABLE mols ADD pdbqt_contribution TEXT DEFAULT NULL")
    cur.execute("ALTER TABLE mols ADD mol_atom_contribution_map TEXT DEFAULT NULL")
    cur.execute("ALTER TABLE mols ADD scaffold TEXT DEFAULT NULL")
    conn.commit()
    conn.close()


def _ensure_population_state_table(cur):
    """Create the exact population-checkpoint table for new or upgraded output DBs."""
    cur.execute("""CREATE TABLE IF NOT EXISTS zgenetic_population_state
                (
                 iteration INTEGER NOT NULL,
                 population_id INTEGER NOT NULL,
                 position INTEGER NOT NULL,
                 smi TEXT NOT NULL,
                 lifetime INTEGER NOT NULL CHECK (lifetime >= 0),
                 PRIMARY KEY (iteration, population_id, position)
                )""")


def add_genetic_columns(fname):
    conn = sqlite3.connect(fname)
    cur = conn.cursor()
    # cur.execute("PRAGMA journal_mode=WAL")
    cur.execute("ALTER TABLE mols ADD fcsp3_bm REAL")
    cur.execute("ALTER TABLE mols ADD mol_fitness REAL")
    cur.execute("""CREATE TABLE IF NOT EXISTS zgenetic_iteration
            (
              population_id INTEGER PRIMARY KEY,
              population_set TEXT
            )""")
    _ensure_population_state_table(cur)

    cur.execute("ALTER TABLE setup ADD genetic_params TEXT")

    cur.execute("""CREATE TABLE IF NOT EXISTS zgenetic_log
                (
                 iteration INTEGER PRIMARY KEY,
                 population_id INTEGER,
                 population_set TEXT,
                 population_smiset TEXT,
                 population_n_uniqsmi INTEGER,
                 fitness REAL
                )""")
    conn.commit()
    conn.close()


def ensure_column_exists(db_fname, table, column_name, column_def):
    """
    Add column if it is missing from table schema.
    """
    with sqlite3.connect(db_fname) as conn:
        cur = conn.cursor()
        cur.execute(f"PRAGMA table_info({table})")
        existing_cols = [row[1] for row in cur.fetchall()]
        if column_name not in existing_cols:
            cur.execute(f"ALTER TABLE {table} ADD {column_name} {column_def}")
            conn.commit()
        cur.close()


def ensure_diversity_scaffolds(conn):
    """Ensure and backfill the diversity-scaffold key used by DB population filling.

    Existing output databases predate the column. Backfilling is intentionally performed only when
    scaffold-aware selection or archive filling needs it; newly inserted molecules always store the
    value directly.

    :param conn: connection to the output DB
    :return: (number filled, number which could not be calculated)
    """
    cur = conn.cursor()
    columns = {row[1] for row in cur.execute("PRAGMA table_info(mols)")}
    if 'scaffold' not in columns:
        cur.execute("ALTER TABLE mols ADD scaffold TEXT DEFAULT NULL")

    # Empty Murcko scaffolds were used by an earlier draft. They must be converted too, otherwise
    # every ringless molecule would incorrectly share one diversity key.
    missing = list(cur.execute(
        "SELECT smi FROM mols WHERE scaffold IS NULL OR scaffold = '' ORDER BY smi"))
    updates = []
    n_failed = 0
    for (smi,) in missing:
        scaffold = get_diversity_scaffold(Chem.MolFromSmiles(smi))
        if scaffold is None:
            n_failed += 1
            continue
        updates.append((scaffold, smi))
    if updates:
        cur.executemany("UPDATE mols SET scaffold = ? WHERE smi = ?", updates)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_mols_scaffold ON mols(scaffold)")
    conn.commit()
    cur.close()
    if n_failed:
        logging.warning(f'Diversity scaffold calculation failed for {n_failed} DB molecules; '
                        f'they remain available only to fallback filling')
    return len(updates), n_failed

def save_genetic_params(fname, param):
    conn = sqlite3.connect(fname)
    cur = conn.cursor()
    cur.execute("""
        UPDATE setup SET genetic_params = ?
    """, (param,))
    conn.commit()
    conn.close()



def update_mutation_db(fname):
    conn = sqlite3.connect(fname)
    cur = conn.cursor()
    # cur.execute("PRAGMA journal_mode=WAL")
    cur.execute("ALTER TABLE mols ADD INTEGER")
    conn.commit()
    conn.close()


def get_min_max_terms(conn, terms):
    cur = conn.cursor()
    min_res = list(cur.execute(f"SELECT {','.join([f'min({i})' for i in terms])} FROM mols"))[0]
    max_res = list(cur.execute(f"SELECT {','.join([f'max({i})' for i in terms])} FROM mols"))[0]
    return min_res, max_res


def update_mol_fitness_db(conn, fitness_list):
    conn.executemany(f"""UPDATE mols
                            SET
                                mol_fitness = ?
                            WHERE
                                id = ?
                             """, fitness_list)
    conn.commit()


# def update_mol_iteration_log_db(conn, mol_id_list, n_iteration):
#     # for mol_id in mol_id_list:
#     cur = conn.cursor()
#     cur.executemany(f"""UPDATE mols
#                         SET
#                             iteration_log = ?
#                         WHERE
#                             id = ?
#                          """, [(n_iteration, mol_id) for mol_id in mol_id_list])
#     conn.commit()


# def update_mol_population_log_db(conn, fitness_list):
#     # for mol_id, gene_fitness in fitness_list:
#     cur = conn.cursor()
#     conn.executemany(f"""UPDATE mols
#                             SET
#                                 mol_fitness = ?
#                             WHERE
#                                 id = ?
#                              """, (gene_fitness, mol_id))
#     conn.commit()


def update_pdbqt_contrib_db(conn, pdbqt_contrib_list):
    cur = conn.cursor()
    cur.executemany(f"""UPDATE mols
                            SET
                                pdbqt_contribution = ?,
                                mol_atom_contribution_map = ?,
                                protected_contrib_canon_ids = ?,
                                protected_contrib_ele = ?
                            WHERE
                                id = ?
                             """, pdbqt_contrib_list)
    # for mol_id, pdbqt_contribution, mol_atom_contributions_dict, protected_smi_atom_canon_ids, protected_smi_ele_list in pdbqt_contrib_list:
    #     conn.execute(f"""UPDATE mols
    #                         SET
    #                             pdbqt_contribution = ?,
    #                             mol_atom_contribution_map = ?,
    #                             protected_contrib_canon_ids = ?,
    #                             protected_contrib_ele = ?
    #                         WHERE
    #                             id = ?
    #                          """, (pdbqt_contribution, str(mol_atom_contributions_dict), str(protected_smi_atom_canon_ids), str(protected_smi_ele_list), mol_id))
    conn.commit()
    cur.close()


def insert_starting_structures_to_db(fname, db_fname, prefix):
    """

    :param fname: SMILES or SDF with 3D coordinates
    :param db_fname: output DB
    :param prefix: string which will be added to all names
    :return:
    """
    data = []
    make_docking = True
    if fname.lower().endswith('.smi') or fname.lower().endswith('.smiles'):
        with open(fname) as f:
            for i, line in enumerate(f):
                stripped = line.strip()
                if not stripped or stripped.startswith('#'):
                    continue
                tmp = stripped.split()
                mol = Chem.MolFromSmiles(tmp[0])
                if mol is None:
                    raise ValueError(f'Invalid SMILES at line {i + 1} of {fname}: {tmp[0]}')
                smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
                name = tmp[1] if len(tmp) > 1 else '000-' + str(i).zfill(6)
                mol_mw, mol_rtb, mol_logp, mol_qed, mol_tpsa = calc_properties(mol)
                data.append((f'{prefix}-{name}' if prefix else name,
                             0,
                             smi,
                             mol_mw,
                             mol_rtb,
                             mol_logp,
                             mol_qed,
                             mol_tpsa,
                             1.0,
                             get_diversity_scaffold(mol)))
        cols = ['id', 'iteration', 'smi', 'mw', 'rtb', 'logp', 'qed', 'tpsa', 'tanimoto',
                'scaffold']
    elif fname.lower().endswith('.sdf') or fname.lower().endswith('.mol'):
        make_docking = False
        for i, mol in enumerate(Chem.SDMolSupplier(fname, removeHs=False)):
            if mol:
                name = mol.GetProp('_Name')
                if not name:
                    name = '000-' + str(i).zfill(6)
                mol.SetProp('_Name', name + '_0')
                mol = Chem.AddHs(mol, addCoords=True)
                scaffold = get_diversity_scaffold(mol)
                protected_user_canon_ids, protected_fragment_smiles = None, None
                if mol.HasProp('protected_user_ids'):
                    # rdkit numeration starts with 0 and sdf numeration starts with 1
                    protected_user_ids = [int(idx) - 1 for idx in mol.GetProp('protected_user_ids').split(',')]
                    protected_fragment_smiles = Chem.MolFragmentToSmiles(mol, protected_user_ids)
                    protected_user_canon_ids = ','.join(map(str, get_canon_for_atom_idx(mol, protected_user_ids)))
                mol_mw, mol_rtb, mol_logp, mol_qed, mol_tpsa = calc_properties(mol)
                data.append((f'{prefix}-{name}' if prefix else name,
                             0,
                             Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True),
                             mol_mw,
                             mol_rtb,
                             mol_logp,
                             mol_qed,
                             mol_tpsa,
                             Chem.MolToMolBlock(mol),  # source_mol_block
                             # Chem.MolToMolBlock(mol), #source_mol_block
                             protected_user_canon_ids,
                             protected_fragment_smiles,
                             1.0,
                             scaffold))
        cols = ['id', 'iteration', 'smi', 'mw', 'rtb', 'logp', 'qed', 'tpsa', 'source_mol_block',
                'protected_user_canon_ids', 'protected_fragment', 'tanimoto', 'scaffold']
    else:
        raise ValueError('input file with fragments has unrecognizable extension. '
                         'Only SMI, SMILES and SDF are allowed.')
    eadb.insert_db(db_fname, data=data, cols=cols)
    return make_docking

def _calculate_rmsd(mol_parent_tuple):
    mol, parent_mol = mol_parent_tuple
    return calculate_rmsd(mol=mol, parent_mol=parent_mol)

def calculate_rmsd(mol, parent_mol):
    if mol is None or parent_mol is None:
        return None

    mol_id = mol.GetProp('_Name')
    if mol.HasProp('protected_user_canon_ids') and parent_mol.HasProp('protected_user_canon_ids'):
        logging.debug('Get rmsd for protected frag only')
        rms = get_rmsd_for_protected_part(mol, parent_mol)
    else:
        rms = get_rmsd(mol, parent_mol)
    return rms, mol_id


def update_db(conn, mol_ids=None, plif_ref=None, plif_protein_fname=None, ncpu=1):
    """
    Post-process all docked molecules from an individual iteration.
    Calculate rmsd of a molecule to a parent mol. Insert rmsd in output db.
    :param conn: connection to docking DB
    :param plif_ref: list of reference interactions (str)
    :param plif_protein_fname: PDB file with a protein containing all hydrogens to calc plif
    :param ncpu: number of cpu cores
    :return:
    """
    cur = conn.cursor()
    if mol_ids is None:
        iteration = list(cur.execute("SELECT max(iteration) FROM mols"))[0][0]
        if plif_ref is not None:
            add_sql = " AND (rmsd IS NULL OR plif_sim IS NULL)"
        else:
            add_sql = " AND rmsd IS NULL"
        mol_ids = get_docked_mol_ids(conn, iteration, add_sql=add_sql)
    if not mol_ids:
        logging.debug('No molecule IDs were supplied for RMSD/PLIF update')
        cur.close()
        return

    mols = get_mols(conn, mol_ids)
    if len(mols) == 0:
        logging.debug(f'No mols to update rmsd: {mol_ids}')
        return
    # parent_ids and parent_mols can be empty if all compounds do not have parents
    parent_ids = dict(eadb.select_from_db(cur,
                                          "SELECT id, parent_original_id FROM mols WHERE id IN (?) AND parent_original_id IS NOT NULL",
                                          mol_ids))
    uniq_parent_ids = list(set(parent_ids.values()))
    parent_mols = get_mols(conn, uniq_parent_ids)
    parent_mols = {m.GetProp('_Name'): m for m in parent_mols}

    rmsd_values = []
    plif_sim_list = []

    logging.debug('start rmsd calculation')
    s = time.time()
    # with Pool(min(len(mols), ncpu*3)) as pool:
    #     logging.debug(f'rmsd init pool: {round(time.time()-s, 3)} s')
    with Pool(min(len(mols), ncpu)) as p:
        for rms_res in p.imap_unordered(_calculate_rmsd,
                                 [(m, parent_mols.get(parent_ids.get(m.GetProp('_Name'), None), None)) for m in mols],
                                 #chunksize=1
                                 ):
            if rms_res:
                rmsd_values.append(rms_res)
        logging.debug('end rmsd calculation')

        # update plif
        if plif_ref is not None:
            logging.debug('start prolif calculation')
            # with Pool(ncpu) as p:
            try:
                ref_df = pd.DataFrame(data={item: True for item in plif_ref}, index=['reference'])
                for mol_id, sim in p.imap_unordered(partial(plif.plif_similarity,
                                                               plif_protein_fname=plif_protein_fname,
                                                               plif_ref_df=ref_df), mols):
                    plif_sim_list.append((sim, mol_id))
            finally:
                pass
            logging.debug('end prolif calculation')

    if len(rmsd_values) > 0:
        cur.executemany("""UPDATE mols
                           SET 
                               rmsd = ? 
                           WHERE
                               id = ?
                            """, rmsd_values)

        conn.commit()

    if len(plif_sim_list) > 0:
        cur.executemany(f"""UPDATE mols
                           SET 
                               plif_sim = ? 
                           WHERE
                               id = ?
                        """, plif_sim_list)
        conn.commit()

    cur.close()


def calc_properties(mol):
    mw = round(MolWt(mol), 2)
    rtb = calc_rtb(mol)
    logp = round(MolLogP(mol), 2)
    qed = round(QED.qed(mol), 3)
    tpsa = round(CalcTPSA(mol), 2)
    return mw, rtb, logp, qed, tpsa

def calc_properties_for_filter(mol):
    mw = round(MolWt(mol), 2)
    rtb = calc_rtb(mol)
    logp = round(MolLogP(mol), 2)
    tpsa = round(CalcTPSA(mol), 2)
    return mw, rtb, logp, tpsa

def prep_data_for_insert(parent_mol, mol, n, iteration, max_rtb, max_mw, max_logp, max_tpsa, prefix,
                         parent_original_mol=None, parent_original_id=None, maxIsomers=1):
    """

    :param parent_mol:
    :param mol:
    :param n: sequential number
    :param iteration: iteration number
    :param max_rtb: maximum allowed number of RTB
    :param max_mw: maximum allowed MW
    :param max_logp: maximum allowed logP
    :param max_tpsa: maximum allowed TPSA
    :param prefix: string which will be added to all names
    :param maxIsomers: max number of isomers to generate
    :return:
    """
    data = []
    mol_mw, mol_rtb, mol_logp, mol_qed, mol_tpsa = calc_properties(mol)
    if mol_mw <= max_mw and mol_rtb <= max_rtb and mol_logp <= max_logp and mol_tpsa <= max_tpsa:
        isomers = get_isomers(mol, maxIsomers=maxIsomers)
        for i, m in enumerate(isomers):
            mol_id = str(iteration).zfill(3) + '-' + str(n).zfill(6) + '-' + str(i).zfill(2)
            if prefix:
                mol_id = f'{prefix}-{mol_id}'
            # save canonical protected atom ids because we store mols as SMILES and lost original atom enumeration
            # canonical ids are computed for fully hydrogenized molecules
            child_protected_canon_user_id, protected_fragment_smiles = None, None
            if parent_mol.HasProp('protected_user_canon_ids'):
                child_protected_canon_user_id, child_protected_user_id = get_protected_canon_ids(m)
                # FIX C6: a child without protected atoms is kept instead of being dropped (see also D1). See FIXES.md
                if child_protected_user_id:
                    child_protected_canon_user_id = ','.join(map(str, child_protected_canon_user_id))
                    protected_fragment_smiles = Chem.MolFragmentToSmiles(m, child_protected_user_id)
                else:
                    child_protected_canon_user_id = None
                    # FIX D1: DEBUG on purpose, it would be written for every generated molecule. See FIXES.md
                    logging.debug(
                        f'No protected atom could be transferred from the parent '
                        f'{parent_mol.GetProp("_Name")} to its child {Chem.MolToSmiles(Chem.RemoveHs(m))}. '
                        f'The child is stored WITHOUT protected atoms, so the protected '
                        f'substructure is not preserved for its further mutations.')
            tanimoto_sim = None
            if parent_original_mol is not None:
                tanimoto_sim = calc_tanimoto_similarity(m, parent_original_mol)
            elif parent_original_id is None:
                tanimoto_sim = 1.0

            # if min_tanimoto is not None and (tanimoto_sim is None or tanimoto_sim < min_tanimoto):
            #     continue
            # if max_tanimoto is not None and (tanimoto_sim is None or tanimoto_sim > max_tanimoto):
            #     continue

            data.append((mol_id, iteration, Chem.MolToSmiles(Chem.RemoveHs(m), isomericSmiles=True),
                         parent_mol.GetProp('_Name'), mol_mw, mol_rtb, mol_logp, mol_qed, mol_tpsa,
                         child_protected_canon_user_id, protected_fragment_smiles,
                         parent_original_id, tanimoto_sim, get_diversity_scaffold(m)))
    return data


# def get_docked_mol_data(conn, iteration):
#     """
#     Returns mol_ids, RMSD for molecules which where docked at the given iteration and conversion
#     to mol block was successful
#     :param conn:
#     :param iteration:
#     :return: DataFrame with columns RMSD and mol_id as index
#     """
#     cur = conn.cursor()
#     res = tuple(cur.execute(f"SELECT id, rmsd, plif_sim "
#                             f"FROM mols "
#                             f"WHERE iteration = '{iteration - 1}' AND mol_block IS NOT NULL"))
#     df = pd.DataFrame(res, columns=['id', 'rmsd', 'plif_sim']).set_index('id')
#     return df


def get_docked_mol_ids(conn, iteration, add_sql=''):
    """
    Returns mol_ids for molecules which where docked at the given iteration and conversion to mol block was successful
    :param conn:
    :param iteration:
    :return:
    """
    cur = conn.cursor()
    sql = f"SELECT id FROM mols WHERE iteration = '{iteration}' AND mol_block IS NOT NULL"  # TODO: use docking_score instead of mol_block
    sql += add_sql
    res = cur.execute(sql)
    return [i[0] for i in res]


def get_mol_qeds(conn, mol_ids):
    """
    Returns dict of mol_id: qed
    :param conn: connection to docking DB
    :param mol_ids: list of mol ids
    :return:
    """
    cur = conn.cursor()
    sql = 'SELECT id, qed FROM mols WHERE id IN (?)'
    return dict(eadb.select_from_db(cur, sql, mol_ids))


def get_mol_scores(conn, mol_ids):
    """
    Return dict of mol_id: score
    :param conn: connection to docking DB
    :param mol_ids: list of mol ids
    :return:
    """
    cur = conn.cursor()
    sql = 'SELECT id, docking_score FROM mols WHERE id IN (?)'
    return dict(eadb.select_from_db(cur, sql, mol_ids))


def get_mols(conn, mol_ids):
    """
    Returns list of Mol objects from docking DB, order is arbitrary, molecules with errors will be silently skipped
    :param conn: connection to docking DB
    :param mol_ids: list of molecules to retrieve
    :return:
    """
    cur = conn.cursor()
    sql = 'SELECT mol_block, protected_user_canon_ids FROM mols WHERE id IN (?) AND mol_block IS NOT NULL'

    mols = []
    for items in eadb.select_from_db(cur, sql, mol_ids):
        m = Chem.MolFromMolBlock(items[0], removeHs=False)
        # FIX F7: check the molecule before using it. See FIXES.md
        if not m:
            logging.warning(f'Molecule cannot be built from mol_block and will be skipped.')
            continue
        Chem.AssignStereochemistryFrom3D(m)
        if len(items) > 1 and items[1] is not None:
            m.SetProp('protected_user_canon_ids', items[1])
        mol_id, stereo_id = mol_name_split(m.GetProp('_Name'))
        m.SetProp('_Name', mol_id)
        mols.append(m)
    cur.close()
    return mols


# ----------------------------------------------------------------------------------------------
# Kept for the CReM >= 0.3 migration (D1 in FIXES.md): with a CReM which does not set
# 'react_atom_idx' the user-protected atoms cannot be transferred, and this reports it ONCE per run
# instead of once per generated molecule (prep_data_for_insert logs the per-molecule detail at
# DEBUG level). Enable both functions and the call site below while migrating, and delete all of it
# once the transfer is implemented for CReM >= 0.3 and checked.
# Needs `import importlib.metadata` and `import re` at the top of this module.
#
# def crem_transfers_protected_atoms():
#     """
#     Can the installed CReM version transfer user-protected atoms to the generated molecules?
#
#     :return: True / False, or None if the installed version cannot be determined
#     """
#     try:
#         version = importlib.metadata.version('crem')
#     except Exception as e:
#         logging.debug(f'CReM version could not be determined: {e}')
#         return None
#     numbers = []
#     for part in version.split('.')[:2]:
#         digits = re.match(r'\d+', part)
#         if digits is None:
#             logging.debug(f'CReM version {version} could not be parsed')
#             return None
#         numbers.append(int(digits.group()))
#     return tuple(numbers) < (0, 3)
#
#
# def uses_protected_atoms(input_fname=None, db_fname=None):
#     """
#     Does this run work with user-protected atoms - in the input SDF or already in the DB?
#
#     :param input_fname: input SMILES/SDF file, may be None
#     :param db_fname: output DB, may be None or not exist yet
#     :return: bool
#     """
#     if input_fname and os.path.isfile(input_fname):
#         with open(input_fname, errors='ignore') as f:
#             for line in f:
#                 if 'protected_user_ids' in line:
#                     return True
#     if db_fname and os.path.isfile(db_fname):
#         with sqlite3.connect(db_fname) as conn:
#             cur = conn.cursor()
#             try:
#                 res = list(cur.execute('SELECT 1 FROM mols WHERE protected_user_canon_ids '
#                                        'IS NOT NULL LIMIT 1'))
#             except sqlite3.OperationalError:
#                 res = []
#             cur.close()
#             if res:
#                 return True
#     return False
#
#
# call site, in gencrem.main() before the docking program is imported:
#
# if database.uses_protected_atoms(input_fname=args.input_frags, db_fname=args.output) \
#         and database.crem_transfers_protected_atoms() is False:
#     logging.warning(
#         f'The installed CReM {importlib.metadata.version("crem")} does not label the generated '
#         f'molecules with the parent atom ids (react_atom_idx), so the user-protected atoms '
#         f'cannot be transferred to them: the generated molecules will be stored WITHOUT '
#         f'protected atoms and the protected substructure will NOT be preserved in the next '
#         f'generations. Install crem==0.2.17 to keep the protected atoms, or use an input '
#         f'without <protected_user_ids> if the substructure does not have to be preserved. '
#         f'The affected molecules are listed in the log at the DEBUG level.')
# ----------------------------------------------------------------------------------------------


def get_raw_block_column(conn):
    """
    Return the name of the column of the mols table which stores the raw docking output
    (the PDBQT text of the docked pose), or None if the DB has neither of them.

    FIX C3: easydock renamed this column from 'pdb_block' to 'raw_block'. See FIXES.md

    :param conn: connection to the output DB
    :return: 'raw_block', 'pdb_block' or None
    """
    cur = conn.cursor()
    columns = [row[1] for row in cur.execute("PRAGMA table_info(mols)")]
    cur.close()
    for column in ('raw_block', 'pdb_block'):
        if column in columns:
            return column
    return None


def get_alive_docked_mol_terms(conn):
    """
    Returns (smi, docking_score, mol_fitness) of every docked molecule which is not a dead end.
    These are the candidates from which a dead end is replaced.

    :param conn:
    :return: list of tuples
    """
    cur = conn.cursor()
    res = list(cur.execute("SELECT smi, docking_score, mol_fitness FROM mols "
                           "WHERE docking_score IS NOT NULL AND COALESCE(dead_end, 0) = 0"))
    cur.close()
    return res


def get_alive_docked_mol_diversity_terms(conn, scoring):
    """Return deterministic replacement candidates with their historical scaffold counts.

    Counts include docked dead ends because they describe explored chemical history. Candidate rows
    exclude dead ends. Each row is ``(smi, docking_score, mol_fitness, scaffold, count)``.
    """
    direction = 'DESC' if scoring == 'gnina' else 'ASC'
    cur = conn.cursor()
    res = list(cur.execute(
        f"""SELECT m.smi, m.docking_score, m.mol_fitness, m.scaffold, counts.n
            FROM mols AS m
            LEFT JOIN (
                SELECT scaffold, COUNT(*) AS n
                FROM mols
                WHERE docking_score IS NOT NULL AND scaffold IS NOT NULL
                GROUP BY scaffold
            ) AS counts ON counts.scaffold = m.scaffold
            WHERE m.docking_score IS NOT NULL AND COALESCE(m.dead_end, 0) = 0
            ORDER BY m.docking_score {direction}, m.smi ASC"""))
    cur.close()
    return res


def get_dead_end_smis(conn):
    """
    Returns the SMILES of the molecules which were marked as dead ends: they generated no new
    molecule any more, so they are not mutated and not drawn into a population again. They stay in
    DB with all their results.

    :param conn:
    :return: set of SMILES
    """
    cur = conn.cursor()
    res = {row[0] for row in cur.execute("SELECT smi FROM mols WHERE dead_end = 1")}
    cur.close()
    return res


def mark_dead_ends(conn, smi_list):
    """
    Mark molecules as dead ends. Nothing is deleted, only the flag is set.

    :param conn:
    :param smi_list: SMILES of the molecules to mark
    :return: number of marked molecules
    """
    if not smi_list:
        return 0
    cur = conn.cursor()
    cur.executemany("UPDATE mols SET dead_end = 1 WHERE smi = ?", [(smi,) for smi in smi_list])
    conn.commit()
    cur.close()
    return len(set(smi_list))


def clear_dead_ends(db_fname):
    """
    Remove every dead end mark, e.g. when another fragment DB is used and the molecules can have
    replacements again.

    :param db_fname:
    :return: number of molecules which were marked
    """
    with sqlite3.connect(db_fname) as conn:
        cur = conn.cursor()
        cur.execute("UPDATE mols SET dead_end = 0 WHERE COALESCE(dead_end, 0) = 1")
        n_cleared = cur.rowcount
        conn.commit()
        cur.close()
    return n_cleared


def get_dead_end_counts(conn):
    """
    Dead ends of the generated molecules and of the seed molecules, each with their total. The
    generated molecules are counted as by get_n_saved_mols(), i.e. only the docked ones, so that the
    two numbers of a percentage always describe the same set of molecules.

    :param conn:
    :return: (dead generated, generated, dead seeds, seeds)
    """
    cur = conn.cursor()
    dead_generated, n_generated = list(cur.execute(
        "SELECT SUM(COALESCE(dead_end, 0)), COUNT(*) FROM mols "
        "WHERE parent_id IS NOT NULL AND docking_score IS NOT NULL"))[0]
    dead_seeds, n_seeds = list(cur.execute(
        "SELECT SUM(COALESCE(dead_end, 0)), COUNT(*) FROM mols WHERE parent_id IS NULL"))[0]
    cur.close()
    return dead_generated or 0, n_generated, dead_seeds or 0, n_seeds


def get_n_dead_ends(conn):
    """
    :param conn:
    :return: int number of molecules which are marked as dead ends
    """
    cur = conn.cursor()
    n = list(cur.execute("SELECT COUNT(*) FROM mols WHERE dead_end = 1"))[0][0]
    cur.close()
    return n


def get_all_smis(conn):
    """
    Returns the SMILES of every molecule stored in DB, generated ones and starting structures.

    FIX F20: used to fill the pool of known molecules of a fresh run. Without duplicates the
    generator skips the molecules of that pool, so it has to contain everything which is already in
    DB - a restart loads it (restore_populations_fromdb), a fresh run used to collect only the
    molecules of the populations. See FIXES.md

    :param conn:
    :return: set of SMILES
    """
    cur = conn.cursor()
    smis = {row[0] for row in cur.execute("SELECT smi FROM mols")}
    cur.close()
    return smis


def get_n_saved_mols(conn):
    """
    Returns the number of generated and successfully docked molecules stored in DB.
    Starting structures (parent_id IS NULL) are not counted.

    FIX F17: molecules without a docking score used to be counted as well, so a run stopped by
    --n_mols could contain fewer scored molecules than requested. See FIXES.md

    :param conn:
    :return: int number of generated molecules with a docking score in DB
    """
    cur = conn.cursor()
    n_mol = list(cur.execute("SELECT COUNT(*) FROM mols "
                             "WHERE parent_id IS NOT NULL AND docking_score IS NOT NULL"))[0][0]
    cur.close()
    return n_mol


def get_last_iter_from_db(db_fname):
    """
    Returns last iteration number
    :param db_fname:
    :return: iteration number or None if there is no molecule in DB
    """
    with sqlite3.connect(db_fname) as conn:
        cur = conn.cursor()
        res = list(cur.execute("SELECT max(iteration) FROM mols"))[0][0]
        # FIX F3: None for an empty mols table instead of a TypeError. See FIXES.md
        if res is None:
            return None
        return res + 1


# def check_any_molblock_isnull(dbname):
#     conn = sqlite3.connect(dbname)
#     cur = conn.cursor()
#     cur.execute("SELECT COUNT(*) FROM mols WHERE mol_block IS NULL")
#     result = cur.fetchone()[0]
#     if result == 0:
#         return False
#     else:
#         return True


# GenCrem

def restore_populations_fromdb(conn, return_duplicates=True):
    """

    :return:
    """
    cur = conn.cursor()

    current_replicas_populations = []

    all_generated_smi = [row[0] for row in cur.execute("SELECT smi FROM mols")]
    if not return_duplicates:
        smi_uniq_pool = set(all_generated_smi)
    else:
        smi_uniq_pool = set()

    from gencrem import Population

    checkpoint_iteration = get_population_checkpoint_iteration(conn)
    if checkpoint_iteration is not None:
        state_rows = list(cur.execute(
            """SELECT population_id, position, smi, lifetime
               FROM zgenetic_population_state
               WHERE iteration = ?
               ORDER BY population_id, position""",
            (checkpoint_iteration,)))
        rows_by_population = {}
        for n_population, position, smi, lifetime in state_rows:
            rows_by_population.setdefault(n_population, []).append((position, smi, lifetime))

        for n_population, rows in rows_by_population.items():
            positions = [row[0] for row in rows]
            if positions != list(range(len(rows))):
                raise RuntimeError(
                    f'Population checkpoint for iteration {checkpoint_iteration}, population '
                    f'{n_population} has invalid positions: {positions}')
            smi_ids = [row[1] for row in rows]
            mols = get_mols_from_db(conn=conn, id_list=smi_ids, id_term='smi')
            mols_smi_dict = {mol.GetProp('__smi'): mol for mol in mols}
            missing_smis = sorted(set(smi_ids) - set(mols_smi_dict))
            if missing_smis:
                raise RuntimeError(
                    f'Population checkpoint for iteration {checkpoint_iteration} references '
                    f'molecules which cannot be restored from DB: {missing_smis}')
            chromosomes = []
            for _, smi, lifetime in rows:
                mol = Chem.Mol(mols_smi_dict[smi])
                mol.SetIntProp('__lifetime', lifetime)
                chromosomes.append(mol)
            current_replicas_populations.append(Population(chromosomes, n=n_population))
        logging.info(
            f'Restored population checkpoint from iteration {checkpoint_iteration} with exact '
            f'position lifetimes.')
    else:
        # Backward compatibility for databases written before exact population checkpoints.
        # get_mols_from_db() initializes every lifetime to zero because the legacy table stores
        # only comma-separated SMILES.
        res = list(cur.execute(
            "SELECT population_id, population_set FROM zgenetic_iteration ORDER BY population_id"))
        for n_population, smi_ids in res:
            smi_ids = smi_ids.split(',')
            mols = get_mols_from_db(conn=conn, id_list=smi_ids, id_term='smi')
            mols_smi_dict = {mol.GetProp('__smi'): mol for mol in mols}
            chromosomes = [Chem.Mol(mols_smi_dict[smi]) for smi in smi_ids
                           if smi in mols_smi_dict]
            current_replicas_populations.append(Population(chromosomes, n=n_population))
        if res:
            logging.warning('Restore the legacy population checkpoint without saved lifetimes; '
                            'all population lifetimes start from zero.')

    n_mol = len(list(cur.execute("SELECT id FROM mols WHERE parent_id IS NOT NULL")))

    initial_mol_smis = list(chain.from_iterable(list(cur.execute("SELECT smi FROM mols WHERE parent_id IS NULL"))))
    initial_mols_list = get_mols_from_db(conn=conn, id_list=initial_mol_smis, id_term='smi')

    cur.close()
    return current_replicas_populations, smi_uniq_pool, initial_mols_list, n_mol


def get_population_checkpoint_iteration(conn):
    """Return the latest exact population-checkpoint iteration, or None for a legacy DB."""
    cur = conn.cursor()
    table_exists = cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' "
        "AND name = 'zgenetic_population_state'").fetchone()
    if not table_exists:
        cur.close()
        return None
    row = cur.execute("SELECT MAX(iteration) FROM zgenetic_population_state").fetchone()
    cur.close()
    return row[0]


def insert_random_starting_structures_to_db(conn, fname, out_dbname, prefix):
    """

    :param conn:
    :param fname: input file
    :param out_dbname: output file
    :param prefix:
    :return:
    """

    make_docking = insert_starting_structures_to_db(fname, out_dbname, prefix)

    # set rmsd as 0 for fitness function
    cur = conn.cursor()
    cur.execute(f"""UPDATE mols
                             SET 
                                 rmsd = 0,
                                 tanimoto = 1,
                                 parent_original_id = COALESCE(parent_original_id, id)
                             WHERE
                                 parent_id is NULL
                          """)
    conn.commit()
    cur.close()
    return make_docking


def log_last_iteration_to_db(conn, current_replicas_populations, n_iteration=None):
    """
    Save the latest legacy population representation and an exact ordered checkpoint.

    The previous checkpoint is replaced by the new one. Updating the legacy table, deleting the
    old checkpoint and inserting every new position happen in one transaction, so an interrupted
    write leaves the previous complete checkpoint recoverable.

    :param conn:
    :param current_replicas_populations: list of Population classes
    :param n_iteration: completed population iteration; inferred only for old direct callers
    :return:
    """
    if len(current_replicas_populations) == 0:
        raise ValueError('Refuse to replace the population checkpoint with no populations.')
    empty_population_ids = [
        population.n for population in current_replicas_populations
        if len(population.chromosomes) == 0]
    if empty_population_ids:
        raise ValueError(
            f'Refuse to replace the population checkpoint with empty populations: '
            f'{empty_population_ids}')

    cur = conn.cursor()
    _ensure_population_state_table(cur)
    if n_iteration is None:
        row = cur.execute("SELECT MAX(iteration) FROM mols").fetchone()
        n_iteration = row[0] if row and row[0] is not None else 0
    cur.execute("DELETE FROM zgenetic_population_state")
    for n, population in enumerate(current_replicas_populations):
        smi_list = ','.join([m.GetProp('__smi') for m in population.chromosomes])
        cur.execute("""INSERT OR REPLACE INTO zgenetic_iteration
                       (population_id, population_set) VALUES (?, ?)""",
                    (population.n, smi_list))
        cur.executemany(
            """INSERT INTO zgenetic_population_state
               (iteration, population_id, position, smi, lifetime)
               VALUES (?, ?, ?, ?, ?)""",
            [(n_iteration, population.n, position, mol.GetProp('__smi'),
              mol.GetIntProp('__lifetime') if mol.HasProp('__lifetime') else 0)
             for position, mol in enumerate(population.chromosomes)])
    conn.commit()
    cur.close()


def log_population_info_to_db(conn, current_replicas_populations, n_iteration):
    """

    :param conn:
    :param current_replicas_populations: list of Population classes
    :param n_iteration: int
    :return:
    """
    cur = conn.cursor()
    for n, population in enumerate(current_replicas_populations):
        id_join_list = ','.join([m.GetProp('_Name') for m in population.chromosomes])
        smi_list = [m.GetProp('__smi') for m in population.chromosomes]
        smi_join_list = ','.join(smi_list)
        n_uniq_smi = len(set(smi_list))
        cur.execute(
            """INSERT OR REPLACE INTO zgenetic_log
               (iteration, population_id, population_set, population_smiset,
                population_n_uniqsmi, fitness)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (n_iteration, population.n, id_join_list, smi_join_list, n_uniq_smi,
             population.fitness))
    conn.commit()
    cur.close()


def get_mols_from_db(id_list, id_term='smi', add_sql=None, conn=None, db_fname=None, from_block='smi'):
    """
    Return list of Mol with properties of corresponding smiles
    :param conn
    :param id_list: smi list or id list depends on id_term value
    :param id_term: 'smi' or 'id'
    :param add_sql:
    :return: list of RDKit molecules read from DB
    """
    if conn is not None:
        cur = conn.cursor()
        _conn = None
    else:
        _conn = sqlite3.connect(db_fname)#, uri=True, isolation_level='DEFERRED')
        cur = _conn.cursor()
    sql = (f'SELECT id, smi, protected_user_canon_ids, mw, mol_fitness, docking_score, '
           f'mol_atom_contribution_map, protected_contrib_canon_ids, mol_block, '
           f'parent_original_id, tanimoto FROM mols WHERE {id_term} IN ({",".join("?" * len(id_list))})')
    if isinstance(add_sql, str) and add_sql:
        sql += add_sql
    mols = []
    for items in cur.execute(sql, id_list):
        if from_block == 'mol':
            m = Chem.MolFromMolBlock(items[8], removeHs=False)
            if m:
                Chem.AssignStereochemistryFrom3D(m)
        else:
            m = Chem.MolFromSmiles(items[1])

        if not m:
            logging.warning(f'Molecule {items[1]} cannot be converted to mol object.')
            continue

        # Chem.AssignStereochemistryFrom3D(m)
        m = Chem.AddHs(m)

        m.SetProp('_Name', items[0])
        m.SetProp('__smi', items[1])
        m.SetDoubleProp('__mw', float(items[3]))
        if items[4] is not None:
            m.SetDoubleProp('_mol_fitness', float(items[4]))
            # m.SetDoubleProp('_mol_fitness', round(float(items[4]), 3))
        if items[5] is not None:
            m.SetDoubleProp('_docking_score', round(float(items[5]), 3))
        if items[2] is not None:
            m.SetProp('protected_user_canon_ids', items[2])
        if items[6] is not None:
            m.SetProp('_mol_atom_contrib', items[6])
        if items[7] is not None:
            m.SetProp('_protected_contrib_canon_ids', items[7])
        if items[9] is not None:
            m.SetProp('__parent', items[9])
        if items[10] is not None:
            m.SetDoubleProp('_tanimoto', float(items[10]))

        # if items[8] is not None:
        #     m.SetProp('_mol_block', items[8])
        # atom_contributions_list = eval(items[6])
        # protected_contrib_atoms = get_atom_contribution.get_protected_contrib_atom_ids(
        #     mol=m, atom_contrib_list=atom_contributions_list,
        #     scoring=dock_scoring)
        # mol.SetProp('_protected_contrib_atoms', str(protected_contrib_atoms))
        m.SetIntProp('__lifetime', 0)
        m.SetDoubleProp('__ETA_mut', 0)
        mols.append(m)
    cur.close()
    if _conn:
        _conn.close()
    return mols


def get_terms(conn, smi_list, terms, add_arg=None, id_block='smi'):
    """
    get fitness terms from db
    :param conn:
    :param smi_list:
    :param terms:
    :param add_arg: str. Example: limit 1
    :return: [(gene1_term1, gene1_term2..), (geneN_terms)]
    """
    cur = conn.cursor()
    terms_list = list(cur.execute(
        f"SELECT {', '.join(terms)} FROM mols WHERE {id_block} IN ({','.join('?' * len(smi_list))}) {add_arg if add_arg is not None else ''}",
        smi_list))
    cur.close()
    return terms_list


def check_insert_data_for_duplicates_in_db(conn, data, n_mol, n_iteration, prefix=None):
    """

    :param data:
    :param n_mol:
    :param n_iteration:
    :return: list of data without duplicates, new n_mol
    """
    new_smi_list = [i[2] for i in data if i]
    # data_in_db = self.get_terms_for_smi(new_smi_list, terms=['id', 'smi'])
    data_in_db = get_terms(conn=conn, smi_list=new_smi_list, terms=['smi'])
    smi_list_in_db = [i[0] for i in data_in_db]
    uniq_data_list, uniq_smi_list = [], []
    for data_mol in data:
        # in db or mol was generated multiple times within the same run
        if data_mol[2] in smi_list_in_db or data_mol[2] in uniq_smi_list:
            continue
        data_mol = list(data_mol)
        n_mol += 1
        mol_id = f"{str(n_iteration).zfill(3)}-{str(n_mol).zfill(6)}-00"  # stereoid
        if prefix:
            mol_id = f'{prefix}-{mol_id}'
        data_mol[0] = mol_id
        uniq_data_list.append(tuple(data_mol))
        uniq_smi_list.append(data_mol[2])

    return uniq_data_list, uniq_smi_list, n_mol



def parse_config(config_fname):
    with open(config_fname) as f:
        config = yaml.safe_load(f)

    return config


# keys of a docking config whose values are file names
CONFIG_PATH_KEYS = ('protein', 'protein_setup', 'script_file')


def resolve_config_paths(config, config_fname):
    """
    Return a copy of a parsed docking config with all file names made absolute.

    FIX C5: relative file names used to be resolved against the wrong directory. See FIXES.md

    :param config: dict, parsed docking config
    :param config_fname: path to the config file the dict was read from
    :return: dict with resolved file names
    """
    config_dir = os.path.dirname(os.path.abspath(config_fname))
    resolved_config = dict(config)
    for key in CONFIG_PATH_KEYS:
        value = resolved_config.get(key)
        if isinstance(value, str) and not os.path.isabs(value):
            abs_value = os.path.join(config_dir, value)
            if os.path.exists(abs_value):
                resolved_config[key] = abs_value
            else:
                logging.warning(f'{key} = {value} of the config {config_fname} could not be '
                                f'resolved to an existing file ({abs_value}). It is passed to the '
                                f'docking program unchanged.')
    return resolved_config


def write_resolved_config(config_fname):
    """
    Write a copy of the docking config in which all file names are absolute and return its path.

    FIX C5: with relative file names easydock does not archive the protein files, so the run
    could not be restarted. See FIXES.md

    :param config_fname: path to the docking config supplied by the user
    :return: path to the temporary config with absolute file names (removed at exit)
    """
    config = resolve_config_paths(parse_config(config_fname), config_fname)
    fd, resolved_fname = tempfile.mkstemp(suffix='_resolved_config.yml', text=True)
    with os.fdopen(fd, 'w') as f:
        yaml.dump(config, f)
    atexit.register(lambda: os.path.isfile(resolved_fname) and os.remove(resolved_fname))
    logging.debug(f'Config {config_fname} with resolved file names: {resolved_fname} {config}')
    return resolved_fname


def get_missing_config_files(config_fname):
    """
    Return [(key, file name), ...] of the docking config entries which do not point to a file.

    FIX C5: used to fail fast, a broken config used to surface inside a docking worker.
    See FIXES.md

    :param config_fname: path to a docking config
    :return: list of (key, value) tuples, empty if all referenced files exist
    """
    config = resolve_config_paths(parse_config(config_fname), config_fname)
    return [(key, config[key]) for key in CONFIG_PATH_KEYS
            if isinstance(config.get(key), str) and not os.path.isfile(config[key])]
