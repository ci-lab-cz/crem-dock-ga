import os.path
import sqlite3
from functools import partial
from itertools import chain
from multiprocessing import Pool

import numpy as np
import pandas as pd
from crem import crem
from crem import import_env_to_db
from rdkit import Chem

import molecules
import user_protected_atoms

def sample_contrib_crem(row_ids, cur, radius, n):
    """
    Performs random selection of fragments proportionally to a squared fraction of mean contrib value
    :param row_ids: the list of row ids of fragments to consider
    :param cur: cursor to the fragment database
    :param radius: context radius
    :param n: the number of fragments to select
    :return: the list of row ids of selected fragments
    """

    def _get_replacements(db_cur, _radius, _row_ids):
        sql = f"""SELECT rowid, contribution_mean
                 FROM radius{_radius}
                 WHERE rowid IN ({','.join(map(str, _row_ids))})"""
        db_cur.execute(sql)
        return db_cur.fetchall()

    if len(row_ids) <= n:
        return row_ids

    rowids_list, contrib_values = [], []
    for rowid, contribution_mean in _get_replacements(cur, radius, row_ids):
        if not contribution_mean or contribution_mean < 0.2:  # < 0.2 <0
            continue
        rowids_list.append(rowid)
        contrib_values.append(contribution_mean)

    if len(rowids_list) <= n:
        return rowids_list

    # contrib_values_scaled = [i+ 1e-8 for i in  scale(contrib_values)]
    # contrib_values_scaled = contrib_values
    contrib_values_scaled_prob = np.array(contrib_values) / sum(contrib_values)
    # selected_ids = np.random.choice(rowids_list, n, replace=False, p=contrib_values_scaled_prob**2).tolist()
    selected_ids = np.random.choice(rowids_list, n, replace=False, p=contrib_values_scaled_prob).tolist()

    # logging.info('Crossover selected fragment: '
    #              f'rowids_list: {rowids_list} '
    #              f'contrib_values: {contrib_values} '
    #              f'contrib_values_scaled: {contrib_values_scaled_prob} '
    #              f'selected_ids: {selected_ids} '
    #              f'n: {n} '
    #              f'selected_contrib_values: {np.array(contrib_values)[[rowids_list.index(i) for i in selected_ids]]}'
    #              f'')

    return selected_ids


def _get_fragment_contribution(fragment_atom_ids, atom_contribution_map):
    """

    :param fragment_atom_ids: list of atom_idxs
    :param atom_contribution_map:
    :return: sum of contribution value or None if no contributions for any atoms
    """

    fragment_contributions_list = []

    if not atom_contribution_map:
        return None

    # dict with atom_idxs to have hashed atom_idxs
    for atom_contribution in atom_contribution_map:
        atom_idx, canon_idx, ele, value, is_hbdonor = atom_contribution
        if atom_idx in fragment_atom_ids:
            fragment_contributions_list.append(value)

    if fragment_contributions_list:
        return np.mean(fragment_contributions_list)

    return None


def get_fragment_contribution_mp(fragment_data, atom_contribution_dict):
    """

    :param fragment_data: (env, core, fragment_rdkit_ids, smi)
    :param atom_contribution_dict: {smi: [atom_id, canon_id, atom_element, contrib_value],}
    :return:
    """
    env = fragment_data[0]
    core_smi = fragment_data[1]
    fragment_atom_ids = fragment_data[2]
    smi = fragment_data[3]
    atom_contribution_map = atom_contribution_dict[smi]
    fragment_contribution_sum_value = _get_fragment_contribution(fragment_atom_ids=fragment_atom_ids,
                                                                  atom_contribution_map=atom_contribution_map)
    # what if no contr for fragments? should we keep?
    return env, core_smi, fragment_contribution_sum_value


def calculate_fragment_contribution(fragment_data_list, atom_contribution_dict, ncpu):
    """

    :param fragment_data_list: list[(env, core, fragment_rdkit_atom_ids, smi),]
    :param atom_contribution_dict: {smi: contribution_atom_list}
    :return:  pd.DataFrame(cols=['env', 'core_smi', 'num_heavy_atom', 'freq', 'contribution_mean', 'contribution_mean_list']]

    """

    def calc_advanced_mean(rows):
        mean = rows['contribution_mean_value'].mean().round(3)
        freq = len(rows)
        contribution_mean_list = str(rows['contribution_mean_value'].round(3).to_list())
        return pd.Series({'contribution_mean': mean,
                          'freq': freq,
                          'contribution_mean_list': contribution_mean_list})

    sum_fragment_value_res = []
    p = Pool(ncpu)
    try:
        for res in p.imap_unordered(partial(get_fragment_contribution_mp,
                                            atom_contribution_dict=atom_contribution_dict),
                                    fragment_data_list, chunksize=1000):
            sum_fragment_value_res.append(res)
    finally:
        p.close()
        p.join()

    pd_fragment_contribution = pd.DataFrame(sum_fragment_value_res, columns=['env', 'core_smi', 'contribution_mean_value']).dropna(
        axis='index')
    pd_fragment_contribution_mean = pd_fragment_contribution.groupby(['env', 'core_smi']).apply(calc_advanced_mean,
                                                                                                include_groups=False).reset_index()
    pd_fragment_contribution_mean['num_heavy_atom'] = pd_fragment_contribution_mean['core_smi'].apply(
        lambda x: cal_core_num_heavy_atom(x))

    pd_fragment_contribution_mean = pd_fragment_contribution_mean.loc[:,
                                    ['env', 'core_smi', 'num_heavy_atom', 'freq', 'contribution_mean',
                                     'contribution_mean_list']]
    return pd_fragment_contribution_mean


def add_smi_to_frag_item(item, smi):
    return tuple([*item, smi])


def fragment_mol_mp(mol, radius):
    """

    :param mol:
    :param radius:
    :return: [(env, core, fragment_rdkit_ids, smi), ]
    """
    protected_ids = set()

    if mol.HasProp('protected_user_canon_ids'):
        protected_user_ids = set(
            user_protected_atoms.get_atom_idxs_for_canon(
                mol=mol, canon_idxs=list(map(int, mol.GetProp('protected_user_canon_ids').split(',')))))
    else:
        protected_user_ids = set()

    if mol.HasProp('_protected_contrib_atom_canon_ids'):
        protected_contrib_canon_ids = eval(mol.GetProp('_protected_contrib_atom_canon_ids'))
        protected_contrib_ids = set(user_protected_atoms.get_atom_idxs_for_canon(
            mol=mol, canon_idxs=protected_contrib_canon_ids))
    else:
        protected_contrib_ids = set()

    protected_ids.update(protected_user_ids, protected_contrib_ids)

    for i in protected_ids:
        mol.GetAtomWithIdx(i).SetIntProp('__tmp', 1)

    mol = molecules.neutralize_atoms(Chem.RemoveHs(mol))

    for a in mol.GetAtoms():
        if a.HasProp('__tmp') and a.GetIntProp('__tmp'):
            mol.append(a.GetIdx())
            a.ClearProp('__tmp')

    fragment_tuples_with_smi = list(map(partial(add_smi_to_frag_item, smi=mol.GetProp('__smi')),
                            crem.__fragment_mol(mol, radius=radius,
                                                protected_ids=protected_ids,
                                                symmetry_fixes=True)))

    return fragment_tuples_with_smi


def run_fragmentation(mol_list, ncpu, radius):
    """

    :param mol_list: list of RDKit mols
    :param ncpu: int
    :param radius: int
    :return: list[(env, core, fragment_rdkit_ids, smi),]
    """
    p = Pool(ncpu)

    res_out = []
    try:
        for res in p.imap_unordered(partial(fragment_mol_mp, radius=radius), mol_list, chunksize=1000):
            res_out.extend(res)
    finally:
        p.close()
        p.join()

    return res_out


def cal_core_num_heavy_atom(core):
    mm = Chem.MolFromSmiles(core, sanitize=False)
    num_heavy_atoms = mm.GetNumHeavyAtoms() if mm else float('inf')
    return num_heavy_atoms


def prepare_for_insert_to_cremdb_mp(item):
    """

    :param item: (env_frag, core_smi, num_heavy_atom, freq, contribution_mean, contribution_mean_list)
    :return: 2 tuples to insert separately
     (env, core_smi, num_heavy_atom, sma, dist2, freq) and (env, core_smi,  contribution_mean, contribution_mean_list)
    """

    env_frag, core_smi, num_heavy_atom, freq, contribution_mean, contribution_mean_list = item
    sma, dist2 = import_env_to_db.__get_additional_data(data=[(env_frag, core_smi)], pool=None)[0]
    return (env_frag, core_smi, num_heavy_atom, sma, dist2, freq), \
        (contribution_mean, contribution_mean_list, env_frag, core_smi)


def prepare_to_insert_or_update_to_cremdb(frag_data_list, unique_env_core_pairs_to_update, ncpu):
    """

    :param frag_data_list: # ('env', 'core_smi', 'num_heavy_atom', 'freq', 'contribution_mean', 'contribution_mean_list')
    :param unique_env_core_pairs_to_update: # [('env', 'core_smi')]
    :param ncpu:
    :return: 2 list of tuples to insert to db separately
     Base database info: (env, core_smi, num_heavy_atom, sma, dist2, freq)
     Contrib database info: (env, core_smi,  contribution_mean, contribution_mean_list)
    """

    p = Pool(ncpu)

    res_data_base_to_insert, res_data_contribution_insert_and_update = [], []
    freq_data_update = []
    try:
        for res_item_base, res_item_contribution in p.imap_unordered(prepare_for_insert_to_cremdb_mp, frag_data_list):
            if (res_item_base[0], res_item_base[1]) in unique_env_core_pairs_to_update:
                # freq, env, core
                freq_data_update.append((res_item_base[5], res_item_base[0], res_item_base[1]))
            else:
                # env_frag, core_smi, num_heavy_atom, sma, dist2, freq
                res_data_base_to_insert.append(res_item_base)
            # contribution_mean, contribution_mean_list, env_frag, core_smi
            res_data_contribution_insert_and_update.append(res_item_contribution)
    finally:
        p.close()
        p.join()

    return res_data_base_to_insert, freq_data_update, res_data_contribution_insert_and_update


# def update_query(update_list, table_name):
#     """
#
#     :param update_list: [(env, core_smi, contrib_mean_value, contrib_value_lists), ]
#     :return: str. SQL query for update
#     """
#     contrib_mean_cases = " ".join(
#         f'WHEN (env="{_env}" AND core_smi="{_core}") THEN "{_contrib_mean_value}"'
#         for (_env, _core, _contrib_mean_value, _contrib_value_lists) in update_list
#     )
#     contrib_mean_lists_cases = " ".join(
#         f'WHEN (env="{_env}" AND core_smi="{_core}") THEN "{_contrib_value_lists}"'
#         for (_env, _core, _contrib_mean_value, _contrib_value_lists) in update_list
#     )
#
#     # Build the row-value list for the WHERE clause
#     where_pairs = ",".join(
#         f'("{_env}","{_core}")'
#         for (_env, _core, _contrib_mean_value, _contrib_value_lists) in update_list
#     )
#
#     # Combine everything into one bulk UPDATE
#     sql = f"""
#     UPDATE {table_name}
#     SET
#         contribution_mean = CASE
#             {contrib_mean_cases}
#         END,
#         contribution_mean_list = CASE
#             {contrib_mean_lists_cases}
#         END
#     WHERE (env, core_smi) IN ({where_pairs});
#     """
#     return sql


def add_data_to_db(base_data_to_insert, freq_data_to_update,
                   contrib_data_to_insert_and_update,
                   output_fname, radius):
    """

    :param base_data_to_insert:
    :param freq_data_to_update:
    :param contrib_data_to_insert_and_update:
    :param output_fname:
    :param radius:
    :return:
    """
    if not os.path.isfile(output_fname):
        table_name = import_env_to_db.create_table(output_fname, radius, counts=True)
        with sqlite3.connect(output_fname) as conn:
            cur = conn.cursor()
            cur.execute(f"ALTER TABLE {table_name} ADD contribution_mean REAL")
            cur.execute(f"ALTER TABLE {table_name} ADD contribution_mean_list TEXT")
            conn.commit()

    else:
        table_name = 'radius%i' % radius

    cols_list = ['env', 'core_smi', 'core_num_atoms', 'core_sma', 'dist2', 'freq']
    with sqlite3.connect(output_fname) as conn:
        cur = conn.cursor()

        if base_data_to_insert:
            cols = ', '.join(cols_list)
            cur.executemany(f"INSERT INTO {table_name} ({cols}) VAlUES({','.join('?' * len(cols_list))})",
                            base_data_to_insert)
            # conn.commit()

        # join freq + contrib info
        if freq_data_to_update:
            conn.executemany(f"""UPDATE {table_name}
                                     SET
                                         freq = ?
                                     WHERE
                                         env = ? AND core_smi = ?
                                      """, freq_data_to_update)

        # for env, core_smi, contrib_mean_value, contrib_value_lists in contrib_data_to_insert_and_update:
        # contribution_mean, contribution_mean_list, env, core
        conn.executemany(f"""UPDATE {table_name}
                             SET
                                 contribution_mean = ?,
                                 contribution_mean_list = ?
                             WHERE
                                 env = ? AND core_smi = ?
                              """, contrib_data_to_insert_and_update)
        conn.commit()

    # return output_fname


def update_by_existing_contrib_data(new_contrib_pddata, db_fname, radius):
    """

    :param new_contrib_pddata: pd.DataFrame(cols=['env', 'core_smi', 'num_heavy_atom', 'freq', 'contribution_mean', 'contribution_mean_list']]
    :param db_fname: crem db fragment db with previous fragments
    :param radius: int
    :return:
    Updated mean contrib values: list[(env, core_smi, freq, contribution_mean, contribution_mean_list),]
    Unique db_indexes pairs to update: list[(env, core),]
    """

    def update_mean(rows):
        """

        :param rows:
        :return:
        """
        new_mean = round(sum(rows['contrib_sum']) / sum(rows['freq']), 3)
        new_freq = sum(rows['freq'])
        contribution_mean_list = str(list(chain.from_iterable([eval(i) for i in rows['contribution_mean_list']])))
        return pd.Series({'contribution_mean': new_mean,
                          'freq': new_freq,
                          'contribution_mean_list': contribution_mean_list,
                          'num_heavy_atom': rows['num_heavy_atom'].unique()[0]
                          })

    if not os.path.isfile(db_fname):
        contrib_data_list = [list(i) for i in new_contrib_pddata.itertuples(index=False)]
        return contrib_data_list, []

    table_name = 'radius%i' % radius
    unique_index_pairs = new_contrib_pddata[['env', 'core_smi']].drop_duplicates()

    new_index_pairs_str = ",".join(
        f"('{row.env}','{row.core_smi}')"
        for row in unique_index_pairs.itertuples(index=False))

    sql = f"""
    SELECT env, core_smi, freq, contribution_mean, contribution_mean_list
    FROM {table_name}
    WHERE (env, core_smi) IN ({new_index_pairs_str})
    AND contribution_mean IS NOT NULL;
    """

    with sqlite3.connect(db_fname) as conn:
        db_data_for_env_core_pairs = pd.read_sql(sql, conn)

    unique_index_pairs_to_update = [tuple(i) for i in db_data_for_env_core_pairs[['env', 'core_smi']].drop_duplicates().itertuples(index=False)]
    # db_data_for_env_core_pairs = db_data_for_env_core_pairs.dropna('contribution_mean')
    new = pd.concat([new_contrib_pddata, db_data_for_env_core_pairs])
    new['contrib_sum'] = new['contribution_mean'] * new['freq']
    new_mean_data = new.groupby(['env', 'core_smi']).apply(update_mean, include_groups=False).reset_index()

    new_mean_data = new_mean_data.loc[:, ['env', 'core_smi', 'num_heavy_atom', 'freq', 'contribution_mean',
                                          'contribution_mean_list']]

    contrib_data_list = [list(i) for i in new_mean_data.itertuples(index=False)]
    return contrib_data_list, unique_index_pairs_to_update


def create_or_update_crossover_db(mol_list, out_fname, radius, ncpu):
    """
    Create CReM fragment Database from generated molecules with Docking Score contribution Info
    :param mol_list: list of mols with Hs with __smi, _atom_contribution, _protected_contrib_mol_atom_ids properties
    :param out_fname: CReM fragment db name
    :param radius: int
    :param ncpu: int
    :return:
    """
    mol_list_with_not_0_fitness =  [mol for mol in mol_list if mol.GetDoubleProp('_mol_fitness') >= 0]

    contribution_dict = {mol.GetProp('__smi'): eval(mol.GetProp('_mol_atom_contrib'))
    if mol.HasProp('_mol_atom_contrib') else None for mol in mol_list_with_not_0_fitness}

    fragment_list = run_fragmentation(mol_list=mol_list_with_not_0_fitness, ncpu=ncpu, radius=radius)

    # ('env', 'core_smi', 'num_heavy_atom', 'freq', 'contribution_mean', 'contribution_mean_list')
    fragment_contribution_pddata_new = calculate_fragment_contribution(fragment_data_list=fragment_list,
                                                                       atom_contribution_dict=contribution_dict,
                                                                       ncpu=ncpu)

    fragment_contribution_data_list, unique_pairs_to_update = update_by_existing_contrib_data(
        fragment_contribution_pddata_new,
        db_fname=out_fname,
        radius=radius)

    base_data_to_insert, freq_data_to_update, contrib_data_to_insert_and_update = prepare_to_insert_or_update_to_cremdb(
        fragment_contribution_data_list,
        unique_env_core_pairs_to_update=unique_pairs_to_update,
        ncpu=ncpu)

    add_data_to_db(base_data_to_insert=base_data_to_insert,
                   contrib_data_to_insert_and_update=contrib_data_to_insert_and_update,
                   freq_data_to_update=freq_data_to_update,
                   output_fname=out_fname, radius=radius)
