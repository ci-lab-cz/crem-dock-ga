import time
from itertools import chain
from functools import partial
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

import database
import logging
import sqlite3
from collections import defaultdict

def add_fitness_term(mol_fitness, n, value_scaled_new):
    return (mol_fitness**n * value_scaled_new)**(1 / (n + 1))

def update_fitness_with_docking(docking_value_scaled, mol_fitness, n):
    dock_fitness_value_scale_sqrt = np.sqrt(docking_value_scaled)
    full_fitness_value = add_fitness_term(mol_fitness=mol_fitness, n=n,
                                        value_scaled_new=dock_fitness_value_scale_sqrt)
    # FIX M6: WARNING -> DEBUG, written per molecule. See FIXES.md
    logging.debug(f'Scaling: docking_value_scaled:{docking_value_scaled} mol_fitness:{mol_fitness} full:{full_fitness_value}')

    return full_fitness_value

def softmax_vina(scores, alpha=1.0, best_score=None):
    scaled = alpha * np.array(scores)
    if best_score is None:
        best_score = np.min(scaled)
    exps = np.exp(np.array(best_score-scaled).astype(float))
    return exps / np.sum(exps)

def softmax_gnina(scores, alpha=1.0, best_score=None):
    scaled = alpha * np.array(scores)
    if best_score is None:
        best_score = np.max(scaled)
    exps = np.exp(np.array(scaled-best_score).astype(float))
    return exps / np.sum(exps)

# check zero value
def softmax(scores, scoring):
    if scoring == 'gnina':
        best_score = max(scores)
        docking_scaled = softmax_gnina(scores, alpha=1, best_score=best_score)
    else:
        best_score = min(scores)
        docking_scaled = softmax_vina(scores, alpha=1, best_score=best_score)
    return docking_scaled


def apply_fitness_sharing(mols_with_fitness, threshold, radius=3, nbits=2048):
    """Return temporary selection weights shared by whole-molecule similarity niches.

    Molecules with Morgan-fingerprint Tanimoto similarity greater than or equal to ``threshold``
    share their selection weight. The molecule itself is part of its niche, while duplicate rows of
    one molecular identity count once. The shared values are rescaled to the original sum so enabling
    sharing does not also change the acceptance-temperature heuristic in parallel mode. Neither the
    input array nor any molecule property is modified.

    :return: ``(molecules_with_shared_weights, niche_sizes)`` in the input order
    """
    rows = np.asarray(mols_with_fitness, dtype=object)
    if len(rows) == 0:
        return np.empty((0, 2), dtype=object), np.array([], dtype=int)

    fingerprints, identities = [], []
    for mol in rows[:, 0]:
        identity = (mol.GetProp('__smi') if mol.HasProp('__smi')
                    else Chem.MolToSmiles(Chem.RemoveHs(mol), canonical=True,
                                          isomericSmiles=True))
        identities.append(identity)
        try:
            fingerprints.append(AllChem.GetMorganFingerprintAsBitVect(
                Chem.RemoveHs(mol), radius, nBits=nbits, useChirality=True))
        except Exception as error:
            logging.debug(f'Could not calculate a fingerprint for fitness sharing: {error}')
            fingerprints.append(None)

    # Fallback padding and --allow_duplicates may put the same molecule into several rows. Niche
    # size describes distinct chemistry, so every unique molecular identity contributes at most
    # once. The existing selection/padding behavior itself is deliberately unchanged.
    unique_fingerprints = {}
    for identity, fingerprint in zip(identities, fingerprints):
        unique_fingerprints.setdefault(identity, fingerprint)

    niche_sizes = []
    for fingerprint in fingerprints:
        if fingerprint is None:
            niche_sizes.append(1)
            continue
        niche_sizes.append(sum(
            other is not None and DataStructs.TanimotoSimilarity(fingerprint, other) >= threshold
            for other in unique_fingerprints.values()))

    original_values = np.asarray(rows[:, 1], dtype=float)
    shared_values = original_values / np.asarray(niche_sizes, dtype=float)
    original_sum, shared_sum = original_values.sum(), shared_values.sum()
    if original_sum > 0 and shared_sum > 0:
        shared_values *= original_sum / shared_sum

    shared_rows = np.array([[mol, value] for mol, value in zip(rows[:, 0], shared_values)],
                           dtype=object)
    for (mol, original), shared, niche_size in zip(rows, shared_values, niche_sizes):
        smi = mol.GetProp('__smi') if mol.HasProp('__smi') else Chem.MolToSmiles(Chem.RemoveHs(mol))
        logging.debug(f'Fitness sharing: smi={smi} original_weight={float(original):.8g} '
                      f'shared_weight={shared:.8g} niche_size={niche_size} '
                      f'threshold={threshold} radius={radius} nbits={nbits}')

    return shared_rows, np.asarray(niche_sizes, dtype=int)

def _piecewise_asym_sigmoid(s, mu1, mu2, tau1, tau2, score_best, score_node,
                           score_worst, sign, ymax=0.98):
    if sign < 0:
        # sign = -1
        cond = s >= score_node
    else:
        # sign = 1
        cond = s <= score_node
    if cond:
        # Segment 1 raw logistic (decreasing)
        raw = 1 / (1 + np.exp(sign * (s - mu1) / tau1))
        raw_best = 1 / (1 + np.exp(sign * (score_best - mu1) / tau1))
        raw_node = 1 / (1 + np.exp(sign * (score_node - mu1) / tau1))
        f1 = 0.5 + (raw - raw_node) / (raw_best - raw_node) * 0.5
        scaled_value = 0.5 + (f1 - 0.5) * ((ymax - 0.5) / 0.5)
    else:
        # Segment 2 raw logistic (decreasing)
        raw = 1 / (1 + np.exp(sign * (s - mu2) / tau2))
        raw_node = 1 / (1 + np.exp(sign * (score_node - mu2) / tau2))
        raw_worst = 1 / (1 + np.exp(sign * (score_worst - mu2) / tau2))
        scaled_value = (raw - raw_worst) / (raw_node - raw_worst) * 0.5

    return max(scaled_value, 1e-07)


def piecewise_asym_sigmoid(scores, scoring, pool):
    if scoring == 'gnina':
        score_best = round(max(scores), 2)
        score_node = round(score_best-2, 2)
        score_worst = round(min(scores), 2)
        # score_worst = round(score_best-5, 2)
        sign = -1
    else:
        score_best = round(min(scores), 2)
        score_node = round(score_best+2, 2)
        score_worst = round(max(scores), 2)
        # score_worst = round(score_best+5, 2)
        sign = 1

    mu1, tau1 = round((score_best + score_node) / 2, 2), 1.0  # segment1 center & steepness
    mu2, tau2 = round((score_node + score_worst), 2) / 2, 4.0  # segment2 center & steepness
    ymax = 0.98

    func = partial(_piecewise_asym_sigmoid, mu1=mu1, mu2=mu2, tau1=tau1, tau2=tau2,
                   score_best=score_best, score_node=score_node, score_worst=score_worst,
                   sign=sign, ymax=ymax)

    # return np.vectorize(func)(np.array(scores, dtype=float))
    return np.array(list(pool.map(func, scores)))
    # Raw logistic for segment 1 and segment 2
    # raw1 = 1 / (1 + np.exp(sign * (s - mu1) / tau1))
    # raw_best = 1 / (1 + np.exp(sign * (score_best - mu1) / tau1))
    # raw_node1 = 1 / (1 + np.exp(sign * (score_node - mu1) / tau1))
    # seg1 = 0.5 + (raw1 - raw_node1) / (raw_best - raw_node1) * 0.5
    # # Scale [0.5,1] → [0.5, ymax]
    # seg1 = 0.5 + (seg1 - 0.5) * ((ymax - 0.5) / 0.5)
    #
    # raw2 = 1 / (1 + np.exp(sign * (s - mu2) / tau2))
    # raw_node2 = 1 / (1 + np.exp(sign * (score_node - mu2) / tau2))
    # raw_worst = 1 / (1 + np.exp(sign * (score_worst - mu2) / tau2))
    # seg2 = (raw2 - raw_worst) / (raw_node2 - raw_worst) * 0.5
    #
    # # Choose segment based on score_node
    # if scoring == 'vina':
    #     cond = s <= score_node
    # else:
    #     cond = s >= score_node
    #
    # f = np.where(cond, seg1, seg2)
    # return np.clip(f, 0, ymax)

    # if sign < 0:
    #     # sign = -1
    #     cond = scores >= score_node
    # else:
    #     # sign = 1
    #     cond = scores <= score_node
    # if cond:
    #     # Segment 1 raw logistic (decreasing)
    #     raw = 1 / (1 + np.exp(sign * (scores - mu1) / tau1))
    #     raw_best = 1 / (1 + np.exp(sign * (score_best - mu1) / tau1))
    #     raw_node = 1 / (1 + np.exp(sign * (score_node - mu1) / tau1))
    #     f1 = 0.5 + (raw - raw_node) / (raw_best - raw_node) * 0.5
    #     return 0.5 + (f1 - 0.5) * ((ymax - 0.5) / 0.5)
    # else:
    #     # Segment 2 raw logistic (decreasing)
    #     raw = 1 / (1 + np.exp(sign * (s - mu2) / tau2))
    #     raw_node = 1 / (1 + np.exp(sign * (score_node - mu2) / tau2))
    #     raw_worst = 1 / (1 + np.exp(sign * (score_worst - mu2) / tau2))
    #     return (raw - raw_worst) / (raw_node - raw_worst) * 0.5

    # value_scaled = max(piecewise_asym_sigmoid(s=value,
    #                                           mu1=sigmoid_param_dict['docking_score']['mu1'],
    #                                           mu2=sigmoid_param_dict['docking_score']['mu2'],
    #                                           tau1=sigmoid_param_dict['docking_score']['tau1'],
    #                                           tau2=sigmoid_param_dict['docking_score']['tau2'],
    #                                           score_best=sigmoid_param_dict['docking_score']['score_best'],
    #                                           score_node=sigmoid_param_dict['docking_score']['score_node'],
    #                                           score_worst=sigmoid_param_dict['docking_score']['score_worst'],
    #                                           sign=sigmoid_param_dict['docking_score']['sign']), 0.0000001)


def calculate_full_fitness(parents_and_children_list, n_mol_fitness_terms, scoring, pool, norm_func='softmax'):
    mols, docking_scores, mol_fitness = [], [], []
    for m in parents_and_children_list:
        if not m.HasProp('_docking_score'):
            continue
        if n_mol_fitness_terms > 0:
            if not m.HasProp('_mol_fitness'): # or m.GetDoubleProp('_mol_fitness') < 0:
                continue
            mol_fitness.append(m.GetDoubleProp('_mol_fitness'))
        mols.append(m)
        docking_scores.append(round(m.GetDoubleProp('_docking_score'), 3))

    if not docking_scores:
        # FIX F8: return an indexable empty result. See FIXES.md
        return np.empty((0, 2), dtype=object)
    s = time.time()
    if norm_func == 'softmax':
        docking_scaled = softmax(scores=docking_scores, scoring=scoring)
    else:
        # The CLI no longer exposes --norm_func, so this branch is currently unreachable from
        # normal gencrem.py runs. Keep it for programmatic callers/tests that still exercise it.
        docking_scaled = piecewise_asym_sigmoid(scores=docking_scores, scoring=scoring, pool=pool)
    logging.debug(f'Finish dynamic fitness calculation in {round(time.time()-s, 3)} s for {norm_func}')

    if len(mol_fitness) == 0: #or sum(mol_fitness) == 0:
        return np.array([[m,s] for m,s in zip(mols, docking_scaled)])

    res = []
    s = time.time()
    for k, full_fitness_value in enumerate(pool.starmap(partial(update_fitness_with_docking, n=n_mol_fitness_terms),
                                                        [(i,j) for i,j in zip(docking_scaled, mol_fitness)])):
        res.append([mols[k], full_fitness_value])
    logging.debug(f'Finish full fitness calculation in {round(time.time() - s, 3)} s')

    # for m, docking_value_scaled, mol_fitness_value in zip(mols, docking_scaled, mol_fitness):
    #     # dock_fitness_value_scale1 = update_fitness_with_docking(mol_fitness=mol_fitness_value, n=n_mol_fitness_terms, value_scaled_new=docking_value_scaled)
    #     # full_fitness_value = update_fitness_with_docking(mol_fitness=dock_fitness_value_scale1, n=n_mol_fitness_terms + 1, value_scaled_new=docking_value_scaled)
    #     res.append([m, full_fitness_value])

    logging.debug(f'Check mol_fitness: {mol_fitness}, dock_scores: {docking_scores} ' #, probs: {res} '
                  f'probs: {[i[1] for i in res]}')

    return np.array(res)

# def scale_plif(x, threshold, k=3):
#     return (x - threshold) / k + (threshold - 0)
def scale_plif_sim(x, plif_map):
    """
    :param x: plif_sim - [0-1]
    :param plif_map:
    :return:
    """
    scaled_value = 1e-08
    # for i in plif_map.keys():
    #     if x >= i:
    #         scaled_value = plif_map[i]
    # return scaled_value
    if plif_map is None:
        return x #[0-1]
    else:
        for i in plif_map.keys():
            if x >= i:
                scaled_value = plif_map[i]
    return max(scaled_value, 1e-08)
    # return plif_map.get(x, 1e-08)



def get_plif_map(plif_contact_map_values, plif_list):
    if plif_contact_map_values is None:
        # plif_map = {round(i/max_plif, 3)-0.05: round(i/max_plif, 3) for i in range(max_plif)}
        return None
    if not plif_list:
        raise ValueError('A non-empty PLIF interaction list is required for a PLIF map')
    max_plif = len(plif_list)
    if len(plif_contact_map_values) != max_plif + 1:
        raise ValueError('The PLIF map must contain one value for every possible contact count: '
                         f'expected {max_plif + 1}, got {len(plif_contact_map_values)}')
    # Preserve every possible contact count. One-decimal flooring merged adjacent bins whenever
    # more than ten interactions were requested.
    plif_map = {i / max_plif: scaled_value
                for i, scaled_value in enumerate(plif_contact_map_values)}
    logging.debug(f'plif map: {plif_map}')  # FIX M6: setup detail, not a warning
    return plif_map


def get_sigmoid_param_dict(db_fname, terms, terms_maximize, terms_minimize,
                           cutoff_dict):
    """

    :param conn:
    :param terms:
    :param terms_maximize:
    :param terms_minimize:
    :param cutoff_dict:
    :return:
    """
    dynamic_sigmoid_param_dict = defaultdict(dict) #'midpoint': {}, 'curve_rate': {}

    for term in terms:
        if term in ['docking_score', 'plif_sim']:
            continue

        if term == 'rmsd':
            # midpoint = cutoff_dict['rmsd']+0.2
            # midpoint = cutoff_dict['rmsd']-1
            midpoint = 2.8
        else:
            with sqlite3.connect(db_fname) as conn:
                min_values, max_values = database.get_min_max_terms(conn, terms)
            res_dict_min = {term: value for term, value in zip(terms, min_values)}
            res_dict_max = {term: value for term, value in zip(terms, max_values)}
            midpoint = np.mean([res_dict_min[term], res_dict_max[term]])

        dynamic_sigmoid_param_dict[term]['midpoint'] = midpoint

        # sigmoid_param_dict['curve_rate'][term] = -5
        # if res_dict_min[term] != res_dict_max[term]:
        #     sigmoid_param_dict['curve_rate'][term] = get_optimal_curve_rate(x_worst = res_dict_max[term],
        #                                                                         x_best = res_dict_min[term],
        #                                                                         midpoint=midpoint,
        #                                                                         max_activation_value=0.9)
        # else:
        if term in terms_minimize:
            dynamic_sigmoid_param_dict[term]['curve_rate'] = -3 # -5 -2
        if term in terms_maximize:
            dynamic_sigmoid_param_dict[term]['curve_rate'] = 5 #5
        if term == 'rmsd':
            # sigmoid_param_dict['curve_rate'][term] = -10000
            # dynamic_sigmoid_param_dict[term]['curve_rate'] = -10
            dynamic_sigmoid_param_dict[term]['curve_rate'] = -3
        # if term == 'plif_sim':
        #     sigmoid_param_dict[term]['curve_rate'] = 2

    return dynamic_sigmoid_param_dict



def _return_fitness_gene_function_with_molids(terms, fitness_function,
                                              sigmoid_param_dict, plif_map,
                                              terms_to_minimize, terms_to_maximize,
                                              cutoff_dict):
    """

    :param terms:
    :param fitness_function:
    :param sigmoid_param_dict:
    :param cutoff:
    :return:
    """
    mol_name = terms[0]
    fitness = fitness_function(terms=terms[1], cutoff_dict=cutoff_dict, sigmoid_param_dict=sigmoid_param_dict,
                               terms_to_minimize=terms_to_minimize,
                               terms_to_maximize=terms_to_maximize,
                               plif_map=plif_map)#, 1e-08)
    return mol_name, fitness


def calc_and_save_mol_fitness(db_fname, sigmoid_param_dict,
                              terms, cutoff_dict, plif_map,
                              fitness_chromosome_function,
                              terms_to_minimize, terms_to_maximize,
                              pool, molids=None):
    """

    :param db_fname:
    :param ncpu:
    :param sigmoid_param_dict:
    :param terms:
    :param cutoff_dict:
    :param fitness_chromosome_function:
    :param terms_to_minimize:
    :param terms_to_maximize:
    :param molids:
    :return:
    """
    with sqlite3.connect(db_fname) as conn:
        cur = conn.cursor()
        # update fitness only for new docked molecules
        if molids is None:
            iteration = list(cur.execute("SELECT max(iteration) FROM mols"))[0][0]
            molids = database.get_docked_mol_ids(conn, iteration)
        if not molids:
            logging.debug('No molecule IDs were supplied for molecular-fitness update')
            return

        smi_list = list(chain.from_iterable(cur.execute(
                        f"SELECT smi FROM mols WHERE id IN ({','.join('?' * len(molids))}) AND mol_block IS NOT NULL AND mol_fitness IS NULL", molids)))
        mols_terms = {i[0]: {k: j for k, j in zip(terms, i[1:])} for i in
                      database.get_terms(conn=conn, smi_list=smi_list, terms=['id'] + terms)}

        gene_fitness_list = []

    for mol_id, gene_fitness in pool.imap_unordered(partial(_return_fitness_gene_function_with_molids,
                                                          fitness_function=fitness_chromosome_function,
                                                          sigmoid_param_dict=sigmoid_param_dict,
                                                          terms_to_minimize=terms_to_minimize,
                                                          terms_to_maximize=terms_to_maximize,
                                                          cutoff_dict=cutoff_dict, plif_map=plif_map),
                                                  mols_terms.items()):
        gene_fitness_list.append((gene_fitness, mol_id))

    with sqlite3.connect(db_fname) as conn:
        database.update_mol_fitness_db(conn=conn, fitness_list=gene_fitness_list)


# def update_dynamic_gene_fitness(db_fname, ncpu, sigmoid_param_dict, terms, plif_cutoff,
#                                 fitness_chromosome_function, max_rmsd, terms_to_minimize, terms_to_maximize,
#                                 iteration, update_db, pool, molids=None):
#     """
#
#     :param db_fname:
#     :param ncpu:
#     :param sigmoid_param_dict:
#     :param terms:
#     :param plif_cutoff:
#     :param fitness_chromosome_function:
#     :param max_rmsd:
#     :param terms_to_minimize:
#     :param terms_to_maximize:
#     :param molids:
#     :return:
#     """
#     conn = sqlite3.connect(db_fname)
#     try:
#         cur = conn.cursor()
#         # update fitness only for new docked mols
#         if not molids:
#             iteration = list(cur.execute("SELECT max(iteration) FROM mols"))[0][0]
#             molids = database.get_docked_mol_ids(conn, iteration)
#
#         # update max-min values of terms after mutation and docking
#         dynamic_sigmoid_param_dict_tmp = get_dynamic_sigmoid_param_dict(conn=conn, terms=terms, terms_to_maximize=terms_to_maximize,
#                                                                         terms_to_minimize=terms_to_minimize, plif_cutoff=plif_cutoff,
#                                                                         max_rmsd=max_rmsd)
#         # check if dynamic_dict changed if so update db
#         mols_terms = {}
#         update_all_fitnesses = False
#
#         if sigmoid_param_dict != dynamic_sigmoid_param_dict_tmp:
#             logging.info(
#                 f'Update dynamic fitness function: from {sigmoid_param_dict} to {dynamic_sigmoid_param_dict_tmp}. '
#                 f'iteration {iteration}')
#
#             if update_db:
#                 all_smiles = list(chain.from_iterable(cur.execute(
#                     f"SELECT smi FROM mols WHERE (mol_fitness > 1e-08 OR mol_fitness IS NULL) AND mol_block IS NOT NULL")))
#                 mols_terms = {i[0]: {k: j for k, j in zip(terms, i[1:])} for i in
#                               database.get_terms_for_smi(conn=conn,
#                                                          smi_list=all_smiles, terms=['id'] + terms)}
#
#             sigmoid_param_dict = dynamic_sigmoid_param_dict_tmp
#             update_all_fitnesses = True
#         else:
#             smi_list = list(chain.from_iterable(cur.execute(
#                 f"SELECT smi FROM mols WHERE id IN ({','.join('?' * len(molids))}) AND mol_block IS NOT NULL", molids)))
#             mols_terms = {i[0]: {k: j for k, j in zip(terms, i[1:])} for i in
#                           database.get_terms_for_smi(conn=conn,
#                                                      smi_list=smi_list, terms=['id'] + terms)}
#
#         gene_fitness_list = []
#
#         conn.close()
#         # with Pool(min(len(mols_terms.items()), ncpu*3)) as p:
#         for mol_id, gene_fitness in pool.imap_unordered(partial(_return_fitness_gene_function_with_molids,
#                                                       fitness_function=fitness_chromosome_function,
#                                                       sigmoid_param_dict=sigmoid_param_dict,
#                                                       cutoff={'plif_sim': plif_cutoff, 'rmsd': max_rmsd}),
#                                               mols_terms.items()):
#             gene_fitness_list.append((gene_fitness, mol_id))
#
#         conn = sqlite3.connect(db_fname)
#         database.update_mol_fitness_db(conn=conn, fitness_list=gene_fitness_list)
#
#     finally:
#         conn.close()
#
#     return update_all_fitnesses, sigmoid_param_dict
