import time
from itertools import chain
from multiprocessing import Pool
from functools import partial
import numpy as np

import database
import logging
import sqlite3
from collections import defaultdict

def add_fitness_term(mol_fitness, n, value_scaled_new):
    return (mol_fitness**n * value_scaled_new)**(1 / (n + 1))

def update_fitness_with_docking(docking_value_scaled, mol_fitness, n):
    dock_fitness_value_scale_pow1 = add_fitness_term(mol_fitness=mol_fitness, n=n,
                                               value_scaled_new=docking_value_scaled)
    full_fitness_value = add_fitness_term(mol_fitness=dock_fitness_value_scale_pow1, n=n + 1,
                                        value_scaled_new=docking_value_scaled)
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
    #                                           mu1=dynamic_sigmoid_param_dict['docking_score']['mu1'],
    #                                           mu2=dynamic_sigmoid_param_dict['docking_score']['mu2'],
    #                                           tau1=dynamic_sigmoid_param_dict['docking_score']['tau1'],
    #                                           tau2=dynamic_sigmoid_param_dict['docking_score']['tau2'],
    #                                           score_best=dynamic_sigmoid_param_dict['docking_score']['score_best'],
    #                                           score_node=dynamic_sigmoid_param_dict['docking_score']['score_node'],
    #                                           score_worst=dynamic_sigmoid_param_dict['docking_score']['score_worst'],
    #                                           sign=dynamic_sigmoid_param_dict['docking_score']['sign']), 0.0000001)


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

    s = time.time()
    if norm_func == 'softmax':
        docking_scaled = softmax(scores=docking_scores, scoring=scoring)
    else:
        docking_scaled = piecewise_asym_sigmoid(scores=docking_scores, scoring=scoring, pool=pool)
    logging.debug(f'Finish dynamic fitness calculation in {round(time.time()-s, 3)} s for {norm_func}')

    # logging.debug(f'Mol fitness sum: {sum(mol_fitness)} equals 0 {sum(mol_fitness) == 0}')
    if not mol_fitness: #or sum(mol_fitness) == 0:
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

    logging.debug(f'Check mol_fitness: {mol_fitness}, dock_scores: {docking_scores}, probs: {res}')

    return np.array(res)


def get_dynamic_sigmoid_param_dict(conn, terms, terms_maximize, terms_minimize,
                                   plif_cutoff, max_rmsd):
    """

    :param conn:
    :param terms:
    :param terms_maximize:
    :param terms_minimize:
    :param plif_cutoff:
    :param max_rmsd:
    :return:
    """
    dynamic_sigmoid_param_dict = defaultdict(dict) #'midpoint': {}, 'curve_rate': {}
    min_values, max_values = database.get_min_max_terms(conn, terms)
    res_dict_min = {term: value for term, value in zip(terms, min_values)}
    res_dict_max = {term: value for term, value in zip(terms, max_values)}

    for term in terms:
        if term == 'docking_score':
            continue

        else:
            if term == 'plif_sim':
                midpoint = np.mean([plif_cutoff, res_dict_max[term]])
            elif term == 'rmsd':
                midpoint = max_rmsd + 0.1
            else:
                midpoint = np.mean([res_dict_min[term], res_dict_max[term]])

            dynamic_sigmoid_param_dict[term]['midpoint'] = midpoint

        # dynamic_sigmoid_param_dict['curve_rate'][term] = -5
        # if res_dict_min[term] != res_dict_max[term]:
        #     dynamic_sigmoid_param_dict['curve_rate'][term] = get_optimal_curve_rate(x_worst = res_dict_max[term],
        #                                                                         x_best = res_dict_min[term],
        #                                                                         midpoint=midpoint,
        #                                                                         max_activation_value=0.9)
        # else:
        if term in terms_minimize:
            dynamic_sigmoid_param_dict[term]['curve_rate'] = -3 # -5 -2
        if term in terms_maximize:
            dynamic_sigmoid_param_dict[term]['curve_rate'] = 5 #5
        if term == 'rmsd':
            # dynamic_sigmoid_param_dict['curve_rate'][term] = -10000
            dynamic_sigmoid_param_dict[term]['curve_rate'] = -10

    return dynamic_sigmoid_param_dict



def _return_fitness_gene_function_with_molids(terms, fitness_function, dynamic_sigmoid_param_dict, cutoff):
    """

    :param terms:
    :param fitness_function:
    :param dynamic_sigmoid_param_dict:
    :param cutoff:
    :return:
    """
    mol_name = terms[0]
    fitness = fitness_function(terms=terms[1], cutoff=cutoff, dynamic_sigmoid_param_dict=dynamic_sigmoid_param_dict)#, 1e-08)
    return mol_name, fitness

def update_gene_fitness(db_fname, ncpu, dynamic_sigmoid_param_dict, terms, plif_cutoff,
                        fitness_chromosome_function, max_rmsd, terms_minimize, terms_maximize,
                        iteration, update_db, pool, molids=None):
    """

    :param db_fname:
    :param ncpu:
    :param dynamic_sigmoid_param_dict:
    :param terms:
    :param plif_cutoff:
    :param fitness_chromosome_function:
    :param max_rmsd:
    :param terms_minimize:
    :param terms_maximize:
    :param molids:
    :return:
    """
    conn = sqlite3.connect(db_fname)
    try:
        cur = conn.cursor()
        # update fitness only for new docked mols
        if not molids:
            iteration = list(cur.execute("SELECT max(iteration) FROM mols"))[0][0]
            molids = database.get_docked_mol_ids(conn, iteration)

        # update max-min values of terms after mutation and docking
        dynamic_sigmoid_param_dict_tmp = get_dynamic_sigmoid_param_dict(conn=conn, terms=terms, terms_maximize=terms_maximize,
                                                                        terms_minimize=terms_minimize, plif_cutoff=plif_cutoff,
                                                                        max_rmsd=max_rmsd)
        # check if dynamic_dict changed if so update db
        mols_terms = {}
        update_all_fitnesses = False

        if dynamic_sigmoid_param_dict != dynamic_sigmoid_param_dict_tmp:
            logging.info(
                f'Update dynamic fitness function: from {dynamic_sigmoid_param_dict} to {dynamic_sigmoid_param_dict_tmp}. '
                f'iteration {iteration}')

            if update_db:
                all_smiles = list(chain.from_iterable(cur.execute(
                    f"SELECT smi FROM mols WHERE (mol_fitness > 1e-08 OR mol_fitness IS NULL) AND mol_block IS NOT NULL")))
                mols_terms = {i[0]: {k: j for k, j in zip(terms, i[1:])} for i in
                              database.get_terms_for_smi(conn=conn,
                                                         smi_list=all_smiles, terms=['id'] + terms)}

            dynamic_sigmoid_param_dict = dynamic_sigmoid_param_dict_tmp
            update_all_fitnesses = True
        else:
            smi_list = list(chain.from_iterable(cur.execute(
                f"SELECT smi FROM mols WHERE id IN ({','.join('?' * len(molids))}) AND mol_block IS NOT NULL", molids)))
            mols_terms = {i[0]: {k: j for k, j in zip(terms, i[1:])} for i in
                          database.get_terms_for_smi(conn=conn,
                                                     smi_list=smi_list, terms=['id'] + terms)}

        gene_fitness_list = []

        conn.close()
        # with Pool(min(len(mols_terms.items()), ncpu*3)) as p:
        for mol_id, gene_fitness in pool.imap_unordered(partial(_return_fitness_gene_function_with_molids,
                                                      fitness_function=fitness_chromosome_function,
                                                      dynamic_sigmoid_param_dict=dynamic_sigmoid_param_dict,
                                                      cutoff={'plif_sim': plif_cutoff, 'rmsd': max_rmsd}),
                                              mols_terms.items()):
            gene_fitness_list.append((gene_fitness, mol_id))

        conn = sqlite3.connect(db_fname)
        database.update_mol_fitness_db(conn=conn, fitness_list=gene_fitness_list)

    finally:
        conn.close()

    return update_all_fitnesses, dynamic_sigmoid_param_dict