from itertools import chain
from multiprocessing import Pool
from functools import partial
import numpy as np

import database
import logging
# import multiprocessing, logging; multiprocessing.log_to_stderr(logging.DEBUG)
import sqlite3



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
    dynamic_sigmoid_param_dict = {'midpoint': {}, 'curve_rate': {}}
    min_values, max_values = database.get_min_max_terms(conn, terms)
    res_dict_min = {term: value for term, value in zip(terms, min_values)}
    res_dict_max = {term: value for term, value in zip(terms, max_values)}

    for term in terms:
        if term == 'docking_score':
            if 'docking_score' in terms_maximize:  # gnina
                midpoint = round(res_dict_max[term], 2) - 0.2
            else:  # vina and others
                midpoint = round(res_dict_min[term], 2) + 0.5

        elif term == 'plif_sim':
            midpoint = np.mean([plif_cutoff, res_dict_max[term]])
        elif term == 'rmsd':
            midpoint = max_rmsd + 0.1
        else:
            midpoint = np.mean([res_dict_min[term], res_dict_max[term]])

        dynamic_sigmoid_param_dict['midpoint'][term] = midpoint
        # dynamic_sigmoid_param_dict['curve_rate'][term] = -5
        # if res_dict_min[term] != res_dict_max[term]:
        #     dynamic_sigmoid_param_dict['curve_rate'][term] = get_optimal_curve_rate(x_worst = res_dict_max[term],
        #                                                                         x_best = res_dict_min[term],
        #                                                                         midpoint=midpoint,
        #                                                                         max_activation_value=0.9)
        # else:
        if term in terms_minimize:
            dynamic_sigmoid_param_dict['curve_rate'][term] = -3 # -5 -2
        if term in terms_maximize:
            dynamic_sigmoid_param_dict['curve_rate'][term] = 5 #5
        if term == 'rmsd':
            # dynamic_sigmoid_param_dict['curve_rate'][term] = -10000
            dynamic_sigmoid_param_dict['curve_rate'][term] = -10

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
    fitness = fitness_function(terms=terms[1], cutoff=cutoff, dynamic_sigmoid_param_dict=dynamic_sigmoid_param_dict)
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
        # mols_terms = {}
        update_all_fitnesses = False

        if dynamic_sigmoid_param_dict != dynamic_sigmoid_param_dict_tmp:
            logging.info(
                f'Update dynamic fitness function: from {dynamic_sigmoid_param_dict} to {dynamic_sigmoid_param_dict_tmp}. '
                f'iteration {iteration}')

            if update_db:
                all_smiles = list(chain.from_iterable(cur.execute(
                    f"SELECT smi FROM mols WHERE (mol_fitness > 0 OR mol_fitness IS NULL) AND mol_block IS NOT NULL")))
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
        # with Pool(min(len(mols_terms), ncpu*3)) as p:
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