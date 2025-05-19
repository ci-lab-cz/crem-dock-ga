import logging
import random
import os
import time
from functools import partial
from itertools import chain
from math import floor
from multiprocessing import Pool
import sqlite3
import numpy as np
from crem.crem import mutate_mol
from easydock import database as eadb
from rdkit import Chem

import crossover
import database
import dynamic_fitness
# import get_atom_contribution
import molecules
import user_protected_atoms
from auxiliary import run_with_timeout, _timeout_handler
import signal
import collections

def mutate_replicas_populations(db_fname,
                                replicas_populations,
                                smi_uniq_pool_per_population,
                                n_iteration,
                                tautomerization,
                                ncpu,
                                random_object,
                                crossover_db,
                                fragment_db,
                                n_mol,
                                mutation_rate,
                                physchem_range_dict,
                                prefix,
                                return_duplicates,
                                pool,
                                batch_size=100,
                                **kwargs):
    """

    :param ncpu:
    :param smi_uniq_pool_per_population:
    :param random_object:
    :param crossover_db:
    :param fragment_db:
    :param tautomerization:
    :param replicas_populations:
    :param n_iteration:
    :param out_dbname:
    :param mutation_rate:
    :param physchem_range_dict:
    :param n_mol:
    :param kwargs:
    :return: replicas_populations, smi_uniq_pool_per_population
    """

    s = time.time()
    new_replicas_populations = []
    for n, population in enumerate(replicas_populations):
        population.mutation = []
        population.idx_to_mutate, population.idx_to_crossover = __get_idxs_in_population_to_mutate_or_to_crossover_child(
            population, population.n, random_object=random_object, mutation_rate=mutation_rate)
        new_replicas_populations.append(population)
        logging.warning(f'Iteration {n_iteration} '
                        f'Mutate idxs {population.n}: {population.idx_to_mutate} '
                        f'Crossover idxs {population.n}: {population.idx_to_crossover}')

    # mutation property - don't override population class

    if mutation_rate < 1:
        (new_replicas_population_crossover, prepared_data_to_db_list_crossover,
         smi_uniq_pool_per_population_crossover, failed_mutations) = __mutate_replicas_population(
            replicas_populations=new_replicas_populations,
            smi_uniq_pool_per_population=smi_uniq_pool_per_population,
            n_iteration=n_iteration,
            tautomerization=tautomerization,
            ncpu=ncpu, fragment_db=crossover_db,
            physchem_range_dict=physchem_range_dict,
            prefix=prefix,
            mode='crossover',
            mutation_rate=mutation_rate,
            return_duplicates=return_duplicates,
            # random_class_obj=random_class_obj,
            batch_size=batch_size,
            pool=pool,
            db_fname=db_fname,
            **kwargs)
        logging.debug(f'Failed crossover mutations: {failed_mutations}')
        if failed_mutations:
            # add failed_mutations from crossover indexes to regular mutation
            for n_population, mol_idx in failed_mutations:
                new_replicas_population_crossover[n_population].idx_to_mutate.append((n_population, mol_idx))

    else:
        new_replicas_population_crossover = new_replicas_populations
        smi_uniq_pool_per_population_crossover = smi_uniq_pool_per_population
        prepared_data_to_db_list_crossover = []

    (new_replicas_population, prepared_data_to_db_list_mutation,
     smi_uniq_pool_per_population, failed_mutations) = __mutate_replicas_population(
        replicas_populations=new_replicas_population_crossover,
        smi_uniq_pool_per_population=smi_uniq_pool_per_population_crossover,
        n_iteration=n_iteration,
        tautomerization=tautomerization,
        ncpu=ncpu, fragment_db=fragment_db,
        mode='mutation',
        mutation_rate=mutation_rate,
        physchem_range_dict=physchem_range_dict,
        prefix=prefix,
        return_duplicates=return_duplicates,
        # random_class_obj=random_class_obj,
        db_fname=db_fname,
        pool=pool,
        batch_size=batch_size,
        **kwargs)

    # if failed_mutations:
    #     for n_population, n_chromosome in failed_mutations:
    #         new_replicas_population[n_population].mutation.append((n_chromosome, None))

    logging.debug(f'Failed mutations for {[new_replicas_population[n_population].chromosomes[n_chromosome].GetProp("_Name") for n_population, n_chromosome in failed_mutations]}')

    prepared_data_to_db_list = prepared_data_to_db_list_crossover + prepared_data_to_db_list_mutation

    logging.debug(f'finish mutate new replicas_populations. Time: {time.time() - s} s. '
                  f'Iteration {n_iteration}')
    # insert new data to db


    # prepared_data_to_db_list_crossover_new, n_mol = self.db_access.check_insert_data_for_duplicates_in_db(
    #     prepared_data_to_db_list_crossover,
    #     n_mol=self.n_mol,
    #     n_iteration=n_iteration)
    # logging.debug(f'Data after crossover: {prepared_data_to_db_list_crossover_new}')

    conn = sqlite3.connect(db_fname)
    try:
        prepared_data_to_db_list_new, _, n_mol = database.check_insert_data_for_duplicates_in_db(
            conn=conn,
            data=prepared_data_to_db_list,
            n_mol=n_mol,
            n_iteration=n_iteration)

        # logging.debug(f'insert new crossover data to db: {len(prepared_data_to_db_list_crossover_new)}')
        # logging.debug(f'insert new mutation data to db: {len(prepared_data_to_db_list_new)-len(prepared_data_to_db_list_crossover_new)}')
        logging.debug(f'insert new data to db: {len(prepared_data_to_db_list_new)}')
    finally:
        conn.close()


    n_duplicated_mol = population_size - len(prepared_data_to_db_list_new)
    duplicated_mol_rate = round(n_duplicated_mol/population_size, 1)
    logging.info(f'Iteration: {n_iteration}. '
                 f'duplicated_mol_rate: {duplicated_mol_rate} ')

    cols = ['id', 'iteration', 'smi', 'parent_id', 'mw', 'rtb', 'logp', 'qed', 'tpsa', 'protected_user_canon_ids',
            'protected_fragment']
    eadb.insert_db(db_fname=db_fname, data=prepared_data_to_db_list_new, cols=cols)
    logging.debug(f'fill new_replicas_population iteration finished:{n_iteration}')

    return new_replicas_population, smi_uniq_pool_per_population, n_mol, duplicated_mol_rate

# @kill_after(50.0, sentinel=None)
def _mp_mutate_mol_with_smi_uniq_per_population(mol_tuple,
                                               smi_uniq_pool_per_population,
                                               **kwargs):
    mol_to_mutate_withHs, n_population, n_chromosome, = mol_tuple
    return mp_mutate_mol_with_smi_uniq_per_population(mol_to_mutate_withHs, n_population,
                                                         n_chromosome,
                                                      smi_uniq_pool_per_population,
                                               **kwargs)

def mp_mutate_mol_with_smi_uniq_per_population(mol_to_mutate_withHs, n_population, n_chromosome,
                                               smi_uniq_pool_per_population,
                                               **kwargs):
    """
    :param mol_to_mutate_withHs:
    :param n_population:
    :param smi_uniq_pool_per_population: globaly set through pool args
    :param kwargs:
    :return:
    """
    # logging.debug(smi_uniq_pool_per_population)
    if smi_uniq_pool_per_population:
        smi_uniq_set_per_1_population = smi_uniq_pool_per_population[n_population]
    else:
        smi_uniq_set_per_1_population = None


    kwargs.update(dict(mol_to_mutate_withHs=mol_to_mutate_withHs,
                       smi_uniq_set_per_1_population=smi_uniq_set_per_1_population))

    s = time.time()
    try:
        res = run_with_timeout(mp_mutate_mol, kwargs=kwargs, timeout=100)
    except TimeoutError:
        logging.debug(f"Mutation generation timed out! mol: {mol_to_mutate_withHs.GetProp('__smi')} "
                      f"in {round(time.time()-s, 3)}s ETA:{mol_to_mutate_withHs.GetProp('__ETA_mut')}")
        res = []
    # res = mp_mutate_mol(mol_to_mutate_withHs=mol_to_mutate_withHs,
    #                     smi_uniq_set_per_1_population=smi_uniq_set_per_1_population,
    #                     **kwargs)
    eta_time = round(time.time() -s)

    return n_population, n_chromosome, eta_time, res




def mp_mutate_mol(mol_to_mutate_withHs, n_iteration, fragment_db,
                  physchem_range_dict, prefix, db_fname,
                  return_n_mol=1,
                  batch_size=10,
                  return_duplicates=True,
                  tautomerization=False,
                  sample_func=None,
                  ncores=1,
                  smi_uniq_set_per_1_population=None,
                  max_size_by_user=None,
                  max_attempt=7,
                  timeout=70,
                  **kwargs):
    """

    :param mol_to_mutate_withHs
    :param n_iteration:
    :param return_n_mol:
    :param batch_size:
    :param return_duplicates:
    :param tautomerization: bool
    :param ncores:
    :param fragment_db:
    :param sample_func:
    :param physchem_range_dict:
    :param kwargs:
    :return:
    """
    return_res_list = []
    n_mutation_returned = 0
    timeout_flag = False
    start_time = round(time.time(), 3)

    n_attempt = 0
    for n in range(0, max_attempt):
        mol_gen = mutate_molecule(mol_to_mutate_withHs=mol_to_mutate_withHs, return_n_mol=return_n_mol,
                             batch_size=batch_size,  # max_size=max_size,
                             n_iteration=n_iteration,
                             return_duplicates=return_duplicates,
                             smi_uniq_set_per_1_population=smi_uniq_set_per_1_population,
                             tautomerization=tautomerization,
                             ncores=ncores, fragment_db=fragment_db,
                             sample_func=sample_func,
                             physchem_range_dict=physchem_range_dict,
                             prefix=prefix, timeout=timeout, start_time=start_time,
                             **kwargs)
        for res in mol_gen:
            if time.time() - start_time > timeout:
                n_mutation_returned = n_mutation_returned
                max_size_by_user = None
                timeout_flag = True
                break

            if not res[0]:
                n_mutation_returned = res[1]
                # logging.debug(f'mp_mutate: {n_mutation_returned}')
                break

            mutated_smi, data_to_insert_mol = res
            return_res_list.append((mutated_smi, data_to_insert_mol))
            if len(return_res_list) >= return_n_mol:
                logging.debug(f'mutate mol: return mol for {mol_to_mutate_withHs.GetProp("__smi")} from {n}/{n_attempt} attempt. '
                              f"in {round(time.time() - start_time, 3)} s "
                              f"ETA: {mol_to_mutate_withHs.GetProp('__ETA_mut')}"
                              )
                return return_res_list

        if timeout_flag or (n_mutation_returned < batch_size*return_n_mol): # all possible mutations were already returned
            if not max_size_by_user or kwargs['max_size'] >= max_size_by_user: # cannot increase max_size anymore
                if timeout_flag or kwargs['replace_cycles'] is True:
                # return duplicates
                    n_attempt = 2
                    for dupl_smi, _ in mol_gen:
                        # if dupl_res[0]:
                        #     mutated_smi, [] = dupl_res
                        return_res_list.append((dupl_smi, []))

                        if len(return_res_list) >= return_n_mol:
                            logging.debug(f'mutate mol: return duplicated mol for {mol_to_mutate_withHs.GetProp("__smi")} from {n}/{n_attempt} attempt '
                                          f'and all returned mols: {n_mutation_returned} '
                                          f"in {round(time.time() - start_time, 3)} s "
                                          f"ETA: {mol_to_mutate_withHs.GetProp('__ETA_mut')} "
                                          f"timeout_flag: {timeout_flag} "
                              )
                            return return_res_list
                else:
                    n_attempt = 1
                    kwargs['replace_cycles'] = True

        else:
            batch_size = max(batch_size*2, 1000)
            logging.debug(f'increase batch size: {batch_size} for mol: {mol_to_mutate_withHs.GetProp("__smi")}'
                          f'and all returned mols: {n_mutation_returned}')

        if max_size_by_user and kwargs['max_size'] < max_size_by_user:
            kwargs['max_size'] = min(kwargs['max_size'] + 2, max_size_by_user)

    return return_res_list


def mutate_molecule(mol_to_mutate_withHs, n_iteration,
               physchem_range_dict, prefix,
               batch_size=10, return_n_mol=1,  # max_size=None,
               ncores=1,
               return_duplicates=False,
               smi_uniq_set_per_1_population=None,
               tautomerization=False, fragment_db=None,
               sample_func=None, timeout=70, start_time=None,
               **kwargs):
    """

    :param mol_to_mutate_withHs:
    :param n_iteration:
    :param physchem_range_dict:
    :param prefix:
    :param batch_size:
    :param return_n_mol:
    :param return_duplicates:
    :param ncores:
    :param tautomerization:
    :param fragment_db:
    :param sample_func:
    :param kwargs:
    :return:
    """
    def check_if_dupl(smiles, smi_uniq_set, return_dupl):
        if smi_uniq_set and not return_dupl and smiles in smi_uniq_set:
            # logging.debug(f'Skip duplicated mol')
            return True
        else:
            return False

    if start_time is None:
        start_time = time.time()

    # if physchem_range_dict:
    max_mw = physchem_range_dict['max_mw_plus_range']
    max_rtb = physchem_range_dict['max_rtb_plus_range']
    max_logp = physchem_range_dict['max_logp_plus_range']
    max_tpsa = physchem_range_dict['max_tpsa_plus_range']
    # else:
    # max_mw, max_rtb, max_logp, max_tpsa = None, None, None, None

    if mol_to_mutate_withHs.HasProp('protected_user_canon_ids'):
        protected_user_ids = set(
            user_protected_atoms.get_atom_idxs_for_canon(
                mol=mol_to_mutate_withHs,
                canon_idxs=list(map(int, mol_to_mutate_withHs.GetProp('protected_user_canon_ids').split(',')))))
    else:
        protected_user_ids = set()

    n_mutation_returned = 0
    mutation_gen = __get_mutated_mols(mol_to_mutate_withHs,
                                       batch_size=batch_size,
                                       return_n_mol=return_n_mol,  # max_size=max_size,
                                       tautomerization=tautomerization,
                                       fragment_db=fragment_db,
                                       sample_func=sample_func,
                                       ncores=ncores,
                                       max_mw=max_mw, max_rtb=max_rtb,
                                       max_logp=max_logp, max_tpsa=max_tpsa,
                                       protected_user_ids=protected_user_ids,
                                       **kwargs)

    duplicate_smi_list = []
    for mutated_mol in mutation_gen:
        if time.time() - start_time > timeout: #timeout
            n_mutation_returned = 0
            break

        if isinstance(mutated_mol, tuple) and mutated_mol[0] is None: # end of mol_generator
            n_mutation_returned = mutated_mol[1]
            break

        if mutated_mol:
            smi = Chem.MolToSmiles(Chem.RemoveHs(mutated_mol), isomericSmiles=True)
            if check_if_dupl(smiles=smi, smi_uniq_set=smi_uniq_set_per_1_population, return_dupl=return_duplicates):
                duplicate_smi_list.append(smi)
                continue

            mutated_mol = prepare_mutation(mol=mutated_mol, parent_mol=mol_to_mutate_withHs,
                                           protected_user_ids=protected_user_ids,
                                           tautomerization=tautomerization)

            # try:
            #     data_to_insert_mol = run_with_timeout(database.prep_data_for_insert, kwargs={'maxIsomers':1,
            #     'max_mw':max_mw, 'max_rtb':max_rtb, 'max_logp':max_logp,
            #     'max_tpsa':max_tpsa, 'prefix':prefix, 'parent_mol': mol_to_mutate_withHs,
            #     'mol':mutated_mol, 'n':0, 'iteration':n_iteration}, timeout=5)
            # except TimeoutError:
            #     logging.debug(f"Stereoisomer generation timed out! mol: {smi}")
            #     continue

            data_to_insert_mol = database.prep_data_for_insert(
                maxIsomers=1,
                max_mw=max_mw,
                max_rtb=max_rtb,
                max_logp=max_logp,
                max_tpsa=max_tpsa,
                prefix=prefix, parent_mol=mol_to_mutate_withHs,
                mol=mutated_mol, n=0, iteration=n_iteration)

            if not data_to_insert_mol:  # not check mw in __get_mutated_mol - check it here and add tautomer also
                continue
            else:
                data_to_insert_mol = data_to_insert_mol[0]

            prepared_smi = data_to_insert_mol[2]

            if prepared_smi == mol_to_mutate_withHs.GetProp('__smi'):
                logging.warning(f"Duplicated mutation: {prepared_smi} {mol_to_mutate_withHs.GetProp('__smi')} ")
                continue

            if check_if_dupl(smiles=prepared_smi, smi_uniq_set=smi_uniq_set_per_1_population, return_dupl=return_duplicates):
                duplicate_smi_list.append(prepared_smi)
                continue

            yield prepared_smi, list(data_to_insert_mol)

    # end of not duplicated mol list
    yield None, n_mutation_returned

    # return duplicates if not enough mols
    for duplicated_smi in duplicate_smi_list:
        yield duplicated_smi, []


def accept_mutation(conn, current_replicas_populations, T_overall,
                    population_size, ev_term='mol_fitness', scoring='vina',
                    max_lifetime=20, mode='parallel', random_object=None,
                    initial_mol_smis=None, elitism=True,
                    return_duplicates=True,
                    verbose=True):
    """
    rather accept good mutations than bad using acceptance criterion

    :param conn:
    :param current_replicas_populations:
    :param T_overall:
    :param population_size:
    :param ev_term:
    :param scoring:
    :param max_lifetime:
    :param mode: survival or parallel
    :param random_object:
    :param initial_mol_smis:
    :param verbose:
    :return:
    """

    if mode == 'survival':
        # T_pi = 0.97
        # T = T_overall
        # tend to have duplicates
        for n in range(len(current_replicas_populations)):
            population = current_replicas_populations[n]
            parents_mols, children_smi_list = [], []
            for mutation_position, child_smi in population.mutation:
                parents_mols.append(population.chromosomes[mutation_position])
                if child_smi:
                    children_smi_list.append(child_smi)

            children_mols = database.get_mol_from_db(conn=conn, id_list=children_smi_list, id_term='smi')

            # median_tanimoto = molecules.calc_median_diversity(parents_mols)

            parents_and_offset_list = parents_mols + children_mols

            if not return_duplicates:
                unique_smi = list(set([m.GetProp('__smi') for m in parents_mols] + children_smi_list))
                if len(unique_smi) < len(parents_and_offset_list):
                    diff = len(parents_and_offset_list) - len(unique_smi)
                    logging.debug(f'Duplicated molecules in the population {n}: {diff} mols. Select unique only')
                    unique_smi_list, new_parents_and_offset_list  = [], []
                    for m in parents_and_offset_list:
                        smi = m.GetProp('__smi')
                        if smi not in unique_smi_list:
                            unique_smi_list.append(smi)
                            new_parents_and_offset_list.append(m)

                    if len(new_parents_and_offset_list) < population_size:
                        diff = population_size - len(new_parents_and_offset_list)
                        logging.debug(f'Not enough unique candidates. Add random duplicate mols: {diff} to population')
                        dupl_rand_mols = random_object.sample(new_parents_and_offset_list, diff)
                        new_parents_and_offset_list.extend(dupl_rand_mols)

                    parents_and_offset_list = new_parents_and_offset_list

            median_lifetime = np.median([i.GetIntProp('__lifetime') for i in parents_mols])
            logging.debug(f'median lifetime: {median_lifetime}')
            mols_with_docking_scores = np.array(
                [[m, round(m.GetDoubleProp('_docking_score'), 3)] for m in parents_and_offset_list if m.HasProp('_docking_score')])
            # parents_offset_smilist = [i.GetProp('__smi') for i in parents_offset_list]

            # offset_id_fitness_list = np.array(database.get_terms_for_smi(conn=conn, smi_list=offset_smi_list,
            #                                                              terms=['smi', 'docking_score']))
            # if median_lifetime > 5:
            #     T+= 1
            #
            # if median_tanimoto > 0.55:
            #     if median_tanimoto <= 0.65:
            #         T *= 1.25 # reheating factor
            #     else:
            #         T *= 1.5
            #         T_pi = 1.2 # heat next decay
            #
            # # Tmax < 2sigmaFitness
            # T = min(T, 2)

            # logging.debug(f'{offset_id_fitness_list} {offset_id_fitness_list[:, 1]}')
            new_chromosomes_mols = []
            best_score = None
            if elitism:
                reverse = True if scoring == 'gnina' else False
                mols_with_docking_scores = np.array(
                    sorted(mols_with_docking_scores, key=lambda x: x[1], reverse=reverse))
                best_mol_candidate, best_mol_score = mols_with_docking_scores[0]
                logging.info(
                    f'Use elitism: save best fitted candidate: {best_mol_candidate.GetProp("_Name")} {best_mol_score} '
                    f'from {max(mols_with_docking_scores[:, 1])} to {min(mols_with_docking_scores[:, 1])}')
                # breakpoint()
                new_chromosomes_mols.append(best_mol_candidate)
                mols_with_docking_scores = mols_with_docking_scores[1:]
                population_size -= 1
                best_score = best_mol_score

            if scoring == 'gnina':
                probs = dynamic_fitness.softmax_gnina(mols_with_docking_scores[:, 1], alpha=1, best_score=best_score)
            else:
                probs = dynamic_fitness.softmax_vina(mols_with_docking_scores[:, 1], alpha=1, best_score=best_score)

            logging.debug(f'survival scores:{mols_with_docking_scores[:, 1]} probs: {probs} best_score: {best_score}')
            selected_idxs = np.random.choice(range(len(mols_with_docking_scores)), size=population_size,
                                             replace=False, p=probs)
            selected_mols = mols_with_docking_scores[selected_idxs, 0]
            new_chromosomes_mols.extend(selected_mols)

            logging.debug(f'survival: selected mols: {[m.GetProp("_Name") for m in new_chromosomes_mols]} with scores: '
                          f'{sorted([round(m.GetDoubleProp("_docking_score"), 3) for m in new_chromosomes_mols])}')

            current_replicas_populations[n].chromosomes = new_chromosomes_mols
            logging.debug(f'survival mode: new population lenght: {len(new_chromosomes_mols)}')
        # T *= T_pi

    else:
        for n in range(len(current_replicas_populations)):
            population = current_replicas_populations[n]
            for mutation_position, mutation_smi in population.mutation:
                mol = population.chromosomes[mutation_position]
                mol_smi = mol.GetProp('__smi')

                if mol_smi == mutation_smi:
                    logging.debug('Mutation to the same molecule')
                    continue

                if mol.HasProp('__lifetime'):
                    lifetime = mol.GetIntProp('__lifetime')
                else:
                    logging.debug('No lifetime prop')
                    mol.SetIntProp('__lifetime', 0)
                    lifetime = 0

                # if lifetime >= max_lifetime-3:  # mol stack or initial mol stack
                if lifetime >= 10:
                    activation_func = np.exp2
                else:
                    activation_func = np.exp

                mutation_mol_fromdb = database.get_mol_from_db(conn=conn, id_list=[mutation_smi],
                                                               id_term='smi')
                if mutation_mol_fromdb:
                    mutation = mutation_mol_fromdb[0]
                else:
                    logging.debug(
                        f'Cannot read new mutation from db: {mutation_mol_fromdb} {mutation_smi}.')
                    continue

                terms = dict(database.get_terms_for_smi(conn=conn, smi_list=[mol_smi, mutation_smi],
                                                        terms=['smi', ev_term]))
                # if ev_term == 'docking_score':
                #     terms = {i.GetProp('__smi'): i.GetProp('_docking_score') for i in [mol, mutation]}
                # else:
                #     terms = {i.GetProp('__smi'): i.GetProp('_mol_fitness') for i in [mol, mutation]}

                if terms[mutation_smi] is None:
                    continue

                if ev_term == 'mol_fitness' and float(terms[mutation_smi]) < 0:
                    continue

                # logging.debug(f'Change lifetime for {mol.GetProp("_Name")} {mol_smi} from {lifetime} to {lifetime+1}')
                mol.SetIntProp('__lifetime', lifetime + 1)

                diff = -100
                if ev_term == 'mol_fitness':
                    # avoid all much lower docking scores differences start to be neglected
                    if float(terms[mol_smi]) < 0.1 and float(terms[mutation_smi]) < 0.1:
                        # mol_fitness cannot distinguish better molecule
                        # logging.debug(f'mol_fitness of both candidates (Mol {mutated_member.GetProp("_Name")} and Mutation {mutation.GetProp("_Name")}) is below 0.1.'
                        #      f' Use docking_score for ranking instead')
                        activation_func = np.exp2
                        terms = dict(database.get_terms_for_smi(conn=conn,
                                                                smi_list=[mol_smi, mutation_smi],
                                                                terms=['smi', 'docking_score']))
                        if scoring == 'gnina':
                            # TODO translate from 0 to 1
                            diff = round(
                                float(terms[mutation_smi]) - float(terms[mol_smi]),
                                1) + 0.1
                        else:
                            diff = round(
                                float(terms[mol_smi]) - float(terms[mutation_smi]),
                                1) + 0.1

                    else:  # mol_fitness can distinguish better molecule
                        diff = round(float(terms[mutation_smi]) - float(terms[mol_smi]), 3)

                if ev_term == 'docking_score':
                    if scoring == 'gnina':
                        diff = round(
                            float(terms[mutation_smi]) - float(terms[mol_smi]), 1)
                    else:
                        diff = round(
                            float(terms[mol_smi]) - float(terms[mutation_smi]), 1)
                    if diff <= -1:
                        continue

                random_value = random_object.random()

                if diff > 0 or random_value < activation_func(10 * diff):
                    if verbose:
                        logging.debug(f'Accepted mutation activation value:\n. '
                                      f'diff={diff}. from {terms[mol_smi]} to {terms[mutation_smi]} '
                                      f'from {mol.GetProp("_Name")} to {mutation.GetProp("_Name")} '
                                      f'{lifetime} '
                                      f'{activation_func} '
                                      f'random_value: {random_value} '
                                      f'activation_value: {activation_func(10 * diff)}')

                    current_replicas_populations[n].chromosomes[mutation_position] = mutation
                else:
                    if lifetime >= max_lifetime or (
                            mol.GetDoubleProp('_mol_fitness') <= 0.1 and lifetime >= max_lifetime // 2):
                        initial_smi_mol = random_object.sample(initial_mol_smis, 1)[0]
                        if initial_smi_mol != mol_smi:  # don't change restart mol if it stacked
                            initial_mol = database.get_mol_from_db(conn=conn, id_term='smi', id_list=[initial_smi_mol])[
                                0]
                            logging.debug(f"Restart molecule: {mol.GetProp('_Name')} {mol_smi} "
                                          f"Mol exceed max_lifetime value: {lifetime} "
                                          # f"term: {round(mol.GetDoubleProp('_mol_fitness'), 3)} "
                                          f"docking score: {mol.GetDoubleProp('_docking_score')} ")

                            current_replicas_populations[n].chromosomes[mutation_position] = initial_mol
                            continue

                    current_replicas_populations[n].chromosomes[mutation_position] = mol
                    # logging.debug(f'Have not accepted mutation activation value:\n. '
                    #               f'diff={diff}. from {terms[mutated_member.GetProp("_Name")]} to {terms[mutation.GetProp("_Name")]}')

    return current_replicas_populations

def _init_pool(smi_uniq_pool):
    global smi_uniq_pool_per_population
    # sample_func = sample_func_wrk
    smi_uniq_pool_per_population = smi_uniq_pool   # local copy, created once
    signal.signal(signal.SIGALRM, _timeout_handler)

# def order_by_mw(mol_list):
#     mw_list = [m.GetDoubleProp('__mw') for m in mol_list]
#     mol_list = sorted(mol_list, key=lambda x: mw_list[mol_list.index(x)], reverse=True)
#     logging.debug(f'sort mols by mw: {[m.GetDoubleProp("__mw") for m in mol_list]}')
#     return mol_list

def __mp_mutate_population(mols_to_mutate_with_population_idx,
                           tautomerization, fragment_db, sample_func,
                           n_iteration, batch_size, return_duplicates,
                           physchem_range_dict, prefix, smi_uniq_pool_per_population,
                           ncpu, db_fname, pool,
                           n_attempt=1, timeout = 70,
                           **kwargs):
    """

    :param mols_to_mutate_with_population_idx:
    :param tautomerization:
    :param fragment_db:
    :param sample_func:
    :param n_iteration:
    :param batch_size:
    :param return_duplicates:
    :param physchem_range_dict:
    :param prefix:
    :param smi_uniq_pool_per_population:
    :param ncpu:
    :return:
    """
    failed_mutations, duplicated_mols = [], []
    new_smi_pool = set()
    result = []
    data_to_insert_mol_list =[]
    # uniq_smi = []

    # ctx = get_context("spawn")  # cross-platform default
    # with ctx.Pool(
    #         processes=min(len(mols_to_mutate_with_population_idx), ncpu * 5),
    #         initializer=_init_pool,
    #         initargs=(smi_uniq_pool_per_population,)
    # ) as p:
    s = time.time()
    # with Pool(min(len(mols_to_mutate_with_population_idx), ncpu*10), initializer=_init_pool, initargs=(smi_uniq_pool_per_population,)) as pool:
    n_popul_chrom_ind_list = [(i[1], i[2]) for i in mols_to_mutate_with_population_idx] #  (n_population, n_chromosome) = index for mol
    logging.debug(f'init pool in {round(time.time()-s, 3)} s')
    for res in pool.imap_unordered(partial(_mp_mutate_mol_with_smi_uniq_per_population,
                                              n_iteration=n_iteration,
                                              return_n_mol=1,
                                              batch_size=batch_size,
                                              return_duplicates=return_duplicates,
                                              tautomerization=tautomerization,
                                              ncores=1,
                                              fragment_db=fragment_db,
                                              # sample_func=sample_func,
                                              physchem_range_dict=physchem_range_dict,
                                              prefix=prefix,
                                              smi_uniq_pool_per_population=smi_uniq_pool_per_population,
                                              max_attempt=4, db_fname=db_fname,
                                              timeout = timeout,
                                              **kwargs),
                                      mols_to_mutate_with_population_idx):
        n_population, n_chromosome, eta_time, res = res
        mols_to_mutate_with_population_idx[n_popul_chrom_ind_list.index((n_population, n_chromosome))][0].SetDoubleProp('__ETA_mut', eta_time)
        if not res:
            failed_mutations.append([n_population, n_chromosome])
        else:
            mutation_smi, data_to_insert_mol = res[0]
            if not mutation_smi:
                failed_mutations.append([n_population, n_chromosome])
                continue
            if not return_duplicates:
                if mutation_smi in new_smi_pool:
                    if n_attempt < 2:
                        duplicated_mols.append(mols_to_mutate_with_population_idx[n_popul_chrom_ind_list.index((n_population, n_chromosome))])
                        continue
                    else:
                        logging.debug(f'Allow co-occurred mutation. N_attempt: {n_attempt}')
                else:
                    new_smi_pool.add(mutation_smi)
                    smi_uniq_pool_per_population[n_population].add(mutation_smi)

            result.append((n_population, n_chromosome, mutation_smi))
            if data_to_insert_mol:
                data_to_insert_mol_list.append(tuple(data_to_insert_mol))

    if not return_duplicates and duplicated_mols and n_attempt < 2:
        logging.debug(f'Co-occurred duplicates. Rerun procedure {n_attempt}')
        res, data_to_insert_mol_new_list, failed_mutations =  __mp_mutate_population(mols_to_mutate_with_population_idx=duplicated_mols,
                                          tautomerization=tautomerization, fragment_db=fragment_db,
                                          sample_func=sample_func, n_iteration=n_iteration,
                                          batch_size=batch_size, return_duplicates=return_duplicates,
                                          physchem_range_dict=physchem_range_dict, prefix=prefix,
                                          smi_uniq_pool_per_population=smi_uniq_pool_per_population,
                                          ncpu=ncpu, n_attempt=2, db_fname=db_fname, pool=pool,
                                          timeout=25,
                                          **kwargs)
        failed_mutations.extend(failed_mutations)
        result.extend(result)
        data_to_insert_mol_list.extend(data_to_insert_mol_new_list)
            # yield res

    logging.debug('Finish mutation procedure')
    return result, data_to_insert_mol_list, failed_mutations



def __mutate_replicas_population(replicas_populations,
                                 smi_uniq_pool_per_population,
                                 n_iteration,
                                 tautomerization,
                                 ncpu, fragment_db,
                                 mutation_rate,
                                 physchem_range_dict,
                                 prefix,
                                 return_duplicates,
                                 db_fname,
                                 pool,
                                 mode='mutation',
                                 batch_size=100,
                                 **kwargs):
    """

    :param replicas_populations:
    :param smi_uniq_pool_per_population:
    :param n_iteration:
    :param tautomerization:
    :param ncpu:
    :param mode: mutation or crossover
    :param prefix:
    :param fragment_db: path to CReM fragment db
    :param kwargs:
    :return:
    """
    prepared_data_to_db_list, all_mol_idxs_to_mutate, failed_mutations = [], [], []
    sample_func = None

    start_time = time.time()

    if mode == 'mutation':
        all_mol_idxs_to_mutate = list(
            chain.from_iterable([population.idx_to_mutate for population in replicas_populations]))
    elif mode == 'crossover':
        sample_func = crossover.sample_contrib_crem
        all_mol_idxs_to_mutate = list(
            chain.from_iterable([population.idx_to_crossover for population in replicas_populations]))

    logging.debug(f'Iteration: {n_iteration}. '
                  f'Start {mode} of {len(all_mol_idxs_to_mutate)} molecules '
                  f'fragment_db: {fragment_db} '
                  f'mutation_rate: {mutation_rate} '
                  f'kwargs: {kwargs} '
                  f'idxs: {all_mol_idxs_to_mutate}')

    # need population idx to check smi duplicates per corresponding population during all generations
    mols_to_mutate_with_population_idx = np.array([
        (replicas_populations[idx_population].chromosomes[idx_chromosome], idx_population, idx_chromosome)
        for idx_population, idx_chromosome in all_mol_idxs_to_mutate])

    indx_list = range(len(mols_to_mutate_with_population_idx))
    eta_list = [mols_to_mutate_with_population_idx[indx][0].GetDoubleProp('__ETA_mut') for indx in indx_list]
    indx_list_sorted = sorted(indx_list, key=lambda x: eta_list[indx_list.index(x)], reverse=True)
    mols_to_mutate_with_population_idx = mols_to_mutate_with_population_idx[indx_list_sorted]
    logging.debug(f'sorted mols by __ETA_mut: {[mol_tuple[0].GetDoubleProp("__ETA_mut") for mol_tuple in mols_to_mutate_with_population_idx]}')

    # order_by_mw(mols_to_mutate_with_population_idx)

    result_list, new_smi_dict = [], collections.defaultdict(list)
    mut_res, data_to_insert_mol_list, failed_mutations  = __mp_mutate_population(mols_to_mutate_with_population_idx=mols_to_mutate_with_population_idx,
                                      tautomerization=tautomerization, fragment_db=fragment_db,
                                      sample_func=sample_func, n_iteration=n_iteration,
                                      batch_size=batch_size, return_duplicates=return_duplicates,
                                      physchem_range_dict=physchem_range_dict, prefix=prefix,
                                      smi_uniq_pool_per_population=smi_uniq_pool_per_population,
                                      ncpu=ncpu, db_fname=db_fname,
                                       pool=pool, timeout=70, **kwargs)


    for res in mut_res:
        if res:
            n_population, n_chromosome, mutation_smi = res
            if mutation_smi:
                replicas_populations[n_population].mutation.append((n_chromosome, mutation_smi))
                if not return_duplicates:
                    new_smi_dict[n_population].append(mutation_smi)
            # if data_to_insert_mol:  # new smi
            #     prepared_data_to_db_list.append(tuple(data_to_insert_mol))
            #     new_smi_dict[n_population].append(mutation_smi)
            #
    prepared_data_to_db_list.extend(data_to_insert_mol_list)

    # logging.debug(f'Iteration: {n_iteration} '
    #               f'Finish mutation of {len(mols_to_mutate_with_population_idx)} molecules in {round(time.time() - start_time, 1)} s ')
    # s = time.time()


    logging.debug(f'Iteration: {n_iteration} '
                  f'Finish mutation of {len(mols_to_mutate_with_population_idx)} molecules in {round(time.time() - start_time, 1)} s '
                  f'Duplicated mols: {len(list(mols_to_mutate_with_population_idx)) - len(prepared_data_to_db_list)} '
                  )

    if not return_duplicates:
        s = time.time()
        for n_population, smi_list in new_smi_dict.items():
            smi_uniq_pool_per_population[n_population].update(set(smi_list))
        logging.debug(f'Iteration: {n_iteration} '
                      f'uniq smi set update in {round(time.time()-s, 3)} s ')

    return replicas_populations, prepared_data_to_db_list, smi_uniq_pool_per_population, failed_mutations


def __get_idxs_in_population_to_mutate_or_to_crossover_child(population, n, mutation_rate, random_object):
    """

    :param population:
    :param n:
    :param random_object: Random class
    :return:
    """
    idxs = list(range(len(population.chromosomes)))
    idxs_to_mutate = random_object.sample(idxs, int(mutation_rate * len(idxs)))

    idxs_in_population_to_crossover = [(n, i) for i in idxs if i not in idxs_to_mutate]
    idxs_in_population_to_mutate = [(n, i) for i in idxs_to_mutate]

    return idxs_in_population_to_mutate, idxs_in_population_to_crossover

def prepare_mutation(mol, parent_mol, protected_user_ids, tautomerization):
    mutated_res_dict = {parent_mol: [mol]}
    if protected_user_ids:
        mutated_res_dict = user_protected_atoms.assign_protected_ids(mutated_res_dict)
        mutated_res_dict = user_protected_atoms.set_isotope_to_parent_protected_atoms(mutated_res_dict)
    if tautomerization:
        mutated_res_dict = molecules.get_major_tautomer(mutated_res_dict)
    if protected_user_ids:
        mutated_res_dict = user_protected_atoms.assign_protected_ids_from_isotope(mutated_res_dict)
    return mutated_res_dict[parent_mol][0]


def __get_mutated_mols(mol_to_mutate_withHs, fragment_db, batch_size=10,
                       return_n_mol=1,  # max_size=None,
                       ncores=1, protected_user_ids=set(),
                       tautomerization=False,
                       sample_func=None,
                       max_mw=None, max_rtb=None, max_logp=None, max_tpsa=None,
                       **kwargs):
    """

    :param mol_to_mutate_withHs:
    :param fragment_db:
    :param batch_size:
    :param return_n_mol:
    :param ncores:
    :param tautomerization:
    :param sample_func:
    :param max_mw:
    :param max_rtb:
    :param max_logp:
    :param max_tpsa:
    :param kwargs:
    :return:
    """
    rng = random.Random()
    rng.seed((os.getpid() << 16) ^ int(time.time() * 1000))

    mol_to_mutate_withHs = Chem.rdchem.Mol(mol_to_mutate_withHs)

    # if not max_size and ('max_size' not in kwargs or kwargs['max_size'] is None):
    #     # logging.debug('Set CReM max_size dynamicly based on mol_to_mutate_withHs properties')
    #     max_size = self.__get_dynamic_max_size_for_mutation(
    #         docking_score=mol_to_mutate_withHs.GetDoubleProp('_docking_score'))
    #     # logging.debug(f'Use dynamic mutation max size: {max_size}')

    # if 'max_size' in kwargs and kwargs['max_size'] is not None:
    #     max_size = kwargs['max_size']
    # if 'max_size' in kwargs:
    #     kwargs.pop('max_size')

    if 'max_inc' not in kwargs or kwargs['max_inc'] is None:
        # logging.debug('Set CReM max_inc dynamicly based on mol_to_mutate_withHs properties')
        max_inc = __get_optim_max_inc(mol_to_mutate_withHs, max_mw=max_mw)
        kwargs['max_inc'] = max_inc

    if 'min_inc' not in kwargs or kwargs['min_inc'] is None:
        # logging.debug('Set CReM min_inc dynamicly based on mol_to_mutate_withHs properties')
        min_inc = __get_optim_min_inc(mol_to_mutate_withHs)
        kwargs['min_inc'] = min_inc

    protected_ids = set()
    # mol_to_mutate_withHs = Chem.AddHs(mol_to_mutate_withHs)
    if not protected_user_ids and mol_to_mutate_withHs.HasProp('protected_user_canon_ids'):
        protected_user_ids = set(
            user_protected_atoms.get_atom_idxs_for_canon(
                mol=mol_to_mutate_withHs,
                canon_idxs=list(map(int, mol_to_mutate_withHs.GetProp('protected_user_canon_ids').split(',')))))

    protected_contrib_ids = []
    if mol_to_mutate_withHs.HasProp('_protected_contrib_canon_ids'):
        protected_contrib_canon_ids = eval(mol_to_mutate_withHs.GetProp('_protected_contrib_canon_ids'))
        protected_contrib_ids = set(user_protected_atoms.get_atom_idxs_for_canon(
            mol=mol_to_mutate_withHs, canon_idxs=protected_contrib_canon_ids))

    protected_ids.update(protected_user_ids, protected_contrib_ids)
    protected_ids_ele = [mol_to_mutate_withHs.GetAtomWithIdx(idx).GetSymbol() for idx in protected_ids]

    # remove explicit hydrogen and charges and redefine protected atom ids,
    # also redefine Hs if all Hs which were bound to a heavy atom should be protected
    heavy_atoms_idxs_with_allprotectedHs = molecules.get_heavy_atoms_with_all_protected_Hs(
        mol_to_mutate_withHs, protected_ids)

    for i in protected_ids:
        mol_to_mutate_withHs.GetAtomWithIdx(i).SetIntProp('__tmp', 1)
    for i in heavy_atoms_idxs_with_allprotectedHs:
        # assert mol_to_mutate_withHs.GetAtomWithIdx(i).
        mol_to_mutate_withHs.GetAtomWithIdx(i).SetIntProp('__tmp_protect_all_Hs', 1)

    mol_to_mutate_withHs_neutralized = Chem.AddHs(molecules.neutralize_atoms(Chem.RemoveHs(mol_to_mutate_withHs)),
                                                  addCoords=True)

    protected_ids_after_neutralization = []
    for a in mol_to_mutate_withHs_neutralized.GetAtoms():
        if a.HasProp('__tmp') and a.GetIntProp('__tmp'):
            protected_ids_after_neutralization.append(a.GetIdx())
            a.ClearProp('__tmp')
        if a.HasProp('__tmp_protect_all_Hs') and a.GetIntProp('__tmp_protect_all_Hs'):
            Hs_with_heavy_atom_idxs = list \
                (molecules.get_Hs_atoms_bound_to_heavy_atom(mol_to_mutate_withHs_neutralized,
                                                            heavy_idx=a.GetIdx()))
            protected_ids_after_neutralization.extend(Hs_with_heavy_atom_idxs)
            a.ClearProp('__tmp_protect_all_Hs')

    protected_ids_after_neutralization = set(protected_ids_after_neutralization)
    protected_ids_after_neutralization_ele = [mol_to_mutate_withHs_neutralized.GetAtomWithIdx(idx).GetSymbol() for idx
                                              in protected_ids_after_neutralization]
    try:
        assert all([i in protected_ids_ele for i in protected_ids_after_neutralization_ele])
    except AssertionError as e:
        logging.exception(f'Atom contribution error. Not corresponded protected_ids_ele before and after neutralization: '
                          f'{protected_ids_ele} and {protected_ids_after_neutralization_ele} '
                          f'for {mol_to_mutate_withHs.GetProp("__smi")} '
                          f'{e}')
        return None, 0

    # logging.debug(f'start mol: {Chem.MolToSmiles(mol_to_mutate_withHs_neutralized)} {mol_to_mutate_withHs.GetProp("__smi")} '
    #               f'{mol_to_mutate_withHs.GetProp("_Name")} {protected_ids_after_neutralization}')



    # kwargs.update({ 'mol':mol_to_mutate_withHs_neutralized,
    #                 'protected_ids':protected_ids_after_neutralization,
    #                 'return_mol':True,
    #                 'max_replacements':batch_size*return_n_mol,
    #                 'ncores':ncores,
    #                 'db_name':fragment_db,
    #                 'symmetry_fixes':False,
    #                 'sample_func':sample_func})

    # try:
    #     res = run_with_timeout(mutate_mol, kwargs=kwargs, timeout=20)
    # except TimeoutError:
    #     logging.debug(f"Crem generation timed out! mol: {mol_to_mutate_withHs.GetProp('__smi')}")
    #     return None
    #
    # res = list(res)

    res = list(mutate_mol(mol_to_mutate_withHs_neutralized,
                               protected_ids=protected_ids_after_neutralization,
                               return_mol=True,
                               max_replacements=batch_size * return_n_mol,
                               # max_size=max_size,
                               ncores=ncores,
                               db_name=fragment_db,
                               symmetry_fixes=False,
                               sample_func=sample_func,
                               # TODO check if mutation need limitation
                               # mw=(1, mw), rtb=(0, rtb), logp=(-100, logp), tpsa=(0, tpsa),
                               **kwargs
                               ))

    # logging.debug(f'finish mol: {Chem.MolToSmiles(mol_to_mutate_withHs_neutralized)}')

    # logging.debug(f'Mutate mol_to_mutate_withHs. Return mols after mutations (before filters): {len(res)}')
    # mutated_res_dict = {mol_to_mutate_withHs: []}
    rng.shuffle(res)
    for mutated_res in res:
        if mutated_res:
            mutated_mol = mutated_res[1]
            if max_mw or max_rtb or max_logp or max_tpsa:  # and all([i in physchem_range_dict.keys() for i in ['max_mw_plus_range', 'max_rtb_plus_range', 'max_logp_plus_range', 'max_tpsa_plus_range']]):
                mol_mw, mol_rtb, mol_logp, mol_tpsa = database.calc_properties_for_filter(mutated_mol)
                if ((mol_mw and mol_mw > max_mw) or (mol_rtb and mol_rtb > max_rtb)
                        or (mol_logp and mol_logp > max_logp) or (mol_tpsa and mol_tpsa > max_tpsa)):
                    continue
            yield mutated_mol

            # mutated_res_dict[mol_to_mutate_withHs].append(mutated_mol)

    yield None, len(res)

    # logging.debug(f'{mol_to_mutate_withHs_neutralized} '
    #               f'{Chem.MolToSmiles(mol_to_mutate_withHs_neutralized)} '
    #               f'{mol_to_mutate_withHs.GetProp("_Name")} '
    #               f'{mol_to_mutate_withHs.GetProp("__smi")} '
    #               f'Mutate mol_to_mutate_withHs. max_replacements: {batch_size * return_n_mol} '
    #               f'Return n_mol: {return_n_mol} '
    #               # f'max_size: {max_size} '
    #               # f'max_inc: {max_inc} '
    #               # f'min_inc: {min_inc} '
    #               f'kwargs: {kwargs} '
    #               f'protected_user_ids: {protected_user_ids} '
    #               # f'protected_ids map: '
    #               # f'{mol_to_mutate_withHs.HasProp("_mol_atom_contrib") if mol_to_mutate_withHs.HasProp("_mol_atom_contrib") else None} '
    #               f'protected_ids: {protected_ids} '
    #               f'protected_ids ele: {protected_ids_ele} '
    #               f'protected_ids_after_neutralization: {protected_ids_after_neutralization} '
    #               f'protected_ids_after_neutralization ele: {protected_ids_after_neutralization_ele} '
    #               #  f'sample_func: {sample_func}'
    #               f'Return mols after mutations: {len(res)} '
    #               f'Return mols after mutations (after filters): '
    #               f'{len(mutated_res_dict[mol_to_mutate_withHs])} '
    #               f'lifetime :{mol_to_mutate_withHs.GetProp("__lifetime")}')

    # logging.debug('start assign_protected_ids, tautomer, isotope')

    # if protected_user_ids:
    #     mutated_res_dict = user_protected_atoms.assign_protected_ids(mutated_res_dict)
    #     mutated_res_dict = user_protected_atoms.set_isotope_to_parent_protected_atoms(mutated_res_dict)
    # if tautomerization:
    #     mutated_res_dict = molecules.get_major_tautomer(mutated_res_dict)
    # if protected_user_ids:
    #     mutated_res_dict = user_protected_atoms.assign_protected_ids_from_isotope(mutated_res_dict)
    # # logging.debug('end assign_protected_ids, tautomer, isotope')
    #
    # n_res = len(res)
    # return mutated_res_dict[mol_to_mutate_withHs], n_res



def __get_dynamic_max_size_for_mutation(mol_fitness=None, docking_score=None):
    """

    :param mol_fitness:
    :param docking_score:
    :return:
    """
    if mol_fitness:
        if mol_fitness < 0.1: return 15
        if mol_fitness < 0.2: return 13
        if mol_fitness < 0.3: return 11
        if mol_fitness < 0.4: return 10
        if mol_fitness < 0.5: return 8
        if mol_fitness < 0.6: return 6
        if mol_fitness < 0.7: return 4
        if mol_fitness < 0.8: return 3
        if mol_fitness > 0.8: return 2
    if docking_score:
        if docking_score > -5: return 15
        if docking_score > -7: return 10
        if docking_score > -9: return 6
        if docking_score > -12: return 5
        if docking_score > -15: return 4
        if docking_score < -15: return 3


def __get_optim_max_inc(mol, max_mw, max_inc=2):
    diff = max_mw - mol.GetDoubleProp('__mw')
    return max(min(floor(diff / 14), max_inc),
               0)  # will get an integer in the range from 0 to some number which is not larger than input max_inc


def __get_optim_min_inc(mol):
    diff = mol.GetDoubleProp('__mw') - 300
    return min(round(-1 * floor(diff / 14)), -2)
