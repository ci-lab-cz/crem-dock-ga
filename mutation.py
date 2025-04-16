import logging
import time
from functools import partial
from itertools import chain
from math import floor
from multiprocessing import Pool

import numpy as np
from crem.crem import mutate_mol as crem_mutate_mol
from easydock import database as eadb
from rdkit import Chem

import crossover
import database
import get_atom_contribution
import molecules
import user_protected_atoms


def mutate_replicas_populations(conn, replicas_populations,
                                smi_uniq_pool_per_population,
                                n_iteration,
                                tautomerization,
                                ncpu,
                                random_object,
                                crossover_db,
                                fragment_db,
                                n_mol,
                                out_dbname,
                                mutation_rate,
                                physchem_range_dict,
                                prefix,
                                return_duplicates,
                                random_class_obj=None,
                                **kwargs):
    """

    :param conn:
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

    # TODO redo the for cycle - make nice 1 by 1 solution
    s = time.time()
    for n, population in enumerate(replicas_populations):
        population.idx_to_mutate, population.idx_to_crossover = __get_idxs_in_population_to_mutate_or_to_crossover_child(
            population, population.n, random_object=random_object, mutation_rate=mutation_rate)
    # mutation property - don't override population class

    if mutation_rate < 1:
        (new_replicas_population_crossover, prepared_data_to_db_list_crossover,
         smi_uniq_pool_per_population_crossover, failed_mutations) = __mutate_replicas_population(
            replicas_populations=replicas_populations,
            smi_uniq_pool_per_population=smi_uniq_pool_per_population,
            n_iteration=n_iteration,
            tautomerization=tautomerization,
            ncpu=ncpu, fragment_db=crossover_db,
            physchem_range_dict=physchem_range_dict,
            prefix=prefix,
            mode='crossover',
            mutation_rate=mutation_rate,
            return_duplicates=return_duplicates,
            random_class_obj=random_class_obj,
            **kwargs)
        logging.debug(f'Failed crossover mutations: {failed_mutations}')
        if failed_mutations:
            # add failed_mutations from crossover indexes to regular mutation
            for n_population, mol_idx in failed_mutations:
                new_replicas_population_crossover[n_population].idx_to_mutate.append((n_population, mol_idx))

    else:
        new_replicas_population_crossover = replicas_populations
        smi_uniq_pool_per_population_crossover = smi_uniq_pool_per_population
        prepared_data_to_db_list_crossover = []

    (new_replicas_population, prepared_data_to_db_list_mutation,
     smi_uniq_pool_per_population, _) = __mutate_replicas_population(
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
        random_class_obj=random_class_obj,
        **kwargs)

    prepared_data_to_db_list = prepared_data_to_db_list_crossover + prepared_data_to_db_list_mutation

    logging.debug(f'finish mutate new replicas_populations. Time: {time.time() - s} s. '
                  f'Iteration {n_iteration}')
    # insert new data to db

    # self.db_access.open_db()

    # TODO cols from dict? future changes are not going to disrupt code
    # prepared_data_to_db_list_crossover_new, n_mol = self.db_access.check_insert_data_for_duplicates_in_db(
    #     prepared_data_to_db_list_crossover,
    #     n_mol=self.n_mol,
    #     n_iteration=n_iteration)
    # logging.debug(f'Data after crossover: {prepared_data_to_db_list_crossover_new}')

    prepared_data_to_db_list_new, _, n_mol = database.check_insert_data_for_duplicates_in_db(
        conn=conn,
        data=prepared_data_to_db_list,
        n_mol=n_mol,
        n_iteration=n_iteration)

    # logging.debug(f'insert new crossover data to db: {len(prepared_data_to_db_list_crossover_new)}')
    # logging.debug(f'insert new mutation data to db: {len(prepared_data_to_db_list_new)-len(prepared_data_to_db_list_crossover_new)}')
    logging.debug(f'insert new data to db: {len(prepared_data_to_db_list_new)}')

    cols = ['id', 'iteration', 'smi', 'parent_id', 'mw', 'rtb', 'logp', 'qed', 'tpsa', 'protected_user_canon_ids',
            'protected_fragment']
    eadb.insert_db(out_dbname, data=prepared_data_to_db_list_new, cols=cols)
    logging.debug(f'fill new_replicas_population iteration finished:{n_iteration}')

    return replicas_populations, smi_uniq_pool_per_population, n_mol


def mp_mutate_mol_with_smi_uniq_per_population(mol_to_mutate_withHs, n_population,
                                               smi_uniq_pool_per_population, **kwargs):
    """
    :param mol_to_mutate_withHs:
    :param n_population:
    :param smi_uniq_pool_per_population:
    :param kwargs:
    :return:
    """
    smi_uniq_set_per_1_population = smi_uniq_pool_per_population[n_population]

    return mp_mutate_mol(mol_to_mutate_withHs=mol_to_mutate_withHs,
                         smi_uniq_set_per_1_population=smi_uniq_set_per_1_population,
                         **kwargs)


def mp_mutate_mol(mol_to_mutate_withHs, n_iteration, fragment_db,
                  physchem_range_dict, prefix,
                  return_n_mol=1,
                  batch_size=10,
                  return_duplicates=True,
                  tautomerization=False,
                  sample_func=None,
                  ncores=1,
                  smi_uniq_set_per_1_population=None,
                  max_size_by_user=None,
                  max_attempt=7, random_class_obj=None,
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

    for n_attempt in range(1, max_attempt):
        mol_gen = mutate_mol(mol_to_mutate_withHs, return_n_mol=return_n_mol,
                             batch_size=batch_size,  # max_size=max_size,
                             n_iteration=n_iteration,
                             return_duplicates=return_duplicates,
                             smi_uniq_set_per_1_population=smi_uniq_set_per_1_population,
                             tautomerization=tautomerization,
                             ncores=ncores, fragment_db=fragment_db,
                             sample_func=sample_func,
                             physchem_range_dict=physchem_range_dict,
                             prefix=prefix, random_class_obj=random_class_obj,
                             **kwargs)
        for res in mol_gen:
            if not res:
                break

            mutated_smi, data_to_insert_mol = res
            return_res_list.append((mutated_smi, data_to_insert_mol))

            if len(return_res_list) >= return_n_mol:
                return return_res_list

        if n_attempt == 1:
            batch_size = 1000

        if n_attempt == 2:
            batch_size = 3000
            # kwargs['max_size'] = 35
            kwargs['replace_cycles'] = True
            # kwargs['min_inc'] = None
            # kwargs['max_inc'] = None
        if n_attempt > 2:
            # kwargsreplace_cycles'] = True
            return_duplicates = True
            batch_size = 5000

        if max_size_by_user and kwargs['max_size'] < max_size_by_user:
            kwargs['max_size'] = min(kwargs['max_size'] + 2, max_size_by_user)

    return None


def mutate_mol(mol_to_mutate_withHs, n_iteration,
               physchem_range_dict, prefix,
               batch_size=10, return_n_mol=1,  # max_size=None,
               ncores=1,
               return_duplicates=False,
               smi_uniq_set_per_1_population=None,
               tautomerization=False, fragment_db=None,
               sample_func=None, random_class_obj=None,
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
    # if physchem_range_dict:
    max_mw = physchem_range_dict['max_mw_plus_range']
    max_rtb = physchem_range_dict['max_rtb_plus_range']
    max_logp = physchem_range_dict['max_logp_plus_range']
    max_tpsa = physchem_range_dict['max_tpsa_plus_range']
    # else:
    # max_mw, max_rtb, max_logp, max_tpsa = None, None, None, None

    for k, mutated_mol in enumerate(__get_mutated_mol(mol_to_mutate_withHs,
                                                      batch_size=batch_size,
                                                      return_n_mol=return_n_mol,  # max_size=max_size,
                                                      tautomerization=tautomerization,
                                                      fragment_db=fragment_db,
                                                      sample_func=sample_func,
                                                      ncores=ncores,
                                                      max_mw=max_mw, max_rtb=max_rtb,
                                                      max_logp=max_logp, max_tpsa=max_tpsa,
                                                      random_class=random_class_obj,
                                                      **kwargs)):
        if mutated_mol:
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

            mutated_smi = data_to_insert_mol[2]

            if mutated_smi == mol_to_mutate_withHs.GetProp('__smi'):
                logging.warning(f"Duplicated mutation: {mutated_smi} {mol_to_mutate_withHs.GetProp('__smi')} ")
                continue

            if smi_uniq_set_per_1_population:
                if not return_duplicates and mutated_smi in smi_uniq_set_per_1_population:
                    logging.debug(f'Skip duplicated mol')
                    continue
            logging.debug(f'mutate mol: return mol for {mol_to_mutate_withHs.GetProp("__smi")} from {k} attempt')
            yield mutated_smi, list(data_to_insert_mol)

    return None, None


def accept_mutation(conn, current_replicas_populations,
                    random_object, ev_term='mol_fitness', scoring='vina',
                    verbose=True):
    """
    rather accept good mutations than bad using acceptance criterion
    :param conn:
    :param verbose:
    :param random_object:
    :param scoring:
    :param current_replicas_populations:
    :param ev_term:
    :return:
    """
    for n in range(len(current_replicas_populations)):
        population = current_replicas_populations[n]
        for mutation_position, mutation_smi in population.mutation:
            mutated_member = population.chromosomes[mutation_position]

            if mutated_member.HasProp('_lifetime'):
                lifetime =  mutated_member.GetIntProp('_lifetime')
            else:
                logging.debug('No lifetime prop')
                mutated_member.SetIntProp('_lifetime', 0)
                lifetime = 0

            mutated_member.SetIntProp('_lifetime', lifetime+1)

            if lifetime > 5:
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

            smi_list = [mutated_member.GetProp('__smi'), mutation.GetProp('__smi')]
            if smi_list[0] == smi_list[1]: # the same molecule
                continue

            terms = dict(database.get_terms_for_smi(conn=conn, smi_list=smi_list, terms=['id', ev_term]))

            if terms[mutation.GetProp('_Name')] is None:
                continue

            if ev_term == 'mol_fitness' and float(terms[mutation.GetProp("_Name")]) < 0:
                continue

            # avoid all much lower docking scores differences start to be neglected
            diff = -100
            if ev_term == 'mol_fitness':
                if float(terms[mutated_member.GetProp("_Name")]) < 0.1 and float \
                        (terms[mutation.GetProp("_Name")]) < 0.1:
                    # mol_fitness cannot distinguish better molecule
                    # logging.debug(f'mol_fitness of both candidates (Mol {mutated_member.GetProp("_Name")} and Mutation {mutation.GetProp("_Name")}) is below 0.1.'
                    #      f' Use docking_score for ranking instead')
                    activation_func = np.exp2
                    terms = dict(database.get_terms_for_smi(conn=conn, smi_list=
                    [mutated_member.GetProp('__smi'), mutation.GetProp('__smi')],
                                                            terms=['id', 'docking_score']))
                    if scoring == 'gnina':
                        diff = round(
                            float(terms[mutation.GetProp('_Name')]) - float(terms[mutated_member.GetProp('_Name')]),
                            1) + 0.1
                    else:
                        diff = round(
                            float(terms[mutated_member.GetProp('_Name')]) - float(terms[mutation.GetProp('_Name')]),
                            1) + 0.1

                else:  # mol_fitness can distinguish better molecule
                    diff = round(float(terms[mutation.GetProp('_Name')]) - float(terms[mutated_member.GetProp('_Name')]), 3)

            if ev_term == 'docking_score':
                if scoring == 'gnina':
                    diff = round(
                        float(terms[mutation.GetProp('_Name')]) - float(terms[mutated_member.GetProp('_Name')]), 1)
                else:
                    diff = round(
                        float(terms[mutated_member.GetProp('_Name')]) - float(terms[mutation.GetProp('_Name')]), 1)
                if diff <= -1:
                    continue

            if diff > 0 or random_object.random() < activation_func(10 * diff):
                if verbose:
                    logging.debug(f'Accepted mutation activation value:\n. '
                                  f'diff={diff}. from {terms[mutated_member.GetProp("_Name")]} to {terms[mutation.GetProp("_Name")]} '
                                  f'from {mutated_member.GetProp("_Name")} to {mutation.GetProp("_Name")} '
                                  f'{lifetime} {activation_func} ')

                current_replicas_populations[n].chromosomes[mutation_position] = mutation
            # else:
            #     logging.debug(f'Have not accepted mutation activation value:\n. '
            #                   f'diff={diff}. from {terms[mutated_member.GetProp("_Name")]} to {terms[mutation.GetProp("_Name")]}')


def calculate_and_add_to_db_atom_contribution(conn, population_replicas, ncpu, config, plif_protein_fname,
                                              dock_scoring):
    """

    :param conn:
    :param population_replicas:
    :param ncpu:
    :param config:
    :param plif_protein_fname:
    :param dock_scoring: gnina or vina
    :return:
    """
    population_replicas_smiles = list \
        (set([mol.GetProp('__smi') for population in population_replicas for mol in population.chromosomes]))

    cur = conn.cursor()
    # TODO should we use atom contribution if mol_fitness is 0?
    smiles = list(chain.from_iterable(cur.execute(
        f"SELECT smi FROM mols WHERE pdb_block IS NOT NULL  AND mol_fitness > 0 AND pdbqt_contribution IS NULL AND smi IN ({','.join('?' * len(population_replicas_smiles))})",
        population_replicas_smiles)))
    logging.debug(f'Length of smiles to calculate contributions: {len(smiles)}')

    if len(smiles) == 0:
        return

    pdbqt_terms_mols_list = database.get_terms_for_smi(conn=conn,
                                                       smi_list=smiles,
                                                       terms=['id', 'pdb_block', 'mol_block', 'docking_score', 'smi'])

    logging.debug('start atom contribution calculation')
    # pool_ncpu = ncpu // ncpu_per_complex

    masked_pdbqt_with_molid_list = []  # (mol_id, atom_id, pdbqt_with_masked_atom, docking_score_initial)
    with Pool(min(len(pdbqt_terms_mols_list), ncpu*10)) as p:
        for res in p.starmap(get_atom_contribution.masking,
                             [(i[0], i[1], float(i[3])) for i in pdbqt_terms_mols_list]):
            if res:
                masked_pdbqt_with_molid_list.extend(res)

    atom_contrib_with_molid_dict = {}  # {mol_id: {atom_id: docking_score_diff}}
    ncpu_per_complex = ncpu // len(masked_pdbqt_with_molid_list) + 5  # +10
    # logging.debug(f'masking data: {len(masked_pdbqt_with_molid_list)}. {ncpu_per_complex}')
    with Pool(ncpu) as p:
        for res in p.map(partial(get_atom_contribution.masking_docking,
                                 scoring=dock_scoring, config=config,
                                 ncpu_per_complex=ncpu_per_complex),
                         masked_pdbqt_with_molid_list):
            if res:
                mol_id, atom_id, score_diff = res
                if mol_id in atom_contrib_with_molid_dict.keys():
                    atom_contrib_with_molid_dict[mol_id].update({atom_id: score_diff})
                else:
                    atom_contrib_with_molid_dict[mol_id] = {atom_id: score_diff}

    masking_res_list = []
    for mol_id, pdbqt_block, mol_block, _, smi in pdbqt_terms_mols_list:
        masking_res_list.append((mol_id, pdbqt_block, mol_block, smi, atom_contrib_with_molid_dict[mol_id]))

    mol_atom_contribution_res_list = []
    with Pool(min(len(masking_res_list), ncpu*10)) as p:
        for res in p.starmap(partial(get_atom_contribution.get_molidx_atom_contribution,
                                     plif_protein_fname=plif_protein_fname, scoring=dock_scoring),
                             masking_res_list):
            if res:
                mol_atom_contribution_res_list.append(res)

    logging.debug(f'end atom contribution calculation')

    logging.debug('start updating pdbqt contribution to db')
    database.update_pdbqt_contribution_db(conn,
                                          pdbqt_contribution_list=mol_atom_contribution_res_list)
    logging.debug('finish updating pdbqt contribution to db')


def __mutate_replicas_population(replicas_populations,
                                 smi_uniq_pool_per_population,
                                 n_iteration,
                                 tautomerization,
                                 ncpu, fragment_db,
                                 mutation_rate,
                                 physchem_range_dict,
                                 prefix,
                                 return_duplicates,
                                 mode='mutation',
                                 random_class_obj=None,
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
    # TODO redo whole function
    prepared_data_to_db_list, all_mol_idxs_to_mutate, failed_mutations = [], [], []
    batch_size = 50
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
    mols_to_mutate_with_population_idx = [
        (replicas_populations[idx_population].chromosomes[idx_chromosome], idx_population)
        for idx_population, idx_chromosome in all_mol_idxs_to_mutate]

    with Pool(min(len(mols_to_mutate_with_population_idx), ncpu*10)) as p:
        for k, res in enumerate(p.starmap(partial(mp_mutate_mol_with_smi_uniq_per_population,
                                                  n_iteration=n_iteration,
                                                  return_n_mol=1,
                                                  batch_size=batch_size,
                                                  return_duplicates=return_duplicates,
                                                  tautomerization=tautomerization,
                                                  ncores=1,
                                                  fragment_db=fragment_db,
                                                  sample_func=sample_func,
                                                  physchem_range_dict=physchem_range_dict,
                                                  prefix=prefix,
                                                  smi_uniq_pool_per_population=smi_uniq_pool_per_population,
                                                  random_class_obj=random_class_obj,
                                                  **kwargs),
                                          mols_to_mutate_with_population_idx)):
            if not res:
                failed_mutations.append(mols_to_mutate_with_population_idx[k])
            else:
                n_population, n_chromosome = all_mol_idxs_to_mutate[k]
                mutated_smi, data_to_insert_mol = res[0]
                replicas_populations[n_population].mutation.append((n_chromosome, mutated_smi))
                smi_uniq_pool_per_population[replicas_populations[n_population].n].add(mutated_smi)
                prepared_data_to_db_list.append(tuple(data_to_insert_mol))

    logging.debug(f'Iteration: {n_iteration} '
                  f'Finish mutation of {len(mols_to_mutate_with_population_idx)} molecules in { round(time.time() - start_time, 1)} s '
                  f'Duplicated mols to mutate: {len(list(mols_to_mutate_with_population_idx)) - len(prepared_data_to_db_list)} '
                  f'Failed mols to mutate: {len(failed_mutations)}'
                  )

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


def __get_mutated_mol(mol_to_mutate_withHs, fragment_db, batch_size=10,
                      return_n_mol=1,  # max_size=None,
                      ncores=1,
                      tautomerization=False,
                      sample_func=None,
                      max_mw=None, max_rtb=None, max_logp=None, max_tpsa=None,
                      random_class = None,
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

    mol_to_mutate_withHs = Chem.rdchem.Mol(mol_to_mutate_withHs)

    # TODO does mutation need neutralization? only if 3d form used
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
    if mol_to_mutate_withHs.HasProp('protected_user_canon_ids'):
        protected_user_ids = set(
            user_protected_atoms.get_atom_idxs_for_canon(
                mol=mol_to_mutate_withHs,
                canon_idxs=list(map(int, mol_to_mutate_withHs.GetProp('protected_user_canon_ids').split(',')))))
    else:
        protected_user_ids = set()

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

    assert all([i in protected_ids_ele for i in protected_ids_after_neutralization_ele])

    res = list(crem_mutate_mol(mol_to_mutate_withHs_neutralized,
                               protected_ids=protected_ids,
                               return_mol=True,
                               max_replacements=batch_size * return_n_mol,
                               # max_size=max_size,
                               ncores=ncores,
                               db_name=fragment_db,
                               symmetry_fixes=True,
                               sample_func=sample_func,
                               # TODO check if mutation need limitation
                               # mw=(1, mw), rtb=(0, rtb), logp=(-100, logp), tpsa=(0, tpsa),
                               **kwargs
                               ))

    # logging.debug(f'Mutate mol_to_mutate_withHs. Return mols after mutations (before filters): {len(res)}')
    mutated_res_dict = {mol_to_mutate_withHs: []}
    for mutated_res in res:
        if mutated_res:
            mutated_mol = mutated_res[1]
            if max_mw or max_rtb or max_logp or max_tpsa:  # and all([i in physchem_range_dict.keys() for i in ['max_mw_plus_range', 'max_rtb_plus_range', 'max_logp_plus_range', 'max_tpsa_plus_range']]):
                mol_mw, mol_rtb, mol_logp, mol_qed, mol_tpsa = database.calc_properties(mutated_mol)
                if ((mol_mw and mol_mw > max_mw) or (mol_rtb and mol_rtb > max_rtb)
                        or (mol_logp and mol_logp > max_logp) or (mol_tpsa and mol_tpsa > max_tpsa)):
                    continue
            mutated_res_dict[mol_to_mutate_withHs].append(mutated_mol)

    if random_class:
        random_class.shuffle(mutated_res_dict[mol_to_mutate_withHs])

    logging.debug(f'{mol_to_mutate_withHs_neutralized} '
                  f'{mol_to_mutate_withHs.GetProp("_Name")} '
                  f'{mol_to_mutate_withHs.GetProp("__smi")} '
                  f'Mutate mol_to_mutate_withHs. max_replacements: {batch_size * return_n_mol} '
                  f'Return n_mol: {return_n_mol} '
                  # f'max_size: {max_size} '
                  # f'max_inc: {max_inc} '
                  # f'min_inc: {min_inc} '
                  f'kwargs: {kwargs} '
                  f'protected_user_ids: {protected_user_ids} '
                  # f'protected_ids map: '
                  # f'{mol_to_mutate_withHs.HasProp("_mol_atom_contrib") if mol_to_mutate_withHs.HasProp("_mol_atom_contrib") else None} '
                  f'protected_ids: {protected_ids} '
                  f'protected_ids ele: {protected_ids_ele} '
                  f'protected_ids_after_neutralization: {protected_ids_after_neutralization} '
                  f'protected_ids_after_neutralization ele: {protected_ids_after_neutralization_ele} '
                  #  f'sample_func: {sample_func}'
                  f'Return mols after mutations: {len(res)} '
                  f'Return mols after mutations (after filters): '
                  f'{len(mutated_res_dict[mol_to_mutate_withHs])}\n')

    # logging.debug('start assign_protected_ids, tautomer, isotope')
    if protected_user_ids:
        mutated_res_dict = user_protected_atoms.assign_protected_ids(mutated_res_dict)
        mutated_res_dict = user_protected_atoms.set_isotope_to_parent_protected_atoms(mutated_res_dict)
    if tautomerization:
        mutated_res_dict = molecules.get_major_tautomer(mutated_res_dict)
    if protected_user_ids:
        mutated_res_dict = user_protected_atoms.assign_protected_ids_from_isotope(mutated_res_dict)
    # logging.debug('end assign_protected_ids, tautomer, isotope')

    for mutated_mol in mutated_res_dict[mol_to_mutate_withHs]:
        yield mutated_mol

    return None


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
