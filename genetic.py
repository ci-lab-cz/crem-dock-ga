import argparse
# import copy
import logging
import math
import os
import random as rand
import sqlite3
import sys
import tempfile
import time
from functools import partial
from itertools import chain
from math import floor
from multiprocessing import Pool
from operator import attrgetter

import numpy as np
from crem.crem import mutate_mol as crem_mutate_mol
from easydock import database as eadb
from easydock.run_dock import get_supplied_args, docking
from easydock.gnina_dock import __parse_config as easydock_parse_config
from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem import DataStructs

import arg_types
import database
import get_atom_contribution
import molecules
import user_protected_atoms
from arg_types import cpu_type, filepath_type
import crossover

# from scipy.optimize import curve_fit


class DB_access:
    def __init__(self, prefix, out_dbname):
        """

        :param prefix:
        :param out_dbname:
        """
        self.prefix = prefix
        self.out_dbname = out_dbname
        self.conn = None

    def open_db(self):
        self.conn = sqlite3.connect(self.out_dbname)

    def close_db(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def restore_populations_fromdb(self):
        """

        :return:
        """
        logging.debug(f'Start restoring replicas_populations from db')
        cur = self.conn.cursor()
        res = list(cur.execute("SELECT * FROM zgenetic_iteration"))
        current_replicas_populations = []
        smi_uniq_pool_per_population = {}

        for n_population, smi_ids in res:
            smi_ids = smi_ids.split(',')
            mols = self.get_mol_from_smidb(id_list=smi_ids, id_term='smi')
            # to proceed with duplicates
            mols_smi_dict = {mol.GetProp('__smi'): mol for mol in mols}
            chromosomes = [mols_smi_dict[smi] for smi in smi_ids if smi in
                           mols_smi_dict.keys()]
            population = Population(chromosomes, n=n_population)
            current_replicas_populations.append(population)

            smi_uniq_pool_per_population[n_population] = set(mols_smi_dict.keys())

        # self.genetic_algorithm.replicas_populations = replicas_populations
        logging.debug(
            f'Restored replicas_populations. Number of replicas populations: {len(current_replicas_populations)}')
        logging.debug(
            f'Restored replicas_populations. Population size: {[len(i.chromosomes) for i in current_replicas_populations]}')

        cur = self.conn.cursor()
        n_mol = len(list(cur.execute("SELECT id FROM mols WHERE parent_id IS NOT NULL")))

        cur.close()
        return current_replicas_populations, smi_uniq_pool_per_population, n_mol

    def insert_random_starting_structures_to_db(self, fname):
        """

        :param fname:
        :return:
        """

        database.insert_starting_structures_to_db(fname, self.out_dbname, self.prefix)

        # set rmsd as 0 for fitness function
        cur = self.conn.cursor()
        cur.execute(f"""UPDATE mols
                                 SET 
                                     rmsd = 0
                                 WHERE
                                     iteration = 0
                              """)
        cur.close()
        self.conn.commit()

    def log_last_iteration_to_db(self, current_replicas_populations):
        cur = self.conn.cursor()
        for n, population in enumerate(current_replicas_populations):
            smi_list = ','.join([m.GetProp('__smi') for m in population.chromosomes])
            cur.execute(
                f"""INSERT OR REPLACE INTO zgenetic_iteration (population_id, population_set) VAlUES({population.n},'{smi_list}')""")
        self.conn.commit()
        cur.close()

    # Log info
    def log_population_info_to_db(self, current_replicas_populations, n_iteration):
        cur = self.conn.cursor()
        for n, population in enumerate(current_replicas_populations):
            id_join_list = ','.join([m.GetProp('_Name') for m in population.chromosomes])
            smi_list = [m.GetProp('__smi') for m in population.chromosomes]
            smi_join_list = ','.join(smi_list)
            n_uniq_smi = len(set(smi_list))
            cur.execute(
                f"""INSERT OR REPLACE INTO zgenetic_log (iteration, population_id, population_set, population_smiset, population_n_uniqsmi, fitness)
                                VAlUES({n_iteration},
                            {population.n}, '{id_join_list}', '{smi_join_list}', '{n_uniq_smi}', {population.fitness})""")
        self.conn.commit()
        cur.close()

    def get_mol_from_db(self, id_list, id_term='smi', add_sql=None):
        cur = self.conn.cursor()
        sql = f'SELECT id, smi, protected_user_canon_ids, mw, mol_fitness, docking_score, atom_contribution_map FROM mols WHERE {id_term} IN ({",".join("?" * len(id_list))})'
        if isinstance(add_sql, str) and add_sql:
            sql += add_sql
        mols = []
        for items in cur.execute(sql, id_list):
            m = Chem.MolFromSmiles(items[1])
            if not m:
                sys.stderr.write(f'Warning. Molecule {id_list} cannot be converted to mol object.')
                sys.stderr.flush()
                continue
            m.SetProp('_Name', items[0])
            m.SetProp('__smi', items[1])
            m.SetDoubleProp('__mw', float(items[3]))
            if items[4] is not None:
                m.SetDoubleProp('_mol_fitness', float(items[4]))
            if items[5] is not None:
                m.SetDoubleProp('_docking_score', float(items[5]))
            if items[2] is not None:
                m.SetProp('protected_user_canon_ids', items[2])
            if items[6] is not None:
                m.SetProp('_atom_contribution', items[6])
            m = Chem.AddHs(m)
            mols.append(m)
        cur.close()
        return mols

    def get_terms_for_smi(self, smi_list, terms, add_arg=None):
        """
        get fitness terms from db
        :param smi_list:
        :param terms:
        :param add_arg: str. Example: limit 1
        :return: [(gene1_term1, gene1_term2..), (geneN_terms)]
        """
        cur = self.conn.cursor()
        terms_list = list(cur.execute(
            f"SELECT {', '.join(terms)} FROM mols WHERE smi IN ({','.join('?' * len(smi_list))}) {add_arg if add_arg is not None else ''}",
            smi_list))
        cur.close()
        return terms_list

    def check_insert_data_for_duplicates_in_db(self, data, n_mol, n_iteration):
        """

        :param data:
        :param n_mol:
        :param n_iteration:
        :return: list of data without duplicates, new n_mol
        """
        if self.conn is None:
            self.open_db()
        new_smi_list = [i[2] for i in data]
        # data_in_db = self.get_terms_for_smi(new_smi_list, terms=['id', 'smi'])
        data_in_db = self.get_terms_for_smi(new_smi_list, terms=['smi'])
        smi_list_in_db = [i[0] for i in data_in_db]
        uniq_data_list = []
        for data_mol in data:
            if data_mol[2] in smi_list_in_db:
                continue
            data_mol = list(data_mol)
            n_mol += 1
            mol_id = f"{str(n_iteration).zfill(3)}-{str(n_mol).zfill(6)}-00"  # stereoid
            data_mol[0] = mol_id
            uniq_data_list.append(tuple(data_mol))

        return uniq_data_list, n_mol


class DynamicFitness:
    def __init__(self, fitness_chromosome_function, fitness_population_function,
                 max_rmsd, plif_list, plif_cutoff, dock_program, maximise_fitness, db_access):
        """

        :type dock_program: vina or gnina
        :param fitness_chromosome_function: func
        :param fitness_population_function: func
        :param max_rmsd: float
        :param plif_list: list with str
        :param plif_cutoff: float
        :param maximise_fitness: bool
        :param db_access: DB_access class
        """

        # self.genetic_algorithm = genetic_algorithm
        self.db_access = db_access

        self.fitness_population_function = fitness_population_function
        self.fitness_chromosome_function = fitness_chromosome_function

        self.dynamic_sigmoid_param_dict = {'midpoint': {}, 'curve_rate': {}}

        self.maximise_fitness = maximise_fitness

        self.terms_minimize = ['mw', 'logp', 'rtb']
        self.terms_maximize = ['plif_sim']

        if dock_program == 'gnina':
            self.terms_maximize.append('docking_score')
        else:
            self.terms_minimize.append('docking_score')


        self.terms = ['docking_score']
        if plif_list:
            self.terms.append('plif_sim')
        if max_rmsd:
            self.terms.append('rmsd')

        self.max_rmsd = max_rmsd
        self.plif_cutoff = plif_cutoff
        self.plif_list = plif_list

        logging.info(f'Fitness terms: {self.terms}')

    def get_dynamic_sigmoid_param_dict(self):
        dynamic_sigmoid_param_dict = {'midpoint': {}, 'curve_rate': {}}
        min_values, max_values = database.get_min_max_terms(self.db_access.conn, self.terms)
        res_dict_min = {term: value for term, value in zip(self.terms, min_values)}
        res_dict_max = {term: value for term, value in zip(self.terms, max_values)}

        for term in self.terms:
            if term == 'docking_score':
                if 'docking_score' in self.terms_maximize: # gnina
                    midpoint = round(res_dict_max[term], 2) - 0.5
                else: # vina and others
                    midpoint = round(res_dict_min[term], 2) + 1

            elif term == 'plif_sim':
                midpoint = np.mean([self.plif_cutoff, res_dict_max[term]])
            elif term == 'rmsd':
                midpoint = self.max_rmsd + 0.1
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
            if term in self.terms_minimize:
                dynamic_sigmoid_param_dict['curve_rate'][term] = -5
            if term in self.terms_maximize:
                dynamic_sigmoid_param_dict['curve_rate'][term] = 5
            if term == 'rmsd':
                # dynamic_sigmoid_param_dict['curve_rate'][term] = -10000
                dynamic_sigmoid_param_dict['curve_rate'][term] = -10

        return dynamic_sigmoid_param_dict

    @staticmethod
    def _return_fitness_gene_function_with_molids(terms, fitness_function,
                                                  dynamic_sigmoid_param_dict, cutoff):
        mol_name = terms[0]
        fitness = fitness_function(terms=terms[1], cutoff=cutoff, dynamic_sigmoid_param_dict=dynamic_sigmoid_param_dict)
        return mol_name, fitness

    def update_gene_fitness(self, ncpu, molids=None):
        # TODO split function
        cur = self.db_access.conn.cursor()
        # update fitness only for new docked mols
        if not molids:
            iteration = list(cur.execute("SELECT max(iteration) FROM mols"))[0][0]
            molids = database.get_docked_mol_ids(self.db_access.conn, iteration)


        # update max-min values of terms after mutation and docking
        dynamic_sigmoid_param_dict_tmp = self.get_dynamic_sigmoid_param_dict()
        # check if dynamic_dict changed if so update db
        # mols_terms = {}
        update_all_fitnesses = False
        if self.dynamic_sigmoid_param_dict != dynamic_sigmoid_param_dict_tmp:
            logging.info(
                f'Update dynamic fitness function: from {self.dynamic_sigmoid_param_dict} to {dynamic_sigmoid_param_dict_tmp}')
            all_smiles = list(chain.from_iterable(cur.execute(
                f"SELECT smi FROM mols WHERE (mol_fitness > 0 OR mol_fitness IS NULL) AND mol_block IS NOT NULL")))
            mols_terms = {i[0]: {k: j for k, j in zip(self.terms, i[1:])} for i in
                             self.db_access.get_terms_for_smi(all_smiles, terms=['id'] + self.terms)}

            self.dynamic_sigmoid_param_dict = dynamic_sigmoid_param_dict_tmp
            update_all_fitnesses = True
        else:
            smi_list = list(chain.from_iterable(cur.execute(
                f"SELECT smi FROM mols WHERE id IN ({','.join('?' * len(molids))}) AND mol_block IS NOT NULL", molids)))
            mols_terms = {i[0]: {k: j for k, j in zip(self.terms, i[1:])} for i in
                          self.db_access.get_terms_for_smi(smi_list, terms=['id'] + self.terms)}


        self.db_access.close_db()
        gene_fitness_list = []

        p = Pool(ncpu)
        for mol_id, gene_fitness in p.map(partial(self._return_fitness_gene_function_with_molids,
                                                  fitness_function=self.fitness_chromosome_function,
                                                  dynamic_sigmoid_param_dict=self.dynamic_sigmoid_param_dict,
                                                  cutoff={'plif_sim': self.plif_cutoff, 'rmsd': self.max_rmsd}),
                                          mols_terms.items()):
            gene_fitness_list.append((mol_id, gene_fitness))

        p.close()
        p.join()

        self.db_access.open_db()
        database.update_mol_fitness_db(conn=self.db_access.conn, fitness_list=gene_fitness_list)

        return update_all_fitnesses


class Mutation:
    def __init__(self, mutation_probability,
                 db_fragment, db_access,
                 physchem_range_dict,
                 return_duplicates=True):
        """
        Mutation class

        :param mutation_probability:
        :param db_fragment:
        :param db_access:
        :param physchem_range_dict:
        :param return_duplicates:
        """
        # self.genetic_algorithm = genetic_algorithm
        self.db_access = db_access

        self.db_fragment = db_fragment
        self.mutation_probability = mutation_probability

        self.return_duplicates = return_duplicates

        self.n_mol = 0

        self.physchem_range_dict = physchem_range_dict

        self.prep_data_to_insert_from_mutation = partial(database.prep_data_for_insert,
                                                         maxIsomers=1,
                                                         max_mw=physchem_range_dict['max_mw_plus_range'],
                                                         max_rtb=physchem_range_dict['max_rtb_plus_range'],
                                                         max_logp=physchem_range_dict['max_logp_plus_range'],
                                                         max_tpsa=physchem_range_dict['max_tpsa_plus_range'],
                                                         prefix=db_access.prefix)

    def mutate_replicas_populations(self, replicas_populations,
                                    smi_uniq_pool_per_population,
                                    n_iteration,
                                    tautomerization,
                                    ncpu,
                                    **kwargs):
        """

        :param ncpu:
        :param smi_uniq_pool_per_population:
        :param tautomerization:
        :param replicas_populations:
        :param n_iteration:
        :param kwargs:
        :return: replicas_populations, smi_uniq_pool_per_population
        """
        # TODO redo the for cycle - make nice 1 by 1 solution
        s = time.time()
        for n, population in enumerate(replicas_populations):
            population.idx_to_mutate = []
            population.idx_to_mutate = self.__get_idxs_in_population_to_mutate_child(population, population.n)

        new_replicas_population, prepared_data_to_db_list, smi_uniq_pool_per_population = self.__mutate_replicas_population(
            replicas_populations=replicas_populations,
            smi_uniq_pool_per_population=smi_uniq_pool_per_population,
            n_iteration=n_iteration,
            tautomerization=tautomerization,
            ncpu=ncpu,
            **kwargs)

        # replicas_populations, prepared_data_to_db_list = self.__mutate_population(new_replicas_population, **kwargs)

        logging.debug(f'finish mutate new replicas_populations. Time: {time.time() - s} s. '
                      f'Iteration {n_iteration}')
        # insert new data to db
        logging.debug(f'insert new data to db: {len(prepared_data_to_db_list)}')

        self.db_access.open_db()

        # TODO cols from dict? future changes are not going to disrupt codes

        prepared_data_to_db_list, self.n_mol = self.db_access.check_insert_data_for_duplicates_in_db(
            prepared_data_to_db_list,
            n_mol=self.n_mol,
            n_iteration=n_iteration)

        cols = ['id', 'iteration', 'smi', 'parent_id', 'mw', 'rtb', 'logp', 'qed', 'tpsa', 'protected_user_canon_ids',
                'protected_fragment']
        eadb.insert_db(self.db_access.out_dbname, data=prepared_data_to_db_list, cols=cols)

        logging.debug(f'fill new_replicas_population iteration finished:{n_iteration}')

        logging.debug(f'docking step iteration started:{n_iteration}')

        return replicas_populations, smi_uniq_pool_per_population

    def mp_mutate_mol(self, mol_to_mutate, n_iteration, return_n_mol=1,
                      batch_size=10, max_size=None,
                      return_duplicates=True,
                      tautomerization=False,
                      ncores=1, **kwargs):
        """

        :param mol_to_mutate:
        :param n_iteration:
        :param return_n_mol:
        :param batch_size:
        :param max_size:
        :param return_duplicates:
        :param tautomerization:
        :param ncores:
        :param kwargs:
        :return:
        """
        res = {}
        mol_gen = self.mutate_mol(mol_to_mutate, return_n_mol=return_n_mol,
                                  batch_size=batch_size, max_size=max_size,
                                  return_duplicates=return_duplicates,
                                  n_iteration=n_iteration,
                                  tautomerization=tautomerization,
                                  ncores=ncores, **kwargs)
        for k in range(return_n_mol * batch_size):
            mutated_mol, data_to_insert_mol = next(mol_gen, (None, None))
            if not mutated_mol:
                break
            res[mutated_mol] = data_to_insert_mol
        return res

    def mutate_mol(self, mol_to_mutate, n_iteration,
                   batch_size=10, return_n_mol=1, max_size=None,
                   return_duplicates=False, ncores=1,
                   tautomerization=False,
                   **kwargs):
        """

        :param tautomerization:
        :param n_iteration:
        :param mol_to_mutate:
        :param batch_size:
        :param return_n_mol:
        :param max_size:
        :param return_duplicates:
        :param ncores:
        :param kwargs:
        :return:
        """
        for mutated_mol in self.__get_mutated_mol(mol_to_mutate, batch_size=batch_size,
                                                  return_n_mol=return_n_mol, max_size=max_size,
                                                  return_duplicates=return_duplicates,
                                                  tautomerization=tautomerization,
                                                  ncores=ncores, **kwargs):
            if mutated_mol:
                data_to_insert_mol = self.prep_data_to_insert_from_mutation(
                    parent_mol=mol_to_mutate,
                    mol=mutated_mol,
                    n=0,
                    iteration=n_iteration)
                if not data_to_insert_mol:
                    continue
                else:
                    data_to_insert_mol = data_to_insert_mol[0]

                mutated_smi, mutated_mw = data_to_insert_mol[2], data_to_insert_mol[4]
                mutated_mol.SetProp('__smi', mutated_smi)
                if mutated_smi == mol_to_mutate.GetProp('__smi'):
                    logging.warning(f"Duplicated mutation: {mutated_smi} {mol_to_mutate.GetProp('__smi')} "
                                    f" {mutated_mol} and {mol_to_mutate} "
                                    f" {Chem.MolToSmiles(mutated_mol)} and {Chem.MolToSmiles(mol_to_mutate)}")
                    continue

                if data_to_insert_mol[9]:
                    mutated_mol.SetProp('protected_user_canon_ids', data_to_insert_mol[9])
                mutated_mol.SetDoubleProp('__mw', mutated_mw)
                yield mutated_mol, list(data_to_insert_mol)
        return None, None

    def accept_mutation(self, current_replicas_populations,
                        random_object, ev_term='mol_fitness', verbose=True):
        """
        rather accept good mutations than bad using acceptance criterion
        :param verbose:
        :param random_object:
        :param current_replicas_populations:
        :param ev_term:
        :return:
        """
        for n in range(len(current_replicas_populations)):
            population = current_replicas_populations[n]
            for mutation_position, mutation_original in population.mutation:
                mutated_member = population.chromosomes[mutation_position]

                result = self.db_access.get_mol_from_db(id_list=[mutation_original.GetProp('__smi')], id_term='smi')
                if result:
                    mutation = result[0]
                else:
                    logging.debug(
                        f'Wrong mutation: {result}. {mutation_original}.'
                        f' {mutation_original.GetProp("_Name")}, {mutation_original.GetProp("__smi")}')
                    continue

                terms = dict(self.db_access.get_terms_for_smi(
                    [mutated_member.GetProp('__smi'), mutation.GetProp('__smi')],
                    terms=['id', ev_term]))
                if terms[mutation.GetProp('_Name')] is None:
                    continue

                if ev_term == 'mol_fitness' and float(terms[mutation.GetProp("_Name")]) < 0:
                    continue

                diff = round(float(terms[mutation.GetProp('_Name')]) - float(terms[mutated_member.GetProp('_Name')]), 3)
                if diff > 0 or random_object.random() < np.exp(10 * diff):
                    if verbose:
                        logging.debug(f'Accepted mutation activation value:\n. '
                                      f'diff={diff}. from {terms[mutated_member.GetProp("_Name")]} to {terms[mutation.GetProp("_Name")]} '
                                      f'from {mutated_member.GetProp("_Name")} to {mutation.GetProp("_Name")} '
                                      f' {mutated_member} and {mutation_original}')
                    # mutation.SetDoubleProp('_mol_fitness, float(self.__get_terms_for_smi(smi_list=[mutation.GetProp('__smi')],
                    #                                                       terms=['mol_fitness'])[0][0]))
                    # mutation.SetDoubleProp('_docking_score', float(self.__get_terms_for_smi(smi_list=[mutation.GetProp('__smi')],
                    #                                                       terms=['docking_score'])[0][0]))
                    current_replicas_populations[n].chromosomes[mutation_position] = mutation
                else:
                    logging.debug(f'Have not accepted mutation activation value:\n. '
                                  f'diff={diff}. from {terms[mutated_member.GetProp("_Name")]} to {terms[mutation.GetProp("_Name")]}')


    def calculate_atom_contribution(self, population_replicas, ncpu, config):
        """

        :param population_replicas:
        :param ncpu:
        :param config:
        :return:
        """
        population_replicas_smiles = list(set([mol.GetProp('__smi') for population in population_replicas for mol in population.chromosomes]))

        cur = self.db_access.conn.cursor()
        # TODO should we use atom contribution if mol_fitness is 0?
        smiles = list(chain.from_iterable(cur.execute(
            f"SELECT smi FROM mols WHERE pdb_block IS NOT NULL  AND mol_fitness > 0  AND pdbqt_contribution IS NULL  AND smi IN ({','.join('?' * len(population_replicas_smiles))})",
            population_replicas_smiles)))

        pdbqt_terms_list = self.db_access.get_terms_for_smi(smiles,
                                                      terms=['id', 'pdb_block', 'smi', 'docking_score'])

        self.db_access.close_db()
        p = Pool(ncpu)

        pdbqt_contribution_list = []
        for res in p.map(partial(get_atom_contribution.mp_masking, config=config), pdbqt_terms_list):
            pdbqt_contribution_list.append(res)

        p.close()
        p.join()

        self.db_access.open_db()
        logging.debug('start updating pdbqt contribution to db')
        database.update_pdbqt_contribution_db(self.db_access.conn, pdbqt_contribution_list)
        logging.debug('finish updating pdbqt contribution to db')




    def __mutate_replicas_population(self, replicas_populations,
                                     smi_uniq_pool_per_population,
                                     n_iteration,
                                     tautomerization,
                                     ncpu, **kwargs):
        """

        :param replicas_populations:
        :param smi_uniq_pool_per_population:
        :param n_iteration:
        :param tautomerization:
        :param ncpu:
        :param kwargs:
        :return:
        """
        # TODO redo whole function
        prepared_data_to_db_list = []
        all_idxs_to_mutate = list(chain.from_iterable([chromosome.idx_to_mutate for chromosome in replicas_populations]))
        logging.debug(f'Iteration: {n_iteration}. '
                      f'Start mutation of {len(all_idxs_to_mutate)} chromosomes .'
                      f'idxs: {all_idxs_to_mutate}')
        # max_size = kwargs['max_size']
        n = 0
        batch_size = 50
        return_duplicates = self.return_duplicates

        # stashed commit prepare_data_to_insert separately
        mols_to_mutate = {
            idx_population_gene: replicas_populations[idx_population_gene[0]].chromosomes[idx_population_gene[1]] for
            idx_population_gene in
            all_idxs_to_mutate}

        not_uniq_mutations = all_idxs_to_mutate.copy()

        kwargs_failed = kwargs.copy()
        mol_duplicates = 0

        p = Pool(ncpu)
        while not_uniq_mutations:
            if n > 4:
                break
            for k, (res) in enumerate(p.map(partial(self.mp_mutate_mol,
                                                    n_iteration=n_iteration,
                                                    return_n_mol=1,
                                                    batch_size=batch_size,
                                                    return_duplicates=return_duplicates,
                                                    tautomerization=tautomerization,
                                                    ncores=1,
                                                    **kwargs_failed),
                                            [mols_to_mutate[i] for i in not_uniq_mutations])):

                for mutated_mol, data_to_insert_mol in res.items():
                    n_population, n_chromosome = all_idxs_to_mutate[k]
                    mutated_smi = data_to_insert_mol[2]
                    # name will be assigned later from db or new
                    mutated_mol.SetProp('_Name', '')

                    uniq_in_population_smi = True if (self.return_duplicates or
                                                      mutated_smi not in smi_uniq_pool_per_population[
                                                          replicas_populations[n_population].n]) else False
                    # uniq_smi =
                    if not self.return_duplicates and not uniq_in_population_smi:
                        continue
                    if uniq_in_population_smi:
                        smi_uniq_pool_per_population[replicas_populations[n_population].n].add(mutated_smi)
                        # self.n_mol += 1
                        # mol_id = str(self.n_iteration).zfill(3) + '-' + str(self.n_mol).zfill(
                        #     6) + '-' + '00'  # stereoid
                        # data_to_insert_mol[0] = mol_id
                        mutated_mol.SetProp('_Name', '')
                        prepared_data_to_db_list.append(tuple(data_to_insert_mol))
                    else:
                        mutated_mol.SetProp('_Name', '')
                        mol_duplicates += 1

                    replicas_populations[n_population].mutation.append((n_chromosome, mutated_mol))
                    # logging.debug(f'{n_population} chr: {replicas_populations[n_population].mutation}')
                    not_uniq_mutations.remove(all_idxs_to_mutate[k])
                    break

            n += 1
            all_idxs_to_mutate = not_uniq_mutations.copy()

            batch_size = 2000

            if n == 2:
                batch_size = 5000
                # kwargs_failed['max_size'] = 35
                kwargs_failed['replace_cycles'] = True
                # kwargs_failed['min_inc'] = None
                # kwargs_failed['max_inc'] = None
            if n > 2:
                kwargs_failed = kwargs
                return_duplicates = True
                batch_size = 50

        p.close()
        p.join()

        logging.debug(f'Iteration: {n_iteration}. '
                      f'Finish mutation of {len(mols_to_mutate)} chromosomes. '
                      f'Failed chromosomes to mutate: {len(not_uniq_mutations)}. '
                      f'Duplicates chromosomes: {mol_duplicates}. '
                      f'Attempts completed: {n}. ')

        # prepared_data_to_db_list = self.__check_data_for_duplicates(prepared_data_to_db_list)

        return replicas_populations, prepared_data_to_db_list, smi_uniq_pool_per_population

    def __get_idxs_in_population_to_mutate_child(self, population, n):
        """

        :param population:
        :param n:
        :return:
        """
        idxs = list(range(len(population.chromosomes)))
        idxs_in_population_to_mutate = [(n, i) for i in idxs if round(rand.random(), 3) < self.mutation_probability]
        return idxs_in_population_to_mutate

    def __get_mutated_mol(self, mol_to_mutate, batch_size=10, return_n_mol=1, max_size=None,
                          return_duplicates=False, population_id=None, ncores=1,
                          smi_uniq_pool_per_population=None,
                          tautomerization=False,
                          **kwargs):
        """
        mutate mol
        :param mol_to_mutate:
        :param max_attempt:
        :param batch_size: int
        :param kwargs: CReM kwargs
        :return:
        """
        # logging.debug(Chem.MolToSmiles(mol_to_mutate))

        protected_ids = set()

        mol_to_mutate = Chem.AddHs(mol_to_mutate)
        if mol_to_mutate.HasProp('protected_user_canon_ids'):
            _protected_user_ids = set(
                user_protected_atoms.get_atom_idxs_for_canon(
                    mol=mol_to_mutate,
                    canon_idxs=list(map(int, mol_to_mutate.GetProp('protected_user_canon_ids').split(',')))))
        else:
            _protected_user_ids = set()

        # TODO does mutation need neutralization? only if 3d form used
        if not max_size and ('max_size' not in kwargs or kwargs['max_size'] is None):
            # logging.debug('Set CReM max_size dynamicly based on mol properties')
            max_size = self.__get_dynamic_max_size_for_mutation(
                docking_score=mol_to_mutate.GetDoubleProp('_docking_score'))
            logging.debug(f'Use dynamic mutation max size: {max_size}')
        elif 'max_size' in kwargs and kwargs['max_size'] is not None:
            max_size = kwargs['max_size']

        if 'max_size' in kwargs:
            kwargs.pop('max_size')

        if 'max_inc' not in kwargs or kwargs['max_inc'] is None:
            logging.debug('Set CReM max_inc dynamicly based on mol properties')
            max_inc = self.__get_optim_max_inc(mol_to_mutate, max_mw=self.physchem_range_dict['max_mw_plus_range'])
        else:
            max_inc = kwargs['max_inc']

        if 'max_inc' in kwargs:
            kwargs.pop('max_inc')

        if 'min_inc' not in kwargs or kwargs['min_inc'] is None:
            logging.debug('Set CReM min_inc dynamicly based on mol properties')
            min_inc = self.__get_optim_min_inc(mol_to_mutate)
        else:
            min_inc = kwargs['min_inc']

        if 'min_inc' in kwargs:
            kwargs.pop('min_inc')

        # atom contribution from get_atom_contribution module
        atom_contribution_list = []
        to_protect_heavy_ids, to_protect_Hs_ids = [], []
        if mol_to_mutate.HasProp('_atom_contribution'):
            atom_contributions_prop = mol_to_mutate.GetProp('_atom_contribution')
            if atom_contributions_prop:
                atom_contribution_list = eval(mol_to_mutate.GetProp('_atom_contribution'))
                for (atom_id, canon_idx, atom_name, value) in atom_contribution_list:
                    atom_id, canon_idx,  value = int(atom_id), int(canon_idx), float(value)
                    try:
                        assert atom_id == user_protected_atoms.get_atom_idxs_for_canon(mol_to_mutate, [canon_idx])[0]
                    except Exception as e:
                        logging.exception(
                            f' {e} Atom contribution id:{atom_id} does not equal to saved canon id:{user_protected_atoms.get_atom_idxs_for_canon(mol_to_mutate, [canon_idx])[0]}')
                        exit()

                    if atom_name == 'H' and value >= 0.01:
                        to_protect_Hs_ids.append(atom_id)
                    if atom_name != 'H' and value >= 0.3:
                        to_protect_heavy_ids.append(atom_id)


        protected_ids.update(_protected_user_ids, to_protect_heavy_ids, to_protect_Hs_ids)

        # remove explicit hydrogen and charges and redefine protected atom ids
        # for i in _protected_user_ids:
        #     mol_to_mutate.GetAtomWithIdx(i).SetIntProp('__tmp', 1)
        # mol = crem_grow.neutralize_atoms(Chem.RemoveHs(mol))
        # protected_ids = []
        # for a in mol.GetAtoms():
        #     if a.HasProp('__tmp') and a.GetIntProp('__tmp'):
        #         protected_ids.append(a.GetIdx())
        #         a.ClearProp('__tmp')

        logging.debug(f'{mol_to_mutate} '
                      f'{mol_to_mutate.GetProp("_Name")} '
                      f'{mol_to_mutate.GetProp("__smi")} '
                      f'Mutate mol_to_mutate. max_replacements: {batch_size * return_n_mol} '
                      f'Return n_mol: {return_n_mol} '
                      f'max_size: {max_size} '
                      f'max_inc: {max_inc} '
                      f'min_inc: {min_inc} '
                      f'kwargs: {kwargs} '
                      f'protected_user_ids: {_protected_user_ids} '
                      f'protected_ids: {protected_ids} '
                     f'atom_contribution_list: {atom_contribution_list}'
                      )

        res = list(mutate_mol(mol_to_mutate,
                              protected_ids=protected_ids,
                              return_mol=True,
                              max_replacements=batch_size * return_n_mol,
                              max_size=max_size,
                              ncores=ncores, db_name=self.db_fragment,
                              min_inc=min_inc, max_inc=max_inc,
                              symmetry_fixes=True,
                              # TODO check if mutation need limitation
                              # mw=(1, mw), rtb=(0, rtb), logp=(-100, logp), tpsa=(0, tpsa),
                              **kwargs))

        # logging.debug(f'Mutate mol. Return mols after mutations (before filters): {len(res)}')
        mutated_res_dict = {mol_to_mutate: []}
        for mutated_res in res:
            if mutated_res:
                if not return_duplicates and population_id and mutated_res[0] in smi_uniq_pool_per_population[
                    population_id]:
                    continue
                mutated_mol = mutated_res[1]
                mol_mw, mol_rtb, mol_logp, mol_qed, mol_tpsa = database.calc_properties(mutated_mol)
                if (mol_mw <= self.physchem_range_dict['max_mw_plus_range']
                        and mol_rtb <= self.physchem_range_dict['max_rtb_plus_range']
                        and mol_logp <= self.physchem_range_dict['max_logp_plus_range']
                        and mol_tpsa <= self.physchem_range_dict['max_tpsa_plus_range']):
                    mutated_res_dict[mol_to_mutate].append(mutated_mol)
                    # if len(mutated_res_dict[mol_to_mutate]) > return_n_mol:
                    #     break

        logging.debug(
            f'Mutate mol. Return mols after mutations (after filters): {len(mutated_res_dict[mol_to_mutate])}')

        if _protected_user_ids:
            mutated_res_dict = user_protected_atoms.assign_protected_ids(mutated_res_dict)
            mutated_res_dict = user_protected_atoms.set_isotope_to_parent_protected_atoms(mutated_res_dict)

        if tautomerization:
            mutated_res_dict = molecules.get_major_tautomer(mutated_res_dict)
        if _protected_user_ids:
            mutated_res_dict = user_protected_atoms.assign_protected_ids_from_isotope(mutated_res_dict)

        for mutated_mol in mutated_res_dict[mol_to_mutate]:
            yield mutated_mol

        return None

    # @classmethod
    @staticmethod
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

    @staticmethod
    def __get_optim_max_inc(mol, max_mw, max_inc=2):
        diff = max_mw - mol.GetDoubleProp('__mw')
        return max(min(floor(diff / 14), max_inc),
                   0)  # will get an integer in the range from 0 to some number which is not larger than input max_inc

    @staticmethod
    def __get_optim_min_inc(mol):
        diff = mol.GetDoubleProp('__mw') - 300
        return min(round(-1 * floor(diff / 14)), -2)


class Crossover:
    def __init__(self):
        pass


class GeneticAlgorithm(object):
    def __init__(self, source_fname, out_dbname, crem_dbname, fitness_population_function, fitness_chromosome_function,
                 config, mol_dock_func, priority_func, tautomerization,
                 max_mw=450, max_rmsd=2, max_rtb=4, max_logp=6, max_tpsa=120,
                 dask_client=None, population_replicas=1, generations=10, crossover_probability=0.8,
                 mutation_probability=0.05, elitism=True, maximise_fitness=True, population_size=10,
                 protonation=None, plif_list=None, protein_h=None, plif_cutoff=1, prefix=None, dock_program='vina',
                 ncpu=1, verbose=False, seed=None):
        """Instantiate the Genetic Algorithm.
        :type dock_program: gnina or vina
        :param  source_fname: SMILES or SDF with 3D coordinates
        :param  out_dbname:
        :param crem_dbname: path to DB file with fragment replacements
        :param population_replicas: int Number of replicas of populations
        :param generations: int number of generations to evolve
        :param crossover_probability: float probability of crossover operation
        :param mutation_probability: float probability of mutation operation
        :param elitism: bool always copy the best fitted molecule to the new replicas_populations
         (replace first random molecule in the new replicas_populations)
        :param maximise_fitness: bool
        :param population_size: int max number of molecules per replicas_populations
        :param protonation: bool
        :param random seed: int. defaults to None
        """

        self.initial_data = None
        self.fname = source_fname

        self.tautomerization = tautomerization

        self.population_replicas = population_replicas
        self.generations = generations
        self.crossover_probability = crossover_probability
        self.mutation_probability = mutation_probability
        self.elitism = elitism
        # self.maximise_fitness = maximise_fitness

        self.population_size = population_size
        # seed random number generator
        self.random = rand.Random(seed)
        self.current_replicas_populations = []
        self.n_iteration = None
        self.n_mol = 0

        self.tournament_size = max(2, self.population_replicas // 10)

        self.config = config
        self.mol_dock_func = mol_dock_func
        self.priority_func = priority_func

        # self.max_rmsd = max_rmsd
        self.max_mw = max_mw
        self.max_rtb = max_rtb
        self.max_logp = max_logp
        self.max_tpsa = max_tpsa

        # self.max_mw_range = 100
        # self.max_rtb_range = 2
        # self.max_logp_range = 2
        # self.max_tpsa_range = 100
        #
        self.max_mw_range = 0
        self.max_rtb_range = 0
        self.max_logp_range = 0
        self.max_tpsa_range = 0

        physchem_range_dict = {
            'max_mw_plus_range': max_mw + self.max_mw_range,
            'max_rtb_plus_range': max_rtb + self.max_rtb_range,
            'max_logp_plus_range': max_logp + self.max_logp_range,
            'max_tpsa_plus_range': max_tpsa + self.max_tpsa_range
        }

        self.protonation = protonation
        self.plif_list = plif_list
        self.protein_h = protein_h
        self.plif_cutoff = plif_cutoff

        self.ncpu = ncpu

        self.dask_client = dask_client

        self.smi_uniq_pool_per_population = {i: set() for i in range(self.population_replicas)}  # population_id: set()
        self.return_duplicates = True

        # self.terms = ['docking_score', 'mw', 'logp', 'rtb']
        self.verbose = verbose

        self.db_access = DB_access(prefix=prefix, out_dbname=out_dbname)

        self.dynamic_fitness = DynamicFitness(fitness_chromosome_function=fitness_chromosome_function,
                                              fitness_population_function=fitness_population_function,
                                              max_rmsd=max_rmsd, plif_list=plif_list, plif_cutoff=plif_cutoff,
                                              maximise_fitness=maximise_fitness, dock_program=dock_program,
                                              db_access=self.db_access)

        self.mutation = Mutation(mutation_probability=mutation_probability,
                                 db_fragment=crem_dbname,
                                 db_access=self.db_access,
                                 return_duplicates=True,
                                 physchem_range_dict=physchem_range_dict)

        self.db_access.open_db()

    def make_docking(self, smi_list=None):
        """
        Protonate, make docking and update db
        """

        if smi_list:
            _smi_list = [f'"{i}"' for i in smi_list]
            add_sql = f'AND smi IN ({", ".join(map(str, _smi_list))})'
        else:
            add_sql = 'AND iteration=(SELECT MAX(iteration) from mols)'

        if self.protonation:
            logging.debug(f'iteration {self.n_iteration}, start protonation')
            eadb.add_protonation(self.db_access.out_dbname, program=self.protonation, tautomerize=False,
                                 add_sql=add_sql)
            logging.debug(f'iteration {self.n_iteration}, end protonation')
        # logging.debug(f'iteration {iteration}, start mols selection for docking')
        # can use mols from chromosomes?
        mols = eadb.select_mols_to_dock(self.db_access.conn, add_sql=add_sql)

        logging.debug(f'iteration {self.n_iteration}, start docking')
        for mol_id, res in docking(mols,
                                   dock_func=self.mol_dock_func,
                                   dock_config=self.config,
                                   priority_func=self.priority_func,
                                   ncpu=self.ncpu,
                                   dask_client=self.dask_client):
            if res:
                eadb.update_db(self.db_access.conn, mol_id, res)

        logging.debug(f'iteration {self.n_iteration}, end docking')

        molids = None if not smi_list else [i[0] for i in self.db_access.get_terms_for_smi(smi_list, terms=['id'])]

        database.update_db(self.db_access.conn,
                           mol_ids=molids,
                           plif_ref=self.plif_list, plif_protein_fname=self.protein_h,
                           ncpu=self.ncpu)
        logging.debug(f'iteration {self.n_iteration}, DB was updated, rmsd and plif were calculted')

        # res = dict()
        # mol_data = database.get_docked_mol_data(self._conn, self.n_iteration)
        # logging.debug(f'iteration {self.n_iteration}, docked mols count: {mol_data.shape[0]}')

        self.__update_not_docked_mols()
        update_all_fitnesses = self.dynamic_fitness.update_gene_fitness(molids=molids, ncpu=self.ncpu)
        if update_all_fitnesses:
            self.calculate_chromosome_fitness(update=True)

    def __crossover_function(self, parent_1, parent_2):
        """Crossover (mate) two parents to produce two children.
        :param parent_1: candidate solution representation (list)
        :param parent_2: candidate solution representation (list)
        :returns: tuple containing two children
        """
        crossover_random_part = round(rand.uniform(0, self.crossover_probability) * min(len(parent_1), len(parent_2)))
        idxs_random_child1 = rand.sample(range(len(parent_1)), crossover_random_part)
        idxs_random_child2 = rand.sample(range(len(parent_2)), crossover_random_part)
        child1, child2 = parent_1, parent_2

        for id1, id2 in zip(idxs_random_child1, idxs_random_child2):
            child1[id2], child2[id1] = parent_2[id2], parent_1[id1]

        # index = self.random.randrange(1, len(parent_1))`
        # child_1 = parent_1[:index] + parent_2[index:]
        # child_2 = parent_2[:index] + parent_1[index:]
        return child1, child2

    def selection_function(self, population):
        """Select a random number of chromosomes from the replicas_populations and
        return the fittest member of them all.
        """
        members = rand.sample(population, self.tournament_size)
        logging.debug(f'tournament: {members}')
        members.sort(
            key=attrgetter('fitness'), reverse=self.dynamic_fitness.maximise_fitness)
        return members[0]

    def calculate_chromosome_fitness(self, update=False):
        """Calculate the fitness of every molecule of the each replicas_populations for the current replicas_populations using
        the supplied fitness_chromosome_function.
        :param update: bool. Update fitness of all molecules in the current generation.
        Is uses when dynamic fitness was updated

        return None
        """
        for population in self.current_replicas_populations:
            for molecule in population.chromosomes:
                if not molecule.HasProp('_mol_fitness') or update:
                    molecule.SetDoubleProp('_mol_fitness',
                                           float(self.db_access.get_terms_for_smi(smi_list=[molecule.GetProp('__smi')],
                                                                                  terms=['mol_fitness'])[0][0]))
                if not molecule.HasProp('_docking_score'):
                    molecule.SetDoubleProp('_docking_score',
                                           float(
                                               self.db_access.get_terms_for_smi(smi_list=[[molecule.GetProp('__smi')]],
                                                                                terms=['docking_score'])[0][0]))
                    # molecule.SetDoubleProp('_mol_fitness, self.fitness_chromosome_function(molecule, self._conn))

    def calculate_population_fitness(self):
        """Calculate the fitness of every member of the given replicas_populations using
        the supplied fitness_population_function.
        """
        for population in self.current_replicas_populations:
            population.fitness = self.dynamic_fitness.fitness_population_function(population.chromosomes)

        self.db_access.log_population_info_to_db(current_replicas_populations=self.current_replicas_populations,
                                                 n_iteration=self.n_iteration)

    def assign_atom_contribution(self):
        """
        assign _atom_contribution property to each mol_to_mutate in populations if have not set up yet
        :return:
        """
        # TODO redo to more efficient way
        atom_contributions_dict = dict(self.db_access.get_terms_for_smi(
            [mol.GetProp('__smi')
             for population in self.current_replicas_populations for mol in population.chromosomes
             if not mol.HasProp('_atom_contribution') and mol.GetDoubleProp('_mol_fitness')>0],
            terms=['smi', 'atom_contribution_map']))

        for population in self.current_replicas_populations:
            for mol in population.chromosomes:
                if not mol.HasProp('_atom_contribution') and mol.GetDoubleProp('_mol_fitness')>0:
                    mol.SetProp('_atom_contribution', atom_contributions_dict[mol.GetProp('__smi')])

    def rank_population(self):
        """Sort the replicas_populations by fitness according to the order defined by
        maximise_fitness.
        """
        self.current_replicas_populations.sort(key=attrgetter('fitness'),
                                               reverse=self.dynamic_fitness.maximise_fitness)

    def insert_random_starting_structures_to_db(self):
        """

        :return:
        """

        def __get_random_set(input_mol_list, population_replicas, population_size, random_object):
            """
            select randomly set with N size
            :param input_mol_list:
            :param population_replicas:
            :param population_size:
            :param random_object:
            :return:
            """
            n_to_choose_mols = population_replicas * population_size
            n_input_mols = len(input_mol_list)
            if n_input_mols > n_to_choose_mols:
                return list(random_object.sample(input_mol_list, n_to_choose_mols))
            else:
                return input_mol_list

        input_suffix = '.' + self.fname.split('.')[-1].lower()
        if input_suffix in ['.smi', '.smiles']:
            with open(self.fname) as f:
                input_list = f.readlines()

        elif input_suffix == '.sdf':
            input_list = list(Chem.SDMolSupplier(self.fname))
        else:
            raise ValueError('input file with fragments has unrecognizable extension.'
                             'Only SMI, SMILES and SDF are allowed.')
        if len(input_list) > 1:
            random_set = __get_random_set(input_list,
                                          population_replicas=self.population_replicas,
                                          population_size=self.population_size,
                                          random_object=self.random
                                          )
            try:
                with tempfile.NamedTemporaryFile(suffix=input_suffix,
                                                 dir=os.path.dirname(self.db_access.out_dbname), mode='w',
                                                 encoding='utf-8', delete=False) as tmp:
                    if input_suffix in ['.smi', 'smiles']:
                        tmp.writelines([''.join(random_set)])
                    elif input_suffix == '.sdf':
                        writer = Chem.SDWriter(tmp.name)
                        for m in random_set:
                            writer.write(m)
                        writer.close()

                self.db_access.insert_random_starting_structures_to_db(tmp.name)
            finally:
                os.remove(tmp.name)
        else:
            self.db_access.insert_random_starting_structures_to_db(self.fname)


    def _get_initial_data(self, max_attempt=30, restart=False, tautomerization=True, **kwargs):
        """

        :param max_attempt:
        :param restart:
        :param kwargs:max_size
        :return:
        """
        cur = self.db_access.conn.cursor()
        if restart:
            initial_mol_ids = list(
                chain.from_iterable(cur.execute(f"SELECT smi FROM mols WHERE iteration = 0 AND mol_fitness >= 0")))
        else:
            initial_mol_ids = list(chain.from_iterable(cur.execute(f"SELECT smi FROM mols WHERE iteration = 0")))

        start_data = self.db_access.get_mol_from_db(id_list=initial_mol_ids, id_term='smi')
        logging.debug(f'Start molecules: {len(start_data)}')
        random_idxs = list(range(len(start_data)))
        self.random.shuffle(random_idxs)
        start_data = list(np.array(start_data)[random_idxs])

        n_required_mols = self.population_replicas * self.population_size

        # initial_smi_uniq_pool = set((mol.GetProp('__smi') for mol in start_data))

        self.initial_data = [mol for mol in start_data.copy() if mol.GetDoubleProp('_mol_fitness') >= 0]

        if len(self.initial_data) == n_required_mols:
            logging.info('Initial populations: Use input data')

        if len(self.initial_data) < n_required_mols:
            # Avoid duplicates, but if enough solutions are not found then duplicates
            logging.info('Initial populations: Use mutation procedure to create input data')
            if 'max_size' not in kwargs or kwargs['max_size'] is None:
                max_size = 3
                max_size_fixed = False
            else:
                max_size = kwargs['max_size']
                max_size_fixed = True
            if 'max_size' in kwargs:
                kwargs.pop('max_size')

            p = None
            n_attempt = 0

            logging.debug('Start filling starting populations')
            # TODO allow fill by duplicates
            batch_size = 1
            n_res_mol = 0

            while len(self.initial_data) < n_required_mols:
                if n_attempt > max_attempt:
                    break
                # return_n_mol = math.ceil((n_required_mols - len(self.initial_data)) // len(self.initial_data))
                smi_list_to_dock = []
                prepared_data_to_db_list = []

                if len(start_data) == 1:
                    idxs_to_mutate = [0]
                    return_n_mol = n_required_mols - len(self.initial_data)
                    map_func = map
                    ncores = self.ncpu
                else:
                    idxs_to_mutate = [self.random.randint(0, len(start_data) - 1) for _ in
                                      range(n_required_mols - len(self.initial_data))]
                    return_n_mol = 1
                    p = Pool(self.ncpu)
                    map_func = p.map
                    ncores = 1
                    self.db_access.close_db()

                # dict
                # ncpu mutate crem?
                for res in map_func(partial(self.mutation.mp_mutate_mol,
                                            tautomerization=tautomerization,
                                            n_iteration=0,
                                            batch_size=batch_size+1,
                                            return_n_mol=return_n_mol,
                                            return_duplicates=self.return_duplicates,
                                            max_size=max_size, ncores=ncores, **kwargs),
                                    np.array(start_data)[idxs_to_mutate]):
                    # set(different_values).intersection(smi_pool)

                    for mutated_mol, data_to_insert_mol in res.items():
                        # only uniq mutations
                        # mutated_smi = data_to_insert_mol[2]
                        # if self.return_duplicates or mutated_smi not in initial_smi_uniq_pool:
                        #     #Todo solve problem with duplicates names
                        #     initial_smi_uniq_pool.add(mutated_smi)
                        # self.n_mol += 1
                        # mol_id = str(self.n_iteration).zfill(3) + '-' + str(self.n_mol).zfill(
                        #     6) + '-' + '00'  # stereoid
                        # data_to_insert_mol[0] = mol_id
                        # mutated_mol.SetProp('_Name', mol_id)
                        # candidate_genes.append(mutated_mol)
                        prepared_data_to_db_list.append(tuple(data_to_insert_mol))
                        smi_list_to_dock.append(data_to_insert_mol[2])
                        n_res_mol += 1
                        if n_res_mol >= return_n_mol * batch_size:
                            break

                n_attempt += 1
                if p:
                    p.close()
                    p.join()

                if not max_size_fixed:
                    if max_size < 10:
                        max_size += 1
                    else:
                        max_size += 5

                if return_n_mol * batch_size >= 1000 and max_size >= 10:
                    # kwargs['min_inc'] = None
                    # kwargs['max_inc'] = None
                    kwargs['replace_cycles'] = True

                batch_size *= 2

                if not smi_list_to_dock:
                    logging.debug(f'No new molecules to insert '
                                  f'Length: {len(self.initial_data)} '
                                  f'Init mols: {[i.GetProp("_Name") for i in self.initial_data]} '
                                  f'Max size: {max_size} '
                                  f'batch_size: {batch_size} '
                                  f'n_attempt attempt: {n_attempt} ')
                    continue

                if self.db_access.conn is None:
                    self.db_access.open_db()

                cols = ['id', 'iteration', 'smi', 'parent_id', 'mw', 'rtb', 'logp', 'qed', 'tpsa',
                        'protected_user_canon_ids', 'protected_fragment']

                prepared_data_to_db_list, self.mutation.n_mol = self.db_access.check_insert_data_for_duplicates_in_db(
                    data=prepared_data_to_db_list,
                    n_mol=self.mutation.n_mol,
                    n_iteration=self.n_iteration)

                eadb.insert_db(self.db_access.out_dbname, data=prepared_data_to_db_list, cols=cols)

                logging.debug(
                    f'iteration {self.n_iteration}, {len(prepared_data_to_db_list)} new molecules were inserted in DB')
                self.make_docking(smi_list=smi_list_to_dock)

                self.initial_data.extend(self.db_access.get_mol_from_db(id_list=smi_list_to_dock, id_term='smi',
                                                                        add_sql='AND mol_fitness >= 0'))
                logging.debug(f'Length: {len(self.initial_data)} '
                              f'Init mols: {[i.GetProp("_Name") for i in self.initial_data]} '
                              f'Max size: {max_size} '
                              f'batch_size: {batch_size}')

        logging.debug('Finish filling starting chromosomes')

        if len(self.initial_data) > n_required_mols:
            # get best n_attempt molecules
            logging.debug(f'Generated more candidates than necessary ({len(self.initial_data)} > {n_required_mols}). Best topN required molecules will be selected')
            self.initial_data.sort(key=lambda x: x.GetDoubleProp('_mol_fitness'),
                                   reverse=self.dynamic_fitness.maximise_fitness)
            self.initial_data = self.initial_data[:n_required_mols]

        if len(self.initial_data) < n_required_mols:
            logging.debug(f'Could not find enough initial candidates. '
                          f'Missing {n_required_mols - len(self.initial_data)} candidates.'
                          f'It will be filled by random duplicates.')
            mols_to_duplicate = [self.initial_data[self.random.randint(0, len(self.initial_data) - 1)] for _ in
                                 range(n_required_mols - len(self.initial_data))]
            self.initial_data.extend(mols_to_duplicate)

    def __get_init_population_data(self, id_population):
        """Fill replicas_populations by random molecules
        :returns: candidate solution representation as a list
        """
        population_data = self.initial_data[
                          id_population * self.population_size:id_population * self.population_size + self.population_size]
        return population_data

    def _create_initial_population(self):
        """Create members of the first replicas_populations randomly.
        """
        initial_replicas_populations = []

        for n in range(self.population_replicas):
            chromosomes = self.__get_init_population_data(id_population=n)
            population = Population(chromosomes, n=n)
            initial_replicas_populations.append(population)

        return initial_replicas_populations


    # def fill_new_population(self, n):
    #     """
    #
    #     :param n: repeat mutations
    #     :return: chromosome_child_1, chromosome_child_2, dict
    #     """
    #     parent_1 = copy.deepcopy(self.selection_function(self.replicas_populations))
    #     parent_2 = copy.deepcopy(self.selection_function(self.replicas_populations))
    #
    #     child_1, child_2 = parent_1, parent_2
    #     child_1.fitness, child_2.fitness = 0, 0
    #     child_1.mutation, child_2.mutation = [], []
    #     child_1.idx_to_mutate, child_2.idx_to_mutate = [], []
    #
    #     child_1.chromosomes, child_2.chromosomes = self.__crossover_function(parent_1.chromosomes, parent_2.chromosomes)
    #
    #     child_1.idx_to_mutate = self.__get_idxs_in_population_to_mutate_child(child_1, n)
    #     child_2.idx_to_mutate = self.__get_idxs_in_population_to_mutate_child(child_2, n + 1)
    #     logging.debug(f'Create new child chromosomes: {n}, {n + 1}')
    #     logging.debug(f'Create new child chromosomes to mutate: {child_1.idx_to_mutate}, {child_2.idx_to_mutate}')
    #
    #     return child_1, child_2

    def __create_new_population(self, **kwargs):
        """Create a new replicas_populations using the genetic operators (selection,
        crossover, and mutation) supplied.
        """
        logging.debug(f'fill new_replicas_population iteration started:{self.n_iteration}')
        # new_replicas_population = []

        # repeat_mutate = math.ceil((self.population_size if not self.elitism else self.population_size - 1) / 2)

        # if self.elitism:
        #     elite = copy.deepcopy(self.replicas_populations[0])
        #     elite.mutation = []
        #     elite.idx_to_mutate = []
        #     new_replicas_population.append(elite)

        # sqlite3 connection cannot be pass to multiple pool
        self.db_access.close_db()

        logging.debug(f'start fill new chromosomes iteration {self.n_iteration}')
        p = Pool(self.ncpu)
        ## run crossover procedure

        # for child1, child2 in p.map(partial(self.fill_new_population),
        #                             range(0 if not self.elitism else 1, repeat_mutate*2, 2)):
        #     new_replicas_population.append(child1)
        #     # prepared_data_to_db_list.extend(data_to_insert_child1)
        #     if len(new_replicas_population) < self.population_replicas:
        #         new_replicas_population.append(child2)
        #     #     prepared_data_to_db_list.extend(data_to_insert_child2)
        p.close()
        logging.debug(f'finish fill new chromosomes. Iteration {self.n_iteration}')

        ## run mutation procedure

        logging.debug(f'start mutate new replicas_populations. Iteration {self.n_iteration}')


        new_replicas_population, new_smi_uniq_pool_per_population = self.mutation.mutate_replicas_populations(
            replicas_populations=self.current_replicas_populations,
            smi_uniq_pool_per_population=self.smi_uniq_pool_per_population,
            n_iteration=self.n_iteration, tautomerization=self.tautomerization,
            ncpu=self.ncpu, **kwargs)


        self.current_replicas_populations = new_replicas_population
        self.smi_uniq_pool_per_population = new_smi_uniq_pool_per_population

        self.make_docking()
        logging.debug(f'docking step iteration finished:{self.n_iteration}')


        logging.debug(f'accept mutation iteration started:{self.n_iteration}')
        self.mutation.accept_mutation(current_replicas_populations=self.current_replicas_populations,
                                      random_object=self.random,
                                      ev_term='mol_fitness',
                                      verbose=self.verbose)

        logging.debug(f'accept mutation iteration finished:{self.n_iteration}')
        self.db_access.log_last_iteration_to_db(self.current_replicas_populations)

        logging.debug('Start calculation of atom contribution')
        self.mutation.calculate_atom_contribution(population_replicas=self.current_replicas_populations,
                                                  ncpu=self.ncpu, config=self.config)
        logging.debug('End calculation of atom contribution')

        logging.debug('Start assignation of atom contribution')
        self.assign_atom_contribution()
        logging.debug('End assignation of atom contribution')

    def __create_first_generation(self, max_attempt=30, restart=False, **kwargs):
        """Create the first replicas_populations, calculate the replicas_populations's fitness and
        rank the replicas_populations by fitness according to the order specified.
        """

        self.insert_random_starting_structures_to_db()
        self.make_docking()

        self._get_initial_data(max_attempt=max_attempt, restart=restart,
                               tautomerization=self.tautomerization, **kwargs)

        self.random.shuffle(self.initial_data)

        self.current_replicas_populations = self._create_initial_population()
        # TODO add function score only to x-ray coordinates?
        # self.__make_docking(score_only=True)

        self.db_access.log_last_iteration_to_db(self.current_replicas_populations)

        self.mutation.calculate_atom_contribution(population_replicas=self.current_replicas_populations,
                                                  ncpu=self.ncpu, config=self.config)
        self.assign_atom_contribution()

        self.n_iteration = 1
        self.calculate_chromosome_fitness()
        self.calculate_population_fitness()
        self.rank_population()
        logging.info('Finish initial iteration.')

    def create_next_generation(self, **kwargs):
        """Create subsequent populations, calculate the replicas_populations fitness and
        rank the replicas_populations by fitness in the order specified.
        """
        self.__create_new_population(**kwargs)
        logging.info(f'create_new_population iteration: {self.n_iteration}')
        self.calculate_population_fitness()
        self.rank_population()
        if self.verbose:
            logging.debug("Iteration: {0}. Fitness: {1}\n".format(self.n_iteration, self.best_chromosome()[0]))

    def restore_population_from_db(self):
        # to check/continue interrupted docking
        self.make_docking()

        self.current_replicas_populations, self.smi_uniq_pool_per_population, self.mutation.n_mol = self.db_access.restore_populations_fromdb()

        # self.replicas_populations = replicas_populations
        # self.smi_uniq_pool_per_population = smi_uniq_pool_per_population
        # self.n_mol = n_mol

        self.calculate_chromosome_fitness()
        self.calculate_population_fitness()
        self.rank_population()

    def run(self, **kwargs):
        """
        :param kwargs:
        :return:
        """

        self.db_access.open_db()

        if self.n_iteration is None:
            # TODO rewrite
            # 1) smi - get r
            # input format
            # smi:
            # #1 more chose subset, convert to mol
            # #2 less dupl
            # #3 1 - mutation - generate +1000
            # return list of mols
            # save to db, read db, fill by all mols + random sample replacement=True for the rest free
            # sdf
            # only dupl not mutate
            self.n_iteration = 0
            # add mutation columns
            # self.__add_db_columns()
            self.__create_first_generation(**kwargs)
            logging.info(f'initial iteration created: {self.n_iteration}')
        elif self.n_iteration == 0:
            logging.info(f'Restart initial iteration from: {self.n_iteration}')
            self.make_docking()
            self.__create_first_generation(restart=True, **kwargs)
            logging.info(f'initial iteration created: {self.n_iteration}')

        for self.n_iteration in range(self.n_iteration + 1, self.generations + 1):
            logging.info(f'Start iteration: {self.n_iteration}')
            self.create_next_generation(**kwargs)
            logging.info(f'Iteration {self.n_iteration} has been completed')

        self.db_access.close_db()

    def __update_not_docked_mols(self):
        # TODO save population and chromosome position? not randomly search but by coordinates in chormosome
        cur = self.db_access.conn.cursor()
        smi_failed_docking = list(chain.from_iterable(cur.execute(
            f"SELECT smi FROM mols WHERE iteration = {self.n_iteration} AND docking_score IS NULL")))
        cur.close()
        if smi_failed_docking:
            logging.warning(f'Warning. There are molecules which cannot be docked: '
                            f'{", ".join(smi_failed_docking)} from the {self.n_iteration} iteration.'
                            f'It will be replaced by random mols from the current population.\n')
            for population in self.current_replicas_populations:
                for idx, chromosome in enumerate(population.chromosomes):
                    if chromosome.GetProp('__smi') in smi_failed_docking:
                        random_dupl_mol_idx = idx
                        while random_dupl_mol_idx == idx:
                            random_dupl_mol_idx = self.random.randrange(len(population.chromosomes))
                        population.chromosomes[idx] = population.chromosomes[random_dupl_mol_idx]

    def best_chromosome(self):
        """Return the chromosome with the best fitness in the current
        generation.
        """
        best = self.current_replicas_populations[0]
        return best.fitness, best.chromosomes

    def last_generation(self):
        """Return members of the last generation as a generator function."""
        return ((member.fitness, member.chromosomes) for member
                in self.current_replicas_populations)


class Population(object):
    """ Population class that encapsulates a Population's fitness and solution
    representation.
    """

    def __init__(self, molecules_list, n):
        """
        Initialise the Population.
        :param molecules_list
        :param n: numeric id of a population
        """
        self.n = n
        self.chromosomes = molecules_list
        self.fitness = 0
        self.mutation = []  # list of the tuples (mutate_index, mutated_mol)
        self.idx_to_mutate = []  # list of the tuples (mutate_index)

    def __repr__(self):
        """Return initialised Population representation in human-readable format
        """
        return repr((self.fitness, self.chromosomes))


def logistic_func(x, k, midpoint, not_return_zero=False):
    """
    sigmoid activation function
    :param x:
    :param k:
    :param midpoint:
    :param not_return_zero:
    :return: sigmoid(x)
    """
    y = round(1 / (1 + math.exp(-k * (x - midpoint))), 3)

    if not_return_zero and y <= 0:
        return 0.0000001
    else:
        return y


# def get_optimal_curve_rate(x_worst, x_best, midpoint, max_activation_value=0.9):
#     # Initial guess for parameter k (curve rate) by  L and x0 (midpoint)
#     logging.debug(x_worst, x_best, midpoint)
#     x_data = np.array([x_worst, x_best])
#     y_data = np.array([0, max_activation_value])
#     # Fit sigmoid function to the data
#     func = partial(logistic_func, midpoint=midpoint)
#     print(midpoint, x_data, y_data)
#     params, covariance = curve_fit(f=func, xdata=x_data, ydata=y_data, maxfev=100000)
#     return params[0]


def fitness_gene(terms, dynamic_sigmoid_param_dict, cutoff=None):
    """
    fitness value for each gene
    :param cutoff:
    :param dynamic_sigmoid_param_dict:
    :param terms:
    :return:
    """

    # docking sc  from 0 to 1
    # sigmoid - -10 threshold ~ 1 0.9
    # 0.5 -6-7, 9 to 1
    # logP, mw.tpsa,sp3 dm, rtb
    # mw < 400 g_score = 1, up to 500 from 1 to 0, from 500 - 0
    # median threshold get from cache table
    # logp 3, 3-4, from 4
    # rtb 7, 7-10, > 10 (11) - 0
    # tpsa <120, -140, >140
    # scp3 >0.3 =1, 0.3-0.2 , >0.2 =0
    #
    # multiply -> mol_fitness
    # maximaze
    # square root -> geom mean
    # terms = ['docking_score', 'mw', 'logp', 'rtb', 'tpsa', 'fcsp3_bm']
    # terms = ['docking_score', 'mw', 'logp', 'rtb', 'tpsa']
    # cur = conn.cursor()
    # terms = list(cur.execute(f"SELECT {', '.join(terms)} FROM mols WHERE id = '{gene.GetProp('_Name')}'"))[0]
    # print(terms, gene.GetProp('_Name'))
    #
    #
    # docking_score_scaled = logistic_func(terms[0], k=dynamic_sigmoid_param_dict['curve_rate'][terms[0]],
    #                             midpoint=dynamic_sigmoid_param_dict['midpoint'][terms[0]], not_return_zero=True)
    # # 400 -500
    # mw_scaled = logistic_func(terms[1], k=dynamic_sigmoid_param_dict['curve_rate'][terms[1]],
    #                             midpoint=dynamic_sigmoid_param_dict['midpoint'][terms[1]],
    #                             not_return_zero=True)
    # # 3-4
    # logP_scaled = logistic_func(terms[2], k=dynamic_sigmoid_param_dict['curve_rate'][terms[2]],
    #                             midpoint=dynamic_sigmoid_param_dict['midpoint'][terms[2]],
    #                             not_return_zero=True)
    # # 7-10
    # RTB_scaled = logistic_func(terms[3], k=dynamic_sigmoid_param_dict['curve_rate'][terms[3]],
    #                             midpoint=dynamic_sigmoid_param_dict['midpoint'][terms[3]],
    #                            not_return_zero=True)
    # # 120-140
    # tpsa_scaled = logistic_func(terms[4], k=dynamic_sigmoid_param_dict['curve_rate'][terms[4]],
    #                             midpoint=dynamic_sigmoid_param_dict['midpoint'][terms[4]],
    #                             not_return_zero=True)
    # # 0.3-0.2
    # fcsp3_bm_scaled = logistic_func(terms[5], k=100, midpoint=0.25)

    values_scaled = []
    for term_key, value in terms.items():
        if cutoff and term_key in cutoff:
            if dynamic_sigmoid_param_dict['curve_rate'][term_key] > 0 and value < cutoff[term_key]:
                return -100
            if dynamic_sigmoid_param_dict['curve_rate'][term_key] < 0 and value > cutoff[term_key]:
                return -100

        value_scaled = logistic_func(value,
                                     k=dynamic_sigmoid_param_dict['curve_rate'][term_key],
                                     midpoint=dynamic_sigmoid_param_dict['midpoint'][term_key],
                                     not_return_zero=True)
        values_scaled.append(value_scaled)
        if term_key == 'docking_score' and len(terms) > 1:
            values_scaled.append(value_scaled)
    # DS **2
    # dynamic activation based on
    # k =-5 DS

    fitness = round(pow(math.prod(values_scaled), 1 / len(values_scaled)), 3)
    logging.debug(f'Gene fitness:{fitness}')

    return fitness


def fitness_func(chromosomes):
    """
    fitness value for replicas_populations
    :param chromosomes: list of mol object with __mol_fitness attribute
    :return: float
    """

    # sum or multiply
    # diversity for each replicas_populations
    # fitness = median(chromosomes)*diversity(chromosome)
    # docking sigmoid (vary form)
    # articles multiply or sum
    # square(median(genes_fitness) * median( 1 - pair_tanimoto))
    # save gene_fitness to mol.__g_fitness and to db
    # multiply, square

    def calc_median_diversity(mols):
        fps = [AllChem.GetMorganFingerprint(m, 2) for m in mols]
        sim_values = []
        for n in range(len(fps) - 1):
            sim_values.extend(DataStructs.BulkTanimotoSimilarity(fps[n], fps[n + 1:]))
        diversity_values = [1 - i for i in sim_values]
        return round(np.median(diversity_values), 3)

    # median_fitness_genes = np.median([float(i.GetProp('_mol_fitness)) for i in chromosomes])
    mean_fitness_genes = np.mean([float(i.GetProp('_mol_fitness')) for i in chromosomes])
    # median_diversity = calc_median_diversity(chromosomes)

    # return round(pow(mean_fitness_genes*mean_fitness_genes * median_diversity, 1/3), 3)
    return round(mean_fitness_genes, 3)


def main():
    parser = argparse.ArgumentParser(description='Fragment mutation within binding pocket with Autodock Vina.',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument('-i', '--input_frags', metavar='FILENAME', required=False, type=filepath_type,
                        help='SMILES file with input fragments or SDF file with 3D coordinates of pre-aligned input '
                             'fragments (e.g. from PDB complexes). '
                             'If SDF contain <protected_user_ids> field (comma-separated 1-based indices) '
                             'these atoms will be protected from mutation. This argument can be omitted if an existed '
                             'output DB is specified, then docking will be continued from the last successful '
                             'iteration. Optional.')
    parser.add_argument('-o', '--output', metavar='FILENAME', required=True, type=filepath_type,
                        help='SQLite DB with docking results. If an existed DB was supplied input fragments will be '
                             'ignored if any and the program will continue docking from the last successful iteration.')
    parser.add_argument('--hostfile', metavar='FILENAME', required=False, type=str, default=None,
                        help='text file with addresses of nodes of dask SSH cluster. The most typical, it can be '
                             'passed as $PBS_NODEFILE variable from inside a PBS script. The first line in this file '
                             'will be the address of the scheduler running on the standard port 8786. If omitted, '
                             'calculations will run on a single machine as usual.')
    parser.add_argument('--log', metavar='FILENAME', required=False, type=str, default=None,
                        help='log file to collect progress and debug messages. If omitted, the log file with the same '
                             'name as output DB will be created.')
    parser.add_argument('--prefix', metavar='STRING', required=False, type=str, default=None,
                        help='prefix which will be added to all names. This might be useful if multiple runs are made '
                             'which will be analyzed together.')
    parser.add_argument('-c', '--ncpu', default=len(os.sched_getaffinity(0)), type=cpu_type,
                        help='number of cpus.')
    parser.add_argument('--seed', default=None, type=int,
                        help='Seed for random generations')

    parser1 = parser.add_argument_group('CReM parameters')
    parser1.add_argument('-d', '--db', metavar='fragments.db', required=False, type=filepath_type, default=None,
                         help='SQLite DB with fragment replacements.')
    parser1.add_argument('-r', '--radius', default=3, type=int,
                         help='context radius for replacement.')
    parser1.add_argument('--min_freq', default=0, type=int,
                         help='the frequency of occurrence of the fragment in the source database.')
    parser1.add_argument('--replace_cycles', action='store_true', default=False,
                         help='looking for replacement of a fragment containing cycles irrespectively of the fragment size.')
    parser1.add_argument('--max_size', default=None, type=int,
                         help='maximum number of heavy atoms in a fragment to replace.'
                              'By default, calculate automatically based on docking score.'
                              'The user preset value will be ignored for the molecules with no replacements with such parameters.')
    parser1.add_argument('--max_inc', default=None, type=int,
                         help='maximum change of a number of heavy atoms in replacing fragments to a number of heavy atoms in replaced one.'
                              'By default, calculate automatically based on MW.'
                              'The user preset value will be ignored for the molecules with no replacements with such parameters.')
    parser1.add_argument('--min_inc', default=None, type=int,
                         help='default minimum change of a number of heavy atoms in replacing fragments to a number of heavy atoms in'
                              'replaced one. Negative value means that the replacing fragments would be smaller than the replaced'
                              'one on a specified number of heavy atoms. '
                              'By default, calculate automatically based on MW.'
                              'The user preset value will be ignored for the molecules with no replacements with such parameters.')

    parser2 = parser.add_argument_group('Genetic parameters')
    parser2.add_argument('--n_iteration', type=int, default=5, required=False,
                         help='Mutation:  number of generations to evolve.'
                              'If you want to continue from the previous last iteration (out db argument should be the '
                              'same as previous run) set the total number of generations you want to perform')
    parser.add_argument('--population_size', type=int, default=20, required=False,
                        help='Mutation: Size of a replicas_populations')
    parser2.add_argument('--population_replicas', type=int, default=1, required=False,
                         help='Mutation: Number of replicas populations')
    parser2.add_argument('--crossover_probability', type=float, default=0.7, required=False,
                         help='Mutation:  probability of crossover operation')
    parser2.add_argument('--mutation_probability', type=float, default=0.05, required=False,
                         help='Mutation: probability of mutation operation')
    parser2.add_argument('--elitism', action='store_true', default=False,
                         help='Mutation: conserve the best fitted chromosome to the new replicas_populations')
    # parser.add_argument('--gene_len', type=int, default=20, required=False,
    #                     help='Mutation: maximum length of each gene')
    parser2.add_argument('--minimize_fitness', action='store_true', default=False,
                         help='To minimize fitness. Default: to maximise')

    parser3 = parser.add_argument_group('Additional molecule parameters')
    parser3.add_argument('--rmsd', type=float, default=None, required=False,
                         help='maximum allowed RMSD value relative to a compound to pass on the next iteration. By default, no filtration')
    parser3.add_argument('--mw', default=450, type=float,
                         help='maximum ligand molecular weight to pass on the next iteration.')
    parser3.add_argument('--rtb', type=int, default=5, required=False,
                         help='maximum allowed number of rotatable bonds in a compound.')
    parser3.add_argument('--logp', type=float, default=4, required=False,
                         help='maximum allowed logP of a compound.')
    parser3.add_argument('--tpsa', type=float, default=120, required=False,
                         help='maximum allowed TPSA of a compound.')
    parser3.add_argument('--plif', default=None, required=False, nargs='*', type=arg_types.str_lower_type,
                         help='list of protein-ligand interactions compatible with ProLIF. Dot-separated names of each '
                              'interaction which should be observed for a ligand. Derive '
                              'these names from a reference ligand. Example: ASP115.HBDonor or ARG34.A.Hydrophobic. '
                              'Choose interaction type from '
                              '[Hydrophobic, HBDonor, HBAcceptor, Anionic, Cationic, CationPi, PiCation,'
                              ' FaceToFace, EdgeToFace, MetalAcceptor]')
    parser3.add_argument('--plif_cutoff', metavar='NUMERIC', default=1, required=False,
                         type=arg_types.similarity_value_type,
                         help='cutoff of Tversky similarity, value between 0 and 1.')

    parser4 = parser.add_argument_group('Easydock parameters')
    parser4.add_argument('--no_tautomerization', action='store_true', default=False,
                         help='disable tautomerization of molecules during protonation (applicable to chemaxon only).')
    parser4.add_argument('--protonation', default=None, required=False, choices=['chemaxon', 'pkasolver'],
                         help='choose a protonation program supported by EasyDock.')
    parser4.add_argument('--protein_h', metavar='protein.pdb', required=False, type=filepath_type,
                         help='PDB file with the same protein as for docking, but it should have all hydrogens explicit.'
                              'Required for PLIF detection.')
    parser4.add_argument('--program', metavar='STRING', default='vina', required=False, choices=['vina', 'gnina'],
                         help='name of a docking program. Choices: vina (default), gnina.')
    parser4.add_argument('--config', metavar='FILENAME', required=False,
                         help='YAML file with parameters used by docking program.\n'
                              'vina.yml\n'
                              'protein: path to pdbqt file with a protein\n'
                              'protein_setup: path to a text file with coordinates of a binding site\n'
                              'exhaustiveness: 8\n'
                              'n_poses: 10\n'
                              'seed: -1\n'
                              'gnina.yml\n')

    args = parser.parse_args()

    if not args.log:
        args.log = os.path.splitext(os.path.abspath(args.output))[0] + '.log'


    logging.basicConfig(encoding='utf-8', level=logging.DEBUG, datefmt='%Y-%m-%d %H:%M:%S',
                        format='[%(asctime)s  - %(name)s - %(levelname)s: %(message)s',
                        handlers=[logging.FileHandler(args.log),
                                  logging.StreamHandler()])
    RDLogger.DisableLog('rdApp.*')

    if os.path.isfile(args.output):
        logging.info('Output db is already existed')
        args_dict, tmpfiles = eadb.restore_setup_from_db(args.output)
        # this will ignore stored values of those args which were supplied via command line;
        # allowed command line args have precedence over stored ones, others will be ignored
        supplied_args = get_supplied_args(parser)
        # allow update of only given arguments
        supplied_args = tuple(arg for arg in supplied_args if arg in ['output', 'db',
                                                                      'hostfile', 'ncpu',
                                                                      'n_iteration'])
        for arg in supplied_args:
            del args_dict[arg]
        args.__dict__.update(args_dict)
        iteration = database.get_last_iter_from_db(args.output)
        if iteration is None:
            raise IOError("The last iteration could not be retrieved from the database. Please check it.")
        make_docking = True
        logging.info(f'Start iteration from: {iteration - 1}')

    else:
        database.create_db(args.output, args, args_to_save=['protein_h'])
        database.add_genetic_columns(args.output)
        # make_docking = database.insert_starting_structures_to_db(args.input_frags, args.output, args.prefix)
        iteration = None

    if args.plif is not None and (args.protein_h is None or not os.path.isfile(args.protein_h)):
        raise FileNotFoundError('PLIF pattern was specified but the protein file is missing or was not supplied. '
                                'Calculation was aborted.')

    if args.hostfile is not None:
        from dask.distributed import Client

        with open(args.hostfile) as f:
            hosts = [line.strip() for line in f]
        dask_client = Client(hosts[0] + ':8786', connection_limit=2048)
    else:
        dask_client = None

    if args.program == 'vina':
        from easydock.vina_dock import mol_dock, pred_dock_time
    elif args.program == 'gnina':
        from easydock.gnina_dock import mol_dock
        from easydock.vina_dock import pred_dock_time
    else:
        raise ValueError(f'Illegal docking program argument was supplied: {args.program}')

    # try:
    # todo ordered arguments
    g = GeneticAlgorithm(source_fname=args.input_frags, out_dbname=args.output,
                         tautomerization=not args.no_tautomerization,
                         generations=args.n_iteration,
                         mol_dock_func=mol_dock, priority_func=pred_dock_time,
                         config=args.config, population_replicas=args.population_replicas,
                         elitism=args.elitism,
                         crossover_probability=args.crossover_probability,
                         mutation_probability=args.mutation_probability,
                         maximise_fitness=not args.minimize_fitness,
                         population_size=args.population_size,
                         max_mw=args.mw, max_rmsd=args.rmsd, max_rtb=args.rtb,
                         max_logp=args.logp, max_tpsa=args.tpsa,
                         verbose=True,
                         ncpu=args.ncpu, crem_dbname=args.db,
                         seed=args.seed, prefix=args.prefix,
                         protonation=args.protonation,
                         dask_client=dask_client,
                         plif_list=args.plif,
                         protein_h=args.protein_h,
                         plif_cutoff=args.plif_cutoff,
                         dock_program=args.program,
                         fitness_chromosome_function=fitness_gene,
                         fitness_population_function=fitness_func,
                         )

    if iteration is not None:
        if iteration != 1:
            # make func set attr?
            g.n_iteration = iteration - 1
            g.restore_population_from_db()
        else:
            g.n_iteration = 0

    attr = dict(vars(g))
    logging.info(f'Setting {attr}\n')

    g.run(radius=args.radius, min_freq=args.min_freq,
          replace_cycles=args.replace_cycles,
          max_inc=args.max_inc, min_inc=args.min_inc,
          max_size=args.max_size)

    g.db_access.close_db()

    # except Exception as e:
    #     logging.exception(e, stack_info=True)

    # finally:
    #     if 'g' in locals().keys():
    #         iteration = g.n_iteration
    #         logging.info(f'Nmol: {g.n_mol}\n')
    #         if len(g.replicas_populations) > 0:
    #             logging.info(f'Fitness: {g.replicas_populations[0].fitness}\n')
    #     else:
    #         iteration = 0
    #
    #     logging.info(f'{iteration} iterations were completed.')


if __name__ == '__main__':
    main()
