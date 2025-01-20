import argparse
import time
from itertools import chain
import copy
import math
from math import floor
from multiprocessing import Pool
import random as rand
import sqlite3
import os
import sys
import tempfile
import logging
from operator import attrgetter
from functools import partial

from arg_types import cpu_type, filepath_type
import numpy as np
from crem.crem import mutate_mol
from rdkit.Chem import AllChem
from rdkit import Chem
from rdkit.Chem import DataStructs
import database

from easydock import database as eadb
from easydock.run_dock import get_supplied_args, docking
import user_protected_atoms
import molecules

import arg_types

from scipy.optimize import curve_fit


class GeneticAlgorithm(object):
    def __init__(self, source_fname, out_dbname, crem_dbname, fitness_function, fitness_gene_function,
                 config, mol_dock_func, priority_func, tautomerization,
                 max_mw=450, max_rmsd=2, max_rtb=4, max_logp=6, max_tpsa=120,
                 dask_client=None, population_size=50, generations=10, crossover_probability=0.8,
                 mutation_probability=0.05, elitism=True, maximise_fitness=True, max_chromosome_size=5,
                 protonation=True, plif_list=None, protein_h=None, plif_cutoff=1, prefix=None,
                 ncpu=1, verbose=False, seed=None):
        """Instantiate the Genetic Algorithm.
        :param  source_fname: SMILES or SDF with 3D coordinates
        :param  out_dbname:
        :param crem_dbname: path to DB file with fragment replacements
        :param population_size: int size of population
        :param iterations: int number of generations to evolve
        :param crossover_probability: float probability of crossover operation
        :param mutation_probability: float probability of mutation operation
        :param elitism: bool always copy the best fitted chromosome to the new population
         (replace first random chromosome in the new population)
        :param maximise_fitness: bool
        :param max_chromosome_size: int max length of each chromosome
        :param protonation: bool
        :param random seed: int. defaults to None
        """

        self.initial_data = None
        self.fname = source_fname
        self.db_fragment = crem_dbname
        self.out_db = out_dbname

        self.tautomerization = tautomerization

        self._conn = sqlite3.connect(out_dbname)

        self.population_size = population_size
        self.generations = generations
        self.crossover_probability = crossover_probability
        self.mutation_probability = mutation_probability
        self.elitism = elitism
        self.maximise_fitness = maximise_fitness

        self.max_gene_len = max_chromosome_size
        # seed random number generator
        self.random = rand.Random(seed)
        self.current_population = []
        self.n_iteration = None
        self.n_mol = 0

        self.tournament_size = max(2, self.population_size // 10)

        self.config = config
        self.mol_dock_func = mol_dock_func
        self.priority_func = priority_func

        self.max_rmsd = max_rmsd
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

        self.protonation = protonation
        self.plif_list = plif_list
        self.protein_h = protein_h
        self.plif_cutoff = plif_cutoff
        self.prefix = prefix
        self.ncpu = ncpu

        self.fitness_function = fitness_function
        self.fitness_gene_function = fitness_gene_function

        self.dask_client = dask_client

        self.prep_data_to_insert_from_mutation = partial(database.prep_data_for_insert,
                                                         maxIsomers=1,
                                                         max_mw=self.max_mw + self.max_mw_range,
                                                         max_rtb=self.max_rtb + self.max_rtb_range,
                                                         max_logp=self.max_logp + self.max_logp_range,
                                                         max_tpsa=self.max_tpsa + self.max_tpsa_range,
                                                         prefix=self.prefix)

        self.smi_uniq_pool = set()

        # self.terms = ['docking_score', 'mw', 'logp', 'rtb']
        self.terms = ['docking_score']
        if self.plif_list:
            self.terms.append('plif_sim')
        if self.max_rmsd:
            self.terms.append('rmsd')

        logging.info(f'Fitness terms: {self.terms}')

        self.dynamic_sigmoid_param_dict = {'midpoint': {}, 'curve_rate': {}}

        self.terms_minimize = ['docking_score', 'mw', 'logp', 'rtb']
        self.terms_maximize = ['plif_sim']

        self.verbose = verbose

    def restore_chromosomes_fromdb(self):
        self.__make_docking()
        logging.debug(f'Start restoring population from db')
        cur = self._conn.cursor()
        res = list(cur.execute("SELECT * FROM zgenetics_iteration"))
        current_population = []
        for n_chrom, molids in res:
            molids = molids.split(',')
            mols = self.__get_mol_from_db(molids)
            # to proceed duplicates
            mols_dict = {mol.GetProp('_Name'): mol for mol in mols}
            genes = [mols_dict[molid] for molid in molids if molid in mols_dict.keys()]
            chromosome = Chromosome(genes)
            current_population.append(chromosome)

        self.current_population = current_population
        logging.debug(f'Restored population. Chromosomes: {len(self.current_population)}')
        logging.debug(f'Restored population. Genes: {[len(i.genes) for i in self.current_population]}')

        # remove from next
        # cur = self._conn.cursor()
        # cur.execute("select * from mols limit 1")
        # col_names = [i[0] for i in cur.description]
        # if 'fcsp3_bm' not in col_names:
        #     query = "ALTER TABLE mols ADD fcsp3_bm REAL"
        #     cur.execute(query)
        #     self._conn.commit()
        #     for chromosome in self.current_population:
        #         for gene in chromosome.genes:
        #             mol_mw, mol_rtb, mol_logp, mol_qed, mol_tpsa, fcsp3_bm = grow.calc_properties(gene)
        #
        #             cur.execute("""UPDATE mols
        #                                    SET
        #                                       fcsp3_bm  = ?
        #                                    WHERE
        #                                        id = ?
        #                                 """, (fcsp3_bm, gene.GetProp('_Name')))
        #             self._conn.commit()

        self.calculate_genes_fitness()
        self.calculate_population_fitness()
        self.rank_population()

        cur = self._conn.cursor()
        self.smi_uniq_pool = set(chain.from_iterable(list(cur.execute("SELECT smi FROM mols"))))
        self.n_mol = len(list(cur.execute("SELECT id FROM mols WHERE parent_id IS NOT NULL")))
        cur.close()

    def __get_mol_from_db(self, mol_ids, add_sql=None):
        cur = self._conn.cursor()
        sql = f'SELECT id, smi, protected_user_canon_ids, mw, mol_fitness, docking_score FROM mols WHERE id IN ({",".join("?" * len(mol_ids))})'
        if isinstance(add_sql, str) and add_sql:
            sql += add_sql
        mols = []
        for items in cur.execute(sql, mol_ids):
            m = Chem.MolFromSmiles(items[1])
            if not m:
                sys.stderr.write(f'Warning. Molecule {mol_ids} cannot be converted to mol object.')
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
            m = Chem.AddHs(m)
            mols.append(m)
        cur.close()
        return mols

    def __get_terms_for_smi(self, smi_list, terms, add_arg=None):
        """
        get fitness terms from db
        :param mols:
        :param terms:
        :param add_arg: str. Example: limit 1
        :return: [(gene1_term1, gene1_term2..), (geneN_terms)]
        """
        cur = self._conn.cursor()
        terms_list = list(cur.execute(
            f"SELECT {', '.join(terms)} FROM mols WHERE smi IN ({','.join('?' * len(smi_list))}) {add_arg if add_arg is not None else ''}",
            smi_list))
        cur.close()
        return terms_list

    def _get_dynamic_sigmoid_param_dict(self):
        dynamic_sigmoid_param_dict = {'midpoint': {}, 'curve_rate': {}}
        min_values, max_values = database.get_min_max_terms(self._conn, self.terms)
        res_dict_min = {term: value for term, value in zip(self.terms, min_values)}
        res_dict_max = {term: value for term, value in zip(self.terms, max_values)}

        for term in self.terms:
            if term == 'docking_score':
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
                dynamic_sigmoid_param_dict['curve_rate'][term] = -10000

        return dynamic_sigmoid_param_dict

    def _fitness_gene_function_with_molids(self, terms, fitness_function, dynamic_sigmoid_param_dict, cutoff):
        mol_name = terms[0]
        fitness = fitness_function(terms=terms[1], cutoff=cutoff, dynamic_sigmoid_param_dict=dynamic_sigmoid_param_dict)
        return mol_name, fitness

    def _update_gene_fitness(self, molids=None):
        cur = self._conn.cursor()
        # update fitness only for new docked mols
        if not molids:
            iteration = list(cur.execute("SELECT max(iteration) FROM mols"))[0][0]
            molids = database.get_docked_mol_ids(self._conn, iteration + 1)

        smi_list = list(chain.from_iterable(cur.execute(
            f"SELECT smi FROM mols WHERE id IN ({','.join('?' * len(molids))}) AND mol_block IS NOT NULL", molids)))
        mols_terms = {i[0]: {k: j for k, j in zip(self.terms, i[1:])} for i in
                      self.__get_terms_for_smi(smi_list, terms=['id'] + self.terms)}

        # update max-min values of terms after mutation and docking
        dynamic_sigmoid_param_dict_tmp = self._get_dynamic_sigmoid_param_dict()
        # check if dynamic_dict changed if so update db
        db_mols_terms = {}
        update_all_fitnesses = False
        if self.dynamic_sigmoid_param_dict != dynamic_sigmoid_param_dict_tmp:
            logging.info(
                f'Update dynamic fitness function: from {self.dynamic_sigmoid_param_dict} to {dynamic_sigmoid_param_dict_tmp}')
            all_smiles = list(chain.from_iterable(cur.execute(
                f"SELECT smi FROM mols WHERE mol_fitness > 0 AND id NOT IN ({','.join('?' * len(molids))}) AND mol_block IS NOT NULL",
                molids)))
            db_mols_terms = {i[0]: {k: j for k, j in zip(self.terms, i[1:])} for i in
                             self.__get_terms_for_smi(all_smiles, terms=['id'] + self.terms)}

            self.dynamic_sigmoid_param_dict = dynamic_sigmoid_param_dict_tmp
            update_all_fitnesses = True

        mols_terms.update(db_mols_terms)

        self._conn.close()
        self._conn = None
        gene_fitness_list = []

        p = Pool(self.ncpu)
        for mol_id, gene_fitness in p.map(partial(self._fitness_gene_function_with_molids,
                                                  fitness_function=self.fitness_gene_function,
                                                  dynamic_sigmoid_param_dict=self.dynamic_sigmoid_param_dict,
                                                  cutoff={'plif_sim': self.plif_cutoff, 'rmsd': self.max_rmsd}),
                                          mols_terms.items()):
            gene_fitness_list.append((mol_id, gene_fitness))
            # database.update_mol_fitness_db(cur, gene_fitness, mol_id)

        p.close()
        p.join()
        self._conn = sqlite3.connect(self.out_db)
        database.update_mol_fitness_db(conn=self._conn, fitness_list=gene_fitness_list)

        return update_all_fitnesses

    def __make_docking(self, molids=None):
        """
        Protonate, make docking and update db
        """

        if molids:
            _molids = [f'"{i}"' for i in molids]
            add_sql = f'AND id IN ({", ".join(map(str, _molids))})'
        else:
            add_sql = 'AND iteration=(SELECT MAX(iteration) from mols)'

        if self.protonation:
            logging.debug(f'iteration {self.n_iteration}, start protonation')
            eadb.add_protonation(self.out_db, program=self.protonation, tautomerize=False,
                                 add_sql=add_sql)
            logging.debug(f'iteration {self.n_iteration}, end protonation')
        # logging.debug(f'iteration {iteration}, start mols selection for docking')
        # can use mols from genes?
        mols = eadb.select_mols_to_dock(self._conn, add_sql=add_sql)

        logging.debug(f'iteration {self.n_iteration}, start docking')
        for mol_id, res in docking(mols,
                                   dock_func=self.mol_dock_func,
                                   dock_config=self.config,
                                   priority_func=self.priority_func,
                                   ncpu=self.ncpu,
                                   dask_client=self.dask_client):
            if res:
                eadb.update_db(self._conn, mol_id, res)

        logging.debug(f'iteration {self.n_iteration}, end docking')
        database.update_db(self._conn,
                           mol_ids=molids,
                           plif_ref=self.plif_list, plif_protein_fname=self.protein_h,
                           ncpu=self.ncpu)
        logging.debug(f'iteration {self.n_iteration}, DB was updated, rmsd and plif were calculted')

        # res = dict()
        # mol_data = database.get_docked_mol_data(self._conn, self.n_iteration)
        # logging.debug(f'iteration {self.n_iteration}, docked mols count: {mol_data.shape[0]}')

        self.__update_not_docked_mols()
        update_all_fitnesses = self._update_gene_fitness(molids=molids)
        if update_all_fitnesses:
            self.calculate_genes_fitness(update=True)

    def __accept_mutation(self, ev_term='mol_fitness'):
        """
        rather accept good mutations than bad using acceptance criterion
        :param ev_term:
        :return:
        """
        for n in range(len(self.current_population)):
            chromosome = self.current_population[n]
            for mutation_position, mutation in chromosome.mutation:
                mutated_member = chromosome.genes[mutation_position]
                # update mol_id if mutation was obtained on the previous iteration
                if not mutation.GetProp('_Name'):
                    id_term = self.__get_terms_for_smi([mutation.GetProp('__smi')], terms=['id'])
                    if not id_term:
                        logging.warning(f"Failed to find duplicate name: {mutation_position},{mutation.GetProp('__smi')}, {mutation.GetProp('_Name')}")
                        continue
                    mutation.SetProp('_Name', id_term[0][0])

                mutation = self.__get_mol_from_db(mol_ids=[mutation.GetProp('_Name')])
                if mutation:
                    mutation = mutation[0]

                terms = dict(self.__get_terms_for_smi([mutated_member.GetProp('__smi'), mutation.GetProp('__smi')],
                                                      terms=['id', ev_term]))
                if terms[mutation.GetProp('_Name')] is None:
                    continue

                if ev_term == 'mol_fitness' and terms[mutation.GetProp('_Name')] < 0:
                    continue

                diff = round(terms[mutation.GetProp('_Name')] - terms[mutated_member.GetProp('_Name')], 3)
                if diff > 0 or self.random.random() < np.exp(10 * diff):
                    if self.verbose:
                        logging.debug(f'Accepted mutation activation value:\n. '
                                      f'diff={diff}. from {terms[mutated_member.GetProp("_Name")]} to {terms[mutation.GetProp("_Name")]}')
                    # mutation.SetDoubleProp('_mol_fitness, float(self.__get_terms_for_smi(smi_list=[mutation.GetProp('__smi')],
                    #                                                       terms=['mol_fitness'])[0][0]))
                    # mutation.SetDoubleProp('_docking_score', float(self.__get_terms_for_smi(smi_list=[mutation.GetProp('__smi')],
                    #                                                       terms=['docking_score'])[0][0]))
                    self.current_population[n].genes[mutation_position] = mutation
                else:
                    logging.debug(f'Have not accepted mutation activation value:\n. '
                                  f'diff={diff}. from {terms[mutated_member.GetProp("_Name")]} to {terms[mutation.GetProp("_Name")]}')

    def __update_last_iteration_db(self):
        cur = self._conn.cursor()
        for n, chromosome in enumerate(self.current_population):
            id_list = ','.join([m.GetProp('_Name') for m in chromosome.genes])
            cur.execute(
                f"""INSERT OR REPLACE INTO zgenetics_iteration (chromosome_id, chromosome_set) VAlUES({n},'{id_list}')""")
        self._conn.commit()
        cur.close()

    # Log info
    def __log_chromosome_db(self):
        cur = self._conn.cursor()
        for n, chromosome in enumerate(self.current_population):
            id_list = ','.join([m.GetProp('_Name') for m in chromosome.genes])
            smi_list = ','.join([m.GetProp('__smi') for m in chromosome.genes])
            cur.execute(
                f"""INSERT OR REPLACE INTO zgenetics_log (iteration, chromosome_id, chromosome_set, chromosome_smiset, fitness)
                                VAlUES({self.n_iteration}, {n}, '{id_list}', '{smi_list}', {chromosome.fitness})""")
        self._conn.commit()
        cur.close()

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

    def __get_dynamic_max_size_for_mutation(self, mol_fitness=None, docking_score=None):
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

    def __get_optim_max_inc(self, mol, max_inc=2):
        diff = self.max_mw - mol.GetDoubleProp('__mw')
        return max(min(floor(diff / 14), max_inc),
                   0)  # will get an integer in the range from 0 to some number which is not larger than input max_inc
    def __get_optim_min_inc(self, mol):
        diff = mol.GetDoubleProp('__mw') - 300
        return min(round(-1*floor(diff / 14)), -2)

    def _get_mutated_mol(self, mol_to_mutate, batch_size=10, return_n_mol=1, max_size=None,
                         return_duplicates=False, ncores=1, **kwargs):
        for mutated_mol in self.__get_mutated_mol(mol_to_mutate, batch_size=batch_size,
                                                  return_n_mol=return_n_mol, max_size=max_size,
                                                  return_duplicates=return_duplicates,
                                                  ncores=ncores, **kwargs):
            if mutated_mol:
                data_to_insert_mol = self.prep_data_to_insert_from_mutation(parent_mol=mol_to_mutate,
                                                                            mol=mutated_mol,
                                                                            n=0,
                                                                            iteration=self.n_iteration)
                if not data_to_insert_mol:
                    continue
                else:
                    data_to_insert_mol = data_to_insert_mol[0]

                mutated_smi, mutated_mw = data_to_insert_mol[2], data_to_insert_mol[4]
                mutated_mol.SetProp('__smi', mutated_smi)
                if data_to_insert_mol[9]:
                    mutated_mol.SetProp('protected_user_canon_ids', data_to_insert_mol[9])
                mutated_mol.SetDoubleProp('__mw', mutated_mw)
                yield mutated_mol, list(data_to_insert_mol)

        return None, None

    def __get_mutated_mol(self, mol, batch_size=10, return_n_mol=1, max_size=None,
                          return_duplicates=False, ncores=1, **kwargs):
        '''
        mutate mol
        :param mol:
        :param max_attempt:
        :param batch_size: int
        :param kwargs: CReM kwargs
        :return:
        '''
        mol_to_mutate = Chem.AddHs(mol)
        if mol_to_mutate.HasProp('protected_user_canon_ids'):
            _protected_user_ids = set(
                user_protected_atoms.get_atom_idxs_for_canon(
                    mol=mol_to_mutate,
                    canon_idxs=list(map(int, mol_to_mutate.GetProp('protected_user_canon_ids').split(',')))))
        else:
            _protected_user_ids = []
        # TODO does mutation need neutralization? only if 3d form used
        if not max_size and ('max_size' not in kwargs or kwargs['max_size'] is None):
            max_size = self.__get_dynamic_max_size_for_mutation(
                docking_score=mol_to_mutate.GetDoubleProp('_docking_score'))
            logging.debug(f'Use dynamic mutation max size: {max_size}')
        elif 'max_size' in kwargs and kwargs['max_size'] is not None:
            max_size = kwargs['max_size']

        if 'max_size' in kwargs:
            kwargs.pop('max_size')

        if 'max_inc' not in kwargs or kwargs['max_inc'] is None:
            max_inc = self.__get_optim_max_inc(mol_to_mutate)
        else:
            max_inc = kwargs['max_inc']

        if 'max_inc' in kwargs:
            kwargs.pop('max_inc')

        if 'min_inc' not in kwargs or kwargs['min_inc'] is None:
            min_inc = self.__get_optim_min_inc(mol_to_mutate)
        else:
            min_inc = kwargs['min_inc']

        if 'min_inc' in kwargs:
            kwargs.pop('min_inc')


        # remove explicit hydrogen and charges and redefine protected atom ids
        # for i in _protected_user_ids:
        #     mol_to_mutate.GetAtomWithIdx(i).SetIntProp('__tmp', 1)
        # mol = crem_grow.neutralize_atoms(Chem.RemoveHs(mol))
        # protected_ids = []
        # for a in mol.GetAtoms():
        #     if a.HasProp('__tmp') and a.GetIntProp('__tmp'):
        #         protected_ids.append(a.GetIdx())
        #         a.ClearProp('__tmp')

        logging.debug(f'Mutate mol. max_replacements: {batch_size * return_n_mol} '
                      f'Return n_mol: {return_n_mol} '
                      f'max_size: {max_size} '
                      f'max_inc: {max_inc} '
                      f'min_inc: {min_inc} '
                      f'kwargs: {kwargs} ')

        res = list(mutate_mol(mol_to_mutate, protected_ids=_protected_user_ids, return_mol=True,
                              max_replacements=batch_size * return_n_mol, max_size=max_size,
                              ncores=ncores, db_name=self.db_fragment, min_inc=min_inc, max_inc=max_inc,
                              symmetry_fixes=True,
                              # TODO check if mutation need limitation
                              # mw=(1, mw), rtb=(0, rtb), logp=(-100, logp), tpsa=(0, tpsa),
                              **kwargs))

        # logging.debug(f'Mutate mol. Return mols after mutations (before filters): {len(res)}')
        mutated_res_dict = {mol_to_mutate: []}
        for mutated_res in res:
            if mutated_res:
                if not return_duplicates and mutated_res[0] in self.smi_uniq_pool:
                    continue
                mutated_mol = mutated_res[1]
                mol_mw, mol_rtb, mol_logp, mol_qed, mol_tpsa = database.calc_properties(mutated_mol)
                if (mol_mw <= (self.max_mw + self.max_mw_range) and mol_rtb <= (self.max_rtb + self.max_rtb_range)
                    and mol_logp <= (self.max_logp + self.max_logp_range)) and mol_tpsa <= (
                        self.max_tpsa + self.max_tpsa_range):
                    mutated_res_dict[mol_to_mutate].append(mutated_mol)
                    # if len(mutated_res_dict[mol_to_mutate]) > return_n_mol:
                    #     break

        logging.debug(f'Mutate mol. Return mols after mutations (after filters): {len(mutated_res_dict[mol_to_mutate])}')

        if _protected_user_ids:
            mutated_res_dict = user_protected_atoms.assign_protected_ids(mutated_res_dict)
            mutated_res_dict = user_protected_atoms.set_isotope_to_parent_protected_atoms(mutated_res_dict)

        if self.tautomerization:
            mutated_res_dict = molecules.get_major_tautomer(mutated_res_dict)
        if _protected_user_ids:
            mutated_res_dict = user_protected_atoms.assign_protected_ids_from_isotope(mutated_res_dict)

        for mutated_mol in mutated_res_dict[mol_to_mutate]:
            yield mutated_mol

        return None

    def selection_function(self, population):
        """Select a random number of chromosomes from the population and
        return the fittest member of them all.
        """
        members = rand.sample(population, self.tournament_size)
        logging.debug(f'tournament: {members}')
        members.sort(
            key=attrgetter('fitness'), reverse=self.maximise_fitness)
        return members[0]

    def __create_chromosome(self, id_chromosome):
        """Create a candidate solution representation.
        :returns: candidate solution representation as a list
        """
        chromosome_data = self.initial_data[
                          id_chromosome * self.max_gene_len:id_chromosome * self.max_gene_len + self.max_gene_len]
        return chromosome_data

    def __create_initial_population(self):
        """Create members of the first population randomly.
        """
        initial_population = []

        for n in range(self.population_size):
            genes = self.__create_chromosome(id_chromosome=n)
            chromosome = Chromosome(genes)
            initial_population.append(chromosome)
        self.current_population = initial_population

    def calculate_genes_fitness(self, update=False):
        """Calculate the fitness of every gene of the each chromosome for the current population using
        the supplied fitness_gene_function.
        """
        for chromosome in self.current_population:
            for gene in chromosome.genes:
                if not gene.HasProp('_mol_fitness') or update:
                    gene.SetDoubleProp('_mol_fitness', float(self.__get_terms_for_smi(smi_list=[gene.GetProp('__smi')],
                                                                                  terms=['mol_fitness'])[0][0]))
                if not gene.HasProp('_docking_score'):
                    gene.SetDoubleProp('_docking_score',
                                       float(self.__get_terms_for_smi(smi_list=[[gene.GetProp('__smi')]],
                                                                      terms=['docking_score'])[0][0]))
                    # gene.SetDoubleProp('_mol_fitness, self.fitness_gene_function(gene, self._conn))

    def calculate_population_fitness(self):
        """Calculate the fitness of every member of the given population using
        the supplied fitness_function.
        """
        for chromosome in self.current_population:
            chromosome.fitness = self.fitness_function(chromosome.genes)

        self.__log_chromosome_db()

    def rank_population(self):
        """Sort the population by fitness according to the order defined by
        maximise_fitness.
        """
        self.current_population.sort(key=attrgetter('fitness'), reverse=self.maximise_fitness)

    def fill_new_chromosome(self, N):
        '''

        :param _: repeat mutations
        :param kwargs: arguments for CReM mutation function
        :return: chromosome_child_1, chromosome_child_2, dict
        '''
        parent_1 = copy.deepcopy(self.selection_function(self.current_population))
        parent_2 = copy.deepcopy(self.selection_function(self.current_population))

        child_1, child_2 = parent_1, parent_2
        child_1.fitness, child_2.fitness = 0, 0
        child_1.mutation, child_2.mutation = [], []
        child_1.idx_to_mutate, child_2.idx_to_mutate = [], []

        child_1.genes, child_2.genes = self.__crossover_function(parent_1.genes, parent_2.genes)

        child_1.idx_to_mutate = self.__get_idxs_in_population_to_mutate_child(child_1, N)
        child_2.idx_to_mutate = self.__get_idxs_in_population_to_mutate_child(child_2, N+1)
        logging.debug(f'Create new child chromosomes: {N}, {N+1}')
        logging.debug(f'Create new child chromosomes to mutate: {child_1.idx_to_mutate}, {child_2.idx_to_mutate}')

        return child_1, child_2

    def __get_idxs_in_population_to_mutate_child(self, child, N):
        idxs = list(range(len(child.genes)))
        idxs_in_population_to_mutate = [(N, i) for i in idxs if round(rand.random(), 3) < self.mutation_probability]
        return idxs_in_population_to_mutate

    def __mutate_population(self, population, **kwargs):
        prepared_data_to_db_list = []
        all_idxs_to_mutate = list(chain.from_iterable([chromosome.idx_to_mutate for chromosome in population]))
        logging.debug(f'Iteration: {self.n_iteration}. '
            f'Start mutation of {len(all_idxs_to_mutate)} genes .'
                      f'idxs: {all_idxs_to_mutate}')
        # max_size = kwargs['max_size']
        n = 0
        batch_size = 50
        return_duplicates = False
        # stashed commit prepare_data_to_insert separately
        mols_to_mutate = {idx_population_gene: population[idx_population_gene[0]].genes[idx_population_gene[1]] for idx_population_gene in
                          all_idxs_to_mutate}
        not_uniq_mutations = all_idxs_to_mutate.copy()
        kwargs_failed = kwargs.copy()
        mol_duplicates = 0

        p = Pool(self.ncpu)
        while not_uniq_mutations:
            if n > 4:
               break
            for k, (res) in enumerate(p.map(partial(self._mp_mutate_mol,
                                                    return_n_mol=1,
                                                    batch_size=batch_size,
                                                    return_duplicates=return_duplicates,
                                                    **kwargs_failed),
                                            [mols_to_mutate[i] for i in not_uniq_mutations])):
                for mutated_mol, data_to_insert_mol in res.items():
                        N_chromosome, N_gene = all_idxs_to_mutate[k]
                        mutated_smi = data_to_insert_mol[2]
                        uniq_smi = True if mutated_smi not in self.smi_uniq_pool else False
                        if not return_duplicates and not uniq_smi:
                            continue
                        if uniq_smi:
                            self.smi_uniq_pool.add(mutated_smi)
                            self.n_mol += 1
                            mol_id = str(self.n_iteration).zfill(3) + '-' + str(self.n_mol).zfill(
                                6) + '-' + '00'  # stereoid
                            data_to_insert_mol[0] = mol_id
                            mutated_mol.SetProp('_Name', mol_id)
                            prepared_data_to_db_list.append(tuple(data_to_insert_mol))
                        else:
                            mutated_mol.SetProp('_Name', '')
                            mol_duplicates += 1

                        population[N_chromosome].mutation.append((N_gene, mutated_mol))
                        # logging.debug(f'{N_chromosome} chr: {population[N_chromosome].mutation}')
                        not_uniq_mutations.remove(all_idxs_to_mutate[k])
                        break

            n += 1
            all_idxs_to_mutate = not_uniq_mutations.copy()

            batch_size = 2000

            if n == 2:
                batch_size = 5000
                kwargs_failed['max_size'] = 35
                kwargs_failed['replace_cycles'] = True
                kwargs_failed['min_inc'] = None
                kwargs_failed['max_inc'] = None
            if n > 2:
                kwargs_failed = kwargs
                return_duplicates = True
                batch_size = 50

        p.close()
        p.join()

        logging.debug(f'Iteration: {self.n_iteration}. '
                      f'Finish mutation of {len(mols_to_mutate)} genes. '
                      f'Failed genes to mutate: {len(not_uniq_mutations)}. '
                      f'Duplicates genes: {mol_duplicates}. '
                      f'Attempts completed: {n}. ')

        return population, prepared_data_to_db_list


    def __create_new_population(self, **kwargs):
        """Create a new population using the genetic operators (selection,
        crossover, and mutation) supplied.
        """
        logging.debug(f'fill new_population iteration started:{self.n_iteration}')
        new_population = []
        repeat_mutate = math.ceil((self.population_size if not self.elitism else self.population_size - 1) / 2)

        if self.elitism:
            elite = copy.deepcopy(self.current_population[0])
            elite.mutation = []
            elite.idx_to_mutate = []
            new_population.append(elite)
        # sqlite3 connection cannot be pass to multiple pool
        self._conn.close()
        self._conn = None
        logging.debug(f'start fill new chromosomes iteration {self.n_iteration}')
        p = Pool(self.ncpu)
        for child1, child2 in p.map(partial(self.fill_new_chromosome),
                                    range(0 if not self.elitism else 1, repeat_mutate*2, 2)):
            new_population.append(child1)
            # prepared_data_to_db_list.extend(data_to_insert_child1)
            if len(new_population) < self.population_size:
                new_population.append(child2)
            #     prepared_data_to_db_list.extend(data_to_insert_child2)
        p.close()
        logging.debug(f'finish fill new chromosomes. Iteration {self.n_iteration}')

        # run mutation procedure
        s = time.time()
        logging.debug(f'start mutate new population. Iteration {self.n_iteration}')
        population, prepared_data_to_db_list = self.__mutate_population(new_population, **kwargs)
        logging.debug(f'finish mutate new population. Time: {time.time()-s} s. Iteration {self.n_iteration}')
        # insert new data to db
        logging.debug(f'insert new data to db: {len(prepared_data_to_db_list)}')
        self._conn = sqlite3.connect(self.out_db)
        # TODO cols from dict? future changes are not going to disrupt codes
        cols = ['id', 'iteration', 'smi', 'parent_id', 'mw', 'rtb', 'logp', 'qed', 'tpsa', 'protected_user_canon_ids', 'protected_fragment']
        eadb.insert_db(self.out_db, data=prepared_data_to_db_list, cols=cols)

        logging.debug(f'fill new_population iteration finished:{self.n_iteration}')
        logging.debug(f'docking step iteration started:{self.n_iteration}')
        self.__make_docking()
        logging.debug(f'docking step iteration finished:{self.n_iteration}')

        self.current_population = new_population
        logging.debug(f'accept mutation iteration started:{self.n_iteration}')
        self.__accept_mutation('mol_fitness')
        logging.debug(f'accept mutation iteration finished:{self.n_iteration}')
        self.__update_last_iteration_db()

    def _mp_mutate_mol(self, mol_to_mutate, return_n_mol=1,
                       batch_size=10, max_size=None,
                       return_duplicates=False, ncores=1, **kwargs):
        res = {}
        mol_gen = self._get_mutated_mol(mol_to_mutate, return_n_mol=return_n_mol,
                                        batch_size=batch_size, max_size=max_size,
                                        return_duplicates=return_duplicates,
                                        ncores=ncores, **kwargs)
        for k in range(return_n_mol*batch_size):
            mutated_mol, data_to_insert_mol = next(mol_gen, (None, None))
            if not mutated_mol:
                break
            res[mutated_mol] = data_to_insert_mol
        return res

    def __create_first_generation(self, max_attempt=30, restart=False, **kwargs):
        """Create the first population, calculate the population's fitness and
        rank the population by fitness according to the order specified.
        """
        cur = self._conn.cursor()
        if not restart:
            initial_mol_ids = list(chain.from_iterable(cur.execute(f"SELECT id FROM mols WHERE iteration = 0")))
        else:
            initial_mol_ids = list(chain.from_iterable(cur.execute(f"SELECT id FROM mols WHERE iteration = 0 AND mol_fitness >= 0")))

        start_data = self.__get_mol_from_db(mol_ids=initial_mol_ids)
        logging.debug(f'Start molecules: {len(start_data)}')

        random_idxs = list(range(len(start_data)))
        self.random.shuffle(random_idxs)
        start_data = list(np.array(start_data)[random_idxs])

        n_required_mols = self.population_size * self.max_gene_len

        self.smi_uniq_pool.update(set((mol.GetProp('__smi') for mol in start_data)))

        self.initial_data = [mol for mol in start_data.copy() if mol.GetDoubleProp('_mol_fitness') >= 0]

        if len(self.initial_data) == n_required_mols:
            logging.info('Initial population: Use input data')

        if len(self.initial_data) < n_required_mols:
            logging.info('Initial population: Use mutation procedure to create input data')
            if 'max_size' not in kwargs or kwargs['max_size'] is None:
                max_size = 3
            else:
                max_size = kwargs['max_size']
            if 'max_size' in kwargs:
                kwargs.pop('max_size')

            p = None
            n = 0

            logging.debug('Start filling starting chromosomes')
            batch_size = 5

            while len(self.initial_data) < n_required_mols:
                if n > max_attempt:
                    break
                # return_n_mol = math.ceil((n_required_mols - len(self.initial_data)) // len(self.initial_data))
                molids_to_dock = []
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
                    self._conn.close()
                    self._conn = None
                # dict
                # ncpu mutate crem?
                for res in map_func(partial(self._mp_mutate_mol,
                                            batch_size=batch_size,
                                            return_n_mol=return_n_mol,
                                            max_size=max_size, ncores=ncores, **kwargs),
                                    np.array(start_data)[idxs_to_mutate]):
                    # set(different_values).intersection(smi_pool)
                    n_res_mol = 0
                    for mutated_mol, data_to_insert_mol in res.items():
                        # only uniq mutations
                        mutated_smi = data_to_insert_mol[2]
                        if mutated_smi not in self.smi_uniq_pool:
                            self.smi_uniq_pool.add(mutated_smi)
                            self.n_mol += 1
                            mol_id = str(self.n_iteration).zfill(3) + '-' + str(self.n_mol).zfill(
                                6) + '-' + '00'  # stereoid
                            data_to_insert_mol[0] = mol_id
                            # mutated_mol.SetProp('_Name', mol_id)
                            # candidate_genes.append(mutated_mol)
                            prepared_data_to_db_list.append(tuple(data_to_insert_mol))
                            molids_to_dock.append(mol_id)
                            n_res_mol += 1
                            if n_res_mol >= return_n_mol * batch_size:
                                break

                n += 1
                if p:
                    p.close()
                    p.join()

                if max_size < 10:
                    max_size += 1
                else:
                    max_size += 5

                if return_n_mol*batch_size >= 1000 and max_size >= 10:
                    kwargs['min_inc'] = None
                    kwargs['max_inc'] = None
                    kwargs['replace_cycles'] = True

                batch_size *= 2

                if not molids_to_dock:
                    logging.debug(f'No new molecules to insert')
                    logging.debug(f'Length: {len(self.initial_data)}')
                    logging.debug(f'Init mols: {[i.GetProp("_Name") for i in self.initial_data]}')
                    logging.debug(f'Max size: {max_size}')
                    logging.debug(f'batch_size: {batch_size}')
                    logging.debug(f'N attempt: {n} ')
                    continue

                if not self._conn:
                    self._conn = sqlite3.connect(self.out_db)

                cols = ['id', 'iteration', 'smi', 'parent_id', 'mw', 'rtb', 'logp', 'qed', 'tpsa',
                        'protected_user_canon_ids', 'protected_fragment']
                eadb.insert_db(self.out_db, data=prepared_data_to_db_list, cols=cols)

                logging.debug(f'Length {len(molids_to_dock)}')
                logging.debug(
                    f'iteration {self.n_iteration}, {len(prepared_data_to_db_list)} new molecules were inserted in DB')
                self.__make_docking(molids=molids_to_dock)
                self.initial_data.extend(self.__get_mol_from_db(mol_ids=molids_to_dock, add_sql='AND mol_fitness >= 0'))
                logging.debug(f'Length: {len(self.initial_data)}')
                logging.debug(f'Init mols: {[i.GetProp("_Name") for i in self.initial_data]}')
                logging.debug(f'Max size: {max_size}')
                logging.debug(f'batch_size: {batch_size}')

        logging.debug('Finish filling starting chromosomes')

        if len(self.initial_data) > n_required_mols:
            # get best N molecules
            logging.debug(f'Generated more candidates than necessary. Best topN required molecules will be selected')
            self.initial_data.sort(key=lambda x: x.GetDoubleProp('_mol_fitness'), reverse=self.maximise_fitness)
            self.initial_data = self.initial_data[:n_required_mols]

        if len(self.initial_data) < n_required_mols:
            logging.debug(f'Could not find enough initial candidates. '
                          f'Missing {n_required_mols - len(self.initial_data)} candidates.'
                          f'It will be filled by random duplicates.')
            mols_to_duplicate = [self.initial_data[self.random.randint(0, len(self.initial_data) - 1)] for _ in
                                 range(n_required_mols - len(self.initial_data))]
            self.initial_data.extend(mols_to_duplicate)

        self.__create_initial_population()
        # TODO add function score only to x-ray coordinates?
        # self.__make_docking(score_only=True)

        self.__update_last_iteration_db()
        self.n_iteration = 1
        self.calculate_genes_fitness()
        self.calculate_population_fitness()
        self.rank_population()
        logging.info('Finish initial iteration.')

    def create_next_generation(self, **kwargs):
        """Create subsequent populations, calculate the population fitness and
        rank the population by fitness in the order specified.
        """
        self.__create_new_population(**kwargs)
        logging.info(f'create_new_population iteration: {self.n_iteration}')
        self.calculate_population_fitness()
        self.rank_population()
        if self.verbose:
            logging.debug("Iteration: {0}. Fitness: {1}\n".format(self.n_iteration, self.best_chromosome()[0]))

    def run(self, **kwargs):
        '''
        :param kwargs:
        :return:
        '''
        if self.n_iteration is None:
            #TODO rewrite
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
            self.__insert_random_starting_structures_to_db()
            self.__create_first_generation(**kwargs)
            logging.info(f'initial iteration created: {self.n_iteration}')
        elif self.n_iteration == 0:
            logging.info(f'Restart initial iteration from: {self.n_iteration}')
            self.__make_docking()
            self.__create_first_generation(restart=True, **kwargs)
            logging.info(f'initial iteration created: {self.n_iteration}')

        for self.n_iteration in range(self.n_iteration + 1, self.generations + 1):
            logging.info(f'Start iteration: {self.n_iteration}')
            self.create_next_generation(**kwargs)
            logging.info(f'Iteration {self.n_iteration} has been completed')

    def __get_random_set(self, input_list):
        n_to_choose_mols = self.population_size * self.max_gene_len
        n_input_mols = len(input_list)
        if n_input_mols > n_to_choose_mols:
            return list(self.random.sample(input_list, n_to_choose_mols))
        else:
            return input_list

    def __update_not_docked_mols(self):
        # TODO save chromosome and gene position? not randomly search but by coordinates in chormosome
        cur = self._conn.cursor()
        id_failed_docking = list(chain.from_iterable(cur.execute(
            f"SELECT id FROM mols WHERE iteration = {self.n_iteration} AND docking_score IS NULL")))
        cur.close()
        if id_failed_docking:
            logging.warning(f'Warning. There are molecules which cannot be docked: '
                            f'{", ".join(id_failed_docking)} from the {self.n_iteration} iteration.'
                            f'It will be replaced by random mols from the current chromosome.\n')
            for chromosome in self.current_population:
                for idx, gene in enumerate(chromosome.genes):
                    if gene.GetProp('_Name') in id_failed_docking:
                        random_dupl_gene_idx = idx
                        while random_dupl_gene_idx == idx:
                            random_dupl_gene_idx = self.random.randrange(len(chromosome.genes))
                        chromosome.genes[idx] = chromosome.genes[random_dupl_gene_idx]

    def __insert_random_starting_structures_to_db(self):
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
            random_set = self.__get_random_set(input_list)
            try:
                with tempfile.NamedTemporaryFile(suffix=input_suffix, dir=os.path.dirname(self.out_db), mode='w',
                                                 encoding='utf-8', delete=False) as tmp:
                    if input_suffix in ['.smi', 'smiles']:
                        tmp.writelines([''.join(random_set)])
                    elif input_suffix == '.sdf':
                        writer = Chem.SDWriter(tmp.name)
                        for m in random_set:
                            writer.write(m)
                        writer.close()

                database.insert_starting_structures_to_db(tmp.name, self.out_db, self.prefix)
            finally:
                os.remove(tmp.name)
        else:
            database.insert_starting_structures_to_db(self.fname, self.out_db, self.prefix)

        # set rmsd as 0 for fitness function
        cur = self._conn.cursor()
        cur.execute(f"""UPDATE mols
                                 SET 
                                     rmsd = 0
                                 WHERE
                                     iteration = 0
                              """)
        cur.close()
        self._conn.commit()

        self.__make_docking()

    def best_chromosome(self):
        """Return the chromosome with the best fitness in the current
        generation.
        """
        best = self.current_population[0]
        return best.fitness, best.genes

    def last_generation(self):
        """Return members of the last generation as a generator function."""
        return ((member.fitness, member.genes) for member
                in self.current_population)


class Chromosome(object):
    """ Chromosome class that encapsulates an chromosome's fitness and solution
    representation.
    """

    def __init__(self, genes):
        """Initialise the Chromosome."""
        self.genes = genes
        self.fitness = 0
        self.mutation = []  # list of the tuples (mutate_index, mutated_mol)
        self.idx_to_mutate = []  # list of the tuples (mutate_index)

    def __repr__(self):
        """Return initialised Chromosome representation in human readable form.
        """
        return repr((self.fitness, self.genes))


def logistic_func(x, k, midpoint, not_return_zero=False):
    """
    sigmoid activation function
    :param x:
    :return: sigmoid(x)
    """
    y = round(1 / (1 + math.exp(-k * (x - midpoint))), 3)

    if not_return_zero and y <= 0:
        return 0.0000001
    else:
        return y


def get_optimal_curve_rate(x_worst, x_best, midpoint, max_activation_value=0.9):
    # Initial guess for parameter k (curve rate) by  L and x0 (midpoint)
    logging.debug(x_worst, x_best, midpoint)
    x_data = np.array([x_worst, x_best])
    y_data = np.array([0, max_activation_value])
    # Fit sigmoid function to the data
    func = partial(logistic_func, midpoint=midpoint)
    print(midpoint, x_data, y_data)
    params, covariance = curve_fit(f=func, xdata=x_data, ydata=y_data, maxfev=100000)
    return params[0]


def fitness_gene(terms, dynamic_sigmoid_param_dict, cutoff=None):
    '''
    fitness value for each gene
    :param terms:
    :return:
    '''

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


def fitness_func(genes):
    """
    fitness value for chromosome
    :param genes: list of mol object
    :param conn: connection to out DB
    :return:
    """

    # sum or multiply
    # diversity for each chromosome
    # fitness = median(genes)*diversity(chromosome)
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

    # median_fitness_genes = np.median([float(i.GetProp('_mol_fitness)) for i in genes])
    mean_fitness_genes = np.mean([float(i.GetProp('_mol_fitness')) for i in genes])
    median_diversity = calc_median_diversity(genes)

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
    parser.add_argument('-d', '--db', metavar='fragments.db', required=False, type=filepath_type, default=None,
                        help='SQLite DB with fragment replacements.')
    parser.add_argument('-r', '--radius', default=1, type=int,
                        help='context radius for replacement.')
    parser.add_argument('--min_freq', default=0, type=int,
                        help='the frequency of occurrence of the fragment in the source database.')
    parser.add_argument('--replace_cycles', action='store_true', default=False,
                        help='looking for replacement of a fragment containing cycles irrespectively of the fragment size.')
    parser.add_argument('--max_size', default=None, type=int,
                        help='maximum number of heavy atoms in a fragment to replace.'
                             'By default, calculate automatically based on docking score.'
                             'The user preset value will be ignored for the molecules with no replacments with such parameters.')
    parser.add_argument('--max_inc', default=None, type=int,
                        help='maximum change of a number of heavy atoms in replacing fragments to a number of heavy atoms in replaced one.'
                             'By default, calculate automatically based on MW.'
                             'The user preset value will be ignored for the molecules with no replacments with such parameters.')
    parser.add_argument('--min_inc', default=None, type=int,
                        help='default minimum change of a number of heavy atoms in replacing fragments to a number of heavy atoms in'
                        'replaced one. Negative value means that the replacing fragments would be smaller than the replaced'
                        'one on a specified number of heavy atoms. '
                        'By default, calculate automatically based on MW.'
                         'The user preset value will be ignored for the molecules with no replacments with such parameters.')

    parser.add_argument('--no_tautomerization', action='store_true', default=False,
                        help='disable tautomerization of molecules during protonation (applicable to chemaxon only).')
    parser.add_argument('--protonation', default=None, required=False, choices=['chemaxon', 'pkasolver'],
                        help='choose a protonation program supported by EasyDock.')
    parser.add_argument('--population_size', type=int, default=20, required=False,
                        help='Mutation: size of population. The value cannot be less than 3.')
    parser.add_argument('--n_iteration', type=int, default=5, required=False,
                        help='Mutation:  number of generations to evolve.'
                             'If you want to continue from the previous last iteration (out db argument should be the '
                             'same as previous run) set the total number of generations you want to perform')
    parser.add_argument('--crossover_probability', type=float, default=0.7, required=False,
                        help='Mutation:  probability of crossover operation')
    parser.add_argument('--mutation_probability', type=float, default=0.05, required=False,
                        help='Mutation: probability of mutation operation')
    parser.add_argument('--elitism', action='store_true', default=False,
                        help='Mutation: conserve the best fitted chromosome to the new population')
    parser.add_argument('--gene_len', type=int, default=20, required=False,
                        help='Mutation: maximum length of each gene')
    parser.add_argument('--minimize_fitness', action='store_true', default=False,
                        help='To minimize fitness. Default: to maximise')

    parser.add_argument('--rmsd', type=float, default=None, required=False,
                        help='maximum allowed RMSD value relative to a compound to pass on the next iteration. By default, no filtration')
    parser.add_argument('--mw', default=450, type=float,
                        help='maximum ligand molecular weight to pass on the next iteration.')
    parser.add_argument('--rtb', type=int, default=5, required=False,
                        help='maximum allowed number of rotatable bonds in a compound.')
    parser.add_argument('--logp', type=float, default=4, required=False,
                        help='maximum allowed logP of a compound.')
    parser.add_argument('--tpsa', type=float, default=120, required=False,
                        help='maximum allowed TPSA of a compound.')

    parser.add_argument('--protein_h', metavar='protein.pdb', required=False, type=filepath_type,
                        help='PDB file with the same protein as for docking, but it should have all hydrogens explicit.'
                             'Required for PLIF detection.')
    parser.add_argument('--program', metavar='STRING', default='vina', required=False, choices=['vina', 'gnina'],
                        help='name of a docking program. Choices: vina (default), gnina.')
    parser.add_argument('--config', metavar='FILENAME', required=False,
                        help='YAML file with parameters used by docking program.\n'
                             'vina.yml\n'
                             'protein: path to pdbqt file with a protein\n'
                             'protein_setup: path to a text file with coordinates of a binding site\n'
                             'exhaustiveness: 8\n'
                             'n_poses: 10\n'
                             'seed: -1\n'
                             'gnina.yml\n')
    parser.add_argument('--plif', default=None, required=False, nargs='*', type=arg_types.str_lower_type,
                        help='list of protein-ligand interactions compatible with ProLIF. Dot-separated names of each '
                             'interaction which should be observed for a ligand. Derive '
                             'these names from a reference ligand. Example: ASP115.HBDonor or ARG34.A.Hydrophobic. '
                             'Choose interaction type from '
                             '[Hydrophobic, HBDonor, HBAcceptor, Anionic, Cationic, CationPi, PiCation,'
                             ' FaceToFace, EdgeToFace, MetalAcceptor]')
    parser.add_argument('--plif_cutoff', metavar='NUMERIC', default=1, required=False,
                        type=arg_types.similarity_value_type,
                        help='cutoff of Tversky similarity, value between 0 and 1.')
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

    args = parser.parse_args()

    if not args.log:
        args.log = os.path.splitext(os.path.abspath(args.output))[0] + '.log'
    logging.basicConfig(encoding='utf-8', level=logging.DEBUG, datefmt='%Y-%m-%d %H:%M:%S',
                        format='[%(asctime)s] %(levelname)s: (PID:%(process)d) %(message)s',
                        handlers=[logging.FileHandler(args.log),
                                  logging.StreamHandler()])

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
        logging.info(f'Start iteration from: {iteration-1}')

    else:
        database.create_db(args.output, args, args_to_save=['protein_h'])
        database.add_genetics_columns(args.output)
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
        raise ValueError(f'Illegal program argument was supplied: {args.program}')

    try:
        g = GeneticAlgorithm(source_fname=args.input_frags, out_dbname=args.output,
                             tautomerization=not args.no_tautomerization,
                             generations=args.n_iteration,
                             mol_dock_func=mol_dock, priority_func=pred_dock_time,
                             config=args.config, population_size=args.population_size,
                             elitism=args.elitism,
                             crossover_probability=args.crossover_probability,
                             mutation_probability=args.mutation_probability,
                             maximise_fitness=not args.minimize_fitness,
                             max_chromosome_size=args.gene_len,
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
                             fitness_gene_function=fitness_gene,
                             fitness_function=fitness_func)

        if iteration is not None:
            if iteration != 1:
                # make func set attr?
                g.n_iteration = iteration - 1
                g.restore_chromosomes_fromdb()
            else:
                g.n_iteration = 0

        attr = dict(vars(g))
        logging.info(f'Setting {attr}\n')

        g.run(radius=args.radius, min_freq=args.min_freq,
              replace_cycles=args.replace_cycles,
              max_inc=args.max_inc, min_inc=args.min_inc,
              max_size=args.max_size)

    except Exception as e:
        logging.exception(e, stack_info=True)

    finally:
        if 'g' in locals().keys():
            iteration = g.n_iteration
            logging.info(f'Nmol: {g.n_mol}\n')
            if len(g.current_population) > 0:
                logging.info(f'Fitness: {g.current_population[0].fitness}\n')
        else:
            iteration = 0

        logging.info(f'{iteration} iterations were completed.')


if __name__ == '__main__':
    main()
