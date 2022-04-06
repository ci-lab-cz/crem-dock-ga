import copy
import math
from math import floor
from multiprocessing import Pool
import random as rand
import sqlite3
import os
import sys
import tempfile
from operator import attrgetter

import numpy as np
from crem.crem import mutate_mol
from rdkit.Chem import AllChem
from rdkit import Chem
from rdkit.Chem import DataStructs
import time
import grow
from scripts import Docking


class GeneticAlgorithm(object):
    def __init__(self, source_fname, out_dbname, crem_dbname, fitness_function, fitness_gene_function,
                 protein_pdbqt, protein_setup, mw=450, rmsd=2, rtb=4, logp=6, use_dask=False,
                 population_size=50, iterations=10, crossover_probability=0.8,
                 mutation_probability=0.05, elitism=True, maximise_fitness=True, max_chromosome_size=5,
                 protonation=True, plif_list=None, plif_protein=None, plif_cutoff=1, prefix=None,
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
        :param max_chromosome_size: int max length of the each chromosome
        :param protonation: bool
        :param random seed: int. defaults to None
        """

        self.initial_data = None
        self.fname = source_fname
        self.db_fragment = crem_dbname
        self.out_db = out_dbname

        self._conn = sqlite3.connect(out_dbname)

        self.population_size = population_size
        self.generations = iterations
        self.crossover_probability = crossover_probability
        self.mutation_probability = mutation_probability
        self.elitism = elitism
        self.maximise_fitness = maximise_fitness
        self.verbose = verbose
        self.max_gene_len = max_chromosome_size
        # seed random number generator
        self.random = rand.Random(seed)
        self.current_population = []
        self.n_iteration = None
        self.n_mol = 0

        self.tournament_size = self.population_size // 10

        self.protein_pdbqt = protein_pdbqt
        self.protein_setup = protein_setup
        self.mw = mw
        self.rmsd = rmsd
        self.rtb = rtb
        self.logp = logp

        self.protonation = protonation
        self.plif_list = plif_list
        self.plif_protein = plif_protein
        self.plif_cutoff = plif_cutoff
        self.use_dask = use_dask
        self.prefix = prefix
        self.ncpu = ncpu

        self.fitness_function = fitness_function
        self.fitness_gene_function = fitness_gene_function

    def restore_chromosomes_fromdb(self):
        cur = self._conn.cursor()
        res = list(cur.execute("SELECT * FROM zgenetics_iter"))
        current_population = []

        for n_chrom, mol_ids in res:
            genes = self.__get_mol_from_db(mol_ids.split(','))
            chromosome = Chromosome(genes)
            current_population.append(chromosome)

        self.current_population = current_population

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

        self.__make_docking()
        self.calculate_genes_fitness()
        self.calculate_population_fitness()
        self.rank_population()

    @staticmethod
    def __sigmoid(x, midpoint=0):
        """
        sigmoid activation function
        :param x:
        :return: sigmoid(x)
        """
        return 1 / (1 + math.exp(-1*(x-midpoint)))

    def __get_mol_from_db(self, mol_ids):
        cur = self._conn.cursor()
        sql = f'SELECT id, smi, protected_user_canon_ids, mw FROM mols WHERE id IN ({",".join("?" * len(mol_ids))})'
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
            if items[2] is not None:
                m.SetProp('protected_user_canon_ids', items[2])
            m = Chem.AddHs(m)
            mols.append(m)
        cur.close()
        return mols

    def __get_prepared_isomermutation(self, parent_mol, mol):
        """
        get random isomer for mutation and add it to db
        :param parent_mol:
        :param mol:
        :param uniq: bool. If True return None if molecule exists already in the db
        :return:
        """
        # get 1 prepared isomer
        # data = grow.prep_data_for_insert(parent_mol, mol, n=self.n_mol,
        #                                  iteration=self.n_iteration,
        #                                  rtb=float('inf'), mw=float('inf'),
        #                                  logp=float('inf'), prefix=self.prefix,
        #                                  maxIsomers=1)
        mol_mw, mol_rtb, mol_logp, mol_qed, mol_tpsa, fcsp3_bm = grow.calc_properties(mol)

        if mol_mw <= self.mw + 100 or mol_rtb <= self.rtb + 2 or mol_logp <= self.logp + 2:
            isomers = grow.get_isomers(mol, maxIsomers=1)
            for i, m in enumerate(isomers):
                smi = Chem.MolToSmiles(Chem.RemoveHs(m), isomericSmiles=True)
                m = Chem.AddHs(m)
                m.SetProp('__smi', smi)
                m.SetDoubleProp('__mw', mol_mw)
                # search by smi because mol_id can be different but not smi
                # save canonical protected atom ids because we store mols as SMILES and lost original atom enumeraion
                child_protected_canon_user_id = None
                if parent_mol.HasProp('protected_user_canon_ids'):
                    parent_protected_user_ids = grow.get_atom_idxs_for_canon(parent_mol, list(
                        map(int, parent_mol.GetProp('protected_user_canon_ids').split(','))))
                    child_protected_user_id = grow.get_child_protected_atom_ids(m, parent_protected_user_ids)
                    child_protected_canon_user_id = ','.join(
                        map(str, grow.get_canon_for_atom_idx(m, child_protected_user_id)))
                if child_protected_canon_user_id:
                    m.SetProp('protected_user_canon_ids', str(child_protected_canon_user_id))

                data = [None, self.n_iteration, smi, None,
                       parent_mol.GetProp('_Name'), None, mol_mw, mol_rtb, mol_logp, mol_qed, mol_tpsa, fcsp3_bm, None,
                       None, None, None, child_protected_canon_user_id, None, None]
                return m, data
        else:
            return None

    def __get_terms_for_mols(self, mols, terms, add_arg=None):
        """
        get fitness terms from db
        :param mols:
        :param terms:
        :param add_arg: str. Example: limit 1
        :return: [(gene1_term1, gene1_term2..), (geneN_terms)]
        """
        cur = self._conn.cursor()
        terms_list = list(cur.execute(
            f"SELECT {', '.join(terms)} FROM mols WHERE smi IN ({','.join('?' * len(mols))}) {add_arg if add_arg is not None else ''}",
            [m.GetProp('__smi') for m in mols]))
        cur.close()
        return terms_list

    def __update_gene_fitness(self):
        cur = self._conn
        iteration = list(cur.execute("SELECT max(iteration) FROM mols"))[0][0] + 1
        mol_ids = grow.get_docked_mol_ids(self._conn, iteration)
        mols = self.__get_mol_from_db(mol_ids)
        for m in mols:
            mol_id = m.GetProp('_Name')
            gene_fitness = round(self.fitness_gene_function(m, self._conn),3)
            cur.execute(f"""UPDATE mols
                               SET 
                                   mol_fitness = ? 
                               WHERE
                                   id = ?
                            """, (gene_fitness, mol_id))
        self._conn.commit()

    def __make_docking(self, score_only=False):
        """
        Protonate, make docking and update db
        """
        if self.protonation:
            grow.add_protonation(conn=self._conn)
        t = time.time()
        Docking.iter_docking(dbname=self.out_db, receptor_pdbqt_fname=self.protein_pdbqt,
                             protein_setup=self.protein_setup,
                             protonation=self.protonation, use_dask=self.use_dask, table_name='mols', ncpu=self.ncpu,
                             score_only=score_only)
        sys.stderr.write(f'TIME Docking step  iter{self.n_iteration}: {round(time.time() - t, 3)} sec \n')
        sys.stderr.flush()
        # remove mols which cannot be docked
        cur = self._conn.cursor()
        t = time.time()
        id_failed_docking = [i[0] for i in cur.execute(f"SELECT id FROM mols WHERE iteration = {self.n_iteration} AND docking_score IS NULL")]
        cur.close()
        if id_failed_docking:
            sys.stderr.write(f'Warning. There are molecules which cannot be docked: {", ".join(id_failed_docking)} on the {self.n_iteration} iteration.'
                             f'They will be replaced by random mol from the current chromosome.\n')
            sys.stderr.flush()
            for chromosome in self.current_population:
                for idx, gene in enumerate(chromosome.genes):
                    if gene.GetProp('_Name') in id_failed_docking:
                        random_dupl_gene_idx = idx
                        while random_dupl_gene_idx == idx:
                            random_dupl_gene_idx = self.random.randrange(len(chromosome.genes))
                        chromosome.genes[idx] = chromosome.genes[random_dupl_gene_idx]

        sys.stderr.write(f'TIME Failed docking checking  iter{self.n_iteration}: {round(time.time() - t, 3)} sec \n')
        sys.stderr.flush()

        t = time.time()
        grow.update_db(self._conn, plif_ref=self.plif_list, plif_protein_fname=self.plif_protein, ncpu=self.ncpu)
        sys.stderr.write(f'TIME update db plif rmsd step  iter{self.n_iteration}: {round(time.time() - t, 3)} sec \n')
        sys.stderr.flush()
        t = time.time()
        self.__update_gene_fitness()
        sys.stderr.write(f'TIME update gene fitness  iter{self.n_iteration}: {round(time.time() - t, 3)} sec \n')
        sys.stderr.flush()

    def __accept_mutation(self, ev_term='docking_score'):
        """
        rather accept good mutations than bad using sigmoid activation function
        :param ev_term:
        :return:
        """
        for n in range(len(self.current_population)):
            chromosome = self.current_population[n]
            for mutation_position, mutation in chromosome.mutation:
                mutated_member = chromosome.genes[mutation_position]
                terms = dict(self.__get_terms_for_mols([mutated_member, mutation], terms=['id', ev_term]))
                if mutation.GetProp('_Name') not in terms.keys():
                    # update mol_id if mutation was obtain on the previous iter
                    id_term = self.__get_terms_for_mols([mutation], terms=['id'])
                    mutation.SetProp('_Name', id_term[0][0])
                if terms[mutation.GetProp('_Name')] is None:
                    continue
                activate_value = round(self.__sigmoid((terms[mutated_member.GetProp('_Name')] - terms[mutation.GetProp('_Name')])), 2)
                # if can accept
                # TODO if mutation too good - better accept it? random until 0.8, or more iteration higher threshold
                # if better accept always > 0.5 (sigmoid scaling)
                if activate_value > 0.5 or self.random.random() < activate_value:
                    if self.verbose:
                        sys.stdout.write(f'Accepted mutation activation value: {activate_value}\n')
                    # calculate gene Fitness
                    mutation.SetDoubleProp('_Fitness', self.fitness_gene_function(mutation, self._conn))
                    self.current_population[n].genes[mutation_position] = mutation

    def __update_last_iter_db(self):
        cur = self._conn.cursor()
        for n, chromosome in enumerate(self.current_population):
            id_list = ','.join([m.GetProp('_Name') for m in chromosome.genes])
            cur.execute(
                f"""INSERT OR REPLACE INTO zgenetics_iter (chromosome_id, chromosome_set) VAlUES({n},'{id_list}')""")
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
        crossover_random_part = round(self.random.uniform(0, self.crossover_probability)*min(len(parent_1), len(parent_2)))
        print(crossover_random_part)
        idxs_random_child1 = self.random.sample(range(len(parent_1)), crossover_random_part)
        idxs_random_child2 = self.random.sample(range(len(parent_2)), crossover_random_part)
        child1, child2 = parent_1, parent_2
        for id1, id2 in zip(idxs_random_child1, idxs_random_child2):
            child1[id2], child2[id1] = parent_2[id2], parent_1[id1]

        # index = self.random.randrange(1, len(parent_1))`
        # child_1 = parent_1[:index] + parent_2[index:]
        # child_2 = parent_2[:index] + parent_1[index:]
        return child1, child2

    def __get_dynamic_max_size_for_mutation(self, mol_fitness):
        if mol_fitness < 0.1: return 15
        if mol_fitness < 0.2: return 13
        if mol_fitness < 0.3: return 11
        if mol_fitness < 0.4: return 10
        if mol_fitness < 0.5: return 8
        if mol_fitness < 0.6: return 6
        if mol_fitness < 0.7: return 4
        if mol_fitness < 0.8: return 3
        if mol_fitness > 0.8: return 2

    def __get_optim_max_inc(self, mol, max_inc=2):
        diff = self.mw - mol.GetDoubleProp('__mw')
        return max(min(floor(diff / 14), max_inc), 0)  # will get an integer in the range from 0 to some number which is not larger than input max_inc

    #log_sparse
    def __get_mutated_mol(self, mol, batch_size=10, **kwargs):
        '''
        mutate mol
        :param mol:
        :param max_attempt:
        :param batch_size: int
        :param kwargs:
        :return:
        '''
        mutated_mol = Chem.AddHs(mol)
        if mutated_mol.HasProp('protected_user_canon_ids'):
            protected_ids = grow.get_atom_idxs_for_canon(mol=mutated_mol, canon_idxs=list(
                map(int, mutated_mol.GetProp('protected_user_canon_ids').split(','))))
        else:
            protected_ids = []
        max_size = self.__get_dynamic_max_size_for_mutation(mutated_mol.GetDoubleProp('_Fitness'))
        max_inc = self.__get_optim_max_inc(mutated_mol)
        res_mut_list = list(mutate_mol(mutated_mol, protected_ids=protected_ids, return_mol=True, max_replacements=batch_size, max_size=max_size,
                                  ncores=1, db_name=self.db_fragment, min_inc=-4, max_inc=max_inc, replace_cycles=False, **kwargs))
        for n, res_mut in enumerate(res_mut_list, 1):
            if res_mut:
                res = self.__get_prepared_isomermutation(parent_mol=mutated_mol, mol=res_mut[1])
                if res is not None:
                    isomer_mut_mol, prepared_data = res
                    sys.stderr.write(f'Return successful mutation from the {n} time. iter{self.n_iteration}\n')
                    return isomer_mut_mol, prepared_data
        return None

    def __random_selection(self, population):
        """Select and return a random member of the population."""
        return self.random.choice(population)

    def selection_function(self, population):
        """Select a random number of chromosomes from the population and
        return the fittest member of them all.
        """
        if self.tournament_size == 0:
            self.tournament_size = 2
        members = self.random.sample(population, self.tournament_size)
        members.sort(
            key=attrgetter('fitness'), reverse=self.maximise_fitness)
        return members[0]

    def __create_chromosome(self, id_chromosome, max_attempt=10, **kwargs):
        """Create a candidate solution representation.
        :returns: candidate solution representation as a list
        """
        chromosome_data, prepared_data_to_db_list = [], []
        if len(self.initial_data) == 1:
            sys.stderr.write('Initial population: Using mutated input data\n')
            sys.stderr.flush()
            initial_mol = self.initial_data[0]
            if initial_mol.HasProp('protected_user_canon_ids'):
                protected_ids = grow.get_atom_idxs_for_canon(mol=initial_mol, canon_idxs=list(
                    map(int, initial_mol.GetProp('protected_user_canon_ids').split(','))))
            else:
                protected_ids = []
            n = 0
            while len(chromosome_data) < self.max_gene_len:
                if n > self.max_gene_len * max_attempt:
                    break
                res_mut = list(mutate_mol(initial_mol, protected_ids=protected_ids,
                                          max_replacements=1, return_mol=True,
                                          db_name=self.db_fragment, replace_cycles=True, **kwargs))
                res = self.__get_prepared_isomermutation(parent_mol=initial_mol, mol=res_mut[0][1])
                if res:
                    isomer_mol, prepared_data = res
                    chromosome_data.append(isomer_mol)
                    prepared_data_to_db_list.append(prepared_data)
                n += 1
            grow.insert_db(self._conn, prepared_data_to_db_list)
        else:
            sys.stderr.write('Initial population: Using input data\n')
            sys.stderr.flush()
            chromosome_data = self.initial_data[id_chromosome * self.max_gene_len:id_chromosome * self.max_gene_len + self.max_gene_len]
        return chromosome_data

    def __create_initial_population(self, **kwargs):
        """Create members of the first population randomly.
        """
        initial_population = []

        for n in range(self.population_size):
            genes = self.__create_chromosome(id_chromosome=n, **kwargs)
            chromosome = Chromosome(genes)
            initial_population.append(chromosome)
        self.current_population = initial_population

    def calculate_genes_fitness(self):
        """Calculate the fitness of every gene of the each chromosome for the current population using
        the supplied fitness_gene_function.
        """
        for chromosome in self.current_population:
            for gene in chromosome.genes:
                if not gene.HasProp('_Fitness'):
                    gene.SetDoubleProp('_Fitness', self.fitness_gene_function(gene, self._conn))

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

    def fill_new_chromosome(self,_, **kwargs):
        parent_1 = copy.deepcopy(self.selection_function(self.current_population))
        parent_2 = copy.deepcopy(self.selection_function(self.current_population))

        child_1, child_2 = parent_1, parent_2
        child_1.fitness, child_2.fitness = 0, 0
        child_1.mutation, child_2.mutation = [], []

        child_1.genes, child_2.genes = self.__crossover_function(parent_1.genes, parent_2.genes)

        prepared_data_to_db_child1_list = []
        prepared_data_to_db_child2_list = []

        for idx in range(len(child_1.genes)):
            if round(self.random.random(), 3) < self.mutation_probability:
                res = self.__get_mutated_mol(child_1.genes[idx], **kwargs)
                if res:
                    child_1_mut, prepared_data = res
                    prepared_data_to_db_child1_list.append(prepared_data)
                    child_1.mutation.append((idx, child_1_mut))

        for idx in range(len(child_2.genes)):
                if round(self.random.random(), 3) < self.mutation_probability:
                    res = self.__get_mutated_mol(child_2.genes[idx], **kwargs)
                    if res:
                        child_2_mut, prepared_data = res
                        prepared_data_to_db_child2_list.append(prepared_data)
                        child_2.mutation.append((idx, child_2_mut))

        return child_1, child_2, prepared_data_to_db_child1_list, prepared_data_to_db_child2_list


    def __create_new_population(self, **kwargs):
        """Create a new population using the genetic operators (selection,
        crossover, and mutation) supplied.
        """
        t1 = time.time()
        new_population = []
        prepared_data_to_db_list = []
        repeat_mutate = math.ceil((self.population_size if not self.elitism else self.population_size - 1) / 2)

        if self.elitism:
            elite = copy.deepcopy(self.current_population[0])
            elite.mutation = []
            new_population.append(elite)
        # sqlite3 connection cannot be pass to multiple pool
        self._conn.close()
        self._conn = None

        p = Pool(self.ncpu)
        for child1, child2, prepared_data_child1, prepared_data_child2 in p.imap(self.fill_new_chromosome, range(repeat_mutate)):
            for n, child_mutation in enumerate(child1.mutation):
                mol_id = str(self.n_iteration).zfill(3) + '-' + str(self.n_mol).zfill(6) + '-' + str(0).zfill(2)
                if self.prefix:
                    mol_id = f'{self.prefix}-{mol_id}'
                child1.mutation[n][1].SetProp('_Name', mol_id)
                prepared_data_child1[n][0] = mol_id
                self.n_mol += 1
            new_population.append(child1)
            prepared_data_to_db_list.extend(prepared_data_child1)

            if len(new_population) < self.population_size:
                for n, child_mutation in enumerate(child2.mutation):
                    mol_id = str(self.n_iteration).zfill(3) + '-' + str(self.n_mol).zfill(6) + '-' + str(0).zfill(2)
                    if self.prefix:
                        mol_id = f'{self.prefix}-{mol_id}'
                    child2.mutation[n][1].SetProp('_Name', mol_id)
                    prepared_data_child2[n][0] = mol_id
                    prepared_data_to_db_list.extend(prepared_data_child2)
                    self.n_mol += 1
                new_population.append(child2)
                prepared_data_to_db_list.extend(prepared_data_child2)


        p.close()
        self._conn = sqlite3.connect(self.out_db)

        grow.insert_db(self._conn, prepared_data_to_db_list)
        sys.stderr.write(f'TIME fill new_population iter{self.n_iteration}: {round(time.time() - t1, 3)} sec\n')
        t1 = time.time()
        self.__make_docking()
        sys.stderr.write(f'TIME docking iter{self.n_iteration}: {round(time.time() - t1, 3)} sec\n')
        self.current_population = new_population
        t1 = time.time()
        self.__accept_mutation()
        sys.stderr.write(f'TIME accept mutation iter{self.n_iteration}: {round(time.time() - t1, 3)} sec\n')
        t1 = time.time()
        self.__update_last_iter_db()
        sys.stderr.write(f'TIME update db rmsd iter{self.n_iteration}: {round(time.time() - t1, 3)} sec\n')
        sys.stderr.flush()

    def __create_first_generation(self, **kwargs):
        """Create the first population, calculate the population's fitness and
        rank the population by fitness according to the order specified.
        """
        cur = self._conn.cursor()
        initial_mol_ids = [i[0] for i in cur.execute(f"SELECT id FROM mols WHERE iteration = 0")]
        self.initial_data = self.__get_mol_from_db(mol_ids=initial_mol_ids)
        if len(self.initial_data) > 1:
            random_idxs = list(range(len(self.initial_data)))
            while len(random_idxs) < self.population_size * self.max_gene_len:
                random_idxs.append(self.random.randrange(len(self.initial_data)))
            self.random.shuffle(random_idxs)
            self.initial_data = list(np.array(self.initial_data)[random_idxs])

        self.__create_initial_population(**kwargs)
        if self.fname.lower().endswith('.sdf'):
            self.__make_docking(score_only=True)

        # in case if single molecule from sdf or smiles were provided - initial molecules were obtained by mutation procedure and should be docked properly
        self.__make_docking()
        self.__update_last_iter_db()
        self.n_iteration = 1
        self.calculate_genes_fitness()
        self.calculate_population_fitness()
        self.rank_population()

    def create_next_generation(self, **kwargs):
        """Create subsequent populations, calculate the population fitness and
        rank the population by fitness in the order specified.
        """
        t1=time.time()
        self.__create_new_population(**kwargs)
        sys.stderr.write(f'TIME create_new_population iter{self.n_iteration}: {round(time.time()-t1, 3)} sec\n')
        t1 = time.time()
        self.calculate_population_fitness()
        sys.stderr.write(f'TIME calculate fitness iter{self.n_iteration}: {round(time.time() - t1, 3)} sec\n')
        t1 = time.time()
        self.rank_population()
        sys.stderr.write(f'TIME rank fitness iter{self.n_iteration}: {round(time.time() - t1, 3)} sec\n')
        sys.stderr.flush()
        if self.verbose:
            sys.stdout.write("Iteration: {0}. Fitness: {1}\n".format(self.n_iteration, self.best_chromosome()[0]))
            sys.stderr.flush()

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
            t = time.time()
            self.__insert_random_starting_structures_to_db()
            self.__create_first_generation(**kwargs)
            sys.stderr.write(f'TIME initial iteration iter{self.n_iteration}: {round(time.time() - t, 3)} sec\n')
            sys.stderr.flush()

        for self.n_iteration in range(self.n_iteration + 1, self.generations + 1):
            t = time.time()
            self.create_next_generation(**kwargs)
            sys.stderr.write(f'TIME finish iteration iter{self.n_iteration}: {round(time.time()-t, 3)} sec\n')
            sys.stderr.flush()

    def __get_random_set(self, input_list):
        n_chosen_mols = self.population_size * self.max_gene_len
        n_input_mols = len(input_list)
        if n_input_mols > n_chosen_mols:
            return list(self.random.sample(input_list, n_chosen_mols))
        else:
            return input_list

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
                with tempfile.NamedTemporaryFile(suffix=input_suffix, dir=os.path.dirname(self.out_db), mode='w', encoding='utf-8', delete=False) as tmp:
                    if input_suffix in ['.smi', 'smiles']:
                        tmp.writelines([''.join(random_set)])
                    elif input_suffix == '.sdf':
                        writer = Chem.SDWriter(tmp.name)
                        for m in random_set:
                            writer.write(m)
                        writer.close()

                grow.insert_starting_structures_to_db(tmp.name, self.out_db, self.prefix)
            finally:
                os.remove(tmp.name)
        else:
            grow.insert_starting_structures_to_db(self.fname, self.out_db, self.prefix)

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
        self.mutation = [] # list of the tuples (mutate_index, mutated_mol)

    def __repr__(self):
        """Return initialised Chromosome representation in human readable form.
        """
        return repr((self.fitness, self.genes))


def fitness_gene(gene, conn):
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
    #
    def logistic_func(x, k=1.0, midpoint=0.0):
        """
        sigmoid activation function
        :param x:
        :return: sigmoid(x)
        """
        y = round(1 / (1 + math.exp(-k * (x - midpoint))),3)
        if y > 0:
            return y
        else:
            return 0.0000001

    terms = ['docking_score', 'mw', 'logp', 'rtb', 'tpsa', 'fcsp3_bm']
    cur = conn.cursor()
    terms = list(cur.execute(f"SELECT {', '.join(terms)} FROM mols WHERE id = '{gene.GetProp('_Name')}'"))[0]

    # -10
    # docking_score_scaled = logistic_func(terms[0], k=-4, midpoint=-9)
    # docking_score_scaled = logistic_func(terms[0], k=-3, midpoint=-9.3)
    docking_score_scaled = logistic_func(terms[0], k=-7, midpoint=-9.5)
    # 400 -500
    mw_scaled = logistic_func(terms[1], k=-0.05, midpoint=450)
    # 3-4
    logP_scaled = logistic_func(terms[2], k=-9, midpoint=3.5)
    # 7-10
    RTB_scaled = logistic_func(terms[3], k=-3, midpoint=8.5)
    # 120-140
    tpsa_scaled = logistic_func(terms[4], k=-0.45, midpoint=130)
    # 0.3-0.2
    fcsp3_bm_scaled = logistic_func(terms[5], k=100, midpoint=0.25)
    # sys.stdout.write(f'Gene fitness:{gene.GetProp("_Name")} {docking_score_scaled} {mw_scaled} {logP_scaled} {RTB_scaled} {tpsa_scaled} {fcsp3_bm_scaled}\n')

    fitness = pow(docking_score_scaled *mw_scaled * logP_scaled * RTB_scaled * tpsa_scaled * fcsp3_bm_scaled, 1/6)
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
        fps = [AllChem.GetMorganFingerprint(m,2) for m in mols]
        sim_values = []
        for n in range(len(fps) - 1):
            sim_values.extend(DataStructs.BulkTanimotoSimilarity(fps[n], fps[n + 1:]))
        diversity_values = [1-i for i in sim_values]
        return round(np.median(diversity_values), 3)

    # median_fitness_genes = np.median([float(i.GetProp('_Fitness')) for i in genes])
    mean_fitness_genes = np.mean([float(i.GetProp('_Fitness')) for i in genes])
    median_diversity = calc_median_diversity(genes)

    # return round(pow(mean_fitness_genes*mean_fitness_genes * median_diversity, 1/3), 3)
    return round(mean_fitness_genes, 3)
