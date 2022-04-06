import copy
import math
from math import floor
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
        self.selection_function = self.__tournament_selection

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
            gene = self.__get_smimolfromdb(mol_ids.split(','))
            individual = Chromosome(gene)
            current_population.append(individual)

        self.__make_docking()

        self.current_generation = current_population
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

    def __get_add_isomermutation(self, parent_mol, mol, uniq=False):
        """
        get random isomer for mutation and add it to db
        :param parent_mol:
        :param mol:
        :param uniq: bool. If True return None if molecule exists already in the db
        :return:
        """
        # get 1 prepared isomer
        data = grow.prep_data_for_insert(parent_mol, mol, n=self.n_mol,
                                         iteration=self.n_iteration,
                                         rtb=float('inf'), mw=float('inf'),
                                         logp=float('inf'), prefix=self.prefix,
                                         maxIsomers=1)
        if data:
            # check if mol is up to preset mw+100, rtb+2, logP+2. Otherwise save to db but don't use in the next generation
            mw_tec, rtb_tec, logp_tec = data[0][6], data[0][7], data[0][8]
            if mw_tec > self.mw + 100 or rtb_tec > self.rtb + 2 or logp_tec > self.logp + 2:
                return None

            self.n_mol += 1
            isomer_mol = Chem.MolFromSmiles(data[0][2])
            isomer_mol.SetProp('__smi', data[0][2])
            if data[0][14] is not None:
                isomer_mol.SetProp('protected_user_canon_ids', str(data[0][14]))

            # check if mol was generated previously and get its id
            molid_prev_iter = self.__get_terms4mol([isomer_mol], ['id'], add_arg='limit 1')
            if molid_prev_iter:
                if uniq:
                    return None
                mol_id = molid_prev_iter[0][0]
            else:
                mol_id = data[0][0]
                #add mol to db
                grow.insert_db(self._conn, data)

            isomer_mol.SetProp('_Name', str(mol_id))
            return isomer_mol
        else:
            return None

    def __get_terms4mol(self, mols, terms, add_arg=None):
        """
        get fitness terms from db
        :param mols:
        :param terms:
        :param add_arg: str. Example: limit 1
        :return: np.array has format like [(gene1_term1, gene1_term2..), (geneN_terms)]
        """
        cur = self._conn.cursor()
        terms_list = list(cur.execute(
            f"SELECT {', '.join(terms)} FROM mols WHERE smi IN ({','.join('?' * len(mols))}) {add_arg if add_arg is not None else ''}",
            [m.GetProp('__smi') for m in mols]))
        cur.close()
        return terms_list

    def __make_docking(self, score_only=False):
        """
        Protonate, make docking and update db
        """
        if self.protonation:
            grow.add_protonation(conn=self._conn)

        Docking.iter_docking(dbname=self.out_db, receptor_pdbqt_fname=self.protein_pdbqt,
                             protein_setup=self.protein_setup,
                             protonation=self.protonation, use_dask=self.use_dask, table_name='mols', ncpu=self.ncpu,
                             score_only=score_only)

        grow.update_db(self._conn, plif_ref=self.plif_list, plif_protein_fname=self.plif_protein, ncpu=self.ncpu)

    def __accept_mutation(self, ev_term='docking_score'):
        """
        rather accept good mutations than bad using sigmoid activation function
        :param ev_term:
        :return:
        """
        for n in range(1, len(self.current_generation)):
            individual = self.current_generation[n]
            for mutation_position, mutation in individual.mutation:
                mutated_member = individual.genes[mutation_position]
                terms = dict(self.__get_terms4mol([mutated_member, mutation], terms=['smi', ev_term]))
                activate_value = round(
                    self.__sigmoid((terms[mutated_member.GetProp('__smi')] - terms[mutation.GetProp('__smi')])), 2)
                # if can accept
                # TODO if mutation too good - better accept it? random until 0.8, or more iteration higher threshold
                if self.random.random() < activate_value:
                    if self.verbose:
                        sys.stdout.write(f'Accepted mutation activation value: {activate_value}\n')
                    self.current_generation[n].genes[mutation_position] = mutation

    def __renumber_chromosome_db(self):
        cur = self._conn.cursor()
        for n, individual in enumerate(self.current_generation):
            id_list = ','.join([m.GetProp('_Name') for m in individual.genes])
            cur.execute(
                fr"""INSERT OR REPLACE INTO zgenetics_iter (chromosome_id, chromosome_set) VAlUES({n},'{id_list}')""")
        self._conn.commit()
        cur.close()

    # Log info
    def __log_chromosome_db(self):
        cur = self._conn.cursor()
        for n, individual in enumerate(self.current_generation):
            id_list = ','.join([m.GetProp('_Name') for m in individual.genes])
            smi_list = ','.join([m.GetProp('__smi') for m in individual.genes])
            cur.execute(
                fr"""INSERT OR REPLACE INTO zgenetics_log (iteration, chromosome_id, chromosome_set, chromosome_smiset, fitness)
                                VAlUES({self.n_iteration}, {n}, '{id_list}', '{smi_list}', {individual.fitness})""")
        self._conn.commit()
        cur.close()

    def __crossover_function(self, parent_1, parent_2):
        """Crossover (mate) two parents to produce two children.
        :param parent_1: candidate solution representation (list)
        :param parent_2: candidate solution representation (list)
        :returns: tuple containing two children
        """
        index = self.random.randrange(1, len(parent_1))
        child_1 = parent_1[:index] + parent_2[index:]
        child_2 = parent_2[:index] + parent_1[index:]
        return child_1, child_2

    def __mutate_function(self, individual, max_attempt=10, **kwargs):
        """Mutate the bit of a random index in an individual."""
        mutate_index = self.random.randrange(len(individual))
        mutated_mol = Chem.AddHs(individual[mutate_index])
        if mutated_mol.HasProp('protected_user_canon_ids'):
            protected_ids = grow.get_atom_idxs_for_canon(mol=mutated_mol, canon_idxs=list(
                map(int, mutated_mol.GetProp('protected_user_canon_ids').split(','))))
        else:
            protected_ids = []
        for _ in range(max_attempt):
            res_mut = list(mutate_mol(mutated_mol, protected_ids=protected_ids, return_mol=True, max_replacements=1,
                                      ncores=self.ncpu, db_name=self.db_fragment, **kwargs))
            if res_mut:
                isomer_mut_mol = self.__get_add_isomermutation(parent_mol=mutated_mol, mol=res_mut[0][1], uniq=False)
                if isomer_mut_mol is not None:
                    return mutate_index, isomer_mut_mol

        return None

    def __random_selection(self, population):
        """Select and return a random member of the population."""
        return self.random.choice(population)

    def __tournament_selection(self, population):
        """Select a random number of individuals from the population and
        return the fittest member of them all.
        """
        if self.tournament_size == 0:
            self.tournament_size = 2
        members = self.random.sample(population, self.tournament_size)
        members.sort(
            key=attrgetter('fitness'), reverse=self.maximise_fitness)
        return members[0]

    def __create_individual(self, num_chromosome, max_attempt=10, **kwargs):
        """Create a candidate solution representation.
        :returns: candidate solution representation as a list
        """
        data = []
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
            while len(data) < self.max_gene_len:
                if n > self.max_gene_len * max_attempt:
                    break
                res_mut = list(mutate_mol(initial_mol, protected_ids=protected_ids,
                                          max_replacements=1, return_mol=True,
                                          db_name=self.db_fragment, **kwargs))
                isomer_mol = self.__get_add_isomermutation(parent_mol=initial_mol, mol=res_mut[0][1], uniq=True)
                if isomer_mol:
                    data.append(isomer_mol)
                n += 1
        else:
            sys.stderr.write('Initial population: Using input data\n')
            sys.stderr.flush()
            data = self.initial_data[num_chromosome * self.max_gene_len:num_chromosome * self.max_gene_len + self.max_gene_len]
        return data

    def __create_initial_population(self, **kwargs):
        """Create members of the first population randomly.
        """
        initial_population = []

        for n in range(self.population_size):
            genes = self.__create_individual(num_chromosome=n, **kwargs)
            individual = Chromosome(genes)
            initial_population.append(individual)
        self.current_generation = initial_population
        self.__renumber_chromosome_db()

    def calculate_population_fitness(self):
        """Calculate the fitness of every member of the given population using
        the supplied fitness_function.
        """
        for individual in self.current_generation:
            individual.fitness = self.fitness_function(individual.genes, self._conn)

        self.__log_chromosome_db()

    def rank_population(self):
        """Sort the population by fitness according to the order defined by
        maximise_fitness.
        """
        self.current_generation.sort(key=attrgetter('fitness'), reverse=self.maximise_fitness)

    def __create_new_population(self, **kwargs):
        """Create a new population using the genetic operators (selection,
        crossover, and mutation) supplied.
        """
        new_population = []

        if self.elitism:
            elite = copy.deepcopy(self.current_generation[0])
            elite.mutation = []
            new_population.append(elite)

        while len(new_population) < self.population_size:
            parent_1 = copy.deepcopy(self.selection_function(self.current_generation))
            parent_2 = copy.deepcopy(self.selection_function(self.current_generation))

            child_1, child_2 = parent_1, parent_2
            child_1.fitness, child_2.fitness = 0, 0
            child_1.mutation, child_2.mutation = [], []

            can_crossover = self.random.random() < self.crossover_probability
            can_mutate = self.random.random() < self.mutation_probability

            if can_crossover:
                child_1.genes, child_2.genes = self.__crossover_function(parent_1.genes, parent_2.genes)

            if can_mutate:
                part_mutated = round(self.random.random(), 1)
                # self.random.uniform(0.1,0.5)
                for n in range(round(part_mutated * len(child_1.genes))):
                    # or return (None, None) and filter it later
                    child1_mut = self.__mutate_function(child_1.genes, **kwargs)
                    child2_mut = self.__mutate_function(child_2.genes, **kwargs)
                    if child1_mut:
                        child_1.mutation.append(child1_mut)
                    if child2_mut:
                        child_2.mutation.append(child2_mut)

            new_population.append(child_1)
            if len(new_population) < self.population_size:
                new_population.append(child_2)

        self.__make_docking()
        self.current_generation = new_population
        self.__accept_mutation()
        self.__renumber_chromosome_db()

    def __create_first_generation(self, **kwargs):
        """Create the first population, calculate the population's fitness and
        rank the population by fitness according to the order specified.
        """
        cur = self._conn.cursor()
        initial_mol_ids = [i[0] for i in cur.execute(f"SELECT id FROM mols WHERE iteration = 0")]
        self.initial_data = self.__get_smimolfromdb(mol_ids=initial_mol_ids)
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
        self.n_iteration = 1
        self.calculate_genes_fitness()
        self.calculate_population_fitness()
        self.rank_population()

    def create_next_generation(self, **kwargs):
        """Create subsequent populations, calculate the population fitness and
        rank the population by fitness in the order specified.
        """
        self.__create_new_population(**kwargs)
        self.calculate_population_fitness()
        self.rank_population()
        if self.verbose:
            sys.stdout.write("Iteration: {0}. Fitness: {1}\n".format(self.n_iteration, self.best_individual()[0]))

    def run(self, **kwargs):
        '''
        :param kwargs: 
        :return: 
        '''
        if self.n_iteration == 0:
            self.__insert_random_starting_structures_to_db()
            self.__create_first_generation(**kwargs)

        for self.n_iteration in range(self.n_iteration + 1, self.generations + 1):
            self.create_next_generation(**kwargs)

    def __get_random_set(self, input_list):
        n_chosen_mols = self.population_size * self.max_gene_len
        n_input_mols = len(input_list)
        if n_input_mols > n_chosen_mols:
            n_random_idxs = self.random.sample(range(n_input_mols), n_chosen_mols)
            return [input_list[n] for n in n_random_idxs]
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
            raise ValueError('input file with fragments has unrecognizable extension. '
                             'Only SMI, SMILES and SDF are allowed.')
        if len(input_list) > 1:
            random_set = self.__get_random_set(input_list)
            with tempfile.NamedTemporaryFile(suffix=input_suffix, mode='w', encoding='utf-8') as tmp:
                if input_suffix in ['.smi', 'smiles']:
                    tmp.writelines(['\n'.join(random_set)])
                elif input_suffix == '.sdf':
                    writer = Chem.SDWriter(tmp.name)
                    for m in random_set:
                        writer.write(m)
                    writer.close()
                grow.insert_starting_structures_to_db(tmp.name, self.out_db, self.prefix)
        else:
            grow.insert_starting_structures_to_db(self.fname, self.out_db, self.prefix)

    def best_individual(self):
        """Return the individual with the best fitness in the current
        generation.
        """
        best = self.current_generation[0]
        return best.fitness, best.genes

    def last_generation(self):
        """Return members of the last generation as a generator function."""
        return ((member.fitness, member.genes) for member
                in self.current_generation)


class Chromosome(object):
    """ Chromosome class that encapsulates an individual's fitness and solution
    representation.
    """

    def __init__(self, genes):
        """Initialise the Chromosome."""
        self.genes = genes
        self.fitness = 0
        self.mutation = []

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
