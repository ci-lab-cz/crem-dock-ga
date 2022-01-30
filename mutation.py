import random
import copy
from operator import attrgetter
from crem.crem import mutate_mol
from rdkit import Chem
from rdkit.Chem.Descriptors import MolWt
import grow
import sqlite3
from scripts import Docking, plif
from collections import OrderedDict
import numpy as np


class GeneticAlgorithm(object):
    def __init__(self, initial_data, out_db, db_name,
                 protein_pdbqt, protein_setup, mw=450, rmsd=0.2, rtb=4, logp=6, use_dask=False,
                 population_size=50, generations=10, crossover_probability=0.8,
                 mutation_probability=0.9, elitism=True, maximise_fitness=False, max_gene_len=5,
                 protonation=True, plif_list=None, plif_protein=None, plif_cutoff=1, prefix=None,
                 ncpu=1, verbose=False, random_state=None):
        """Instantiate the Genetic Algorithm.
        :param initial_data: input data to the Genetic Algorithm
        :type initial_data: list of objects
        :param db_name: path to DB file with fragment replacements
        :param int population_size: size of population
        :param int generations: number of generations to evolve
        :param float crossover_probability: probability of crossover operation
        :param float mutation_probability: probability of mutation operation
        :param bool etilism: always copy the best fitted chromosome to the new population
         (replace first random chromosome in the new population)
        :param bool maximise_fitness
        :param int max_gene_len max length of the each gene
        :param protonation
        :param int: random seed. defaults to None
        """

        self.initial_data = initial_data
        self.db_fragment = db_name
        self.out_db = out_db

        self.population_size = population_size
        self.generations = generations
        self.crossover_probability = crossover_probability
        self.mutation_probability = mutation_probability
        self.elitism = elitism
        self.maximise_fitness = maximise_fitness
        self.verbose = verbose
        self.max_gene_len = max_gene_len
        # seed random number generator
        self.random = random.Random(random_state)
        self.current_generation = []
        self.n_iteration = 0
        self.n_mol = 0

        self.tournament_size = self.population_size // 10
        self.selection_function = self.tournament_selection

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
        self._conn = sqlite3.connect(out_db)

        self.fitness_equation = OrderedDict({'mw': 0.1, 'rtb': 0.1, 'docking_score': -0.5, 'rmsd': 0.3})


    def fitness_function(self, genes):
        # [(gene1_term1, gene1_term2..), (geneN_terms)]
        terms_genes_list = np.array(self._get_terms4mol(genes))
        sum_terms = terms_genes_list.sum(axis=0)
        fitness_score = sum([v*sum_terms[n] for n, v in enumerate(self.fitness_equation.values())])
        return fitness_score

    def _add_isomermutation(self, data):
        # split into 2 func for clean code (optimal merge add and get)
        grow.insert_db(self._conn, data)


    def get_isomermutation(self, parent_mol, mol):
        # get 1 isomer and save it to chromosome
        #TODO why iteration -1 in protonation function
        data = grow.prep_data_for_insert(parent_mol, mol, n=self.n_mol, iteration=self.n_iteration,
                                         rtb=self.rtb, mw=self.mw, logp=self.logp, prefix=self.prefix, maxIsomers=1)
        if data:
            self.n_mol += 1
            isomer_mol = Chem.MolFromSmiles(data[0][2])
            isomer_mol.SetProp('_Name', str(data[0][0]))
            self._add_isomermutation(data)
            return isomer_mol
        else:
            return None


    def _get_terms4mol(self, mols):
        cur = self._conn.cursor()
        print(mols)
        terms_list = list(cur.execute(f"SELECT {', '.join(self.fitness_equation.keys())} FROM mols WHERE smi IN ({','.join('?' * len(mols))})",
                                      [Chem.MolToSmiles(Chem.RemoveHs(m), isomericSmiles=True) for m in mols]))
        cur.close()
        return terms_list


    def _make_docking(self):
        if self.protonation:
            grow.add_protonation(conn=self._conn)

        Docking.iter_docking(dbname=self.out_db, receptor_pdbqt_fname=self.protein_pdbqt, protein_setup=self.protein_setup,
                             protonation=self.protonation, use_dask=self.use_dask, table_name='mols', ncpu=self.ncpu)

        grow.update_db(self._conn, plif_ref=self.plif_list, plif_protein_fname=self.plif_protein, ncpu=self.ncpu)


    def _accept_mutation(self, new_population):
        for individual in new_population:
            for gene in individual.genes:
                pass

    def create_individual(self, **kwargs):
        """Create a candidate solution representation.
        e.g. for a bit array representation:
        :param seed_data: input data to the Genetic Algorithm
        :type seed_data: list of objects
        :returns: candidate solution representation as a list
        """
        data = []
        for res_mut in mutate_mol(self.initial_data, max_replacements=self.max_gene_len, return_mol=True,
                            db_name=self.db_fragment, **kwargs):
            data.append(self.get_isomermutation(parent_mol=self.initial_data, mol=res_mut[1]))

        return data


    def crossover_function(self, parent_1, parent_2):
        """Crossover (mate) two parents to produce two children.
        :param parent_1: candidate solution representation (list)
        :param parent_2: candidate solution representation (list)
        :returns: tuple containing two children
        """
        index = self.random.randrange(1, len(parent_1))
        child_1 = parent_1[:index] + parent_2[index:]
        child_2 = parent_2[:index] + parent_1[index:]
        return child_1, child_2

    def mutate_function(self, individual, **kwargs):
        """Reverse the bit of a random index in an individual."""
        # todo generate a set and choose the best molecule from child - option and ?
        mutate_index = self.random.randrange(len(individual))
        res_mut = list(mutate_mol(individual[mutate_index], return_mol=True, max_replacements=1,
                                  db_name=self.db_fragment, **kwargs))
        if res_mut:
            isomer_mut_mol = self.get_isomermutation(parent_mol=individual[mutate_index], mol=res_mut[0][1])
            if isomer_mut_mol is not None:
                return mutate_index, isomer_mut_mol

        return None, None
        #     individual[mutate_index] = res_mut[0][1]


    def random_selection(self, population):
        """Select and return a random member of the population."""
        return self.random.choice(population)

    def tournament_selection(self, population):
        """Select a random number of individuals from the population and
        return the fittest member of them all.
        """
        if self.tournament_size == 0:
            self.tournament_size = 2
        members = self.random.sample(population, self.tournament_size)
        members.sort(
            key=attrgetter('fitness'), reverse=self.maximise_fitness)
        return members[0]

    def create_initial_population(self, **kwargs):
        """Create members of the first population randomly.
        """
        initial_population = []
        for _ in range(self.population_size):
            gene = self.create_individual(**kwargs)
            individual = Chromosome(gene)
            initial_population.append(individual)
        self.current_generation = initial_population

    def calculate_population_fitness(self):
        """Calculate the fitness of every member of the given population using
        the supplied fitness_function.
        """
        for individual in self.current_generation:
            individual.fitness = self.fitness_function(individual.genes)


    def rank_population(self):
        """Sort the population by fitness according to the order defined by
        maximise_fitness.
        """
        self.current_generation.sort(
            key=attrgetter('fitness'), reverse=self.maximise_fitness)

    def create_new_population(self, **kwargs):
        """Create a new population using the genetic operators (selection,
        crossover, and mutation) supplied.
        """
        new_population = []
        elite = copy.deepcopy(self.current_generation[0])
        selection = self.selection_function

        while len(new_population) < self.population_size:
            parent_1 = copy.deepcopy(selection(self.current_generation))
            parent_2 = copy.deepcopy(selection(self.current_generation))

            child_1, child_2 = parent_1, parent_2
            child_1.fitness, child_2.fitness = 0, 0

            can_crossover = self.random.random() < self.crossover_probability
            can_mutate = self.random.random() < self.mutation_probability

            if can_crossover:
                child_1.genes, child_2.genes = self.crossover_function(
                    parent_1.genes, parent_2.genes)

            if can_mutate:
                child_1.mut_position, child_1.mutation = self.mutate_function(child_1.genes, **kwargs)
                child_2.mut_position, child_2.mutation = self.mutate_function(child_2.genes, **kwargs)

            new_population.append(child_1)
            if len(new_population) < self.population_size:
                new_population.append(child_2)

        if self.elitism:
            new_population[0] = elite

        self._make_docking()
        self._accept_mutation(new_population)
        self.current_generation = new_population

    def create_first_generation(self, **kwargs):
        """Create the first population, calculate the population's fitness and
        rank the population by fitness according to the order specified.
        """
        # dock init data
        self._make_docking()

        self.n_iteration = 1
        self.create_initial_population(**kwargs)
        self._make_docking()

        self.calculate_population_fitness()
        self.rank_population()

    def create_next_generation(self, **kwargs):
        """Create subsequent populations, calculate the population fitness and
        rank the population by fitness in the order specified.
        """
        self.create_new_population(**kwargs)
        self.calculate_population_fitness()
        self.rank_population()
        if self.verbose:
            print("Fitness: %f" % self.best_individual()[0])

    def run(self, **kwargs):
        """Run (solve) the Genetic Algorithm."""
        self.create_first_generation(**kwargs)

        for self.n_iteration in range(2, self.generations+2):
            self.create_next_generation(**kwargs)

    def best_individual(self):
        """Return the individual with the best fitness in the current
        generation.
        """
        best = self.current_generation[0]
        return (best.fitness, best.genes)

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
        self.mut_position = None
        self.mutation = None

    def __repr__(self):
        """Return initialised Chromosome representation in human readable form.
        """
        return repr((self.fitness, self.genes))


def fitness1(gene):
    sum_MWt = sum([MolWt(member) for member in gene])
    return sum_MWt


def main():
    out_db = 'mutation_procedure.db'
    input_data = Chem.MolFromSmiles('CC(=O)OC1=CC=CC=C1C(=O)O')
    input_data.SetProp('_Name', 'd1')
    grow.create_db(out_db)
    grow.insert_starting_structures_to_db('test/smi.smi', out_db, None)

    a = GeneticAlgorithm(initial_data=input_data,
                     out_db=out_db,
                     protein_pdbqt = 'test/protein.pdbqt',
                     protein_setup = 'test/config.txt',
                     protonation=True,
                     population_size=2, generations=3, crossover_probability=0.8,
                     mutation_probability=0.9, elitism=True, maximise_fitness=False, max_gene_len=3,
                     random_state=None, verbose=True, ncpu=6,
                     db_name='replacements_sa2_f5.db')
    a.run()


if __name__ == '__main__':
    main()