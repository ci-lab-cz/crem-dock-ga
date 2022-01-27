# -*- coding: utf-8 -*-
"""
    pyeasyga module
"""

import random
import copy
from concurrent import futures
from operator import attrgetter

from six.moves import range

from crem.crem import mutate_mol
from rdkit import Chem
from rdkit.Chem.Descriptors import MolWt


class GeneticAlgorithm(object):
    def __init__(self, initial_data, db_name, population_size=50, generations=10, crossover_probability=0.8,
                 mutation_probability=0.9, elitism=True, maximise_fitness=True, max_gene_len=5,
                 verbose=False, random_state=None):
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
        :param int: random seed. defaults to None
        """

        self.initial_data = initial_data
        self.population_size = population_size
        self.generations = generations
        self.crossover_probability = crossover_probability
        self.mutation_probability = mutation_probability
        self.elitism = elitism
        self.maximise_fitness = maximise_fitness
        self.verbose = verbose
        self.max_gene_len = max_gene_len
        self.db_name = db_name
        # seed random number generator
        self.random = random.Random(random_state)
        self.current_generation = []

        self.fitness_function = None
        self.tournament_size = self.population_size // 10
        self.selection_function = self.tournament_selection



    def create_individual(self, seed_data, **kwargs):
        """Create a candidate solution representation.
        e.g. for a bit array representation:
        # >>> return [random.randint(0, 1) for _ in range(len(data))]
        :param seed_data: input data to the Genetic Algorithm
        :type seed_data: list of objects
        :returns: candidate solution representation as a list
        """
        return [i[1] for i in mutate_mol(seed_data,
                                         max_replacements=self.max_gene_len, return_mol=True,
                                         db_name=self.db_name, **kwargs)]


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
        mutate_index = self.random.randrange(len(individual))
        res_mut = list(mutate_mol(individual[mutate_index], return_mol=True, max_replacements=1,
                                  db_name=self.db_name, **kwargs))
        if res_mut:
            individual[mutate_index] = res_mut[0][1]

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
            gene = self.create_individual(self.initial_data, **kwargs)
            individual = Chromosome(gene)
            initial_population.append(individual)
        self.current_generation = initial_population

    def calculate_population_fitness(self, n_workers=None, parallel_type="processing"):
        """Calculate the fitness of every member of the given population using
        the supplied fitness_function.
        """
        # If using a single worker, run on a simple for loop to avoid losing
        # time creating processes.
        if n_workers == 1:

            for individual in self.current_generation:
                individual.fitness = self.fitness_function(
                    individual.genes)
        else:

            if "process" in parallel_type.lower():
                executor = futures.ProcessPoolExecutor(max_workers=n_workers)
            else:
                executor = futures.ThreadPoolExecutor(max_workers=n_workers)

            # Create two lists from the same size to be passed as args to the
            # map function.
            genes = [individual.genes for individual in self.current_generation]
            data = [self.initial_data for _ in self.current_generation]

            with executor as pool:
                results = pool.map(self.fitness_function, genes)

            for individual, result in zip(self.current_generation, results):
                individual.fitness = result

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
                self.mutate_function(child_1.genes, **kwargs)
                self.mutate_function(child_2.genes, **kwargs)

            new_population.append(child_1)
            if len(new_population) < self.population_size:
                new_population.append(child_2)

        if self.elitism:
            new_population[0] = elite

        self.current_generation = new_population

    def create_first_generation(self, n_workers=None, parallel_type="processing", **kwargs):
        """Create the first population, calculate the population's fitness and
        rank the population by fitness according to the order specified.
        """
        self.create_initial_population()
        self.calculate_population_fitness(
            n_workers=n_workers, parallel_type=parallel_type
        )
        self.rank_population()

    def create_next_generation(self, n_workers=None, parallel_type="processing",**kwargs):
        """Create subsequent populations, calculate the population fitness and
        rank the population by fitness in the order specified.
        """
        self.create_new_population(**kwargs)
        self.calculate_population_fitness(
            n_workers=n_workers, parallel_type=parallel_type
        )
        self.rank_population()
        if self.verbose:
            print("Fitness: %f" % self.best_individual()[0])

    def run(self, n_workers=None, parallel_type="processing", **kwargs):
        """Run (solve) the Genetic Algorithm."""
        self.create_first_generation(
                n_workers=n_workers, parallel_type=parallel_type, **kwargs)

        for _ in range(1, self.generations):
            self.create_next_generation(n_workers=n_workers, parallel_type=parallel_type, **kwargs)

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

    def __repr__(self):
        """Return initialised Chromosome representation in human readable form.
        """
        return repr((self.fitness, self.genes))

input_data = Chem.MolFromSmiles('CC(=O)OC1=CC=CC=C1C(=O)O')
a = GeneticAlgorithm(input_data, verbose=True, db_name='fragments.db')


def fitness(gene):
    sum_MWt = sum([MolWt(member) for member in gene])
    return sum_MWt


a.fitness_function = fitness
a.run()
