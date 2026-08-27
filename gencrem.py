import argparse
import importlib
import itertools
import logging
import math
import os
import sqlite3
import tempfile
import time
from collections import Counter
from functools import partial
from itertools import chain
from multiprocessing import get_context
from operator import attrgetter

import numpy as np
from easydock import database as eadb
from easydock.run_dock import get_supplied_args, docking
from rdkit import Chem
from rdkit import RDLogger
# from rdkit.Chem import AllChem
# from rdkit.Chem import DataStructs

import arg_types
import crossover
import database
import dynamic_fitness
import get_atom_contribution
import molecules
import mutation
from arg_types import cpu_type, filepath_type

import yaml
from auxiliary import init_worker, timed

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*DEPRECATION WARNING: please use GetValence.*")

RDLogger.DisableLog('rdApp.*')
RDLogger.DisableLog('rdApp.warning')   # hides all RDKit warnings

import multiprocessing.pool as mp_pool




def _import_easydock_dock_module(name):
    """Import an easydock docking backend module by name.

    FIX C1: easydock moved its docking backends to easydock.dock.<name>; the old flat layout
    is kept as a fallback. See FIXES.md
    """
    try:
        return importlib.import_module(f'easydock.dock.{name}')
    except ImportError:
        return importlib.import_module(f'easydock.{name}')


def _worker_init():
    """Executed once in every worker process."""
    import rdkit.Chem as Chem
    from crem.crem import mutate_mol
    init_worker()

    # preload gnina/vina models etc. to amortise disk IO


def _normalize_supplied_restart_args(supplied_args):
    """Map CLI option names to the argparse destinations stored in the output DB."""
    return tuple('diverse_fill' if arg == 'no_diverse_fill' else arg
                 for arg in supplied_args)


class GeneticAlgorithm(object):
    def __init__(self, source_fname, out_dbname, crem_dbname, fitness_population_function,
                 fitness_chromosome_function,
                 config, mol_dock_func, priority_func, tautomerization,
                 max_mw=450, max_rmsd=None, max_rtb=4, max_logp=6, max_tpsa=120,
                 dask_client=None, population_replicas=1, generations=10,
                 mutation_rate=1, elitism=True, maximise_fitness=True, population_size=10,
                 protonation=None, plif_list=None, protein_h=None, plif_sim_map=None,
                 min_tanimoto=0, max_tanimoto=None, prefix=None, dock_program='vina',
                 ncpu=1, return_duplicates=False, max_lifetime=10, gen_mode='parallel',
                 norm_func='softmax', stop_if_converged=False, convergence_rate=0.85, convergence_method='duplication',
                 n_iter_converged=5, no_contrib=False, verbose=False, seed=None,
                 max_n_mols=None, fitness_sharing=None, diverse_fill=True,
                 scaffold_quota=None, archive_refresh_fraction=0.0):
        """Instantiate the Genetic Algorithm.
        :type dock_program: gnina or vina
        :param  source_fname: SMILES or SDF with 3D coordinates
        :param  out_dbname:
        :param crem_dbname: path to DB file with fragment replacements
        :param population_replicas: int Number of replicas of populations
        :param generations: int number of generations to evolve. Can be None if max_n_mols is set,
         then the number of iterations is not limited
        :param max_n_mols: int number of generated molecules to be saved in DB to stop the run.
         If None, the run is stopped after the given number of generations
        :param mutation_rate: float rate of mutation operation from 0 to 1
        :param elitism: bool always copy the best fitted molecule to the new replicas_populations
         (replace first random molecule in the new replicas_populations)
        :param maximise_fitness: bool
        :param population_size: int max number of molecules per replicas_populations
        :param archive_refresh_fraction: fraction of each survival population reserved for eligible
         DB molecules outside its previous population and current local pool; 0 disables refresh
        :param protonation: bool
        :param random seed: int. defaults to None
        """

        self.initial_data = []
        self.fname = source_fname

        self.pool = None

        self.T = 1.0
        self.calc_contrib = not no_contrib  # True  # True
        self.ev_term = 'mol_fitness'  # 'mol_fitness' 'docking_score'
        # self.accept_func = np.exp2
        self.max_lifetime = max_lifetime
        if fitness_sharing is not None and not 0 < fitness_sharing <= 1:
            raise ValueError(f'fitness_sharing must be greater than 0 and at most 1: '
                             f'{fitness_sharing}')
        self.fitness_sharing = fitness_sharing
        self.diverse_fill = diverse_fill
        if scaffold_quota is not None and scaffold_quota < 1:
            raise ValueError(f'scaffold_quota must be a positive integer: {scaffold_quota}')
        if scaffold_quota is not None and gen_mode != 'survival':
            raise ValueError('--scaffold_quota is currently supported only with --mode survival')
        self.scaffold_quota = scaffold_quota
        if not 0 <= archive_refresh_fraction <= 1:
            raise ValueError('archive_refresh_fraction must be between 0 and 1: '
                             f'{archive_refresh_fraction}')
        if archive_refresh_fraction > 0 and gen_mode != 'survival':
            raise ValueError('--archive_refresh_fraction is supported only with --mode survival')
        self.archive_refresh_fraction = archive_refresh_fraction
        self.gen_mode = gen_mode
        self.norm_func = norm_func
        self.elitism = elitism

        self.stop_if_converged = stop_if_converged
        self.convergence_rate = convergence_rate
        if convergence_method not in ('duplication', 'improvement'):
            raise ValueError(f'Unsupported convergence method: {convergence_method}')
        self.convergence_method = convergence_method
        self.n_iter_converged = n_iter_converged
        self.duplication_mol_rate_iter_count = 0
        self.current_duplication_mol_iter_rate = None
        self.best_dock_score = None

        self.tautomerization = tautomerization

        # FIX M4: unused self.tanimoto_cutoff removed. See FIXES.md
        self.min_tanimoto_filter = min_tanimoto if min_tanimoto and min_tanimoto > 0 else None
        self.max_tanimoto_filter = max_tanimoto if max_tanimoto is not None else None

        if population_replicas != 1:
            raise ValueError('Multiple populations per run are no longer supported. '
                             'Set population_replicas to 1.')

        # FIX F21: the crossover is not finished, so only the pure mutation is supported.
        # See FIXES.md
        if mutation_rate != 1:
            raise ValueError('The crossover is not implemented yet, so every molecule has to be '
                             'mutated. Set mutation_rate to 1.')

        self.population_replicas = 1
        self.generations = generations
        self.max_n_mols = max_n_mols
        if self.generations is None and self.max_n_mols is None:
            raise ValueError('The stop criterion is not defined. Set the number of generations (generations) '
                             'and/or the number of molecules to be saved in DB (max_n_mols).')
        self.n_iter_no_new_mols_count = 0
        self.n_saved_mols = 0
        self.mutation_rate = mutation_rate
        # self.elitism = elitism
        # self.maximise_fitness = maximise_fitness

        self.population_size = population_size
        # seed random_object number generator
        self.seed = seed
        self.random_object = np.random.default_rng(seed=seed)
        self.current_replicas_populations = []
        self.n_iteration = None
        self.n_mol = 0

        # self.tournament_size = max(2, self.population_replicas // 10)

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
        self.plif_protein_fname = protein_h

        self.ncpu = ncpu

        self.dask_client = dask_client

        self.smi_uniq_pool = set()
        # the seed molecules, filled by _create_init_mols() or restore_population_from_db().
        # Initialised here so that every attribute exists after the construction.
        self.initial_mols_list = []

        # self.terms = ['docking_score', 'mw', 'logp', 'rtb']

        self.crossover_db = os.path.join(os.path.dirname(out_dbname),
                                         f'{os.path.basename(out_dbname).split(".")[0]}_crossover.db')
        self.db_fragment = crem_dbname

        self.physchem_range_dict = physchem_range_dict

        self.fitness_population_function = fitness_population_function
        self.fitness_chromosome_function = fitness_chromosome_function

        self.sigmoid_param_dict = {'midpoint': {}, 'curve_rate': {}}

        self.maximise_fitness = maximise_fitness

        self.terms_to_minimize = ['mw', 'logp', 'rtb', 'rmsd']
        self.terms_to_maximize = ['plif_sim']

        dock_config = database.parse_config(config_fname=config)

        self.dock_program = dock_program
        if dock_program == 'gnina' and 'cnn_scoring' in dock_config and dock_config['cnn_scoring'].lower() != 'none':
            self.terms_to_maximize.append('docking_score')
            self.dock_scoring = 'gnina'
            self.dock_program = dock_program
        else:
            self.terms_to_minimize.append('docking_score')
            if dock_program == 'vina':
                self.dock_scoring = 'vina'
            elif dock_program == 'qvina':
                self.dock_scoring = 'qvina'
            elif dock_program == 'vina-gpu':
                self.dock_scoring = 'vina-gpu'
            else:
                self.dock_scoring = 'smina'

        logging.debug(f'Terms to maximize: {self.terms_to_maximize}')
        logging.debug(f'Terms to minimize: {self.terms_to_minimize}')

        # self.terms = ['docking_score']
        self.terms = []
        if plif_list:
            self.terms.append('plif_sim')
        if max_rmsd is not None:
            self.terms.append('rmsd')

        self.cutoff_dict = {}
        if max_rmsd is not None:
            self.cutoff_dict['rmsd'] = max_rmsd
        # self.plif_map = plif_contact_map_values
        self.plif_map = dynamic_fitness.get_plif_map(plif_contact_map_values=plif_sim_map,
                                                     plif_list=self.plif_list)

        logging.info(f'Fitness terms: {self.terms}')

        self.prefix = prefix
        self.out_dbname = out_dbname

        # self.db_access = DB_access(prefix=prefix, out_dbname=out_dbname)

        self.return_duplicates = return_duplicates
        self.verbose = verbose

    def get_conn(self, kwargs={}):
        return sqlite3.connect(self.out_dbname, **kwargs)

    def open_pool(self, ncpu: int):
        def create_pool(ncpu):
            ctx = get_context("fork")
            return ctx.Pool(
                processes=ncpu,
                maxtasksperchild=500,  # avoid memory leaks
                initializer=_worker_init
            )

        if self.pool is None or self.pool._state in (mp_pool.CLOSE, mp_pool.TERMINATE):
            logging.debug('reset pool')
            self.pool = create_pool(ncpu)
        else:
            logging.warning('Try to open a new pool while other pool is running.'
                            ' The running pool will be reused, no new pool will be created.')


    def close_pool(self):
        if self.pool and self.pool._state not in (mp_pool.CLOSE, mp_pool.TERMINATE):
            self.pool.close()
            self.pool.join()
            self.pool = None



    def make_docking(self, smi_list=None, rescore_only=False):
        """
        Protonate, make docking and update db
        """

        self.close_pool()

        conn = self.get_conn()
        try:
            if smi_list:
                _smi_list = [f'"{i}"' for i in smi_list]
                add_sql = f' AND smi IN ({", ".join(map(str, _smi_list))})'
            else:
                add_sql = ' AND iteration=(SELECT MAX(iteration) from mols)'

            if self.protonation:
                warnings.filterwarnings("ignore", message=".*DEPRECATION WARNING: please use GetValence.*")
                RDLogger.DisableLog('rdApp.*')
                RDLogger.DisableLog('rdApp.warning')  # hides all RDKit warnings

                s = time.time()
                logging.debug(f'Iteration {self.n_iteration} start protonation')
                eadb.add_protonation(db_fname=self.out_dbname, program=self.protonation, tautomerize=False,
                                     add_sql=add_sql)
                logging.debug(f'Iteration {self.n_iteration} end protonation '
                              f'in {round(time.time() - s, 3)} s')
            # logging.debug(f'iteration {iteration}, start mols selection for docking')
            # can use mols from chromosomes?
            mols = list(eadb.select_mols_to_dock(conn, add_sql=add_sql))

            s = time.time()
            logging.debug(f'Iteration {self.n_iteration} start docking for {len(mols)} mols')

            # Even when docking itself is already complete, a restart must continue the pending
            # RMSD/PLIF/fitness post-processing below.
            ncpu_per_complex = min(min(max(self.ncpu // max(len(mols), 1), 1), self.ncpu), 5)
            # ncpu_per_complex = min(max(self.ncpu // len(mols), 1), self.ncpu)
            dock_in_parallel = max(self.ncpu // ncpu_per_complex, 1)
            dock_in_parallel = dock_in_parallel + 1 if dock_in_parallel > 1 else dock_in_parallel

            logging.debug(f'calc dock param: ncpu_per_complex:{ncpu_per_complex} '
                          f'dock_in_parallel: {dock_in_parallel} ')

            if not rescore_only and mols:
                # FIX C5: relative file names of the config are resolved before the temporary copy. See FIXES.md
                config = database.resolve_config_paths(database.parse_config(self.config), self.config)
                if self.dock_program == 'vina-gpu':
                    dock_in_parallel = 2   #gpu
                else:
                    config['ncpu'] = ncpu_per_complex + 4

                # FIX F14: initialised before the try because the finally uses them. See FIXES.md
                tmp_config_fname, n = None, 0
                try:
                    with tempfile.NamedTemporaryFile(suffix='tmp.yml',
                                                     dir=os.path.dirname(self.out_dbname), mode='w',
                                                     encoding='utf-8', delete=False) as tmp_config_file:
                        tmp_config_fname = tmp_config_file.name
                        yaml.dump(config, tmp_config_file)  # , default_flow_style = False)

                        logging.debug(f'config: {config} {tmp_config_fname}')

                        for mol_id, res in docking(mols,
                                                   dock_func=self.mol_dock_func,
                                                   dock_config=tmp_config_fname,
                                                   priority_func=self.priority_func,
                                                   ncpu=dock_in_parallel,
                                                   dask_client=self.dask_client):
                            n += 1
                            if res:
                                eadb.update_db(db_conn=conn, mol_id=mol_id, data=res)
                finally:
                    if tmp_config_fname is not None and os.path.isfile(tmp_config_fname):
                        os.remove(tmp_config_fname)
                    logging.debug(f'Iteration {self.n_iteration} end docking for {n} mols '
                                  f'in {round(time.time() - s, 3)} s')

            elif mols:
                if self.dock_program == 'gnina':
                    rescore_mol_dock_func = get_atom_contribution.rescore_gnina
                elif self.dock_program == 'vina':
                    rescore_mol_dock_func = get_atom_contribution.rescore_vina
                elif self.dock_program == 'qvina':
                    rescore_mol_dock_func = get_atom_contribution.rescore_qvina
                elif self.dock_program == 'vina-gpu':
                    rescore_mol_dock_func = get_atom_contribution.rescore_vinagpu

                n = 0
                ctx = get_context("fork")
                # FIX C3: easydock renamed the pose column pdb_block -> raw_block. See FIXES.md
                raw_block_column = database.get_raw_block_column(conn)
                with ctx.Pool(min(len(mols), self.ncpu)) as p:
                    for mol_id, res in p.imap_unordered(
                            partial(rescore_mol_dock_func, config=self.config, ligand_pdbqt_string=False,
                                    ncpu_per_complex=ncpu_per_complex + 4),
                            mols, chunksize=1):
                        n += 1
                        if res:
                            if raw_block_column is not None and raw_block_column != 'pdb_block' \
                                    and 'pdb_block' in res:
                                res[raw_block_column] = res.pop('pdb_block')
                            eadb.update_db(db_conn=conn, mol_id=mol_id, data=res)

                    logging.debug(f'Iteration {self.n_iteration} end rescoring docking for {n} mols')

            molids = None if not smi_list else [i[0] for i in database.get_terms(conn=conn,
                                                                                 smi_list=smi_list, terms=['id'])]

            # self.open_pool(ncpu=min(self.population_size, self.ncpu * 10))  # IO bounded

            logging.debug(f'Iteration {self.n_iteration} Start  DB update, rmsd and plif calculation')
            database.update_db(conn,
                               mol_ids=molids,
                               plif_ref=self.plif_list,
                               plif_protein_fname=self.plif_protein_fname,
                               ncpu=self.ncpu)
            logging.debug(f'Iteration {self.n_iteration} DB was updated, rmsd and plif were calculted')

            # res = dict()
            # mol_data = database.get_docked_mol_data(self._conn, self.n_iteration)
            # logging.debug(f'iteration {self.n_iteration}, docked mols count: {mol_data.shape[0]}')

            self.__update_not_docked_mols(conn=conn)

        finally:
            conn.close()
            self.open_pool(ncpu=min(self.population_size, self.ncpu * 10))  # IO bounded

        # if self.gen_mode =='parallel':
        if len(self.terms) > 0:
            logging.debug(f'Calc update mol fitness Iteration {self.n_iteration} ')
            dynamic_fitness.calc_and_save_mol_fitness(db_fname=self.out_dbname,
                                                      sigmoid_param_dict=self.sigmoid_param_dict,
                                                      terms=self.terms, cutoff_dict=self.cutoff_dict,
                                                      plif_map=self.plif_map,
                                                      fitness_chromosome_function=self.fitness_chromosome_function,
                                                      terms_to_minimize=self.terms_to_minimize,
                                                      terms_to_maximize=self.terms_to_maximize,
                                                      pool=self.pool, molids=molids)

            logging.debug(f'end update dynamic fitness Iteration {self.n_iteration} ')
        #     update_all_fitnesses, self.sigmoid_param_dict = dynamic_fitness.update_gene_fitness(
        #         db_fname=self.out_dbname,
        #         sigmoid_param_dict=self.sigmoid_param_dict,
        #         terms=self.terms, plif_cutoff=self.plif_cutoff,
        #         fitness_chromosome_function=self.fitness_chromosome_function,
        #         max_rmsd=self.max_rmsd,
        #         terms_to_minimize=self.terms_to_minimize,
        #         terms_to_maximize=self.terms_to_maximize,
        #         molids=molids, ncpu=self.ncpu,
        #         iteration=self.n_iteration, update_db=True, #if self.gen_mode =='parallel' else False,
        #         pool = self.pool
        #     )
        #     if update_all_fitnesses:
        #         self.calculate_chromosome_fitness(update=True)
        #     logging.debug('end update dynamic fitness')

        # self.pool = get_pool(ncpu=min(self.population_size, self.ncpu*10))

    def calculate_chromosome_fitness(self, update=False):
        """Calculate the fitness of every molecule of the each replicas_populations for the current replicas_populations using
        the supplied fitness_chromosome_function.
        :param update: bool. Update fitness of all molecules in the current generation.
        Is uses when dynamic fitness was updated

        return None
        """
        conn = self.get_conn()

        try:
            for population in self.current_replicas_populations:
                for molecule in population.chromosomes:
                    if (not molecule.HasProp('_mol_fitness') or update) and len(self.terms) > 0:
                        value = database.get_terms(conn=conn,
                                                   smi_list=[molecule.GetProp('__smi')],
                                                   terms=['mol_fitness'])[0][0]
                        if value is not None:
                            molecule.SetDoubleProp('_mol_fitness', float(value))
                    if (not molecule.HasProp('_tanimoto') or update) and len(self.terms) > 0:
                        value = database.get_terms(conn=conn,
                                                   smi_list=[molecule.GetProp('__smi')],
                                                   terms=['tanimoto'])[0][0]
                        if value is not None:
                            molecule.SetDoubleProp('_tanimoto', float(value))
                    if not molecule.HasProp('_docking_score'):
                        value = database.get_terms(conn=conn,
                                                   smi_list=[molecule.GetProp('__smi')],
                                                   terms=['docking_score'])[0][0]
                        if value is not None:
                            molecule.SetDoubleProp('_docking_score', float(value))
                        # molecule.SetDoubleProp('_mol_fitness, self.fitness_chromosome_function(molecule, self._conn))
        finally:
            conn.close()

    def calculate_and_log_population_fitness(self):
        """Calculate the fitness of every member of the given replicas_populations using
        the supplied fitness_population_function.
        """
        # if self.gen_mode == 'parallel':
        if self.terms:
            for population in self.current_replicas_populations:
                population.fitness = self.fitness_population_function(population.chromosomes)

        conn = self.get_conn()
        try:
            database.log_population_info_to_db(conn=conn,
                                               current_replicas_populations=self.current_replicas_populations,
                                               n_iteration=self.n_iteration)
        finally:
            conn.close()

    def assign_atom_contribution(self):
        """
        assign _atom_contribution property to each mol_to_mutate_withHs in populations if have not set up yet
        :return:
        """
        logging.debug(f'start atom contribution assignation Iteration {self.n_iteration} ')
        # TODO redo to more efficient way

        smi_list = [mol.GetProp('__smi') for population in self.current_replicas_populations for mol in
                    population.chromosomes if (not mol.HasProp('_protected_contrib_canon_ids')
                                               or not mol.HasProp('_mol_atom_contrib'))]  # and mol.GetDoubleProp('_mol_fitness') > 0]
        conn = self.get_conn()
        try:
            atom_contributions_terms = database.get_terms(
                conn=conn, smi_list=smi_list,
                terms=['smi', 'mol_atom_contribution_map', 'protected_contrib_canon_ids'])
            atom_contrib_dict = {i[0]: i[1] for i in atom_contributions_terms}
            canon_idxs_contrib_dict = {i[0]: i[2] for i in atom_contributions_terms}

            for population in self.current_replicas_populations:
                for mol in population.chromosomes:
                    if not mol.HasProp('_protected_contrib_canon_ids') or not mol.HasProp('_mol_atom_contrib'):
                        # and mol.GetDoubleProp('_mol_fitness') > 0):
                        if not atom_contrib_dict[mol.GetProp('__smi')]:
                            continue
                        mol.SetProp('_mol_atom_contrib', atom_contrib_dict[mol.GetProp('__smi')])
                        mol.SetProp('_protected_contrib_canon_ids', canon_idxs_contrib_dict[mol.GetProp('__smi')])

            logging.debug(f'end atom contribution assignation Iteration {self.n_iteration} ')
        finally:
            conn.close()

    def rank_populations(self):
        """Return the sorted current_replicas_populations by fitness according to the order defined by
        maximise_fitness.
        """
        return sorted(self.current_replicas_populations, key=attrgetter('fitness'),
                      reverse=self.maximise_fitness)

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
                return list(random_object.choice(input_mol_list, size=n_to_choose_mols, replace=False))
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

        conn = self.get_conn()
        make_docking = True
        try:
            if len(input_list) > 1:
                random_set = __get_random_set(input_list,
                                              population_replicas=self.population_replicas,
                                              population_size=self.population_size,
                                              random_object=self.random_object
                                              )
                tmp_fname = None
                try:
                    with tempfile.NamedTemporaryFile(suffix=input_suffix,
                                                     dir=os.path.dirname(self.out_dbname), mode='w',
                                                     encoding='utf-8', delete=False) as tmp:
                        tmp_fname = tmp.name
                        # FIX F10: the dot was missing in '.smiles', such input was silently lost. See FIXES.md
                        if input_suffix in ['.smi', '.smiles']:
                            tmp.writelines([''.join(random_set)])
                        elif input_suffix == '.sdf':
                            writer = Chem.SDWriter(tmp.name)
                            for m in random_set:
                                writer.write(m)
                            writer.close()

                    make_docking = database.insert_random_starting_structures_to_db(conn=conn,
                                                                                    fname=tmp_fname,
                                                                                    out_dbname=self.out_dbname,
                                                                                    prefix='start')
                finally:
                    if tmp_fname is not None and os.path.isfile(tmp_fname):
                        os.remove(tmp_fname)
            else:
                make_docking = database.insert_random_starting_structures_to_db(conn=conn,
                                                                                fname=self.fname,
                                                                                out_dbname=self.out_dbname,
                                                                                prefix='start')
        finally:
            conn.close()

        logging.debug(f'Make docking for input mols: {make_docking}')
        return make_docking

    def __add_new_starting_mols(self, start_mols, init_mols, max_attempt, n_required_mols,
                                tautomerization, initial_smi_uniq_pool, **kwargs):
        def get_idxs_to_mutate(N, k):
            '''

            :param N: number of start mols
            :param k: number of required mols
            :return: idxs_to_mutate: list, return_n_mol: int
            '''
            if N >= k:
                idxs_to_mutate = self.random_object.integers(0, N, size=k, dtype=np.intp)
                # idxs_to_mutate = [self.random_object.integers(0, len(start_mols) - 1) for _ in
                #                   range(n_required_mols - len(start_mols))]
                return_n_mol = 1
            else:
                return_n_mol = int(np.ceil(k / N))
                idxs_to_mutate = list(range(N))

            return idxs_to_mutate, return_n_mol

        # Avoid duplicates, but if enough solutions are not found then duplicates
        logging.info('Initial populations: Use mutation procedure to create input data')
        logging.debug('Start filling starting populations')
        # max_size_by_user = kwargs['max_size']
        # kwargs['max_size'] = min(max_size_by_user, 3)

        new_mols = init_mols.copy()

        for n_attempt in range(0, max_attempt+1):
            if len(new_mols) >= n_required_mols:
                break

            if len(start_mols) == 1:
                idxs_to_mutate = [0]
                return_n_mol = n_required_mols - len(new_mols)
                map_func = map
                ncores = self.ncpu
                if n_attempt > 0:
                    return_n_mol *= 2
            else:
                N = len(start_mols)
                k = max(0, n_required_mols - len(new_mols))
                idxs_to_mutate, return_n_mol = get_idxs_to_mutate(N=N, k=k)
                self.open_pool(min(len(idxs_to_mutate), self.ncpu * 10))
                map_func = self.pool.map
                ncores = 1


            add_n_mol = max(0, n_required_mols - len(new_mols))

            to_add_smi_list = []
            prepared_data_to_db_not_uniq_list = []

            # ncpu mutate crem?
            logging.debug(f'np.array(start_data)[idxs_to_mutate]): {idxs_to_mutate} '
                          f'return_n_mol: {return_n_mol} '
                          f'n_attempt: {n_attempt} '
                          f'{kwargs}')
            selected_start_mols = np.array(start_mols)[idxs_to_mutate]
            mutation_tasks = []
            for task_idx, mol in enumerate(selected_start_mols):
                mutation_seed = None
                run_seed = getattr(self, 'seed', None)
                if run_seed is not None:
                    seed_sequence = np.random.SeedSequence(
                        [int(run_seed), 0, int(n_attempt), int(task_idx)])
                    mutation_seed = int(
                        seed_sequence.generate_state(1, dtype=np.uint64)[0])
                mutation_tasks.append((mol, mutation_seed))
            for mut_res_list in map_func(partial(mutation._mp_mutate_mol_with_seed,
                                                 n_iteration=0,
                                                 batch_size=50,
                                                 tautomerization=tautomerization,
                                                 return_n_mol=return_n_mol,
                                                 return_duplicates=self.return_duplicates,
                                                 fragment_db=self.db_fragment,
                                                 physchem_range_dict=self.physchem_range_dict,
                                                 ncores=ncores, prefix=self.prefix,
                                                 smi_uniq_set_per_1_population=initial_smi_uniq_pool,
                                                 # max_size_by_user=max_size_by_user,
                                                 db_fname=self.out_dbname,
                                                 timeout=1000,
                                                 min_tanimoto=self.min_tanimoto_filter,
                                                 max_tanimoto=self.max_tanimoto_filter,
                                                 **kwargs),
                                         mutation_tasks
                                         # [m.GetProp('__smi') for m in np.array(start_mols)[idxs_to_mutate]]
                                         ):
                # set(different_values).intersection(smi_pool)
                for mutated_smi, data_to_insert_mol in mut_res_list:
                    if data_to_insert_mol:
                        prepared_data_to_db_not_uniq_list.append(tuple(data_to_insert_mol))
                    if mutated_smi:
                        to_add_smi_list.append(mutated_smi)


            # if max_size_by_user and kwargs['max_size'] < max_size_by_user:
            #     kwargs['max_size'] = min(kwargs['max_size'] + 2, max_size_by_user)

            if not to_add_smi_list:
                logging.debug(f'No new molecules to insert '
                              f'Length: {len(new_mols)} '
                              f'Init mols: {[i.GetProp("_Name") for i in new_mols]} '
                              # f'Max size: {max_size} '
                              f'n_attempt attempt: {n_attempt} ')
                continue

            # problem with pool and sqlite?
            conn = self.get_conn()
            cols = ['id', 'iteration', 'smi', 'parent_id', 'mw', 'rtb', 'logp', 'qed', 'tpsa',
                    'protected_user_canon_ids', 'protected_fragment', 'parent_original_id',
                    'tanimoto', 'scaffold']
            try:
                prepared_data_to_db_list, uniq_smi_list, self.n_mol = database.check_insert_data_for_duplicates_in_db(
                    conn=conn, data=prepared_data_to_db_not_uniq_list, n_mol=self.n_mol,
                    n_iteration=self.n_iteration)

                if len(uniq_smi_list) > add_n_mol:
                    uniq_smi_list = uniq_smi_list[:add_n_mol]
                    prepared_data_to_db_list = prepared_data_to_db_list[:add_n_mol]


                initial_smi_uniq_pool.update(uniq_smi_list)
                eadb.insert_db(self.out_dbname, data=prepared_data_to_db_list, cols=cols)
                logging.debug(f'Iteration {self.n_iteration} {len(prepared_data_to_db_list)} new molecules were inserted in DB')

                self.make_docking(smi_list=uniq_smi_list)

                # threshold_operator = '>'
                new_mols.extend(database.get_mols_from_db(conn=conn,
                                                          id_list=uniq_smi_list, id_term='smi',
                                                          add_sql=f'AND docking_score IS NOT NULL'
                                                          # add_sql=f'AND (mol_fitness IS NULL OR mol_fitness {threshold_operator} 1e-08)'
                                                          ))
                # FIX F23: a molecule whose docking failed has no score, and this debug line used to
                # raise KeyError instead of logging - the same guard as for mol_fitness below.
                # See FIXES.md
                logging.debug(f'Length: {len(new_mols)} '
                              f'Init mols: {[i.GetProp("_Name") for i in new_mols]} '
                              f'Init mols scores: {[i.GetDoubleProp("_docking_score") for i in new_mols if i.HasProp("_docking_score")]} '
                              f'Init mols mol_fitness: {[i.GetDoubleProp("_mol_fitness") for i in new_mols if i.HasProp("_mol_fitness")]} '
                              f'New mols: {len(to_add_smi_list)} '
                              f'Return n mol: {return_n_mol} '
                              f'n_required_mols: {n_required_mols}'
                              f'Attempt: {n_attempt}')

            finally:
                conn.close()
                # self.close_pool()

        logging.debug('Finish generating starting molecules: '
                      f'Unique molecules: {len(initial_smi_uniq_pool)} from '
                      f'{n_required_mols}')

        return list(new_mols)

    def _create_init_mols(self, max_attempt=2, restart=False, tautomerization=True, **kwargs):
        """

        :param max_attempt:
        :param restart:
        :param kwargs:max_size
        :return:
        """

        ## TODO work with smiles? instead of mols
        # TODO if we return *10 molecules and then select the best?
        with sqlite3.connect(self.out_dbname) as conn:
            cur = conn.cursor()
            if restart:
                children_smi = list(chain.from_iterable(cur.execute(f"SELECT smi FROM mols WHERE parent_id is not NULL and iteration = 0 ")))
            #     start_mol_smis = list(
            #         chain.from_iterable(cur.execute(f"SELECT smi FROM mols WHERE iteration = 0 AND (mol_fitness IS NULL OR mol_fitness > 1e-08)")))
            # else:
            #     start_mol_smis = list(chain.from_iterable(cur.execute(f"SELECT smi FROM mols WHERE iteration = 0")))
                children_data = database.get_mols_from_db(conn=conn, id_list=children_smi, id_term='smi')

            else:
                children_smi, children_data = [], []

            start_mol_smis = list(chain.from_iterable(cur.execute(f"SELECT smi FROM mols WHERE parent_id is NULL")))
            start_data = database.get_mols_from_db(conn=conn, id_list=start_mol_smis, id_term='smi')
            cur.close()

        random_idxs = list(range(len(start_data)))
        self.random_object.shuffle(random_idxs)
        start_data = list(np.array(start_data)[random_idxs])

        initial_smi_uniq_pool = set(start_mol_smis+children_smi)
        # self.initial_mols_list - start mol list to return new mols if lifetime exceed
        self.initial_mols_list = start_data

        logging.debug(f'Start molecules: {len(start_data)}')

        n_required_mols = self.population_replicas * self.population_size

        # fill by any molecule, no need for mol_fitness filter
        self.initial_data = start_data.copy()
        if children_data:
            self.initial_data.extend(children_data)
            # [mol for mol in  start_data.copy()]  # if (not mol.HasProp('_mol_fitness') or mol.GetDoubleProp('_mol_fitness') > 1e-08)]

        # initial_data = []
        # self.initial_data = initial_data  # [] # if one don't want to include input mols in initial iteration, but only put mutations
        # TODO if add initial mols to all populations?

        if len(self.initial_data) == n_required_mols and self.scaffold_quota is None:
            logging.info('Initial populations: Use input data')

        if len(self.initial_data) < n_required_mols:
            logging.info(f'Initial populations: Not enough candidates in the input data: {len(self.initial_data)} '
                         f'The required {n_required_mols-len(self.initial_data)} molecules will be generated by CReM procedure.')
            self.initial_data = self.__add_new_starting_mols(start_mols=start_data.copy(),
                                                             init_mols= self.initial_data,
                                                             max_attempt=max_attempt,
                                                             n_required_mols=n_required_mols,
                                                             tautomerization=tautomerization,
                                                             initial_smi_uniq_pool=initial_smi_uniq_pool, **kwargs)
            # else:
                # idxs_to_duplicate = [self.random_object.integers(0, len(self.initial_data) - 1) for _ in
                #                      range(n_required_mols - len(self.initial_data))]
                # self.initial_data = self.initial_data + np.array(self.initial_data)[idxs_to_duplicate]

        # Seeds define the initial search directions and therefore take precedence over the
        # scaffold quota. Keep every seed when the population has room, then select generated
        # candidates and DB archive rows around them without exceeding the quota when possible.
        # When there are more seeds than positions, select only among seeds and do not use the DB.
        if self.scaffold_quota is not None:
            generated_selected_count = generated_quota_skips = 0
            retained_seed_counts = Counter()
            if len(start_data) > n_required_mols:
                seed_fitness = dynamic_fitness.calculate_full_fitness(
                    parents_and_children_list=start_data,
                    n_mol_fitness_terms=len(self.terms), scoring=self.dock_scoring,
                    pool=self.pool, norm_func=self.norm_func)
                n_weighted = min(n_required_mols, len(seed_fitness))
                if n_weighted:
                    probs = np.asarray(seed_fitness[:, 1], dtype=float)
                    probs_sum = probs.sum()
                    if probs_sum > 0:
                        probs = probs / probs_sum
                    else:
                        logging.warning('All fitness values of the seed candidates are 0. '
                                        'Seeds are selected uniformly.')
                        probs = np.full(len(probs), 1 / len(probs))
                    selected_idxs = self.random_object.choice(
                        range(len(seed_fitness)), size=n_weighted, replace=False, p=probs)
                    retained_seeds = list(seed_fitness[selected_idxs, 0])
                else:
                    retained_seeds = []
                if len(retained_seeds) < n_required_mols:
                    retained_smis = {mol.GetProp('__smi') for mol in retained_seeds}
                    retained_seeds.extend(
                        mol for mol in start_data if mol.GetProp('__smi') not in retained_smis)
                self.initial_data = retained_seeds[:n_required_mols]
                retained_seed_counts.update(
                    mutation._diversity_key_for_mol(mol) for mol in self.initial_data)
                logging.warning(
                    f'There are {len(start_data)} seed molecules for {n_required_mols} initial '
                    f'population positions; retain {n_required_mols} seeds, weighted by fitness '
                    f'where available, and skip generated/DB candidates.')
            else:
                retained_mols = list(start_data)
                retained_seed_counts.update(
                    mutation._diversity_key_for_mol(mol) for mol in retained_mols)
                seed_smis = {mol.GetProp('__smi') for mol in start_data}
                generated_mols = [mol for mol in self.initial_data
                                  if mol.GetProp('__smi') not in seed_smis]
                generated_fitness = dynamic_fitness.calculate_full_fitness(
                    parents_and_children_list=generated_mols,
                    n_mol_fitness_terms=len(self.terms), scoring=self.dock_scoring,
                    pool=self.pool, norm_func=self.norm_func)
                generated_idxs, generated_quota_skips = mutation.select_with_scaffold_quota(
                    mols_with_fitness=generated_fitness,
                    n_to_select=n_required_mols - len(retained_mols),
                    already_selected=retained_mols, quota=self.scaffold_quota,
                    random_object=self.random_object, n_iteration=0,
                    source='initial generated candidates')
                retained_mols.extend(generated_fitness[generated_idxs, 0]
                                     if len(generated_idxs) else [])
                generated_selected_count = len(generated_idxs)
                self.initial_data = retained_mols

                archive_unreadable_smis = set()
                if len(self.initial_data) < n_required_mols:
                    with sqlite3.connect(self.out_dbname) as conn:
                        database.ensure_diversity_scaffolds(conn)
                        archive_rows = database.get_alive_docked_mol_diversity_terms(
                            conn, self.dock_scoring)
                        while len(self.initial_data) < n_required_mols:
                            selectable_rows = [row for row in archive_rows
                                               if row[0] not in archive_unreadable_smis]
                            selected_rows, _ = mutation._select_population_archive_rows(
                                rows=selectable_rows, selected_mols=self.initial_data,
                                n_to_select=n_required_mols - len(self.initial_data),
                                quota=self.scaffold_quota, diverse_fill=self.diverse_fill,
                                random_object=self.random_object, scoring=self.dock_scoring,
                                n_mol_fitness_terms=len(self.terms), n_iteration=0,
                                reason='initial population deficit')
                            if not selected_rows:
                                break
                            selected_mols = database.get_mols_from_db(
                                conn=conn, id_list=[row[0] for row in selected_rows], id_term='smi')
                            selected_by_smi = {
                                mol.GetProp('__smi'): mol for mol in selected_mols}
                            for row in selected_rows:
                                mol = selected_by_smi.get(row[0])
                                if mol is None:
                                    archive_unreadable_smis.add(row[0])
                                    logging.warning(
                                        f'Initial population archive candidate {row[0]} could '
                                        f'not be read from DB and was skipped.')
                                    continue
                                self.initial_data.append(Chem.Mol(mol))

            counts = Counter(mutation._diversity_key_for_mol(mol)
                             for mol in self.initial_data)
            seed_violations = sum(max(0, count - self.scaffold_quota)
                                  for count in retained_seed_counts.values())
            final_violations = sum(max(0, count - self.scaffold_quota)
                                   for count in counts.values())
            if seed_violations:
                preservation = ('all seeds are preserved' if len(start_data) <= n_required_mols
                                else 'the retained seed subset is preserved')
                logging.warning(
                    f'Initial seeds exceed scaffold quota {self.scaffold_quota} by '
                    f'{seed_violations} positions; {preservation}.')
            logging.debug(
                f'Initial scaffold quota result: quota={self.scaffold_quota}, '
                f'seeds_available={len(start_data)}, '
                f'seeds_retained={sum(retained_seed_counts.values())}, '
                f'generated_selected={generated_selected_count}, '
                f'generated_quota_skips={generated_quota_skips}, '
                f'{len(self.initial_data)} molecules, {len(counts)} unique scaffolds, '
                f'largest scaffold group={max(counts.values(), default=0)}, '
                f'quota_violations={final_violations}, '
                f'copies={len(self.initial_data) - len({mol.GetProp("__smi") for mol in self.initial_data})}')

            if len(self.initial_data) < n_required_mols:
                logging.warning('No docked molecule could be read from DB to fill the initial '
                                f'population. It stays smaller than requested: '
                                f'{len(self.initial_data)} < {n_required_mols}')

        elif len(self.initial_data) > n_required_mols:
            # get best n_attempt molecules
            logging.debug(f'Generated more candidates than necessary ({len(self.initial_data)} > {n_required_mols}). '
                          f'Best topN required molecules will be selected')

            mols_with_fitness = dynamic_fitness.calculate_full_fitness(
                parents_and_children_list=self.initial_data,
                n_mol_fitness_terms=len(self.terms),
                scoring=self.dock_scoring, pool=self.pool, norm_func=self.norm_func)

            if len(mols_with_fitness) <= n_required_mols:
                self.initial_data = list(mols_with_fitness[:, 0])
            else:
                # FIX F5: probabilities must be cast to float and normalized. See FIXES.md
                probs = np.asarray(mols_with_fitness[:, 1], dtype=float)
                probs_sum = probs.sum()
                if probs_sum > 0:
                    probs = probs / probs_sum
                else:
                    logging.warning('All fitness values of the initial candidates are 0. '
                                    'Molecules are selected uniformly.')
                    probs = np.full(len(probs), 1 / len(probs))

                selected_idxs = self.random_object.choice(range(len(mols_with_fitness)),
                                                          size=n_required_mols, replace=False, p=probs)

                # FIX F4: kept as a list, it is extended below. See FIXES.md
                self.initial_data = list(mols_with_fitness[selected_idxs, 0])

            if len(self.terms) > 0:
                logging.debug(
                    f'Selected: {[(i.GetProp("_Name"), i.GetProp("_mol_fitness"), i.GetProp("_docking_score")) for i in self.initial_data]} '
                    f'Length: {len(self.initial_data)}')
            else:
                logging.debug(
                    f'Selected: {[(i.GetProp("_Name"), i.GetProp("_docking_score")) for i in self.initial_data]} '
                    f'Length: {len(self.initial_data)}')

        if self.scaffold_quota is None and len(self.initial_data) < n_required_mols:
            logging.debug(f'Could not find enough init candidates. '
                          f'Missing {n_required_mols - len(self.initial_data)} candidates. '
                          f'It will be filled from the DB archive.')
            with sqlite3.connect(self.out_dbname) as conn:
                database.ensure_diversity_scaffolds(conn)
                archive_rows = database.get_alive_docked_mol_diversity_terms(
                    conn, self.dock_scoring)
                selected_rows, _ = mutation._select_population_archive_rows(
                    rows=archive_rows, selected_mols=self.initial_data,
                    n_to_select=n_required_mols - len(self.initial_data),
                    quota=self.scaffold_quota, diverse_fill=self.diverse_fill,
                    random_object=self.random_object, scoring=self.dock_scoring,
                    n_mol_fitness_terms=len(self.terms), n_iteration=0,
                    reason='initial population deficit')
                selected_mols = database.get_mols_from_db(
                    conn=conn, id_list=[row[0] for row in selected_rows], id_term='smi')
            selected_by_smi = {mol.GetProp('__smi'): mol for mol in selected_mols}
            additions = [Chem.Mol(selected_by_smi[row[0]]) for row in selected_rows
                         if row[0] in selected_by_smi]
            self.initial_data = list(self.initial_data) + additions

            if len(self.initial_data) < n_required_mols:
                logging.warning('No docked molecule could be read from DB to fill the initial '
                                f'population. It stays smaller than requested: '
                                f'{len(self.initial_data)} < {n_required_mols}')

        logging.debug(f'Finish initialization of starting molecules: '
                      f'Length: {len(self.initial_data)} '
                      f'Start molecules: {[i.GetProp("_Name") for i in self.initial_data]} '
                      f'Start dock scores: {[round(i.GetDoubleProp("_docking_score"), 3) for i in self.initial_data]} '
                      f'Start mol_fitness: {[i.GetDoubleProp("_mol_fitness") for i in self.initial_data if i.HasProp("_mol_fitness")]} '
                      )

    def __get_init_population_data(self, id_population):
        """Fill replicas_populations by random molecules
        :returns: candidate solution representation as a list
        """
        population_data = self.initial_data[
            id_population * self.population_size:id_population * self.population_size + self.population_size]
        return population_data

    def _create_initial_population(self, smi_uniq_pool):
        """Create members of the first replicas_populations randomly.
        """
        initial_replicas_populations = []

        for n in range(self.population_replicas):
            chromosomes = self.__get_init_population_data(id_population=n)
            population = Population(chromosomes, n=n)

            initial_replicas_populations.append(population)
            smi_uniq_pool.update([mol.GetProp('__smi') for mol in chromosomes])

        return initial_replicas_populations, smi_uniq_pool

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
        logging.debug(f'fill new_replicas_population Iteration {self.n_iteration} started')

        # sqlite3 connection cannot be pass to multiple pool  self.close_db()

        ## run mutation procedure
        batch_size = 100
        if self.n_iteration <= 10:
            batch_size = 50
        elif self.n_iteration <= 100:
            batch_size = 1000
        elif self.n_iteration > 100:
            batch_size = 2500

        logging.debug(f'start mutate new replicas_populations for Iteration {self.n_iteration} ')
        new_replicas_population, new_smi_uniq_pool, n_mol, current_duplication_mol_iter_rate = mutation.mutate_replicas_populations(
            db_fname=self.out_dbname,
            replicas_populations=self.current_replicas_populations,
            smi_uniq_pool=self.smi_uniq_pool,
            n_iteration=self.n_iteration, tautomerization=self.tautomerization,
            physchem_range_dict=self.physchem_range_dict, prefix=self.prefix,
            ncpu=self.ncpu, random_object=self.random_object, mutation_rate=self.mutation_rate,
            crossover_db=self.crossover_db, fragment_db=self.db_fragment,
            n_mol=self.n_mol,
            return_duplicates=self.return_duplicates, batch_size=batch_size,
            pool=self.pool, initial_mols_list=self.initial_mols_list,
            population_size=self.population_size,
            scoring=self.dock_scoring, norm_func=self.norm_func, n_mol_fitness_terms=len(self.terms),
            plif_protein_fname=self.plif_protein_fname,
            min_tanimoto=self.min_tanimoto_filter,
            max_tanimoto=self.max_tanimoto_filter,
            seed=getattr(self, 'seed', None),
            diverse_fill=self.diverse_fill,
            scaffold_quota=self.scaffold_quota,
            **kwargs)
        logging.debug(f'finish mutate new replicas_populations for Iteration {self.n_iteration} ')

        if self.stop_if_converged:
            self.current_duplication_mol_iter_rate = current_duplication_mol_iter_rate
            if self.convergence_method == 'duplication':
                if current_duplication_mol_iter_rate >= self.convergence_rate:
                    self.duplication_mol_rate_iter_count += 1
                else:
                    self.duplication_mol_rate_iter_count = 0
                logging.warning(f'duplication_mol_rate_iter_count: {self.duplication_mol_rate_iter_count}')

            elif self.convergence_method == 'improvement':
                new_best_score = self.get_best_dock_score()
                if self.best_dock_score is not None and new_best_score is not None:
                    # FIX F19: qvina and vina-gpu matched neither of the two former branches
                    # ('gnina' and ['vina', 'smina']), so the counter never moved and the run never
                    # converged with those programs. Only gnina maximizes the score, every other
                    # program minimizes it - the same rule as in get_best_dock_score(). See FIXES.md
                    if self.dock_scoring == 'gnina':
                        improved = new_best_score > self.best_dock_score
                    else:
                        improved = new_best_score < self.best_dock_score
                    if improved:
                        self.duplication_mol_rate_iter_count = 0
                    else:
                        self.duplication_mol_rate_iter_count += 1

                logging.debug(f'improvement_mol_rate_iter_count: {self.duplication_mol_rate_iter_count}. '
                              f'Best score: {self.best_dock_score}. New score: {new_best_score}')

                self.best_dock_score = new_best_score
        else:
            self.duplication_mol_rate_iter_count = 0

        self.current_replicas_populations = new_replicas_population
        self.smi_uniq_pool = new_smi_uniq_pool
        self.n_mol = n_mol

        logging.debug(f'docking step Iteration {self.n_iteration} started')
        self.make_docking()
        logging.debug(f'docking step Iteration {self.n_iteration} finished')

        logging.debug(f'accept mutation Iteration {self.n_iteration} started')

        conn = self.get_conn()
        try:
            self.current_replicas_populations = mutation.accept_mutation(conn=conn,
                                                                         current_replicas_populations=self.current_replicas_populations,
                                                                         # ev_term=self.ev_term,
                                                                         n_mol_fitness_terms=len(self.terms),
                                                                         population_size=self.population_size,
                                                                         T_overall=self.T,
                                                                         initial_mols_list=self.initial_mols_list,
                                                                         random_object=self.random_object,
                                                                         return_duplicates=self.return_duplicates,
                                                                         scoring=self.dock_scoring,
                                                                         mode=self.gen_mode,
                                                                         elitism=self.elitism,
                                                                         fitness_sharing=self.fitness_sharing,
                                                                         diverse_fill=self.diverse_fill,
                                                                         scaffold_quota=self.scaffold_quota,
                                                                         archive_refresh_fraction=getattr(
                                                                             self,
                                                                             'archive_refresh_fraction',
                                                                             0.0),
                                                                         n_iteration=self.n_iteration,
                                                                         max_lifetime=self.max_lifetime,
                                                                         verbose=self.verbose,
                                                                         norm_func=self.norm_func,
                                                                         pool=self.pool)
            logging.debug(f'accept mutation Iteration {self.n_iteration} finished')
        finally:
            conn.close()

    def __create_first_generation(self, max_attempt=2, restart=False, rescore_only=False, ignore_source_3d=False, **kwargs):
        """Create the first replicas_populations, calculate the replicas_populations's fitness and
        """

        to_make_docking = self.insert_random_starting_structures_to_db()
        logging.debug(f'rescore_only: {rescore_only} and to_make_docking:{to_make_docking}')
        # remove source_mol_block if ignore_source_3d was passed:
        if ignore_source_3d:
            logging.warning('Ignore source 3d structures')
            to_make_docking = True
            with sqlite3.connect(self.out_dbname) as conn:
                conn.execute("""
                    UPDATE mols
                    SET source_mol_block = NULL
                    WHERE parent_id IS NULL
                """)

        self.make_docking(rescore_only=rescore_only and not to_make_docking)  # not to_make_docking)

        # FIX F23: without a single docked input molecule the run cannot start, and it used to fail
        # much later with a confusing error. The docking program, its config or the protein files
        # are the usual reason. See FIXES.md
        conn = self.get_conn()
        try:
            n_docked = list(conn.execute('SELECT COUNT(*) FROM mols WHERE docking_score IS NOT NULL'
                                         ' AND parent_id IS NULL'))[0][0]
            n_input = list(conn.execute('SELECT COUNT(*) FROM mols WHERE parent_id IS NULL'))[0][0]
        finally:
            conn.close()
        if not n_docked:
            raise RuntimeError(f'None of the {n_input} input molecules could be docked. Check the '
                               f'docking program (--program {self.dock_program}), its configuration '
                               f'(--config {self.config}) and the protein files it refers to.')

        self._create_init_mols(max_attempt=max_attempt, restart=restart,
                               tautomerization=self.tautomerization, **kwargs)

        self.random_object.shuffle(self.initial_data)

        self.current_replicas_populations, self.smi_uniq_pool = self._create_initial_population(
            smi_uniq_pool=self.smi_uniq_pool)
        # TODO add function score only to x-ray coordinates?
        # self.__make_docking(score_only=True)

        logging.debug(f'smi_uniq_pool: {self.smi_uniq_pool}')
        conn = self.get_conn()
        try:
            database.log_last_iteration_to_db(conn=conn,
                                              current_replicas_populations=self.current_replicas_populations,
                                              n_iteration=self.n_iteration)
        finally:
            conn.close()

        if self.calc_contrib:
            s = time.time()
            # self.close_pool()
            timed(get_atom_contribution.calculate_and_add_to_db_atom_contribution)(db_fname=self.out_dbname,
                                                                            population_replicas=self.current_replicas_populations,
                                                                            ncpu=self.ncpu, config=self.config,
                                                                            plif_protein_fname=self.plif_protein_fname,
                                                                            pool=self.pool,
                                                                            dock_scoring=self.dock_scoring)
            logging.debug(f'Finish atom contrib calculation for Iteration {self.n_iteration} in {round(time.time() - s, 3)} s')
            # self.open_pool(ncpu=min(self.population_size, self.ncpu * 10))  # IO bounded
            timed(self.assign_atom_contribution())

        self.calculate_chromosome_fitness()
        self.calculate_and_log_population_fitness()

        if self.mutation_rate < 1:
            crossover.create_or_update_crossover_db(self.mols_from_last_generation(),
                                                    db_fname_crossover=self.crossover_db,
                                                    radius=kwargs['radius'],
                                                    ncpu=self.ncpu)
        logging.info('Finish initial Iteration')

    def create_next_generation(self, **kwargs):
        """Create subsequent populations, calculate the replicas_populations fitness and
        """
        self.__create_new_population(**kwargs)
        logging.info(f'create_new_population Iteration {self.n_iteration} ')
        conn = self.get_conn()
        try:
            database.log_last_iteration_to_db(conn=conn,
                                              current_replicas_populations=self.current_replicas_populations,
                                              n_iteration=self.n_iteration)
        finally:
            conn.close()

        if self.calc_contrib:
            logging.debug(f'Start calculation of atom contribution for Iteration {self.n_iteration} ')
            s = time.time()
            # self.close_pool()
            get_atom_contribution.calculate_and_add_to_db_atom_contribution(db_fname=self.out_dbname,
                                                                            population_replicas=self.current_replicas_populations,
                                                                            ncpu=self.ncpu, config=self.config,
                                                                            plif_protein_fname=self.plif_protein_fname,
                                                                            pool=self.pool,
                                                                            dock_scoring=self.dock_scoring)
            logging.debug(f'End calculation of atom contribution for Iteration {self.n_iteration} in {round(time.time()-s, 3)} s')
            # self.open_pool(ncpu=min(self.population_size, self.ncpu * 10))  # IO bounded
            logging.debug(f'Start assignation of atom contribution for Iteration {self.n_iteration} ')
            s = time.time()
            self.assign_atom_contribution()
            logging.debug(f'End assignation of atom contribution for Iteration {self.n_iteration} in {round(time.time()-s, 3)} s')

        logging.debug(f'Start calculate population fitness for Iteration {self.n_iteration} ')
        timed(self.calculate_chromosome_fitness())
        timed(self.calculate_and_log_population_fitness())
        logging.debug(f'End calculate population fitness for Iteration {self.n_iteration} ')

        # self.rank_populations()

        if self.mutation_rate < 1:
            logging.debug(f'Start crossover db update for Iteration {self.n_iteration} ')
            crossover.create_or_update_crossover_db(self.mols_from_last_generation(),
                                                    db_fname_crossover=self.crossover_db,
                                                    radius=kwargs['radius'],
                                                    ncpu=self.ncpu)
            logging.debug(f'End crossover db update for Iteration {self.n_iteration} ')
        # if self.verbose:
        logging.debug("Iteration {0} Fitness: {1}\n".format(self.n_iteration, self.best_population()[0]))

    def restore_population_from_db(self):
        # to check/continue interrupted docking
        try:
            self.make_docking()

            logging.debug(f'Start restoring replicas_populations from db')
            conn = self.get_conn()
            try:
                self.current_replicas_populations, self.smi_uniq_pool, self.initial_mols_list, self.n_mol = (
                    database.restore_populations_fromdb(conn, return_duplicates=self.return_duplicates))
                checkpoint_iteration = database.get_population_checkpoint_iteration(conn)
                if checkpoint_iteration is not None:
                    self.n_iteration = checkpoint_iteration
                if len(self.current_replicas_populations) != 1:
                    raise ValueError('The stored run contains multiple populations, which is no longer supported. '
                                     'Please restart with a single population run.')
            finally:
                conn.close()

            logging.debug(
                f'Restored replicas_populations. Number of replicas populations: {len(self.current_replicas_populations)}\n'
                f'Population size: {[len(i.chromosomes) for i in self.current_replicas_populations]}')

            # self.replicas_populations = replicas_populations
            # self.smi_uniq_pool = smi_uniq_pool
            # self.n_mol = n_mol

            self.calculate_chromosome_fitness()
            self.calculate_and_log_population_fitness()

            self.open_pool(ncpu=min(self.population_size, self.ncpu))
            if self.calc_contrib:
                # self.close_pool()
                timed(get_atom_contribution.calculate_and_add_to_db_atom_contribution)(db_fname=self.out_dbname,
                                                                                population_replicas=self.current_replicas_populations,
                                                                                ncpu=self.ncpu, config=self.config,
                                                                                plif_protein_fname=self.plif_protein_fname,
                                                                                pool=self.pool,
                                                                                dock_scoring=self.dock_scoring)
                # self.open_pool(ncpu=min(self.population_size, self.ncpu * 10))  # IO bounded
                timed(self.assign_atom_contribution())
        finally:
            pass
            # self.close_pool()
            # if self.pool._state not in (mp_pool.CLOSE, mp_pool.TERMINATE):
            #     self.pool.close()
            #     self.pool.join()

    def get_dead_end_smis(self):
        """SMILES of the molecules which cannot generate anything new any more."""
        conn = self.get_conn()
        try:
            return database.get_dead_end_smis(conn)
        finally:
            conn.close()

    def __everything_is_dead(self):
        """
        FIX F22: True when every molecule of the populations and every seed molecule is a dead end
        and no docked, non-dead DB molecule can repair the population, i.e. the run cannot progress.
        See FIXES.md
        """
        dead_smis = self.get_dead_end_smis()
        if not dead_smis:
            return False
        population_smis = {mol.GetProp('__smi') for population in self.current_replicas_populations
                           for mol in population.chromosomes}
        seed_smis = {mol.GetProp('__smi') for mol in (self.initial_mols_list or [])}
        if not population_smis or not population_smis <= dead_smis or not seed_smis <= dead_smis:
            return False

        # A restored population can contain only dead molecules even though another docked, alive
        # DB molecule can replace them before mutation. In that case the search is not exhausted.
        conn = self.get_conn()
        try:
            return not database.get_alive_docked_mol_terms(conn)
        finally:
            conn.close()

    def __stop_if_everything_is_dead(self, before_iteration=False):
        """Log the exhausted-search reason and return True when no replacement can make progress."""
        if not self.__everything_is_dead():
            return False
        n_dead = len(self.get_dead_end_smis())
        timing = (f'before iteration {self.n_iteration}' if before_iteration
                  else f'after {self.n_iteration} iterations')
        logging.warning(f'The accessible chemical space is exhausted for these settings: every '
                        f'molecule of the population and every seed molecule is a dead end, and no '
                        f'docked non-dead replacement remains ({n_dead} molecules in total cannot '
                        f'generate anything new). Best score: {self.get_best_dock_score()}. '
                        f'Stop run {timing}')
        return True

    def get_n_saved_mols(self):
        """Return the number of generated molecules stored in the output DB.
        Starting structures are not counted.
        """
        conn = self.get_conn()
        try:
            return database.get_n_saved_mols(conn=conn)
        finally:
            conn.close()

    def __stop_by_n_saved_mols(self):
        """Check whether the requested number of molecules (max_n_mols) has been saved in DB.
        The run is also stopped if no new molecules were saved for the last --n_iter_converged iterations,
        because in this case the requested number of molecules can never be reached.
        :return: bool True if the run should be stopped
        """
        n_saved_mols = self.get_n_saved_mols()
        n_new_mols = n_saved_mols - self.n_saved_mols
        self.n_saved_mols = n_saved_mols
        logging.info(f'Iteration {self.n_iteration}: {n_new_mols} new molecules were saved in DB. '
                     f'Total: {n_saved_mols} of {self.max_n_mols} requested molecules')

        if n_saved_mols >= self.max_n_mols:
            logging.warning(f'The requested number of molecules has been saved in DB: '
                            f'{n_saved_mols} of {self.max_n_mols}. '
                            f'Best score: {self.get_best_dock_score()}. '
                            f'Stop run after {self.n_iteration} iterations')
            return True

        if n_new_mols > 0:
            self.n_iter_no_new_mols_count = 0
        else:
            self.n_iter_no_new_mols_count += 1
            if self.n_iter_no_new_mols_count >= self.n_iter_converged:
                logging.warning(f'No new molecules were saved in DB for the last '
                                f'{self.n_iter_no_new_mols_count} iterations, '
                                f'therefore the requested number of molecules ({self.max_n_mols}) cannot be reached. '
                                f'Only {n_saved_mols} molecules were saved. '
                                f'Best score: {self.get_best_dock_score()}. '
                                f'Stop run after {self.n_iteration} iterations')
                return True

        return False

    def run(self, rescore_only=False, ignore_source_3d=False, **kwargs):
        """
        :param rescore_only: bool
        :param kwargs:
        :return:
        """
        self.open_pool(ncpu=min(self.population_size, self.ncpu * 10))  # IO bounded

        # self.sigmoid_param_dict = dynamic_fitness.update_dynamic_gene_fitness(db_fname=self.out_dbname,
        #                                                                               ncpu=self.ncpu,
        #                                                                               sigmoid_param_dict=self.sigmoid_param_dict,
        #                                                                               terms=self.terms,
        #                                                                               plif_cutoff=self.plif_cutoff,
        #                                                                               fitness_chromosome_function=self.fitness_chromosome_function,
        #                                                                               max_rmsd=self.max_rmsd,
        #                                                                               terms_to_minimize=self.terms_to_minimize,
        #                                                                               terms_to_maximize=self.terms_to_maximize,
        #                                                                               iteration=self.n_iteration,
        #                                                                               update_db=True, pool=self.pool,
        #                                                                               molids=molids)
        self.sigmoid_param_dict = dynamic_fitness.get_sigmoid_param_dict(db_fname=self.out_dbname,
                                                                         terms=self.terms,
                                                                         cutoff_dict=self.cutoff_dict,
                                                                         terms_maximize=self.terms_to_maximize,
                                                                         terms_minimize=self.terms_to_minimize)

        try:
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
                self.__create_first_generation(max_attempt=2,
                                               rescore_only=rescore_only,
                                               ignore_source_3d=ignore_source_3d,
                                               **kwargs)
                logging.info(f'initial Iteration {self.n_iteration} created')
                # self.pool.close()
                # self.pool.join()
                # _POOL = None

            elif self.n_iteration == 0:
                logging.info(f'Restart initial iteration from Iteration {self.n_iteration}')
                self.make_docking()
                self.__create_first_generation(restart=True, max_attempt=2,
                                               rescore_only=rescore_only,
                                               ignore_source_3d=ignore_source_3d,
                                               **kwargs)
                logging.info(f'initial Iteration {self.n_iteration} created')
                # self.pool.close()
                # self.pool.join()
                # _POOL = None

            self.__log_population_diversity()
            self.__log_good_scaffold_diversity()

            # FIX F20: the pool of known molecules has to hold everything which is in DB before the
            # iterations start, otherwise a molecule can be generated again although it is stored
            # already. This is the place which is reached by all three ways into the loop: a new
            # run, a restart of the initial iteration (both create the first generation above, which
            # is what fills the DB) and a restart of a later iteration (restore_population_from_db()
            # in main()). See FIXES.md
            if not self.return_duplicates:
                conn = self.get_conn()
                try:
                    self.smi_uniq_pool.update(database.get_all_smis(conn))
                finally:
                    conn.close()
                logging.debug(f'{len(self.smi_uniq_pool)} molecules of the DB are known and will '
                              f'not be generated again')

            if self.max_n_mols is not None:
                self.n_saved_mols = self.get_n_saved_mols()
                if self.n_saved_mols >= self.max_n_mols:
                    logging.warning(f'{self.n_saved_mols} molecules are already stored in DB, which is not less than '
                                    f'the requested number of molecules ({self.max_n_mols}). '
                                    f'No iterations will be run.')
                    return

            if self.generations is not None:
                iterations = range(self.n_iteration + 1, self.generations + 1)
            else:
                # the run is limited by the number of saved molecules only
                iterations = itertools.count(self.n_iteration + 1)

            for self.n_iteration in iterations:
                if self.__stop_if_everything_is_dead(before_iteration=True):
                    break
                # self.pool = get_pool(ncpu=self.ncpu)
                s = time.time()
                logging.info(f'Start Iteration {self.n_iteration} ')
                self.create_next_generation(**kwargs)
                logging.info(f'Iteration {self.n_iteration} has been completed in {round(time.time() - s, 1)} s')
                self.__log_population_diversity()
                self.__log_good_scaffold_diversity()
                if self.__stop_if_everything_is_dead():
                    break

                if self.max_n_mols is not None and self.__stop_by_n_saved_mols():
                    break
                # FIX F19: the improvement method used a hard coded 10 instead of
                # --n_iter_converged, so the option silently did nothing for it. See FIXES.md
                if self.stop_if_converged and self.duplication_mol_rate_iter_count >= self.n_iter_converged:
                    if self.convergence_method == 'duplication':
                        reason = (f'the rate of duplicated molecules was >= {self.convergence_rate} '
                                  f'for the last {self.duplication_mol_rate_iter_count} iterations. '
                                  f'Last rate: {self.current_duplication_mol_iter_rate}. ')
                    else:
                        reason = (f'the best docking score did not improve for the last '
                                  f'{self.duplication_mol_rate_iter_count} iterations. ')
                    logging.warning(f'Run has converged. The stop_if_converged argument is used and '
                                    f'{reason}'
                                    f'Method: {self.convergence_method}. '
                                    f'Best score: {self.best_dock_score}. '
                                    f'Stop run after {self.n_iteration} iterations')
                    break
                # self.pool.close()
                # self.pool.join()
                # _POOL = None

        finally:
            if self.pool and self.pool._state not in (mp_pool.CLOSE, mp_pool.TERMINATE):
                self.pool.close()
                self.pool.join()
                # _POOL = None

    def __log_population_diversity(self):
        """Temporarily log active-population scaffold diversity for diversity experiments."""
        population_mols = [mol for population in self.current_replicas_populations
                           for mol in population.chromosomes]
        scaffolds = [molecules.get_diversity_scaffold(mol) for mol in population_mols]
        if not scaffolds:
            logging.debug(f'Iteration {self.n_iteration} population diversity: empty population')
            return

        n_failed = sum(scaffold is None for scaffold in scaffolds)
        valid_scaffolds = [scaffold for scaffold in scaffolds if scaffold is not None]
        if not valid_scaffolds:
            logging.debug(f'Iteration {self.n_iteration} population diversity: '
                          f'{len(scaffolds)} molecules, every scaffold calculation failed')
            return

        counts = Counter(valid_scaffolds)
        unique_smis = {
            mol.GetProp('__smi') if mol.HasProp('__smi')
            else Chem.MolToSmiles(Chem.RemoveHs(mol), canonical=True, isomericSmiles=True)
            for mol in population_mols}
        largest_scaffold, largest_count = max(counts.items(), key=lambda item: (item[1], item[0]))
        largest_fraction = largest_count / len(valid_scaffolds)
        logging.debug(
            f'Iteration {self.n_iteration} population diversity: {len(scaffolds)} molecules '
            f'({len(unique_smis)} unique), '
            f'{len(counts)} scaffolds, biggest group {largest_count} ({largest_fraction:.3f}), '
            f'biggest scaffold {largest_scaffold!r}, '
            f'ringless {sum(key.startswith("__ringless__:") for key in valid_scaffolds)}, '
            f'failed scaffold calculations {n_failed}')

    def __log_good_scaffold_diversity(self):
        """Temporarily log unique good scaffolds for the production scoring programs."""
        thresholds = {'qvina': ('<=', -12.0), 'gnina': ('>=', 7.5)}
        if self.dock_scoring not in thresholds:
            return

        operator, threshold = thresholds[self.dock_scoring]
        conn = self.get_conn()
        try:
            n_docked = conn.execute(
                'SELECT COUNT(*) FROM mols WHERE parent_id IS NOT NULL '
                'AND docking_score IS NOT NULL').fetchone()[0]
            good_rows = conn.execute(
                f'SELECT smi, iteration FROM mols WHERE parent_id IS NOT NULL '
                f'AND docking_score IS NOT NULL AND docking_score {operator} ?',
                (threshold,)).fetchall()
        finally:
            conn.close()

        scaffold_cache = getattr(self, '_diversity_scaffold_cache', {})
        first_good_iteration = {}
        n_failed = 0
        for smi, iteration in good_rows:
            if smi not in scaffold_cache:
                scaffold_cache[smi] = molecules.get_diversity_scaffold(Chem.MolFromSmiles(smi))
            scaffold = scaffold_cache[smi]
            if scaffold is None:
                n_failed += 1
                continue
            if iteration is not None:
                previous = first_good_iteration.get(scaffold)
                first_good_iteration[scaffold] = iteration if previous is None else min(previous, iteration)
        self._diversity_scaffold_cache = scaffold_cache

        n_scaffolds = len(first_good_iteration)
        rate = 1000 * n_scaffolds / n_docked if n_docked else 0.0
        n_new = sum(iteration == self.n_iteration for iteration in first_good_iteration.values())
        logging.debug(
            f'Iteration {self.n_iteration} good-scaffold diversity '
            f'({self.dock_scoring} {operator} {threshold:g}): {n_scaffolds} unique scaffolds in '
            f'{n_docked} docked generated molecules ({rate:.3f} per 1000), '
            f'{n_new} scaffolds first reached the threshold this iteration, '
            f'failed scaffold calculations {n_failed}')

    def __update_not_docked_mols(self, conn):
        # TODO save population and chromosome position? not randomly search but by coordinates in chromosome
        cur = conn.cursor()
        smi_failed_docking = list(chain.from_iterable(cur.execute(
            f"SELECT smi FROM mols WHERE iteration = {self.n_iteration} AND docking_score IS NULL")))
        cur.close()  # FIX M5: was closed twice. See FIXES.md
        if smi_failed_docking:
            logging.warning(f'Warning. There are molecules which cannot be docked: '
                            f'{", ".join(smi_failed_docking)} from the Iteration {self.n_iteration} '
                            f'It will be replaced by random mols from the current population.\n')
            # FIX F1: no randrange on a numpy Generator, the old loop replaced nothing and could not end. See FIXES.md
            smi_failed_docking_set = set(smi_failed_docking)
            # FIX F22: a dead end must not be copied into another slot. See FIXES.md
            dead_smis = self.get_dead_end_smis()
            for population in self.current_replicas_populations:
                for idx, chromosome in enumerate(population.chromosomes):
                    if chromosome.GetProp('__smi') in smi_failed_docking_set:
                        docked_idxs = [i for i, mol in enumerate(population.chromosomes)
                                       if i != idx and mol.GetProp('__smi') not in smi_failed_docking_set
                                       and mol.GetProp('__smi') not in dead_smis]
                        if not docked_idxs:
                            logging.warning(f'No successfully docked molecule is left in population '
                                            f'{population.n} to replace {chromosome.GetProp("_Name")} '
                                            f'({chromosome.GetProp("__smi")}) at the Iteration '
                                            f'{self.n_iteration}. The molecule is kept as is.')
                            continue
                        replacement_idx = int(self.random_object.choice(docked_idxs))
                        population.chromosomes[idx] = Chem.Mol(population.chromosomes[replacement_idx])

    def best_population(self):
        """Return the chromosome with the best fitness in the current
        generation.
        """
        best = self.rank_populations()[0]
        return best.fitness, best.chromosomes

    def get_best_dock_score(self):
        best_dock_score = None
        op = 'MAX' if self.dock_scoring == 'gnina' else 'MIN'
        with sqlite3.connect(self.out_dbname) as conn:
            cur = conn.cursor()
            res = cur.execute(f"SELECT {op}(docking_score) FROM mols WHERE (mol_fitness is NULL) or (mol_fitness > 1e-08);").fetchall()[0]
            if res and res[0] is not None:
                best_dock_score = float(res[0])
        return best_dock_score

    def get_topN_best_dock_smi(self, N, filt_mol_fitness=False):
        order = 'DESC' if self.dock_scoring == 'gnina' else 'ASC'
        filter = 'mol_fitness > 1e-08 AND docking_score IS NOT NULL' if filt_mol_fitness else 'docking_score IS NOT NULL'
        with sqlite3.connect(self.out_dbname) as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT smi FROM mols WHERE {filter} ORDER BY docking_score {order} LIMIT ?;",
                (N,))
            rows = cur.fetchall()
        return rows

    def last_generation(self):
        """Return members of the last generation as a generator function."""
        return ((member.fitness, member.chromosomes) for member
                in self.current_replicas_populations)

    def mols_from_last_generation(self):
        return [mol for member in self.current_replicas_populations for mol in member.chromosomes]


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
        self.fitness = 0  # TODO NONE?
        self.mutation = []  # list of the tuples (mutate_index, mutated_mol)
        self.idx_to_mutate = []  # list of the tuples (to_mutate_mol_index)
        self.idx_to_crossover = []  # list of the tuples (to_crossover_mol_index)
        self.best_mol = None
        self.best_mol_idx = None
        self.best_mol_set = set()
        self.best_dock_score = None

    def __repr__(self):
        """Return initialised Population representation in human-readable format
        """
        return repr((self.fitness, self.chromosomes))


def logistic_func(x, k, midpoint):
    """
    sigmoid activation function
    :param x:
    :param k:
    :param midpoint:
    :param not_return_zero:
    :return: sigmoid(x)
    """
    y = round(1 / (1 + math.exp(-k * (x - midpoint))), 3)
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


def fitness_gene(terms, sigmoid_param_dict, terms_to_minimize,
                 terms_to_maximize, cutoff_dict, plif_map):
    """
    fitness value for each gene
    :param cutoff_dict:
    :param sigmoid_param_dict:
    :param terms:
    :param terms_to_minimize:
    :param terms_to_maximize:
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
    # docking_score_scaled = logistic_func(terms[0], k=sigmoid_param_dict['curve_rate'][terms[0]],
    #                             midpoint=sigmoid_param_dict['midpoint'][terms[0]], not_return_zero=True)
    # # 400 -500
    # mw_scaled = logistic_func(terms[1], k=sigmoid_param_dict['curve_rate'][terms[1]],
    #                             midpoint=sigmoid_param_dict['midpoint'][terms[1]],
    #                             not_return_zero=True)
    # # 3-4
    # logP_scaled = logistic_func(terms[2], k=sigmoid_param_dict['curve_rate'][terms[2]],
    #                             midpoint=sigmoid_param_dict['midpoint'][terms[2]],
    #                             not_return_zero=True)
    # # 7-10
    # RTB_scaled = logistic_func(terms[3], k=sigmoid_param_dict['curve_rate'][terms[3]],
    #                             midpoint=sigmoid_param_dict['midpoint'][terms[3]],
    #                            not_return_zero=True)
    # # 120-140
    # tpsa_scaled = logistic_func(terms[4], k=sigmoid_param_dict['curve_rate'][terms[4]],
    #                             midpoint=sigmoid_param_dict['midpoint'][terms[4]],
    #                             not_return_zero=True)
    # # 0.3-0.2
    # fcsp3_bm_scaled = logistic_func(terms[5], k=100, midpoint=0.25)

    values_scaled = []
    # logging.debug(f'{terms}, {sigmoid_param_dict} '
    #               f'{terms_to_minimize}< '
    #               f'{terms_to_maximize}> '
    #               f'{cutoff_dict}')

    tanimoto_max_cutoff = cutoff_dict.get('tanimoto_max') if cutoff_dict else None

    for term_key, value in terms.items():
        if value is None:
            return 1e-08
        if cutoff_dict and term_key in cutoff_dict.keys():
            if term_key in terms_to_minimize and value > cutoff_dict[term_key]:
                return 1e-08
            if term_key in terms_to_maximize and value < cutoff_dict[term_key]:
                return 1e-08
        if term_key == 'tanimoto':
            # Tanimoto is used only as a filter, not a fitness contributor
            if tanimoto_max_cutoff is not None and round(value, 3) > tanimoto_max_cutoff:
                return 1e-08
            continue

        # if term_key == 'docking_score':
        # value_scaled = max(piecewise_asym_sigmoid(s=value,
        #                 mu1=sigmoid_param_dict['docking_score']['mu1'],
        #                 mu2=sigmoid_param_dict['docking_score']['mu2'],
        #                 tau1=sigmoid_param_dict['docking_score']['tau1'],
        #                 tau2=sigmoid_param_dict['docking_score']['tau2'],
        #                 score_best=sigmoid_param_dict['docking_score']['score_best'],
        #                 score_node=sigmoid_param_dict['docking_score']['score_node'],
        #                 score_worst=sigmoid_param_dict['docking_score']['score_worst'],
        #                 sign=sigmoid_param_dict['docking_score']['sign']),  0.0000001)
        # else:
        if term_key == 'plif_sim':
            value_scaled = dynamic_fitness.scale_plif_sim(x=value, plif_map=plif_map)
            # value_scaled = dynamic_fitness.scale_plif(x=value, plif_map=plif_map, k=3)
        # FIX M4: unreachable 'tanimoto' branch removed, it is only a filter. See FIXES.md
        else:
            value_scaled = max(logistic_func(value,
                                             k=sigmoid_param_dict[term_key]['curve_rate'],
                                             midpoint=sigmoid_param_dict[term_key]['midpoint']), 1e-07)
        values_scaled.append(value_scaled)

    if len(values_scaled) == 0:
        return 1.0

    fitness = pow(math.prod(values_scaled), 1 / len(values_scaled))
    logging.debug(f'Mol Fitness for a mol:{round(fitness, 3)}, {values_scaled} {terms}')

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
    # save gene_fitness to mol_to_mutate_withHs.__g_fitness and to db
    # multiply, square

    # median_fitness_genes = np.median([float(i.GetProp('_mol_fitness)) for i in chromosomes])
    mean_fitness_genes = np.mean([i.GetDoubleProp('_mol_fitness') for i in chromosomes])
    # median_diversity = calc_median_diversity(chromosomes)

    # return round(pow(mean_fitness_genes*mean_fitness_genes * median_diversity, 1/3), 3)
    return round(mean_fitness_genes, 3)


def log_dead_end_summary(g):
    """
    FIX F22: how much of the explored space turned out to be terminal, and how much of that was the
    machine (a mutation which ran into the timeout) rather than the chemistry. See FIXES.md

    :param g: the GeneticAlgorithm of the finished run
    """
    def percent(part, total):
        return f'{round(100 * part / total, 1)} %' if total else '0 %'

    conn = g.get_conn()
    try:
        n_dead_generated, n_generated, n_dead_seeds, n_seeds = database.get_dead_end_counts(conn)
        dead_smis = database.get_dead_end_smis(conn)
    finally:
        conn.close()

    timeout_fname = f'{os.path.splitext(g.out_dbname)[0]}_timeout_mols.log'
    n_timeout = 0
    if os.path.isfile(timeout_fname):
        with open(timeout_fname) as f:
            n_timeout = sum(1 for line in f if line.strip())

    population_smis = {mol.GetProp('__smi') for population in g.current_replicas_populations
                       for mol in population.chromosomes}
    n_dead_in_population = len(population_smis & dead_smis)
    n_dead = n_dead_generated + n_dead_seeds

    logging.info(f'Dead ends: {n_dead_generated} of {n_generated} generated molecules '
                 f'({percent(n_dead_generated, n_generated)}) and {n_dead_seeds} of {n_seeds} seed '
                 f'molecules ({percent(n_dead_seeds, n_seeds)}) cannot generate anything new any '
                 f'more. {n_timeout} of these {n_dead} molecules ran into the timeout '
                 f'({percent(n_timeout, n_dead)}'
                 f'{", listed in " + timeout_fname if n_timeout else ""}). '
                 f'Population at the end: {n_dead_in_population} of {len(population_smis)} '
                 f'molecules are dead ends.')


def fitness_sharing_type(value):
    """Argparse type for the inclusive whole-molecule similarity threshold."""
    threshold = float(value)
    if not 0 < threshold <= 1:
        raise argparse.ArgumentTypeError('must be greater than 0 and at most 1')
    return threshold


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
                        help='Seed for Random class')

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
                         help='maximum number of heavy atoms in a fragment to replace. '
                              'If it is not given, the CReM default (8) is used. '
                              'A molecule for which no replacement is found with these parameters '
                              'is searched once more with replace_cycles enabled, the other '
                              'parameters are not relaxed.')
    parser1.add_argument('--max_inc', default=None, type=int,
                         help='maximum change of a number of heavy atoms in replacing fragments to '
                              'a number of heavy atoms in replaced one. '
                              'If it is not given, it is calculated for every molecule from its MW '
                              'and --mw (the closer to the limit, the smaller the allowed growth).')
    parser1.add_argument('--min_inc', default=None, type=int,
                         help='minimum change of a number of heavy atoms in replacing fragments to '
                              'a number of heavy atoms in replaced one. A negative value means that '
                              'the replacing fragment may be smaller than the replaced one by that '
                              'number of heavy atoms. If it is not given, it is calculated for every '
                              'molecule from its MW.')

    parser2 = parser.add_argument_group('Genetic parameters')
    parser2.add_argument('--n_iteration', type=int, default=None, required=False,
                         help='Number of generations to evolve (5 by default).'
                              'If you want to continue from the previous last iteration (out db argument should be the '
                              'same as previous run) set the total number of generations you want to perform. '
                              'If --n_mols is used and this argument is omitted, the number of generations '
                              'is not limited and the run is stopped by the number of generated molecules only')
    parser2.add_argument('--n_mols', type=int, default=None, required=False,
                         help='Number of generated molecules to be saved in the output DB to stop the run. '
                              'The run is stopped after the first iteration in which the total number of generated '
                              'molecules stored in the output DB (molecules of the previous runs on the same DB are '
                              'counted as well) reaches this value, therefore the final number of molecules can be '
                              'slightly greater. If --n_iteration is supplied as well, the run is stopped by '
                              'whichever criterion is reached first. The run is also stopped if no new molecules were '
                              'saved for the last --n_iter_converged iterations. By default, the run is stopped by '
                              'the number of generations')
    parser.add_argument('--population_size', type=int, default=20, required=False,
                        help='Size of a replicas_populations')
    parser2.add_argument('--population_replicas', type=int, default=1, choices=[1], required=False,
                         help='Number of replicas populations. Multiple populations are no longer supported.')
    parser2.add_argument('--mutation_rate', type=float, default=1, choices=[1], required=False,
                         help='Rate of mutation operation. A value below 1 would pass the remaining '
                              'molecules of a population to the crossover, which is not implemented '
                              'yet, so only 1 is accepted: every molecule is mutated.')
    parser2.add_argument('--elitism', action='store_true', default=False,
                         help='Conserve the best fitted molecule to the new replicas_populations')
    # parser.add_argument('--gene_len', type=int, default=20, required=False,
    #                     help='Mutation: maximum length of each gene')
    parser2.add_argument('--fitness_sharing', default=None, type=fitness_sharing_type,
                         help='Opt-in diversity selection. Divide each temporary selection weight '
                              'by the number of unique candidates with whole-molecule Morgan-'
                              'fingerprint Tanimoto similarity greater than or equal to this value '
                              '(e.g. 0.7). '
                              'The fingerprints use radius 3, 2048 bits and chirality. The value '
                              'must be greater than 0 and at most 1; mol_fitness is not changed.')
    parser2.add_argument(
        '--scaffold_quota', default=None, type=int,
        help='Opt-in survival-mode population diversity. Select at most this many molecules of '
             'one diversity scaffold when possible, then fill missing positions from less '
             'historically explored scaffolds in the docked DB. Initial seeds take priority and '
             'may exceed the quota. If the quota is infeasible, population size is preserved with '
             'a logged fallback. Not supported in parallel mode.')
    parser2.add_argument(
        '--no_diverse_fill', dest='diverse_fill', action='store_false', default=True,
        help='Disable scaffold-aware DB archive filling. Population-external unique molecules are '
             'still preferred before recent-pool molecules and copies, but each stage uses fitness '
             'alone without scaffold priority or historical/current scaffold penalties.')
    parser2.add_argument(
        '--archive_refresh_fraction', default=0.0, type=float,
        help='In survival mode, reserve this fraction of every next population for molecules '
             'outside its previous population and current parent/child pool. The number of '
             'positions is rounded up. '
             'Must be between 0 and 1; 0 disables refresh.')
    parser2.add_argument('--max_lifetime', default=20, type=int,
                         help='To prevent population stagnation, count every iteration in which a '
                              'molecule remains in the population without an accepted child. Once '
                              'the counter has reached this value, restart it if it remains again.')
    parser2.add_argument('--mode', default='parallel', choices=['parallel', 'survival'],
                         help='GenCrem optimization mode')
    parser2.add_argument('--stop_if_converged', action='store_true', default=False,
                         help='Stop run when rate of duplicated mols >= 0.85 (this value can be changed via )'
                              'for the last --n_iter_converged iterations, '
                              'which mean that algorithm already explored local space '
                              'and cannot find more new solutions')
    parser2.add_argument('--n_iter_converged', default=5, type=int,
                         help='Stop run when rate of duplicated mols >= convergence_rate'
                              'for the last N  iterations, '
                              'which mean that algorithm already explored local space '
                              'and cannot find more new solutions')
    parser2.add_argument('--convergence_rate', default=0.85, type=float,
                         help='Stop run if --stop_if_converged argument is used '
                              'and rate of duplicated molecules >= --convergence_rate value '
                              'for the --n_iter_converged last iterations')
    parser2.add_argument('--convergence_method', default='duplication', type=str,
                         choices=['duplication', 'improvement'],
                         help='Stop run if --stop_if_converged argument is used.'
                              'duplication method: stop if for the 5 last iterations the duplicates rate'
                              ' in the population higher than --convergence_rate argument value.'
                              'Improvement method: Stop if for the last 5 iterations no improvment of docking score were shown.')

    # FIX F20: not generating known molecules is the default now. See FIXES.md
    parser.add_argument('--allow_duplicates', action='store_true', default=False,
                        help='Allow the generator to return a molecule which is already stored in '
                             'the output DB. By default a molecule is mutated until it produces a '
                             'molecule which is not in the DB yet, and a known molecule is returned '
                             'only when the molecule has no unknown replacement left.')
    parser.add_argument('--no_duplicates', action='store_true', default=False,
                        help='Deprecated, this is the default behaviour now. The option is still '
                             'accepted so that existing scripts keep working.')
    parser.add_argument('--no_contrib', action='store_true', default=False,
                        help='Do not use atom contribution')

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
    parser3.add_argument('--min_tanimoto', default=None, required=False,
                         type=arg_types.similarity_value_type,
                         help='minimum Tanimoto similarity to the original seed parent molecule. '
                              'Molecules below this threshold are filtered out.')
    parser3.add_argument('--max_tanimoto', default=None, required=False,
                         type=arg_types.similarity_value_type,
                         help='maximum Tanimoto similarity to the original seed parent molecule. '
                              'If set, molecules above this threshold are filtered out.')
    parser3.add_argument('--plif', default=None, required=False, nargs='*', type=arg_types.str_lower_type,
                         help='list of protein-ligand interactions compatible with ProLIF. Dot-separated names of each '
                              'interaction which should be observed for a ligand. Derive '
                              'these names from a reference ligand. Example: ASP115.HBDonor or ARG34.A.Hydrophobic. '
                              'Choose interaction type from '
                              '[Hydrophobic, HBDonor, HBAcceptor, Anionic, Cationic, CationPi, PiCation,'
                              ' FaceToFace, EdgeToFace, MetalAcceptor]')
    parser3.add_argument('--plif_map', metavar='scaled values for each plif similarity value'
                                               '0 contacts, 1 contact ... any Nth contacts',
                         default=None, required=False, type=float,
                         nargs='*', help='Example: 0 0.5 0.9 1')
    parser4 = parser.add_argument_group('Easydock parameters')
    parser4.add_argument('--no_tautomerization', action='store_true', default=False,
                         help='disable tautomerization of molecules during protonation (applicable to chemaxon only).')
    parser4.add_argument('--no_redock', action='store_true', default=False,
                         help='Do not run redocking for input sdf conformation. Use input conformation')
    parser4.add_argument('--ignore_source_3d', action='store_true', default=False,
                         help='Ignore input 3D information and rerun conformer preparation by easydock.')
    parser4.add_argument('--protonation', default=None, required=False,
                         # choices=['chemaxon', 'pkasolver', 'molgpka'],
                         help='choose a protonation program supported by EasyDock.')
    parser4.add_argument('--protein_h', metavar='protein.pdb', required=False, type=filepath_type,
                         help='PDB file with the same protein as for docking, but it should have all hydrogens explicit.'
                              # FIX F13: also required for the atom contribution. See FIXES.md
                              'Required for PLIF detection (--plif) and for the atom contribution '
                              'calculation, which is enabled unless --no_contrib is used.')
    parser4.add_argument('--program', metavar='STRING', default='vina',
                         required=False, choices=['vina', 'qvina', 'vina-gpu', 'gnina'],
                         help='name of a docking program. Choices: vina (default), gnina.')
    # parser4.add_argument('--maximize_docking',  action='store_true', default=False,
    #                      help='Maximize docking (exp. if Gnina CNN docking is used). Default: False')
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

    if args.n_iteration is not None and args.n_iteration < 1:
        raise ValueError(f'The number of generations should be a positive number: {args.n_iteration}')
    if args.n_mols is not None and args.n_mols < 1:
        raise ValueError(f'The number of molecules to be saved in DB should be a positive number: {args.n_mols}')
    if args.n_iteration is None and args.n_mols is None:
        # keep the previous default stop criterion if none of them was supplied
        args.n_iteration = 5

    # FIX C5: the run uses a copy of the config with absolute file names. See FIXES.md
    if args.config is not None:
        args.config = database.write_resolved_config(args.config)

    new_output_db = not os.path.isfile(args.output)
    if not new_output_db:
        logging.info('Output db is already existed')
        args_dict, tmpfiles = eadb.restore_setup_from_db(args.output)
        # this will ignore stored values of those args which were supplied via command line;
        # allowed command line args have precedence over stored ones, others will be ignored
        supplied_args = _normalize_supplied_restart_args(get_supplied_args(parser))
        # FIX F22: the dead end marks are only valid for the fragment DB they were made with
        stored_fragment_db = args_dict.get('db')
        # allow update of only given arguments
        # FIX C5: --config may be updated on a restart. See FIXES.md
        supplied_args = tuple(arg for arg in supplied_args if arg in ['output', 'db',
                                                                      'hostfile', 'ncpu',
                                                                      'n_iteration', 'n_mols',
                                                                      'config', 'fitness_sharing',
                                                                      'diverse_fill',
                                                                      'scaffold_quota',
                                                                      'archive_refresh_fraction'])
        for arg in supplied_args:
            # A newly introduced option is absent from output DBs created by an older version.
            args_dict.pop(arg, None)
        args.__dict__.update(args_dict)
        if 'n_mols' in supplied_args and 'n_iteration' not in supplied_args:
            # continue the previous run with the molecule number criterion only,
            # otherwise the stored number of generations would be applied
            args.n_iteration = None
        if args.population_replicas != 1:
            raise ValueError('Multiple populations per run are no longer supported. '
                             'Stored population_replicas value must be 1.')
        # FIX F21: the crossover is not finished, so a run which used it cannot be continued
        if args.mutation_rate != 1:
            raise ValueError(f'The stored mutation_rate is {args.mutation_rate}, so this run used '
                             f'the crossover, which is not implemented yet. Only mutation_rate 1 '
                             f'is supported.')
        if 'db' in supplied_args and stored_fragment_db != args.db:
            n_cleared = database.clear_dead_ends(args.output)
            logging.warning(f'Another fragment DB is used ({stored_fragment_db} -> {args.db}), so '
                            f'the dead end marks of {n_cleared} molecules were removed: they can '
                            f'have replacements again.')

        iteration = database.get_last_iter_from_db(args.output)
        # FIX F3: reachable now, get_last_iter_from_db returns None for an empty DB. See FIXES.md
        if iteration is None:
            raise IOError(f'The last iteration could not be retrieved from {args.output}: the DB '
                          f'contains no molecules. Remove the DB to start a new run or check that '
                          f'the correct output DB was supplied.')
        with sqlite3.connect(args.output) as conn:
            checkpoint_iteration = database.get_population_checkpoint_iteration(conn)
        if checkpoint_iteration is None and iteration != 1:
            raise RuntimeError(
                f'{args.output} has no exact population checkpoint and cannot be continued. '
                f'Output DBs created before zgenetic_population_state are not supported.')
        # make_docking = True
        restore_iteration = (checkpoint_iteration if checkpoint_iteration is not None
                             else iteration - 1)
        if checkpoint_iteration is not None and checkpoint_iteration < iteration - 1:
            logging.warning(
                f'The DB contains molecules through iteration {iteration - 1}, but its latest '
                f'complete population checkpoint is iteration {checkpoint_iteration}. Resume '
                f'from the checkpoint; molecules saved by the interrupted later iteration remain '
                f'in the archive.')
        logging.info(f'Start iteration from Iteration {restore_iteration} ')

    else:
        iteration = None
        checkpoint_iteration = None

    if args.population_size < 1:
        raise ValueError(f'Population size should be a positive number: {args.population_size}')
    if args.scaffold_quota is not None and args.scaffold_quota < 1:
        raise ValueError(f'scaffold_quota must be a positive integer: {args.scaffold_quota}')
    if args.scaffold_quota is not None and args.mode != 'survival':
        raise ValueError('--scaffold_quota is currently supported only with --mode survival')
    if not 0 <= args.archive_refresh_fraction <= 1:
        raise ValueError('archive_refresh_fraction must be between 0 and 1: '
                         f'{args.archive_refresh_fraction}')
    if args.archive_refresh_fraction > 0 and args.mode != 'survival':
        raise ValueError('--archive_refresh_fraction is supported only with --mode survival')
    if args.n_iter_converged < 1:
        raise ValueError(f'n_iter_converged should be a positive number: {args.n_iter_converged}')
    if not 0 <= args.convergence_rate <= 1:
        raise ValueError(f'convergence_rate should be between 0 and 1: {args.convergence_rate}')
    if args.config is None or not os.path.isfile(args.config):
        raise FileNotFoundError(f'A docking configuration file is required: {args.config}')
    if args.db is None or not os.path.isfile(args.db):
        raise FileNotFoundError(f'A CReM fragment database is required: {args.db}')
    if new_output_db and (args.input_frags is None or not os.path.isfile(args.input_frags)):
        raise FileNotFoundError(f'Input molecules are required for a new run: {args.input_frags}')

    # FIX C5: a config with missing files is reported at startup. See FIXES.md
    if args.config is not None:
        missing_config_files = database.get_missing_config_files(args.config)
        if missing_config_files:
            raise FileNotFoundError(
                'The docking config refers to files which do not exist: '
                + ', '.join(f'{key} = {value}' for key, value in missing_config_files)
                + '. Supply a valid config with --config.')

    # FIX F13: required exactly for --plif and for the atom contribution. See FIXES.md
    if args.plif is not None and not args.plif:
        raise ValueError('--plif requires at least one interaction')
    if args.plif_map is not None:
        if args.plif is None:
            raise ValueError('--plif_map requires --plif')
        if len(args.plif) + 1 != len(args.plif_map):
            raise ValueError('The number of --plif_map values must equal the number of --plif '
                             f'interactions plus one: expected {len(args.plif) + 1}, '
                             f'got {len(args.plif_map)}')
    if args.plif is not None or not args.no_contrib:
        if args.protein_h is None or not os.path.isfile(args.protein_h):
            required_by = []
            if args.plif is not None:
                required_by.append('PLIF detection (--plif)')
            if not args.no_contrib:
                required_by.append('atom contribution calculation (disable it with --no_contrib)')
            raise FileNotFoundError(f'--protein_h is required for {" and ".join(required_by)}, '
                                    f'but the protein file is missing or was not supplied: '
                                    f'{args.protein_h}. Calculation was aborted.')

    if new_output_db:
        database.create_db(args.output, args, args_to_save=['protein_h'])
        database.add_genetic_columns(args.output)

    database.ensure_column_exists(args.output, 'mols', 'tanimoto', 'REAL')
    # FIX F22: molecules which cannot generate anything new any more. See FIXES.md
    database.ensure_column_exists(args.output, 'mols', 'dead_end', 'INTEGER DEFAULT 0')
    database.ensure_column_exists(args.output, 'mols', 'scaffold', 'TEXT DEFAULT NULL')
    if args.diverse_fill or args.scaffold_quota is not None:
        with sqlite3.connect(args.output) as conn:
            n_scaffolds_filled, n_scaffolds_failed = database.ensure_diversity_scaffolds(conn)
        logging.info(f'Diversity scaffold data: {n_scaffolds_filled} DB molecules '
                     f'backfilled, {n_scaffolds_failed} failed')

    if args.hostfile is not None:
        from dask.distributed import Client

        with open(args.hostfile) as f:
            hosts = [line.strip() for line in f]
        dask_client = Client(hosts[0] + ':8786', connection_limit=2048)
    else:
        dask_client = None

    # FIX C1: docking backends moved to easydock.dock, pred_dock_time only in vina_dock. See FIXES.md
    if args.program in ('vina', 'gnina', 'vina-gpu', 'qvina'):
        module_name = {'vina': 'vina_dock',
                       'gnina': 'gnina_dock',
                       'vina-gpu': 'vinagpu_dock',
                       'qvina': 'qvina_dock'}[args.program]
        mol_dock = _import_easydock_dock_module(module_name).mol_dock
        pred_dock_time = _import_easydock_dock_module('vina_dock').pred_dock_time
    else:
        raise ValueError(f'Incorrect docking program argument was supplied: {args.program}')

    # try:
    g = GeneticAlgorithm(source_fname=args.input_frags, out_dbname=args.output,
                         tautomerization=not args.no_tautomerization,
                         generations=args.n_iteration,
                         max_n_mols=args.n_mols,
                         mol_dock_func=mol_dock, priority_func=pred_dock_time,
                         config=args.config, population_replicas=args.population_replicas,
                         elitism=args.elitism,
                         mutation_rate=args.mutation_rate,
                         fitness_sharing=args.fitness_sharing,
                         diverse_fill=args.diverse_fill,
                         scaffold_quota=args.scaffold_quota,
                         archive_refresh_fraction=args.archive_refresh_fraction,
                         crem_dbname=args.db,
                         maximise_fitness=True,
                         population_size=args.population_size,
                         max_mw=args.mw, max_rmsd=args.rmsd, max_rtb=args.rtb,
                         max_logp=args.logp, max_tpsa=args.tpsa,
                         verbose=True,
                         ncpu=args.ncpu,
                         seed=args.seed, prefix=args.prefix,
                         protonation=args.protonation,
                         dask_client=dask_client,
                         plif_list=args.plif,
                         plif_sim_map=args.plif_map,
                         min_tanimoto=args.min_tanimoto,
                         max_tanimoto=args.max_tanimoto,
                         protein_h=args.protein_h,
                         dock_program=args.program,
                         fitness_chromosome_function=fitness_gene,
                         fitness_population_function=fitness_func,
                         return_duplicates=args.allow_duplicates and not args.no_duplicates,
                         max_lifetime=args.max_lifetime,
                         gen_mode=args.mode,
                         no_contrib=args.no_contrib,
                         norm_func='softmax',
                         stop_if_converged=args.stop_if_converged,
                         convergence_rate=args.convergence_rate,
                         convergence_method=args.convergence_method,
                         n_iter_converged=args.n_iter_converged
                         )

    # gen_params = dict(vars(g))
    # for rm_atrr in ['dask_client', 'smi_uniq_pool_per_population', 'db_access', 'random_object',
    #                 'n_mol', 'fitness_population_function', 'fitness_chromosome_function']:
    #     del gen_params[rm_atrr]
    #
    # database.add_genetic_columns(args.output)
    # database.save_genetic_params(fname=args.output, param=yaml.dump(gen_params))

    if iteration is not None:
        if checkpoint_iteration is not None or iteration != 1:
            # make func set attr?
            g.n_iteration = (checkpoint_iteration if checkpoint_iteration is not None
                             else iteration - 1)
            g.restore_population_from_db()
        else:
            g.n_iteration = 0

    attr = dict(vars(g))
    logging.info(f'Setting {attr}\n')

    s = time.time()

    try:
        g.run(rescore_only=args.no_redock, radius=args.radius, min_freq=args.min_freq,
          replace_cycles=args.replace_cycles,
          max_inc=args.max_inc, min_inc=args.min_inc,
          max_size=args.max_size, ignore_source_3d=args.ignore_source_3d)

        logging.debug(f'Finish {g.n_iteration} in {round(time.time() - s, 3)} s. \n'
                  f'Final best docking score ({g.dock_scoring}): {g.get_best_dock_score()}')
        log_dead_end_summary(g)
    finally:
        logging.debug(f'Finish {g.n_iteration} in {round(time.time() - s, 3)} s')

    # except Exception as e:
    #     logging.debug(f'Got critical Exception: {e}.\n Finish {g.n_iteration} in {round(time.time() - s, 3)} s')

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
