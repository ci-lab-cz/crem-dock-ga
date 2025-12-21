# GenCReM: molecule optimization, scaffold decoration, de novo generation

## Features
- Based on a genetic algorithm (GA)
- Uses CReM[1] engine to generate feasible and synthetically accessible molecules
- Easy to specify physicochemical property limits for generated molecules
- Optimizes docking score and/or number of protein-ligand interactions, and/or RMSD
- Indirect control of synthetic accessibility by CReM parameters  

## Dependencies
* **Python (>=3.11)**

## Installation
```
conda env create --file environment.yaml
conda activate gencrem

```

```
pip install git+https://github.com/drrdom/crem.git
pip install git+https://github.com/ci-lab-cz/easydock.git

git clone https://github.com/ci-lab-cz/crem-dock-ga.git
```
For protonation, install required packages (MolGPKA, UNI-PKA, etc.) from the [easydock installation page](https://github.com/ci-lab-cz/easydock).

## Usage

> [!NOTE]
Fragment databases are required for the CReM generator and can be found [here](https://qsar4u.com/pages/crem.php).

```
python gencrem.py -h

usage: gencrem.py [-h] [-i FILENAME] -o FILENAME [--hostfile FILENAME] [--log FILENAME] [--prefix STRING] [-c NCPU] [--seed SEED] [-d fragments.db] [-r RADIUS]
                  [--min_freq MIN_FREQ] [--replace_cycles] [--max_size MAX_SIZE] [--max_inc MAX_INC] [--min_inc MIN_INC] [--n_iteration N_ITERATION]
                  [--population_size POPULATION_SIZE] [--population_replicas {1}] [--mutation_rate MUTATION_RATE] [--elitism] [--minimize_fitness]
                  [--max_lifetime MAX_LIFETIME] [--mode {parallel,survival}] [--norm_func {softmax,piecewise}] [--stop_if_converged]
                  [--convergence_rate CONVERGENCE_RATE] [--convergence_method {duplication,improvement}] [--no_duplicates] [--no_contrib] [--rmsd RMSD] [--mw MW]
                  [--rtb RTB] [--logp LOGP] [--tpsa TPSA] [--plif [PLIF ...]] [--plif_cutoff NUMERIC]
                  [--plif_map [scaled values for each plif similarity value0 contacts, 1 contact ... any Nth contacts ...]] [--no_tautomerization] [--no_redock]
                  [--protonation PROTONATION] [--protein_h protein.pdb] [--program STRING] [--config FILENAME]

Fragment mutation within binding pocket with Autodock Vina.

options:
  -h, --help            show this help message and exit
  -i FILENAME, --input_frags FILENAME
                        SMILES file with input fragments/molecules or SDF file with 3D coordinates of pre-aligned input fragments (e.g. from PDB complexes). If SDF contain
                        <protected_user_ids> field (comma-separated 1-based indices) these atoms will be protected from mutation. This argument can be omitted if an
                        existed output DB is specified, then docking will be continued from the last successful iteration. Optional. (default: None)
  -o FILENAME, --output FILENAME
                        SQLite DB with docking results. If an existed DB was supplied input fragments will be ignored if any and the program will continue docking
                        from the last successful iteration. (default: None)
  --hostfile FILENAME   text file with addresses of nodes of dask SSH cluster. The most typical, it can be passed as $PBS_NODEFILE variable from inside a PBS script.
                        The first line in this file will be the address of the scheduler running on the standard port 8786. If omitted, calculations will run on a
                        single machine as usual. (default: None)
  --log FILENAME        log file to collect progress and debug messages. If omitted, the log file with the same name as output DB will be created. (default: None)
  --prefix STRING       prefix which will be added to all names. This might be useful if multiple runs are made which will be analyzed together. (default: None)
  -c NCPU, --ncpu NCPU  number of cpus. (default: 24)
  --seed SEED           Seed for Random class (default: None)
  --population_size POPULATION_SIZE
                        Size of a replicas_populations (default: 20)
  --no_duplicates       Do not allow generating duplicates candidates which were already generated (default: False)
  --no_contrib          Do not use atom contribution (default: False)

CReM parameters:
  -d fragments.db, --db fragments.db
                        SQLite DB with fragment replacements. (default: None)
  -r RADIUS, --radius RADIUS
                        context radius for replacement. (default: 3)
  --min_freq MIN_FREQ   the frequency of occurrence of the fragment in the source database. (default: 0)
  --replace_cycles      looking for replacement of a fragment containing cycles irrespectively of the fragment size. (default: False)
  --max_size MAX_SIZE   maximum number of heavy atoms in a fragment to replace.By default, calculate automatically based on docking score.The user preset value will
                        be ignored for the molecules with no replacements with such parameters. (default: None)
  --max_inc MAX_INC     maximum change of a number of heavy atoms in replacing fragments to a number of heavy atoms in replaced one.By default, calculate
                        automatically based on MW.The user preset value will be ignored for the molecules with no replacements with such parameters. (default: None)
  --min_inc MIN_INC     default minimum change of a number of heavy atoms in replacing fragments to a number of heavy atoms inreplaced one. Negative value means that
                        the replacing fragments would be smaller than the replacedone on a specified number of heavy atoms. By default, calculate automatically based
                        on MW.The user preset value will be ignored for the molecules with no replacements with such parameters. (default: None)

Genetic parameters:
  --n_iteration N_ITERATION
                        Number of generations to evolve.If you want to continue from the previous last iteration (out db argument should be the same as previous run)
                        set the total number of generations you want to perform (default: 5)
  --mutation_rate MUTATION_RATE
                        Rate of mutation operation (default: 0.7)
  --elitism             Conserve the best fitted molecule to the new replicas_populations (default: False)
  --minimize_fitness    To minimize fitness. Default: to maximise (default: False)
  --max_lifetime MAX_LIFETIME
                        To prevent population stagnation restart molecule to the initial molecule if molecule stays for 20 generations in a row. (default: 20)
  --mode {parallel,survival}
                        GenCrem optimization mode (default: parallel)
  --norm_func {softmax,piecewise}
                        GenCrem fitness normalization function (default: softmax)
  --stop_if_converged   Stop run when rate of duplicated mols >= 0.85 (this value can be changed via )for the last 5 iterations, which mean that algorithm already
                        explored local space and cannot find more new solutions (default: False)
  --convergence_rate CONVERGENCE_RATE
                        Stop run if --stop_if_converged argument is used and rate of duplicated molecules >= --convergence_rate value for the 5 last iterations
                        (default: 0.85)
  --convergence_method {duplication,improvement}
                        Stop run if --stop_if_converged argument is used.duplication method: stop if for the 5 last iterations the duplicates rate in the population
                        higher than --convergence_rate argument value.Improvement method: Stop if for the last 5 iterations no improvment of docking score were shown.
                        (default: duplication)

Additional molecule parameters:
  --rmsd RMSD           maximum allowed RMSD value relative to a compound to pass on the next iteration. By default, no filtration (default: None)
  --mw MW               maximum ligand molecular weight to pass on the next iteration. (default: 450)
  --rtb RTB             maximum allowed number of rotatable bonds in a compound. (default: 5)
  --logp LOGP           maximum allowed logP of a compound. (default: 4)
  --tpsa TPSA           maximum allowed TPSA of a compound. (default: 120)
  --plif [PLIF ...]     list of protein-ligand interactions compatible with ProLIF. Dot-separated names of each interaction which should be observed for a ligand.
                        Derive these names from a reference ligand. Example: ASP115.HBDonor or ARG34.A.Hydrophobic. Choose interaction type from [Hydrophobic,
                        HBDonor, HBAcceptor, Anionic, Cationic, CationPi, PiCation, FaceToFace, EdgeToFace, MetalAcceptor] (default: None)
  --plif_cutoff NUMERIC
                        cutoff of Tversky similarity, value between 0 and 1. (default: 1)
  --plif_map [scaled values for each plif similarity value 0 contacts, 1 contact ... any Nth contacts ...]
                        Example: 0 0.5 0.9 1 (default: None)

Easydock parameters:
  --no_tautomerization  disable tautomerization of molecules during protonation (applicable to chemaxon only). (default: False)
  --no_redock           Do not run redocking for input sdf conformation. Use input conformation (default: False)
  --protonation PROTONATION
                        choose a protonation program supported by EasyDock. (default: None)
  --protein_h protein.pdb
                        PDB file with the same protein as for docking, but it should have all hydrogens explicit.Required for PLIF detection. (default: None)
  --program STRING      name of a docking program supported by EasyDock
  --config FILENAME     YAML file with parameters used by docking program. vina.yml protein: path to pdbqt file with a protein protein_setup: path to a text file with
                        coordinates of a binding site gnina.yml (default: None)
```

## Quick Start
```
gencrem.py -i example/2btr_A_ligand_protected_atoms.sdf -o output.db \
  -d chembl33_f5.db --protein_h example/2btr_A_H.pdb \
  --config example/config_easydock_gnina.yaml \
  --population_size 10 --max_size 10 \
  --seed 1024  --mutation_rate 1 \
  --n_iteration 100 --no_tautomerization \
  --program gnina --protonation molgpka \
  --radius 3 --no_duplicates \
  --mode survival --elitism --norm_func softmax \
   --stop_if_converged --max_lifetime 15 \
   --convergence_rate 0.9 --convergence_method duplication \
   --no_redock
   
```

## Advanced Features

### Protein-ligand interaction fingerprints (ProLIF) generation
To force GenCReM to preserve important contacts, use additional arguments:
```
--plif leu83.a.hbdonor leu83.a.hbacceptor --plif_cutoff 0.5 --plif_map 0 0.5 0.9
```

### Preserve the substructure/scaffold of the input molecule
> [!NOTE] 
- Input SDF should not contain hydrogens, or hydrogens should be listed after heavy atoms; otherwise protected IDs can be broken and will not be correctly transferred to child molecules.
- List atom indices to protect as a `protected_user_ids` property in the SDF file for each molecule (see `example/2btr_A_ligand_protected_atoms.sdf`).
- Indices of preserved atoms should start from 1.
- Example SDF molecule property:
```
<protected_user_ids>
3,4,5,6,7,8,19
```

### Early stop when no new molecules are found for the last N iterations (5 by default), which means the algorithm has already explored local space and cannot find more new solutions
```
--stop_if_converged - to use preliminary stop mode
```
```
--convergence_rate 0.9 - if 90% of new molecules are seen already in the previous iteration  
```
```
--convergence_method duplication/improvement (default: duplication)
Methods:
duplication - stop if for the last --n_iter_converged iterations the duplicate rate in the population is higher than the --convergence_rate argument value.
improvement - stop if for the last --n_iter_converged iterations no improvement of docking score was shown.
```
```
--n_iter_converged 5 - stop if for the last 5 iterations convergence is reached
```

### Maximum lifetime of a molecule
Reset a molecule to a random initial seed molecule if it couldn't improve for `--max_lifetime` iterations in a row.  

## References
1) Polishchuk, P., CReM: Chemically reasonable mutations framework for structure generation, Journal of Cheminformatics, 2020, 12, 1, 1-18.
