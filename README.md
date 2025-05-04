## Dependency
* **Python (>=3.9)**
* **RDKit**  
* **AutoDock Vina**
* **Meeko**
* **Scipy**
* **Scikit-learn**
* **CReM (>= 0.2.7)**
* **ProLIF**

## Installation
```
conda create -n vina
conda activate vina
```

Install dependencies from conda
```
conda install -c conda-forge python=3.9 numpy rdkit dask distributed scipy scikit-learn
```

Install dependencies from pip and github
```
pip install vina easydock crem meeko
```

Install ProLIF with corrected SMARTS patterns
```
conda install -c conda-forge prolif=1.1.0
pip install prolif==1.1.0
```

## Usage

> [!CAUTION] 
Input SDF should not contain hydrogens or hydrogens should be listed after heavy atoms, otherwise protected ids can be broken and will not be correctly transferred to child molecules

### Usage Example
```
mutation.py -i starting_fragments.smi -o output.db -d replacements_sa2_f5.db  --protein_h protein_H.pdb --config config.yml --population_size 5 --gene_len 5 --min_atoms 1 --max_atoms 10 --seed 1024  --mutation_probability 1 --n_iteration 10 --rmsd 2

```

### Mutation.py
```
usage: gencrem.py [-h] [-i FILENAME] -o FILENAME [--hostfile FILENAME]
                  [--log FILENAME] [--prefix STRING] [-c NCPU] [--seed SEED]
                  [-d fragments.db] [-r RADIUS] [--min_freq MIN_FREQ]
                  [--replace_cycles] [--max_size MAX_SIZE] [--max_inc MAX_INC]
                  [--min_inc MIN_INC] [--n_iteration N_ITERATION]
                  [--population_size POPULATION_SIZE]
                  [--population_replicas POPULATION_REPLICAS]
                  [--mutation_rate MUTATION_RATE] [--elitism]
                  [--minimize_fitness] [--max_lifetime MAX_LIFETIME]
                  [--mode {parallel,survival}] [--no_duplicates]
                  [--no_contrib] [--rmsd RMSD] [--mw MW] [--rtb RTB]
                  [--logp LOGP] [--tpsa TPSA] [--plif [PLIF ...]]
                  [--plif_cutoff NUMERIC] [--no_tautomerization]
                  [--protonation {chemaxon,pkasolver,molgpka}]
                  [--protein_h protein.pdb] [--program STRING]
                  [--config FILENAME]

Fragment mutation within binding pocket with Autodock Vina.

options:
  -h, --help            show this help message and exit
  -i FILENAME, --input_frags FILENAME
                        SMILES file with input fragments or SDF file with 3D
                        coordinates of pre-aligned input fragments (e.g. from
                        PDB complexes). If SDF contain <protected_user_ids>
                        field (comma-separated 1-based indices) these atoms
                        will be protected from mutation. This argument can be
                        omitted if an existed output DB is specified, then
                        docking will be continued from the last successful
                        iteration. Optional. (default: None)
  -o FILENAME, --output FILENAME
                        SQLite DB with docking results. If an existed DB was
                        supplied input fragments will be ignored if any and
                        the program will continue docking from the last
                        successful iteration. (default: None)
  --hostfile FILENAME   text file with addresses of nodes of dask SSH cluster.
                        The most typical, it can be passed as $PBS_NODEFILE
                        variable from inside a PBS script. The first line in
                        this file will be the address of the scheduler running
                        on the standard port 8786. If omitted, calculations
                        will run on a single machine as usual. (default: None)
  --log FILENAME        log file to collect progress and debug messages. If
                        omitted, the log file with the same name as output DB
                        will be created. (default: None)
  --prefix STRING       prefix which will be added to all names. This might be
                        useful if multiple runs are made which will be
                        analyzed together. (default: None)
  -c NCPU, --ncpu NCPU  number of cpus. (default: 64)
  --seed SEED           Seed for random generations (default: None)
  --population_size POPULATION_SIZE
                        Size of a replicas_populations (default: 20)
  --no_duplicates       Do not allow generating duplicates candidates which
                        were already generated (default: False)
  --no_contrib          Do not use atom contribution (default: False)

CReM parameters:
  -d fragments.db, --db fragments.db
                        SQLite DB with fragment replacements. (default: None)
  -r RADIUS, --radius RADIUS
                        context radius for replacement. (default: 3)
  --min_freq MIN_FREQ   the frequency of occurrence of the fragment in the
                        source database. (default: 0)
  --replace_cycles      looking for replacement of a fragment containing
                        cycles irrespectively of the fragment size. (default:
                        False)
  --max_size MAX_SIZE   maximum number of heavy atoms in a fragment to
                        replace.By default, calculate automatically based on
                        docking score.The user preset value will be ignored
                        for the molecules with no replacements with such
                        parameters. (default: None)
  --max_inc MAX_INC     maximum change of a number of heavy atoms in replacing
                        fragments to a number of heavy atoms in replaced
                        one.By default, calculate automatically based on
                        MW.The user preset value will be ignored for the
                        molecules with no replacements with such parameters.
                        (default: None)
  --min_inc MIN_INC     default minimum change of a number of heavy atoms in
                        replacing fragments to a number of heavy atoms
                        inreplaced one. Negative value means that the
                        replacing fragments would be smaller than the
                        replacedone on a specified number of heavy atoms. By
                        default, calculate automatically based on MW.The user
                        preset value will be ignored for the molecules with no
                        replacements with such parameters. (default: None)

Genetic parameters:
  --n_iteration N_ITERATION
                        Number of generations to evolve.If you want to
                        continue from the previous last iteration (out db
                        argument should be the same as previous run) set the
                        total number of generations you want to perform
                        (default: 5)
  --population_replicas POPULATION_REPLICAS
                        Number of replicas populations (default: 1)
  --mutation_rate MUTATION_RATE
                        Rate of mutation operation (default: 0.7)
  --elitism             Conserve the best fitted molecule to the new
                        replicas_populations (default: False)
  --minimize_fitness    To minimize fitness. Default: to maximise (default:
                        False)
  --max_lifetime MAX_LIFETIME
                        To prevent population stagnation restart molecule to
                        the initial molecule if molecule stays for 20
                        generations in a row. (default: 20)
  --mode {parallel,survival}
                        GenCrem optimization mode (default: parallel)

Additional molecule parameters:
  --rmsd RMSD           maximum allowed RMSD value relative to a compound to
                        pass on the next iteration. By default, no filtration
                        (default: None)
  --mw MW               maximum ligand molecular weight to pass on the next
                        iteration. (default: 450)
  --rtb RTB             maximum allowed number of rotatable bonds in a
                        compound. (default: 5)
  --logp LOGP           maximum allowed logP of a compound. (default: 4)
  --tpsa TPSA           maximum allowed TPSA of a compound. (default: 120)
  --plif [PLIF ...]     list of protein-ligand interactions compatible with
                        ProLIF. Dot-separated names of each interaction which
                        should be observed for a ligand. Derive these names
                        from a reference ligand. Example: ASP115.HBDonor or
                        ARG34.A.Hydrophobic. Choose interaction type from
                        [Hydrophobic, HBDonor, HBAcceptor, Anionic, Cationic,
                        CationPi, PiCation, FaceToFace, EdgeToFace,
                        MetalAcceptor] (default: None)
  --plif_cutoff NUMERIC
                        cutoff of Tversky similarity, value between 0 and 1.
                        (default: 1)

Easydock parameters:
  --no_tautomerization  disable tautomerization of molecules during
                        protonation (applicable to chemaxon only). (default:
                        False)
  --protonation {chemaxon,pkasolver,molgpka}
                        choose a protonation program supported by EasyDock.
                        (default: None)
  --protein_h protein.pdb
                        PDB file with the same protein as for docking, but it
                        should have all hydrogens explicit.Required for PLIF
                        detection. (default: None)
  --program STRING      name of a docking program. Choices: vina (default),
                        gnina. (default: vina)
  --config FILENAME     YAML file with parameters used by docking program.
                        vina.yml protein: path to pdbqt file with a protein
                        protein_setup: path to a text file with coordinates of
                        a binding site exhaustiveness: 8 n_poses: 10 seed: -1
                        gnina.yml (default: None)


```
