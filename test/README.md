# GROW / Mutation Tests
## DB
*dock-crem-grow/replacements_sa2_f5.db*

## Tests Runing
#### GROW
```
cd dock-crem-grow
```
 - Prolif
```
qsub -q qexp test/prolif/run_grow.pbs
```
 - Protected ids
```
qsub -q qexp test/protected_ids/run_grow.pbs
```
 - MultiSDF  
*sdf contains 50 initial structures (docked previously)*
```
qsub -q qexp test/sdf/multi/run_grow.pbs
```
 - SingleSDF  
 *sdf contains only 1 initial structure*
```
qsub -q qexp test/sdf/multi/run_grow.pbs
```
 - MultiSmiles
*file contains 100 initial smiles*
```
qsub -q qexp test/smiles/multi/run_grow.pbs
```
 -SingleSmiles
```
qsub -q qexp test/smiles/single/run_grow.pbs
```
- Continue from the last unfinished iteration
```
qsub -q qexp test/continue/run_grow.pbs
```
 
#### Mutation
```
cd dock-crem-grow
```
 - Prolif
```
qsub -q qexp test/prolif/run_mut.pbs
```
 - Protected ids
```
qsub -q qexp test/protected_ids/run_mut.pbs
```
 - MultiSDF   
*sdf contains 50 initial structures (docked previously).    
Chromosomes will be filled by random set of input structures*
```
qsub -q qexp test/sdf/multi/run_mut.pbs
```
 - MultiSDF  
*sdf contains 2 initial structures (docked previously).    
Chromosomes will be filled by random combination of input structures*
```
qsub -q qexp test/sdf/multi/2/run_mut.pbs
```

 - SingleSDF  
 *sdf contains only 1 initial structure*
```
qsub -q qexp test/sdf/multi/run_mut.pbs
```
 - MultiSmiles  
*file contains 100 initial smiles*
```
qsub -q qexp test/smiles/multi/run_mut.pbs
```
 - SingleSmiles
```
qsub -q qexp test/smiles/single/run_mut.pbs
```
- Continue from the last unfinished iteration
```
qsub -q qexp test/continue/run_mut.pbs
```
- Add more iterations
```
qsub -q qexp test/continue/add_more_iter/run_mut.pbs
```

####Also you can run it from your local notebook by:
```
PBS_O_WORKDIR=$(pwd)  test/smiles/multi/run_mut.pbs 
```