import ast
import logging
import random
import os
import time
from functools import partial
from itertools import chain
from math import ceil, floor
from multiprocessing import Pool
import sqlite3
import numpy as np
from crem.crem import mutate_mol, get_replacements, get_mols_from_replacements
from easydock import database as eadb
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

import crossover
import database
import dynamic_fitness
# import get_atom_contribution
import molecules
import user_protected_atoms
from auxiliary import timed, _run_in_subprocess #, _timeout_handler
import signal
import collections
from prolif_guided_replacement import run_prolif_guided_mutation

def calc_duplicated_mol_rate(population_size, n_new_mols):
    """
    Rate of duplicated molecules in the new generation, used by the convergence stop criterion.

    FIX F11: rounding to 1 decimal made --convergence_rate unreachable, and the rate could
    become negative. See FIXES.md

    :param population_size: int size of one population
    :param n_new_mols: int number of new (non-duplicated) molecules inserted in DB
    :return: float rate of duplicated molecules between 0 and 1
    """
    n_duplicated_mol = min(max(0, population_size - n_new_mols), population_size)
    return round(n_duplicated_mol / population_size, 3)


def _diversity_key_for_mol(mol):
    """Return the population-quota key, keeping scaffold failures independently selectable."""
    scaffold = molecules.get_diversity_scaffold(mol)
    if scaffold is not None:
        return scaffold
    smi = (mol.GetProp('__smi') if mol.HasProp('__smi')
           else Chem.MolToSmiles(Chem.RemoveHs(mol), canonical=True, isomericSmiles=True))
    logging.debug(f'Scaffold quota: scaffold calculation failed for {smi}; use molecular identity')
    return f'__failed__:{smi}'


def _diversity_key_for_row(row):
    """Return the quota key of a DB diversity row without reparsing its molecule."""
    return row[3] if row[3] is not None else f'__failed__:{row[0]}'


def select_with_scaffold_quota(mols_with_fitness, n_to_select, already_selected, quota,
                               random_object, n_iteration, source='survival'):
    """Probabilistically select rows without exceeding a simultaneous scaffold quota.

    No violating fallback is done here: callers first get a chance to fill the deficit from the
    diverse DB archive. ``already_selected`` normally contains the protected elite.
    """
    rows = np.asarray(mols_with_fitness, dtype=object)
    if n_to_select <= 0 or len(rows) == 0:
        return np.array([], dtype=int), 0
    if quota is None:
        weights = np.asarray(rows[:, 1], dtype=float)
        weights = weights / weights.sum() if weights.sum() > 0 else np.full(len(rows), 1 / len(rows))
        return np.asarray(random_object.choice(
            range(len(rows)), size=min(n_to_select, len(rows)), replace=False, p=weights),
            dtype=int), 0

    counts = collections.Counter(_diversity_key_for_mol(mol) for mol in already_selected)
    weights = np.asarray(rows[:, 1], dtype=float)
    available = list(range(len(rows)))
    selected, n_skipped = [], 0
    while available and len(selected) < n_to_select:
        probabilities = weights[available]
        total = probabilities.sum()
        probabilities = (probabilities / total if total > 0
                         else np.full(len(available), 1 / len(available)))
        local_idx = int(random_object.choice(len(available), p=probabilities))
        idx = available.pop(local_idx)
        mol = rows[idx, 0]
        scaffold = _diversity_key_for_mol(mol)
        smi = mol.GetProp('__smi')
        if counts[scaffold] >= quota:
            n_skipped += 1
            logging.debug(
                f'Iteration {n_iteration} scaffold quota survivor skipped: source={source}, '
                f'smi={smi}, scaffold={scaffold!r}, selection_weight={weights[idx]:.8g}, '
                f'draw_probability={probabilities[local_idx]:.8g}, '
                f'scaffold_count={counts[scaffold]}, quota={quota}')
            continue
        logging.debug(
            f'Iteration {n_iteration} scaffold quota survivor: source={source}, smi={smi}, '
            f'scaffold={scaffold!r}, selection_weight={weights[idx]:.8g}, '
            f'draw_probability={probabilities[local_idx]:.8g}, '
            f'scaffold_count_before={counts[scaffold]}, accepted=True')
        counts[scaffold] += 1
        selected.append(idx)
    return np.asarray(selected, dtype=int), n_skipped


def _fitness_weights(rows, scoring, n_mol_fitness_terms):
    """
    Selection probability of the replacement candidates: the docking scores are turned into weights
    with the same softmax the GA itself uses and combined with mol_fitness when fitness terms are
    used (--plif, --rmsd). mol_fitness alone cannot be used, it is NULL without those options.

    :param rows: [(smi, docking_score, mol_fitness), ...]
    :param scoring: docking program, only gnina maximizes its score
    :param n_mol_fitness_terms: number of fitness terms of the run
    :return: numpy array of probabilities which sum to 1
    """
    weights = np.asarray(dynamic_fitness.softmax([row[1] for row in rows], scoring), dtype=float)
    fitnesses = [row[2] for row in rows]
    if n_mol_fitness_terms > 0 and all(fitness is not None for fitness in fitnesses):
        weights = np.asarray([dynamic_fitness.update_fitness_with_docking(
            docking_value_scaled=weight, mol_fitness=fitness, n=n_mol_fitness_terms)
            for weight, fitness in zip(weights, fitnesses)], dtype=float)
    total = weights.sum()
    if total <= 0:
        return np.full(len(rows), 1 / len(rows))
    # A weight of exactly 0 would make a candidate undrawable, and numpy refuses a sample without
    # replacement when there are fewer non-zero probabilities than positions to fill ("Fewer
    # non-zero entries in p than size"), which would stop the run. The current fitness cannot become
    # 0 (its smallest value is 1e-08), but a candidate must not be able to kill a run, so every
    # weight is kept positive.
    weights = np.maximum(weights, weights.max() * 1e-12)
    return weights / weights.sum()


def _diverse_replacement_weights(rows, scoring, n_mol_fitness_terms,
                                 population_scaffold_counts=None, base_weights=None):
    """Return fitness weights penalized by historical and optional population representation."""
    weights = (_fitness_weights(rows, scoring, n_mol_fitness_terms)
               if base_weights is None else np.asarray(base_weights, dtype=float))
    denominators = []
    for row in rows:
        scaffold = _diversity_key_for_row(row)
        historical_count = row[4] or 1
        population_count = (population_scaffold_counts or {}).get(scaffold, 0)
        denominators.append(historical_count * (1 + population_count))
    weights = weights / np.asarray(denominators, dtype=float)
    return weights / weights.sum()


def _select_population_archive_rows(rows, selected_mols, n_to_select, random_object, scoring,
                                    n_mol_fitness_terms, n_iteration, quota=None,
                                    diverse_fill=True, reason='population selection',
                                    allow_copies=True, deprioritized_smis=None,
                                    allow_quota_violations=True, hard_unseen=True,
                                    warn_quota_violations=True):
    """Fill population deficits from unique DB rows, then copy only if unavoidable.

    Diverse filling gives absent scaffolds priority and applies the historical/population scaffold
    penalty. Ordinary filling uses fitness alone. An optional quota filters the unique candidates;
    unique quota violations are preferred to exact copies when the cap is infeasible. When
    ``deprioritized_smis`` is supplied, unique molecules outside that recent population/local pool
    are exhausted before its unused members are allowed as fallbacks. A preferred-only caller can
    defer quota violations so a later fallback group gets a chance to satisfy the quota.
    ``hard_unseen`` reserves the first stage for absent scaffolds; when false, all unique candidates
    in a group remain selectable with soft historical/population scaffold weights.
    ``warn_quota_violations`` lets a caller defer the warning until it has verified that selected
    DB rows are readable; returned statistics are unchanged.
    """
    if n_to_select <= 0 or not rows:
        return [], {'violations': 0, 'copies': 0}

    selected = []
    selected_smis = {mol.GetProp('__smi') for mol in selected_mols}
    population_counts = collections.Counter(_diversity_key_for_mol(mol) for mol in selected_mols)

    recent_smis = set(deprioritized_smis or ())

    def draw(candidates, stage, unseen=False):
        base_weights = _fitness_weights(candidates, scoring, n_mol_fitness_terms)
        if diverse_fill:
            adjusted_weights = _diverse_replacement_weights(
                candidates, scoring, n_mol_fitness_terms,
                None if unseen else population_counts, base_weights=base_weights)
        else:
            adjusted_weights = base_weights
        idx = int(random_object.choice(len(candidates), p=adjusted_weights))
        row = candidates[idx]
        scaffold = _diversity_key_for_row(row)
        historical_count = row[4] or 1
        population_count = population_counts[scaffold]
        divisor = (historical_count * (1 if unseen else 1 + population_count)
                   if diverse_fill else 1)
        logging.debug(
            f'Iteration {n_iteration} population archive selected: reason={reason}, '
            f'stage={stage}, smi={row[0]}, scaffold={scaffold!r}, '
            f'docking_score={row[1]}, base_weight={base_weights[idx]:.8g}, '
            f'historical_count={historical_count}, '
            f'population_count_before={population_count}, divisor={divisor}, '
            f'adjusted_weight={base_weights[idx] / divisor:.8g}, '
            f'draw_probability={adjusted_weights[idx]:.8g}')
        return idx, row, scaffold

    preferred_rows = [row for row in rows if row[0] not in recent_smis]
    fallback_rows = [row for row in rows if row[0] in recent_smis]
    row_groups = ([(preferred_rows, 'preferred_'), (fallback_rows, 'recent_fallback_')]
                  if recent_smis else [(rows, '')])

    def select_compliant_unique(group_rows, stage_prefix):
        # A recent-pool fallback is deliberately soft even during collapse/refresh recovery: the
        # hard exploration guarantee belongs to the preferred population-external stage.
        use_hard_unseen = (diverse_fill and hard_unseen
                           and (not recent_smis or stage_prefix == 'preferred_'))
        if use_hard_unseen:
            # Give one slot to as many absent scaffolds as possible before allowing a second member.
            candidates = [row for row in group_rows if row[0] not in selected_smis
                          and population_counts[_diversity_key_for_row(row)] == 0]
            while candidates and len(selected) < n_to_select:
                _, row, scaffold = draw(candidates, f'{stage_prefix}unseen', unseen=True)
                selected.append(row)
                selected_smis.add(row[0])
                population_counts[scaffold] += 1
                candidates = [candidate for candidate in candidates
                              if _diversity_key_for_row(candidate) != scaffold]

        candidates = [row for row in group_rows if row[0] not in selected_smis
                      and (quota is None
                           or population_counts[_diversity_key_for_row(row)] < quota)]
        compliant_stage = (f'{stage_prefix}represented_below_quota'
                           if use_hard_unseen and quota is not None
                           else f'{stage_prefix}represented' if use_hard_unseen
                           else f'{stage_prefix}soft' if diverse_fill
                           else f'{stage_prefix}fitness')
        while candidates and len(selected) < n_to_select:
            idx, row, scaffold = draw(candidates, compliant_stage)
            candidates.pop(idx)
            selected.append(row)
            selected_smis.add(row[0])
            population_counts[scaffold] += 1
            if quota is not None:
                candidates = [candidate for candidate in candidates
                              if population_counts[_diversity_key_for_row(candidate)] < quota]

    for group_rows, stage_prefix in row_groups:
        select_compliant_unique(group_rows, stage_prefix)

    # Population size is invariant. If the archive cannot satisfy the cap, exhaust unique rows
    # before making copies and report exactly how many violations were necessary.
    n_violations = 0
    if quota is not None and allow_quota_violations:
        for group_rows, stage_prefix in row_groups:
            candidates = [row for row in group_rows if row[0] not in selected_smis]
            stage = f'{stage_prefix}quota_violation' if stage_prefix else 'quota_violation'
            while candidates and len(selected) < n_to_select:
                idx, row, scaffold = draw(candidates, stage)
                candidates.pop(idx)
                selected.append(row)
                selected_smis.add(row[0])
                population_counts[scaffold] += 1
                n_violations += 1

    n_copies = 0
    while allow_copies and rows and len(selected) < n_to_select:
        # Even when unique rows are exhausted, prefer copies whose scaffold still fits the quota.
        # Only violate the quota when every available row belongs to a full scaffold.
        copy_rows = rows
        if quota is not None:
            compliant_copy_rows = [
                row for row in rows
                if population_counts[_diversity_key_for_row(row)] < quota]
            if compliant_copy_rows:
                copy_rows = compliant_copy_rows
        _, row, scaffold = draw(copy_rows, 'duplicate_fallback')
        is_violation = quota is not None and population_counts[scaffold] >= quota
        selected.append(row)
        population_counts[scaffold] += 1
        n_violations += int(is_violation)
        n_copies += 1

    if n_violations and warn_quota_violations:
        logging.warning(
            f'Iteration {n_iteration}: scaffold quota {quota} could not fill {n_violations} '
            f'population positions for {reason}; weighted quota-violating candidates were used '
            f'({n_copies} copies).')
    return selected, {'violations': n_violations, 'copies': n_copies}


def _select_diverse_replacement_rows(rows, populations, n_to_select, random_object, scoring,
                                     n_mol_fitness_terms, excluded_positions=()):
    """Select diverse rows, then population-aware fallbacks, and finally copies if necessary."""
    excluded_positions = set(excluded_positions)
    active_population_mols = [
        mol for n_population, population in enumerate(populations)
        for n_chromosome, mol in enumerate(population.chromosomes)
        if (n_population, n_chromosome) not in excluded_positions]
    in_population = {mol.GetProp('__smi') for mol in active_population_mols}
    population_scaffold_counts = collections.Counter()
    for mol in active_population_mols:
        scaffold = molecules.get_diversity_scaffold(mol)
        if scaffold is not None:
            population_scaffold_counts[scaffold] += 1

    selected = []
    selected_smis = set()
    represented_scaffolds = set(population_scaffold_counts)
    candidates = [row for row in rows
                  if row[0] not in in_population and row[3] is not None
                  and row[3] not in represented_scaffolds]

    # First use different scaffolds which are absent from the population. Every molecule remains a
    # candidate; after one wins, only the rest of its scaffold is removed from this stage.
    while candidates and len(selected) < n_to_select:
        weights = _diverse_replacement_weights(candidates, scoring, n_mol_fitness_terms)
        idx = int(random_object.choice(len(candidates), p=weights))
        row = candidates[idx]
        selected.append(row)
        selected_smis.add(row[0])
        population_scaffold_counts[row[3]] += 1
        candidates = [candidate for candidate in candidates if candidate[3] != row[3]]

    # If unseen scaffolds are insufficient, allow represented scaffolds but penalize their current
    # population occupancy as well as their historical DB count. Molecules are still not repeated.
    candidates = [row for row in rows
                  if row[0] not in in_population and row[0] not in selected_smis]
    while candidates and len(selected) < n_to_select:
        weights = _diverse_replacement_weights(
            candidates, scoring, n_mol_fitness_terms, population_scaffold_counts)
        idx = int(random_object.choice(len(candidates), p=weights))
        row = candidates.pop(idx)
        selected.append(row)
        selected_smis.add(row[0])
        if row[3] is not None:
            population_scaffold_counts[row[3]] += 1

    # At least one alive molecule is better than leaving a true dead end in the population. Only
    # this final stage permits copies, with the same population-aware weights recalculated per draw.
    while rows and len(selected) < n_to_select:
        weights = _diverse_replacement_weights(
            rows, scoring, n_mol_fitness_terms, population_scaffold_counts)
        row = rows[int(random_object.choice(len(rows), p=weights))]
        selected.append(row)
        if row[3] is not None:
            population_scaffold_counts[row[3]] += 1

    return selected


def mark_and_replace_dead_ends(conn, populations, failed_mutations, timeout_mutations, n_iteration,
                               db_fname, random_object, scoring, n_mol_fitness_terms,
                               diverse_fill=True, scaffold_quota=None):
    """
    Mark the molecules whose mutation produced nothing as dead ends and replace them in the
    populations. A dead end has no unknown replacement left, so it would waste its slot of the
    population in every following iteration.

    A molecule is marked, not a position: the same molecule can sit at several positions, they are
    mutated independently, and it is only dead when *none* of its positions produced anything. When
    it is marked, every position holding it is replaced, each with its own draw.

    Nothing is deleted from DB - a dead end keeps its docking score and its pose and is still a
    result of the run, it is only not mutated and not drawn into a population again.

    :param conn: connection to the output DB
    :param populations: the populations after the mutation
    :param failed_mutations: [(population index, chromosome index), ...] whose mutation produced
                             nothing (no candidate, everything filtered out, only known molecules or
                             a timeout - the cause is not distinguished)
    :param timeout_mutations: {(population index, chromosome index): (elapsed s, timeout s)} of the
                              failures which were caused by the timeout, for the report file
    :param n_iteration:
    :param db_fname: output DB, used to name the timeout report file
    :param random_object: numpy Generator
    :param scoring: docking program
    :param n_mol_fitness_terms: number of fitness terms of the run
    :param diverse_fill: prefer unseen and less represented scaffolds for DB filling
    :return: number of molecules which were marked in this iteration
    """
    # a molecule is dead only if none of its positions produced something
    productive_smis, failed_positions = set(), collections.defaultdict(list)
    for n_population, population in enumerate(populations):
        for n_chromosome, mutation_smi in population.mutation:
            if mutation_smi:
                productive_smis.add(population.chromosomes[n_chromosome].GetProp('__smi'))
    for n_population, n_chromosome in failed_mutations:
        smi = populations[n_population].chromosomes[n_chromosome].GetProp('__smi')
        failed_positions[smi].append((n_population, n_chromosome))

    dead_smis = sorted(smi for smi in failed_positions if smi not in productive_smis)
    if not dead_smis:
        return 0

    database.mark_dead_ends(conn, dead_smis)
    logging.warning(f'Iteration {n_iteration}: {len(dead_smis)} molecules generated nothing new and '
                    f'are marked as dead ends, they are not mutated any more: {dead_smis}')
    _report_timeout_dead_ends(db_fname=db_fname, n_iteration=n_iteration, populations=populations,
                              dead_smis=set(dead_smis), timeout_mutations=timeout_mutations,
                              failed_positions=failed_positions)

    positions = [position for smi in dead_smis for position in failed_positions[smi]]
    replaced_positions = _replace_positions(
        conn=conn, populations=populations, positions=positions,
        random_object=random_object, scoring=scoring,
        n_mol_fitness_terms=n_mol_fitness_terms, n_iteration=n_iteration,
        diverse_fill=diverse_fill, scaffold_quota=scaffold_quota)
    for n_population, n_chromosome in replaced_positions:
        population = populations[n_population]
        positions_replaced = getattr(population, '_positions_replaced_after_mutation', set())
        positions_replaced.add(n_chromosome)
        population._positions_replaced_after_mutation = positions_replaced
    return len(dead_smis)


def _replace_positions(conn, populations, positions, random_object, scoring, n_mol_fitness_terms,
                       n_iteration, diverse_fill=True, scaffold_quota=None,
                       replacement_reason='dead end'):
    """
    Replace the given positions by molecules of the DB, drawn with a probability proportional to
    their fitness among the docked molecules which are not dead ends. This selection and assignment
    step is also used for pre-mutation repair and lifetime restart; it never changes dead-end flags.

    Candidate rows are read once per replacement event. Positions are selected and loaded
    sequentially so an unreadable row can be excluded immediately and the fitness, diversity and
    quota weights can be recalculated before trying another candidate. Successfully loaded
    molecules are cached for unavoidable copy fallback, but every population position receives an
    independent RDKit Mol object.
    """
    # The DB queries already exclude dead ends and undocked rows, and smi is unique in the mols
    # table. Multi-objective replacement additionally requires the calculated mol_fitness, just as
    # survival/archive selection does; otherwise one NULL would silently reduce the complete draw
    # to docking-only weights in _fitness_weights().
    positions = list(positions)
    if not positions:
        return set()

    target_smis = {
        populations[n_population].chromosomes[n_chromosome].GetProp('__smi')
        for n_population, n_chromosome in positions}
    if diverse_fill or scaffold_quota is not None:
        database.ensure_diversity_scaffolds(conn)
        rows = [row for row in database.get_alive_docked_mol_diversity_terms(conn, scoring)
                if row[0] not in target_smis]
        if n_mol_fitness_terms > 0:
            n_incomplete = sum(row[2] is None for row in rows)
            rows = [row for row in rows if row[2] is not None]
            if n_incomplete:
                logging.debug(
                    f'Iteration {n_iteration}: exclude {n_incomplete} replacement candidates '
                    f'without mol_fitness for {replacement_reason}.')
    else:
        rows = sorted(
            (row for row in database.get_alive_docked_mol_terms(conn)
             if row[0] not in target_smis),
            key=lambda row: (-row[1] if scoring == 'gnina' else row[1], row[0]))
        if n_mol_fitness_terms > 0:
            n_incomplete = sum(row[2] is None for row in rows)
            rows = [row for row in rows if row[2] is not None]
            if n_incomplete:
                logging.debug(
                    f'Iteration {n_iteration}: exclude {n_incomplete} replacement candidates '
                    f'without mol_fitness for {replacement_reason}.')
    # A molecule which violates a hard cutoff of the run (rmsd above --rmsd, or a PLIF map entry
    # of 0) has the fitness 1e-08 and is not filtered out separately: the weighting already makes it
    # practically unreachable, because mol_fitness enters as (f^n * sqrt(w))^(1/(n+1)). Measured
    # probability that such a molecule is drawn at all: 0.01 % when half of the pool is rejected,
    # 0.13 % at 90 % and 1.4 % at 99 % with one fitness term, and ~100 times less with two. When
    # every molecule is rejected it has to be used anyway, which an explicit filter would also have
    # to allow.
    if not rows:
        if replacement_reason == 'dead end':
            logging.warning(f'Iteration {n_iteration}: no molecule is left to replace the '
                            f'{len(positions)} dead ends of this iteration. They stay in the '
                            f'population.')
        else:
            logging.warning(f'Iteration {n_iteration}: no molecule is left for '
                            f'{replacement_reason} of {len(positions)} population positions. '
                            f'The molecules stay in the population.')
        return set()

    def select_one(candidate_rows, pending_positions):
        """Select one row against the population state after all successful earlier replacements."""
        if scaffold_quota is not None:
            excluded_positions = set(pending_positions)
            selected_mols = [
                mol for n_population, population in enumerate(populations)
                for n_chromosome, mol in enumerate(population.chromosomes)
                if (n_population, n_chromosome) not in excluded_positions]
            return _select_population_archive_rows(
                rows=candidate_rows, selected_mols=selected_mols, n_to_select=1,
                quota=scaffold_quota, diverse_fill=diverse_fill,
                random_object=random_object, scoring=scoring,
                n_mol_fitness_terms=n_mol_fitness_terms, n_iteration=n_iteration,
                reason=replacement_reason, warn_quota_violations=False)
        if diverse_fill:
            selected = _select_diverse_replacement_rows(
                rows=candidate_rows, populations=populations, n_to_select=1,
                random_object=random_object, scoring=scoring,
                n_mol_fitness_terms=n_mol_fitness_terms,
                excluded_positions=pending_positions)
            return selected, {'violations': 0, 'copies': 0}

        in_population = {mol.GetProp('__smi') for population in populations
                         for mol in population.chromosomes}
        candidates = [row for row in candidate_rows if row[0] not in in_population]
        is_copy = not candidates
        if is_copy:
            # Everything alive is already represented, so a copy is preferable to retaining a
            # molecule which cannot generate anything.
            candidates = candidate_rows
        weights = _fitness_weights(candidates, scoring, n_mol_fitness_terms)
        candidate = candidates[int(random_object.choice(len(candidates), p=weights))]
        return [candidate], {'violations': 0, 'copies': int(is_copy)}

    replaced_positions = set()
    unreadable_smis, loaded_mols = set(), {}
    quota_violations = quota_copies = 0
    pending_positions = list(positions)
    while pending_positions:
        position = pending_positions[0]
        candidate_rows = [row for row in rows if row[0] not in unreadable_smis]
        if not candidate_rows:
            break
        candidates, stats = select_one(candidate_rows, pending_positions)
        if not candidates:
            break
        candidate = candidates[0]
        smi = candidate[0]
        if smi not in loaded_mols:
            loaded = database.get_mols_from_db(conn=conn, id_list=[smi], id_term='smi')
            loaded_mols[smi] = loaded[0] if loaded else None
        if loaded_mols[smi] is None:
            unreadable_smis.add(smi)
            logging.warning(
                f'Iteration {n_iteration}: {replacement_reason} candidate {smi} could not be read '
                f'from DB and is excluded; another candidate will be tried for position '
                f'{position}.')
            continue

        n_population, n_chromosome = position
        replacement = Chem.Mol(loaded_mols[smi])
        replacement.SetIntProp('__lifetime', 0)
        old_smi = populations[n_population].chromosomes[n_chromosome].GetProp('__smi')
        if replacement_reason == 'dead end':
            logging.info(f'Iteration {n_iteration}: dead end {old_smi} is replaced by {smi}')
        else:
            logging.info(f'Iteration {n_iteration}: {replacement_reason} replaces {old_smi} '
                         f'by {smi}')
        populations[n_population].chromosomes[n_chromosome] = replacement
        replaced_positions.add(position)
        pending_positions.pop(0)
        quota_violations += stats['violations']
        quota_copies += stats['copies']

    if quota_violations:
        logging.warning(
            f'Iteration {n_iteration}: scaffold quota {scaffold_quota} could not fill '
            f'{quota_violations} population positions for {replacement_reason}; weighted '
            f'quota-violating candidates were used ({quota_copies} copies).')
    if len(replaced_positions) < len(positions):
        target = 'dead-end' if replacement_reason == 'dead end' else replacement_reason
        logging.warning(
            f'Iteration {n_iteration}: only {len(replaced_positions)} of {len(positions)} '
            f'{target} positions could be replaced; no readable eligible DB molecule remains. '
            f'The others stay in the population.')
    return replaced_positions


def _report_timeout_dead_ends(db_fname, n_iteration, populations, dead_smis, timeout_mutations,
                              failed_positions):
    """Write the dead ends which were caused by a timeout to <output DB>_timeout_mols.log.

    A timeout depends on the machine, not on the molecule, so these marks can be undone later:
    UPDATE mols SET dead_end = 0 WHERE id IN (...ids of the file...)
    """
    lines = []
    for smi in sorted(dead_smis):
        for position in failed_positions[smi]:
            if position not in timeout_mutations:
                continue
            elapsed, timeout = timeout_mutations[position]
            mol = populations[position[0]].chromosomes[position[1]]
            lines.append(f'{n_iteration}\t{mol.GetProp("_Name")}\t{smi}\t{round(elapsed, 1)}\t'
                         f'{timeout}\n')
            break
    if not lines:
        return
    fname = f'{os.path.splitext(db_fname)[0]}_timeout_mols.log'
    with open(fname, 'a') as f:
        f.writelines(lines)
    logging.warning(f'Iteration {n_iteration}: {len(lines)} molecules are dead ends because their '
                    f'mutation ran into the timeout, they are listed in {fname}')


def mutate_replicas_populations(db_fname,
                                replicas_populations,
                                smi_uniq_pool,
                                n_iteration,
                                tautomerization,
                                ncpu,
                                random_object,
                                crossover_db,
                                fragment_db,
                                n_mol,
                                mutation_rate,
                                physchem_range_dict,
                                prefix,
                                return_duplicates,
                                pool,
                                initial_mols_list,
                                population_size,
                                scoring, norm_func, n_mol_fitness_terms, plif_protein_fname,
                                min_tanimoto=None,
                                max_tanimoto=None,
                                seed=None,
                                batch_size=100,
                                diverse_fill=True,
                                scaffold_quota=None,
                                **kwargs):
    """

    :param ncpu:
    :param smi_uniq_pool:
    :param random_object:
    :param crossover_db:
    :param fragment_db:
    :param tautomerization:
    :param replicas_populations:
    :param n_iteration:
    :param out_dbname:
    :param mutation_rate:
    :param physchem_range_dict:
    :param n_mol:
    :param kwargs:
    :return: replicas_populations, smi_uniq_pool
    """

    s = time.time()
    # FIX M6: WARNING -> DEBUG, written on every iteration. See FIXES.md
    logging.debug(f'Scoring: {scoring}')

    # A dead end is normally replaced as soon as it is discovered. Reconcile once more before
    # mutation for restored populations and for positions which previously had no usable candidate.
    # Any position which still cannot be replaced is excluded from the mutation indexes below.
    with sqlite3.connect(db_fname) as conn:
        dead_smis = database.get_dead_end_smis(conn)
        dead_positions = [
            (n_population, n_chromosome)
            for n_population, population in enumerate(replicas_populations)
            for n_chromosome, mol in enumerate(population.chromosomes)
            if mol.GetProp('__smi') in dead_smis]
        if dead_positions:
            _replace_positions(
                conn=conn, populations=replicas_populations, positions=dead_positions,
                random_object=random_object, scoring=scoring,
                n_mol_fitness_terms=n_mol_fitness_terms, n_iteration=n_iteration,
                diverse_fill=diverse_fill,
                scaffold_quota=scaffold_quota,
                replacement_reason='pre-mutation dead-end replacement')

    new_replicas_populations = []
    for n, population in enumerate(replicas_populations):
        population._positions_replaced_after_mutation = set()
        population.mutation = []
        population.idx_to_mutate, population.idx_to_crossover = __get_idxs_in_population_to_mutate_or_to_crossover_child(
            population, population.n, random_object=random_object, mutation_rate=mutation_rate,
            dead_smis=dead_smis)

        # add extra prolif guided mutation for the best molecule
        # mols_with_fitness = dynamic_fitness.calculate_full_fitness(
        #     parents_and_children_list=population.chromosomes,
        #     n_mol_fitness_terms=n_mol_fitness_terms,
        #     scoring=scoring, pool=pool, norm_func=norm_func)
        # if len(mols_with_fitness)>0:
        #     best_mol_idx = np.argmax(mols_with_fitness[:, 1])
        #     best_smi = mols_with_fitness[best_mol_idx, 0].GetProp('__smi')
        #     if best_smi not in population.best_mol_set:
        #         population.best_mol_set.add(best_smi)
        #         population.best_mol = mols_with_fitness[best_mol_idx, 0]
        #         population.best_mol_idx = best_mol_idx
        #         # population.best_dock_score = mols_with_fitness[best_mol_idx, 0].GetDoubleProp('_docking_score')
        #         logging.debug('Choose best mol for prolif guided mutation: '
        #                       f'{best_smi} '
        #                       f'{mols_with_fitness[best_mol_idx, 0].GetProp("_Name")} '
        #                       f'{mols_with_fitness[best_mol_idx, 0].GetDoubleProp("_docking_score")} '
        #                       f'{mols_with_fitness[best_mol_idx, 0].GetDoubleProp("_mol_fitness") if mols_with_fitness[best_mol_idx, 0].HasProp("_mol_fitness") else ""} '
        #                       f'{mols_with_fitness[best_mol_idx, 1]}')
        #     else:
        #         population.best_mol = None
        #         population.best_mol_idx = None

        new_replicas_populations.append(population)
        # FIX M6: WARNING -> DEBUG, written on every iteration. See FIXES.md
        logging.debug(f'Iteration {n_iteration} '
                        f'Mutate idxs {population.n}: {population.idx_to_mutate} '
                        # f'Prolif guided mutations: {best_mol_idx} '
                        # f'{mols_with_fitness[best_mol_idx][0].GetProp("__smi")} '
                        # f'{mols_with_fitness[best_mol_idx][1]} '
                        f'Crossover idxs {population.n}: {population.idx_to_crossover}')

    # mutation property - don't override population class

    crossover_failed_mutations = []
    if mutation_rate < 1:
        (new_replicas_population_crossover, prepared_data_to_db_list_crossover,
         smi_uniq_pool_after_crossover, crossover_failed_mutations, _) = __mutate_replicas_population(
            replicas_populations=new_replicas_populations,
            smi_uniq_pool=smi_uniq_pool,
            n_iteration=n_iteration,
            tautomerization=tautomerization,
            ncpu=ncpu, fragment_db=crossover_db,
            physchem_range_dict=physchem_range_dict,
            prefix=prefix,
            mode='crossover',
            mutation_rate=mutation_rate,
            return_duplicates=return_duplicates,
            # random_obj=random_obj,
            batch_size=batch_size,
            pool=pool,
            db_fname=db_fname,
            min_tanimoto=min_tanimoto,
            max_tanimoto=max_tanimoto,
            seed=seed,
            **kwargs)
        logging.debug(f'Failed crossover mutations: {crossover_failed_mutations}')
        if crossover_failed_mutations:
            # add failed_mutations from crossover indexes to regular mutation
            for n_population, mol_idx in crossover_failed_mutations:
                new_replicas_population_crossover[n_population].idx_to_mutate.append((n_population, mol_idx))

    else:
        new_replicas_population_crossover = new_replicas_populations
        smi_uniq_pool_after_crossover = smi_uniq_pool
        prepared_data_to_db_list_crossover = []

    (new_replicas_population, prepared_data_to_db_list_mutation,
     smi_uniq_pool, failed_mutations, timeout_mutations) = __mutate_replicas_population(
        replicas_populations=new_replicas_population_crossover,
        smi_uniq_pool=smi_uniq_pool_after_crossover,
        n_iteration=n_iteration,
        tautomerization=tautomerization,
        ncpu=ncpu, fragment_db=fragment_db,
        mode='mutation',
        mutation_rate=mutation_rate,
        physchem_range_dict=physchem_range_dict,
        prefix=prefix,
        return_duplicates=return_duplicates,
        # random_obj=random_obj,
        db_fname=db_fname,
        pool=pool,
        batch_size=batch_size,
        min_tanimoto=min_tanimoto,
        max_tanimoto=max_tanimoto,
        seed=seed,
        **kwargs)

    # if prolif-guided mutations
    # new_replicas_population, prepared_data_to_db_list_prolif_mutation, smi_uniq_pool_per_population = __run_prolif_guided_mutations(
    #     replicas_populations=new_replicas_population, protein_prolif_pdb=plif_protein_fname,
    #                               physchem_range_dict=physchem_range_dict, pool=pool,
    #                               smi_uniq_pool_per_population=smi_uniq_pool_per_population,
    #                               return_duplicates=return_duplicates,
    #                               db_fname=db_fname, tautomerization=tautomerization,
    #                              n_iteration=n_iteration)
    prepared_data_to_db_list_prolif_mutation = []

    # if failed_mutations:
    #     for n_population, n_chromosome in failed_mutations:
    #         new_replicas_population[n_population].mutation.append((n_chromosome, None))

    prepared_data_to_db_list = prepared_data_to_db_list_crossover + prepared_data_to_db_list_mutation

    logging.debug(f'finish mutate new replicas_populations. Time: {round(time.time() - s, 3)} s. '
                  f'Iteration {n_iteration}')
    # insert new data to db


    # prepared_data_to_db_list_crossover_new, n_mol = self.db_access.check_insert_data_for_duplicates_in_db(
    #     prepared_data_to_db_list_crossover,
    #     n_mol=self.n_mol,
    #     n_iteration=n_iteration)
    # logging.debug(f'Data after crossover: {prepared_data_to_db_list_crossover_new}')

    conn = sqlite3.connect(db_fname)
    try:
        # new_smis tells a molecule which generated something new from one which only regenerated
        # molecules that are already in DB (see get_idxs_without_new_mol)
        prepared_data_to_db_list_mutation_new, new_smis, n_mol = database.check_insert_data_for_duplicates_in_db(
            conn=conn,
            data=prepared_data_to_db_list,
            n_mol=n_mol,
            prefix=None,
            n_iteration=n_iteration)

        # prolif-guieded mutations
        # prepared_data_to_db_list_prolif_mutation_new, _, n_mol = database.check_insert_data_for_duplicates_in_db(
        #     conn=conn,
        #     data=prepared_data_to_db_list_prolif_mutation,
        #     n_mol=n_mol,
        #     prefix='prolif',
        #     n_iteration=n_iteration)

        # logging.debug(f'insert new prolif guided data to db: {len(prepared_data_to_db_list_prolif_mutation_new)}')
        # logging.debug(f'insert new mutation data to db: {len(prepared_data_to_db_list_new)-len(prepared_data_to_db_list_crossover_new)}')

    finally:
        conn.close()

    prepared_data_to_db_list_new = prepared_data_to_db_list_mutation_new#+prepared_data_to_db_list_prolif_mutation_new
    logging.debug(f'insert new data to db: {len(prepared_data_to_db_list_new)}')

    duplicated_mol_rate = calc_duplicated_mol_rate(population_size=population_size,
                                                   n_new_mols=len(prepared_data_to_db_list_new))
    logging.info(f'Iteration {n_iteration} '
                 f'duplicated_mol_rate: {duplicated_mol_rate} ')

    # FIX F22: a molecule whose mutation produced nothing has no unknown replacement left, so it
    # is marked as a dead end and replaced. Before, it was replaced by a random seed molecule, which
    # did nothing at all when the run has a single input ligand (the replacement was skipped when the
    # drawn molecule had the same SMILES), and nothing was remembered, so the same molecule was
    # mutated again in every following iteration. See FIXES.md
    if failed_mutations:
        conn = sqlite3.connect(db_fname)
        try:
            n_marked = mark_and_replace_dead_ends(
                conn=conn, populations=new_replicas_population, failed_mutations=failed_mutations,
                timeout_mutations=timeout_mutations, n_iteration=n_iteration, db_fname=db_fname,
                random_object=random_object, scoring=scoring,
                n_mol_fitness_terms=n_mol_fitness_terms,
                diverse_fill=diverse_fill, scaffold_quota=scaffold_quota)
            logging.info(f'Iteration {n_iteration}: {len(failed_mutations)} of '
                         f'{population_size} molecules generated nothing new, '
                         f'{n_marked} of them are new dead ends, '
                         f'{database.get_n_dead_ends(conn)} molecules are dead ends in total')
        finally:
            conn.close()

    cols = ['id', 'iteration', 'smi', 'parent_id', 'mw', 'rtb', 'logp', 'qed', 'tpsa',
            'protected_user_canon_ids', 'protected_fragment', 'parent_original_id', 'tanimoto',
            'scaffold']
    eadb.insert_db(db_fname=db_fname, data=prepared_data_to_db_list_new, cols=cols)
    logging.debug(f'fill new_replicas_population iteration finished:{n_iteration}')

    return new_replicas_population, smi_uniq_pool, n_mol, duplicated_mol_rate

# @kill_after(50.0, sentinel=None)
def _mp_mutate_mol_with_smi_uniq_per_population(mol_tuple,
                                               smi_uniq_pool,
                                                timeout, run_seed=None, n_attempt=1, **kwargs):
    mol_to_mutate_withHs, n_population, n_chromosome, = mol_tuple
    mutation_seed = None
    if run_seed is not None:
        seed_sequence = np.random.SeedSequence(
            [int(run_seed), int(kwargs['n_iteration']), int(n_population),
             int(n_chromosome), int(n_attempt)])
        mutation_seed = int(seed_sequence.generate_state(1, dtype=np.uint64)[0])
    return mp_mutate_mol_with_smi_uniq_per_population(mol_to_mutate_withHs, n_population,
                                                      n_chromosome, smi_uniq_pool,
                                                      timeout, mutation_seed=mutation_seed, **kwargs)

def mp_mutate_mol_with_smi_uniq_per_population(mol_to_mutate_withHs, n_population, n_chromosome,
                                               smi_uniq_pool, timeout,
                                               **kwargs):
    """
    :param mol_to_mutate_withHs:
    :param n_population:
    :param smi_uniq_pool: globaly set through pool args
    :param kwargs:
    :return:
    """
    # FIX F2: an empty unique pool stays a set, None broke the membership tests. See FIXES.md


    kwargs.update(dict(mol_to_mutate_withHs=mol_to_mutate_withHs,
                       smi_uniq_set_per_1_population=smi_uniq_pool,
                       timeout=timeout))

    s = time.time()

    res= mp_mutate_mol(**kwargs)
    # try:
    #     res = run_with_timeout(mp_mutate_mol, kwargs=kwargs, timeout=5)
    # except TimeoutError:
    #     logging.warning(f"Mutation generation timed out! mol: {mol_to_mutate_withHs.GetProp('__smi')} "
    #                   f"in {round(time.time()-s, 3)}s ETA: {mol_to_mutate_withHs.GetProp('__ETA_mut')}")
    #     res = []
    # res = mp_mutate_mol(mol_to_mutate_withHs=mol_to_mutate_withHs,
    #                     smi_uniq_set=smi_uniq_set,
    #                     **kwargs)
    eta_time = round(time.time() -s, 3)

    return n_population, n_chromosome, eta_time, res




def mp_mutate_mol(mol_to_mutate_withHs, n_iteration, fragment_db,
                  physchem_range_dict, prefix,
                  db_fname,
                  return_n_mol=1,
                  batch_size=10,
                  return_duplicates=True,
                  tautomerization=False,
                  sample_func=None,
                  ncores=1,
                  smi_uniq_set_per_1_population=None,
                  timeout=70, #random_obj=None,
                  min_tanimoto=None,
                  max_tanimoto=None,
                  **kwargs):
    """

    :param mol_to_mutate_withHs
    :param n_iteration:
    :param return_n_mol:
    :param batch_size:
    :param return_duplicates:
    :param tautomerization: bool
    :param ncores:
    :param fragment_db:
    :param sample_func:
    :param physchem_range_dict:
    :param kwargs:
    :return:
    """
    return_res_list = []
    # timeout_flag = False
    start_time = round(time.time(), 3)
    # n_attempt = 0
    # kwargs['replace_cycles'] = True

    # load original parent molecule once for tanimoto filtering
    original_parent_id = mol_to_mutate_withHs.GetProp('__parent') if mol_to_mutate_withHs.HasProp('__parent') else None
    if original_parent_id is None:
        original_parent_id = mol_to_mutate_withHs.GetProp('_Name')
    original_parent_mol = None
    # if (min_tanimoto is not None or max_tanimoto is not None) and original_parent_id:
    try:
        original_parent_mol = database.get_mols_from_db(id_list=[original_parent_id],
                                                        id_term='id',
                                                        db_fname=db_fname,
                                                        from_block='mol')[0]
    except Exception as e:
        logging.warning(f'Could not load original parent {original_parent_id} for tanimoto filtering: {e}')

    mol_gen = _mutate_molecule(mol_to_mutate_withHs=mol_to_mutate_withHs, return_n_mol=return_n_mol,
                               batch_size=batch_size,  # max_size=max_size,
                               n_iteration=n_iteration,
                               return_duplicates=return_duplicates,
                               smi_uniq_set=smi_uniq_set_per_1_population,
                               tautomerization=tautomerization,
                               ncores=ncores, fragment_db=fragment_db,
                               sample_func=sample_func,
                               physchem_range_dict=physchem_range_dict,
                               prefix=prefix,
                               timeout=timeout,
                               start_time=start_time,
                               min_tanimoto=min_tanimoto,
                               max_tanimoto=max_tanimoto,
                               original_parent_mol=original_parent_mol,
                               original_parent_id=original_parent_id,
                               # random_obj=random_obj,
                               **kwargs)

    for res in mol_gen:
        mutated_smi, data_to_insert_mol = res
        if (mutated_smi, data_to_insert_mol) in return_res_list:
            continue
        return_res_list.append((mutated_smi, data_to_insert_mol))
        if len(return_res_list) >= return_n_mol:
            logging.debug(f'mutate mol: return mol for {mol_to_mutate_withHs.GetProp("__smi")} '
                          f"in {round(time.time() - start_time, 3)} s "
                          f"ETA: {round(mol_to_mutate_withHs.GetDoubleProp('__ETA_mut'), 3)}"
                          )
            return return_res_list

    return return_res_list


def _mp_mutate_mol_with_seed(task, **kwargs):
    """Unpack one initial-population mutation task for ``Pool.map``."""
    mol_to_mutate_withHs, mutation_seed = task
    return mp_mutate_mol(mol_to_mutate_withHs=mol_to_mutate_withHs,
                         mutation_seed=mutation_seed, **kwargs)



    # for n in range(0, max_attempt):
    #     mol_gen = mutate_molecule(mol_to_mutate_withHs=mol_to_mutate_withHs, return_n_mol=return_n_mol,
    #                          batch_size=batch_size,  # max_size=max_size,
    #                          n_iteration=n_iteration,
    #                          return_duplicates=return_duplicates,
    #                          smi_uniq_set=smi_uniq_set,
    #                          tautomerization=tautomerization,
    #                          ncores=ncores, fragment_db=fragment_db,
    #                          sample_func=sample_func,
    #                          physchem_range_dict=physchem_range_dict,
    #                          prefix=prefix, timeout=timeout, start_time=start_time,
    #                          **kwargs)
    #     for res in mol_gen:
    #         if time.time() - start_time > timeout:
    #             n_mutation_returned = n_mutation_returned
    #             # max_size_by_user = None
    #             timeout_flag = True
    #             break
    #
    #         if not res[0]:
    #             n_mutation_returned = res[1]
    #             # logging.debug(f'mp_mutate: {n_mutation_returned}')
    #             break
    #
    #         mutated_smi, data_to_insert_mol = res
    #         if (mutated_smi, data_to_insert_mol) in return_res_list:
    #             continue
    #
    #         return_res_list.append((mutated_smi, data_to_insert_mol))
    #         if len(return_res_list) >= return_n_mol:
    #             logging.debug(f'mutate mol: return mol for {mol_to_mutate_withHs.GetProp("__smi")} from {n}/{n_attempt} attempt. '
    #                           f"in {round(time.time() - start_time, 3)} s "
    #                           f"ETA: {mol_to_mutate_withHs.GetProp('__ETA_mut')}"
    #                           )
    #             return return_res_list
    #
    #     if timeout_flag or (n_mutation_returned < batch_size*return_n_mol): # all possible mutations were already returned
    #         # if kwargs['max_size'] >= max_size_by_user: # cannot increase max_size anymore
    #         if timeout_flag or kwargs['replace_cycles'] is True:
    #         # return duplicates
    #             n_attempt = 2
    #             for dupl_smi, _ in mol_gen:
    #                 # if dupl_res[0]:
    #                 #     mutated_smi, [] = dupl_res
    #                 return_res_list.append((dupl_smi, []))
    #
    #                 if len(return_res_list) >= return_n_mol:
    #                     logging.debug(f'mutate mol: return duplicated mol for {mol_to_mutate_withHs.GetProp("__smi")} from {n}/{n_attempt} attempt '
    #                                   f'and all returned mols: {n_mutation_returned} '
    #                                   f"in {round(time.time() - start_time, 3)} s "
    #                                   f"ETA: {mol_to_mutate_withHs.GetProp('__ETA_mut')} "
    #                                   f"timeout_flag: {timeout_flag} "
    #                       )
    #                     return return_res_list
    #         else:
    #             n_attempt = 1
    #             kwargs['replace_cycles'] = True
    #
    #     else:
    #         batch_size = max(batch_size*2, 1000)
    #         logging.debug(f'increase batch size: {batch_size} for mol: {mol_to_mutate_withHs.GetProp("__smi")}'
    #                       f'and all returned mols: {n_mutation_returned}')
    #
    #     # if max_size_by_user and kwargs['max_size'] < max_size_by_user:
    #     #     kwargs['max_size'] = min(kwargs['max_size'] + 2, max_size_by_user)

    # FIX M4: unreachable block with undefined names removed. See FIXES.md


def check_if_mol_is_dupl(smi, smi_uniq_set, return_dupl):
    if smi_uniq_set and not return_dupl and smi in smi_uniq_set:
        # logging.debug(f'Skip duplicated mol')
        return True
    else:
        return False

def _mutate_molecule(mol_to_mutate_withHs, n_iteration,
                     physchem_range_dict, prefix,
                     batch_size=10, return_n_mol=1,  # max_size=None,
                     ncores=1,
                     return_duplicates=False,
                     smi_uniq_set=None,
                     tautomerization=False, fragment_db=None,
                     sample_func=None,
                     timeout=70,
                     start_time=None,
                     min_tanimoto=None,
                     max_tanimoto=None,
                     original_parent_mol=None,
                     original_parent_id=None,
                     # random_obj=None,
                     **kwargs):
    """

    :param mol_to_mutate_withHs:
    :param n_iteration:
    :param physchem_range_dict:
    :param prefix:
    :param batch_size:
    :param return_n_mol:
    :param return_duplicates:
    :param ncores:
    :param tautomerization:
    :param fragment_db:
    :param sample_func:
    :param kwargs:
    :return:
    """

    # if start_time is None:
    #     start_time = time.time()
    s = time.time()
    parent_smi = mol_to_mutate_withHs.GetProp('__smi')

    # if physchem_range_dict:
    max_mw = physchem_range_dict['max_mw_plus_range']
    max_rtb = physchem_range_dict['max_rtb_plus_range']
    max_logp = physchem_range_dict['max_logp_plus_range']
    max_tpsa = physchem_range_dict['max_tpsa_plus_range']
    # else:
    # max_mw, max_rtb, max_logp, max_tpsa = None, None, None, None

    if mol_to_mutate_withHs.HasProp('protected_user_canon_ids'):
        protected_user_ids = set(
            user_protected_atoms.get_atom_idxs_for_canon(
                mol=mol_to_mutate_withHs,
                canon_idxs=list(map(int, mol_to_mutate_withHs.GetProp('protected_user_canon_ids').split(',')))))
    else:
        protected_user_ids = set()

    mutation_gen = __get_mutated_mols(mol_to_mutate_withHs,
                                       batch_size=batch_size,
                                       return_n_mol=return_n_mol,  # max_size=max_size,
                                       tautomerization=tautomerization,
                                       fragment_db=fragment_db,
                                       sample_func=sample_func,
                                       ncores=ncores,
                                       max_mw=max_mw, max_rtb=max_rtb,
                                       max_logp=max_logp, max_tpsa=max_tpsa,
                                       protected_user_ids=protected_user_ids,
                                       smi_uniq_set=smi_uniq_set, #random_obj=random_obj,
                                       **kwargs)

    duplicate_smi_list = []
    t1 = time.time()
    for k, res in enumerate(mutation_gen):
        if res:
            smi, mutated_mol = res
        else:
            break

        if time.time() - start_time > timeout: #timeout
            logging.warning(f"Mutation generation timed out! mol: {parent_smi} "
                              f"in {round(time.time()-s, 3)}s ETA: {mol_to_mutate_withHs.GetProp('__ETA_mut')}")
            break

        # if isinstance(mutated_mol, tuple) and mutated_mol[0] is None: # end of mol_generator
        #     break

        if mutated_mol:
            # if check_if_mol_is_dupl(smi=smi, smi_uniq_set=smi_uniq_set, return_dupl=return_duplicates):
            #     duplicate_smi_list.append(smi)
            #     continue
            mutated_mol = prepare_mutation(mol=mutated_mol, parent_mol=mol_to_mutate_withHs,
                                           protected_user_ids=protected_user_ids,
                                           tautomerization=tautomerization)
            data_to_insert_mol = _run_in_subprocess(
                timed(database.prep_data_for_insert, parent_smi),
                kwargs={
                    'maxIsomers': 1,
                    'max_mw': max_mw,
                    'max_rtb': max_rtb,
                    'max_logp': max_logp,
                    'max_tpsa': max_tpsa,
                    'prefix': prefix,
                    'parent_mol': mol_to_mutate_withHs,
                    'mol': mutated_mol,
                    'n': 0,
                    'iteration': n_iteration,
                    'parent_original_mol': original_parent_mol,
                    'parent_original_id': original_parent_id
                },
                timeout=5,
                task_name='prep_data_for_insert',
                mol_id=parent_smi
            )
            if not data_to_insert_mol:
                logging.debug(f"Stereoisomer generation timed out or failed! mol: {parent_smi}")
                continue

            # data_to_insert_mol = timed(database.prep_data_for_insert)(
            #     maxIsomers=1,
            #     max_mw=max_mw,
            #     max_rtb=max_rtb,
            #     max_logp=max_logp,
            #     max_tpsa=max_tpsa,
            #     prefix=prefix, parent_mol=mol_to_mutate_withHs,
            #     mol=mutated_mol, n=0, iteration=n_iteration)

            if not data_to_insert_mol:  # not check mw in __get_mutated_mol - check it here and add tautomer also
                continue
            else:
                data_to_insert_mol = data_to_insert_mol[0]

            tanimoto_sim = data_to_insert_mol[12]
            # FIX F12: an unknown similarity does not pass an active filter. See FIXES.md
            if min_tanimoto is not None or max_tanimoto is not None:
                if tanimoto_sim is None:
                    logging.warning(f'Tanimoto similarity to the original parent '
                                    f'{original_parent_id} could not be computed, so the '
                                    f'min_tanimoto/max_tanimoto filter cannot be applied. '
                                    f'Molecule generated from {parent_smi} is skipped.')
                    continue
                if min_tanimoto is not None and tanimoto_sim < min_tanimoto:
                    continue
                if max_tanimoto is not None and tanimoto_sim > max_tanimoto:
                    continue

            prepared_smi = data_to_insert_mol[2]

            if prepared_smi == mol_to_mutate_withHs.GetProp('__smi'):
                # FIX M6: WARNING -> DEBUG, written per molecule. See FIXES.md
                logging.debug(f"Duplicated mutation: {prepared_smi} {parent_smi} ")
                continue

            if check_if_mol_is_dupl(smi=prepared_smi, smi_uniq_set=smi_uniq_set, return_dupl=return_duplicates):
                duplicate_smi_list.append(prepared_smi)
                continue

            logging.debug(f"return mut res for {parent_smi} after {k} attempts in {round(time.time()-s, 3)}s")
            yield prepared_smi, list(data_to_insert_mol)

    # FIX F22: no fallback to molecules which are already in DB. Such a molecule was returned with
    # an empty insert record, which is not a failed mutation, so a molecule without any unknown
    # replacement looked productive and could even be put into the population again by
    # accept_mutation(). Now it produces nothing, which is the dead end signal. See FIXES.md

def _unique_seed_mols(initial_mols_list, excluded_smi=None):
    """Return one seed per SMILES, optionally excluding an ineffective self-restart."""
    unique_seeds, seen_smis = [], set()
    for seed in initial_mols_list:
        smi = seed.GetProp('__smi')
        if smi == excluded_smi or smi in seen_smis:
            continue
        unique_seeds.append(seed)
        seen_smis.add(smi)
    return unique_seeds


def reset_mol_by_lifetime(random_object, initial_mols_list, excluded_smi=None):
    seed_pool = _unique_seed_mols(initial_mols_list, excluded_smi=excluded_smi)
    if not seed_pool:
        return None
    initial_mol = Chem.Mol(random_object.choice(seed_pool, size=1, replace=False)[0])
    initial_mol.SetIntProp('__lifetime', 0)
    return initial_mol

def check_and_reset_mol_if_lifetime(mol, initial_mols_list, max_lifetime, random_object):
    lifetime = mol.GetIntProp('__lifetime') if mol.HasProp('__lifetime') else 0
    smi = mol.GetProp('__smi')
    if lifetime >= max_lifetime:
        init_mol = reset_mol_by_lifetime(random_object=random_object,
                                         initial_mols_list=initial_mols_list,
                                         excluded_smi=smi)
        if init_mol:
            logging.debug(f"Restart molecule: {mol.GetProp('_Name')} {smi} "
                          f"Mol exceed max_lifetime value: {lifetime} "
                          # f"term: {round(mol.GetDoubleProp('_mol_fitness'), 3)} "
                          f"docking score: {mol.GetDoubleProp('_docking_score')} ")
            return init_mol
    mol.SetIntProp('__lifetime', lifetime + 1)
    return mol


def accept_mutation(conn, current_replicas_populations, T_overall,
                    population_size, n_mol_fitness_terms, scoring='vina',
                    max_lifetime=20, mode='parallel', random_object=None,
                    initial_mols_list=None, elitism=True,
                    return_duplicates=True, pool=None, norm_func='softmax',
                    verbose=True, fitness_sharing=None, n_iteration=None,
                    diverse_fill=True, scaffold_quota=None, archive_refresh_fraction=0.0):
    """
    rather accept good mutations than bad using acceptance criterion

    :param conn:
    :param current_replicas_populations:
    :param T_overall:
    :param population_size:
    :param n_mol_fitness_terms:
    :param scoring:
    :param max_lifetime:
    :param mode: survival or parallel
    :param random_object:
    :param initial_mols_list:
    :param verbose:
    :return:
    """

    # FIX M6: WARNING -> DEBUG, written on every iteration. See FIXES.md
    logging.debug(f'Scoring: {scoring}')
    if scaffold_quota is not None and mode != 'survival':
        raise ValueError('--scaffold_quota is currently supported only with --mode survival')
    if not 0 <= archive_refresh_fraction <= 1:
        raise ValueError('archive_refresh_fraction must be between 0 and 1: '
                         f'{archive_refresh_fraction}')
    if archive_refresh_fraction > 0 and mode != 'survival':
        raise ValueError('--archive_refresh_fraction is supported only with --mode survival')

    # FIX F22: a dead end must not be put into a population again - neither as the restart of a
    # molecule which exceeded its lifetime nor by the selection of the survival mode. When every
    # seed is dead, lifetime-expired positions are replaced from the alive DB pool below.
    dead_smis = database.get_dead_end_smis(conn)
    alive_initial_mols = [mol for mol in (initial_mols_list or [])
                          if mol.GetProp('__smi') not in dead_smis]
    if initial_mols_list and not alive_initial_mols:
        logging.warning('Every seed molecule is a dead end, so lifetime restarts use docked, '
                        'non-dead molecules from DB.')
    initial_mols_list = alive_initial_mols
    lifetime_restart_positions = []

    def reset_to_seed_or_defer(mol, position, scaffold_counts=None):
        """Apply the normal seed restart, or defer an all-seeds-dead restart for one DB draw."""
        if initial_mols_list:
            if scaffold_quota is not None and scaffold_counts is not None:
                lifetime = mol.GetIntProp('__lifetime') if mol.HasProp('__lifetime') else 0
                if lifetime < max_lifetime:
                    mol.SetIntProp('__lifetime', lifetime + 1)
                    return mol

                old_scaffold = _diversity_key_for_mol(mol)
                scaffold_counts[old_scaffold] -= 1
                different_seeds = _unique_seed_mols(
                    initial_mols_list, excluded_smi=mol.GetProp('__smi'))
                eligible_seeds = [seed for seed in different_seeds
                                  if scaffold_counts[_diversity_key_for_mol(seed)] < scaffold_quota]
                if not different_seeds:
                    scaffold_counts[old_scaffold] += 1
                    mol.SetIntProp('__lifetime', lifetime + 1)
                    return mol
                seed_pool = eligible_seeds or different_seeds
                replacement = reset_mol_by_lifetime(random_object, seed_pool)
                replacement_scaffold = _diversity_key_for_mol(replacement)
                if not eligible_seeds:
                    logging.warning(
                        f'Iteration {n_iteration}: no different seed molecule fits scaffold quota '
                        f'{scaffold_quota} for lifetime restart at population position {position}; '
                        f'use the population-size-preserving seed fallback '
                        f'{replacement.GetProp("__smi")}.')
                scaffold_counts[replacement_scaffold] += 1
                logging.debug(
                    f'Iteration {n_iteration} scaffold quota lifetime restart: '
                    f'position={position}, old_smi={mol.GetProp("__smi")}, '
                    f'new_smi={replacement.GetProp("__smi")}, '
                    f'new_scaffold={replacement_scaffold!r}, '
                    f'scaffold_count={scaffold_counts[replacement_scaffold]}, '
                    f'quota={scaffold_quota}')
                return replacement
            return check_and_reset_mol_if_lifetime(
                mol=mol, initial_mols_list=initial_mols_list, max_lifetime=max_lifetime,
                random_object=random_object)
        lifetime = mol.GetIntProp('__lifetime') if mol.HasProp('__lifetime') else 0
        if lifetime >= max_lifetime:
            lifetime_restart_positions.append(position)
        else:
            mol.SetIntProp('__lifetime', lifetime + 1)
        return mol

    if mode == 'survival':
        # T_pi = 0.97
        # T = T_overall
        # tend to have duplicates
        for n in range(len(current_replicas_populations)):
            population = current_replicas_populations[n]
            previous_population_smis = {
                mol.GetProp('__smi') for mol in population.chromosomes}
            requested_refresh_count = (ceil(population_size * archive_refresh_fraction)
                                       if archive_refresh_fraction > 0 else 0)
            max_refresh_count = population_size - int(elitism)
            refresh_count = min(requested_refresh_count, max_refresh_count)
            local_survival_target = population_size - refresh_count
            if requested_refresh_count:
                logging.debug(
                    f'Iteration {n_iteration} partial archive refresh configured: '
                    f'fraction={archive_refresh_fraction}, requested={requested_refresh_count}, '
                    f'reserved={refresh_count}, local_survival_target={local_survival_target}, '
                    f'elitism={elitism}, '
                    f'diversity_pressure={"hard" if diverse_fill else "fitness_only"}')
            parents_mols, children_smi_list, unique_smi = [], [], set()
            for mutation_position, child_smi in population.mutation:
                parent_mol = population.chromosomes[mutation_position]
                parent_smi = parent_mol.GetProp('__smi')
                if return_duplicates or parent_smi not in unique_smi:
                    parents_mols.append(parent_mol)
                    unique_smi.add(parent_smi)
                # A repeated parent must not suppress its unique child: they are deduplicated
                # independently against the same candidate-SMILES set.
                if child_smi and (return_duplicates or child_smi not in unique_smi):
                    children_smi_list.append(child_smi)
                    unique_smi.add(child_smi)

            children_mols = database.get_mols_from_db(conn=conn, id_list=children_smi_list, id_term='smi')

            # median_tanimoto = molecules.calc_median_diversity(parents_mols)

            # FIX F22: the molecules which sit at a position without a mutation take part in the
            # selection as well - these are the replacements of the dead ends of this iteration.
            # The survival mode does not update positions, it rebuilds the whole population from
            # this list, so without them the replacements would be dropped and the population would
            # be padded with duplicates of the surviving molecules or reverted to the seeds.
            # See FIXES.md
            mutated_positions = {position for position, _ in population.mutation}
            known_smis = {mol.GetProp('__smi') for mol in parents_mols + children_mols}
            replacement_mols = []
            for position, mol in enumerate(population.chromosomes):
                if position in mutated_positions or mol.GetProp('__smi') in known_smis:
                    continue
                known_smis.add(mol.GetProp('__smi'))
                replacement_mols.append(mol)

            parents_and_children_list = [mol for mol in parents_mols + children_mols + replacement_mols
                                         if mol.GetProp('__smi') not in dead_smis]
            local_candidate_smis = {
                mol.GetProp('__smi') for mol in parents_and_children_list}
            recent_population_pool_smis = previous_population_smis | local_candidate_smis

            # recalculate fitness by dynamic docking score scaling
            mols_with_fitness = dynamic_fitness.calculate_full_fitness(
                parents_and_children_list=parents_and_children_list,
                n_mol_fitness_terms=n_mol_fitness_terms,
                scoring=scoring, pool=pool, norm_func=norm_func)
            local_pool_empty = len(mols_with_fitness) == 0

            # FIX F15: local counter, the parameter must stay unchanged. See FIXES.md
            n_mols_to_select = local_survival_target

            if len(mols_with_fitness) < local_survival_target:
                diff = local_survival_target - len(mols_with_fitness)
                logging.debug(f'Not enough unique candidates. Leave {diff} positions for DB '
                              f'archive filling')
            if local_pool_empty: # no mols were selected
                # Seeds are explicit only during initialization and lifetime restarts. Here they
                # remain eligible as ordinary alive DB rows and therefore follow the same archive
                # diversity, fitness, quota and uniqueness policy as every other molecule.
                # With no local survivor, every position already needs archive recovery. A
                # separate partial-refresh stage cannot add anything and would only split the same
                # hard, population-external-first DB selection across two code paths.
                refresh_count = 0
                logging.warning(
                    f'No eligible local molecule is available for population {population.n}. '
                    f'DB archive filling will attempt to rebuild the complete population; '
                    f'elitism and partial refresh are skipped for this iteration.')
                n_mols_to_select = 0

            # OPTION --fitness_sharing: retain the original values for elitism and use a separate
            # shared copy only for selection. This runs before fallback duplicates are added, so
            # padding does not change the chemical niche sizes.
            mols_with_original_fitness = np.array(mols_with_fitness, dtype=object, copy=True)
            if fitness_sharing is not None:
                mols_with_fitness, _ = dynamic_fitness.apply_fitness_sharing(
                    mols_with_fitness, threshold=fitness_sharing, radius=3, nbits=2048)

            median_lifetime = np.median([i.GetIntProp('__lifetime') for i in parents_mols])
            logging.debug(f'median lifetime: {median_lifetime}')

            # parents_offset_smilist = [i.GetProp('__smi') for i in parents_offset_list]

            # offset_id_fitness_list = np.array(database.get_terms_for_smi(conn=conn, smi_list=offset_smi_list,
            #                                                              terms=['smi', 'docking_score']))
            # if median_lifetime > 5:
            #     T+= 1
            #
            # if median_tanimoto > 0.55:
            #     if median_tanimoto <= 0.65:
            #         T *= 1.25 # reheating factor
            #     else:
            #         T *= 1.5
            #         T_pi = 1.2 # heat next decay
            #
            # # Tmax < 2sigmaFitness
            # T = min(T, 2)

            # logging.debug(f'{offset_id_fitness_list} {offset_id_fitness_list[:, 1]}')
            new_chromosomes_mols = []
            best_score = None
            elite_selected = False
            if elitism and len(mols_with_fitness):
                if fitness_sharing is None:
                    # Preserve the existing order and selection exactly when the option is off.
                    mols_with_fitness = np.array(
                        sorted(mols_with_fitness, key=lambda x: x[1], reverse=True))
                    best_mol_candidate, best_mol_score = mols_with_fitness[0]
                    mols_with_fitness = mols_with_fitness[1:]
                else:
                    # The elite is defined by the unshared full fitness. It was nevertheless present
                    # when niche sizes were calculated, and the same molecule is removed from the
                    # shared candidate rows before the weighted draw.
                    best_mol_candidate, best_mol_score = max(
                        mols_with_original_fitness, key=lambda row: row[1])
                    elite_idx = next(idx for idx, row in enumerate(mols_with_fitness)
                                     if row[0] is best_mol_candidate)
                    mols_with_fitness = np.delete(mols_with_fitness, elite_idx, axis=0)
                _mols_dock = [round(m.GetDoubleProp("_docking_score"), 3)
                              for m in mols_with_original_fitness[:, 0]]
                logging.info(
                    f'Use elitism: save best fitted candidate: {best_mol_candidate.GetProp("_Name")} {best_mol_score} '
                    f'with docking score {round(best_mol_candidate.GetDoubleProp("_docking_score"), 3)} '
                    f'from {max(_mols_dock)} to {min(_mols_dock)} and '
                    f'from {max(mols_with_original_fitness[:, 1])} '
                    f'to {min(mols_with_original_fitness[:, 1])}'
                )
                # Every population position owns an independent mutable Mol. Padding may contain
                # the same candidate row several times, and lifetime/property updates of one slot
                # must not affect another slot.
                new_chromosomes_mols.append(Chem.Mol(best_mol_candidate))
                elite_selected = True

                # FIX F15: local counter instead of the parameter. See FIXES.md
                n_mols_to_select -= 1
                best_score = best_mol_score

                if n_mol_fitness_terms > 0 :
                    logging.debug(f'Compare mol fitness: {[(i[1], i[0].GetDoubleProp("_mol_fitness")) for i in mols_with_fitness if i[0].HasProp("_mol_fitness") and i[0].GetDoubleProp("_mol_fitness") > 1e-08]} '
                              f'VS\n {[(i[1],i[0].GetDoubleProp("_mol_fitness"))  for i in mols_with_fitness if  i[0].HasProp("_mol_fitness") and i[0].GetDoubleProp("_mol_fitness") == 1e-08][:3]}')

            # FIX F5: probabilities must be cast to float and normalized. See FIXES.md
            probs = np.asarray(mols_with_fitness[:, 1], dtype=float)
            probs_sum = probs.sum()
            if probs_sum > 0:
                probs = probs / probs_sum
            elif len(probs):
                logging.warning('All fitness values are 0. Molecules are selected uniformly.')
                probs = np.full(len(probs), 1 / len(probs))

            logging.debug(f'survival dock_scores:{[round(m.GetDoubleProp("_docking_score"), 3) for m in mols_with_fitness[:, 0]]} '
                          f'scores:{mols_with_fitness[:, 1]} '
                          f'probs: {probs} '
                          f'best_mol_score: {best_score} ')
            # FIX F15: local counter, capped at the number of available molecules. See FIXES.md
            n_mols_to_select = min(n_mols_to_select, len(mols_with_fitness))
            if n_mols_to_select == 0:
                selected_idxs = np.asarray([], dtype=int)
                n_quota_skips = 0
            elif scaffold_quota is None:
                selected_idxs = random_object.choice(
                    range(len(mols_with_fitness)), size=n_mols_to_select,
                    replace=False, p=probs)
                n_quota_skips = 0
            else:
                candidate_scaffolds = {
                    _diversity_key_for_mol(mol) for mol in mols_with_fitness[:, 0]}
                elite_scaffold = (_diversity_key_for_mol(new_chromosomes_mols[0])
                                  if new_chromosomes_mols else None)
                logging.debug(
                    f'Iteration {n_iteration} scaffold quota start: quota={scaffold_quota}, '
                    f'population_size={population_size}, candidate_pool={len(mols_with_fitness)} '
                    f'molecules, candidate_scaffolds={len(candidate_scaffolds)}, '
                    f'elite_scaffold={elite_scaffold!r}')
                selected_idxs, n_quota_skips = select_with_scaffold_quota(
                    mols_with_fitness=mols_with_fitness, n_to_select=n_mols_to_select,
                    already_selected=new_chromosomes_mols, quota=scaffold_quota,
                    random_object=random_object, n_iteration=n_iteration)

            survivor_positions = []
            for m in mols_with_fitness[selected_idxs, 0]:
                survivor_positions.append(len(new_chromosomes_mols))
                new_chromosomes_mols.append(Chem.Mol(m))

            # Potential multi-replica optimization: these DB-global rows could be cached once per
            # accept_mutation() call. They remain population-local for now because production uses
            # one replica; revisit this query placement if multi-replica runs are enabled.
            archive_rows = None
            refresh_archive_injections = refresh_local_fallbacks = 0
            refresh_unreadable_smis = set()
            if refresh_count:
                database.ensure_diversity_scaffolds(conn)
                archive_rows = database.get_alive_docked_mol_diversity_terms(conn, scoring)
                if n_mol_fitness_terms > 0:
                    # Match local survival eligibility: a molecule cannot be ranked by the full
                    # objective until every requested fitness term has been calculated.
                    archive_rows = [row for row in archive_rows if row[2] is not None]

                # Primary refresh candidates come from outside this population's recent search
                # neighbourhood: neither previous-population members nor current local candidates.
                while refresh_archive_injections < refresh_count:
                    selected_smis = {
                        mol.GetProp('__smi') for mol in new_chromosomes_mols}
                    primary_rows = [
                        row for row in archive_rows
                        if row[0] not in previous_population_smis
                        and row[0] not in local_candidate_smis
                        and row[0] not in selected_smis
                        and row[0] not in refresh_unreadable_smis]
                    if not primary_rows:
                        break
                    selected_refresh_rows, _ = _select_population_archive_rows(
                        rows=primary_rows, selected_mols=new_chromosomes_mols,
                        n_to_select=refresh_count - refresh_archive_injections,
                        quota=scaffold_quota, diverse_fill=diverse_fill,
                        random_object=random_object, scoring=scoring,
                        n_mol_fitness_terms=n_mol_fitness_terms, n_iteration=n_iteration,
                        reason='partial archive refresh', allow_copies=False,
                        allow_quota_violations=False)
                    if not selected_refresh_rows:
                        break
                    refresh_mols = database.get_mols_from_db(
                        conn=conn, id_list=[row[0] for row in selected_refresh_rows],
                        id_term='smi')
                    refresh_by_smi = {mol.GetProp('__smi'): mol for mol in refresh_mols}
                    for row in selected_refresh_rows:
                        mol = refresh_by_smi.get(row[0])
                        if mol is None:
                            refresh_unreadable_smis.add(row[0])
                            logging.warning(
                                f'Iteration {n_iteration}: partial archive refresh candidate '
                                f'{row[0]} could not be read from DB and was skipped.')
                            continue
                        mol = Chem.Mol(mol)
                        mol.SetIntProp('__lifetime', 0)
                        new_chromosomes_mols.append(mol)
                        refresh_archive_injections += 1

                # If the population-external archive pool cannot fill every reserved slot, restore
                # ordinary survival semantics from unused local parent/child candidates before
                # considering unrestricted DB molecules.
                n_local_fallback = refresh_count - refresh_archive_injections
                if n_local_fallback:
                    selected_smis = {
                        mol.GetProp('__smi') for mol in new_chromosomes_mols}
                    remaining_local_rows = np.array([
                        row for row in mols_with_fitness
                        if row[0].GetProp('__smi') not in selected_smis], dtype=object)
                    local_fallback_idxs, _ = select_with_scaffold_quota(
                        mols_with_fitness=remaining_local_rows,
                        n_to_select=n_local_fallback,
                        already_selected=new_chromosomes_mols, quota=scaffold_quota,
                        random_object=random_object, n_iteration=n_iteration,
                        source='partial archive refresh local fallback')
                    for mol in (remaining_local_rows[local_fallback_idxs, 0]
                                if len(local_fallback_idxs) else []):
                        survivor_positions.append(len(new_chromosomes_mols))
                        new_chromosomes_mols.append(Chem.Mol(mol))
                        refresh_local_fallbacks += 1

            deficit = population_size - len(new_chromosomes_mols)
            archive_injections = archive_copies = 0
            # Do not retry a row which already failed during the primary refresh stage.
            archive_unreadable_smis = set(refresh_unreadable_smis)
            if deficit > 0:
                if archive_rows is None:
                    database.ensure_diversity_scaffolds(conn)
                    archive_rows = database.get_alive_docked_mol_diversity_terms(conn, scoring)
                    if n_mol_fitness_terms > 0:
                        archive_rows = [row for row in archive_rows if row[2] is not None]
                archive_scaffolds = {_diversity_key_for_row(row) for row in archive_rows}
                n_preferred_archive = sum(
                    row[0] not in recent_population_pool_smis for row in archive_rows)
                diversity_pressure = ('hard' if diverse_fill and local_pool_empty
                                      else 'soft' if diverse_fill else 'fitness_only')
                logging.debug(
                    f'Iteration {n_iteration} population archive fill: {deficit} positions '
                    f'missing, diverse_fill={diverse_fill}, '
                    f'diversity_pressure={diversity_pressure}, '
                    f'{len(archive_rows)} eligible DB molecules, '
                    f'{n_preferred_archive} outside the previous/current population pool, '
                    f'{len(archive_scaffolds)} DB scaffolds, '
                    f'{len({_diversity_key_for_mol(mol) for mol in new_chromosomes_mols})} '
                    f'scaffolds currently represented')
                # Retry after unreadable rows so all readable unique candidates are exhausted
                # before the population-size-preserving copy fallback below.
                while archive_injections < deficit:
                    selectable_archive_rows = [
                        row for row in archive_rows
                        if row[0] not in archive_unreadable_smis]
                    selected_archive_rows, _ = _select_population_archive_rows(
                        rows=selectable_archive_rows, selected_mols=new_chromosomes_mols,
                        n_to_select=deficit - archive_injections, quota=scaffold_quota,
                        diverse_fill=diverse_fill, random_object=random_object, scoring=scoring,
                        n_mol_fitness_terms=n_mol_fitness_terms, n_iteration=n_iteration,
                        allow_copies=False,
                        deprioritized_smis=recent_population_pool_smis,
                        hard_unseen=local_pool_empty)
                    if not selected_archive_rows:
                        break
                    archive_mols = database.get_mols_from_db(
                        conn=conn, id_list=[row[0] for row in selected_archive_rows], id_term='smi')
                    archive_by_smi = {mol.GetProp('__smi'): mol for mol in archive_mols}
                    for row in selected_archive_rows:
                        mol = archive_by_smi.get(row[0])
                        if mol is None:
                            archive_unreadable_smis.add(row[0])
                            logging.warning(
                                f'Iteration {n_iteration}: population archive candidate {row[0]} '
                                f'could not be read from DB and was skipped.')
                            continue
                        mol = Chem.Mol(mol)
                        mol.SetIntProp('__lifetime', 0)
                        new_chromosomes_mols.append(mol)
                        archive_injections += 1

                # Every eligible unique row has now either been loaded or marked unreadable. If
                # positions are still missing, preserve the established weighted archive-copy
                # semantics rather than routing DB-derived copies through the local-survivor
                # fallback (which would also age them immediately).
                n_archive_copies = deficit - archive_injections
                if n_archive_copies:
                    selected_by_smi = {
                        mol.GetProp('__smi'): mol for mol in new_chromosomes_mols}
                    readable_archive_rows = [
                        row for row in archive_rows
                        if row[0] in selected_by_smi
                        and row[0] not in archive_unreadable_smis]
                    selected_copy_rows, copy_stats = _select_population_archive_rows(
                        rows=readable_archive_rows, selected_mols=new_chromosomes_mols,
                        n_to_select=n_archive_copies, quota=scaffold_quota,
                        diverse_fill=diverse_fill, random_object=random_object, scoring=scoring,
                        n_mol_fitness_terms=n_mol_fitness_terms, n_iteration=n_iteration,
                        deprioritized_smis=recent_population_pool_smis,
                        hard_unseen=local_pool_empty)
                    for row in selected_copy_rows:
                        mol = Chem.Mol(selected_by_smi[row[0]])
                        mol.SetIntProp('__lifetime', 0)
                        new_chromosomes_mols.append(mol)
                        archive_injections += 1
                    archive_copies += copy_stats['copies']

            if len(new_chromosomes_mols) < population_size:
                n_fallback = population_size - len(new_chromosomes_mols)
                if len(mols_with_fitness):
                    fallback_idxs = random_object.choice(
                        range(len(mols_with_fitness)), size=n_fallback, replace=True, p=probs)
                    fallback_mols = [mols_with_fitness[int(idx), 0] for idx in fallback_idxs]
                elif len(new_chromosomes_mols) == 0:
                    logging.warning(
                        f'No eligible local or archive molecule is available for population '
                        f'{population.n}. The population is retained and its lifetimes are '
                        f'advanced normally.')
                    if scaffold_quota is not None:
                        retained_scaffold_counts = collections.Counter(
                            _diversity_key_for_mol(mol) for mol in population.chromosomes)
                    else:
                        retained_scaffold_counts = None
                    for position, mol in enumerate(population.chromosomes):
                        population.chromosomes[position] = reset_to_seed_or_defer(
                            mol, (n, position), retained_scaffold_counts)
                    continue
                else:
                    # Elitism can remove the only unique candidate from the weighted pool. If DB
                    # reconstruction also failed, copies of that elite are the only safe way to
                    # preserve the population-size invariant.
                    fallback_idxs = random_object.choice(
                        range(len(new_chromosomes_mols)), size=n_fallback, replace=True)
                    fallback_mols = [new_chromosomes_mols[int(idx)] for idx in fallback_idxs]
                for mol in fallback_mols:
                    survivor_positions.append(len(new_chromosomes_mols))
                    new_chromosomes_mols.append(Chem.Mol(mol))
                archive_copies += n_fallback
                logging.warning(
                    f'Iteration {n_iteration}: population archive returned too few readable '
                    f'molecules; {n_fallback} fallback copies preserve population size.')

            # Normal survivors age after archive filling. With a quota, a seed restart can prefer
            # a seed which keeps the cap. The elite and DB injections retain their existing lifetime
            # semantics.
            if scaffold_quota is not None:
                scaffold_counts = collections.Counter(
                    _diversity_key_for_mol(mol) for mol in new_chromosomes_mols)
            else:
                scaffold_counts = None
            for position in survivor_positions:
                new_chromosomes_mols[position] = reset_to_seed_or_defer(
                    new_chromosomes_mols[position], (n, position), scaffold_counts)

            n_normal_survivors = (
                len(selected_idxs) + int(elite_selected) + refresh_local_fallbacks)
            final_counts = collections.Counter(
                _diversity_key_for_mol(mol) for mol in new_chromosomes_mols)
            if refresh_count:
                final_smis = {mol.GetProp('__smi') for mol in new_chromosomes_mols}
                logging.debug(
                    f'Iteration {n_iteration} partial archive refresh result: '
                    f'requested={requested_refresh_count}, reserved={refresh_count}, '
                    f'genuine_archive={refresh_archive_injections}, '
                    f'local_fallback={refresh_local_fallbacks}, '
                    f'other_db_fallback={archive_injections}, '
                    f'unreadable={len(refresh_unreadable_smis)}, '
                    f'copies={len(new_chromosomes_mols) - len(final_smis)}, '
                    f'unique_molecules={len(final_smis)}, '
                    f'unique_scaffolds={len(final_counts)}')
            if scaffold_quota is not None:
                final_violations = sum(max(0, count - scaffold_quota)
                                       for count in final_counts.values())
                logging.debug(
                    f'Iteration {n_iteration} scaffold quota result: quota={scaffold_quota}, '
                    f'normal_survivors={n_normal_survivors}, '
                    f'archive_injections={archive_injections}, quota_skips={n_quota_skips}, '
                    f'quota_violations={final_violations}, archive_copies={archive_copies}, '
                    f'{len(new_chromosomes_mols)} molecules, {len(final_counts)} unique scaffolds, '
                    f'largest scaffold group={max(final_counts.values(), default=0)}')
            else:
                logging.debug(
                    f'Iteration {n_iteration} population archive result: '
                    f'diverse_fill={diverse_fill}, '
                    f'normal_survivors={n_normal_survivors}, '
                    f'archive_injections={archive_injections}, archive_copies={archive_copies}, '
                    f'archive_unreadable={len(archive_unreadable_smis)}, '
                    f'{len(new_chromosomes_mols)} molecules, '
                    f'{len({mol.GetProp("__smi") for mol in new_chromosomes_mols})} unique, '
                    f'{len(final_counts)} unique scaffolds, '
                    f'largest scaffold group={max(final_counts.values(), default=0)}')

            logging.debug(f'survival: selected mols: {[m.GetProp("_Name") for m in new_chromosomes_mols]} with scores: '
                          f'docking: {[round(m.GetDoubleProp("_docking_score"), 3) for m in new_chromosomes_mols]} '
                          f'mol_fitness: {([round(m.GetDoubleProp("_mol_fitness"), 3) for m in new_chromosomes_mols if m.HasProp("_mol_fitness")])} '
                          f'probs: [{best_score}], {+probs[selected_idxs]} '
                          f'probs2: [{best_score}], {mols_with_fitness[selected_idxs, 1]} '
                          f'Sorted docking: {sorted([round(m.GetDoubleProp("_docking_score"), 3) for m in new_chromosomes_mols])}')

            current_replicas_populations[n].chromosomes = new_chromosomes_mols
            logging.debug(f'survival mode: new population lenght: {len(new_chromosomes_mols)}')
        # T *= T_pi

    else:
        def age_retained_population(population, n_population, accepted_positions=()):
            """Age each position which was not replaced by an accepted child exactly once."""
            positions_to_skip = (set(accepted_positions) | getattr(
                population, '_positions_replaced_after_mutation', set()))
            for position, mol in enumerate(population.chromosomes):
                if position not in positions_to_skip:
                    population.chromosomes[position] = reset_to_seed_or_defer(
                        mol, (n_population, position))

        for n in range(len(current_replicas_populations)):
            population = current_replicas_populations[n]
            parents_smi_list, children_smi_list = [], []
            for mutation_position, child_smi in population.mutation:
                parents_smi_list.append(population.chromosomes[mutation_position].GetProp('__smi'))
                if child_smi:
                    children_smi_list.append(child_smi)

            # parents_mols = population.chromosomes[population.mutation[:, 0]]
            # children_smi_list = set(population.chromosomes[population.mutation[:, 1]])
            # children_mols = database.get_mol_from_db(conn=conn, id_list=list(set(parents_smi_list+children_smi_list)), id_term='smi')
            parents_and_children_smilist = list(set(parents_smi_list+children_smi_list))
            parents_and_children_list = database.get_mols_from_db(conn=conn, id_list=parents_and_children_smilist, id_term='smi')
            mols_with_fitness = dynamic_fitness.calculate_full_fitness(
                parents_and_children_list=parents_and_children_list,
                n_mol_fitness_terms=n_mol_fitness_terms,
                scoring=scoring, pool=pool, norm_func=norm_func)
            # FIX F8: keep the population if nothing has a docking score. See FIXES.md
            if len(mols_with_fitness) == 0:
                logging.warning(f'No molecule with a docking score in population {population.n}. '
                                f'No mutation can be accepted in this iteration.')
                age_retained_population(population, n)
                continue
            if fitness_sharing is not None:
                mols_with_fitness, _ = dynamic_fitness.apply_fitness_sharing(
                    mols_with_fitness, threshold=fitness_sharing, radius=3, nbits=2048)
            if  round(sum(mols_with_fitness[:,1]), 3) == 1:
                activation_scale_value = 100
            else:
                activation_scale_value = 10

            smi_dict_with_fitness = {m.GetProp('__smi'): round(fitness_score, 3) for m, fitness_score in mols_with_fitness}
            mol_dict = {m.GetProp('__smi'): m for m, _ in mols_with_fitness}

            # debug purpose
            _mols_with_fitness_debug = np.array(sorted(mols_with_fitness, key=lambda x: x[1], reverse=True))
            _ds = [round(i.GetDoubleProp('_docking_score'), 3) for i in _mols_with_fitness_debug[:, 0]]
            _fitness = _mols_with_fitness_debug[:, 1]
            logging.debug(f'docking_scores: {_ds} '
                          f'fitness: {_fitness} '
                          f'scaled fitness: {activation_scale_value*_fitness}'
                          f' best fitted candidate: {_fitness[0]}, {_ds[0]}')

            accepted_positions = set()
            for mutation_position, mutation_smi in population.mutation:
                parent_mol = population.chromosomes[mutation_position]
                parent_smi = parent_mol.GetProp('__smi')

                if parent_mol.HasProp('__lifetime'):
                    lifetime = parent_mol.GetIntProp('__lifetime')
                else:
                    logging.debug('No lifetime prop')
                    parent_mol.SetIntProp('__lifetime', 0)
                    lifetime = 0
                # if lifetime >= max_lifetime-3:  # mol stack or initial mol stack
                # if lifetime >= 10:
                #     activation_func = np.exp2
                # else:
                activation_func = np.exp

                if parent_smi == mutation_smi:
                    logging.debug('Mutation to the same molecule')
                    continue
                if mutation_smi not in smi_dict_with_fitness:
                    logging.debug(f'Cannot read new mutation from db: {mutation_smi}')
                    continue
                # FIX F8: the parent can be missing from the fitness dict as well. See FIXES.md
                if parent_smi not in smi_dict_with_fitness:
                    logging.debug(f'Cannot read the parent mol from db: {parent_smi}. '
                                  f'Mutation to {mutation_smi} is not accepted.')
                    continue
                if smi_dict_with_fitness[mutation_smi] < 0:
                    continue

                diff = round(float(smi_dict_with_fitness[mutation_smi]) - float(smi_dict_with_fitness[parent_smi]), 3)
                random_value = random_object.random()
                if diff > 0 or random_value < activation_func(activation_scale_value * diff):
                    logging.debug(f'Accepted mutation activation value:\n. '
                                                  f'diff={diff}. from {smi_dict_with_fitness[parent_smi]} to {smi_dict_with_fitness[mutation_smi]} '
                                                  f'from {parent_mol.GetProp("_docking_score")} to {mol_dict[mutation_smi].GetProp("_docking_score")} '
                                                  f'from {parent_mol.GetProp("_Name")} to {mol_dict[mutation_smi].GetProp("_Name")}'
                                                  f'{lifetime} '
                                                  f'{activation_func} '
                                                  f'random_value: {random_value} '
                                                  f'activation_value: {activation_func(activation_scale_value * diff)}')
                    current_replicas_populations[n].chromosomes[mutation_position] = mol_dict[mutation_smi]
                    accepted_positions.add(mutation_position)

            age_retained_population(population, n, accepted_positions)

    if lifetime_restart_positions:
        replaced_positions = _replace_positions(
            conn=conn, populations=current_replicas_populations,
            positions=lifetime_restart_positions, random_object=random_object, scoring=scoring,
            n_mol_fitness_terms=n_mol_fitness_terms, n_iteration=n_iteration,
            diverse_fill=diverse_fill, scaffold_quota=scaffold_quota,
            replacement_reason='lifetime restart')
        for n_population, n_chromosome in set(lifetime_restart_positions) - replaced_positions:
            mol = current_replicas_populations[n_population].chromosomes[n_chromosome]
            lifetime = mol.GetIntProp('__lifetime')
            mol.SetIntProp('__lifetime', lifetime + 1)
            logging.warning(f'Iteration {n_iteration}: lifetime restart of '
                            f'{mol.GetProp("__smi")} was skipped; its lifetime is now '
                            f'{lifetime + 1}.')

    return current_replicas_populations

# def _init_pool(smi_uniq_pool):
#     global smi_uniq_pool_per_population
#     # sample_func = sample_func_wrk
#     smi_uniq_pool_per_population = smi_uniq_pool   # local copy, created once
#     signal.signal(signal.SIGALRM, _timeout_handler)

# def order_by_mw(mol_list):
#     mw_list = [m.GetDoubleProp('__mw') for m in mol_list]
#     mol_list = sorted(mol_list, key=lambda x: mw_list[mol_list.index(x)], reverse=True)
#     logging.debug(f'sort mols by mw: {[m.GetDoubleProp("__mw") for m in mol_list]}')
#     return mol_list

def __mp_mutate_population(mols_to_mutate_with_population_idx,
                           tautomerization, fragment_db, sample_func,
                           n_iteration, batch_size, return_duplicates,
                           physchem_range_dict, prefix, smi_uniq_pool,
                           ncpu, db_fname, pool,
                           n_attempt=1, timeout=70,
                           # random_obj=None,
                           min_tanimoto=None,
                           max_tanimoto=None,
                           seed=None,
                           **kwargs):
    """

    :param mols_to_mutate_with_population_idx:
    :param tautomerization:
    :param fragment_db:
    :param sample_func:
    :param n_iteration:
    :param batch_size:
    :param return_duplicates:
    :param physchem_range_dict:
    :param prefix:
    :param smi_uniq_pool:
    :param ncpu:
    :return:
    """
    s = time.time()
    failed_mutations, duplicated_mols = [], []
    # (population index, chromosome index) -> (elapsed s, timeout s) of the mutations which produced
    # nothing because their time ran out. The cause does not change the marking, but a timeout
    # depends on the machine, so those molecules are reported separately (see FIXES.md, F22)
    timeout_mutations = {}
    new_smi_pool = set()
    result = []
    data_to_insert_mol_list =[]

    # with Pool(min(len(mols_to_mutate_with_population_idx), ncpu*10), initializer=_init_pool, initargs=(smi_uniq_pool_per_population,)) as pool:
    n_population_n_chromosome_ind_list = [(i[1], i[2]) for i in mols_to_mutate_with_population_idx] #  (n_population, n_chromosome) = index for mol
    # logging.debug(f'init pool in {round(time.time()-s, 3)} s')

    mutation_results = list(pool.imap_unordered(partial(
                                              _mp_mutate_mol_with_smi_uniq_per_population,
    # for mut_res in map(partial(_mp_mutate_mol_with_smi_uniq_per_population,
                                              n_iteration=n_iteration,
                                              return_n_mol=1,
                                              batch_size=batch_size,
                                              return_duplicates=return_duplicates,
                                              tautomerization=tautomerization,
                                              ncores=1,
                                              fragment_db=fragment_db,
                                              # sample_func=sample_func,
                                              physchem_range_dict=physchem_range_dict,
                                              prefix=prefix,
                                              smi_uniq_pool=smi_uniq_pool,
                                              # max_attempt=4,
                                              db_fname=db_fname,
                                              timeout=timeout,
                                              min_tanimoto=min_tanimoto,
                                              max_tanimoto=max_tanimoto,
                                              run_seed=seed,
                                              n_attempt=n_attempt,
                                              # random_ob=random_obj,
                                              **kwargs),
                                      mols_to_mutate_with_population_idx))
    # Worker completion order depends on cluster scheduling. Resolve duplicate candidates in stable
    # population/position order so --seed controls which parent keeps a co-occurring molecule.
    for mut_res in sorted(mutation_results, key=lambda item: (item[0], item[1])):
        # s1 = time.time()
        n_population, n_chromosome, eta_time, res = mut_res
        mols_to_mutate_with_population_idx[n_population_n_chromosome_ind_list.index((n_population, n_chromosome))][0].SetDoubleProp('__ETA_mut', eta_time)
        if not res:
            failed_mutations.append([n_population, n_chromosome])
            if eta_time >= timeout:
                timeout_mutations[(n_population, n_chromosome)] = (eta_time, timeout)
        else:
            mutation_smi, data_to_insert_mol = res[0]
            if not mutation_smi:
                failed_mutations.append([n_population, n_chromosome])
                continue
            if not return_duplicates:
                if mutation_smi in new_smi_pool:
                    if n_attempt < 2:
                        duplicated_mols.append(mols_to_mutate_with_population_idx[n_population_n_chromosome_ind_list.index((n_population, n_chromosome))])
                        continue
                    else:
                        logging.debug(f'Iteration {n_iteration} allow co-occurred mutation. N_attempt: {n_attempt} for parent mol: {mols_to_mutate_with_population_idx[n_population_n_chromosome_ind_list.index((n_population, n_chromosome))][0].GetProp("_Name")}')
                else:
                    new_smi_pool.add(mutation_smi)

            result.append((n_population, n_chromosome, mutation_smi))
            if data_to_insert_mol:
                data_to_insert_mol_list.append(tuple(data_to_insert_mol))


    logging.debug(f'Iteration {n_iteration} finish collecting mutations in {round(time.time()-s, 3)}s')

    # s1 = time.time()
    smi_uniq_pool.update(new_smi_pool)
    # logging.debug(f'finish updating smi pool after mutation in {round(time.time() - s1, 3)}s')

    if not return_duplicates and duplicated_mols and n_attempt < 2:
        logging.debug(f'Iteration {n_iteration} co-occurred duplicates. Rerun procedure {n_attempt}')
        (new_res, data_to_insert_mol_new_list, failed_new_mutations,
         new_timeout_mutations) = __mp_mutate_population(mols_to_mutate_with_population_idx=duplicated_mols,
                                          tautomerization=tautomerization, fragment_db=fragment_db,
                                          sample_func=sample_func, n_iteration=n_iteration,
                                          batch_size=batch_size, return_duplicates=return_duplicates,
                                          physchem_range_dict=physchem_range_dict, prefix=prefix,
                                          smi_uniq_pool=smi_uniq_pool,
                                          ncpu=ncpu, n_attempt=2, db_fname=db_fname, pool=pool,
                                          timeout=25, #random_obj=random_obj,
                                          min_tanimoto=min_tanimoto,
                                          max_tanimoto=max_tanimoto,
                                          seed=seed,
                                          **kwargs)
        failed_mutations.extend(failed_new_mutations)
        timeout_mutations.update(new_timeout_mutations)
        result.extend(new_res)
        data_to_insert_mol_list.extend(data_to_insert_mol_new_list)
            # yield res

    logging.debug(f'Iteration {n_iteration} finish mutation procedure in {round(time.time()-s, 3)} s')
    return result, data_to_insert_mol_list, failed_mutations, timeout_mutations

def supply_parent_child_mols(d):
    # d - {parent_mol: [child_mol1, child_mol2, ...], ...}
    n = 0
    for parent_mol, child_mols in d.items():
        for child_mol in child_mols:
            yield parent_mol, child_mol, n
            n += 1

def __run_prolif_guided_mutations(replicas_populations, protein_prolif_pdb, pool, db_fname,
                                  physchem_range_dict, smi_uniq_pool, return_duplicates,
                                  tautomerization, n_iteration):
    data_to_insert_mol_list = []
    max_mw = physchem_range_dict['max_mw_plus_range']
    max_rtb = physchem_range_dict['max_rtb_plus_range']
    max_logp = physchem_range_dict['max_logp_plus_range']
    max_tpsa = physchem_range_dict['max_tpsa_plus_range']
    # logging.warning(f"{replicas_populations[0].best_mol.GetProp('_Name')} "
    #                 f"{replicas_populations[0].best_mol_idx}")

    for population in replicas_populations:
        smi_uniq_set_per_1_population = smi_uniq_pool
        if population.best_mol and population.best_mol_idx is not None:
            best_mol = Chem.Mol(population.best_mol)
            mol3d = database.get_mols_from_db(id_list=[best_mol.GetProp('__smi')],
                                              id_term='smi', add_sql=None, conn=None, db_fname=db_fname, from_block='mol')[0]
            if best_mol.HasProp('protected_user_canon_ids'):
                protected_user_ids = set(
                    user_protected_atoms.get_atom_idxs_for_canon(
                        mol=best_mol,
                        canon_idxs=list(map(int, best_mol.GetProp('protected_user_canon_ids').split(',')))))
            else:
                protected_user_ids = set()

            mutated_mols = run_prolif_guided_mutation(mol=mol3d, protein_pdb=protein_prolif_pdb, protected_ids=protected_user_ids)

            mutated_res_dict = {best_mol:mutated_mols}
            if protected_user_ids:
                mutated_res_dict = user_protected_atoms.assign_protected_ids(mutated_res_dict)
                mutated_res_dict = user_protected_atoms.set_isotope_to_parent_protected_atoms(mutated_res_dict)
            if tautomerization:
                mutated_res_dict = molecules.get_major_tautomer(mutated_res_dict)
            if protected_user_ids:
                mutated_res_dict = user_protected_atoms.assign_protected_ids_from_isotope(mutated_res_dict)

            original_parent_id = best_mol.GetProp('__parent') if best_mol.HasProp('__parent') else None
            if original_parent_id is None:
                original_parent_id = best_mol.GetProp('_Name')
            try:
                original_parent_mol = database.get_mols_from_db(id_list=[original_parent_id],
                                                                id_term='id',
                                                                db_fname=db_fname,
                                                                from_block='mol')[0]
            except Exception:
                original_parent_mol = best_mol

            try:
                for d in pool.starmap(partial(database.prep_data_for_insert, iteration=n_iteration, max_rtb=max_rtb, max_mw=max_mw,
                                           max_logp=max_logp, max_tpsa=max_tpsa, maxIsomers=1, prefix=None,
                                           parent_original_mol=original_parent_mol,
                                           parent_original_id=original_parent_id),
                                      supply_parent_child_mols(mutated_res_dict)):
                    data_to_insert_mol_list.extend(d)
            except Exception as e:
                logging.warning(f'Prolif guided mutation: {e}')

            for data in data_to_insert_mol_list:
                mutation_smi = data[2]
                if mutation_smi:
                    population.mutation.append((population.best_mol_idx, mutation_smi))
                    if mutation_smi not in smi_uniq_set_per_1_population and not return_duplicates:
                        smi_uniq_pool.add(mutation_smi)

            logging.debug(f'Return {len(data_to_insert_mol_list)} prolif-guided mutations for {best_mol.GetProp("_Name")} mol')

    return replicas_populations, data_to_insert_mol_list, smi_uniq_pool


def __mutate_replicas_population(replicas_populations,
                                 smi_uniq_pool,
                                 n_iteration,
                                 tautomerization,
                                 ncpu, fragment_db,
                                 mutation_rate,
                                 physchem_range_dict,
                                 prefix,
                                 return_duplicates,
                                 db_fname,
                                 pool,
                                 mode='mutation',
                                 batch_size=100,
                                random_obj=None,
                                 min_tanimoto=None,
                                 max_tanimoto=None,
                                 seed=None,
                                 **kwargs):
    """

    :param replicas_populations:
    :param smi_uniq_pool:
    :param n_iteration:
    :param tautomerization:
    :param ncpu:
    :param mode: mutation or crossover
    :param prefix:
    :param fragment_db: path to CReM fragment db
    :param kwargs:
    :return:
    """
    prepared_data_to_db_list, all_mol_idxs_to_mutate, failed_mutations = [], [], []
    sample_func = None

    start_time = time.time()

    if mode == 'mutation':
        all_mol_idxs_to_mutate = list(
            chain.from_iterable([population.idx_to_mutate for population in replicas_populations]))
    elif mode == 'crossover':
        sample_func = crossover.sample_contrib_crem
        all_mol_idxs_to_mutate = list(
            chain.from_iterable([population.idx_to_crossover for population in replicas_populations]))

    logging.debug(f'Iteration {n_iteration} '
                  f'Start {mode} of {len(all_mol_idxs_to_mutate)} molecules '
                  f'fragment_db: {fragment_db} '
                  f'mutation_rate: {mutation_rate} '
                  f'kwargs: {kwargs} '
                  f'idxs: {all_mol_idxs_to_mutate}')

    # need population idx to check smi duplicates per corresponding population during all generations
    mols_to_mutate_with_population_idx = np.array([
        (replicas_populations[idx_population].chromosomes[idx_chromosome], idx_population, idx_chromosome)
        for idx_population, idx_chromosome in all_mol_idxs_to_mutate])

    indx_list = range(len(mols_to_mutate_with_population_idx))
    eta_list = [mols_to_mutate_with_population_idx[indx][0].GetDoubleProp('__ETA_mut') for indx in indx_list]
    # indx_list_sorted = sorted(indx_list, key=lambda x: eta_list[indx_list.index(x)], reverse=True)
    indx_list_sorted = sorted(indx_list, key=lambda x: eta_list[x], reverse=True)
    mols_to_mutate_with_population_idx = mols_to_mutate_with_population_idx[indx_list_sorted]
    logging.debug(f'sorted mols by __ETA_mut: {[mol_tuple[0].GetDoubleProp("__ETA_mut") for mol_tuple in mols_to_mutate_with_population_idx]}')

    # order_by_mw(mols_to_mutate_with_population_idx)

    result_list, new_smi_dict = [], collections.defaultdict(list)
    (mut_res, data_to_insert_mol_list, failed_mutations,
     timeout_mutations) = __mp_mutate_population(mols_to_mutate_with_population_idx=mols_to_mutate_with_population_idx,
                                      tautomerization=tautomerization, fragment_db=fragment_db,
                                      sample_func=sample_func, n_iteration=n_iteration,
                                      batch_size=batch_size, return_duplicates=return_duplicates,
                                      physchem_range_dict=physchem_range_dict, prefix=prefix,
                                      smi_uniq_pool=smi_uniq_pool,
                                      ncpu=ncpu, db_fname=db_fname,
                                       pool=pool, timeout=30,
                                       # random_obj=random_obj,
                                       min_tanimoto=min_tanimoto,
                                       max_tanimoto=max_tanimoto,
                                       seed=seed,
                                        **kwargs)

    for res in mut_res:
        if res:
            n_population, n_chromosome, mutation_smi = res
            if mutation_smi:
                replicas_populations[n_population].mutation.append((n_chromosome, mutation_smi))
                if not return_duplicates:
                    new_smi_dict[n_population].append(mutation_smi)
            # if data_to_insert_mol:  # new smi
            #     prepared_data_to_db_list.append(tuple(data_to_insert_mol))
            #     new_smi_dict[n_population].append(mutation_smi)
            #
    prepared_data_to_db_list.extend(data_to_insert_mol_list)

    # logging.debug(f'Iteration: {n_iteration} '
    #               f'Finish mutation of {len(mols_to_mutate_with_population_idx)} molecules in {round(time.time() - start_time, 1)} s ')
    # s = time.time()

    logging.debug(f'Iteration {n_iteration} '
                  f'Finish mutation of {len(mols_to_mutate_with_population_idx)} molecules in {round(time.time() - start_time, 1)} s '
                  f'Duplicated mols: {len(list(mols_to_mutate_with_population_idx)) - len(prepared_data_to_db_list)} '
                  )

    if not return_duplicates:
        s = time.time()
        for smi_list in new_smi_dict.values():
            smi_uniq_pool.update(set(smi_list))
        logging.debug(f'Iteration {n_iteration} '
                      f'uniq smi set update in {round(time.time()-s, 3)} s ')

    return replicas_populations, prepared_data_to_db_list, smi_uniq_pool, failed_mutations, timeout_mutations


def __get_idxs_in_population_to_mutate_or_to_crossover_child(population, n, mutation_rate,
                                                             random_object, dead_smis=()):
    """

    :param population:
    :param n:
    :param random_object: Random class
    :param dead_smis: SMILES of the dead ends, they are not mutated any more
    :return:
    """
    idxs = [idx for idx, mol in enumerate(population.chromosomes)
            if mol.GetProp('__smi') not in dead_smis]
    if len(idxs) != len(population.chromosomes):
        logging.debug(f'{len(population.chromosomes) - len(idxs)} molecules of population '
                      f'{population.n} are dead ends and are not mutated')
    idxs_to_mutate = random_object.choice(idxs, size=int(mutation_rate * len(idxs)), replace=False)
    idxs_in_population_to_crossover = [(n, i) for i in idxs if i not in idxs_to_mutate]
    idxs_in_population_to_mutate = [(n, i) for i in idxs_to_mutate]

    return idxs_in_population_to_mutate, idxs_in_population_to_crossover

def prepare_mutation(mol, parent_mol, protected_user_ids, tautomerization):
    mutated_res_dict = {parent_mol: [mol]}
    if protected_user_ids:
        mutated_res_dict = user_protected_atoms.assign_protected_ids(mutated_res_dict)
        mutated_res_dict = user_protected_atoms.set_isotope_to_parent_protected_atoms(mutated_res_dict)
    if tautomerization:
        mutated_res_dict = molecules.get_major_tautomer(mutated_res_dict)
    if protected_user_ids:
        mutated_res_dict = user_protected_atoms.assign_protected_ids_from_isotope(mutated_res_dict)
    return mutated_res_dict[parent_mol][0]

@timed
def __get_mutated_mols(mol_to_mutate_withHs, fragment_db,
                       batch_size=10,
                       return_n_mol=1,  # max_size=None,
                       ncores=1,#
                       protected_user_ids=set(),
                       smi_uniq_set=set(),
                       mutation_seed=None,
                       tautomerization=False,
                       sample_func=None,
                       max_mw=None, max_rtb=None, max_logp=None, max_tpsa=None,
                       # random_obj=None,
                       **kwargs):
    """

    :param mol_to_mutate_withHs:
    :param fragment_db:
    :param batch_size:
    :param return_n_mol:
    :param ncores:
    :param tautomerization:
    :param sample_func:
    :param max_mw:
    :param max_rtb:
    :param max_logp:
    :param max_tpsa:
    :param kwargs:
    :return:
    """
    rng = random.Random()
    if mutation_seed is None:
        rng.seed((os.getpid() << 16) ^ int(time.time() * 1000))
    else:
        rng.seed(mutation_seed)
    parent_smi = mol_to_mutate_withHs.GetProp('__smi')

    duplicate_smi_list = []
    mol_to_mutate_withHs = Chem.rdchem.Mol(mol_to_mutate_withHs)

    # if not max_size and ('max_size' not in kwargs or kwargs['max_size'] is None):
    #     # logging.debug('Set CReM max_size dynamicly based on mol_to_mutate_withHs properties')
    #     max_size = self.__get_dynamic_max_size_for_mutation(
    #         docking_score=mol_to_mutate_withHs.GetDoubleProp('_docking_score'))
    #     # logging.debug(f'Use dynamic mutation max size: {max_size}')

    # if 'max_size' in kwargs and kwargs['max_size'] is not None:
    #     max_size = kwargs['max_size']
    # if 'max_size' in kwargs:
    #     kwargs.pop('max_size')

    if 'max_inc' not in kwargs or kwargs['max_inc'] is None:
        # logging.debug('Set CReM max_inc dynamically based on mol_to_mutate_withHs properties')
        max_inc = __get_optim_max_inc(mol_to_mutate_withHs, max_mw=max_mw)
        kwargs['max_inc'] = max_inc

    if 'min_inc' not in kwargs or kwargs['min_inc'] is None:
        # logging.debug('Set CReM min_inc dynamicly based on mol_to_mutate_withHs properties')
        min_inc = __get_optim_min_inc(mol_to_mutate_withHs)
        kwargs['min_inc'] = min_inc

    # FIX C4: CReM does not accept max_size=None. See FIXES.md
    kwargs = {key: value for key, value in kwargs.items() if value is not None}

    protected_ids = set()
    # mol_to_mutate_withHs = Chem.AddHs(mol_to_mutate_withHs)
    if not protected_user_ids and mol_to_mutate_withHs.HasProp('protected_user_canon_ids'):
        protected_user_ids = set(
            user_protected_atoms.get_atom_idxs_for_canon(
                mol=mol_to_mutate_withHs,
                canon_idxs=list(map(int, mol_to_mutate_withHs.GetProp('protected_user_canon_ids').split(',')))))

    protected_contrib_ids = []
    if mol_to_mutate_withHs.HasProp('_protected_contrib_canon_ids'):
        protected_contrib_canon_ids = ast.literal_eval(
            mol_to_mutate_withHs.GetProp('_protected_contrib_canon_ids'))
        if not isinstance(protected_contrib_canon_ids, (list, tuple, set)) or not all(
                isinstance(idx, int) for idx in protected_contrib_canon_ids):
            raise ValueError('_protected_contrib_canon_ids must contain only integer atom IDs')
        protected_contrib_ids = set(user_protected_atoms.get_atom_idxs_for_canon(
            mol=mol_to_mutate_withHs, canon_idxs=protected_contrib_canon_ids))

    protected_ids.update(protected_user_ids, protected_contrib_ids)
    protected_ids_ele = [mol_to_mutate_withHs.GetAtomWithIdx(idx).GetSymbol() for idx in protected_ids]

    # remove explicit hydrogen and charges and redefine protected atom ids,
    # also redefine Hs if all Hs which were bound to a heavy atom should be protected
    heavy_atoms_idxs_with_allprotectedHs = molecules.get_heavy_atoms_with_all_protected_Hs(
        mol_to_mutate_withHs, protected_ids)

    for i in protected_ids:
        mol_to_mutate_withHs.GetAtomWithIdx(i).SetIntProp('__tmp', 1)
    for i in heavy_atoms_idxs_with_allprotectedHs:
        # assert mol_to_mutate_withHs.GetAtomWithIdx(i).
        mol_to_mutate_withHs.GetAtomWithIdx(i).SetIntProp('__tmp_protect_all_Hs', 1)

    mol_to_mutate_withHs_neutralized = Chem.AddHs(molecules.neutralize_atoms(Chem.RemoveHs(mol_to_mutate_withHs)),
                                                  addCoords=True)

    protected_ids_after_neutralization = []
    for a in mol_to_mutate_withHs_neutralized.GetAtoms():
        if a.HasProp('__tmp') and a.GetIntProp('__tmp'):
            protected_ids_after_neutralization.append(a.GetIdx())
            a.ClearProp('__tmp')
        if a.HasProp('__tmp_protect_all_Hs') and a.GetIntProp('__tmp_protect_all_Hs'):
            Hs_with_heavy_atom_idxs = list \
                (molecules.get_Hs_atoms_bound_to_heavy_atom(mol_to_mutate_withHs_neutralized,
                                                            heavy_idx=a.GetIdx()))
            protected_ids_after_neutralization.extend(Hs_with_heavy_atom_idxs)
            a.ClearProp('__tmp_protect_all_Hs')

    protected_ids_after_neutralization = set(protected_ids_after_neutralization)
    protected_ids_after_neutralization_ele = [mol_to_mutate_withHs_neutralized.GetAtomWithIdx(idx).GetSymbol() for idx
                                              in protected_ids_after_neutralization]
    try:
        assert all([i in protected_ids_ele for i in protected_ids_after_neutralization_ele])
    except AssertionError as e:
        logging.exception(f'Atom contribution error. Not corresponded protected_ids_ele before and after neutralization: '
                          f'{protected_ids_ele} and {protected_ids_after_neutralization_ele} '
                          f'for {parent_smi} '
                          f'{e}')
        return None, 0

    # logging.debug(f'start mol: {Chem.MolToSmiles(mol_to_mutate_withHs_neutralized)} {mol_to_mutate_withHs.GetProp("__smi")} '
    #               f'{mol_to_mutate_withHs.GetProp("_Name")} {protected_ids_after_neutralization}')



    # kwargs.update({ 'mol':mol_to_mutate_withHs_neutralized,
    #                 'protected_ids':protected_ids_after_neutralization,
    #                 'return_mol':True,
    #                 'max_replacements':batch_size*return_n_mol,
    #                 'ncores':ncores,
    #                 'db_name':fragment_db,
    #                 'symmetry_fixes':False,
    #                 'sample_func':sample_func})

    # try:
    #     res = run_with_timeout(mutate_mol, kwargs=kwargs, timeout=20)
    # except TimeoutError:
    #     logging.debug(f"Crem generation timed out! mol: {mol_to_mutate_withHs.GetProp('__smi')}")
    #     return None
    #
    # res = list(res)

    items = get_replacements(mol1=mol_to_mutate_withHs_neutralized,
                             protected_ids_1=protected_ids_after_neutralization,
                             # max_size=max_size,
                             db_name=fragment_db,
                             symmetry_fixes=False,
                             sample_func=sample_func,
                             # TODO check if mutation need limitation
                             # mw=(1, mw), rtb=(0, rtb), logp=(-100, logp), tpsa=(0, tpsa),
                             return_frag_smi_only=False,
                             **kwargs)
    # items = timed(list, 'transform items to list')(items)
    # timed(rng.shuffle(items), 'shuffle items')

    # FIX M3: record the consumed replacements instead of querying CReM twice. See FIXES.md
    replacements_seen = []

    def _record_consumed(replacements, sink):
        for replacement in replacements:
            sink.append(replacement)
            yield replacement

    mol_gen = get_mols_from_replacements(mol_to_mutate_withHs_neutralized,
                                          radius=kwargs['radius'],
                                          replacements=_record_consumed(items, replacements_seen),
                                          return_mol=True)
    s = time.time()
    for mutated_res in mol_gen:
        if mutated_res:
            # FIX F2: None-safe membership test. See FIXES.md
            if smi_uniq_set and mutated_res[0] in smi_uniq_set:
                duplicate_smi_list.append((mutated_res[0], mutated_res[1]))
                continue

            mutated_mol = mutated_res[1]
            if max_mw or max_rtb or max_logp or max_tpsa:  # and all([i in physchem_range_dict.keys() for i in ['max_mw_plus_range', 'max_rtb_plus_range', 'max_logp_plus_range', 'max_tpsa_plus_range']]):
                mol_mw, mol_rtb, mol_logp, mol_tpsa = database.calc_properties_for_filter(mutated_mol)
                if ((mol_mw and mol_mw > max_mw) or (mol_rtb and mol_rtb > max_rtb)
                        or (mol_logp and mol_logp > max_logp) or (mol_tpsa and mol_tpsa > max_tpsa)):
                    continue

            logging.debug(f'yield first mutated candidate for {parent_smi} in {round(time.time()-s,3)} s')
            yield mutated_res[0], mutated_mol

    # FIX M3: the second identical CReM query was removed. See FIXES.md
    kwargs['replace_cycles'] = True
    items_cycle_true = get_replacements(mol_to_mutate_withHs_neutralized,
                             protected_ids_1=protected_ids_after_neutralization,
                             # max_size=max_size,
                             db_name=fragment_db,
                             symmetry_fixes=False,
                             sample_func=sample_func,
                             # TODO check if mutation need limitation
                             # mw=(1, mw), rtb=(0, rtb), logp=(-100, logp), tpsa=(0, tpsa),
                             return_frag_smi_only=False,
                             **kwargs)
    s = time.time()
    items_cycle_true = timed(list, 'transform cycles items to list')(items_cycle_true)
    seen = set(replacements_seen)  # FIX M3: reuse the recorded items. See FIXES.md
    items_cycle_true_unique = []
    for replacement in items_cycle_true:
        if replacement not in seen:
            items_cycle_true_unique.append(replacement)
            seen.add(replacement)
    logging.debug(f'remove dupl items: {len(items_cycle_true_unique)} in {round(time.time() - s, 3)}s')

    rng.shuffle(items_cycle_true_unique)
    mol_gen1 = get_mols_from_replacements(mol1=mol_to_mutate_withHs_neutralized,
                                                  radius=kwargs['radius'],
                                                  replacements=items_cycle_true_unique,
                                                  return_mol=True)
    s1 = time.time()
    for mutated_res in mol_gen1:
        if mutated_res:
            # FIX F2: None-safe membership test. See FIXES.md
            if smi_uniq_set and mutated_res[0] in smi_uniq_set:
                duplicate_smi_list.append((mutated_res[0], mutated_res[1]))
                continue

            mutated_mol = mutated_res[1]
            if max_mw or max_rtb or max_logp or max_tpsa:  # and all([i in physchem_range_dict.keys() for i in ['max_mw_plus_range', 'max_rtb_plus_range', 'max_logp_plus_range', 'max_tpsa_plus_range']]):
                mol_mw, mol_rtb, mol_logp, mol_tpsa = database.calc_properties_for_filter(mutated_mol)
                if ((mol_mw and mol_mw > max_mw) or (mol_rtb and mol_rtb > max_rtb)
                        or (mol_logp and mol_logp > max_logp) or (mol_tpsa and mol_tpsa > max_tpsa)):
                    continue
            logging.debug(f'yield first cycle=True mutated candidate for {parent_smi} in {round(time.time() - s1, 3)} s')
            yield mutated_res[0], mutated_mol

    # return duplicated mols if nothing else were found
    for (mutated_smi, mutated_mol) in duplicate_smi_list:
        logging.debug(f'yield first duplicate mutated candidate for {parent_smi} in {round(time.time() - s, 3)} s')
        yield mutated_smi, mutated_mol

    return None

    # res = list(mutate_mol(mol_to_mutate_withHs_neutralized,
    #                            protected_ids=protected_ids_after_neutralization,
    #                            return_mol=True,
    #                            max_replacements=batch_size * return_n_mol,
    #                            # max_size=max_size,
    #                            ncores=ncores,
    #                            db_name=fragment_db,
    #                            symmetry_fixes=False,
    #                            sample_func=sample_func,
    #                            # TODO check if mutation need limitation
    #                            # mw=(1, mw), rtb=(0, rtb), logp=(-100, logp), tpsa=(0, tpsa),
    #                            **kwargs
    #                            ))

    # logging.debug(f'finish mol: {Chem.MolToSmiles(mol_to_mutate_withHs_neutralized)}')
    # logging.debug(f'{mol_to_mutate_withHs_neutralized} '
    #               f'{Chem.MolToSmiles(mol_to_mutate_withHs_neutralized)} '
    #               f'{mol_to_mutate_withHs.GetProp("_Name")} '
    #               f'{mol_to_mutate_withHs.GetProp("__smi")} '
    #               f'protected_user_ids: {protected_user_ids} '
    #               f'protected_ids map: '
    #               f'{mol_to_mutate_withHs.HasProp("_mol_atom_contrib") if mol_to_mutate_withHs.HasProp("_mol_atom_contrib") else None} '
    #               f'protected_ids: {protected_ids} '
    #               f'protected_ids ele: {protected_ids_ele} '
    #               f'protected_ids_after_neutralization: {protected_ids_after_neutralization} '
    #               f'protected_ids_after_neutralization ele: {protected_ids_after_neutralization_ele} ')

    # logging.debug(f'Mutate mol_to_mutate_withHs. Return mols after mutations (before filters): {len(res)}')
    # mutated_res_dict = {mol_to_mutate_withHs: []}
    # rng.shuffle(res)
    # for mutated_res in res:
    #     if mutated_res:
    #         mutated_mol = mutated_res[1]
    #         if max_mw or max_rtb or max_logp or max_tpsa:  # and all([i in physchem_range_dict.keys() for i in ['max_mw_plus_range', 'max_rtb_plus_range', 'max_logp_plus_range', 'max_tpsa_plus_range']]):
    #             mol_mw, mol_rtb, mol_logp, mol_tpsa = database.calc_properties_for_filter(mutated_mol)
    #             if ((mol_mw and mol_mw > max_mw) or (mol_rtb and mol_rtb > max_rtb)
    #                     or (mol_logp and mol_logp > max_logp) or (mol_tpsa and mol_tpsa > max_tpsa)):
    #                 continue
    #         yield mutated_mol

            # mutated_res_dict[mol_to_mutate_withHs].append(mutated_mol)

    # yield None, len(res)

    # logging.debug(f'{mol_to_mutate_withHs_neutralized} '
    #               f'{Chem.MolToSmiles(mol_to_mutate_withHs_neutralized)} '
    #               f'{mol_to_mutate_withHs.GetProp("_Name")} '
    #               f'{mol_to_mutate_withHs.GetProp("__smi")} '
    #               f'Mutate mol_to_mutate_withHs. max_replacements: {batch_size * return_n_mol} '
    #               f'Return n_mol: {return_n_mol} '
    #               # f'max_size: {max_size} '
    #               # f'max_inc: {max_inc} '
    #               # f'min_inc: {min_inc} '
    #               f'kwargs: {kwargs} '
    #               f'protected_user_ids: {protected_user_ids} '
    #               # f'protected_ids map: '
    #               # f'{mol_to_mutate_withHs.HasProp("_mol_atom_contrib") if mol_to_mutate_withHs.HasProp("_mol_atom_contrib") else None} '
    #               f'protected_ids: {protected_ids} '
    #               f'protected_ids ele: {protected_ids_ele} '
    #               f'protected_ids_after_neutralization: {protected_ids_after_neutralization} '
    #               f'protected_ids_after_neutralization ele: {protected_ids_after_neutralization_ele} '
    #               #  f'sample_func: {sample_func}'
    #               f'Return mols after mutations: {len(res)} '
    #               f'Return mols after mutations (after filters): '
    #               f'{len(mutated_res_dict[mol_to_mutate_withHs])} '
    #               f'lifetime :{mol_to_mutate_withHs.GetProp("__lifetime")}')

    # logging.debug('start assign_protected_ids, tautomer, isotope')

    # if protected_user_ids:
    #     mutated_res_dict = user_protected_atoms.assign_protected_ids(mutated_res_dict)
    #     mutated_res_dict = user_protected_atoms.set_isotope_to_parent_protected_atoms(mutated_res_dict)
    # if tautomerization:
    #     mutated_res_dict = molecules.get_major_tautomer(mutated_res_dict)
    # if protected_user_ids:
    #     mutated_res_dict = user_protected_atoms.assign_protected_ids_from_isotope(mutated_res_dict)
    # # logging.debug('end assign_protected_ids, tautomer, isotope')
    #
    # n_res = len(res)
    # return mutated_res_dict[mol_to_mutate_withHs], n_res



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


def __get_optim_max_inc(mol, max_mw, max_inc=2):
    diff = max_mw - mol.GetDoubleProp('__mw')
    return max(min(floor(diff / 14), max_inc),
               0)  # will get an integer in the range from 0 to some number which is not larger than input max_inc


def __get_optim_min_inc(mol):
    diff = mol.GetDoubleProp('__mw') - 300
    return min(round(-1 * floor(diff / 14)), -2)
