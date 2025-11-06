import math
import random
from types import SimpleNamespace
from typing import List, Tuple, Dict, Any

from evrp.data import Problem
from evrp.solution import generate_initial_solution, quick_repair
from evrp.costs import full_cost
from . import heuristics
from .elite import update_elite_archive, cluster_elite_archive
from .operators import apply_ul_operator
from .q_learning import get_best_action, update as q_update, decay_epsilon

ACTIONS = ["H1", "H2", "H3", "H4"]


def _safe_cost(sol, problem: Problem) -> float:
    """Compute solution cost robustly (inf on NaN/None)."""
    c = full_cost(sol, problem)
    if c is None or isinstance(c, float) and math.isnan(c):
        return float("inf")
    return c


def initialize_algorithm(problem: Problem, pop_size: int, eps_start: float, rng):
    """
    Initialize population, elite archive, centroids, and Q-learning structures.
    Used for cost-minimization Q-learning hyper-heuristic.
    """
    # --- 1) Initial population generation ---
    P = []
    for _ in range(pop_size):
        sol = generate_initial_solution(problem)
        sol = quick_repair(sol, problem)
        P.append(sol)

    # --- 2) Elite & centroids ---
    elite = []       # stores tuples (cost, sol, emb)
    centroids = []

    # --- 3) Global best placeholders ---
    best_cost = float("inf")
    best_sol = None

    # --- 4) Q-learning setup ---
    Q = {}
    state = (0, "start")
    eps = eps_start

    # Initialize Q-values optimistically high (since we minimize cost)
    for a in ACTIONS:
        Q[(state, a)] = 1e6  # large initial cost; encourages exploration

    return P, elite, centroids, best_cost, best_sol, Q, state, eps

def main_optimization(problem: Problem, cfg: SimpleNamespace, rng: random.Random):
    """
    Q-learning–driven hyper-heuristic EA for (E)VRP.
    Uses non-perturbing heuristics (H1–H4) and centralized perturbation.
    """
    (
        P,
        elite,
        centroids,
        best_c,
        best_s,
        Q,
        state,
        eps,
    ) = initialize_algorithm(problem, cfg.pop_size, cfg.eps_start, rng)

    for gen in range(cfg.max_gens):

        # ---- 1) Fitness evaluation ----
        costs_P = [full_cost(s, problem) for s in P]
        fitness = [1.0 / (1.0 + c) if math.isfinite(c) else 0.0 for c in costs_P]

        # ---- 2) Mating pool (tournament selection) ----
        M = []
        tsize = max(1, min(getattr(cfg, "tournament_size", 2), len(P)))
        for _ in range(len(P)):
            idxs = rng.sample(range(len(P)), tsize)
            winner_idx = max(idxs, key=lambda i: fitness[i])
            M.append(P[winner_idx])

        # ---- 3) Lower-level Hyperheuristic (Q-learning agent) ----
        # Choose heuristic (ε-greedy)
        action = rng.choice(ACTIONS) if rng.random() < eps else get_best_action(Q, state, ACTIONS)

        # ---- 4) Apply chosen heuristic + centralized UL perturbation ----
        P_new = []
        for parent in M:
            # --- Apply LL heuristic (no perturbation inside) ---
            if action == "H1":
                child = heuristics.heuristic_h1_full_hierarchical(parent, elite, centroids, problem, rng)
            elif action == "H2":
                child = heuristics.heuristic_h2_selective_ll(parent, elite, problem, rng)
            elif action == "H3":
                child = heuristics.heuristic_h3_relaxed_ll(parent, problem, rng)
            elif action == "H4":
                child = heuristics.heuristic_h4_similarity_based(parent, centroids, elite, problem, rng)
            else:
                child = parent  # fallback

            # --- Centralized perturbation (Upper-Level Variation) ---
            child = apply_ul_operator(child, problem, rng)
            child = quick_repair(child, problem)
            P_new.append(child)

        # ---- 5) Evaluate offspring ----
        costs_new = [full_cost(c, problem) for c in P_new]

        # ---- 6) Select best offspring ----
        best_idx = min(range(len(P_new)), key=lambda i: costs_new[i])
        best_off = P_new[best_idx]
        best_off_cost = costs_new[best_idx]

        improved = best_off_cost < best_c
        if improved:
            best_c, best_s = best_off_cost, best_off
            update_elite_archive(elite, best_off, best_off_cost)
            centroids = cluster_elite_archive(elite)

        # ---- 7) Q-learning update ----
        # Reward based on normalized improvement
        if not math.isfinite(best_off_cost) or best_off_cost <= 0:
            norm_cost = 1.0
        elif not math.isfinite(best_c) or best_c <= 0:
            norm_cost = best_off_cost
        else:
            norm_cost = min(best_off_cost / (1.0 + best_c), 1e6)

        next_state = (1 if improved else 0, action)
        q_update(Q, state, action, norm_cost, next_state, cfg.alpha, cfg.gamma, ACTIONS)

        # ---- 8) Survivor selection (μ+λ) ----
        combined = P + P_new
        combined_costs = costs_P + costs_new
        order = sorted(range(len(combined)), key=lambda i: combined_costs[i])
        P = [combined[i] for i in order[: cfg.pop_size]]

        # ---- 9) Epsilon decay & state update ----
        eps = max(cfg.eps_min, decay_epsilon(eps, cfg.eps_min, cfg.decay))
        state = next_state

        # ---- 10) Logging ----
        bc = f"{best_c:.2f}" if math.isfinite(best_c) else "inf"
        print(f"[gen {gen}] best={bc} eps={eps:.3f} act={action}")

    return best_s, best_c


