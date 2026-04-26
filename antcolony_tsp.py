import argparse
import numpy as np


def load_tsp_data(file_path: str) -> np.ndarray | None:
    try:
        return np.loadtxt(file_path)
    except Exception as e:
        print(f"Error loading TSP data: {e}")
        return None


def initialize_pheromone(size: int, initial: float = 100.0) -> np.ndarray:
    return np.full((size, size), initial, dtype=float)


def build_ant(tsp_data: np.ndarray, pheromone: np.ndarray, alpha: float, beta: float) -> list[int]:
    n = len(tsp_data)
    visited = np.zeros(n, dtype=bool)
    start = np.random.randint(n)
    path = [start]
    visited[start] = True

    for _ in range(n - 1):
        current = path[-1]
        available = np.where(~visited)[0]
        distances = tsp_data[current, available]
        pheromones = pheromone[current, available]
        with np.errstate(divide="ignore", invalid="ignore"):
            desirability = (pheromones ** alpha) * ((1.0 / distances) ** beta)
        desirability = np.where(np.isfinite(desirability), desirability, 0.0)
        total = desirability.sum()
        probs = desirability / total if total > 0 else np.ones(len(available)) / len(available)
        next_city = np.random.choice(available, p=probs)
        path.append(next_city)
        visited[next_city] = True

    return path


def path_cost(path: list[int], tsp_data: np.ndarray) -> float:
    idx = np.array(path)
    return tsp_data[idx, np.roll(idx, -1)].sum()


def update_pheromone(pheromone: np.ndarray, ants: list, qualities: np.ndarray, evaporation: float) -> np.ndarray:
    pheromone *= (1 - evaporation)
    for ant, q in zip(ants, qualities):
        idx = np.array(ant)
        pheromone[idx, np.roll(idx, -1)] += q
        pheromone[np.roll(idx, -1), idx] += q  # symmetric
    return pheromone


def ant_colony_tsp(
    file_path: str,
    colony_size: int = 50,
    iterations: int = 100,
    elitism_size: int = 10,
    alpha: float = 0.7,
    beta: float = 0.3,
    evaporation: float = 0.05,
    initial_pheromone: float = 100.0,
) -> tuple[list[int] | None, float]:
    tsp_data = load_tsp_data(file_path)
    if tsp_data is None:
        return None, float("inf")

    n = len(tsp_data)
    pheromone = initialize_pheromone(n, initial_pheromone)
    best_path, best_cost = None, float("inf")

    for it in range(1, iterations + 1):
        ants = [build_ant(tsp_data, pheromone, alpha, beta) for _ in range(colony_size)]
        costs = np.array([path_cost(a, tsp_data) for a in ants])
        qualities = 1.0 / costs

        elite_idx = np.argsort(-qualities)[:elitism_size]
        pheromone = update_pheromone(pheromone, [ants[i] for i in elite_idx], qualities[elite_idx], evaporation)

        iter_best_cost = costs[elite_idx[0]]
        if iter_best_cost < best_cost:
            best_cost = iter_best_cost
            best_path = ants[elite_idx[0]]

        print(f"Iteration {it:4d}/{iterations} | Best so far: {best_cost:.2f} | Iter best: {iter_best_cost:.2f}")

    return best_path, best_cost


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ant Colony Optimization for TSP")
    parser.add_argument("file", help="Path to TSP distance matrix file")
    parser.add_argument("--colony", type=int, default=50, help="Colony size (default: 50)")
    parser.add_argument("--iterations", type=int, default=100, help="Number of iterations (default: 100)")
    parser.add_argument("--elitism", type=int, default=10, help="Elite ants kept per iteration (default: 10)")
    parser.add_argument("--alpha", type=float, default=0.7, help="Pheromone weight (default: 0.7)")
    parser.add_argument("--beta", type=float, default=0.3, help="Heuristic weight (default: 0.3)")
    parser.add_argument("--evaporation", type=float, default=0.05, help="Evaporation rate (default: 0.05)")
    args = parser.parse_args()

    path, cost = ant_colony_tsp(
        args.file,
        colony_size=args.colony,
        iterations=args.iterations,
        elitism_size=args.elitism,
        alpha=args.alpha,
        beta=args.beta,
        evaporation=args.evaporation,
    )
    if path:
        print(f"\nBest path cost: {cost:.4f}")
        print(f"Best path: {path}")
