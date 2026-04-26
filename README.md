# Metaheuristics for TSP

Python implementations of classic metaheuristic optimization algorithms applied to the Travelling Salesman Problem (TSP).

## Algorithms

| Algorithm | File | Notes |
|-----------|------|-------|
| Ant Colony Optimization | `antcolony_tsp.py` | Elitist ACO with numpy vectorization |
| Genetic Algorithm | `genetic_algorithm.ipynb` | Selection, crossover, mutation |
| Tabu Search | `tabu_search.ipynb` | Short-term memory, aspiration criterion |
| Local Search (Steepest Descent) | `local_search.ipynb` | 2-opt neighbourhood |
| ACO extended | `ant_colony.ipynb` | Parameter tuning experiments |

## Run ACO from CLI

```bash
python antcolony_tsp.py gr17.tsp --colony 50 --iterations 200 --alpha 0.7 --beta 0.3
```

**Arguments**

| Flag | Default | Description |
|------|---------|-------------|
| `--colony` | 50 | Number of ants per iteration |
| `--iterations` | 100 | Total iterations |
| `--elitism` | 10 | Elite ants used for pheromone update |
| `--alpha` | 0.7 | Pheromone influence weight |
| `--beta` | 0.3 | Distance heuristic weight |
| `--evaporation` | 0.05 | Pheromone evaporation rate |

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white)
