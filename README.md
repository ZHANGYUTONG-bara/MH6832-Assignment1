# MH6832 Assignment 1 — Portfolio optimization in a binomial market

Author: ZHANG YUTONG (G2603503L)

## Setup and reproduce

Use Python 3.12 or later (reference run: Python 3.14, macOS).
From this directory on macOS/Linux:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python task1.py
python task2.py
python task3.py
```

On Windows PowerShell, use:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe task1.py
.\.venv\Scripts\python.exe task2.py
.\.venv\Scripts\python.exe task3.py
```

Run Task 2 before Task 3: Task 3 reads `results/task2.json` for its numerical benchmark. All paths are relative to the scripts, so output always goes into `results/`. The reference run uses 100,000 episodes for each of three training runs and 10,000 fresh episodes for each of two exit tests. Expect several minutes depending on your computer. No data download is required. The JSON files contain full-precision results and recorded seeds; the figures are exported as both PDF and PNG.

- `task1.py`: synchronous value iteration from zero, stopping when the maximum sweep change is at most 1e-10; produces Figure 1 (`results/value_iteration.pdf`) and `task1.json`.
- `task2.py`: policy iteration from portfolio A at every state, with linear-system policy evaluation and incumbent-preserving ties (1e-12); produces Figure 2 (`results/policy_iteration.pdf`) and `task2.json`, including the policy rounds needed for Table 1; also exports `results/table1.csv`.
- `task3.py`: first-visit Monte Carlo control with exploring starts and fixed epsilon 0.05 and 0.20; produces Figure 3 (`results/exploration_sensitivity.pdf`) and `task3.json`, including fresh-episode outcomes for Table 2; also exports `results/table2.csv` and `results/learning_curves.csv`. Training samples ten independent Bernoulli stock returns per trade. Exact enumeration is used only to evaluate frozen policies and obtain the benchmark, never to update MC action values.
- `model.py`: shared market, feasible portfolio menu, floor projection, exact transition/reward kernels and simulation. Every script requires this file.

## Market and conventions

There are ten independent stocks, with initial price 1, weekly up/down returns +0.30/-0.20 and distinct up probabilities `0.45 + 0.03*i` for i=0,...,9. The wealth grid is 20,21,...,59; initial wealth 40; lower/upper thresholds 20/60; CARA alpha 0.04; discount 0.95. Portfolios (dollar amounts) are A=(10,0,...,0), B=(2,...,2), C=(4,...,4), D=(0,...,0,50). Only portfolios whose cost does not exceed current wealth are feasible. Cash earns zero. Reward uses pre-projection wealth, including the exit trade. Continuation wealth is rounded down to the grid with no residual. Terminal values are zero. Numerical comparisons snap boundaries within 1e-10 dollars to remove binary floating-point round-off; all chosen gains are whole dollars, so this only removes floating-point error at exact grid boundaries; it does not alter any mathematical transition.

The model enumerates 1,024 joint return outcomes for Tasks 1–2. Exploring starts is uniform over all feasible state-action pairs. Initial greedy policies choose A everywhere and all MC action estimates and counts start at zero. MC exact ties select the lowest feasible action index. Each episode runs to exit without truncation. Discounted returns are computed backwards and only the first occurrence of each state-action pair updates its sample mean. Policy improvement occurs after the complete episode and changes visited states only. Fixed-epsilon evaluation and exit tests retain exploration.

Training seeds: 683201 (ES), 683202 (epsilon=0.05), 683203 (epsilon=0.20). Fresh test seeds: 683211 (ES) and 683212 (epsilon=0.05). Checkpoints: 100, 1,000, 5,000, 20,000 and 100,000 episodes. Results are deterministic for a fixed NumPy version; very small floating-point differences can occur across platforms.

## Submission

The repository contains six files: `README.md`, `model.py`, `task1.py`, `task2.py`, `task3.py` and `requirements.txt`. The `results/` directory is created automatically when the tasks run; no precomputed results are required. Paste the repository URL into the NTULearn submission text box and make sure the instructor can open it. Attach the two-page PDF report separately on NTULearn.
