# CS-433 Machine Learning — Project 2: Multi-budget compute routing

Can a learned policy choose among several agentic compute budgets (answer
directly, or route to an Orchestrator with delegation budget `D=2` or `D=3`)
and improve the held-out forecasting quality-cost frontier compared with any
fixed budget or a binary router?

The full project description is in [proposal.md](proposal.md) (PDF:
[group_3_multibudget_router_proposal.pdf](group_3_multibudget_router_proposal.pdf)).
Where the data comes from is documented in
[DATA_PROVENANCE.md](DATA_PROVENANCE.md).
The four policy-learning formulations and their objectives are summarized in
[POLICY_METHODS.md](POLICY_METHODS.md).

## Getting started

You need Python 3.13 and the GitHub CLI (`brew install gh && gh auth login`).

```bash
git clone https://github.com/glueckf/CS_433_ML_Project_2.git
cd CS_433_ML_Project_2
make setup && source .venv/bin/activate
make data         # download the dataset into data/ and verify it
make check        # lint + tests, the same checks CI runs
```

Then read [WORKFLOW.md](WORKFLOW.md) before your first pull request.
To pick a task, see [issues_guide/](issues_guide/README.md): every task is an
issue on the [project board](https://github.com/users/glueckf/projects/1/views/2).

## Data

The dataset is not in git. `make data` downloads the five files from the
[`data-v1` release](https://github.com/glueckf/CS_433_ML_Project_2/releases/tag/data-v1)
of this repository into `data/` and verifies them against
`data/MANIFEST.sha256`. [WORKFLOW.md](WORKFLOW.md#data) lists the files.
Test-split outcomes are blank.

All paths are defined in `mlproject/config.py`. Import them from there rather
than writing relative paths, so the same code works from notebooks, scripts,
and tests:

```python
from mlproject.config import CORE_ACTIONS_CSV

df = pd.read_csv(CORE_ACTIONS_CSV)
```

## Repository layout

| Path                | Contents                                                      |
| ------------------- | ------------------------------------------------------------- |
| `mlproject/`        | Shared, tested code. `config.py` holds paths and the seed     |
| `exploratory/`      | Notebooks for exploration (committed without outputs)         |
| `tests/`            | Unit tests and repository checks                              |
| `data/`             | The downloaded dataset (gitignored) and its checksum manifest |

## Team

Finn Glück · Ruimin Zhang · Matthieu Willy Schmid

Supervisor: Atin

## Use of AI tools

We used Claude Code to set up the repository tooling (CI, linting, Makefile,
contributor workflow).
