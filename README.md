# CS-433 Machine Learning, Project 2: Multi-budget compute routing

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

These steps take you from a fresh copy to a run of our code. They work from
an unpacked zip as well as from a git clone, and don't need the GitHub CLI.

### Install

You need Python 3.13 and `make`. Check with `python3.13 --version`. If you
don't have it, install it from [python.org](https://www.python.org/downloads/)
or with [uv](https://docs.astral.sh/uv/): `uv python install 3.13`.

Then, from the repository folder:

```bash
make setup
source .venv/bin/activate
```

`make setup` creates a virtual environment in `.venv/` and installs the
pinned versions from `requirements.txt` and `requirements-dev.txt` with pip.
It uses the `python3.13` on your PATH. If yours is somewhere else, pass it
with `PY=`, for example `make setup PY="$(uv python find 3.13)"`.

### Data

The dataset is not in the repository. It is five files in the
[`data-v1` release](https://github.com/glueckf/CS_433_ML_Project_2/releases/tag/data-v1).
Download them into `data/` and check them:

```bash
cd data
for f in multibudget_core_3actions.csv multibudget_optional_6actions.csv \
         data_dictionary.csv submission_template.csv multibudget_routing.xlsx; do
  curl -fLO "https://github.com/glueckf/CS_433_ML_Project_2/releases/download/data-v1/$f"
done
cd ..
make check-data   # prints OK for each of the five files
```

You can also download the files by hand from the release page.
`make check-data` compares them with the checksums in `data/MANIFEST.sha256`.
If it fails, a file is missing or not the version we used.

| File                                | Contents                                                 |
| ----------------------------------- | -------------------------------------------------------- |
| `multibudget_core_3actions.csv`     | Primary table: 3 actions × 1,099 model-question contexts |
| `multibudget_optional_6actions.csv` | Optional six-action table, incomplete action coverage    |
| `data_dictionary.csv`               | Column descriptions                                      |
| `submission_template.csv`           | Eligible test actions to predict                         |
| `multibudget_routing.xlsx`          | The four tables above as spreadsheet sheets              |

Test-split outcomes are blank.

## Reproduce our results

Every number and figure in the report comes from a script in `scripts/`.
Once the data is in `data/`, three commands run them in the right order:

```bash
make reproduce          # about 2 minutes
make reproduce-all      # about 1 hour
make check-neural-net   # about 2 hours
```

`make reproduce` is the fast core. It checks the data, freezes our final
strategy, writes the test submission, and redoes the baselines and the data
figures. `make reproduce-all` runs the core first, then the four methods and
every extra study but one. The neural net check alone takes about 2 hours,
so it has its own target, `make check-neural-net`. Run it only if you need
its two tables.

Our final strategy is the simple rule. It answers directly, and escalates to
D3 when the direct answer is far from the market price. The scripts write:

- the frozen rule to `models/final_rule.json`, which is committed,
- the filled test template to `submissions/test_submission.csv`,
- tables to `results/` and figures to `reports/figures/`.

A rerun should only change the commit hash in `models/final_rule.json`. If
the threshold changes too, the data or the code has changed. Without git, for
example from a zip, the commit hash is `null`.

Random forest results differ slightly between Apple silicon (arm64) and
Intel or AMD machines (x86), with the same code and seed. The report's
numbers and figures come from an x86 machine. On a Mac, expect the random
forest rows and the figures that show them to move a little. Method B even
picks a different cost penalty there (λ = 0.25 instead of 0), so a rerun on
a Mac adds a figure `method_b_fit_vs_cv_lambda_0.25`.

The timings above are from an Apple M1 Pro. We used Python 3.13 and the
versions pinned in `requirements.txt`: NumPy 2.5.5 [1], pandas 3.1.1 [2],
scikit-learn 1.9.1 [3] and Matplotlib 3.11.2 [4].

1. C. R. Harris et al., "Array programming with NumPy", *Nature* 585, 2020.
2. W. McKinney, "Data structures for statistical computing in Python",
   *Proc. 9th Python in Science Conf.*, 2010.
3. F. Pedregosa et al., "Scikit-learn: Machine learning in Python", *JMLR*
   12, 2011.
4. J. D. Hunter, "Matplotlib: A 2D graphics environment", *Computing in
   Science & Engineering* 9(3), 2007.

### Which script makes what

To redo a single table or figure, run its script on its own, for example
`python -m scripts.run_method_c`. The scripts below are in the order the
`make` targets run them. The first six are `make reproduce`, the last one is
`make check-neural-net`, and the rest are `make reproduce-all`.

Tables go to `results/` as csv and figures to `reports/figures/` as pdf and
png, unless a full path is given. `make_best_option_figures` reads method A's
and C's tables, so run those two first. `run_method_a_cautious` reuses
method A's table if it is there, which makes it quicker. Without it, the
script writes its own `method_a_cautious_cv`.

| Script                     | Tables                                                                    | Figures                                                                            | Time         |
| -------------------------- | ------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- | ------------ |
| `freeze_final_strategy`    | `models/final_rule.json`                                                  |                                                                                    | 20 s         |
| `make_submission`          | `submissions/test_submission.csv`                                         |                                                                                    | 1 s          |
| `make_data_figures`        |                                                                           | `data_cost_quality_by_model`, `data_brier_by_date`, `data_market_and_disagreement` | 5 s          |
| `run_baselines`            | `baselines`                                                               |                                                                                    | 20 s         |
| `make_frontier_figure`     |                                                                           | `frontier_baselines`                                                               | 10 s         |
| `run_group_check`          | `group_check`                                                             |                                                                                    | 15 s         |
| `run_method_a`             | `method_a_cv`, `method_a_validation`                                      | `frontier_method_a`, `method_a_fit_check`                                          | 8 min        |
| `run_method_b`             | `method_b_cv`, `method_b_validation_frontier`, `method_b_bootstrap`       | `frontier_method_b`, `method_b_fit_vs_cv_lambda_*`                                 | 15 min       |
| `run_method_c`             | `method_c_cv`, `method_c_validation`, `method_c_cycles`                   | `frontier_method_c`, `method_c_fit_check`                                          | 3 min        |
| `run_method_d`             | `method_d_cv`, `method_d_validation`, `method_d_seeds`, `method_d_labels` | `frontier_method_d`, `method_d_fit_check`                                          | 7 min        |
| `make_best_option_figures` | `best_option_gain`, `best_option_picks`                                   | `best_option_gain`, `best_option_picks`                                            | 30 s         |
| `run_no_market`            | `no_market`                                                               | `no_market`                                                                        | 40 s         |
| `run_per_llm`              | `per_llm`                                                                 | `per_llm_frontier`                                                                 | 15 min       |
| `run_method_a_cautious`    | `method_a_cautious_validation`                                            | `frontier_method_a_cautious`                                                       | 8 to 12 min  |
| `run_learning_curve`       | `learning_curve`                                                          | `learning_curve`                                                                   | 10 to 20 min |
| `run_six_actions`          | `six_action_coverage`, `six_actions`                                      |                                                                                    | 35 s         |
| `check_neural_net`         | `neural_net_sizes`, `neural_net_seeds`                                    |                                                                                    | 2 h          |

The times are rough, from an Apple M1 Pro.

## Repository layout

| Path                | Contents                                                      |
| ------------------- | ------------------------------------------------------------- |
| `mlproject/`        | Shared, tested code. `config.py` holds paths and the seed     |
| `scripts/`          | One script per method or study, run by the `make` targets     |
| `models/`           | The frozen final strategy                                     |
| `reports/figures/`  | The report's figures                                          |
| `results/`          | Tables the scripts write (gitignored)                         |
| `submissions/`      | The filled test template (gitignored)                         |
| `exploratory/`      | Notebooks for exploration (committed without outputs)         |
| `tests/`            | Unit tests and repository checks                              |
| `data/`             | The downloaded dataset (gitignored) and its checksum manifest |

## Team

Finn Glück · Ruimin Zhang · Matthieu Willy Schmid

Supervisor: Atin

## Use of AI tools

We used the following AI tools in this project. We take full responsibility for
all code, results and claims in this report.

**Claude Code (Anthropic).** We used Claude Code mainly for engineering tasks
around the project. It set up the repository tooling, which consists of
continuous integration, linting, the Makefile and the contributor workflow. It
also drafted parts of the code. Every change went through a pull request, and a
team member reviewed and revised it before it was merged. During pull request
reviews, we used Claude Code to run our scripts, rerun experiments and check
that the numbers agreed across runs and with the report. For these checks, it
ran and compared the outputs of scripts in the repository, and we read the
outputs ourselves. We wrote the report ourselves and used Claude Code to help us
revise the wording of some passages and to summarise results.

**ChatGPT (OpenAI, GPT-6).** We used ChatGPT as a sparring partner to clarify
technical concepts, discuss methodological choices and understand
implementation details. We also used it to help with debugging. We reviewed all
suggestions critically and tested every code change before we added it to the
project.

## For contributors

This part is for the team. Clone the repository instead of using a zip, and
install the [GitHub CLI](https://cli.github.com/) (`brew install gh && gh auth login`):

```bash
git clone https://github.com/glueckf/CS_433_ML_Project_2.git
cd CS_433_ML_Project_2
make setup && source .venv/bin/activate
make data         # download the dataset into data/ and verify it
make check        # lint + tests, the same checks CI runs
```

In a clone, `make setup` also installs the pre-commit git hooks. They lint
your code and strip notebook outputs on every commit. `make data` does the
download and the checksum check from above in one step.

Then read [WORKFLOW.md](WORKFLOW.md) before your first pull request.
To pick a task, see [issues_guide/](issues_guide/README.md): every task is an
issue on the [project board](https://github.com/users/glueckf/projects/1/views/2).

All paths are defined in `mlproject/config.py`. Import them from there rather
than writing relative paths, so the same code works from notebooks, scripts,
and tests:

```python
from mlproject.config import CORE_ACTIONS_CSV

df = pd.read_csv(CORE_ACTIONS_CSV)
```
