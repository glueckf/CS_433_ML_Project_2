# How we work in this repo

Same setup as Project 1: `make setup`, branch per change, pull request with one
review, squash merge, `make check` before pushing. This file only covers what
is specific to this project.

## Setup

You need Python 3.13 and the GitHub CLI (`brew install gh`, then
`gh auth login` once).

```bash
make setup && source .venv/bin/activate
make data
```

`make setup` also installs our `mlproject` package in editable mode, so
`import mlproject` works from notebooks, scripts and tests. In VS Code or
Jupyter, select the `.venv` interpreter as the notebook kernel.

## Data

The data is not in git. `make data` downloads it from the
[`data-v1` release](https://github.com/glueckf/CS_433_ML_Project_2/releases/tag/data-v1)
into `data/` and checks it against `data/MANIFEST.sha256`. Without `gh`, you
can download the files from that page by hand and run `make check-data`.

We assume `data/` contains exactly these five files:

| File                                     | Config name               | Contents                                                 |
| ---------------------------------------- | ------------------------- | -------------------------------------------------------- |
| `multibudget_core_3actions.csv`          | `CORE_ACTIONS_CSV`        | Primary table: 3 actions × 1,099 model-question contexts |
| `multibudget_optional_6actions.csv`      | `OPTIONAL_ACTIONS_CSV`    | Optional six-action table, incomplete action coverage    |
| `data_dictionary.csv`                    | `DATA_DICTIONARY_CSV`     | Column descriptions                                      |
| `submission_template.csv`                | `SUBMISSION_TEMPLATE_CSV` | Eligible test actions to predict                         |
| `multibudget_routing.xlsx`               | `ROUTING_XLSX`            | The four tables above as spreadsheet sheets              |

**All paths live in `mlproject/config.py`.** Import them from there instead of
writing paths by hand, so the same code works from any folder:

```python
from mlproject.config import CORE_ACTIONS_CSV

df = pd.read_csv(CORE_ACTIONS_CSV)
```

**The raw files are read-only.** Anything derived from them (cleaned tables,
feature matrices, results, figures) is produced by a script in the repo, never
by hand, and is not committed. Add its output path to `mlproject/config.py`.

## Notebooks

Notebooks live in `exploratory/` and are for exploring.

- **Outputs are never committed.** The `nbstripout` git hook removes them on
  commit, so your plots disappear from the file; re-run to get them back.
- **One notebook per person or per question** (for example
  `exploratory/finn_cost_analysis.ipynb`). Notebooks merge badly.
- **When a function is worth keeping, move it into `mlproject/`**, with a
  docstring, and import it back. As soon as a teammate needs it or a result in
  the report depends on it, it belongs in the package.

## Where code goes

- **`mlproject/`**: everything reusable: loading, splitting, baselines,
  policies, metrics, plotting.
- **`exploratory/`**: notebooks. Not imported by anything.
- **Scripts at the repository root** (later): whatever produces derived data,
  the submission and the report figures.
- **`tests/`**: anything worth not breaking twice.

New libraries go into `requirements.txt` with an exact version, in a pull
request of their own, so everyone's environment stays identical.
