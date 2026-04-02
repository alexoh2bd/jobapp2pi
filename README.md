# application-to-pi

## Training (`src/embody.py`)

Use this repository’s virtual environment so all dependencies from `pyproject.toml` (including `accelerate`, `transformers`, `peft`) are installed.

From the repo root:

```bash
uv sync
```

Run single-process training:

```bash
.venv/bin/python src/embody.py --help
```

Multi-GPU (matches `embody_ft.sh`):

```bash
.venv/bin/torchrun --standalone --nproc_per_node=4 src/embody.py ...
```

SLURM jobs should **activate this repo’s `.venv`**, not another project’s environment. Submit **from the repository root** so Slurm’s `SLURM_SUBMIT_DIR` points at this tree (Slurm runs the script from a copy under `/var/lib/slurm/`, so the job must not rely on the script file’s path alone):

```bash
cd /path/to/application_to_pi
uv sync
sbatch embody_ft.sh
```

The bundled [`embody_ft.sh`](embody_ft.sh) uses `SLURM_SUBMIT_DIR` when available, then falls back to the script directory for local runs.

Python **3.11** or **3.12** is supported (`requires-python` in `pyproject.toml`). The default in `.python-version` is 3.11 for local development; on a cluster with 3.12, `uv sync` will still resolve.
