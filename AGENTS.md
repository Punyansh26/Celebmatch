# AGENTS.md — CelebMatch

## Strict Account & Tooling Policy (Mandatory)

**Do NOT use any connected MCP server, Codex App/connector, or Codex Plugin in this repository — with the single exception of `colab-mcp` (`googlecolab/colab-mcp`) when signed into an allowed RTX/Punyansh Google account.**
Global MCP servers, apps, and plugins configured in this environment belong to different accounts that must not touch this project.

- **Allowed accounts only:** Use **only** the **RTX** (`rtxxxzz69` / `rtxxxzz69@gmail.com`) or **Punyansh** (`Punyansh26`) accounts for every external service, repository, hosting platform, or integration used by this project — including **GitHub**, **Cloudflare**, **Vercel**, Kaggle, **Google Colab** (via `colab-mcp`), and any other connected app, plugin, or CLI.
- **Required workflow for external actions:**
  1. Never invoke other MCP tools, connected apps, or plugins — even if they appear available in the session. The only permitted MCP server for this repo is the globally installed `colab-mcp` server (with the `$colab-mcp` skill at `~/.codex/skills/colab-mcp/`), and only after confirming the browser Colab session is authenticated to an RTX or Punyansh Google account.
  2. When an external operation is needed (git push, PRs, deployments, cloud config, dataset downloads), use local CLI tools (`git`, `gh`, `wrangler`, `vercel`, etc.) **only after verifying** the active authenticated account is **RTX** (`rtxxxzz69`) or **Punyansh** (`Punyansh26`).
  3. Before committing or pushing, verify `git remote -v` points to `Punyansh26/Celebmatch` and `git config user.name` / `git config user.email` match the RTX or Punyansh identity.
  4. If the active CLI session is authenticated to any other account — or no RTX/Punyansh credentials are configured — **stop and ask the user** rather than falling back to an MCP server, app, plugin, or another account.

---

## Project Overview

CelebMatch is a local portrait-matching application and PyTorch experiment suite. A result is a comparison of the photos presented in the gallery. Same-person retrieval is the benchmark proxy, and a human resemblance study measures the product goal.

The app starts with HOG and a two-portrait demo. The model lab trains a denoising autoencoder, VAE, adversarial autoencoder, contrastive CNN, DCGAN and WGAN-GP. A portrait-trained checkpoint can replace the demo features. Local OpenCV YuNet and SFace weights are optional.

## Repository Layout

- `src/celebmatch/lab/` contains dataset preparation, learned models, training, evaluation and checkpoint inference.
- `src/celebmatch/` contains the static portfolio, FastAPI studio, face detection, SQLite gallery builder and vision lessons.
- `data/`, `models/` and `runs/` hold local datasets, gallery indexes, weights and experiment outputs. All three are ignored.
- `docs/` records architecture, dataset choices and experiment protocols. `tests/` covers preparation, training, retrieval, serving and static export.
- `.codex/config.toml` holds project-scoped Codex configuration.

## Setup and workflows

- Run Python commands from the repo root in the existing `AIML` Conda environment at `/home/rtx/miniconda3/envs/AIML` (Python 3.12). Use `requirements.txt` for the studio and `requirements-ml.txt` for PyTorch training and inference. Use the existing `AIML_TF` environment for historical TensorFlow work.
- Run `python -m uvicorn src.celebmatch.app:app --host 127.0.0.1 --port 8000` for the portfolio at `/` and upload studio at `/match`. The vision lessons are at `/lessons/`. Export the standalone portfolio with `python -m src.celebmatch.showcase dist/portfolio`.
- Use `python -m src.celebmatch.lab prepare` to create a versioned, identity-disjoint dataset without modifying sources. Run `python -m src.celebmatch.lab train` and `python -m src.celebmatch.lab evaluate` to produce tracked results. See the README and the benchmark guide for commands and dataset sources.
- Run `python -m src.celebmatch.index data/references data/gallery.sqlite` for a named gallery. Set `CELEBMATCH_INDEX` when starting the app. Set the same `CELEBMATCH_CHECKPOINT` and optional `CELEBMATCH_YUNET` for indexing and serving. Set `CELEBMATCH_REPORT` to display a comparison run in the studio.
- The approved `colab-mcp` binary is installed at `/home/rtx/.local/bin/colab-mcp`. The `$colab-mcp` skill is at `~/.codex/skills/colab-mcp/`. Confirm the browser account as described above before using Colab.

## Working Conventions

- Keep source datasets, trained artifacts, personal photos and caches out of version control.
- Document dataset permissions, architectural decisions and results under `docs/`.
- Keep the README and this file synchronized when the stack, commands or directory structure changes.
