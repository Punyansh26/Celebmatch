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

**CelebMatch** (`https://github.com/Punyansh26/Celebmatch`) is a work-in-progress application that matches an uploaded photo to the closest visual celebrity look-alike.

- Matching is **photo-based**, not identity-based: angle, expression, lighting, and hairstyle change the visual match. A result is a visual similarity comparison, never an identity claim.
- **Current status:** Static computer vision showcase with interactive lessons, plus a local FastAPI photo lab with face detection, cosine similarity search, and a two-portrait demo gallery.
- **Encoders:** LBP face detection and HOG descriptors by default. Local OpenCV YuNet and SFace ONNX files enable landmark alignment and learned embeddings.

## Repository Layout

- `src/celebmatch/` contains the FastAPI app, vision pipeline, index builder, browser UI, static site exporter, and bundled demo portraits.
- `celeb_lookalike.ipynb` is the initial TensorFlow/Keras classifier trained on the Kaggle [Celebrity Database (332 Names)](https://www.kaggle.com/datasets/mhmaslam/celebrity-database-332-names/data) at 224 × 224 RGB.
- `README.md` has the showcase export, local app, gallery, and notebook commands.
- `data/` and `models/` hold local references, generated indexes, and optional model weights.
- `docs/` contains architecture, dataset, deployment, experiment, and research notes.
- `tests/` covers the static export, local app, index, upload validation, and ranking.
- `.codex/config.toml` is the project-scoped Codex configuration.

## Setup & Known Gotchas

- **Showcase:** In `AIML`, run `python -m src.celebmatch.showcase` to export the educational website to `dist/`.
- **App:** In `AIML`, install `requirements.txt` and run `python -m uvicorn src.celebmatch.app:app --host 127.0.0.1 --port 8000` from the repository root.
- **Gallery:** Build with `python -m src.celebmatch.index data/references data/gallery.sqlite`. Set `CELEBMATCH_INDEX` when starting the app to use that index. Rebuild with the same vision settings whenever reference photos or model weights change.

- **Python environments (Conda — required for local runs):** Use the existing Miniconda environments rather than creating ad-hoc venvs:
  - **`AIML`** (`conda activate AIML` / `/home/rtx/miniconda3/envs/AIML`, Python 3.12) — default environment for general ML, PyTorch, vision, and notebook work.
  - **`AIML_TF`** (`conda activate AIML_TF` / `/home/rtx/miniconda3/envs/AIML_TF`, Python 3.11) — dedicated environment for **TensorFlow / Keras** workflows (including `celeb_lookalike.ipynb`).
  - The Kaggle dataset download is ~5.4 GB (`jupyter`, `matplotlib`, `kagglehub`, etc.).
- **Google Colab via `colab-mcp` (global):** `googlecolab/colab-mcp` is installed globally (`/home/rtx/.local/bin/colab-mcp`), registered in VS Code (`~/.config/Code/User/mcp.json`) and Codex (`~/.codex/config.toml`), and documented in the global Codex skill `$colab-mcp` (`~/.codex/skills/colab-mcp/SKILL.md`). Use it when offloading training or notebook execution to Google Colab, ensuring the browser tab is signed into an allowed RTX/Punyansh account.
- **Hardcoded dataset path:** `celeb_lookalike.ipynb` currently sets `data_dir` to `/root/.cache/kagglehub/datasets/mhmaslam/celebrity-database-332-names/versions/1/dataset` and comments out the `kagglehub.dataset_download(...)` cell. Update `data_dir` for local runs.
- **Undefined symbol in model cell:** Cell 19 uses `batch_normalization.BatchNormalization()`, which is undefined; replace with `layers.BatchNormalization()` before running.
- **Destructive cleanup cells:** Cells 7 and 9 call `file_path.unlink()` to delete undecodable or non-RGB images directly inside `data_dir`. Do not run them against an irreplaceable or shared dataset copy.
- **Classifier vs. matcher gap:** The notebook trains a 332-class `softmax` classifier, whereas the target product needs face embeddings + similarity search (e.g., cosine distance over embeddings) rather than closed-set classification.

## Working Conventions

- Keep datasets, `.venv/`, caches, and trained model artifacts out of version control (add a `.gitignore` before committing generated files or new code).
- Document architectural decisions, dataset choices, and deployment plans under `docs/` as the codebase grows.
- Keep `README.md` and `AGENTS.md` synchronized when stack, commands, or directory structure changes.
