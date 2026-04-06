# Step-by-step: publish this codebase to GitHub

Target remote (example):  
[https://github.com/tayyabrehman96/Multi-Agent-Coordination-for-Latency-Constrained-VLMs-Anomaly-Detection-in-Large-Scale-Surveillance](https://github.com/tayyabrehman96/Multi-Agent-Coordination-for-Latency-Constrained-VLMs-Anomaly-Detection-in-Large-Scale-Surveillance)

---

## Prerequisites

1. **Git** installed ([git-scm.com](https://git-scm.com/downloads)).
2. **GitHub account** and an empty (or ready-to-overwrite) repository created under your user/org.
3. **Personal Access Token (PAT)** with `repo` scope (GitHub → Settings → Developer settings → Personal access tokens), *or* SSH keys configured.

---

## Standalone push (this bundle as the GitHub root)

The bundle now ships **`results_io.py`** at the bundle root and uses [`code/_eval_bootstrap.py`](code/_eval_bootstrap.py) plus [`experiments/_paths.py`](experiments/_paths.py) so experiments work when **this folder is the entire repository** (e.g. you `git init` inside `CVCIMP26` and push to the public remote). Place `Test/` and `autoencoder_model.pth` at that same root when following the default demo paths.

## Optional: monorepo (parent folder as Git root)

If you keep a larger project (e.g. **CVC26**) with **`CVCIMP26/`** as a subfolder and **`results_io.py`** at the parent, launchers automatically use the **parent** as the subprocess working directory so existing `Test/` and checkpoints at the monorepo root still resolve.

**Working directory in the steps below:** either the **bundle root** (standalone) or the folder that contains **`CVCIMP26/`** and the parent **`results_io.py`** (monorepo).

---

## Step 1 — Review files to exclude (secrets & large binaries)

Before the first push:

- Do **not** commit API keys, passwords, or personal machine paths (search for `C:\Users\` in `anomaly_dashboard.py` and replace with placeholders or environment variables before publishing).
- **Weights** (`*.pth`, large `.pt`) — keep out of git for size and licensing; rely on `.gitignore` (see Step 4).
- **Datasets** — do not commit `archive.zip`, full `Test/` image dumps, or benchmark videos.

---

## Step 2 — README on GitHub

- **Standalone repo:** [`README.md`](README.md) in this folder is written as the public landing page; commit it as the repository root `README.md`.
- **Monorepo:** you may keep a short root `README.md` that points here, or copy the contents of [`README_FOR_PUBLIC_GITHUB.md`](README_FOR_PUBLIC_GITHUB.md) (legacy full-tree layout) to the monorepo root if you prefer that structure.

Adjust **License** / **Contact** lines if your `LICENSE` or email differs.

---

## Step 3 — Initialize or reuse Git

If this folder is **not** yet a Git repo:

```bash
cd /path/to/your/project   # folder containing CVCIMP26/
git init
git branch -M main
```

If it is already a repo with another remote, skip `git init` and add a second remote (Step 5) or change `origin`.

---

## Step 4 — `.gitignore`

Ensure a `.gitignore` exists at the **repository root**. You can start from the project’s existing `.gitignore` and **tighten** it for public release:

- Keep ignoring `__pycache__/`, `.venv/`, `*.pth` if you do **not** want weights public.
- If you currently force-include `autoencoder_model.pth` with `!autoencoder_model.pth`, **remove** that exception for a public repo unless you intentionally distribute a small demo weight.

---

## Step 5 — Add the GitHub remote

**HTTPS** (will prompt for PAT as password):

```bash
git remote add origin https://github.com/tayyabrehman96/Multi-Agent-Coordination-for-Latency-Constrained-VLMs-Anomaly-Detection-in-Large-Scale-Surveillance.git
```

**SSH** (if you use SSH keys):

```bash
git remote add origin git@github.com:tayyabrehman96/Multi-Agent-Coordination-for-Latency-Constrained-VLMs-Anomaly-Detection-in-Large-Scale-Surveillance.git
```

If `origin` already exists:

```bash
git remote set-url origin https://github.com/tayyabrehman96/Multi-Agent-Coordination-for-Latency-Constrained-VLMs-Anomaly-Detection-in-Large-Scale-Surveillance.git
```

---

## Step 6 — Stage, commit, push

```bash
git status
git add .
git commit -m "Initial public release: cascaded VAD evaluation bundle (CVCIMP26)"
git push -u origin main
```

If the remote has an initial commit (e.g. README created on GitHub), you may need:

```bash
git pull origin main --rebase
git push -u origin main
```

---

## Step 7 — Verify on GitHub

1. Open the repo in the browser — **`README.md`** should render with badges and sections.
2. Confirm **`CVCIMP26/requirements.txt`** is visible.
3. Clone into a **clean** directory on another machine and run:

```bash
pip install -r requirements.txt
python experiments/load_manifest_example.py
```
(From a monorepo root, prefix paths with `CVCIMP26/` as before.)

---

## Step 8 — Optional quality pass

- Add **`LICENSE`** (MIT) at repo root if missing.
- Enable **GitHub Actions** later for lint or smoke tests (optional).
- Pin a **release tag**: `git tag v1.0.0 && git push origin v1.0.0`.

---

## Troubleshooting

| Problem | Remedy |
|--------|--------|
| `Authentication failed` | Use PAT (HTTPS) or configure SSH keys. |
| `rejected non-fast-forward` | `git pull origin main --rebase` then push again. |
| `exp_E1` cannot find `results_io` | Missing [`results_io.py`](results_io.py) at bundle root (standalone) or parent (monorepo); or broken folder layout. |
| Repo too large | Remove datasets/weights from history with `git filter-repo` (advanced); prevent with `.gitignore` early. |

---

## Files added for publication

| File | Role |
|------|------|
| [`README_FOR_PUBLIC_GITHUB.md`](README_FOR_PUBLIC_GITHUB.md) | Copy to root `README.md` for the public landing page |
| [`GITHUB_UPLOAD_STEP_BY_STEP.md`](GITHUB_UPLOAD_STEP_BY_STEP.md) | This guide |
| [`requirements.txt`](requirements.txt) | Install list with comments and optional VLM block |
