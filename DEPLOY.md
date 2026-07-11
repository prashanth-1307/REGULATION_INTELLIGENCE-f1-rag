# Deploying to Hugging Face Spaces (free tier)

Everything needed ships in this repo (Dockerfile, config, processed data).
The build machine's HF token had **no write scopes** (fine-grained, empty
permission list), so the deploy itself is a 5-minute manual step:

## 1 · Get a token that can write

huggingface.co → Settings → Access Tokens → **New token** → type **Write**
(or fine-grained with *"Write access to contents/settings of all repos you
can contribute to"*).

## 2 · Create the Space and push

```bash
pip install -U huggingface_hub
export HF_TOKEN=hf_yourWriteToken

python - <<'EOF'
from huggingface_hub import HfApi
from pathlib import Path
import os, shutil
api = HfApi(token=os.environ["HF_TOKEN"])
user = api.whoami()["name"]
repo = f"{user}/f1-regulations-rag"
api.create_repo(repo, repo_type="space", space_sdk="docker", exist_ok=True)

# The Space's README.md must be the one with HF YAML frontmatter:
shutil.copy("deploy/README_hf_space.md", "README_SPACE.md")

# Upload ONLY the files needed to RUN the app — no notebooks, no eval harness,
# no tests, no personal notes (JOURNEY/PRESENTING), no raw PDFs, no secrets.
api.upload_folder(
    folder_path=".", repo_id=repo, repo_type="space",
    allow_patterns=[
        "Dockerfile", "config.json", "requirements.txt",
        "app/server.py", "app/rag_core.py", "app/system_prompt.txt",
        "app/static/**",
        "data/processed/chunks_256.json",   # index self-builds from this at boot
    ])
api.upload_file(path_or_fileobj="README_SPACE.md", path_in_repo="README.md",
                repo_id=repo, repo_type="space")
os.remove("README_SPACE.md")
print(f"https://huggingface.co/spaces/{repo}")
print("Now set GOOGLE_API_KEY as a Space secret in the HF UI (Settings → "
      "Variables and secrets) to enable generation — retrieval works without it.")
EOF
```

Using an **allow-list** (only the runtime files) instead of an ignore-list
guarantees nothing personal or unnecessary leaks into the public Space —
notebooks, the eval harness, tests, `JOURNEY.md`, `PRESENTING.md`, raw PDFs,
and `.env` are all left out by construction. Note the key is **not** pushed by
this script; add it yourself as a Space secret.

## 3 · Space configuration notes

- Add this YAML to the top of the Space's `README.md` (HF requires it):

  ```yaml
  ---
  title: F1 Regulations RAG
  emoji: 🏎️
  sdk: docker
  app_port: 8008
  ---
  ```

- **First boot takes ~5 minutes**: the container downloads bge-small +
  MiniLM (~250 MB) into the `hf_cache` volume, then builds the Qdrant
  collection from `data/processed/chunks_256.json` — wait for
  `[startup] ready` in the Space logs.
- The free CPU tier handles queries in ~2–4 s (retrieval ~1 s + Gemini call).
- Without `GOOGLE_API_KEY` set as a secret, the Space runs retrieval-only —
  sources with citations, no generated prose.

## Alternative: Render / Railway

Both auto-detect the Dockerfile. Set `GOOGLE_API_KEY` in the environment
settings; expose port 8008; done.
