"""Upload a track beta dataset from the Modal volume `beta-data` straight to a PRIVATE Hugging Face dataset repo
(nothing goes through the laptop). Uses the Modal secret `huggingface-secret` (Eren's token, write on DAVE-realityhack).

  cd tracks/beta
  modal run --detach hf_upload.py --name eren_beta_t1k --repo DAVE-realityhack/eren-beta-sim-t1k --card hf_card_t1k.md
"""
from __future__ import annotations

from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
app = modal.App("beta-hf-upload", image=modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub"))
vol = modal.Volume.from_name("beta-data")


@app.function(secrets=[modal.Secret.from_name("huggingface-secret")], volumes={"/vol": vol}, cpu=8.0, memory=8192,
              timeout=24 * 3600)
def upload(name: str, repo: str, card: str) -> str:
    import os
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    assert api.repo_info(repo, repo_type="dataset").private, "repo is not private, stopping"
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo, repo_type="dataset")
    for part in sorted(Path(f"/vol/{name}_parts").iterdir()):  # one commit per part (c0, c1, ...)
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(part), path_in_repo=part.name,
                          commit_message=f"{name} {part.name}")
        print(f"uploaded {part.name}", flush=True)
    return f"https://huggingface.co/datasets/{repo}"


@app.local_entrypoint()
def main(name: str, repo: str, card: str):
    fc = upload.spawn(name, repo, (HERE / card).read_text())  # runs on Modal; launch with --detach
    print(f"uploading on Modal as {fc.object_id}")
