"""Publish the model service to a Hugging Face Space (Docker, CPU).

    hf auth login                      # once, with a token that has write access
    python scripts/deploy_hf_space.py  # creates the Space if needed and uploads

The Space is public, because the backend calls it without a token. Its address is
https://<user>-<space>.hf.space; put that in the backend's VISION_ML_SERVICE_URL
(and FERTILIZER_ML_SERVICE_URL, if this Space should serve the fertilizer model too).
"""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
FILES = ["Dockerfile", "requirements.txt", "requirements-vision.txt"]


def stage(target: Path) -> None:
    for name in FILES:
        shutil.copy2(ROOT / name, target / name)
    shutil.copy2(ROOT / "deploy" / "huggingface" / "README.md", target / "README.md")
    shutil.copytree(
        ROOT / "app", target / "app", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".gitkeep")
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--space", default="fasal-ai-ml", help="Space name (default: fasal-ai-ml)")
    parser.add_argument("--dry-run", action="store_true", help="list what would be uploaded and stop")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)
        stage(target)
        files = sorted(p for p in target.rglob("*") if p.is_file())
        for path in files:
            print(f"{path.stat().st_size / 1_048_576:8.1f} MB  {path.relative_to(target).as_posix()}")
        if args.dry_run:
            return 0

        api = HfApi()
        user = api.whoami()["name"]
        repo_id = f"{user}/{args.space}"
        api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
        api.upload_folder(
            repo_id=repo_id,
            repo_type="space",
            folder_path=str(target),
            commit_message="Deploy FasalAI model service",
            delete_patterns=["*"],
        )

    host = repo_id.replace("/", "-").replace("_", "-").lower()
    print(f"\nSpace page:    https://huggingface.co/spaces/{repo_id}")
    print(f"Service URL:   https://{host}.hf.space")
    print(f"Health check:  https://{host}.hf.space/health  (the first build takes several minutes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
