"""Send model changes to the live API: upload bundle files to the private Hugging Face dataset that
Render's start.py downloads from, then restart the Render service (Manual Deploy > Restart).

    hf auth login                                        # a token with WRITE access to the dataset
    uv run --project backend python deploy/render/upload_bundle.py            # the knowledge-graph update
    uv run --project backend python deploy/render/upload_bundle.py --all      # the whole bundle

By default only the files the knowledge-graph ranker and calibration change are sent (a few MB), not the
whole ~550 MB bundle. The token is read from your Hugging Face login; it is never passed on the command line.
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = "aravindreddy111/redbox-bundle"
KG_UPDATE = ["kg.npz", "kg_entities.parquet", "ranker.txt", "ranker_base.txt", "manifest.json"]


def main() -> None:
    from huggingface_hub import HfApi

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle", default=str(ROOT / "data" / "bundles" / "ml-32m"))
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--all", action="store_true", help="upload the whole bundle folder")
    args = parser.parse_args()
    bundle = Path(args.bundle)
    api = HfApi()
    who = api.whoami()
    role = who.get("auth", {}).get("accessToken", {}).get("role")
    print(f"Hugging Face: {who.get('name')} (token role: {role})")
    if args.all:
        commit = api.upload_folder(
            folder_path=str(bundle),
            repo_id=args.repo,
            repo_type="dataset",
            commit_message="Red Box bundle",
            ignore_patterns=[".revision", ".cache/*", "*.part"],
        )
    else:
        missing = [f for f in KG_UPDATE if not (bundle / f).exists()]
        if missing:
            raise SystemExit(f"missing in {bundle}: {missing} (run `recsys kg` and `recsys kg-ranker` first)")
        from huggingface_hub import CommitOperationAdd

        operations = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(bundle / f)) for f in KG_UPDATE]
        commit = api.create_commit(
            repo_id=args.repo,
            repo_type="dataset",
            operations=operations,
            commit_message="Knowledge-graph ranker and calibration",
        )
    print(f"uploaded: {commit.commit_url if hasattr(commit, 'commit_url') else commit}")
    print("Now restart the Render service (dashboard > redbox-api > Manual Deploy > Restart service):")
    print("on boot it downloads the new bundle revision.")


if __name__ == "__main__":
    main()
