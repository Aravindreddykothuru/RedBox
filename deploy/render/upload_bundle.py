"""Send model changes to the live API: upload bundle files to the private Hugging Face dataset that
Render's start.py downloads from, then restart the Render service (Manual Deploy > Restart service).

    uv run --project backend python deploy/render/upload_bundle.py            # the latest model update
    uv run --project backend python deploy/render/upload_bundle.py --all      # the whole bundle

It asks for a Hugging Face token with WRITE access (huggingface.co > Settings > Access Tokens > Create new
token > Write). What you paste stays hidden, is used for this upload only, and is never saved: your
Hugging Face login on this computer is left as it is. (`--use-login` uses that login instead.)

By default only the files the latest updates change are sent (a few MB), not the whole ~550 MB bundle:
the knowledge-graph ranker and calibration, and the films' languages and versions in other languages
(the taste bridge).
"""

from __future__ import annotations

import argparse
import getpass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = "aravindreddy111/redbox-bundle"
UPDATE = [
    "kg.npz",
    "kg_entities.parquet",
    "ranker.txt",
    "ranker_base.txt",
    "film_languages.parquet",
    "versions.parquet",
    "new_items.parquet",
    "new_items_factors.npy",
    "new_items_text.npy",
    "manifest.json",
]


def main() -> None:
    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.errors import HfHubHTTPError

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle", default=str(ROOT / "data" / "bundles" / "ml-32m"))
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--all", action="store_true", help="upload the whole bundle folder")
    parser.add_argument("--use-login", action="store_true", help="use the saved Hugging Face login")
    args = parser.parse_args()
    bundle = Path(args.bundle)
    missing = [f for f in UPDATE if not (bundle / f).exists()]
    if missing and not args.all:
        raise SystemExit(
            f"missing in {bundle}: {missing} "
            "(run `recsys newfilms`, `recsys kg`, `recsys kg-ranker` and `recsys versions` first)"
        )

    token = None
    if not args.use_login:
        token = getpass.getpass(
            "Paste your Hugging Face WRITE token (it stays hidden), then press Enter: "
        ).strip()
        if not token:
            raise SystemExit("No token entered: nothing was uploaded.")
    api = HfApi(token=token)
    try:
        who = api.whoami()
    except HfHubHTTPError:
        raise SystemExit(
            "Hugging Face did not accept that token. Copy it again from huggingface.co > "
            "Settings > Access Tokens and rerun."
        ) from None
    print(f"Signed in to Hugging Face as {who.get('name')}. Uploading to {args.repo} ...")
    try:
        if args.all:
            commit = api.upload_folder(
                folder_path=str(bundle),
                repo_id=args.repo,
                repo_type="dataset",
                commit_message="Red Box bundle",
                ignore_patterns=[".revision", ".cache/*", "*.part"],
            )
        else:
            operations = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(bundle / f)) for f in UPDATE]
            commit = api.create_commit(
                repo_id=args.repo,
                repo_type="dataset",
                operations=operations,
                commit_message="Model update: " + ", ".join(UPDATE),
            )
    except HfHubHTTPError as e:
        status = getattr(getattr(e, "response", None), "status_code", None)
        if status in (401, 403):
            raise SystemExit(
                f"This token cannot write to {args.repo}: create one of type 'Write' and rerun."
            ) from None
        raise
    print("Done: the new model files are uploaded.")
    print(f"  {getattr(commit, 'commit_url', commit)}")
    print("Last step: restart the API on Render (redbox-api > Manual Deploy > Restart service).")


if __name__ == "__main__":
    main()
