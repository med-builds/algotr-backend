"""Downloads a pinned sentiment model at one commit and checks every file against its SHA-256.

Supported pinned repositories:
- `ProsusAI/finbert` (CC BY-NC-SA 4.0: non-commercial use, attribution, share-alike)
- `mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis` (Apache-2.0: commercial)

Run it with the sidecar's Python: `python fetch_finbert.py [--repo <repo>] <folder>`.
"""

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

REPO = "ProsusAI/finbert"
REVISION = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
FILES = {
    "model.safetensors": "e5897858ff819aad7629b96ce521ae5477952d03634ef5dd30ed2d76357a9f00",
    "config.json": "f6449ddda85eb726207a40be59c0cd3bd4b142ccb27298d5e45f9ae3396b1abe",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "tokenizer_config.json": "ffc7913f6084b138dad68de5a0c2f0ee25ac983709260901e01f53be5796b9d9",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
}

PINNED_MODELS = {
    REPO: {
        "revision": REVISION,
        "files": FILES,
    },
    "mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis": {
        "revision": "ae0eab9ad336d7d548e0efe394b07c04bcaf6e91",
        "files": {
            "model.safetensors": "c0b61385e4482edd179b69042c014dcb53a79431784f34a0171f5d43b092feaa",
            "config.json": "c4128a9b546f4ea50590ca60db1e2bbadfd3726b8e1e70441be1b741a1083a72",
            "tokenizer.json": "6f95e8747d56797c00cb088bedbfac0a7b7d84d1d4a7503f0507c568c4ba583b",
            "tokenizer_config.json": (
                "5066b57002ab15418f3472aa53a8b083878f84050e8153ba62b9d40e10651a4c"
            ),
            "special_tokens_map.json": (
                "378eb3bf733eb16e65792d7e3fda5b8a4631387ca04d2015199c4d4f22ae554d"
            ),
            "vocab.json": "ed19656ea1707df69134c4af35c8ceda2cc9860bf2c3495026153a133670ab5e",
            "merges.txt": "fe36cab26d4f4421ed725e10a2e9ddb7f799449c603a96e7f29b5a3c82a95862",
        },
    },
}


def digest_of(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main(target: str, repo: str = REPO) -> None:
    from huggingface_hub import hf_hub_download

    if repo not in PINNED_MODELS:
        pinned = ", ".join(sorted(PINNED_MODELS))
        raise SystemExit(f"Unsupported sentiment model repo {repo!r}; pinned repos: {pinned}")
    pinned = PINNED_MODELS[repo]
    revision = str(pinned["revision"])
    files = dict(pinned["files"])
    folder = Path(target)
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in files.items():
        path = Path(hf_hub_download(repo, name, revision=revision, local_dir=folder))
        if digest_of(path) != expected:
            path.unlink()
            raise SystemExit(f"{name} does not match its published SHA-256 and was removed")
    record = {"repo": repo, "revision": revision, "sha256": files}
    (folder / "revision.json").write_text(json.dumps(record, indent=2))
    sys.stdout.write(f"{repo} {revision[:7]} is in {folder}, every file checked\n")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch a pinned, SHA-256-verified sentiment model")
    parser.add_argument("--repo", default=REPO, help="Pinned HuggingFace repo ID")
    parser.add_argument("target", help="Destination directory for model files and revision.json")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    main(args.target, repo=args.repo)
