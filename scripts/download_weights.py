"""Download a pretrained DeepGuard AI checkpoint so app.py works without
local training.

No checkpoint is published by this project yet (see README.md), so the
source URL is never hardcoded here — it must be supplied explicitly via
``--url`` or the ``DEEPGUARD_WEIGHTS_URL`` environment variable, e.g. once a
``.pth`` file is attached to a GitHub Release:

    python scripts/download_weights.py \\
        --url https://github.com/<owner>/<repo>/releases/download/<tag>/best_deepguard_vit.pth \\
        --sha256 <expected checksum>

The download is written to a temporary file first and only moved into place
after any ``--sha256`` check passes, so a failed or corrupted download never
leaves a bad file at the destination path.
"""
import argparse
import hashlib
import os
import sys
import tempfile
import urllib.error
import urllib.request

DEFAULT_OUTPUT = "best_deepguard_vit.pth"
CHUNK_SIZE = 1024 * 1024


class DownloadError(Exception):
    """Raised for any failure that should abort the download with a clean message."""


def _sha256sum(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: str, sha256: str | None = None, force: bool = False) -> str:
    """Download ``url`` to ``dest``, verifying ``sha256`` if given.

    Returns ``dest`` on success. Raises ``DownloadError`` on any failure
    (network error, bad status, checksum mismatch) without leaving a
    partial or corrupt file at ``dest``.
    """
    if os.path.isfile(dest) and not force:
        raise DownloadError(
            f"'{dest}' already exists (use --force to overwrite)"
        )

    dest_dir = os.path.dirname(os.path.abspath(dest)) or "."
    os.makedirs(dest_dir, exist_ok=True)

    fd, tmp_path = tempfile.mkstemp(dir=dest_dir, prefix=".download-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as tmp_file:
            try:
                with urllib.request.urlopen(url) as response:
                    if response.status != 200:
                        raise DownloadError(f"Download failed: HTTP {response.status} for {url}")
                    while True:
                        chunk = response.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        tmp_file.write(chunk)
            except urllib.error.URLError as exc:
                raise DownloadError(f"Download failed: {exc} for {url}") from exc

        if sha256:
            actual = _sha256sum(tmp_path)
            if actual.lower() != sha256.lower():
                raise DownloadError(
                    f"Checksum mismatch for {url}: expected {sha256}, got {actual}"
                )

        os.replace(tmp_path, dest)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

    return dest


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--url",
        default=os.environ.get("DEEPGUARD_WEIGHTS_URL"),
        help="URL of the .pth checkpoint to download (default: $DEEPGUARD_WEIGHTS_URL)",
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help=f"Destination path (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--sha256", default=None, help="Expected sha256 checksum of the downloaded file")
    parser.add_argument("--force", action="store_true", help="Overwrite the destination if it already exists")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.url:
        print(
            "error: no URL given. Pass --url or set DEEPGUARD_WEIGHTS_URL "
            "(no checkpoint is published by this project yet, see README.md)",
            file=sys.stderr,
        )
        return 2

    try:
        dest = download(args.url, args.output, sha256=args.sha256, force=args.force)
    except DownloadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Saved checkpoint to {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
