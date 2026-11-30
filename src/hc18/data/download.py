"""Download HC18 from Zenodo (record 1327317), verify md5, unzip into data/raw.

Usage: python -m hc18.data.download [--raw-dir data/raw] [--record 1327317]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
import zipfile
from pathlib import Path

API = "https://zenodo.org/api/records/{record}"


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(url: str, dest: Path) -> None:
    tmp = dest.with_name(dest.name + ".tmp")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    os.replace(tmp, dest)


def download(raw_dir: Path, record: int = 1327317) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(API.format(record=record), timeout=60) as r:
        meta = json.load(r)
    for f in meta["files"]:
        name, md5 = f["key"], f["checksum"].split(":", 1)[1]
        dest = raw_dir / name
        if dest.exists() and _md5(dest) == md5:
            print(f"[ok]   {name}")
        else:
            print(f"[get]  {name} ({f['size'] / 1e6:.1f} MB)")
            _fetch(f["links"]["self"], dest)
            if _md5(dest) != md5:
                dest.unlink()
                raise OSError(f"md5 mismatch for {name}")
        if name.endswith(".zip"):
            marker = raw_dir / f".{name}.unzipped"
            if not marker.exists():
                print(f"[unzip] {name}")
                with zipfile.ZipFile(dest) as z:
                    z.extractall(raw_dir)
                marker.write_text(md5)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    root = Path(os.environ.get("HC18_ROOT", "."))
    data_dir = Path(os.environ.get("HC18_DATA_DIR", root / "data"))
    ap.add_argument("--raw-dir", type=Path, default=data_dir / "raw")
    ap.add_argument("--record", type=int, default=1327317)
    args = ap.parse_args()
    download(args.raw_dir, args.record)


if __name__ == "__main__":
    main()
