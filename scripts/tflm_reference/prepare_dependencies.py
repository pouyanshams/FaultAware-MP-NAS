"""Optionally preseed the pinned Makefile source dependencies from verified archives."""

import hashlib
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


archives, source = (Path(arg).resolve() for arg in sys.argv[1:])
make = source / "tensorflow/lite/micro/tools/make"
downloads = make / "downloads"
downloads.mkdir(exist_ok=True)
pins = {
    "gemmlowp.zip": ("6869b5ffd38b299aa3ca39c584abd8d69d4a06be29180e37af3aa21d1ebf53fe", None),
    "ruy.zip": ("525de68739faa23eeea674596607a3eea7ca4425be2962b26775158e084c1036", None),
    "flatbuffers.zip": ("083a424984986ba7fcd1635d54417d4523a3c729e137575db2421e996a1fb816", make / "flatbuffers.patch"),
    "kissfft.zip": ("ac2259f84e372a582270ed7c7b709d02e6ca9c7206e40bb58de6ef77f6474872",
                   source / "third_party/kissfft/kissfft.patch"),
    "pigweed.tar.gz": ("1a1ec5ef7022665a662564444d633a09e90327c846bb27f63f1b8baae19b712f", make / "pigweed.patch"),
}
for filename, (expected, patch) in pins.items():
    archive = archives / filename
    if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"Reference dependency receipt differs for {filename}")
    destination = downloads / filename.partition(".")[0]
    if destination.exists():
        raise SystemExit(f"Refusing to replace an existing dependency: {destination}")
    with tempfile.TemporaryDirectory(dir=downloads) as tmp:
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as zip_:
                zip_.extractall(tmp)
        else:
            # The pinned Pigweed archive contains relative symlinks. Use
            # system tar after verifying its receipt, including on Python 3.11.
            subprocess.run(["tar", "-xzf", str(archive), "-C", tmp], check=True)
        (directory,) = Path(tmp).iterdir()
        if destination.name == "pigweed":
            for build in directory.rglob("BUILD"):
                build.unlink()
        if patch is not None:
            subprocess.run(["git", "apply", "--ignore-space-change", "--ignore-whitespace", str(patch)],
                           cwd=directory, check=True)
        shutil.move(directory, destination)
    print(expected, filename)
