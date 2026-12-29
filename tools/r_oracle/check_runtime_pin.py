"""Verify the archived R runtime source and its installed shared library."""
import argparse
import filecmp
from pathlib import Path
import subprocess

from ledger import R


def check(repo, archive, library):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args])

    source_paths = git(
        "ls-tree", "-r", "-z", "--name-only", R, "--",
        "R", "src", "inst", "DESCRIPTION", "NAMESPACE", "configure", "configure.win",
    ).decode().rstrip("\x00").split("\x00")
    for path in source_paths:
        source = archive / path
        if not source.is_file() or source.read_bytes() != git("show", f"{R}:{path}"):
            raise SystemExit(f"Archived R source differs from {R}: {path}")

    library_files = sorted(
        path for path in (library / "gllvmTMB" / "libs").rglob("gllvmTMB.*")
        if path.is_file() and path.suffix in (".so", ".dll", ".dylib")
    )
    if not library_files:
        raise SystemExit("No installed gllvmTMB shared library found")
    for path in library_files:
        compiled = archive / "src" / path.name
        if not compiled.is_file() or not filecmp.cmp(path, compiled, shallow=False):
            raise SystemExit(f"Installed gllvmTMB shared library differs: {path}")
    print(f"{len(source_paths)} source and package files match {R}.")
    print("Installed and archived shared libraries match.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="source repository containing the R pin")
    parser.add_argument("archive", type=Path, help="source archive used to build the pinned runtime")
    parser.add_argument("library", type=Path, help="R library containing the installed pinned package")
    args = parser.parse_args()
    check(args.repo, args.archive, args.library)
