"""Create a zip containing only audited public-release inputs."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from audit_release import ROOT, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    with ZipFile(args.output, "w", compression=ZIP_DEFLATED) as archive:
        for name in sorted(set(files) | {"release_manifest.json"}):
            archive.write(ROOT / name, arcname="kdboost/" + name)
    print(args.output)


if __name__ == "__main__":
    main()
