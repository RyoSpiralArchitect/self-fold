"""Package just the immutable indices and closure receipts of the native row-order run."""

import argparse
from gzip import GzipFile
from io import BytesIO
from pathlib import Path
import tarfile


def pack(source, destination):
    names = ["closed.json", "protocol.json"]
    names += [f"menu-{m}/{f}.json" for m in range(8) for f in ("closed", "states")]
    with destination.open("xb") as output, GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as gz:
        with tarfile.open(mode="w|", fileobj=gz) as bundle:
            for name in names:
                data = (source / name).read_bytes()
                info = tarfile.TarInfo("capture/" + name)
                info.size = len(data)
                info.mode = 0o644
                bundle.addfile(info, BytesIO(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("features", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    pack(a.features, a.destination)
