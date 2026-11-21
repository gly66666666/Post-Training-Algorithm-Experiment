"""Reassemble the split merged checkpoint after downloading the release attachments."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing MERGED-PARTS.json and all model parts")
    folder = parser.parse_args().directory.resolve()
    manifest = json.loads((folder / "MERGED-PARTS.json").read_text(encoding="utf-8"))
    if manifest["name"] != "sft-reader-merged.zip" or not manifest["parts"]:
        raise ValueError("Unexpected merged model manifest")
    output = folder / manifest["name"]
    partial = output.with_suffix(".zip.partial")
    if output.exists():
        raise FileExistsError(output)
    combined = hashlib.sha256()
    with partial.open("xb") as target:
        for i, part in enumerate(manifest["parts"], 1):
            name = f"{manifest['name']}.part{i:02d}"
            if name != part["name"] or not re.fullmatch(r"[0-9a-f]{64}", part["sha256"]):
                raise ValueError(f"Unexpected part {i}")
            source = folder / name
            if source.stat().st_size != part["bytes"]:
                raise ValueError(f"Incorrect part size: {name}")
            individual = hashlib.sha256()
            with source.open("rb") as stream:
                while block := stream.read(8 * 2**20):
                    individual.update(block)
                    combined.update(block)
                    target.write(block)
            if individual.hexdigest() != part["sha256"]:
                raise ValueError(f"Incorrect SHA256: {name}")
    if partial.stat().st_size != manifest["bytes"] or combined.hexdigest() != manifest["sha256"]:
        raise ValueError("Reassembled archive SHA256 or size differs")
    with zipfile.ZipFile(partial) as archive:
        if archive.testzip() is not None:
            raise ValueError("Reassembled ZIP CRC failed")
    partial.rename(output)
    print(output)


if __name__ == "__main__":
    main()
