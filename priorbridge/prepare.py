"""Generate private sample indices and a train-only prior from lawful local data."""
import argparse
import copy
import hashlib
import json
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath
from collections import Counter

from .data import CLASS_ORDER, data_identity, conditional_prior, fingerprint


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(4 << 20), b""):
        h.update(block)
    return h.hexdigest()


def inventory(root):
    annotations = {}
    for source in ("background.xml", "defects.xml"):
        for node in ET.parse(root / "metadata" / source).getroot().findall("Defect"):
            labels = [int(node.findtext("CorrosionStain", node.findtext("Corrosion", "0")))
                      if k == "Corrosion" else int(node.findtext(k, "0")) for k in CLASS_ORDER]
            name = Path(node.attrib["name"]).name
            if name in annotations or any(v not in (0, 1) for v in labels):
                raise ValueError("Duplicate or invalid XML annotation")
            annotations[name] = labels
    rows = []
    for split in ("train", "val", "test"):
        for path in (root / split).rglob("*"):
            if not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                continue
            relative = path.relative_to(root).as_posix()
            with path.open("rb") as src:
                content = digest(src)
            rows.append(dict(sample_id=f"codebrim-v1:{split}:{relative}", split=split,
                             relative_path=relative, labels=annotations[path.name], sha256=content))
    return sorted(rows, key=lambda r: r["sample_id"])


def corrected_members(archive, zf):
    """Read the balanced release's wrapped ZIP64 offsets without rewriting the archive."""
    members = []
    with archive.open("rb") as f:
        for info in zf.infolist():
            offsets = []
            for position in range(info.header_offset, -1, -(1 << 32)):
                f.seek(position)
                if f.read(4) == b"PK\x03\x04":
                    offsets.append(position)
            if len(offsets) != 1:
                raise zipfile.BadZipFile("Unresolved local header")
            item = copy.copy(info)
            item.header_offset = offsets[0]
            members.append(item)
    next_header = zf.start_dir
    for info in sorted(members, key=lambda q: q.header_offset, reverse=True):
        info._end_offset = next_header
        next_header = info.header_offset
    return members


def get_counts(path, rows):
    by_hash = {row["sha256"]: row for row in rows}
    if len(rows) != len(by_hash):
        raise ValueError("Ambiguous ordinary image content")
    counts = Counter()
    with zipfile.ZipFile(path) as zf:
        for member in corrected_members(path, zf):
            name = PurePosixPath(member.filename.replace("\\", "/"))
            if "__MACOSX" in name.parts or name.name.startswith("._") or name.suffix.lower() not in {
                ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"
            }:
                continue
            with zf.open(member) as stream:
                canonical = by_hash[digest(stream)]
            if canonical["split"] not in name.parts:
                raise ValueError("Balanced member mapped across official splits")
            if canonical["split"] == "train":
                counts[canonical["sample_id"]] += 1
    return counts


def prepare(root, balanced_zip, output):
    expected = data_identity()
    if output.exists():
        raise FileExistsError("Use a new private output directory")
    with balanced_zip.open("rb") as src:
        if digest(src) != expected["balanced_archive_sha256"]:
            raise ValueError("Balanced archive differs from the bound v1.0 archive")
    rows = inventory(root)
    if fingerprint([[r["sample_id"], r["sha256"], r["labels"]] for r in rows]) != expected["ordinary_inventory_fingerprint"]:
        raise ValueError("Ordinary image identity, split, or annotation differs from the bound inventory")
    counts = get_counts(balanced_zip, rows)
    if fingerprint(sorted(counts.items())) != expected["training_multiplicity_fingerprint"]:
        raise ValueError("Training multiplicity differs from the official multiset")
    for row in rows:
        if row["split"] == "train":
            row["occurrences"] = counts[row["sample_id"]]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        ready = Path(scratch) / "ready"
        ready.mkdir()
        for split in ("train", "val", "test"):
            subset = [r for r in rows if r["split"] == split]
            (ready / f"{split}.json").write_text(json.dumps(subset), encoding="utf-8")
        y = [r["labels"] for r in rows if r["split"] == "train"]
        prior = {"class_order": CLASS_ORDER, "unique_train_count": len(y), "matrix": conditional_prior(y).round(12).tolist()}
        (ready / "prior.json").write_text(json.dumps(prior, indent=2), encoding="utf-8")
        ready.rename(output)
    print(f"Prepared {len(rows)} unique patches and {sum(counts.values())} training occurrences.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True, help="Ordinary classification_dataset/ containing metadata, train, val and test")
    p.add_argument("--balanced-zip", type=Path, required=True, help="Official CODEBRIM_classification_balanced_dataset.zip")
    p.add_argument("--output", type=Path, required=True, help="New local directory for private derived data")
    args = p.parse_args()
    prepare(args.data_root, args.balanced_zip, args.output)


if __name__ == "__main__":
    main()
