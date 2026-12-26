"""Acquire and validate the specific DETR release and COCO validation files."""

from project import (
    RUNTIME,
    REV,
    SOURCE,
    WEIGHTS,
    WEIGHT_HASH,
    RESULTS,
    COCO,
    ANNOTATIONS,
    log,
    digest,
    save_json,
    load_metadata,
    timestamp,
    require,
)
import argparse
import shutil
import urllib.request
import zipfile

BUCKET = "https://s3.amazonaws.com/images.cocodataset.org/"
ZIPS = RUNTIME / "downloads"
# File sizes and SHA-256 values of the inputs used for this experiment.
ASSETS = {
    "source": (
        "https://codeload.github.com/facebookresearch/detr/zip/" + REV,
        ZIPS / "detr-source.zip",
        247522,
        "575dc179366d6c97f8d870d008915d8e970052b28b0a11ae7b0df40a7cc698bf",
    ),
    "weight": (
        "https://dl.fbaipublicfiles.com/detr/" + WEIGHTS.name,
        WEIGHTS,
        166618694,
        WEIGHT_HASH,
    ),
    "annotation": (
        BUCKET + "annotations/annotations_trainval2017.zip",
        ZIPS / "annotations_trainval2017.zip",
        252907541,
        "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268",
    ),
    "images": (
        BUCKET + "zips/val2017.zip",
        ZIPS / "val2017.zip",
        815585330,
        "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05",
    ),
}


def fetch(key, local):
    url, dest, size, expected = ASSETS[key]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        require(not local, f"Missing {dest.name}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        log(f"Downloading {dest.name} ({size:,} bytes)")
        with urllib.request.urlopen(url, timeout=180) as src, tmp.open("wb") as f:
            shutil.copyfileobj(src, f, 1024 * 1024)
        require(
            tmp.stat().st_size == size and (not expected or digest(tmp) == expected),
            f"Integrity check failed: {dest.name}",
        )
        tmp.replace(dest)
    require(dest.stat().st_size == size, f"Unexpected file length: {dest.name}")
    sha = digest(dest)
    require(not expected or expected == sha, f"Unexpected SHA-256: {dest.name}")
    log(f"{dest.name:<32} {size:>12,} B  SHA256 {sha[:16]}")
    return {"name": dest.name, "url": url, "bytes": size, "sha256": sha}


def safe_extract(z, name, dest):
    member = z.getinfo(name)
    path = (dest / name).resolve()
    require(path.is_relative_to(dest.resolve()), "Archive path escapes runtime directory")
    if member.is_dir():
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with z.open(member) as reader, path.open("wb") as writer:
        shutil.copyfileobj(reader, writer, 1024 * 1024)


def extract_sources():
    with zipfile.ZipFile(ASSETS["source"][1]) as z:
        for name in z.namelist():
            require(name.startswith(SOURCE.name + "/"), "Invalid source archive")
            safe_extract(z, name, SOURCE.parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="Use already downloaded files only")
    parser.add_argument("--model-only", action="store_true", help="Download code and weights only")
    parser.add_argument(
        "--metadata-only", action="store_true", help="Do not unpack validation images"
    )
    opt = parser.parse_args()
    meta = {k: fetch(k, opt.local) for k in ("source", "weight")}
    extract_sources()
    if opt.model_only:
        save_json(RESULTS / "model_sources.json", meta)
        return
    meta["annotation"] = fetch("annotation", opt.local)
    with zipfile.ZipFile(ASSETS["annotation"][1]) as z:
        safe_extract(z, "annotations/instances_val2017.json", COCO)
    ann, images, cats = load_metadata()
    info = {
        "files": meta,
        "annotation_sha256": digest(ANNOTATIONS),
        "n_images": len(images),
        "n_classes": len(cats),
        "n_annotations": len(ann["annotations"]),
        "crowd": sum(int(a["iscrowd"]) for a in ann["annotations"]),
    }
    log(
        f"val2017: {len(images):,} images, {len(cats)} categories, "
        f"{info['n_annotations']:,} annotations including {info['crowd']} crowd regions"
    )
    if opt.metadata_only:
        save_json(RESULTS / "metadata.json", info)
        return
    meta["images"] = fetch("images", opt.local)
    from PIL import Image

    with zipfile.ZipFile(ASSETS["images"][1]) as z:
        names = set(z.namelist())
        for i, entry in enumerate(images.values(), 1):
            name = "val2017/" + entry["file_name"]
            require(name in names, f"Missing COCO image: {name}")
            safe_extract(z, name, COCO)
            with Image.open(COCO / name) as image:
                require(image.size == (entry["width"], entry["height"]), f"Image size: {name}")
                image.verify()
            if i % 1000 == 0:
                log(f"Extracted, CRC checked and size verified: {i:,} / {len(images):,}")
    info["verified_at"] = timestamp()
    save_json(RESULTS / "inputs.json", info)
    log("Validation split ready. No training images are used.")


if __name__ == "__main__":
    main()
