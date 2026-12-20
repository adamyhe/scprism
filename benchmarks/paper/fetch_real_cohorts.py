#!/usr/bin/env python3
"""Reproducibly fetch open-access GTEx v8 + Eraslan snRNA-seq and TCGA-BRCA + Wu 2021 datasets.

All downloads are public open-access resources (no dbGaP credentials required) and
are saved under ``data/real_benchmarks/`` (gitignored) alongside a SHA-256 manifest.

Usage
-----
    python benchmarks/paper/fetch_real_cohorts.py --dataset all
    python benchmarks/paper/fetch_real_cohorts.py --dataset gtex --data-dir data/real_benchmarks
    python benchmarks/paper/fetch_real_cohorts.py --dataset brca --data-dir data/real_benchmarks
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "real_benchmarks"

DATASETS: dict[str, list[dict[str, str]]] = {
    "gtex": [
        {
            "relpath": "gtex/GTEx_8_tissues_snRNAseq_atlas_071421.public_obs.h5ad",
            "url": (
                "https://storage.googleapis.com/adult-gtex/single-cell/v9/"
                "snrna-seq-data/GTEx_8_tissues_snRNAseq_atlas_071421.public_obs.h5ad"
            ),
            "description": (
                "Eraslan et al. (Science 2022) GTEx 8-tissue snRNA-seq atlas (209,126 nuclei)"
            ),
        },
        {
            "relpath": "gtex/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_reads.gct.gz",
            "url": (
                "https://storage.googleapis.com/adult-gtex/bulk-gex/v8/rna-seq/"
                "GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_reads.gct.gz"
            ),
            "description": "GTEx v8 bulk RNA-seq gene read counts (17,382 samples)",
        },
        {
            "relpath": "gtex/GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt",
            "url": (
                "https://storage.googleapis.com/adult-gtex/annotations/v8/metadata-files/"
                "GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt"
            ),
            "description": "GTEx v8 sample tissue annotations (SMTS / SMTSD)",
        },
    ],
    "brca": [
        {
            "relpath": "brca/GSE176078_Wu_etal_2021_BRCA_scRNASeq.tar.gz",
            "url": (
                "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE176nnn/GSE176078/suppl/"
                "GSE176078_Wu_etal_2021_BRCA_scRNASeq.tar.gz"
            ),
            "description": (
                "Wu et al. (Nat. Genet. 2021, GSE176078) breast cancer scRNA-seq atlas "
                "(100,064 cells)"
            ),
            "extract_dir": "brca",
            "extracted_marker": "brca/Wu_etal_2021_BRCA_scRNASeq/count_matrix_sparse.mtx",
        },
        {
            "relpath": "brca/TCGA-BRCA.star_counts.tsv.gz",
            "url": "https://gdc.xenahubs.net/download/TCGA-BRCA.star_counts.tsv.gz",
            "description": "TCGA-BRCA GDC STAR gene counts (log2(count+1) via UCSC Xena)",
        },
        {
            "relpath": "brca/gencode.v36.probemap.tsv",
            "url": "https://gdc.xenahubs.net/download/gencode.v36.annotation.gtf.gene.probemap",
            "description": "GENCODE v36 Ensembl ID to HGNC gene symbol map (UCSC Xena)",
        },
        {
            "relpath": "brca/TCGASubtype.20170308.tsv.gz",
            "url": "https://pancanatlas.xenahubs.net/download/TCGASubtype.20170308.tsv.gz",
            "description": "TCGA PanCanAtlas molecular subtypes including PAM50 (UCSC Xena)",
        },
        {
            "relpath": "brca/BRCA_clinicalMatrix.tsv",
            "url": "https://tcga.xenahubs.net/download/TCGA.BRCA.sampleMap/BRCA_clinicalMatrix",
            "description": "TCGA-BRCA clinical metadata (UCSC Xena)",
        },
        {
            "relpath": "brca/TCGA_mastercalls.abs_tables_JSedit.fixed.txt",
            "url": "https://api.gdc.cancer.gov/data/4f277128-f793-4354-a13d-30cc7fe9f6b5",
            "description": (
                "TCGA PanCanAtlas DNA-derived ABSOLUTE tumor purity and ploidy calls (NCI GDC)"
            ),
        },
    ],
}


def _sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "scprism-benchmark/0.4"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dst)


def fetch(
    dataset: str, data_dir: Path, *, force: bool = False, verify_hash: bool = True
) -> dict[str, Any]:
    keys = ["gtex", "brca"] if dataset == "all" else [dataset]
    manifest: dict[str, Any] = {
        "updated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "data_dir": str(data_dir),
        "files": {},
    }
    manifest_path = data_dir / "manifest.json"
    if manifest_path.exists():
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(prev.get("files"), dict):
                manifest["files"].update(prev["files"])
        except Exception:
            pass

    for key in keys:
        for spec in DATASETS[key]:
            rel = spec["relpath"]
            dst = data_dir / rel
            if force or not dst.exists() or dst.stat().st_size == 0:
                print(f"[fetch] Downloading {rel} ...")
                _download(spec["url"], dst)
            else:
                print(f"[fetch] Exists ({dst.stat().st_size / 1e6:.1f} MB): {rel}")

            if "extract_dir" in spec:
                marker = data_dir / spec["extracted_marker"]
                if force or not marker.exists():
                    print(f"[fetch] Extracting {rel} ...")
                    with tarfile.open(dst, "r:gz") as tf:
                        tf.extractall(path=data_dir / spec["extract_dir"], filter="data")

            entry: dict[str, Any] = {
                "dataset": key,
                "url": spec["url"],
                "description": spec["description"],
                "size_bytes": dst.stat().st_size,
            }
            if verify_hash:
                prev_entry = manifest["files"].get(rel, {})
                if prev_entry.get("size_bytes") == entry["size_bytes"] and prev_entry.get("sha256"):
                    entry["sha256"] = prev_entry["sha256"]
                else:
                    print(f"[fetch] Hashing {rel} ...")
                    entry["sha256"] = _sha256(dst)
            manifest["files"][rel] = entry

    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[fetch] Wrote manifest to {manifest_path}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch real-cohort public benchmark datasets")
    parser.add_argument("--dataset", choices=["all", "gtex", "brca"], default="all")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--force", action="store_true", help="Re-download and re-extract existing files"
    )
    parser.add_argument("--skip-hash", action="store_true", help="Skip SHA-256 verification")
    args = parser.parse_args()
    fetch(args.dataset, args.data_dir, force=args.force, verify_hash=not args.skip_hash)


if __name__ == "__main__":
    main()
