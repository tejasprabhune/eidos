"""
Download genome FASTA and GFF3 annotation files for all species
defined in the mammals_v1.yaml confi.

Usage:
    uv run python scripts/01_download_species.py
    uv run python scripts/01_download_species.py --workers 8
    uv run python scripts/01_download_species.py --split test  # download only test species
    uv run python scripts/01_download_species.py --dry-run     # just print what would be downloaded

Each species gets two files:
    data/raw/genomes/{species_name}/{accession}_genomic.fna.gz -> decompressed to .fna
    data/raw/genomes/{species_name}/{accession}_genomic.gff.gz -> decompressed to .gff

The script is idempotent: if decompressed files already exist, they are skipped.
"""

from __future__ import annotations

import gzip
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

# Paths
REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "data" / "mammals_v1.yaml"
DATA_ROOT = REPO_ROOT.parent / "data" / "raw" / "genomes"


def load_config(config_path: Path) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def download_species(
    species_name: str,
    info: dict,
    data_root: Path,
    dry_run: bool = False,
) -> tuple[str, bool, str]:
    """
    Download and decompress genome + GFF for one species.
    
    Instead of constructing filenames, we list the FTP directory
    and find the actual _genomic.fna.gz and _genomic.gff.gz files,
    since NCBI naming is inconsistent.

    Returns (species_name, success, message).
    """
    ftp_base = info["ftp"].rstrip("/") + "/"

    species_dir = data_root / species_name
    species_dir.mkdir(parents=True, exist_ok=True)

    # Check if already done (look for any .fna and .gff file)
    existing_fna = list(species_dir.glob("*.fna"))
    existing_gff = list(species_dir.glob("*.gff"))
    if existing_fna and existing_gff:
        if dry_run:
            return (species_name, True, "SKIP (exists)")
        return (species_name, True, "already exists, skipped")

    # List the FTP directory to find actual filenames
    try:
        result = subprocess.run(
            ["wget", "-q", "-O", "-", ftp_base],
            capture_output=True, text=True, timeout=60,
        )
        if result.returncode != 0:
            # Try curl as fallback
            result = subprocess.run(
                ["curl", "-sL", ftp_base],
                capture_output=True, text=True, timeout=60,
            )
        listing = result.stdout
    except Exception as e:
        return (species_name, False, f"failed to list directory: {e}")

    # Parse the directory listing to find our two files
    # We want: *_genomic.fna.gz (but NOT *_cds_from_genomic* or *_rna_from_genomic*)
    #      and: *_genomic.gff.gz
    import re
    all_links = re.findall(r'href="([^"]+)"', listing)

    fna_file = None
    gff_file = None
    for link in all_links:
        if link.endswith("_genomic.fna.gz") and "_from_genomic" not in link:
            fna_file = link
        elif link.endswith("_genomic.gff.gz"):
            gff_file = link

    if not fna_file or not gff_file:
        return (species_name, False, f"could not find files in directory listing (found links: {len(all_links)})")

    if dry_run:
        return (species_name, True, f"FNA: {fna_file}, GFF: {gff_file}")

    errors = []
    for filename in [fna_file, gff_file]:
        url = ftp_base + filename
        gz_path = species_dir / filename
        out_path = species_dir / filename.replace(".gz", "")

        if out_path.exists():
            continue

        # Download
        try:
            ret = subprocess.run(
                ["wget", "-q", "--show-progress", "-O", str(gz_path), url],
                capture_output=False, timeout=3600,
            )
            if ret.returncode != 0:
                errors.append(f"wget failed for {url}")
                continue
        except subprocess.TimeoutExpired:
            errors.append(f"timeout downloading {url}")
            continue
        except FileNotFoundError:
            try:
                ret = subprocess.run(
                    ["curl", "-sL", "-o", str(gz_path), url],
                    capture_output=False, timeout=3600,
                )
                if ret.returncode != 0:
                    errors.append(f"curl failed for {url}")
                    continue
            except Exception as e:
                errors.append(f"download failed: {e}")
                continue

        # Decompress
        try:
            with gzip.open(str(gz_path), "rb") as f_in:
                with open(str(out_path), "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)
            gz_path.unlink()
        except Exception as e:
            errors.append(f"decompress failed for {gz_path}: {e}")
            if out_path.exists():
                out_path.unlink()

    if errors:
        return (species_name, False, "; ".join(errors))
    return (species_name, True, "downloaded and decompressed")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Download species genomes from RefSeq")
    parser.add_argument(
        "--config", type=Path, default=CONFIG_PATH, help="Path to species YAML config"
    )
    parser.add_argument(
        "--output", type=Path, default=DATA_ROOT, help="Output directory for raw genomes"
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Number of parallel downloads"
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        choices=["train", "val", "test"],
        help="Only download species from this split",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print what would be downloaded without downloading"
    )
    args = parser.parse_args()

    config = load_config(args.config)
    species_dict = config["species"]

    # Filter by split if requested
    if args.split:
        species_dict = {
            k: v
            for k, v in species_dict.items()
            if v.get("data_split") == args.split
        }

    total = len(species_dict)
    print(f"{'[DRY RUN] ' if args.dry_run else ''}Downloading {total} species")
    print(f"  Output: {args.output}")
    print(f"  Workers: {args.workers}")
    print()

    succeeded = 0
    failed = 0
    skipped = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                download_species, name, info, args.output, args.dry_run
            ): name
            for name, info in species_dict.items()
        }

        for future in as_completed(futures):
            name, success, msg = future.result()
            status = "[OK]" if success else "[FAIL]"
            if "skipped" in msg:
                skipped += 1
            elif success:
                succeeded += 1
            else:
                failed += 1
            print(f"  {status} {name}: {msg}")

    print()
    print(f"Done: {succeeded} downloaded, {skipped} skipped, {failed} failed")
    if failed > 0:
        print("Re-run the script to retry failed downloads (idempotent)")
        sys.exit(1)


if __name__ == "__main__":
    main()
