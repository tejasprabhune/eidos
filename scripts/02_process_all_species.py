"""
Process all species from the mammals_v1.yaml config:
  1. Parse GFF + FASTA into per-nucleotide labels
  2. Save labels + masks as compressed .npz files
  3. Save per-species stats to JSON (for paper figures)

Usage:
    uv run python scripts/02_process_all_species.py
    uv run python scripts/02_process_all_species.py --split test   # only process test species
    uv run python scripts/02_process_all_species.py --workers 4    # parallelize across species

Output structure:
    data/processed/{split}/{species_name}/
        labels.npz    - per-chromosome label arrays (uint8, shape [2, chrom_len])
        masks.npz     - per-chromosome mask arrays (uint8, shape [2, chrom_len])
        meta.json     - chromosome names, lengths, and mapping to array indices

    data/processed/stats/
        {species_name}.json  - per-species parse statistics
        all_species_stats.json - combined stats for all species (paper data)
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

# Add the project root to path so we can import eidos
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from eidos.data.gff_parse import parse_gff_to_labels

# Paths
CONFIG_PATH = REPO_ROOT / "configs" / "data" / "mammals_v1.yaml"
RAW_ROOT = REPO_ROOT.parent / "data" / "raw" / "genomes"
PROCESSED_ROOT = REPO_ROOT.parent / "data" / "processed"
STATS_DIR = PROCESSED_ROOT / "stats"


def find_files(species_dir: Path) -> tuple[Path | None, Path | None]:
    """Find the FASTA and GFF files in a species directory."""
    fna_files = list(species_dir.glob("*.fna"))
    gff_files = list(species_dir.glob("*.gff"))

    # Filter out files that are clearly not what we want
    fna_files = [f for f in fna_files if "_cds_from_" not in f.name and "_rna_from_" not in f.name]

    fna = fna_files[0] if fna_files else None
    gff = gff_files[0] if gff_files else None
    return fna, gff


def get_main_chromosomes(fasta_path: Path) -> list[str]:
    """
    Get the list of main chromosome sequences, filtering out
    unplaced scaffolds and alternate haplotypes.

    RefSeq chromosome-level assemblies use NC_* for main chromosomes
    and NW_*/NT_* for unplaced scaffolds. We keep only NC_* sequences
    plus the mitochondrial sequence (if present).
    """
    from pyfaidx import Fasta

    fa = Fasta(str(fasta_path), sequence_always_upper=True)
    chroms = []
    for name in fa.keys():
        # NC_ = curated genomic molecule (chromosomes)
        # Keep these, skip everything else (NW_, NT_ = scaffolds/contigs)
        if name.startswith("NC_"):
            chroms.append(name)
    fa.close()
    return chroms


def process_one_species(
    species_name: str,
    info: dict,
    raw_root: Path,
    processed_root: Path,
    stats_dir: Path,
) -> tuple[str, bool, str, float]:
    """
    Process a single species end-to-end.
    Returns (species_name, success, message, elapsed_seconds).
    """
    t0 = time.time()
    split = info["data_split"]

    # Check if already processed
    out_dir = processed_root / split / species_name
    if (out_dir / "labels.npz").exists() and (out_dir / "meta.json").exists():
        return (species_name, True, "already processed, skipped", time.time() - t0)

    # Find input files
    species_dir = raw_root / species_name
    if not species_dir.exists():
        return (species_name, False, f"directory not found: {species_dir}", time.time() - t0)

    fasta_path, gff_path = find_files(species_dir)
    if not fasta_path:
        return (species_name, False, "no .fna file found", time.time() - t0)
    if not gff_path:
        return (species_name, False, "no .gff file found", time.time() - t0)

    # Get main chromosomes (filter out scaffolds)
    try:
        chromosomes = get_main_chromosomes(fasta_path)
    except Exception as e:
        return (species_name, False, f"failed to index FASTA: {e}", time.time() - t0)

    if not chromosomes:
        return (species_name, False, "no NC_ chromosomes found", time.time() - t0)

    # Parse GFF to labels
    try:
        labels_by_chrom, stats = parse_gff_to_labels(
            gff_path=str(gff_path),
            fasta_path=str(fasta_path),
            species=species_name,
            chromosomes=chromosomes,
        )
    except Exception as e:
        tb = traceback.format_exc()
        return (species_name, False, f"parse failed: {e}\n{tb}", time.time() - t0)

    # Save labels and masks as compressed numpy arrays
    out_dir.mkdir(parents=True, exist_ok=True)

    label_arrays = {}
    mask_arrays = {}
    meta = {
        "species": species_name,
        "split": split,
        "chromosomes": {},
    }

    for chrom_name, cl in labels_by_chrom.items():
        label_arrays[chrom_name] = cl.labels
        mask_arrays[chrom_name] = cl.mask
        meta["chromosomes"][chrom_name] = {
            "length": cl.length,
        }

    np.savez_compressed(str(out_dir / "labels.npz"), **label_arrays)
    np.savez_compressed(str(out_dir / "masks.npz"), **mask_arrays)

    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # Save stats
    stats_dir.mkdir(parents=True, exist_ok=True)
    stats_dict = {
        "species": stats.species,
        "total_genes": stats.total_genes,
        "protein_coding_genes": stats.protein_coding_genes,
        "genes_with_cds": stats.genes_with_cds,
        "skipped_no_cds": stats.skipped_no_cds,
        "skipped_bad_cds": stats.skipped_bad_cds,
        "same_strand_conflicts": stats.same_strand_conflicts,
        "total_cds_bp": stats.total_cds_bp,
        "total_intron_bp": stats.total_intron_bp,
        "total_intergenic_bp": stats.total_intergenic_bp,
        "total_masked_bp": stats.total_masked_bp,
        "n_bases_masked": stats.n_bases_masked,
        "short_introns_masked": stats.short_introns_masked,
        "n_chromosomes": len(chromosomes),
        "chromosome_lengths": stats.chromosome_lengths,
        "split": split,
    }

    # Compute percentages for easy reference
    total_valid = stats.total_cds_bp + stats.total_intron_bp + stats.total_intergenic_bp
    if total_valid > 0:
        stats_dict["pct_cds"] = round(100 * stats.total_cds_bp / total_valid, 3)
        stats_dict["pct_intron"] = round(100 * stats.total_intron_bp / total_valid, 3)
        stats_dict["pct_intergenic"] = round(100 * stats.total_intergenic_bp / total_valid, 3)

    with open(stats_dir / f"{species_name}.json", "w") as f:
        json.dump(stats_dict, f, indent=2)

    elapsed = time.time() - t0
    msg = (
        f"done in {elapsed:.0f}s: {len(chromosomes)} chroms, "
        f"{stats.genes_with_cds} genes, "
        f"CDS {stats_dict.get('pct_cds', '?')}%, "
        f"intron {stats_dict.get('pct_intron', '?')}%"
    )
    return (species_name, True, msg, elapsed)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Process all species GFF/FASTA to labels")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    parser.add_argument("--output", type=Path, default=PROCESSED_ROOT)
    parser.add_argument("--split", type=str, default=None, choices=["train", "val", "test"])
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of parallel workers. >1 uses multiprocessing.")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    species_dict = config["species"]
    if args.split:
        species_dict = {k: v for k, v in species_dict.items() if v.get("data_split") == args.split}

    total = len(species_dict)
    stats_dir = args.output / "stats"

    print(f"Processing {total} species (workers={args.workers})")
    print(f"  Raw data: {args.raw_root}")
    print(f"  Output:   {args.output}")
    print(f"  Stats:    {stats_dir}")
    print()

    succeeded = 0
    failed = 0
    skipped = 0
    all_stats = {}

    if args.workers <= 1:
        # Sequential processing
        for i, (name, info) in enumerate(species_dict.items(), 1):
            print(f"[{i}/{total}] {name}...", flush=True)
            name, success, msg, _elapsed = process_one_species(
                name, info, args.raw_root, args.output, stats_dir
            )
            status = "[OK]" if success else "[FAIL]"
            if "skipped" in msg:
                skipped += 1
            elif success:
                succeeded += 1
            else:
                failed += 1
            print(f"  {status} {name}: {msg}", flush=True)

            # Load stats if they were saved
            stats_file = stats_dir / f"{name}.json"
            if stats_file.exists():
                with open(stats_file) as f:
                    all_stats[name] = json.load(f)
    else:
        # Parallel processing
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(
                    process_one_species, name, info, args.raw_root, args.output, stats_dir
                ): name
                for name, info in species_dict.items()
            }

            for future in as_completed(futures):
                name, success, msg, _elapsed = future.result()
                status = "[OK]" if success else "[FAIL]"
                if "skipped" in msg:
                    skipped += 1
                elif success:
                    succeeded += 1
                else:
                    failed += 1
                print(f"  {status} {name}: {msg}", flush=True)

                stats_file = stats_dir / f"{name}.json"
                if stats_file.exists():
                    with open(stats_file) as f:
                        all_stats[name] = json.load(f)

    # Save combined stats
    with open(stats_dir / "all_species_stats.json", "w") as f:
        json.dump(all_stats, f, indent=2)

    print()
    print(f"Done: {succeeded} processed, {skipped} skipped, {failed} failed")
    print(f"Combined stats saved to: {stats_dir / 'all_species_stats.json'}")

    if failed > 0:
        print("\nFailed species:")
        for name, info in species_dict.items():
            out_dir = args.output / info["data_split"] / name
            if not (out_dir / "labels.npz").exists():
                print(f"  - {name}")
        sys.exit(1)


if __name__ == "__main__":
    main()
