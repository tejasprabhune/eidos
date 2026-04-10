"""
Parse a RefSeq GFF3 file and build per-nucleotide training labels
using the ANNEVO label scheme.

Label classes (uint8):
    0 = intergenic
    1 = CDS phase 0 (first base of this position is the start of a codon)
    2 = CDS phase 1 (first base is the middle of a codon)
    3 = CDS phase 2 (first base is the end of a codon)
    4 = intron

Error mask (uint8):
    0 = valid position, include in loss
    1 = masked, exclude from loss
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pyranges as pr
from pyfaidx import Fasta


LABEL_INTERGENIC = np.uint8(0)
LABEL_CDS0 = np.uint8(1)
LABEL_CDS1 = np.uint8(2)
LABEL_CDS2 = np.uint8(3)
LABEL_INTRON = np.uint8(4)
N_CLASSES = 5

STRAND_PLUS = 0
STRAND_MINUS = 1

MIN_INTRON_LENGTH = 3  # anything 2 bp or shorter is masked (ANNEVO rule)


@dataclass
class ParseStats:
    """Summary statistics for sanity checks"""

    species: str
    total_genes: int = 0
    protein_coding_genes: int = 0
    genes_with_cds: int = 0
    skipped_no_cds: int = 0
    skipped_bad_cds: int = 0
    same_strand_conflicts: int = 0
    total_cds_bp: int = 0
    total_intron_bp: int = 0
    total_intergenic_bp: int = 0
    total_masked_bp: int = 0
    n_bases_masked: int = 0
    short_introns_masked: int = 0
    chromosome_lengths: dict[str, int] = field(default_factory=dict)

    def summary_str(self) -> str:
        total = sum(self.chromosome_lengths.values()) * 2  # both strands

        if total == 0:
            return f"[{self.species}] no data"

        cds_pct = 100 * self.total_cds_bp / total
        intron_pct = 100 * self.total_intron_bp / total
        intergenic_pct = 100 * self.total_intergenic_bp / total
        masked_pct = 100 * self.total_masked_bp / total

        return (
            f"[{self.species}]\n"
            f"  genes: {self.total_genes} total, "
            f"{self.protein_coding_genes} protein-coding, "
            f"{self.genes_with_cds} with usable CDS\n"
            f"  skipped: {self.skipped_no_cds} no CDS, "
            f"{self.skipped_bad_cds} bad CDS, "
            f"{self.same_strand_conflicts} same-strand conflicts\n"
            f"  chromosomes: {len(self.chromosome_lengths)}, "
            f"total positions (both strands): {total:,}\n"
            f"  label distribution:\n"
            f"    intergenic: {intergenic_pct:5.2f}%  ({self.total_intergenic_bp:>12,})\n"
            f"    CDS:        {cds_pct:5.2f}%  ({self.total_cds_bp:>12,})\n"
            f"    intron:     {intron_pct:5.2f}%  ({self.total_intron_bp:>12,})\n"
            f"  masked: {masked_pct:5.2f}% "
            f"(Ns: {self.n_bases_masked:,}, "
            f"short introns: {self.short_introns_masked:,})"
        )


@dataclass
class ChromosomeLabels:
    """Per-chromosome labels and mask, for both strands."""

    chrom: str
    length: int
    # Shape: [2, length] where axis 0 is strand (0=+, 1=-)
    labels: np.ndarray  # uint8
    mask: np.ndarray  # uint8


def _pick_longest_cds_transcript(
    mrna_ids: list[str], cds_by_mrna: dict[str, pr.PyRanges]
) -> str | None:
    """Given a list of mRNA IDs for one gene, return the ID with the most CDS bp."""
    best_id = None
    best_len = -1
    for mrna_id in mrna_ids:
        cds = cds_by_mrna.get(mrna_id)
        if cds is None or len(cds) == 0:
            continue
        total = (cds.End - cds.Start).sum()
        if total > best_len:
            best_len = total
            best_id = mrna_id
    return best_id


def _paint_cds_with_phase(
    labels: np.ndarray,
    mask: np.ndarray,
    cds_df,  # pandas DataFrame with Start, End, Frame columns, genomic order
    strand_idx: int,
    stats: ParseStats,
) -> None:
    """
    Paint CDS_phaseN labels onto the chromosome array for one transcript.

    GFF `phase` means CDS phase 0, 1, 2. Translate to per-position phase labels
    by walking and cycling through phases. 

    Modifies labels and masks in place
    """
    # Sort segments in transcription order (5' to 3' of the mRNA)
    # For + strand, that's ascending Start.
    # For - strand, that's descending Start (we're reading right-to-left).
    segments = cds_df.sort_values("Start", ascending=(strand_idx == STRAND_PLUS))

    for _, seg in segments.iterrows():
        start = int(seg.Start)
        end = int(seg.End)
        phase = int(seg.Frame) if seg.Frame != "." else 0
        length = end - start

        if length == 0:
            continue

        # Sanity: a CDS segment shouldn't be so broken that phase is meaningless
        if phase not in (0, 1, 2):
            mask[strand_idx, start:end] = 1
            stats.skipped_bad_cds += 1
            continue

        # GFF convention: phase = bases to skip before next codon starts
        # phase 0 means this is codon start (0)
        # phase 1 means next codon starts 1 base after, so this is last (2)
        # phase 2 means next codon starts 2 bases after, so this is middle (1)
        first_label_offset = {0: 0, 1: 2, 2: 1}[phase]

        # Generate the cyclic phase pattern starting from first_label_offset
        pattern = np.arange(length, dtype=np.int64)
        phase_labels = ((pattern + first_label_offset) % 3).astype(np.uint8) + 1
        # +1 because LABEL_CDS0=1, LABEL_CDS1=2, LABEL_CDS2=3

        # minus strand has high --> low coordinates, we need to flip the label pattern
        if strand_idx == STRAND_MINUS:
            phase_labels = phase_labels[::-1]

        labels[strand_idx, start:end] = phase_labels


def _paint_introns(
    labels: np.ndarray,
    mask: np.ndarray,
    cds_df,
    strand_idx: int,
    stats: ParseStats,
) -> None:
    """
    Paint intron labels in the gaps between CDS segments of one transcript.

    Introns are implicit in GFF3 - they're the gaps between consecutive
    exons. We compute them by sorting CDS segments in genomic order and filling gaps.

    We intentionally compute gaps between CDS segments, not exons. This
    means 5'/3' UTR regions don't contribute introns to our labels, which
    matches ANNEVO's treatment (they drop UTR entirely).
    """
    segments = cds_df.sort_values("Start")
    starts = segments.Start.values
    ends = segments.End.values

    for i in range(len(starts) - 1):
        gap_start = int(ends[i])
        gap_end = int(starts[i + 1])
        length = gap_end - gap_start

        if length < MIN_INTRON_LENGTH:
            # Biologically implausible, mask it
            mask[strand_idx, gap_start:gap_end] = 1
            stats.short_introns_masked += length
            continue

        # Only paint intron where it's not already something else
        # (shouldn't happen inside a single transcript but defensive)
        region = labels[strand_idx, gap_start:gap_end]
        write_mask = region == LABEL_INTERGENIC
        region[write_mask] = LABEL_INTRON
        labels[strand_idx, gap_start:gap_end] = region
        stats.total_intron_bp += int(write_mask.sum())


def parse_gff_to_labels(
    gff_path: str | Path,
    fasta_path: str | Path,
    species: str,
    chromosomes: Iterable[str] | None = None,
) -> tuple[dict[str, ChromosomeLabels], ParseStats]:
    """
    Parse a GFF3 file + matching FASTA into per-nucleotide labels.

    Parameters
    ----------
    gff_path : path to GFF3 file
    fasta_path : path to FASTA (indexed, .fai will be built if missing)
    species : identifier for stats/logging
    chromosomes : if given, only process these sequence names.
                  If None, process all sequences present in both files.

    Returns
    -------
    labels_by_chrom : dict mapping chrom name to ChromosomeLabels
    stats : ParseStats with summary counts
    """
    gff_path = Path(gff_path)
    fasta_path = Path(fasta_path)
    stats = ParseStats(species=species)

    # load fasta
    fasta = Fasta(str(fasta_path), sequence_always_upper=True)
    all_chroms = list(fasta.keys())
    if chromosomes is not None:
        chrom_set = set(chromosomes)
        use_chroms = [c for c in all_chroms if c in chrom_set]
    else:
        use_chroms = all_chroms

    chrom_lengths = {c: len(fasta[c]) for c in use_chroms}
    stats.chromosome_lengths = chrom_lengths

    print(f"[{species}] reading GFF annotations...")
    gr = pr.read_gff3(str(gff_path))
    df = gr.df

    # Filter to the feature types we care about
    # GFF3 uses these values in the Feature column
    want_features = {"gene", "mRNA", "CDS"}
    df = df[df.Feature.isin(want_features)].copy()

    # Filter to our chromosomes of interest
    df = df[df.Chromosome.isin(use_chroms)].copy()

    # Protein-coding filter on genes (the attributes are parsed into columns)
    # RefSeq stores biotype in the "gene_biotype" attribute
    gene_df = df[df.Feature == "gene"].copy()
    stats.total_genes = len(gene_df)
    if "gene_biotype" in gene_df.columns:
        pc_genes = gene_df[gene_df.gene_biotype == "protein_coding"]
    else:
        # Fallback: if gene_biotype column isn't present, use all genes
        # (some older GFFs store biotype differently)
        pc_genes = gene_df
    stats.protein_coding_genes = len(pc_genes)
    pc_gene_ids = set(pc_genes.ID.values)

    # Filter mRNAs to those whose parent is a protein-coding gene
    mrna_df = df[df.Feature == "mRNA"].copy()
    mrna_df = mrna_df[mrna_df.Parent.isin(pc_gene_ids)]

    # Filter CDS to those whose parent is a kept mRNA
    mrna_ids_set = set(mrna_df.ID.values)
    cds_df = df[df.Feature == "CDS"].copy()
    cds_df = cds_df[cds_df.Parent.isin(mrna_ids_set)]

    # Group CDS by mRNA for fast lookup
    cds_by_mrna = dict(list(cds_df.groupby("Parent")))

    # Group mRNAs by gene for transcript selection
    mrnas_by_gene: dict[str, list[str]] = {}
    for _, row in mrna_df.iterrows():
        mrnas_by_gene.setdefault(row.Parent, []).append(row.ID)

    # Initialize label arrays
    labels_by_chrom: dict[str, ChromosomeLabels] = {}
    for chrom, length in chrom_lengths.items():
        labels = np.zeros((2, length), dtype=np.uint8)  # starts as intergenic
        mask = np.zeros((2, length), dtype=np.uint8)  # starts as valid
        labels_by_chrom[chrom] = ChromosomeLabels(
            chrom=chrom, length=length, labels=labels, mask=mask
        )

    # Paint N bases into the mask
    print(f"[{species}] masking N bases in reference sequence...")
    for chrom in use_chroms:
        seq = str(fasta[chrom][:]).upper()
        n_positions = np.frombuffer(seq.encode("ascii"), dtype=np.uint8) == ord("N")
        cl = labels_by_chrom[chrom]
        cl.mask[STRAND_PLUS] |= n_positions
        cl.mask[STRAND_MINUS] |= n_positions
        stats.n_bases_masked += int(n_positions.sum())

    # Walk each protein-coding gene, pick a transcript, paint labels
    print(f"[{species}] painting labels for {len(pc_genes)} protein-coding genes...")
    # Track which positions have been claimed by which gene for conflict detection
    claim_by_strand: dict[tuple[str, int], np.ndarray] = {}
    for chrom, length in chrom_lengths.items():
        for strand in (STRAND_PLUS, STRAND_MINUS):
            claim_by_strand[(chrom, strand)] = np.zeros(length, dtype=bool)

    for _, gene_row in pc_genes.iterrows():
        gene_id = gene_row.ID
        chrom = gene_row.Chromosome
        if chrom not in labels_by_chrom:
            continue

        strand_str = gene_row.Strand
        strand_idx = STRAND_PLUS if strand_str == "+" else STRAND_MINUS

        mrna_ids = mrnas_by_gene.get(gene_id, [])
        best_mrna_id = _pick_longest_cds_transcript(mrna_ids, cds_by_mrna)
        if best_mrna_id is None:
            stats.skipped_no_cds += 1
            continue

        best_cds = cds_by_mrna[best_mrna_id]
        if len(best_cds) == 0:
            stats.skipped_no_cds += 1
            continue

        cl = labels_by_chrom[chrom]

        # Check for same-strand overlap with already-claimed positions
        gene_start = int(gene_row.Start)
        gene_end = int(gene_row.End)
        claimed = claim_by_strand[(chrom, strand_idx)]
        if claimed[gene_start:gene_end].any():
            # Conflict - mask this gene entirely and count it
            cl.mask[strand_idx, gene_start:gene_end] = 1
            stats.same_strand_conflicts += 1
            continue

        # Paint CDS with phase, then introns, then mark as claimed
        _paint_cds_with_phase(cl.labels, cl.mask, best_cds, strand_idx, stats)
        _paint_introns(cl.labels, cl.mask, best_cds, strand_idx, stats)
        claimed[gene_start:gene_end] = True
        stats.genes_with_cds += 1

    # Final stats sweep
    print(f"[{species}] computing final statistics...")
    for cl in labels_by_chrom.values():
        valid = cl.mask == 0
        lab = cl.labels
        # Count only valid positions
        stats.total_intergenic_bp += int(
            ((lab == LABEL_INTERGENIC) & valid).sum()
        )
        stats.total_cds_bp += int(
            (((lab >= LABEL_CDS0) & (lab <= LABEL_CDS2)) & valid).sum()
        )
        # intron_bp is already accumulated in paint_introns but let's recount
        # to include both strands correctly
        stats.total_masked_bp += int((cl.mask == 1).sum())
    # Recompute intron count from the final arrays to be safe
    stats.total_intron_bp = sum(
        int(((cl.labels == LABEL_INTRON) & (cl.mask == 0)).sum())
        for cl in labels_by_chrom.values()
    )

    return labels_by_chrom, stats
