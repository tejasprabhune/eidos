![cover](https://github.com/tejasprabhune/eidos/blob/assets/eidos_cover.png)

# eidos

Gene annotation with foundation models and structured decoding.

# Setup

Install `uv` and `pixi` (`pixi` is a conda replacement/superset):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
curl -fsSL https://pixi.sh/install.sh | bash
```

Inside `/scratch/tejas/gene/`, the code repository exists in `/eidos` and the `pixi`-related parts are in `/biotools`.

To sync up:

```bash
# all are from gene/

# code repo
cd eidos/
uv sync

# pixi envs (can just check if things run)
cd biotools/
pixi run blastp -version # verifies pixi run works
pixi shell # eff same as conda activate, but opens a new shell
		   # with all the correct deps
```

# Data

We can start with the mouse reference genome:

```bash
cd /scratch/tejas/gene/data/raw/genomes/mouse

wget https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/635/GCF_000001635.27_GRCm39/GCF_000001635.27_GRCm39_genomic.fna.gz
wget https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/635/GCF_000001635.27_GRCm39/GCF_000001635.27_GRCm39_genomic.gff.gz

gunzip GCF_000001635.27_GRCm39_genomic.fna.gz
gunzip GCF_000001635.27_GRCm39_genomic.gff.gz

# verify
ls -lh
head -2 GCF_000001635.27_GRCm39_genomic.fna
grep -c ">" GCF_000001635.27_GRCm39_genomic.fna
head -20 GCF_000001635.27_GRCm39_genomic.gff | grep -v "^#"
```

This is just a sanity check, since this works, we now download the data as well.
## Data Formats

#### FASTA (Sequencing)

* Main format for storing sequences. `>` line with name, followed by lines of sequence.

```FASTA
>NC_000067.7 Mus musculus strain C57BL/6J chromosome 1, GRCm39 NNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNN
```

* Filetypes: `.fna, .fa, .fasta`
* ACGT are the bases, N means unknown or unsequenced.
* There are other random ones, but `biopython` and `pyfaidx` handle them for us and we treat them as N.

### GFF3 (Annotations)

* tab-delimited format for gene annotations. Carries our labels

```GFF3
NC_000067.7   BestRefSeq%2CGnomon   gene   3269956   3741733   .   -   .   ID=gene-Xkr4;Dbxref=GeneID:497097,MGI:MGI:3528744;Name=Xkr4;...
```

* `seqid`: which chromosome/contig, matches a FASTA header.
* `source`: who made it, `BestRefSeq` can be trusted more
* `type`: gene, mRNA, exon, etc. Controlled vocab from Sequence Ontology.
* `start/end`: 1-indexed, inclusive.
* `score`
* `strand`: `+/-`, minus strand means we need to reverse-complement when extracting its sequence.
* `phase`: 0, 1, or 2, tells us how many bases to skip at the start of the CDS segment before the next codon begins.

### Parsing GFF3

* Pick longest coding transcript per gene.
* Extract CDS segments in genomic order with phases
* Add per-bp labels on chromosome-level array, one array per strand
* Add error masks, Ns in reference sequence, tiny introns (<= 2bp), and positions in conflict set from overlapping same-strand genes

Label encoding:
* 0 = intergenic
* 1 = CDS phase 0
* 2 = CDS phase 1
* 3 = CDS phase 2
* 4 = intron

Mask encoding:
* 0 = valid, allowed to train
* 1 = masked in loss

## Downloading Data

We use NCBI RefSeq, which contain chromosome-level assemblies with NCBI RefSeq annotations. There are a total of 158 candidates for mammals.

We check against ANNEVO's Supplementary Table 27.
ANNEVO uses:
* Train: 21 species
* Val: 3 species
* Test: 48 species
* Never used: 154 species

Additionally, there are 23 more species on RefSeq not in the table.

**Our Train/Val/Test split**:
* Train: 80 species. Includes all 13 *chromosome-level* assemblies (the other 8 don't have them) + 67 highest-BUSCO species from ANNEVO's "Not used" pool.
* Val: 4 species. Diverse across mammalian superorders and different than ANNEVO
* Test (tier 1): 6 species, a subset of ANNEVO test species
* Test (tier 2): 6 species, completely absent from ANNEVO's table. Used as generalization test.

Use the download script to download and save to `REPO_ROOT/../data/raw/genomes`. If another location is desired, include `--output` with a directory. The default config used is `REPO_ROOT/configs/data/mammals_v1.yaml` (similarly can be modified with `--config`).

Usage:

```bash
uv run python scripts/01_download_species.py --help # see other options
uv run python scripts/01_download_species.py --dry-run # just prints

# download all data according to the above constraints
uv run python scripts/01_download_species.py --split test --workers 4
uv run python scripts/01_download_species.py --split val --workers 4
nohup uv run python scripts/01_download_species.py --split train --workers 6
```

 Each species gets two files (FASTA, GFF3) unzipped.

## Preprocessing Data

This section preprocesses the FASTA and GFF3 files into NPZ files with $(2, \text{chrom}\_\text{len})$ for `labels`, `masks`, and a `meta.json` which contains chromosome names, lengths, and maps to the array indices in the other two NPZ files. The chromosome-level info comes from FASTA and the labels come from the GFF3. Other stats are saved as well in the stats directory.

```bash
uv run python scripts/02_process_all_species.py --split val --workers 1 # test
uv run python scripts/02_process_all_species.py --workers 8 # run all
```
