# 🧬 Finddel: Long InDel Detection in Metagenomes from Long Reads

[![License](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#)
[![Platform](https://img.shields.io/badge/Platform-Linux-lightgrey.svg)](#)
[![Reads](https://img.shields.io/badge/Reads-PacBio%20HiFi%20%7C%20Nanopore%20R10.4.1-yellow.svg)](#)
[![Output](https://img.shields.io/badge/Output-VCF%204.2-orange.svg)](#)

**Finddel** is a software package for detecting long insertions, deletions, and replacements in the genomes of a **long-read metagenome**. Insertions longer than the reads, which no alignment shows, are assembled from the raw reads until the two sides of the breakpoint meet. 

### Table of contents

- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Detailed Usage](#-detailed-usage)
- [Command-line options](#-command-line-options)
- [Output Files](#-output-files)
- [Notes](#notes)
- [Citation](#-citation)
- [Getting Help](#-getting-help)

---

## 🧩 Installation

### Install from source

```bash
git clone https://github.com/banfieldlab/Finddel.git
cd Finddel/
conda env create -n finddel -f env.yml
conda activate finddel
pip install .
```

### Verify installation

Test that the command-line entry point is available:

```bash
finddel --help
```

Run the bundled test dataset with a single command, from the repository root:

```bash
bash example/run_example.sh
```

`run_example.sh` runs the whole pipeline on the dataset in [`example/`](example/) (8 MB: a 782 kb genome and 2,919 simulated HiFi reads carrying four events), writes the results to **`finddel_example/`** in your current directory and compares the VCF with the simulated truth. It takes about half a minute on 4 threads and less than 1 GB of memory. Another output folder and thread count: `bash example/run_example.sh <outdir> <threads>`.

#### Expected test output

The run ends with this table and the line `example OK`:

```
truth                                     | Finddel record
type  start    end      deleted  inserted | id               start      end      deleted  inserted  AF     support  result
REP   111824   119823   8000     5000     | finddel_REP_1    111824     119823   8000     5000      0.409  16       found
INS   251729   251729   0        3000     | finddel_INS_2    251729     251729   0        3000      0.404  18       found
DEL   437751   449750   12000    0        | finddel_DEL_3    437751     449750   12000    0         0.56   14       found
INS   648963   648963   0        25000    | finddel_INS_4    648963     648963   0        25000     0.355  22       found

4 of 4 simulated events found, 0 other PASS record(s), 0 record(s) with a filter: example OK
```

See the **Output Files** section below for what each file means.

---

## ⚡ Quick Start

### Input Requirements

| Input | Format | Description |
|-------|--------|-------------|
| Genome (`-r`) | FASTA | The contigs of **one genome** (a complete genome or a bin) |
| Reads (`-q`) | FASTQ / FASTA, may be gzipped | **All raw reads of the metagenome**, not only the reads of this genome |

> ⚠️ **Important:**
> - `--ref` is one genome, not the whole assembly. Mapping every read to one genome alone is the only mapping Finddel supports; with the whole assembly as reference, related contigs take the reads that carry the alleles.
> - Give all raw reads of the sample. Insertions are assembled from reads that do not map to the genome at all, so a read set extracted from a BAM loses them.
> - All positions are 1-based.

### Example

Run the whole pipeline on one genome:

```bash
finddel run \
    -r genome.fa \
    -q reads.fq.gz \
    -o /path/to/output \
    -s sampleA \
    -t 16
```

The result is `/path/to/output/sampleA.finddel.vcf`.

---

## 📖 Detailed Usage

`finddel run` runs six stages in order (`map`, `signals`, `big-events`, `extend`, `refine`, `vcf`), each as its own `finddel <stage>` process. The exact command of every stage is the first line of its log, `logs/<stage>.log`.

### Several genomes of one sample

The read pool depends only on the reads, so build it once and share it with `-p`:

```bash
finddel run -r genome1.fa -q reads.fq.gz -o out/genome1 -p out/pool -t 16
finddel run -r genome2.fa -q reads.fq.gz -o out/genome2 -p out/pool -t 16
```

Let the first run finish building the pool before starting the others.

### Nanopore reads

Oxford Nanopore R10.4.1 reads (a high-accuracy or super-accuracy basecaller) run with `--platform ont`:

```bash
finddel run --platform ont -r genome.fa -q reads.fq.gz -o /path/to/output -t 16
```

### Starting from an existing BAM

If the reads were already mapped with `finddel map` to this genome, skip the map stage:

```bash
finddel run -r genome.fa -q reads.fq.gz -b sample.bam -o /path/to/output
```

The raw reads are still needed for the pool.

### Low-memory mode

The pool index of a whole metagenome is large (see [Notes](#notes)). `--low-mem` builds no whole-pool index: a candidate subpool is filled by streaming the reads past the breakpoints. It is slower and meant for small machines:

```bash
finddel run -r genome.fa -q reads.fq.gz -o /path/to/output --low-mem
```

### Cross-sample recruitment

An insertion at low depth may not close with the sample's own reads. `finddel extend` can recruit reads of other samples that hold the same element:

```bash
finddel extend ... --sample sampleA --pool-sources sources.tsv
```

This is an option of the `extend` stage, not of `finddel run`: take the `extend` command from `logs/extend.log`, add the two options, and rerun `extend`, `refine` and `vcf` with their logged commands.

`sources.tsv` has one line per sample: `sample<TAB>fastq`. Reads of other samples extend the walks and cross their meeting windows; they never enter a depth or allele-fraction count. INFO `CROSS_SAMPLE` says how many were used.

### CRISPR spacers

`finddel crispr` uses the CRISPR spacers of a genome as seeds: it finds the arrays (minced), the new spacers that the reads carry and the assembly lacks, and assembles from the raw reads the elements the spacers target.

```bash
finddel crispr \
    --ref genome.fa \
    --bam /path/to/output/sampleA.bam \
    --vcf /path/to/output/sampleA.finddel.vcf \
    --reuse-pool /path/to/output/pool \
    --minced-bin minced \
    -o /path/to/output/sampleA.crispr
```

Output tables (prefix `-o`): `.arrays.tsv`, `.spacers.tsv`, `.targets.tsv` (spacer x target) and `.host_element.tsv`; the assembled elements are in `.elements.fa`. [minced](https://github.com/ctSkennerton/minced) must be installed (it is not in `env.yml`).


---

## ⚙️ Command-line options

For the full, up-to-date list of arguments:

```bash
finddel --help
finddel run --help
finddel <stage> --help
```

### `finddel run`

| Option | Default | Description |
|--------|---------|-------------|
| `-r`, `--ref` | required | The genome under analysis: a FASTA of its contigs (one genome, not the whole assembly) |
| `-q`, `--reads` | required | All raw reads of the metagenome (FASTQ / FASTA, may be gzipped); not needed when `--bam` and `--pool` name an existing BAM and an existing pool |
| `-o`, `--out` | required | Output folder |
| `-s`, `--sample` | folder name of `--out` | Sample name: file prefix and VCF sample column |
| `-t`, `--threads` | 8 | Threads |
| `-b`, `--bam` | None | An existing `finddel map` BAM of these reads on this genome; the map stage is skipped |
| `-p`, `--pool` | `<out>/pool` | Read pool folder: built when missing, reused when present |
| `--platform` | `hifi` | Sequencing platform of the reads: `hifi` (PacBio HiFi) or `ont` (Oxford Nanopore R10.4.1, FASTQ with qualities) |
| `--min-identity` | 0.98 | BAM cutoff of `finddel map` |
| `--analysis-identity` | 0.995 | Identity a read needs to be evidence (`signals`, `refine`) |
| `--min-support` | 2 | Supporting reads a record needs |
| `--min-size` | 50 | Smallest event reported (bp) |
| `--low-mem` | False | Bounded-memory read pool (no whole-pool index; slower) |

### `finddel` stages

| Stage | Purpose |
|-------|---------|
| `run` | The whole pipeline on one genome: the six stages below in order |
| `map` | minimap2 of all reads against one genome, identity-filtered sorted BAM |
| `signals` | Raw InDel signals from the BAM |
| `big-events` | Candidate events from the signals |
| `extend` | Iterative extension of the insertions no read spans |
| `refine` | Re-alignment of supporting reads: repeat-caused calls dropped, exact breakpoints |
| `vcf` | The VCF |
| `circle` | Circle test (INFO `CIRCULAR`, `CIRC_*`) on finished VCFs |

Main options of the stages (`finddel run` sets the values in its own table above):

| Stage | Option | Default | Description |
|-------|--------|---------|-------------|
| `map` | `--min-identity` | 0.98 | Alignments below this identity are dropped |
| `map` | `--preset` | map-hifi (`lr:hq` with `--platform ont`) | minimap2 preset; `--extra` passes further minimap2 options |
| `signals` | `--min-identity` | 0.995 | Analysis cutoff (event gaps excluded) |
| `signals` | `--min-mapq` | 20 | A split segment below it defines no junction |
| `signals` | `--min-aligned` | 500 | Alignments with fewer aligned bases are skipped |
| `signals` | `--contig`, `--contigs` | all | One contig, or a file with one contig name per line |
| `big-events` | `--min-size` | 50 | Smallest event reported (bp) |
| `big-events` | `--min-support` | 2 | Supporting reads per event |
| `big-events` | `--min-clip` | 2000 | Shortest clip that enters a clip cluster (`finddel run` uses 300) |
| `extend` | `--min-identity` | 0.99 | A recruited read agrees with the walk at this identity over its whole overlap |
| `extend` | `--max-len` | 200000 | Length budget of a two-sided walk (bp) |
| `extend` | `--max-len-one-sided` | 100000 | Length budget of a one-sided walk (bp) |
| `extend` | `--pool-sources`, `--foreign-hits` | None | Cross-sample recruitment |
| `refine` | `--max-shift` | 50 | Largest accepted shift between reported and refined breakpoint (bp) |
| `refine` | `--anchor-len` | 2000 | Read bases next to the junction used as anchor |
| `vcf` | `--sample` | None | Sample column name |
| `vcf` | `--drop-low-identity` | False | Omit records whose supporting reads are below 99.5 % identity |
| `vcf` | `--baseline-identity` | None | Sample-wide median read identity, written to the header |
| all pool stages | `--pool-fastq`, `--reuse-pool`, `--workdir`, `--low-mem` | | Build, reuse and place the read pool |

---

## 📁 Output Files

### Main Output Files

Files of `finddel run` in the output folder (prefix = sample name):

| File | Description |
|------|-------------|
| `<sample>.finddel.vcf` | **The result**: VCF 4.2, one record per event |
| `<sample>.finddel.tandem.gff3` | Tandem repeats of the genome (Tandem Repeats Finder), to load next to the VCF |
| `<sample>.ins.fa` | Inserted sequences that single reads span, and the consensus tails of open breakpoints (`PARTIAL side=R/L`) |
| `<sample>.extended.fa` | Inserted sequences assembled by `finddel extend` |
| `<sample>.bam` (+ `.bai`) | All reads on the one genome (`finddel map`) |

### Intermediate Files

| File / Folder | Contents |
|---------------|----------|
| `<sample>.signals.tsv` | Raw signals, one row per read and signal |
| `<sample>.candidates.tsv` | Candidate events of `big-events` |
| `<sample>.extended.tsv` | Candidates after extension |
| `<sample>.extended.recruited.fa` / `.tsv` | The reads recruited for every extended site, by round |
| `<sample>.refined.tsv` | Every candidate with its refine verdict, including the repeat-caused ones the VCF omits |
| `pool/` | The read pool: `pool.fa` and its minimap2 index (large; safe to delete after the last run on this sample) |
| `logs/` | One log per stage; its first line is the stage's command |

---

### Output Format: VCF records

**File:** `<sample>.finddel.vcf`

`POS` follows the VCF convention (the base before the event), `END` is the last affected reference base, `REF` and `ALT` hold the full sequences when they are resolved. Record IDs are `finddel_<TYPE>_<n>`.

| SVTYPE | Meaning |
|--------|---------|
| `DEL` | Deletion of `[POS+1, END]` |
| `INS` | Insertion of novel sequence after `POS` |
| `REP` | Replacement: `[POS+1, END]` deleted and novel sequence inserted in its place |
| `INV` | Pure inversion (both junctions seen, no novel sequence) |
| `DUP` | Tandem duplication of `[POS+1, END]` |
| `BND` | One-sided breakpoint: reads leave or enter the reference here and the other side is unknown; the known tail is in `ALT` |

Main INFO fields (the VCF header describes all of them):

| Field | Description |
|-------|-------------|
| `SVLEN`, `INSLEN` | Deleted bases (negative) or inserted bases; `INSLEN` = inserted bases of INS and REP |
| `SUPPORT`, `SUPPORT_L`, `SUPPORT_R` | Unique supporting reads, in total and at the left / right junction |
| `AF` | Allele fraction: the allele's reads over all reads counted at the same points |
| `SPANNING`, `SPANNING_END` | Reads that carry the reference at `POS` and at `END + 1` |
| `ID_MEDIAN`, `ID_MIN`, `ID_MAX` | Alignment identity of the supporting reads (event gap excluded). Identity far below the sample's level marks reads of a related strain |
| `PRECISE`, `HOMLEN` | Breakpoints pinned base by base by a uniquely placed read; micro-homology at the breakpoints (leftmost placement reported) |
| `CLOSURE` | How an inserted sequence was closed: `spanning_read`, `reentry_both` / `reentry_one` / `reentry_self` (the walks re-entered the reference), `overlap` (the two extended tails overlap), `partner_contig` |
| `CLOSURE_READS`, `OVERLAP` | For `CLOSURE=overlap`: reads crossing the meeting window of the two walks; length of their overlap |
| `LOWER_BOUND`, `PARTIAL_R`, `PARTIAL_L` | Insertion not fully assembled: the length is a lower bound; known sequence on each side |
| `GRAPH_SUPPORT`, `GRAPH_REF`, `GRAPH_AF`, `GRAPH_STATUS` | Junction graph: reads choosing this record's allele, reads choosing the reference, their ratio, and the verdict (`selected` / `demoted`) |
| `HAP`, `HAP_MEMBERS` | Records that are operations of one haplotype, carried by the same molecules |
| `TANDEM_REPEAT`, `TR_CLASS` | Tandem repeat at a breakpoint; whether the event is a copy-number change of a tandem array |
| `CIRCULAR`, `CIRC_STATUS`, `CIRC_READS` | The element is also seen as a circle: reads crossing its END to START junction |
| `SVCLASS`, `SOURCE` | `TRANSLOCATION` / `DISPERSED_DUP`: the inserted sequence comes from this contig segment |
| `CROSS_SAMPLE` | Reads of other samples used to assemble the insertion |
| `READS` | Up to five supporting read names |

FILTER values:

| FILTER | Description |
|--------|-------------|
| `PASS` | Complete record supported as written |
| `LOWER_BOUND` | Insertion size is a lower bound (not closed) |
| `WEAK_CLOSURE` | Insertion closed only by an overlap of the two extended tails, with fewer than min support reads crossing the meeting window |
| `LOW_IDENTITY` | Supporting reads below 99.5 % identity: likely a related strain |
| `REFINE_INCONSISTENT` | The re-aligned read places the junction away from the record (`REFINE_POS`) |
| `PARTNER_HOMOLOG` | The partner contig at this site is a homologous region of another organism |
| `REFINE_UNKNOWN` | Refine wrote a verdict the exporter does not know |

### Output Format: Insertion FASTA

**Files:** `<sample>.ins.fa`, `<sample>.extended.fa`

One sequence per inserted allele; the header names the site and how the sequence was obtained:

```
>NZ_CP040004.1:648964-648964 INS ins_size=25000 del_size=0 reads=22 by=extension
>NZ_CP040004.1:111824-119823 REP ins_size=5000 del_size=8000 reads=16 by=junction_consensus
>NZ_CP040004.1:648963-648963 INS_PAIR PARTIAL side=R allele=1/1 reads=9 len=8328 read=sim2897 by=consensus
```

`PARTIAL` records are the consensus tails that leave (`side=R`) or enter (`side=L`) the reference at an open breakpoint: the seeds of the extension. The position in a header is the one the stage wrote; `finddel refine` then moves an event to its leftmost placement (here 648964 to 648963, INFO `ORIG_POS`), and the VCF holds that one.

---

## Notes

### Resource requirements (examples for reference)

- The bundled example (782 kb genome, 23.5 Mb of reads): 25 seconds on 4 threads, peak memory 0.8 GB.
- On real metagenomes the read pool dominates memory and disk: its index takes 20 to 45 GB for a 10 to 30 Gb sample and `extend` loads it. We give 64 GB to a job on a human-gut sample and 128 GB on a soil sample. `--low-mem` avoids the whole-pool index.
- The pool is built once per sample and shared by all its genomes (`-p`).

### Coordinates

All positions in the tables are 1-based closed intervals (start = first affected base, end = last; an insertion has start = end = the base before it). The VCF follows the VCF convention: `POS` is the base before the event.

### Best Practices

- One genome per run; the whole assembly is not a valid `--ref`.
- Use all raw reads of the sample for the pool, never a read set taken from a BAM.
- Keep `--min-support 2`: single-read junctions are mostly library chimeras.
- Read the allele fraction and the supporting reads, not the depth: a deleted element may persist as a free circle or plasmid and keep its depth.
- `LOW_IDENTITY` records and records with `ID_MEDIAN` far below the other records of the sample come from a related strain, not from a variant of the reference strain.

---

## 📚 Citation

A manuscript is in preparation. Until it is available, please cite this repository:

Finddel: long InDel detection in metagenomes from long reads. https://github.com/banfieldlab/Finddel

---

## 💬 Getting Help

For questions or bug reports:
- 📧 **Email:** [wshuai@berkeley.edu](mailto:wshuai@berkeley.edu)
- 🐛 **GitHub Issues:** open an issue in this repository

We'll respond as soon as possible.
