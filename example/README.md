# Finddel example dataset

A small simulated dataset (8 MB) to check an installation: `bash example/run_example.sh` from the repository root
(about one minute, 1 GB of memory; see the main README, "Verify installation").

| File | Content |
|------|---------|
| `genome.fa` (+ `.fai`) | The reference genome: *Candidatus* Nanosynbacter featherlites strain BB001, complete chromosome, 782,344 bp (RefSeq `NZ_CP040004.1`) |
| `reads.fq.gz` | 2,919 simulated HiFi-like reads (23.5 Mb, 30x, mean 8.0 kb, longest 22.4 kb). Half of them come from a donor genome that carries the four events below, half from the reference |
| `truth.tsv` | The four simulated events, 1-based closed coordinates on the reference (INS: start = end = the base before the insertion) |
| `expected.finddel.vcf` | The VCF Finddel writes for this dataset (the same with 4 or 8 threads and with `--low-mem`) |
| `run_example.sh` | Runs `finddel run` on the dataset and calls `check_example.py` |
| `check_example.py` | Compares a VCF with `truth.tsv`: every event found by a PASS record of its type (breakpoints and lengths within 10 bp) and no other PASS record |

The events (allele fraction 0.5 each):

| Type | Start | End | Deleted (bp) | Inserted (bp) | What it tests |
|------|-------|-----|--------------|---------------|---------------|
| REP | 111,824 | 119,823 | 8,000 | 5,000 | a replacement: reference segment exchanged for novel sequence |
| INS | 251,729 | 251,729 | 0 | 3,000 | an insertion single reads span |
| DEL | 437,751 | 449,750 | 12,000 | 0 | a long deletion (split reads and CIGAR) |
| INS | 648,963 | 648,963 | 0 | 25,000 | an insertion longer than every read: assembled by `finddel extend` from the two clipped sides |

The inserted sequences are random and verified absent from the reference. The three inserted sequences Finddel
writes (5,000 bp, 3,000 bp and the 25,000 bp one it assembles from reads) are the simulated ones base for base.

How the dataset was made: the four events were written into a copy of the reference (the donor genome), and reads
were simulated from the donor and from the reference at 15x each (30x in total, allele fraction 0.5), with read
lengths drawn from an empirical HiFi length distribution and substitution / insertion / deletion rates of 0.0005 /
0.0008 / 0.0008 per base.
