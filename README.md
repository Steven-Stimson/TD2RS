# TD2RS

TD2RS 0.2.2 is a Rust implementation of the TD2 1.1.0 LongOrfs/Predict workflow, using the original PSAURON/PyTorch installation for model inference.

## Components

- `TD2RS.LongOrfs`: six-frame ORF finding, TD2-compatible flags and output names, bounded parallel/streaming execution.
- `TD2RS.Predict`: dynamic/strict length filtering, homology integration, deterministic best-ORF selection, and TD2-compatible final outputs.
- `TD2RS`: multicall entry point; `td2rs longorfs` and `td2rs predict` subcommands are also available.

Rust handles Predict orchestration, PSAURON batch partitioning, score merging and selection. External Python, PSAURON and PyTorch are required for model inference. The former embedded ONNX/tract backend has been removed.

## Build

A Rust toolchain capable of the 2021 edition and a C++17 compiler for the NumPy-compatible sorting shim are required.

```bash
cargo build --release -p td2rs-cli
mkdir -p bin
install -m755 target/release/td2rs-cli bin/TD2RS.LongOrfs
install -m755 target/release/td2rs-cli bin/TD2RS.Predict
install -m755 target/release/td2rs-cli bin/td2rs
```

Run the Rust test suite with:

```bash
cargo test --workspace
```

## Quick start

Run both stages into the same output directory:

```bash
TD2RS.LongOrfs -t transcripts.fa -O result -@8
TD2RS.Predict -t transcripts.fa -O result -@16
```

For Predict, `psauron` and its Python/PyTorch environment must be on PATH.

Predict accepts MMseqs2 `.m8`, BLASTP `-outfmt 6`, and HMMER `--domtblout` or `--tblout` via the corresponding `--retain-*` options. Keep the HMMER comments so Predict can identify the program and find the ORF ID in the correct column. A one-column ORF ID list is also accepted.

## Predict CPU/GPU selection

| Invocation | Runtime behavior |
|---|---|
| `-@N` | Use up to N external CPU workers, bounded by the number of candidate ORFs, even when a GPU is available. |
| No `-@`, GPU available | Use one external PSAURON GPU worker. |
| No `-@`, no GPU | Use one external PSAURON CPU worker. |

Explicit `-@N` always passes PSAURON `-c`; it is the measured multi-process CPU mode. Automatic GPU mode deliberately uses one worker to avoid multiple processes competing for the same GPU.

Each external CPU worker loads Python/PyTorch, so reduce `-@` on smaller machines. Predict preserves whole PSAURON batches when enough batches exist to fill the workers. On smaller inputs it splits batches, which can change low-order digits in PSAURON scores. The pinned validation environment used TD2 1.1.0, PSAURON 1.1.3, PyTorch 2.15.0+cpu and NumPy 1.26.4.

## Validated behavior

TD2RS 0.2.2 passed 69 Rust workspace tests, including explicit-CPU, automatic-CPU and simulated-GPU runtime decisions. Clean-build MANE checks passed LongOrfs 3/3 and Predict 5/5 for omitted `-@`, explicit `-@4`.

The previous v0.1.0 release passed TD2 official pytest 109/109 and 71 Rust workspace tests. Its five interleaved Arabidopsis IsoSeq Predict comparisons passed the established tie-aware parity rules. Mean external Predict wall time was 48.175 seconds at 16 CPU partitions versus 158.292 seconds for TD2, a 3.285746x speedup, with 7239.543 MiB mean peak process-tree RSS and 33 processes.

Predict parity uses empirically characterized unstable equal-length ties. Outside that documented whitelist, pep/cds/gff3 are byte-identical and BED is compared as a multiset.

LongOrfs 8-core strong-scaling efficiency remains 34.6466%, below the exploratory 80% target; that target is not claimed as achieved. Multi-species benchmarks and PyTransDecoder/Perl TransDecoder comparisons are future work.

## Expanded MANE benchmark

The benchmark compared TD2 1.1.0 with TD2RS 0.2.2 on one machine with an NVIDIA GeForce RTX 4070 Ti SUPER. The input contains 60 renamed copies of the upstream [MANE test fixture](https://github.com/Markusjsommer/TD2/blob/7017b4d/tests/data/MANE_test_rna.fna), for 180 transcripts and 420 candidate ORFs.

| Stage | Implementation and mode | Median wall time | Median peak host RSS |
| --- | --- | ---: | ---: |
| LongOrfs | TD2, `-@ 4` | 130.8 ms | 27.4 MiB |
| LongOrfs | TD2RS, `-@ 4` | 8.6 ms | 34.1 MiB |
| Predict | TD2, GPU | 2.062 s | 1,209 MiB |
| Predict | TD2RS, automatic GPU | 2.521 s | 1,087 MiB |
| Predict | TD2RS, `-@ 4` CPU (four workers) | 2.032 s | 2,467 MiB |

LongOrfs ran five times per implementation with `-m 80 --complete-orfs-only -@ 4`. GNU `time` recorded peak RSS. The CDS, GFF3, and protein FASTA files were byte-identical. TD2RS completed the stage about 15 times as fast and used about 25% more peak host memory.

Predict ran three times per mode using the same LongOrfs output and equivalent precomputed MMseqs2, BLASTP, and HMMER hits. TD2 read the ORF IDs extracted from the HMMER domain table. TD2RS read the domain table directly. Predict timings cover PSAURON inference and filtering. Peak host RSS is the maximum sampled sum across the process tree.

All Predict modes selected the same 180 ORFs. CDS, GFF3, and protein FASTA files were byte-identical. BED records matched after sorting. On GPU, TD2RS took about 22% longer and used about 10% less peak host memory than TD2. TD2RS with four CPU workers took about as long as TD2 on GPU and used about twice the peak host memory.

## Citation and upstream projects

TD2RS is derived from and validated against [TD2](https://github.com/Markusjsommer/TD2). Please cite TD2 and PSAURON when using their algorithms or model.

- TD2: Mao A, Ji HJ, Haas BJ, Salzberg SL, Sommer MJ. *TD2: finding protein coding regions in transcripts*. bioRxiv 2025.04.13.648579.
- PSAURON: Sommer MJ, Zimin A, Salzberg SL. *PSAURON: a tool for assessing protein annotation across a broad range of species*. NAR Genomics and Bioinformatics 7, lqae189 (2025).

## License

TD2RS is distributed under the MIT License; see [LICENSE](LICENSE). TD2, PSAURON and vendored x86-simd-sort retain their respective copyright and license notices; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `crates/td2rs-infer/vendor/x86-simd-sort/LICENSE`.
