# TD2RS

TD2RS 0.1.0 is a Rust implementation of the TD2 1.1.0 LongOrfs/Predict workflow, with deterministic parallel execution and two PSAURON scoring backends.

## Components

- `TD2RS.LongOrfs`: six-frame ORF finding, TD2-compatible flags and output names, bounded parallel/streaming execution.
- `TD2RS.Predict`: dynamic/strict length filtering, homology integration, deterministic best-ORF selection, and TD2-compatible final outputs.
- `TD2RS`: multicall entry point; `td2rs longorfs` and `td2rs predict` subcommands are also available.

The default Predict backend is parallel external PSAURON. Rust handles orchestration and selection while the original PSAURON/PyTorch installation performs model inference. An embedded ONNX/tract backend remains available for portable, Python-free execution.

## Build

A Rust toolchain capable of the 2021 edition is required.

```bash
cargo build --release -p td2rs-cli
mkdir -p bin
ln -f target/release/td2rs-cli bin/TD2RS.LongOrfs
ln -f target/release/td2rs-cli bin/TD2RS.Predict
ln -f target/release/td2rs-cli bin/td2rs
```

Run the Rust test suite with:

```bash
cargo test --workspace
```

## Quick start

Run both stages into the same output directory:

```bash
TD2RS.LongOrfs -t transcripts.fa -O result -@8
TD2RS.Predict -t transcripts.fa -O result -@16 --psauron-cpu
```

For the default external Predict backend, `psauron` and its Python environment must be on PATH. The pinned validation environment used TD2 1.1.0, PSAURON 1.1.3, PyTorch 2.15.0+cpu and NumPy 1.26.4. Each external worker loads Python/PyTorch, so reduce `-@` on smaller machines. If omitted, `-@` uses available CPUs capped at 16.

For Python-free inference, explicitly select the portable backend:

```bash
TD2RS.Predict -t transcripts.fa -O result --psauron-engine onnx -@16
```

The portable backend is retained for deployment convenience rather than speed.

## Validated behavior

The v0.1.0 validation corpus included the TD2 MANE fixture and an Arabidopsis IsoSeq transcriptome with 26,257 transcripts and 56,127 LongOrfs ORFs.

- TD2 official pytest: 109/109 passed.
- Rust workspace: 71 tests passed.
- MANE default, all-frame and precise+all-frame passed for external 1/2/4 partitions and explicit ONNX with an empty PATH.
- Five interleaved IsoSeq Predict comparisons passed the established tie-aware parity rules.
- Mean Predict wall time was 48.175 seconds for TD2RS external at 16 partitions versus 158.292 seconds for TD2, a 3.285746x speedup.
- Mean peak process-tree RSS was 7239.543 MiB with 33 processes for external TD2RS versus 1607.876 MiB with 3 processes for TD2.

Predict parity uses empirically characterized unstable equal-length ties. Outside that documented whitelist, pep/cds/gff3 are byte-identical and BED is compared as a multiset.

## Known boundaries

- External Predict requires Python, PSAURON and PyTorch.
- The ONNX/tract backend is slower than external PyTorch and is intended for portable deployment.
- LongOrfs 8-core strong-scaling efficiency remains 34.6466%, below the exploratory 80% target; that target is not claimed as achieved.
- Multi-species benchmarks and PyTransDecoder/Perl TransDecoder comparisons are future work.

Prebuilt multicall binaries and SHA256 checksums are attached to the GitHub v0.1.0 Release.

## Citation and upstream projects

TD2RS is derived from and validated against [TD2](https://github.com/Markusjsommer/TD2). Please cite TD2 and PSAURON when using their algorithms or model.

- TD2: Mao A, Ji HJ, Haas BJ, Salzberg SL, Sommer MJ. *TD2: finding protein coding regions in transcripts*. bioRxiv 2025.04.13.648579.
- PSAURON: Sommer MJ, Zimin A, Salzberg SL. *PSAURON: a tool for assessing protein annotation across a broad range of species*. NAR Genomics and Bioinformatics 7, lqae189 (2025).

## License

TD2RS is distributed under the MIT License; see [LICENSE](LICENSE). TD2, PSAURON and vendored x86-simd-sort retain their respective copyright and license notices; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `crates/td2rs-infer/vendor/x86-simd-sort/LICENSE`.
