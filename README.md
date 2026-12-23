# TD2RS

TD2RS is a Rust implementation of the [TD2](https://github.com/Markusjsommer/TD2)

## Install
```
conda install -c bioconda td2rs
```

## Quick start

```bash
TD2RS.LongOrfs -@ 8 -t transcripts.fa -O result
TD2RS.Predict -@ 16 -t transcripts.fa -O result
```

The original `TD2.LongOrfs` and `TD2.Predict` command names are supported as equivalent aliases.

## Predict CPU/GPU selection

| Invocation | Runtime behavior |
|---|---|
| `-@ N` | Use up to N external CPU workers, bounded by the number of candidate ORFs, even when a GPU is available. |
| No `-@ N`, GPU available | Use one external PSAURON GPU worker. |
| No `-@ N`, no GPU | Use one external PSAURON CPU worker. |


## Benchmark

The benchmark compared TD2 1.1.0 with TD2RS on one machine with an NVIDIA GeForce RTX 4070 Ti SUPER. The input contains 60 renamed copies of the upstream [MANE test fixture](https://github.com/Markusjsommer/TD2/blob/7017b4d/tests/data/MANE_test_rna.fna), for 180 transcripts and 420 candidate ORFs.

| Stage | Implementation and mode | Median wall time | Median peak host RSS |
| --- | --- | ---: | ---: |
| LongOrfs | TD2, `-@ 4` | 130.8 ms | 27.4 MiB |
| LongOrfs | TD2RS, `-@ 4` | 8.6 ms | 34.1 MiB |
| Predict | TD2, GPU | 2.062 s | 1,209 MiB |
| Predict | TD2RS, GPU | 2.521 s | 1,087 MiB |
| Predict | TD2RS, `-@ 4` CPU| 2.032 s | 2,467 MiB |

## Citation and upstream projects

TD2RS is derived from and validated against [TD2](https://github.com/Markusjsommer/TD2). 

- TD2: Mao A, Ji HJ, Haas BJ, Salzberg SL, Sommer MJ. *TD2: finding protein coding regions in transcripts*. bioRxiv 2025.04.13.648579.
- PSAURON: Sommer MJ, Zimin A, Salzberg SL. *PSAURON: a tool for assessing protein annotation across a broad range of species*. NAR Genomics and Bioinformatics 7, lqae189 (2025).
