// TD2RS multicall binary. TD2RS.LongOrfs is a byte-parity reimplementation of
// TD2.LongOrfs (TD2 v1.1.0). argv[0] dispatch supports both TD2RS.* and
// original TD2.* entry points, plus `td2rs longorfs|predict` subcommand form.
mod io;
mod parallel;
mod predict;

use clap::{CommandFactory, Parser};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

const TD2_CITATION: &str = "Citation: A. Mao, H. J. Ji, B. Haas, S. Salzberg, M. J. Sommer, TD2: finding protein coding regions in transcripts, bioRxiv (2025)p. 2025.04.13.648579.";

#[derive(Parser, Debug)]
#[command(
    name = "TD2RS.LongOrfs",
    version,
    about = "Find long ORFs in transcripts (TD2.LongOrfs-compatible)",
    disable_version_flag = true
)]
struct LongOrfsArgs {
    /// REQUIRED path to transcripts.fasta
    #[arg(short = 't', required = true)]
    transcripts: String,
    /// path to output results, default=./{transcripts}
    #[arg(short = 'O', long = "output-dir", default_value = "./{transcripts}")]
    output_dir: String,
    /// precise mode: equivalent to -m 98 -M 98
    #[arg(long = "precise", default_value_t = false)]
    precise: bool,
    /// minimum protein length for proteins in long transcripts
    #[arg(short = 'm', long = "min-length", default_value_t = 90)]
    minimum_length: i64,
    /// minimum protein length for proteins in short transcripts
    #[arg(short = 'M', long = "absolute-min-length", default_value_t = 90)]
    absolute_min: i64,
    /// allow short ORFs in short transcripts if ORF >= fraction of transcript length
    #[arg(short = 'L', long = "length-scale", default_value_t = 1.1)]
    len_scale: f64,
    /// strand-specific ORFs (only analyzes top strand)
    #[arg(short = 'S', long = "strand-specific", default_value_t = false)]
    strand_specific: bool,
    /// genetic code (NCBI integer code)
    #[arg(short = 'G', long = "genetic-code", default_value_t = 1)]
    genetic_code: u16,
    /// ignore all ORFs without both a stop and start codon
    #[arg(long = "complete-orfs-only", default_value_t = false)]
    complete_orfs_only: bool,
    /// include alternative initiator codons
    #[arg(long = "alt-start", default_value_t = false)]
    alt_start: bool,
    /// report stopless sequences rather than ORFs
    #[arg(long = "all-stopless", default_value_t = false)]
    all_stopless: bool,
    /// record the top N CDS transcripts by length
    #[arg(long = "top", default_value_t = 0)]
    top: usize,
    /// gene-to-transcript mapping file (tab-delimited)
    #[arg(long = "gene-trans-map")]
    gene_trans_map: Option<String>,
    /// verbose output
    #[arg(short = 'v', long = "verbose", default_value_t = false)]
    verbose: bool,
    /// number of threads (M2: rayon workers plus ordered streaming writer)
    #[arg(short = '@', long = "threads", default_value_t = default_threads())]
    threads: usize,
    /// percent of available memory per batch (accepted for compatibility; M2 streaming)
    #[arg(short = '%', long = "memory-threshold")]
    memory_threshold: Option<f64>,
}

fn default_threads() -> usize {
    // Match Python os.cpu_count() (sysconf _SC_NPROCESSORS_ONLN), NOT cpuset-limited
    // available_parallelism(): TD2's documented default is os.cpu_count().
    let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
    if n > 0 {
        n as usize
    } else {
        1
    }
}

fn basename(path: &str) -> String {
    Path::new(path)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// os.path.abspath equivalent (no symlink resolution).
fn abspath(path: &str) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| PathBuf::from(path))
}

fn run_longorfs(args: LongOrfsArgs) -> Result<i32, Box<dyn std::error::Error>> {
    println!(
        "TD2RS.LongOrfs {} (Rust reimplementation of TD2 v1.1.0)\n",
        env!("CARGO_PKG_VERSION")
    );
    let start_time = Instant::now();
    println!("Step 1: Initializing args and loading inputs...");

    let mut min_len_aa = args.minimum_length;
    let mut abs_min_len_aa = args.absolute_min.min(args.minimum_length);
    if args.precise {
        println!("Running in precise mode, m=98 and M=98");
        min_len_aa = 98;
        abs_min_len_aa = 98;
    }

    // Default output dir: splitext(basename(abspath(transcripts)))[0], relative to cwd.
    let output_dir: PathBuf = if args.output_dir == "./{transcripts}" {
        let p = abspath(&args.transcripts);
        let stem = p
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        PathBuf::from(stem)
    } else {
        abspath(&args.output_dir)
    };

    let p_pep = output_dir.join("longest_orfs.pep");
    let p_gff3 = output_dir.join("longest_orfs.gff3");
    let p_cds = output_dir.join("longest_orfs.cds");
    let p_cds_top = output_dir.join(format!("longest_orfs.cds.top_{}_longest", args.top));
    let mut path_list = vec![p_pep.clone(), p_gff3.clone(), p_cds.clone()];
    if args.top > 0 {
        path_list.push(p_cds_top.clone());
    }

    if !output_dir.exists() {
        std::fs::create_dir_all(&output_dir)?;
        println!("Writing to {}", output_dir.display());
    } else if path_list.iter().all(|p| p.exists()) {
        println!("Output directory already exists. Exiting...");
        return Ok(0);
    }

    println!("Done. {:.3} seconds", start_time.elapsed().as_secs_f64());
    parallel::execute(
        &args,
        min_len_aa,
        abs_min_len_aa,
        &p_pep,
        &p_gff3,
        &p_cds,
        &p_cds_top,
    )
    .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    println!("{TD2_CITATION}");
    println!(
        "TD2RS.LongOrfs {}: Rust reimplementation of TD2 (parity-validated against TD2 v1.1.0).",
        env!("CARGO_PKG_VERSION")
    );
    println!("Thank you for using TD2RS!");
    Ok(0)
}

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    let prog = basename(argv.first().map(|s| s.as_str()).unwrap_or("td2rs"));

    let exit_code: i32 = match prog.as_str() {
        "TD2RS.LongOrfs" | "TD2.LongOrfs" => {
            if argv.len() == 1 {
                // TD2 get_args(): no arguments -> --help, exit 0.
                let mut cmd = LongOrfsArgs::command();
                cmd.print_help().ok();
                println!();
                0
            } else {
                let args = LongOrfsArgs::parse_from(argv.clone());
                run_longorfs(args).unwrap_or_else(|e| {
                    eprintln!("TD2RS.LongOrfs error: {e}");
                    1
                })
            }
        }
        "TD2RS.Predict" | "TD2.Predict" => predict::entry(argv.clone()),
        _ => {
            // `td2rs longorfs ...` / `TD2RS longorfs ...` subcommand form.
            let rest: Vec<String> = argv.iter().skip(1).cloned().collect();
            match rest.first().map(|s| s.as_str()) {
                Some("longorfs") => {
                    if rest.len() == 1 {
                        let mut cmd = LongOrfsArgs::command();
                        cmd.print_help().ok();
                        println!();
                        0
                    } else {
                        let mut full = vec![argv[0].clone()];
                        full.extend(rest.iter().skip(1).cloned());
                        let args = LongOrfsArgs::parse_from(full);
                        run_longorfs(args).unwrap_or_else(|e| {
                            eprintln!("TD2RS.LongOrfs error: {e}");
                            1
                        })
                    }
                }
                Some("predict") => {
                    let mut full = vec![argv[0].clone()];
                    full.extend(rest.iter().skip(1).cloned());
                    predict::entry(full)
                }
                _ => {
                    println!(
                        "TD2RS {} — Rust reimplementation of TD2 v1.1.0",
                        env!("CARGO_PKG_VERSION")
                    );
                    println!("usage: td2rs longorfs|predict [options]");
                    println!("entry points: TD2RS.LongOrfs / TD2RS.Predict (aliases: TD2.LongOrfs / TD2.Predict)");
                    0
                }
            }
        }
    };
    std::process::exit(exit_code);
}
