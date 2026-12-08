// M3: TD2.Predict v1.1.0 semantics with an external PSAURON engine.
use crate::io::Readfq;
use clap::{CommandFactory, Parser};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const EULER_GAMMA: f64 = 0.5772156649015329;

fn default_predict_threads() -> usize {
    // Each external worker loads Python/PyTorch. Auto-parallelize for speed,
    // but cap the default to avoid unbounded process/memory fan-out.
    std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(1)
}

#[derive(Parser, Debug)]
#[command(
    name = "TD2RS.Predict",
    version,
    about = "Predict coding regions (TD2.Predict-compatible)",
    disable_version_flag = true
)]
pub struct PredictArgs {
    #[arg(short = 't', required = true)]
    transcripts: String,
    #[arg(long, default_value_t = false)]
    precise: bool,
    #[arg(short = 'P', default_value_t = 0.5)]
    psauron_cutoff: f64,
    #[arg(long, default_value_t = false)]
    all_good: bool,
    #[arg(long)]
    retain_mmseqs_hits: Option<String>,
    #[arg(long = "retain-blastp_hits")]
    retain_blastp_hits: Option<String>,
    #[arg(long = "retain-hmmer_hits")]
    retain_hmmer_hits: Option<String>,
    #[arg(long, default_value = "dynamic")]
    retain_long_orfs_mode: String,
    #[arg(long, default_value_t = 0.10)]
    retain_long_orfs_fdr: f64,
    #[arg(long, default_value_t = 100000, allow_negative_numbers = true)]
    retain_long_orfs_length: i64,
    #[arg(long, default_value_t = false)]
    discard_encapsulated: bool,
    #[arg(long, default_value_t = false)]
    complete_orfs_only: bool,
    #[arg(long, default_value_t = false)]
    psauron_all_frame: bool,
    #[arg(short = 'G', default_value_t = 1)]
    genetic_code: i64,
    #[arg(short = 'O', default_value = "./{transcripts}")]
    output_dir: String,
    #[arg(short = 'v', long, default_value_t = false)]
    verbose: bool,
    /// Parallel external PSAURON partitions or ONNX batch workers (auto, capped at 16).
    #[arg(short = '@', long = "threads", default_value_t = default_predict_threads())]
    threads: usize,
    /// Reuse an existing output-dir/psauron_score.csv (explicit opt-in).
    #[arg(long, default_value_t = false)]
    reuse_psauron: bool,
    /// Scoring backend: parallel external PSAURON (default) or portable embedded ONNX.
    #[arg(long, default_value = "external", value_parser = ["external", "onnx"])]
    psauron_engine: String,
    /// Pass -c to PSAURON (new optional TD2RS flag).
    #[arg(long, default_value_t = false)]
    psauron_cpu: bool,
}

#[derive(Debug, Clone)]
struct FastaRecord {
    header: String,
    id: String,
    seq: String,
}

#[derive(Debug, Clone)]
struct ScoreRow {
    score: f64,
    selected: bool,
}

#[derive(Debug, Clone)]
struct OrfRecord {
    transcript: String,
    low: i64,
    high: i64,
    strand: char,
    threeprime: i64,
    partial: bool,
    orf_type: String,
    prot_len: String,
    location: String,
    header: String,
    pep: String,
    cds: String,
}

impl OrfRecord {
    fn length(&self) -> i64 {
        self.high - self.low + 1
    }
}

pub fn entry(argv: Vec<String>) -> i32 {
    if argv.len() == 1 {
        let mut cmd = PredictArgs::command();
        cmd.print_help().ok();
        println!();
        return 0;
    }
    let args = PredictArgs::parse_from(argv);
    match run(args) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("TD2RS.Predict error: {e}");
            1
        }
    }
}

fn basename(path: &str) -> String {
    Path::new(path)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn abspath(path: &str) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| PathBuf::from(path))
}

fn default_output_dir(transcripts: &str, arg: &str) -> PathBuf {
    if arg == "./{transcripts}" {
        let p = abspath(transcripts);
        PathBuf::from(
            p.file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default(),
        )
    } else {
        abspath(arg)
    }
}

fn run(mut args: PredictArgs) -> Result<(), String> {
    if args.precise {
        println!("Running in precise mode. P=0.9 retain-long-orfs-fdr=0.005");
        args.psauron_cutoff = 0.9;
        args.retain_long_orfs_fdr = 0.005;
    }
    if args.retain_long_orfs_mode != "dynamic" && args.retain_long_orfs_mode != "strict" {
        println!("--retain-long-orfs-mode must be either dynamic or strict");
        return Ok(());
    }
    let output_dir = default_output_dir(&args.transcripts, &args.output_dir);
    let p_cds = output_dir.join("longest_orfs.cds");
    let p_pep = output_dir.join("longest_orfs.pep");
    let p_gff3 = output_dir.join("longest_orfs.gff3");
    let p_score = output_dir.join("psauron_score.csv");

    println!("Step 1: Running PSAURON. This can take awhile, set -v to track progress.");
    println!("Citation: M. J. Sommer, A. Zimin, S. L. Salzberg, PSAURON: a tool for assessing protein annotation across a broad range of species. NAR Genom. Bioinform. 7, lqae189 (2025).");
    run_psauron(&args, &p_cds, &p_score, &output_dir)?;
    let scores = load_scores(&p_score, args.psauron_all_frame, args.psauron_cutoff)?;

    let mut length_selected = BTreeSet::new();
    if args.retain_long_orfs_mode == "dynamic" {
        println!(
            "Retaining long ORFs using dynamic length threshold with FDR={}",
            args.retain_long_orfs_fdr
        );
        let transcripts = load_readfq(&args.transcripts)?;
        let mut thresholds = BTreeMap::new();
        for (name, seq, _) in transcripts {
            if seq.is_empty() {
                return Err(format!(
                    "cannot calculate GC content for empty transcript {name}"
                ));
            }
            let gc = gc_content(&seq);
            thresholds.insert(
                name,
                length_at_fdr(seq.len(), gc, args.retain_long_orfs_fdr),
            );
        }
        let cds = load_readfq(p_cds.to_str().ok_or("non-UTF8 CDS path")?)?;
        for (id, seq, _) in cds {
            let transcript = transcript_of(&id);
            let threshold = thresholds
                .get(&transcript)
                .ok_or_else(|| format!("no transcript threshold for {id}"))?;
            if seq.len() as f64 >= *threshold {
                length_selected.insert(id);
            }
        }
    } else {
        println!(
            "Retaining long ORFs using strict length threshold, retaining if >= {} nucleotides",
            args.retain_long_orfs_length
        );
        for (id, seq, _) in load_readfq(p_cds.to_str().ok_or("non-UTF8 CDS path")?)? {
            if seq.len() as i64 >= args.retain_long_orfs_length {
                length_selected.insert(id);
            }
        }
    }
    println!("Done.");

    if args.retain_mmseqs_hits.is_some()
        || args.retain_blastp_hits.is_some()
        || args.retain_hmmer_hits.is_some()
    {
        println!("Step 2: Integrating homology results");
    } else {
        println!("Step 2: No homology search results provided, skipping");
    }
    let mmseqs = args
        .retain_mmseqs_hits
        .as_deref()
        .map(load_tab_hits)
        .transpose()?
        .unwrap_or_default();
    let blastp = args
        .retain_blastp_hits
        .as_deref()
        .map(load_tab_hits)
        .transpose()?
        .unwrap_or_default();
    let hmmer = args
        .retain_hmmer_hits
        .as_deref()
        .map(load_hmmer_hits)
        .transpose()?
        .unwrap_or_default();
    for (label, hits) in [("MMseqs2", &mmseqs), ("blastp", &blastp), ("hmmer", &hmmer)] {
        if !hits.is_empty() {
            println!(
                "Found {} ORF{} with {label} hit{}",
                hits.len(),
                if hits.len() == 1 { "" } else { "s" },
                if hits.len() == 1 { "" } else { "s" }
            );
        }
    }
    println!("Done.");
    println!("Step 3: Deciding upon final ORFs");
    println!("Loading LongOrfs output from {}", output_dir.display());

    let pep_records = read_fasta_with_headers(&p_pep)?;
    let cds_records = read_fasta_with_headers(&p_cds)?;
    let cds_map: BTreeMap<String, String> =
        cds_records.into_iter().map(|r| (r.id, r.seq)).collect();
    let gff_text =
        std::fs::read_to_string(&p_gff3).map_err(|e| format!("{}: {e}", p_gff3.display()))?;
    let transcript_to_gene = parse_gene_map(&gff_text);
    let (gff_blocks, gff_order, transcript_lengths) = parse_gff_blocks(&gff_text);

    let mut orfs = BTreeMap::new();
    let mut pep_order = Vec::new();
    for rec in pep_records {
        let id = rec.id.clone();
        let orf = parse_orf(rec, &cds_map)?;
        pep_order.push(id.clone());
        orfs.insert(id, orf);
    }

    let mut initially_selected = BTreeSet::new();
    for id in &pep_order {
        let orf = &orfs[id];
        let score = scores
            .get(id)
            .ok_or_else(|| format!("missing PSAURON score for {id}"))?;
        let homology = mmseqs.contains(id) || blastp.contains(id) || hmmer.contains(id);
        if !(score.selected || length_selected.contains(id) || homology) {
            continue;
        }
        if args.complete_orfs_only && orf.partial {
            continue;
        }
        initially_selected.insert(id.clone());
    }

    let mut selected = if args.all_good {
        initially_selected.clone()
    } else {
        println!("Selecting single best ORF per transcript");
        select_single_best(
            &initially_selected,
            &orfs,
            &scores,
            &mmseqs,
            &blastp,
            &hmmer,
        )
    };

    if args.discard_encapsulated {
        let encapsulated = find_encapsulated(&selected, &orfs);
        println!(
            "Removing {} encapsulated ORF{}",
            encapsulated.len(),
            if encapsulated.len() == 1 { "" } else { "s" }
        );
        selected = selected.difference(&encapsulated).cloned().collect();
    }

    println!("Writing final output to current working directory");
    let base = basename(&args.transcripts);
    write_final(
        &base,
        &selected,
        &pep_order,
        &orfs,
        &scores,
        &transcript_to_gene,
        &gff_blocks,
        &gff_order,
        &transcript_lengths,
    )?;
    Ok(())
}

fn transcript_of(id: &str) -> String {
    id.rsplit_once('.').map(|x| x.0).unwrap_or(id).to_string()
}

fn load_readfq(path: &str) -> Result<Vec<(String, String, Option<String>)>, String> {
    let file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let reader: Box<dyn BufRead> = if path.to_lowercase().ends_with(".gz") {
        Box::new(BufReader::with_capacity(
            1024 * 1024,
            flate2::read::GzDecoder::new(file),
        ))
    } else {
        Box::new(BufReader::with_capacity(1024 * 1024, file))
    };
    let mut parser = Readfq::new(reader);
    let mut out = Vec::new();
    while let Some(rec) = parser.next_record().map_err(|e| e.to_string())? {
        out.push(rec);
    }
    Ok(out)
}

fn read_fasta_with_headers(path: &Path) -> Result<Vec<FastaRecord>, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut reader = BufReader::with_capacity(1024 * 1024, file);
    let mut line = String::new();
    let mut records = Vec::new();
    let mut current: Option<FastaRecord> = None;
    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        let text = line.trim_end_matches(['\n', '\r']);
        if let Some(h) = text.strip_prefix('>') {
            if let Some(prev) = current.take() {
                records.push(prev);
            }
            current = Some(FastaRecord {
                header: h.to_string(),
                id: h.split(' ').next().unwrap_or("").to_string(),
                seq: String::new(),
            });
        } else if let Some(cur) = &mut current {
            cur.seq.push_str(text);
        }
    }
    if let Some(prev) = current {
        records.push(prev);
    }
    Ok(records)
}

fn parse_orf(rec: FastaRecord, cds_map: &BTreeMap<String, String>) -> Result<OrfRecord, String> {
    let fields: Vec<&str> = rec.header.split(' ').collect();
    let location = fields
        .last()
        .ok_or_else(|| format!("bad PEP header: {}", rec.header))?
        .to_string();
    let open = location
        .rfind('(')
        .ok_or_else(|| format!("bad location: {location}"))?;
    let strand = location[open + 1..]
        .chars()
        .next()
        .ok_or("missing strand")?;
    let coords_owner = location[..open]
        .rsplit_once(':')
        .map(|x| x.1)
        .unwrap_or(&location[..open]);
    let (a, b) = coords_owner
        .split_once('-')
        .ok_or_else(|| format!("bad coordinates: {location}"))?;
    let a: i64 = a.parse().map_err(|e| format!("{location}: {e}"))?;
    let b: i64 = b.parse().map_err(|e| format!("{location}: {e}"))?;
    let low = a.min(b);
    let high = a.max(b);
    let threeprime = if strand == '+' { high } else { low };
    let orf_type = fields
        .get(1)
        .and_then(|s| s.strip_prefix("type:"))
        .unwrap_or("")
        .to_string();
    let prot_len = fields
        .get(2)
        .and_then(|s| s.strip_prefix("len:"))
        .unwrap_or("")
        .to_string();
    let partial = rec.header.contains("5prime_partial")
        || rec.header.contains("3prime_partial")
        || rec.header.contains("ORF type:internal");
    let cds = cds_map
        .get(&rec.id)
        .cloned()
        .ok_or_else(|| format!("missing CDS for {}", rec.id))?;
    Ok(OrfRecord {
        transcript: transcript_of(&rec.id),
        low,
        high,
        strand,
        threeprime,
        partial,
        orf_type,
        prot_len,
        location,
        header: rec.header,
        pep: rec.seq,
        cds,
    })
}

fn load_scores(
    path: &Path,
    all_frame: bool,
    cutoff: f64,
) -> Result<BTreeMap<String, ScoreRow>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let header_skip = if all_frame { 3 } else { 2 };
    let mut out = BTreeMap::new();
    for line in text.lines().skip(header_skip + 1) {
        if line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() < 3 {
            return Err(format!("bad PSAURON row: {line}"));
        }
        let id = cols[0].split(' ').next().unwrap_or("").to_string();
        let score: f64 = cols[2]
            .parse()
            .map_err(|e| format!("bad score in {line}: {e}"))?;
        let selected = if all_frame {
            let mut sum = 0.0;
            for value in &cols[3..] {
                sum += value
                    .parse::<f64>()
                    .map_err(|e| format!("bad out-frame score in {line}: {e}"))?;
            }
            score > cutoff && sum / ((cols.len() - 3) as f64) < cutoff
        } else {
            score > cutoff
        };
        out.insert(id, ScoreRow { score, selected });
    }
    Ok(out)
}

fn load_tab_hits(path: &str) -> Result<BTreeSet<String>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    Ok(text
        .lines()
        .filter(|l| !l.is_empty())
        .filter_map(|l| l.split('\t').next())
        .map(str::to_string)
        .collect())
}

fn load_hmmer_hits(path: &str) -> Result<BTreeSet<String>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    Ok(text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .filter_map(|l| l.split('\t').next())
        .map(str::to_string)
        .collect())
}

fn parse_gene_map(text: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() < 9 || fields[2] != "gene" {
            continue;
        }
        let attrs = fields[8];
        let mut gene = attrs
            .split("ID=")
            .nth(1)
            .and_then(|s| s.split('~').next())
            .unwrap_or("")
            .to_string();
        if let Some(stripped) = gene.strip_prefix("GENE.") {
            gene = stripped.to_string();
        }
        let orf = attrs
            .split("~~")
            .nth(1)
            .and_then(|s| s.split(';').next())
            .unwrap_or("");
        out.insert(transcript_of(orf), gene);
    }
    out
}

fn parse_gff_blocks(text: &str) -> (BTreeMap<String, String>, Vec<String>, BTreeMap<String, i64>) {
    let mut blocks = BTreeMap::new();
    let mut order = Vec::new();
    let mut lengths = BTreeMap::new();
    let mut id = String::new();
    let mut block = String::new();
    for line in text.lines() {
        if id.is_empty() {
            if line.is_empty() {
                continue;
            }
            id = line
                .split('~')
                .last()
                .and_then(|s| s.split(';').next())
                .unwrap_or("")
                .to_string();
            if let Some(n) = line.split('\t').nth(4).and_then(|s| s.parse().ok()) {
                lengths.insert(id.clone(), n);
            }
        }
        block.push_str(line);
        block.push('\n');
        if line.is_empty() {
            if !id.is_empty() {
                order.push(id.clone());
                blocks.insert(id.clone(), std::mem::take(&mut block));
            }
            id.clear();
        }
    }
    (blocks, order, lengths)
}

fn has_homology(
    id: &str,
    mmseqs: &BTreeSet<String>,
    blastp: &BTreeSet<String>,
    hmmer: &BTreeSet<String>,
) -> bool {
    mmseqs.contains(id) || blastp.contains(id) || hmmer.contains(id)
}

fn select_single_best(
    initial: &BTreeSet<String>,
    orfs: &BTreeMap<String, OrfRecord>,
    scores: &BTreeMap<String, ScoreRow>,
    mmseqs: &BTreeSet<String>,
    blastp: &BTreeSet<String>,
    hmmer: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut best: BTreeMap<String, String> = BTreeMap::new();
    for id in initial {
        let orf = &orfs[id];
        let homology = has_homology(id, mmseqs, blastp, hmmer);
        let psauron = scores[id].selected;
        let replace = match best.get(&orf.transcript) {
            None => true,
            Some(old_id) => {
                let old = &orfs[old_id];
                let old_homology = has_homology(old_id, mmseqs, blastp, hmmer);
                let old_psauron = scores[old_id].selected;
                if homology != old_homology {
                    homology
                } else if !homology && psauron != old_psauron {
                    psauron
                } else {
                    orf.length() > old.length()
                }
            }
        };
        if replace {
            best.insert(orf.transcript.clone(), id.clone());
        }
    }

    let mut shared: BTreeMap<(String, char, i64), BTreeSet<String>> = BTreeMap::new();
    for id in initial {
        let o = &orfs[id];
        shared
            .entry((o.transcript.clone(), o.strand, o.threeprime))
            .or_default()
            .insert(id.clone());
    }
    let mut selected: BTreeSet<String> = best.values().cloned().collect();
    for id in best.values().cloned().collect::<BTreeSet<_>>() {
        let partial = &orfs[&id];
        if !partial.partial {
            continue;
        }
        let partial_homology = has_homology(&id, mmseqs, blastp, hmmer);
        let partial_psauron = scores[&id].selected;
        let mut replacement: Option<(String, i64)> = None;
        if let Some(alts) = shared.get(&(
            partial.transcript.clone(),
            partial.strand,
            partial.threeprime,
        )) {
            for alt in alts {
                let candidate = &orfs[alt];
                if candidate.partial {
                    continue;
                }
                let homology = has_homology(alt, mmseqs, blastp, hmmer);
                if partial_homology && !homology {
                    continue;
                }
                if partial_psauron && !scores[alt].selected {
                    continue;
                }
                if replacement
                    .as_ref()
                    .map_or(true, |(_, len)| candidate.length() > *len)
                {
                    replacement = Some((alt.clone(), candidate.length()));
                }
            }
        }
        if let Some((new, _)) = replacement {
            selected.remove(&id);
            selected.insert(new);
        }
    }
    selected
}

fn find_encapsulated(
    selected: &BTreeSet<String>,
    orfs: &BTreeMap<String, OrfRecord>,
) -> BTreeSet<String> {
    let mut groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for id in selected {
        groups
            .entry(orfs[id].transcript.clone())
            .or_default()
            .push(id.clone());
    }
    let mut out = BTreeSet::new();
    for ids in groups.values() {
        let mut ids = ids.clone();
        ids.sort_by(|a, b| {
            let x = &orfs[a];
            let y = &orfs[b];
            (x.low, -x.high).cmp(&(y.low, -y.high))
        });
        let mut high = i64::MIN;
        for id in ids {
            let o = &orfs[&id];
            if o.high <= high {
                out.insert(id);
            } else {
                high = o.high;
            }
        }
    }
    out
}

fn write_final(
    base: &str,
    selected: &BTreeSet<String>,
    pep_order: &[String],
    orfs: &BTreeMap<String, OrfRecord>,
    scores: &BTreeMap<String, ScoreRow>,
    transcript_to_gene: &BTreeMap<String, String>,
    gff_blocks: &BTreeMap<String, String>,
    gff_order: &[String],
    transcript_lengths: &BTreeMap<String, i64>,
) -> Result<(), String> {
    for id in selected {
        let o = orfs
            .get(id)
            .ok_or_else(|| format!("missing PEP record for {id}"))?;
        if !transcript_to_gene.contains_key(&o.transcript) {
            return Err(format!("missing gene mapping for {}", o.transcript));
        }
        if !gff_blocks.contains_key(id) || !transcript_lengths.contains_key(id) {
            return Err(format!("missing GFF block or transcript length for {id}"));
        }
        if !scores.contains_key(id) {
            return Err(format!("missing PSAURON score for {id}"));
        }
    }
    let mut pep =
        BufWriter::new(File::create(format!("{base}.TD2.pep")).map_err(|e| e.to_string())?);
    let mut cds =
        BufWriter::new(File::create(format!("{base}.TD2.cds")).map_err(|e| e.to_string())?);
    for id in pep_order {
        if !selected.contains(id) {
            continue;
        }
        let o = &orfs[id];
        let mut gene = transcript_to_gene
            .get(&o.transcript)
            .cloned()
            .ok_or_else(|| format!("missing gene mapping for {}", o.transcript))?;
        if gene == o.transcript {
            gene = format!("GENE.{}", o.transcript);
        }
        let description = format!(
            ">{} {}~~{}  ORF type:{} ({}),psauron_score={:.3} len:{} {}\n",
            id, gene, id, o.orf_type, o.strand, scores[id].score, o.prot_len, o.location
        );
        pep.write_all(description.as_bytes())
            .map_err(|e| e.to_string())?;
        cds.write_all(description.as_bytes())
            .map_err(|e| e.to_string())?;
        write_60(&mut pep, &o.pep)?;
        write_60(&mut cds, &o.cds)?;
    }
    pep.flush().map_err(|e| e.to_string())?;
    cds.flush().map_err(|e| e.to_string())?;

    let mut gff =
        BufWriter::new(File::create(format!("{base}.TD2.gff3")).map_err(|e| e.to_string())?);
    for id in gff_order {
        if selected.contains(id) {
            gff.write_all(
                gff_blocks
                    .get(id)
                    .ok_or_else(|| format!("missing GFF block for {id}"))?
                    .as_bytes(),
            )
            .map_err(|e| e.to_string())?;
        }
    }
    gff.flush().map_err(|e| e.to_string())?;

    let mut bed =
        BufWriter::new(File::create(format!("{base}.TD2.bed")).map_err(|e| e.to_string())?);
    writeln!(bed, "track name='{base}.TD2.gff3'").map_err(|e| e.to_string())?;
    for id in pep_order {
        if !selected.contains(id) {
            continue;
        }
        let o = &orfs[id];
        let chrom_end = transcript_lengths
            .get(id)
            .ok_or_else(|| format!("missing transcript length for {id}"))?;
        let name = format!(
            "ID={};{}",
            id,
            o.header.split(' ').skip(1).collect::<Vec<_>>().join(";")
        );
        let score = (scores[id].score * 1000.0) as i64;
        let coord = o
            .location
            .rsplit_once(':')
            .map(|x| x.1)
            .unwrap_or(&o.location);
        // Frozen TD2 BED quirk: split("-") also splits the minus-strand
        // suffix, so 665-219(-) yields second field 219( and [:-3] => 2.
        let mut coord_fields = coord.split('-');
        let start = coord_fields
            .next()
            .ok_or_else(|| format!("bad BED coordinates: {}", o.location))?;
        let end_raw = coord_fields
            .next()
            .ok_or_else(|| format!("bad BED coordinates: {}", o.location))?;
        let end = &end_raw[..end_raw.len().saturating_sub(3)];
        writeln!(
            bed,
            "{}\t0\t{}\t{}\t{}\t{}\t{}\t{}\t0\t1\t{}\t0",
            o.transcript, chrom_end, name, score, o.strand, start, end, chrom_end
        )
        .map_err(|e| e.to_string())?;
    }
    bed.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn write_60<W: Write>(writer: &mut W, seq: &str) -> Result<(), String> {
    for chunk in seq.as_bytes().chunks(60) {
        writer.write_all(chunk).map_err(|e| e.to_string())?;
        writer.write_all(b"\n").map_err(|e| e.to_string())?;
    }
    if seq.is_empty() {
        writer.write_all(b"\n").map_err(|e| e.to_string())?;
    }
    Ok(())
}

pub fn gc_content(seq: &str) -> f64 {
    let gc = seq
        .bytes()
        .filter(|b| matches!(b, b'G' | b'C' | b'g' | b'c'))
        .count();
    gc as f64 / seq.len() as f64
}

pub fn er(n: f64, p: f64) -> f64 {
    if n == 0.0 || p >= 1.0 {
        return 0.0;
    }
    let q = 1.0 - p;
    let denominator = (1.0 / p).ln();
    let value = (n * q).ln() / denominator + EULER_GAMMA / denominator - 0.5;
    if value.is_finite() {
        value
    } else {
        0.0
    }
}

pub fn vr(n: f64, p: f64) -> f64 {
    if n == 0.0 {
        return 0.0;
    }
    let value = std::f64::consts::PI.powi(2) / (6.0 * (1.0 / p).ln().powi(2)) + 1.0 / 12.0;
    if value.is_finite() {
        value
    } else {
        0.0
    }
}

pub fn length_at_fdr(transcript_length: usize, gc: f64, fdr: f64) -> f64 {
    let p_taa = (0.5 * (1.0 - gc)).powi(3);
    let p_tag = (0.5 * (1.0 - gc)).powi(2) * (0.5 * gc);
    let p_tga = (0.5 * (1.0 - gc)).powi(2) * (0.5 * gc);
    let p_stop = p_taa + p_tag + p_tga;
    if p_stop == 0.0 {
        return 2f64.powi(31);
    }
    let coin_flips = transcript_length as f64 / 3.0;
    if coin_flips == 0.0 {
        // scipy gumbel_r.ppf(..., scale=0) returns NaN (and warns).
        return f64::NAN;
    }
    let mean = er(coin_flips, 1.0 - p_stop);
    let var = vr(coin_flips, 1.0 - p_stop);
    let std = var.sqrt();
    let fdr_multiframe = 1.0 - (1.0 - fdr).powf(1.0 / 6.0);
    let beta = std * 6.0f64.sqrt() / std::f64::consts::PI;
    let mu = mean - EULER_GAMMA * beta;
    (mu - beta * (-(1.0 - fdr_multiframe).ln()).ln()) * 3.0
}

fn psauron_translate(seq: &str) -> Result<Vec<u8>, String> {
    let normalized = seq.to_ascii_uppercase().replace('N', "A");
    let translator =
        td2rs_core::translator::Translator::new(1, false, false).map_err(|e| e.to_string())?;
    let translation = translator
        .translate(&normalized)
        .map_err(|e| e.to_string())?;
    Ok(translation.protein.bytes().filter(|b| *b != b'*').collect())
}

fn psauron_translate_alternate(seq: &str) -> Result<Vec<u8>, String> {
    let aa = psauron_translate(seq)?;
    if aa.is_empty() {
        // PSAURON 1.1.3 substitutes this sentinel for an all-stop/empty ARF.
        Ok(b"GALDALFELVIS".to_vec())
    } else {
        Ok(aa)
    }
}

fn psauron_reverse_complement(seq: &str) -> String {
    seq.bytes()
        .rev()
        .map(|b| match b {
            b'A' => 'T',
            b'T' => 'A',
            b'G' => 'C',
            b'C' => 'G',
            _ => 'A',
        })
        .collect()
}

fn psauron_tail(seq: &str, start: usize) -> &str {
    if start >= seq.len() {
        ""
    } else {
        &seq[start..]
    }
}

fn psauron_is_protein(score: f64, out_of_frame_mean: f64, all_frame: bool, cutoff: f64) -> bool {
    // PSAURON's --outframe stays at its default 0.5: TD2/external only passes
    // --inframe, including when --precise changes the in-frame cutoff to 0.9.
    score >= cutoff && (!all_frame || out_of_frame_mean <= 0.5)
}

fn score_aa_sequences(sequences: &[Vec<u8>], threads: usize) -> Result<Vec<f64>, String> {
    if sequences.is_empty() {
        return Ok(Vec::new());
    }
    let lengths: Vec<usize> = sequences.iter().map(Vec::len).collect();
    let order = td2rs_infer::numpy_argsort_lengths(&lengths)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .map_err(|e| e.to_string())?;
    // Each rayon worker optimizes the embedded model once. Indexed par_chunks
    // collect keeps global batch order; unscrambling restores input order.
    let chunk_results: Vec<Result<Vec<f64>, String>> = pool.install(|| {
        order
            .par_chunks(100)
            .map_init(td2rs_infer::OnnxScorer::embedded, |scorer, chunk| {
                let scorer = scorer.as_ref().map_err(|e| e.clone())?;
                let batch: Vec<Vec<u8>> = chunk.iter().map(|i| sequences[*i].clone()).collect();
                scorer.score_batch(&batch)
            })
            .collect()
    });
    let mut scores = vec![0.0; sequences.len()];
    for (chunk, values) in order.chunks(100).zip(chunk_results) {
        let values = values?;
        if values.len() != chunk.len() {
            return Err("ONNX batch score count mismatch".to_string());
        }
        for (i, value) in chunk.iter().zip(values) {
            scores[*i] = value;
        }
    }
    Ok(scores)
}
fn python_round5(value: f64) -> String {
    let mut text = format!("{value:.5}");
    if let Some(dot) = text.find('.') {
        while text.len() > dot + 2 && text.ends_with('0') {
            text.pop();
        }
    }
    text
}

fn run_psauron_onnx(args: &PredictArgs, cds: &Path, score: &Path) -> Result<(), String> {
    println!("Using embedded ONNX PSAURON 1.1.3 model (tract backend)");
    println!("Embedded ONNX batch threads: {}", args.threads.max(1));
    let records = load_readfq(cds.to_str().ok_or("non-UTF8 CDS path")?)?;
    if records.is_empty() {
        return Err("no CDS records to score".to_string());
    }
    let mut inframe = Vec::with_capacity(records.len());
    let mut alternate: Vec<Vec<u8>> = Vec::new();
    for (name, seq, _) in &records {
        if !seq.is_ascii() {
            return Err(format!("non-ASCII CDS sequence in PSAURON record {name}"));
        }
        inframe.push(psauron_translate(seq)?);
        if args.psauron_all_frame {
            let normalized = seq.to_ascii_uppercase().replace('N', "A");
            let rc = psauron_reverse_complement(&normalized);
            for frame in [
                psauron_tail(&normalized, 1).to_string(),
                psauron_tail(&normalized, 2).to_string(),
                rc.clone(),
                psauron_tail(&rc, 1).to_string(),
                psauron_tail(&rc, 2).to_string(),
            ] {
                alternate.push(psauron_translate_alternate(&frame)?);
            }
        }
    }
    let in_scores = score_aa_sequences(&inframe, args.threads)?;
    let alt_scores = if args.psauron_all_frame {
        score_aa_sequences(&alternate, args.threads)?
    } else {
        Vec::new()
    };
    let mut rows = Vec::new();
    let mut true_count = 0usize;
    for (i, (name, _, _)) in records.iter().enumerate() {
        let score = in_scores[i];
        let mut alt = [0.0; 5];
        let mut mean = 0.0;
        if args.psauron_all_frame {
            alt.copy_from_slice(&alt_scores[i * 5..i * 5 + 5]);
            mean = alt.iter().sum::<f64>() / 5.0;
        }
        let is_protein =
            psauron_is_protein(score, mean, args.psauron_all_frame, args.psauron_cutoff);
        if is_protein {
            true_count += 1;
        }
        rows.push((name.replace(',', ""), score, alt, mean, is_protein));
    }
    let overall = true_count as f64 / rows.len() as f64 * 100.0;
    let mut out = BufWriter::new(File::create(score).map_err(|e| e.to_string())?);
    writeln!(out, "TD2RS.Predict embedded ONNX PSAURON 1.1.3").map_err(|e| e.to_string())?;
    writeln!(out, "psauron score: {:.1}", overall).map_err(|e| e.to_string())?;
    if args.psauron_all_frame {
        writeln!(
            out,
            "NOTE: alternate reading frames may not contain valid ORFs"
        )
        .map_err(|e| e.to_string())?;
        writeln!(out, "description,psauron_is_protein,in_frame_score,forward_frame2_score,forward_frame3_score,reverse_frame1_score,reverse_frame2_score,reverse_frame3_score,mean_out_of_frame_score").map_err(|e| e.to_string())?;
        for (name, score, alt, mean, is_protein) in rows {
            writeln!(
                out,
                "{name},{},{},{},{},{},{},{},{}",
                if is_protein { "True" } else { "False" },
                python_round5(score),
                python_round5(alt[0]),
                python_round5(alt[1]),
                python_round5(alt[2]),
                python_round5(alt[3]),
                python_round5(alt[4]),
                python_round5(mean)
            )
            .map_err(|e| e.to_string())?;
        }
    } else {
        writeln!(out, "description,psauron_is_protein,in-frame_score")
            .map_err(|e| e.to_string())?;
        for (name, score, _, _, is_protein) in rows {
            writeln!(
                out,
                "{name},{},{}",
                if is_protein { "True" } else { "False" },
                python_round5(score)
            )
            .map_err(|e| e.to_string())?;
        }
    }
    out.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn psauron_command(args: &PredictArgs, input: &Path, output: &Path) -> Command {
    let mut cmd = Command::new("psauron");
    cmd.arg("-i")
        .arg(input)
        .arg("-o")
        .arg(output)
        .arg("-m")
        .arg("0")
        .arg("--inframe")
        .arg(args.psauron_cutoff.to_string());
    if !args.psauron_all_frame {
        cmd.arg("-s");
    }
    if args.verbose {
        cmd.arg("-v");
    }
    if args.psauron_cpu {
        cmd.arg("-c");
    }
    cmd.env("PYTHONWARNINGS", "ignore");
    cmd
}

fn run_psauron(
    args: &PredictArgs,
    cds: &Path,
    score: &Path,
    output_dir: &Path,
) -> Result<(), String> {
    if args.reuse_psauron {
        if !score.exists() {
            return Err(format!(
                "--reuse-psauron requested but {} is missing",
                score.display()
            ));
        }
        println!("Reusing existing PSAURON scores at {}", score.display());
        return Ok(());
    }
    if args.psauron_engine == "onnx" {
        return run_psauron_onnx(args, cds, score);
    }
    if args.threads <= 1 {
        println!("Using external PSAURON: one process (Python/PSAURON required)");
        let mut cmd = psauron_command(args, cds, score);
        let status = if args.verbose {
            cmd.status()
                .map_err(|e| format!("failed to start psauron: {e}; external mode requires Python/PSAURON on PATH (or use --psauron-engine onnx)"))?
        } else {
            cmd.stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map_err(|e| format!("failed to start psauron: {e}; external mode requires Python/PSAURON on PATH (or use --psauron-engine onnx)"))?
        };
        if !status.success() {
            return Err(format!("psauron exited with {status}"));
        }
        return Ok(());
    }
    run_psauron_parallel(args, cds, score, output_dir)
}

fn run_psauron_parallel(
    args: &PredictArgs,
    cds: &Path,
    score: &Path,
    output_dir: &Path,
) -> Result<(), String> {
    let parts = output_dir.join(format!(".td2rs_psauron_parts_{}", std::process::id()));
    // Never recursively delete a fixed user-visible directory. A per-process
    // path also prevents concurrent/failed reruns from racing on the same CSVs.
    std::fs::create_dir(&parts).map_err(|e| format!("cannot create {}: {e}", parts.display()))?;
    let records = load_readfq(cds.to_str().ok_or("non-UTF8 CDS path")?)?;
    if records.is_empty() {
        return Err("no CDS records to score".to_string());
    }

    // PSAURON sorts by stop-removed AA length and uses gene_batch_size=100.
    // Assign whole global batches to workers. Re-sorting inside each worker then
    // reconstructs exactly the original batch-size/padding groups, avoiding
    // one-last-digit score drift from unrelated sequences sharing a tensor.
    let translator =
        td2rs_core::translator::Translator::new(1, false, false).map_err(|e| e.to_string())?;
    let mut aa_lengths = Vec::with_capacity(records.len());
    for (_, seq, _) in &records {
        let normalized = seq.to_ascii_uppercase().replace('N', "A");
        let translation = translator
            .translate(&normalized)
            .map_err(|e| e.to_string())?;
        aa_lengths.push(translation.protein.bytes().filter(|b| *b != b'*').count());
    }
    // Reuse the M4-validated NumPy-compatible in-process implementation.
    // This preserves equal-length batch membership without a Python sidecar.
    let sorted_indices = td2rs_infer::numpy_argsort_lengths(&aa_lengths)
        .map_err(|e| format!("NumPy-compatible PSAURON argsort failed: {e}"))?;
    let batches: Vec<Vec<usize>> = sorted_indices.chunks(100).map(|x| x.to_vec()).collect();
    let jobs = args.threads.min(batches.len());
    println!(
        "Using external PSAURON: parallel partitions={jobs}, batch_size=100 (Python/PSAURON required)"
    );
    let mut partitions: Vec<Vec<usize>> = (0..jobs).map(|_| Vec::new()).collect();
    for (batch_index, batch) in batches.iter().enumerate() {
        partitions[batch_index % jobs].extend(batch.iter().copied());
    }
    let original_order: BTreeMap<String, usize> = records
        .iter()
        .enumerate()
        .map(|(i, (name, _, _))| (name.clone(), i))
        .collect();

    let mut paths = Vec::new();
    for (part, indices) in partitions.iter().enumerate() {
        let path = parts.join(format!("part_{part:04}.fa"));
        let mut writer = BufWriter::new(File::create(&path).map_err(|e| e.to_string())?);
        for i in indices {
            let (name, seq, _) = &records[*i];
            writeln!(writer, ">{name}\n{seq}").map_err(|e| e.to_string())?;
        }
        writer.flush().map_err(|e| e.to_string())?;
        paths.push(path);
    }

    let mut children = Vec::new();
    for (i, input) in paths.iter().enumerate() {
        let output = parts.join(format!("part_{i:04}.csv"));
        let log =
            File::create(parts.join(format!("part_{i:04}.log"))).map_err(|e| e.to_string())?;
        let log_err = log.try_clone().map_err(|e| e.to_string())?;
        let mut cmd = psauron_command(args, input, &output);
        cmd.env("OMP_NUM_THREADS", "1")
            .env("MKL_NUM_THREADS", "1")
            .env("OPENBLAS_NUM_THREADS", "1");
        if !args.verbose {
            cmd.stdout(Stdio::from(log)).stderr(Stdio::from(log_err));
        }
        match cmd.spawn() {
            Ok(child) => children.push((i, child, output)),
            Err(e) => {
                for (_, child, _) in &mut children {
                    let _ = child.kill();
                    let _ = child.wait();
                }
                return Err(format!("failed to start psauron partition {i}: {e}; external mode requires Python/PSAURON on PATH (or use --psauron-engine onnx)"));
            }
        }
    }
    let mut outputs = Vec::new();
    let mut failure = None;
    for (i, child, output) in &mut children {
        match child.wait() {
            Ok(status) if status.success() => outputs.push(output.clone()),
            Ok(status) => {
                failure = Some(format!("psauron partition {i} exited with {status}"));
                break;
            }
            Err(e) => {
                failure = Some(format!("failed waiting for psauron partition {i}: {e}"));
                break;
            }
        }
    }
    if let Some(e) = failure {
        for (_, child, _) in &mut children {
            let _ = child.kill();
            let _ = child.wait();
        }
        return Err(e);
    }

    let mut data: Vec<(usize, String)> = Vec::new();
    let mut true_count = 0usize;
    let mut header = None;
    for output in outputs {
        let text =
            std::fs::read_to_string(&output).map_err(|e| format!("{}: {e}", output.display()))?;
        let skip = if args.psauron_all_frame { 3 } else { 2 };
        let lines: Vec<&str> = text.lines().collect();
        if lines.len() <= skip {
            return Err(format!(
                "empty PSAURON partition output: {}",
                output.display()
            ));
        }
        let part_header = lines[skip].to_string();
        if let Some(expected) = &header {
            if expected != &part_header {
                return Err(format!(
                    "inconsistent PSAURON partition header: {}",
                    output.display()
                ));
            }
        } else {
            header = Some(part_header);
        }
        for line in &lines[skip + 1..] {
            if line.is_empty() {
                continue;
            }
            if line.split(',').nth(1) == Some("True") {
                true_count += 1;
            }
            let id = line
                .split(',')
                .next()
                .unwrap_or("")
                .split(' ')
                .next()
                .unwrap_or("");
            let index = original_order
                .get(id)
                .ok_or_else(|| format!("unknown PSAURON output ID {id}"))?;
            data.push((*index, (*line).to_string()));
        }
    }
    data.sort_by_key(|(i, _)| *i);
    let mut seen = BTreeSet::new();
    for (index, _) in &data {
        if !seen.insert(*index) {
            return Err(format!(
                "duplicate PSAURON output row for input index {index}"
            ));
        }
    }
    if data.len() != records.len() {
        return Err(format!(
            "PSAURON output row count mismatch: expected {}, got {}",
            records.len(),
            data.len()
        ));
    }
    let mut out = BufWriter::new(File::create(score).map_err(|e| e.to_string())?);
    writeln!(
        out,
        "TD2RS.Predict external PSAURON parallel partitions={jobs} batch_size=100"
    )
    .map_err(|e| e.to_string())?;
    let overall = if data.is_empty() {
        0.0
    } else {
        true_count as f64 / data.len() as f64 * 100.0
    };
    writeln!(out, "psauron score: {:.1}", overall).map_err(|e| e.to_string())?;
    if args.psauron_all_frame {
        writeln!(
            out,
            "NOTE: alternate reading frames may not contain valid ORFs"
        )
        .map_err(|e| e.to_string())?;
    }
    writeln!(out, "{}", header.ok_or("missing PSAURON header")?).map_err(|e| e.to_string())?;
    for (_, line) in data {
        writeln!(out, "{line}").map_err(|e| e.to_string())?;
    }
    out.flush().map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_defaults_prefer_external_and_bounded_parallelism() {
        let args = PredictArgs::try_parse_from(["TD2RS.Predict", "-t", "input.fa"])
            .expect("default Predict arguments");
        assert_eq!(args.psauron_engine, "external");
        assert!((1..=16).contains(&args.threads));
    }

    #[test]
    fn engine_onnx_remains_explicitly_selectable() {
        let args = PredictArgs::try_parse_from([
            "TD2RS.Predict",
            "-t",
            "input.fa",
            "--psauron-engine",
            "onnx",
            "-@",
            "3",
        ])
        .expect("explicit ONNX arguments");
        assert_eq!(args.psauron_engine, "onnx");
        assert_eq!(args.threads, 3);
    }

    #[test]
    fn psauron_empty_alternate_frame_uses_sentinel() {
        assert_eq!(psauron_translate("TAATAA").unwrap(), b"".to_vec());
        assert_eq!(
            psauron_translate_alternate("TAATAA").unwrap(),
            b"GALDALFELVIS".to_vec()
        );
        assert_eq!(
            psauron_translate_alternate("ATGGCC").unwrap(),
            b"MA".to_vec()
        );
    }

    #[test]
    fn psauron_short_frames_and_cutoffs_match_python() {
        assert_eq!(psauron_tail("", 1), "");
        assert_eq!(psauron_tail("A", 1), "");
        assert_eq!(psauron_tail("A", 2), "");
        assert_eq!(psauron_tail("AT", 2), "");
        assert_eq!(psauron_tail("ATG", 2), "G");
        assert!(!psauron_is_protein(0.95, 0.70, true, 0.5));
        assert!(!psauron_is_protein(0.95, 0.70, true, 0.9));
        assert!(psauron_is_protein(0.95, 0.40, true, 0.9));
        assert!(psauron_is_protein(0.90, 0.90, false, 0.9));
        assert!(!psauron_is_protein(0.89, 0.0, false, 0.9));
    }

    #[test]
    fn math_reference_values() {
        assert_eq!(er(0.0, 0.5), 0.0);
        assert_eq!(er(100.0, 1.0), 0.0);
        assert_eq!(vr(0.0, 0.5), 0.0);
        assert_eq!(length_at_fdr(10000, 1.0, 0.05), 2147483648.0);
        assert!((gc_content("GGCCAAA") - 4.0 / 7.0).abs() < 1e-15);
        let low = length_at_fdr(1000, 0.30, 0.05);
        let high = length_at_fdr(1000, 0.70, 0.05);
        assert!(high > low && low > 0.0);
        assert!(length_at_fdr(10000, 0.5, 0.001) > length_at_fdr(10000, 0.5, 0.1));
        assert!(length_at_fdr(0, 0.0, 0.1).is_nan());
        let scipy_reference: [(usize, f64, f64, f64); 10] = [
            (1, 0.0, 0.1, 17.947956193962302),
            (1000, 0.0, 0.01, 225.95742980471002),
            (1000, 0.3, 0.05, 289.2438061411213),
            (5000, 0.42, 0.05, 454.71253359437947),
            (10000, 0.5, 0.1, 566.752506085671),
            (10000, 0.5, 0.001, 857.7690878534913),
            (50000, 0.5, 0.05, 712.3062912813512),
            (1000, 0.7, 0.05, 1026.0960441598413),
            (5000, 0.42, 0.005, 568.042836291706),
            (3, 0.61, 0.01, 278.8901052236329),
        ];
        for (n, gc, fdr, expected) in scipy_reference {
            let actual = length_at_fdr(n, gc, fdr);
            let tolerance = 4.0 * f64::EPSILON * expected.abs().max(1.0);
            assert!(
                (actual - expected).abs() <= tolerance,
                "n={n} gc={gc} fdr={fdr}: {actual} != {expected} (tol={tolerance})"
            );
        }
    }

    #[test]
    fn encapsulation_matches_td2_examples() {
        let mut orfs = BTreeMap::new();
        for (id, low, high) in [("a", 0, 100), ("b", 10, 90), ("c", 200, 300)] {
            orfs.insert(
                id.into(),
                OrfRecord {
                    transcript: "t".into(),
                    low,
                    high,
                    strand: '+',
                    threeprime: high,
                    partial: false,
                    orf_type: "complete".into(),
                    prot_len: "1".into(),
                    location: String::new(),
                    header: String::new(),
                    pep: String::new(),
                    cds: String::new(),
                },
            );
        }
        let selected = ["a".to_string(), "b".to_string(), "c".to_string()]
            .into_iter()
            .collect();
        assert_eq!(
            find_encapsulated(&selected, &orfs),
            ["b".to_string()].into_iter().collect()
        );
    }

    fn selection_orf(transcript: &str, low: i64, high: i64, partial: bool) -> OrfRecord {
        OrfRecord {
            transcript: transcript.to_string(),
            low,
            high,
            strand: '+',
            threeprime: high,
            partial,
            orf_type: if partial {
                "5prime_partial".into()
            } else {
                "complete".into()
            },
            prot_len: "1".into(),
            location: String::new(),
            header: String::new(),
            pep: String::new(),
            cds: String::new(),
        }
    }

    #[test]
    fn selection_cascade_and_shared_stop_replacement() {
        let mut orfs = BTreeMap::new();
        let mut scores = BTreeMap::new();
        let mut add = |name: &str, low: i64, high: i64, partial: bool, psauron: bool| {
            orfs.insert(name.to_string(), selection_orf("t", low, high, partial));
            scores.insert(
                name.to_string(),
                ScoreRow {
                    score: if psauron { 0.9 } else { 0.1 },
                    selected: psauron,
                },
            );
        };
        add("t.p1", 1, 100, false, true);
        add("t.p2", 1, 200, false, true);
        add("t.p3", 201, 300, false, true);
        let initial = orfs.keys().cloned().collect();
        let none = BTreeSet::new();
        // Same evidence class: longest p2 wins.
        assert_eq!(
            select_single_best(&initial, &orfs, &scores, &none, &none, &none),
            ["t.p2".to_string()].into_iter().collect()
        );
        // Homology wins even against a longer ORF with PSAURON support.
        let homology = ["t.p1".to_string()].into_iter().collect();
        assert_eq!(
            select_single_best(&initial, &orfs, &scores, &homology, &none, &none),
            ["t.p1".to_string()].into_iter().collect()
        );

        let mut orfs = BTreeMap::new();
        let mut scores = BTreeMap::new();
        for (name, low, high, partial, psauron) in [
            ("t.p1", 1, 200, true, true),
            ("t.p2", 51, 200, false, true),
            ("t.p3", 101, 200, false, true),
        ] {
            orfs.insert(name.to_string(), selection_orf("t", low, high, partial));
            scores.insert(
                name.to_string(),
                ScoreRow {
                    score: 0.9,
                    selected: psauron,
                },
            );
        }
        let initial = orfs.keys().cloned().collect();
        // p1 is initially longest, then the longest complete sharing its stop wins.
        assert_eq!(
            select_single_best(&initial, &orfs, &scores, &none, &none, &none),
            ["t.p2".to_string()].into_iter().collect()
        );
        // A complete replacement that loses the PSAURON class is forbidden.
        scores.get_mut("t.p2").unwrap().selected = false;
        scores.get_mut("t.p3").unwrap().selected = false;
        assert_eq!(
            select_single_best(&initial, &orfs, &scores, &none, &none, &none),
            ["t.p1".to_string()].into_iter().collect()
        );
    }
}
