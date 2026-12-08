// M2: bounded streaming FASTA/gzip -> rayon chunks -> ordered writer.
// Every worker performs ORF finding AND all pep/cds/gff3 post-processing.
// The reorder window is bounded independently of channel capacity: a permit is
// consumed before enqueueing a chunk and returned only after that chunk is
// written. Thus an early slow chunk cannot cause an unbounded BTreeMap.
use super::io::Readfq;
use super::LongOrfsArgs;
use crossbeam_channel::{bounded, Receiver, Sender};
use rayon::ThreadPoolBuilder;
use rusty_rapidgzip::{read_gz, Config as GzipConfig};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Write as FmtWrite;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::os::fd::{IntoRawFd, RawFd};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;
use td2rs_core::longorfs::*;
use td2rs_core::top::{CdsRecord, HeapqTop};
use td2rs_core::translator::{Orf, OrfWorkspace, Translator};

const DEFAULT_CHUNK_RECORDS: usize = 64;
const GZIP_BYTE_CHUNKS: usize = 16;

struct WorkChunk {
    index: usize,
    records: Vec<(String, String)>,
}

struct ChunkOutput {
    pep: String,
    cds: String,
    gff3: String,
    records: usize,
    local_top: Option<Vec<CdsRecord>>,
}

struct ChunkResult {
    index: usize,
    result: Result<ChunkOutput, String>,
}

enum CdsSequence<'a> {
    Ready(Cow<'a, str>),
    /// ASCII-only zero-temporary path for default --top=0 minus-strand CDS.
    Reverse(&'a str),
}

struct ProcessContext {
    translator: Translator,
    min_len_aa: i64,
    abs_min_len_aa: i64,
    len_scale: f64,
    strand_specific: bool,
    complete_orfs_only: bool,
    all_stopless: bool,
    alt_start: bool,
    top: usize,
    gc: String,
    transcript_gene_map: Option<BTreeMap<String, String>>,
    busy_ns: AtomicU64,
    find_ns: AtomicU64,
    format_ns: AtomicU64,
    timing: bool,
}

/// Adapter from rusty-rapidgzip's ordered Arc<Vec<u8>> stream to std::io::Read.
struct GzipChunkReader {
    rx: Receiver<Arc<Vec<u8>>>,
    current: Option<Arc<Vec<u8>>>,
    offset: usize,
}

impl GzipChunkReader {
    fn new(rx: Receiver<Arc<Vec<u8>>>) -> Self {
        Self {
            rx,
            current: None,
            offset: 0,
        }
    }
}

impl Read for GzipChunkReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        loop {
            if let Some(cur) = &self.current {
                if self.offset < cur.len() {
                    let n = out.len().min(cur.len() - self.offset);
                    out[..n].copy_from_slice(&cur[self.offset..self.offset + n]);
                    self.offset += n;
                    return Ok(n);
                }
            }
            match self.rx.recv() {
                Ok(chunk) => {
                    self.current = Some(chunk);
                    self.offset = 0;
                }
                Err(_) => return Ok(0),
            }
        }
    }
}

fn load_gene_map(path: &str) -> Result<BTreeMap<String, String>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut map = BTreeMap::new();
    for line in text.lines() {
        // TD2: gene_id, transcript_id = line.strip().split('\t'): exactly 2 fields.
        let cols: Vec<&str> = line.trim().split('\t').collect();
        if cols.len() != 2 {
            return Err(format!(
                "invalid gene-trans-map line (expected exactly 2 tab-separated columns): {line:?}"
            ));
        }
        map.insert(cols[1].to_string(), cols[0].to_string());
    }
    Ok(map)
}

#[derive(Default)]
struct PipelineWorkspace {
    orfs: OrfWorkspace,
    normalized: String,
    reverse: String,
    normalized_indices: Vec<u8>,
    reverse_indices: Vec<u8>,
}

fn process_chunk(
    work: WorkChunk,
    ctx: &ProcessContext,
    workspace: &mut PipelineWorkspace,
) -> ChunkResult {
    let started = Instant::now();
    let index = work.index;
    let result = (|| -> Result<ChunkOutput, String> {
        let input_nt: usize = work.records.iter().map(|(_, seq)| seq.len()).sum();
        let mut out = ChunkOutput {
            pep: String::with_capacity(input_nt / 2),
            cds: String::with_capacity(input_nt),
            gff3: String::with_capacity(input_nt * 2 / 3),
            records: work.records.len(),
            local_top: None,
        };
        let mut local_top = (ctx.top > 0).then(|| HeapqTop::new(ctx.top));
        let mut find_ns = 0u64;
        let mut format_ns = 0u64;
        for (name, gene_seq) in &work.records {
            let gene_len = gene_seq.len() as i64;
            let gene_acc: Cow<'_, str> =
                match ctx.transcript_gene_map.as_ref().and_then(|m| m.get(name)) {
                    Some(gene) => Cow::Borrowed(gene.as_str()),
                    None => Cow::Owned(format!("GENE.{name}")),
                };
            let mut count = 1usize;
            let mut emit =
                |protein: &str, orf: &Orf, strand: char, frame: i64| -> Result<(), String> {
                    if !filter_len(
                        gene_len,
                        (orf.end - orf.start) as i64,
                        ctx.min_len_aa,
                        ctx.abs_min_len_aa,
                        ctx.len_scale,
                    ) {
                        return Ok(());
                    }
                    let (start, end) = calculate_start_end(orf, gene_len, strand, frame);
                    let orf_prot_seq = &protein[orf.start..orf.end];
                    let orf_gene_seq: CdsSequence<'_> = if strand == '+' {
                        CdsSequence::Ready(Cow::Borrowed(
                            gene_seq
                                .get((start - 1) as usize..end as usize)
                                .unwrap_or(""),
                        ))
                    } else {
                        let slice = gene_seq
                            .get((end - 1) as usize..start as usize)
                            .unwrap_or("");
                        if ctx.top == 0 && slice.is_ascii() {
                            CdsSequence::Reverse(slice)
                        } else {
                            CdsSequence::Ready(Cow::Owned(reverse_complement(slice)))
                        }
                    };
                    let orf_prot_len = orf_prot_seq.len();
                    let orf_prot_seq = if ctx.alt_start {
                        Cow::Owned(apply_alt_start_m(orf_prot_seq, orf.orf_type, true))
                    } else {
                        Cow::Borrowed(orf_prot_seq)
                    };
                    writeln!(
                    out.pep,
                    ">{name}.p{count} type:{} len:{orf_prot_len} gc:{} {name}:{start}-{end}({})",
                    orf.orf_type.as_str(),
                    ctx.gc,
                    strand
                )
                    .unwrap();
                    writeln!(out.pep, "{orf_prot_seq}").unwrap();
                    writeln!(
                        out.cds,
                        ">{name}.p{count} type:{} len:{orf_prot_len} {name}:{start}-{end}({})",
                        orf.orf_type.as_str(),
                        strand
                    )
                    .unwrap();
                    match &orf_gene_seq {
                        CdsSequence::Ready(seq) => writeln!(out.cds, "{seq}").unwrap(),
                        CdsSequence::Reverse(seq) => {
                            out.cds.reserve(seq.len() + 1);
                            for b in seq.bytes().rev() {
                                // Reverse is constructed only for ASCII input;
                                // complement_base preserves that invariant.
                                unsafe { out.cds.as_mut_vec().push(complement_base(b)) };
                            }
                            out.cds.push('\n');
                        }
                    }
                    write_gff_block_with_gene_acc(
                        &mut out.gff3,
                        name,
                        gene_len,
                        orf_prot_len,
                        start,
                        end,
                        strand,
                        count,
                        orf.orf_type,
                        gene_acc.as_ref(),
                    )
                    .map_err(|e| e.to_string())?;
                    if let Some(heap) = &mut local_top {
                        let cds_header = format_cds_header(
                            name,
                            count,
                            orf.orf_type,
                            orf_prot_len,
                            start,
                            end,
                            strand,
                        );
                        // Frozen TD2 quirk: negative CDS length on the minus strand.
                        heap.offer(CdsRecord {
                            length: end - start + 1,
                            header: cds_header,
                            seq: match orf_gene_seq {
                                CdsSequence::Ready(seq) => seq.into_owned(),
                                CdsSequence::Reverse(seq) => reverse_complement(seq),
                            },
                        });
                    }
                    count += 1;
                    Ok(())
                };

            if gene_seq.is_ascii() && gene_seq.len() == gene_seq.trim().len() {
                let find_started = ctx.timing.then(Instant::now);
                workspace.normalized.clear();
                workspace.normalized.reserve(gene_seq.len());
                workspace.normalized_indices.clear();
                workspace.normalized_indices.reserve(gene_seq.len());
                let mut has_rna = false;
                for raw in gene_seq.bytes() {
                    has_rna |= matches!(raw, b'u' | b'U');
                    let b = match raw {
                        b'u' | b'U' => b'T',
                        _ => raw.to_ascii_uppercase(),
                    };
                    let index = td2rs_core::tables::base_index(b).unwrap_or(u8::MAX as usize) as u8;
                    // Input and mapping are ASCII; capacities are retained.
                    unsafe { workspace.normalized.as_mut_vec().push(b) };
                    workspace.normalized_indices.push(index);
                }
                if !ctx.strand_specific {
                    workspace.reverse.clear();
                    workspace.reverse.reserve(workspace.normalized.len());
                    workspace.reverse_indices.clear();
                    workspace
                        .reverse_indices
                        .reserve(workspace.normalized.len());
                    // TD2 maps neither U nor u in complement(). RNA therefore
                    // requires raw reverse-complement first, then normalize.
                    let source = if has_rna {
                        gene_seq
                    } else {
                        &workspace.normalized
                    };
                    for raw in source.bytes().rev() {
                        let mut b = complement_base(raw);
                        if has_rna {
                            b = match b {
                                b'u' | b'U' => b'T',
                                _ => b.to_ascii_uppercase(),
                            };
                        }
                        let index =
                            td2rs_core::tables::base_index(b).unwrap_or(u8::MAX as usize) as u8;
                        unsafe { workspace.reverse.as_mut_vec().push(b) };
                        workspace.reverse_indices.push(index);
                    }
                }
                find_ns += find_started.map_or(0, |t| t.elapsed().as_nanos() as u64);
                for strand_index in 0..if ctx.strand_specific { 1 } else { 2 } {
                    let strand = if strand_index == 0 { '+' } else { '-' };
                    let (normalized, indices) = if strand == '+' {
                        (&workspace.normalized, &workspace.normalized_indices)
                    } else {
                        (&workspace.reverse, &workspace.reverse_indices)
                    };
                    for frame_index in 0..3usize {
                        let find_started = ctx.timing.then(Instant::now);
                        ctx.translator
                            .find_orfs_indexed_ascii_reuse(
                                normalized.get(frame_index..).unwrap_or(""),
                                indices.get(frame_index..).unwrap_or(&[]),
                                gene_seq.len().saturating_sub(frame_index),
                                !ctx.complete_orfs_only,
                                !ctx.complete_orfs_only,
                                true,
                                ctx.all_stopless,
                                &mut workspace.orfs,
                            )
                            .map_err(|e| e.to_string())?;
                        find_ns += find_started.map_or(0, |t| t.elapsed().as_nanos() as u64);
                        let format_started = ctx.timing.then(Instant::now);
                        for orf in &workspace.orfs.orfs {
                            emit(&workspace.orfs.protein, orf, strand, frame_index as i64 + 1)?;
                        }
                        format_ns += format_started.map_or(0, |t| t.elapsed().as_nanos() as u64);
                    }
                }
            } else {
                let find_started = ctx.timing.then(Instant::now);
                let frames = find_orfs_6frames(
                    gene_seq,
                    &ctx.translator,
                    ctx.min_len_aa,
                    ctx.abs_min_len_aa,
                    ctx.len_scale,
                    ctx.strand_specific,
                    ctx.complete_orfs_only,
                    ctx.all_stopless,
                )
                .map_err(|e| e.to_string())?;
                find_ns += find_started.map_or(0, |t| t.elapsed().as_nanos() as u64);
                let format_started = ctx.timing.then(Instant::now);
                for frame in &frames {
                    for orf in &frame.orfs {
                        emit(&frame.protein, orf, frame.strand, frame.frame)?;
                    }
                }
                format_ns += format_started.map_or(0, |t| t.elapsed().as_nanos() as u64);
            }
        }
        ctx.find_ns.fetch_add(find_ns, Ordering::Relaxed);
        ctx.format_ns.fetch_add(format_ns, Ordering::Relaxed);
        out.local_top = local_top.map(|h| h.into_sorted());
        Ok(out)
    })();
    ctx.busy_ns
        .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    ChunkResult { index, result }
}

/// Read records and enqueue fixed-size chunks. The permit channel is the
/// reorder-window backpressure mechanism; work/result channel bounds alone are
/// not sufficient to bound out-of-order output storage.
fn produce_plain<R: BufRead>(
    reader: R,
    work_tx: &Sender<WorkChunk>,
    permit_rx: &Receiver<()>,
    chunk_records: usize,
    cancelled: &AtomicBool,
) -> Result<usize, (usize, String)> {
    let mut reader = Readfq::new(reader);
    let mut chunk = Vec::with_capacity(chunk_records);
    let mut chunk_index = 0usize;
    let mut total = 0usize;
    loop {
        if cancelled.load(Ordering::Relaxed) {
            return Ok(total);
        }
        match reader.next_record() {
            Ok(Some((name, seq, _qual))) => {
                chunk.push((name, seq));
                total += 1;
                if chunk.len() == chunk_records {
                    if std::env::var_os("TD2RS_DEBUG_PIPELINE").is_some() {
                        eprintln!("PROD wait permit chunk={chunk_index}");
                    }
                    permit_rx.recv().map_err(|e| (chunk_index, e.to_string()))?;
                    work_tx
                        .send(WorkChunk {
                            index: chunk_index,
                            records: std::mem::take(&mut chunk),
                        })
                        .map_err(|e| (chunk_index, e.to_string()))?;
                    if std::env::var_os("TD2RS_DEBUG_PIPELINE").is_some() {
                        eprintln!("PROD sent chunk={chunk_index}");
                    }
                    chunk = Vec::with_capacity(chunk_records);
                    chunk_index += 1;
                }
            }
            Ok(None) => break,
            Err(e) => return Err((chunk_index, e.to_string())),
        }
    }
    if !chunk.is_empty() {
        permit_rx.recv().map_err(|e| (chunk_index, e.to_string()))?;
        work_tx
            .send(WorkChunk {
                index: chunk_index,
                records: chunk,
            })
            .map_err(|e| (chunk_index, e.to_string()))?;
    }
    Ok(total)
}

fn parse_length_from_cds_header(header: &str) -> Result<i64, String> {
    let location = header.split_whitespace().last().ok_or("empty CDS header")?;
    let location = location.split('(').next().unwrap_or(location);
    let coords = location
        .rsplit_once(':')
        .map(|x| x.1)
        .ok_or_else(|| format!("bad CDS location: {header}"))?;
    let (start, end) = coords
        .split_once('-')
        .ok_or_else(|| format!("bad CDS coordinates: {header}"))?;
    let start: i64 = start
        .parse()
        .map_err(|e| format!("bad CDS start in {header}: {e}"))?;
    let end: i64 = end
        .parse()
        .map_err(|e| format!("bad CDS end in {header}: {e}"))?;
    Ok(end - start + 1)
}

/// Exact CPython heapq replay for the rare case where selected top records have
/// equal lengths. Local-top merging identifies the same top-N SET, but the
/// historical heap array (and therefore stable-sort tie order) can depend on
/// records that were temporarily inserted and later discarded. Replaying our
/// ordered single-line CDS output preserves M1b byte parity without retaining
/// all ORFs in RAM. With unique selected lengths, no second pass is needed.
fn replay_top_from_cds(path: &Path, top: usize) -> Result<Vec<CdsRecord>, String> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut lines = BufReader::with_capacity(1024 * 1024, file).lines();
    let mut heap = HeapqTop::new(top);
    while let Some(header) = lines.next() {
        let header = header.map_err(|e| e.to_string())?;
        if header.is_empty() {
            continue;
        }
        if !header.starts_with('>') {
            return Err(format!(
                "unexpected CDS content while replaying --top: {header:?}"
            ));
        }
        let seq = lines
            .next()
            .ok_or("missing CDS sequence")?
            .map_err(|e| e.to_string())?;
        let length = parse_length_from_cds_header(&header)?;
        heap.offer(CdsRecord {
            length,
            header,
            seq,
        });
    }
    Ok(heap.into_sorted())
}

fn write_top(path: &Path, cds_path: &Path, global: HeapqTop) -> Result<(), String> {
    let merged = global.into_sorted();
    let has_length_tie = merged.windows(2).any(|w| w[0].length == w[1].length);
    let records = if has_length_tie {
        replay_top_from_cds(cds_path, merged.len())?
    } else {
        merged
    };
    let mut writer = BufWriter::new(std::fs::File::create(path).map_err(|e| e.to_string())?);
    for rec in records {
        writeln!(writer, "{}\n{}", rec.header, rec.seq).map_err(|e| e.to_string())?;
    }
    writer.flush().map_err(|e| e.to_string())
}

fn close_raw_fd(fd: RawFd, label: &str) -> Result<(), String> {
    // Linux close(2): never retry on EINTR because the fd state is no longer
    // safely reusable. The caller receives any NFS/EBADF error explicitly.
    let rc = unsafe { libc::close(fd) };
    if rc == 0 {
        Ok(())
    } else {
        Err(format!(
            "{label} close failed: {}",
            std::io::Error::last_os_error()
        ))
    }
}

fn close_file(file: std::fs::File, label: &str) -> Result<(), String> {
    close_raw_fd(file.into_raw_fd(), label)
}

pub fn execute(
    args: &LongOrfsArgs,
    min_len_aa: i64,
    abs_min_len_aa: i64,
    p_pep: &Path,
    p_gff3: &Path,
    p_cds: &Path,
    p_cds_top: &Path,
) -> Result<(), String> {
    execute_with_chunk_size(
        args,
        min_len_aa,
        abs_min_len_aa,
        p_pep,
        p_gff3,
        p_cds,
        p_cds_top,
        DEFAULT_CHUNK_RECORDS,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_with_chunk_size(
    args: &LongOrfsArgs,
    min_len_aa: i64,
    abs_min_len_aa: i64,
    p_pep: &Path,
    p_gff3: &Path,
    p_cds: &Path,
    p_cds_top: &Path,
    chunk_records: usize,
) -> Result<(), String> {
    let threads = args.threads.max(1);
    let window = (2 * threads).max(2);
    println!(
        "Streaming transcripts at {} (chunk={chunk_records}, window={window} chunks)",
        args.transcripts
    );
    if args.transcripts.to_lowercase().ends_with(".gz") {
        println!("gzip decoder: rusty-rapidgzip, {threads} parallel decode threads, {GZIP_BYTE_CHUNKS} bounded byte chunks");
    }
    let transcript_gene_map = args
        .gene_trans_map
        .as_deref()
        .map(load_gene_map)
        .transpose()?;
    let ctx = Arc::new(ProcessContext {
        translator: Translator::new(args.genetic_code, false, args.alt_start)
            .map_err(|e| e.to_string())?,
        min_len_aa,
        abs_min_len_aa,
        len_scale: args.len_scale,
        strand_specific: args.strand_specific,
        complete_orfs_only: args.complete_orfs_only,
        all_stopless: args.all_stopless,
        alt_start: args.alt_start,
        top: args.top,
        gc: get_genetic_code(args.genetic_code, args.alt_start),
        transcript_gene_map,
        busy_ns: AtomicU64::new(0),
        find_ns: AtomicU64::new(0),
        format_ns: AtomicU64::new(0),
        timing: std::env::var_os("TD2RS_DEBUG_TIMING").is_some(),
    });
    // Rayon runs exactly `threads` ORF workers. The blocking input producer is
    // a separate std thread, so it cannot starve consumers in a small pool.
    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| e.to_string())?;
    let start = Instant::now();
    println!("Step 2+3: Finding ORFs, formatting in workers, and writing in input order...");

    let (work_tx, work_rx) = bounded::<WorkChunk>(window);
    let (result_tx, result_rx) = bounded::<ChunkResult>(window);
    let (permit_tx, permit_rx) = bounded::<()>(window);
    for _ in 0..window {
        permit_tx.send(()).map_err(|e| e.to_string())?;
    }
    let cancelled = AtomicBool::new(false);
    let (expected_tx, expected_rx) = bounded::<(usize, usize)>(1);
    let mut f_pep = std::fs::File::create(p_pep).map_err(|e| e.to_string())?;
    let mut f_gff3 = std::fs::File::create(p_gff3).map_err(|e| e.to_string())?;
    let mut f_cds = std::fs::File::create(p_cds).map_err(|e| e.to_string())?;
    let mut first_error: Option<String> = None;
    let mut total_records = 0usize;
    let mut global_top = HeapqTop::new(args.top);
    let mut write_ns = 0u64;
    let mut next_index = 0usize;
    let is_gzip = args.transcripts.to_lowercase().ends_with(".gz");
    let transcripts = args.transcripts.clone();

    std::thread::scope(|std_scope| {
        // Producer: plain streaming readfq, or a parallel gzip decoder adapted
        // to the same readfq parser. It must not occupy a rayon worker.
        let producer_work_tx = work_tx.clone();
        let producer_error_tx = result_tx.clone();
        let producer_permit_rx = permit_rx.clone();
        let cancelled_ref = &cancelled;
        std_scope.spawn(move || {
            let result: Result<usize, (usize, String)> = if is_gzip {
                let (byte_tx, byte_rx) = bounded::<Arc<Vec<u8>>>(GZIP_BYTE_CHUNKS);
                let gzip_path = PathBuf::from(&transcripts);
                let mut config = GzipConfig::default();
                config.num_threads = threads;
                let decoder = std::thread::spawn(move || read_gz(gzip_path, byte_tx, config));
                let reader = BufReader::with_capacity(1024 * 1024, GzipChunkReader::new(byte_rx));
                let parsed = produce_plain(
                    reader,
                    &producer_work_tx,
                    &producer_permit_rx,
                    chunk_records,
                    cancelled_ref,
                );
                // Closing the receiver before join is essential on parse/error
                // cancellation: otherwise a bounded decoder sink can deadlock.
                let decoded = decoder.join();
                match (parsed, decoded) {
                    (Err(e), _) => Err(e),
                    (Ok(total), Err(_)) => Err((
                        total.div_ceil(chunk_records),
                        "parallel gzip decoder panicked".to_string(),
                    )),
                    (Ok(total), Ok(Err(e))) => Err((
                        total.div_ceil(chunk_records),
                        format!("parallel gzip decode failed: {e}"),
                    )),
                    (Ok(total), Ok(Ok(_stats))) => Ok(total),
                }
            } else {
                match std::fs::File::open(&transcripts) {
                    Ok(file) => produce_plain(
                        BufReader::with_capacity(1024 * 1024, file),
                        &producer_work_tx,
                        &producer_permit_rx,
                        chunk_records,
                        cancelled_ref,
                    ),
                    Err(e) => Err((0, e.to_string())),
                }
            };
            if let Ok(total) = &result {
                let _ = expected_tx.send((*total, total.div_ceil(chunk_records)));
            }
            if let Err((index, e)) = result {
                if !cancelled_ref.load(Ordering::Relaxed) {
                    // Terminal input errors occupy the next ordered slot. This
                    // releases one permit and lets the writer advance/drain.
                    if producer_permit_rx.recv().is_ok() {
                        let _ = producer_error_tx.send(ChunkResult {
                            index,
                            result: Err(e),
                        });
                    }
                }
            }
        });
        drop(work_tx);

        for _ in 0..threads {
            let rx = work_rx.clone();
            let tx = result_tx.clone();
            let ctx = Arc::clone(&ctx);
            pool.spawn(move || {
                let mut workspace = PipelineWorkspace::default();
                for work in rx {
                    #[cfg(debug_assertions)]
                    if let Some(spec) = std::env::var_os("TD2RS_TEST_WORK_FAULT") {
                        let spec = spec.to_string_lossy();
                        if let Some((mode, index)) = spec.split_once(':') {
                            if index.parse::<usize>().ok() == Some(work.index) {
                                match mode {
                                    // Panic is injected inside catch_unwind below.
                                    "panic" => {}
                                    "drop" => {
                                        eprintln!(
                                            "injected dropped worker result at chunk {}",
                                            work.index
                                        );
                                        continue;
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    if std::env::var_os("TD2RS_DEBUG_PIPELINE").is_some() {
                        eprintln!("WORK start chunk={}", work.index);
                    }
                    let chunk_index = work.index;
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        #[cfg(debug_assertions)]
                        if let Some(spec) = std::env::var_os("TD2RS_TEST_WORK_FAULT") {
                            let spec = spec.to_string_lossy();
                            if let Some((mode, index)) = spec.split_once(':') {
                                if mode == "panic"
                                    && index.parse::<usize>().ok() == Some(chunk_index)
                                {
                                    panic!("injected worker panic at chunk {chunk_index}");
                                }
                            }
                        }
                        process_chunk(work, &ctx, &mut workspace)
                    }))
                    .unwrap_or_else(|_| ChunkResult {
                        index: chunk_index,
                        result: Err(format!(
                            "worker panicked while processing chunk {chunk_index}"
                        )),
                    });
                    if std::env::var_os("TD2RS_DEBUG_PIPELINE").is_some() {
                        eprintln!("WORK send chunk={}", result.index);
                    }
                    if tx.send(result).is_err() {
                        break;
                    }
                }
            });
        }
        drop(result_tx);
        drop(work_rx);

        // Writer runs on the calling thread alongside the std producer and rayon workers.
        let mut pending: BTreeMap<usize, Result<ChunkOutput, String>> = BTreeMap::new();
        for incoming in result_rx {
            if std::env::var_os("TD2RS_DEBUG_PIPELINE").is_some() {
                eprintln!("WRITE recv chunk={} next={next_index}", incoming.index);
            }
            pending.insert(incoming.index, incoming.result);
            while let Some(item) = pending.remove(&next_index) {
                match item {
                    Ok(out) => {
                        if first_error.is_none() {
                            let ChunkOutput {
                                pep,
                                cds,
                                gff3,
                                records,
                                local_top,
                            } = out;
                            let write_started = Instant::now();
                            let write_result = (|| -> std::io::Result<()> {
                                f_pep.write_all(pep.as_bytes())?;
                                f_cds.write_all(cds.as_bytes())?;
                                f_gff3.write_all(gff3.as_bytes())?;
                                Ok(())
                            })();
                            write_ns += write_started.elapsed().as_nanos() as u64;
                            if let Err(e) = write_result {
                                first_error = Some(e.to_string());
                                cancelled.store(true, Ordering::Relaxed);
                            }
                            total_records += records;
                            if let Some(local) = local_top {
                                // Local top-N is sufficient to determine the
                                // global top-N set under the frozen tuple order.
                                for rec in local {
                                    global_top.offer(rec);
                                }
                            }
                        }
                    }
                    Err(e) => {
                        if first_error.is_none() {
                            first_error = Some(e);
                        }
                        cancelled.store(true, Ordering::Relaxed);
                    }
                }
                next_index += 1;
                // A send can fail only during teardown; ignore it there.
                if std::env::var_os("TD2RS_DEBUG_PIPELINE").is_some() {
                    eprintln!("WRITE return permit chunk={}", next_index - 1);
                }
                let _ = permit_tx.send(());
                if std::env::var_os("TD2RS_DEBUG_PIPELINE").is_some() {
                    eprintln!("WRITE returned permit chunk={}", next_index - 1);
                }
            }
        }
    });
    if first_error.is_none() {
        match expected_rx.try_recv() {
            Ok((expected_records, expected_chunks)) => {
                if next_index != expected_chunks || total_records != expected_records {
                    first_error = Some(format!(
                        "incomplete output: chunks {next_index}/{expected_chunks}, records {total_records}/{expected_records}"
                    ));
                }
            }
            Err(e) => first_error = Some(format!("missing producer completion report: {e}")),
        }
    }
    if std::env::var_os("TD2RS_DEBUG_TIMING").is_some() {
        eprintln!(
            "TIMING worker_sum={:.6}s find={:.6}s format={:.6}s writer_write={:.6}s wall_before_flush={:.6}s",
            ctx.busy_ns.load(Ordering::Relaxed) as f64 / 1e9,
            ctx.find_ns.load(Ordering::Relaxed) as f64 / 1e9,
            ctx.format_ns.load(Ordering::Relaxed) as f64 / 1e9,
            write_ns as f64 / 1e9,
            start.elapsed().as_secs_f64()
        );
    }
    // Flush all streams even if one fails; every file is subsequently closed.
    for (label, result) in [
        ("pep", f_pep.flush()),
        ("gff3", f_gff3.flush()),
        ("cds", f_cds.flush()),
    ] {
        if let Err(e) = result {
            if first_error.is_none() {
                first_error = Some(format!("{label} flush failed: {e}"));
            }
        }
    }
    // Close concurrently, but unlike File::drop, report close(2) errors.
    let close_results = std::thread::scope(|s| {
        vec![
            s.spawn(|| close_file(f_pep, "pep")),
            s.spawn(|| close_file(f_gff3, "gff3")),
            s.spawn(|| close_file(f_cds, "cds")),
        ]
        .into_iter()
        .map(|h| h.join())
        .collect::<Vec<_>>()
    });
    for result in close_results {
        let error = match result {
            Ok(Ok(())) => None,
            Ok(Err(e)) => Some(e),
            Err(_) => Some("close thread panicked".to_string()),
        };
        if let Some(e) = error {
            if first_error.is_none() {
                first_error = Some(e);
            }
        }
    }
    if let Some(e) = first_error {
        return Err(e);
    }
    if args.top > 0 {
        write_top(p_cds_top, p_cds, global_top)?;
    }
    println!("Loaded and wrote {total_records} sequences.");
    println!("Done. {:.3} seconds", start.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gzip_chunk_reader_crosses_arbitrary_boundaries() {
        let (tx, rx) = bounded(3);
        tx.send(Arc::new(b"abc".to_vec())).unwrap();
        tx.send(Arc::new(Vec::new())).unwrap();
        tx.send(Arc::new(b"defg".to_vec())).unwrap();
        drop(tx);
        let mut reader = GzipChunkReader::new(rx);
        let mut out = Vec::new();
        reader.read_to_end(&mut out).unwrap();
        assert_eq!(out, b"abcdefg");
    }

    #[test]
    fn minus_strand_length_quirk_survives_header_roundtrip() {
        let h = ">x.p1 type:complete len:3 x:20-10(-)";
        assert_eq!(parse_length_from_cds_header(h).unwrap(), -9);
    }

    #[test]
    fn close_error_is_reported_without_double_close() {
        let error = close_raw_fd(-1, "test").unwrap_err();
        assert!(error.contains("test close failed"));
    }

    #[test]
    fn direct_local_heap_merge_is_not_assumed_tie_safe() {
        // Regression guard for the reason replay_top_from_cds exists. This
        // CPython example has serial output [h0,h3,h2], whereas replaying only
        // the final local heap records gives [h0,h2,h3].
        let items = [(3, "h0"), (2, "h1"), (3, "h2"), (3, "h3")];
        let mut serial = HeapqTop::new(3);
        for (length, name) in items {
            serial.offer(CdsRecord {
                length,
                header: name.into(),
                seq: String::new(),
            });
        }
        let serial: Vec<_> = serial.into_sorted().into_iter().map(|r| r.header).collect();
        assert_eq!(serial, ["h0", "h3", "h2"]);
    }
}
