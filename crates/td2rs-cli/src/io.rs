// readfq port (Heng Li's parser as embedded in TD2.LongOrfs.load_fasta).
// Byte-level quirks preserved:
//   - record name = header up to the first space (partition(" ")[0])
//   - l[:-1] drops the LAST CHARACTER of every line; a final line without a
//     trailing newline therefore loses its last base (documented TD2 quirk)
//   - Python universal newlines: \r\n is normalized to \n before l[:-1] (CRLF
//     fixtures supported); lone-'\r' endings are a documented unsupported edge
//   - full FASTQ quality-line branch included
use std::io::{self, BufRead};

pub struct RawLine {
    pub content: String,
    pub first_byte: Option<u8>,
}

pub struct Readfq<R: BufRead> {
    reader: R,
    last: Option<String>,
    finished: bool,
    line_buf: String,
}

impl<R: BufRead> Readfq<R> {
    pub fn new(reader: R) -> Self {
        Readfq {
            reader,
            last: None,
            finished: false,
            line_buf: String::new(),
        }
    }

    fn read_raw_line(&mut self) -> io::Result<Option<RawLine>> {
        // Reuse one allocation for ordinary sequence/quality lines. The caller
        // returns the String after consuming it; a look-ahead header remains in
        // self.last and is recycled when that record begins.
        let mut content = std::mem::take(&mut self.line_buf);
        content.clear();
        let n = self.reader.read_line(&mut content)?;
        if n == 0 {
            self.line_buf = content;
            return Ok(None);
        }
        let first_byte = content.as_bytes().first().copied();
        if content.ends_with('\n') {
            content.pop();
            if content.ends_with('\r') {
                content.pop();
            }
        } else {
            // Python text iteration yields a final unterminated line, after
            // which TD2's l[:-1] drops its final character.
            content.pop();
        }
        Ok(Some(RawLine {
            content,
            first_byte,
        }))
    }

    fn recycle(&mut self, line: RawLine) {
        self.line_buf = line.content;
    }

    /// Returns (name, seq, Option<qual>); None at EOF.
    pub fn next_record(&mut self) -> io::Result<Option<(String, String, Option<String>)>> {
        if self.finished {
            return Ok(None);
        }
        if self.last.is_none() {
            loop {
                match self.read_raw_line()? {
                    None => {
                        self.finished = true;
                        return Ok(None);
                    }
                    Some(line) => {
                        if matches!(line.first_byte, Some(b'>') | Some(b'@')) {
                            self.last = Some(line.content);
                            break;
                        }
                        self.recycle(line);
                    }
                }
            }
        }
        let last = self.last.take().unwrap();
        // name, seqs, last = last[1:].partition(" ")[0], [], None
        let name = last
            .get(1..)
            .unwrap_or("")
            .split(' ')
            .next()
            .unwrap_or("")
            .to_string();
        self.line_buf = last;
        let mut seq = String::new();
        let mut last_opt: Option<String> = None;
        loop {
            match self.read_raw_line()? {
                None => break,
                Some(line) => {
                    if matches!(line.first_byte, Some(b'@') | Some(b'+') | Some(b'>')) {
                        last_opt = Some(line.content);
                        break;
                    }
                    seq.push_str(&line.content);
                    self.recycle(line);
                }
            }
        }
        let is_fastq = last_opt.as_ref().and_then(|l| l.as_bytes().first()) == Some(&b'+');
        if !is_fastq {
            // if not last or last[0] != '+': yield (name, seq, None); if not last: break
            if last_opt.is_none() {
                self.finished = true;
            }
            self.last = last_opt;
            return Ok(Some((name, seq, None)));
        }
        // FASTQ: read quality lines until leng >= len(seq)
        let mut qual = String::new();
        let mut leng = 0usize;
        let mut terminated_early = false;
        loop {
            match self.read_raw_line()? {
                None => {
                    terminated_early = true;
                    break;
                }
                Some(line) => {
                    leng += line.content.len(); // len(l)-1 after l[:-1]
                    qual.push_str(&line.content);
                    let complete = leng >= seq.len();
                    self.recycle(line);
                    if complete {
                        break;
                    }
                }
            }
        }
        // Python: on quality complete -> last=None and continue outer loop;
        // on early EOF (last still set) -> yield then break.
        if terminated_early {
            self.finished = true;
            self.last = None;
            return Ok(Some((name, seq, None)));
        }
        self.last = None;
        Ok(Some((name, seq, Some(qual))))
    }
}
