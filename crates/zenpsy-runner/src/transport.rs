use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    ops::Range,
    path::Path,
    sync::{Mutex, PoisonError},
    time::{Duration, SystemTime},
};
use ureq::{
    Agent, BodyReader,
    http::{HeaderMap, Response},
};

/// Immutable object. Fill exactly the supplied buffer or return an error.
/// The identity must change when the contents change.
pub trait RangeTransport: Send + Sync + 'static {
    fn identity(&self) -> &str;
    fn size(&self) -> u64;
    fn read(&self, offset: u64, out: &mut [u8]) -> io::Result<()>;
    fn sequential(&self) -> bool {
        false
    }
}

pub struct Local {
    id: String,
    len: u64,
    file: Mutex<File>,
}
impl Local {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref().canonicalize()?;
        let f = File::open(&path)?;
        let m = f.metadata()?;
        Ok(Self {
            id: format!("{path:?}-{:?}-{}", m.modified()?, m.len()),
            len: m.len(),
            file: Mutex::new(f),
        })
    }
}
impl RangeTransport for Local {
    fn identity(&self) -> &str {
        &self.id
    }
    fn size(&self) -> u64 {
        self.len
    }
    fn read(&self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        let mut f = self.file.lock().unwrap_or_else(PoisonError::into_inner);
        f.seek(SeekFrom::Start(offset))?;
        f.read_exact(out)
    }
}

struct Cursor {
    pos: u64,
    body: BodyReader<'static>,
}

/// Range GETs with a one-byte probe. An ignored Range becomes a forward
/// stream, reopened only for backward misses.
pub struct Http {
    agent: Agent,
    url: String,
    id: String,
    len: u64,
    validator: Option<String>,
    cursor: Option<Mutex<Cursor>>,
}

fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "inconsistent HTTP range or object version",
    )
}
fn header<'a>(h: &'a HeaderMap, k: &str) -> Option<&'a str> {
    h.get(k)?.to_str().ok()
}
fn check_range(response: &Response<ureq::Body>, r: Range<u64>) -> io::Result<u64> {
    let (span, total) = header(response.headers(), "content-range")
        .and_then(|v| v.split_once('/'))
        .ok_or_else(invalid)?;
    let size = total.parse::<u64>().map_err(|_| invalid())?;
    if response.status() != 206
        || span != format!("bytes {}-{}", r.start, r.end - 1)
        || r.end > size
    {
        return Err(invalid());
    }
    Ok(size)
}
impl Http {
    pub fn open(url: &str) -> io::Result<Self> {
        let agent: Agent = Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(60)))
            .build()
            .into();
        let mut res = agent
            .get(url)
            .header("Accept-Encoding", "identity")
            .header("Range", "bytes=0-0")
            .call()
            .map_err(io::Error::other)?;
        let validator = header(res.headers(), "etag")
            .filter(|v| !v.starts_with("W/"))
            .map(str::to_owned);
        let (len, cursor) = match res.status().as_u16() {
            206 => {
                let n = check_range(&res, 0..1)?;
                res.body_mut().as_reader().read_exact(&mut [0])?;
                (n, None)
            }
            200 => {
                let len = header(res.headers(), "content-length").and_then(|v| v.parse().ok());
                if let Some(n) = len {
                    (
                        n,
                        Some(Mutex::new(Cursor {
                            pos: 0,
                            body: res.into_body().into_reader(),
                        })),
                    )
                } else {
                    let n = io::copy(&mut res.body_mut().as_reader(), &mut io::sink())?;
                    (
                        n,
                        Some(Mutex::new(Cursor {
                            pos: n,
                            body: res.into_body().into_reader(),
                        })),
                    )
                }
            }
            _ => return Err(invalid()),
        };
        // Without a strong validator, reuse only within this open.
        let token = validator
            .clone()
            .unwrap_or_else(|| format!("{:?}-{}", SystemTime::now(), std::process::id()));
        Ok(Self {
            agent,
            url: url.to_owned(),
            id: format!("{url}/{len}/{token}"),
            len,
            validator,
            cursor,
        })
    }

    fn get(&self, range: Option<Range<u64>>) -> io::Result<BodyReader<'static>> {
        let mut req = self
            .agent
            .get(&self.url)
            .header("Accept-Encoding", "identity");
        if let Some(r) = &range {
            req = req.header("Range", format!("bytes={}-{}", r.start, r.end - 1))
        }
        if let Some(tag) = &self.validator {
            req = req.header("If-Match", tag)
        }
        let res = req.call().map_err(io::Error::other)?;
        if let Some(r) = range {
            if check_range(&res, r)? != self.len {
                return Err(invalid());
            }
        } else if res.status() != 200 {
            return Err(invalid());
        }
        if let (Some(expected), Some(got)) = (&self.validator, header(res.headers(), "etag"))
            && expected != got
        {
            return Err(invalid());
        }
        Ok(res.into_body().into_reader())
    }
}
impl RangeTransport for Http {
    fn identity(&self) -> &str {
        &self.id
    }
    fn size(&self) -> u64 {
        self.len
    }
    fn sequential(&self) -> bool {
        self.cursor.is_some()
    }
    fn read(&self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        let end = offset
            .checked_add(out.len() as u64)
            .filter(|&v| v <= self.len)
            .ok_or_else(invalid)?;
        if out.is_empty() {
            return Ok(());
        }
        let Some(cursor) = &self.cursor else {
            return self.get(Some(offset..end))?.read_exact(out);
        };
        let mut c = cursor.lock().unwrap_or_else(PoisonError::into_inner);
        if c.pos > offset {
            *c = Cursor {
                pos: 0,
                body: self.get(None)?,
            };
        }
        let skip = offset - c.pos;
        c.pos = u64::MAX;
        if io::copy(&mut c.body.by_ref().take(skip), &mut io::sink())? != skip {
            return Err(invalid());
        }
        c.body.read_exact(out)?;
        c.pos = end;
        Ok(())
    }
}
