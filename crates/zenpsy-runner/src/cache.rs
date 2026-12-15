//! Exclusive, recoverable cache of immutable blobs. Only payload bytes occupy
//! files. Names carry the key digest, length and XXH3-128 payload checksum.
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard, PoisonError},
    time::SystemTime,
};
use whereat::prelude::*;
use zenhash::xxh3_128;

pub type Result<T> = std::result::Result<T, At<io::Error>>;

struct Entry {
    path: PathBuf,
    len: u64,
    digest: u128,
    last: u64,
    pins: usize,
    invalid: bool,
}
struct State {
    _lock: File,
    tmp: PathBuf,
    entries: HashMap<u128, Entry>,
    clock: u64,
    used: u64,
    quota: u64,
}

impl State {
    fn remove(&mut self, id: u128) -> io::Result<()> {
        let e = &self.entries[&id];
        fs::remove_file(&e.path)?;
        self.used -= e.len;
        self.entries.remove(&id);
        Ok(())
    }

    fn make_room(&mut self, bytes: u64) -> io::Result<()> {
        let ceiling = self.quota.checked_sub(bytes).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::FileTooLarge,
                "item exceeds max_diskcache_quota",
            )
        })?;
        if self.used > ceiling
            && self
                .entries
                .values()
                .filter(|e| e.pins > 0)
                .map(|e| e.len)
                .sum::<u64>()
                > ceiling
        {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "disk cache is pinned",
            ));
        }
        while self.used > ceiling {
            let id = self
                .entries
                .iter()
                .filter(|(_, e)| e.pins == 0)
                .min_by_key(|(_, e)| e.last)
                .map(|(&k, _)| k)
                .ok_or_else(|| io::Error::new(io::ErrorKind::WouldBlock, "disk cache is pinned"))?;
            self.remove(id)?;
        }
        Ok(())
    }
}

/// Clones share one quota and one eviction order. The directory lock is held
/// until all clones, including pins, are dropped.
#[derive(Clone)]
pub struct DiskCache(Arc<Mutex<State>>);

impl DiskCache {
    pub fn open(dir: impl AsRef<Path>, max_diskcache_quota: u64) -> Result<Self> {
        Self::recover(dir.as_ref().join("zenpsy-v1"), max_diskcache_quota).map_err(whereat::at)
    }

    fn recover(dir: PathBuf, quota: u64) -> io::Result<Self> {
        fs::create_dir_all(&dir)?;
        let lock = File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(dir.join("lock"))?;
        lock.try_lock()?;
        let tmp = dir.join("pending");
        if tmp.try_exists()? {
            fs::remove_file(&tmp)?
        }
        let mut state = State {
            _lock: lock,
            tmp,
            entries: HashMap::new(),
            clock: 0,
            used: 0,
            quota,
        };
        let mut files = Vec::new();
        for item in fs::read_dir(dir)? {
            let item = item?;
            if item.file_name() == "lock" {
                continue;
            }
            let name = item.file_name();
            let parts: Vec<_> = name.to_str().unwrap_or("").split('-').collect();
            let invalid = || io::Error::new(io::ErrorKind::InvalidData, "unexpected cache file");
            let [key, size, hash] = parts[..] else {
                return Err(invalid());
            };
            let id = u128::from_str_radix(key, 16).map_err(|_| invalid())?;
            let len = size.parse::<u64>().map_err(|_| invalid())?;
            let digest = u128::from_str_radix(hash, 16).map_err(|_| invalid())?;
            let meta = item.metadata()?;
            if !meta.is_file() {
                return Err(invalid());
            }
            if meta.len() != len {
                fs::remove_file(item.path())?;
                continue;
            }
            files.push((
                meta.modified()?,
                id,
                Entry {
                    path: item.path(),
                    len,
                    digest,
                    last: 0,
                    pins: 0,
                    invalid: false,
                },
            ));
        }
        files.sort_unstable_by_key(|f| f.0);
        for (_, id, mut e) in files {
            state.clock += 1;
            e.last = state.clock;
            state.used = state
                .used
                .checked_add(e.len)
                .ok_or_else(|| io::Error::other("size overflow"))?;
            if state.entries.insert(id, e).is_some() {
                return Err(io::Error::other("duplicate cache key"));
            }
        }
        state.make_room(0)?;
        Ok(Self(Arc::new(Mutex::new(state))))
    }
    fn state(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
    pub fn used(&self) -> u64 {
        self.state().used
    }
    pub fn max_diskcache_quota(&self) -> u64 {
        self.state().quota
    }

    /// Pin before scheduling a read. A cache hit participates in LRU.
    pub fn pin(&self, key: &[u8]) -> Option<Pin> {
        self.pin_locked(&mut self.state(), xxh3_128(key))
    }
    fn pin_locked(&self, s: &mut State, id: u128) -> Option<Pin> {
        s.clock += 1;
        let e = s.entries.get_mut(&id)?;
        if e.invalid {
            return None;
        }
        e.last = s.clock;
        e.pins += 1;
        Some(Pin {
            cache: self.clone(),
            id,
            path: e.path.clone(),
            digest: e.digest,
            len: e.len,
        })
    }

    /// Admission, temp write and rename are serialized. The temporary payload
    /// consumes only space already cleared by eviction.
    pub fn put(&self, key: &[u8], data: &[u8]) -> Result<Pin> {
        let id = xxh3_128(key);
        let len = data.len() as u64;
        let digest = xxh3_128(data);
        let mut s = self.state();
        if let Some(e) = s.entries.get(&id) {
            if e.invalid {
                return Err(at!(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    "corrupt entry still pinned"
                )));
            }
            if e.digest != digest {
                return Err(at!(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "cache key reused for different bytes"
                )));
            }
            return Ok(self.pin_locked(&mut s, id).unwrap());
        }
        s.make_room(len).map_err(whereat::at)?;
        let path = s
            .tmp
            .with_file_name(format!("{id:032x}-{len}-{digest:032x}"));
        let write = || -> io::Result<()> {
            let mut f = File::create_new(&s.tmp)?;
            f.write_all(data)?;
            f.sync_data()?;
            drop(f);
            fs::rename(&s.tmp, &path)
        };
        if let Err(e) = write() {
            let _ = fs::remove_file(&s.tmp);
            return Err(at!(e));
        }
        s.used += len;
        s.entries.insert(
            id,
            Entry {
                path,
                len,
                digest,
                last: 0,
                pins: 0,
                invalid: false,
            },
        );
        Ok(self.pin_locked(&mut s, id).unwrap())
    }
}

/// Dropping a pin makes the entry eligible for eviction again.
pub struct Pin {
    cache: DiskCache,
    id: u128,
    path: PathBuf,
    digest: u128,
    len: u64,
}
impl Pin {
    pub fn read(&self) -> Result<Vec<u8>> {
        let mut bytes = buffer(self.len)?;
        self.read_into(&mut bytes)?;
        Ok(bytes)
    }
    pub fn read_into(&self, out: &mut [u8]) -> Result<()> {
        if out.len() as u64 != self.len {
            return Err(at!(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cache read size"
            )));
        }
        let mut f = File::open(&self.path).map_err(whereat::at)?;
        if f.metadata().map_err(whereat::at)?.len() != self.len
            || f.read_exact(out).is_err()
            || xxh3_128(out) != self.digest
        {
            self.cache
                .state()
                .entries
                .get_mut(&self.id)
                .unwrap()
                .invalid = true;
            return Err(at!(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupt cache entry"
            )));
        }
        let _ = f.set_modified(SystemTime::now());
        Ok(())
    }
}
impl Drop for Pin {
    fn drop(&mut self) {
        let mut s = self.cache.state();
        let e = s.entries.get_mut(&self.id).unwrap();
        e.pins -= 1;
        if e.invalid && e.pins == 0 {
            let _ = s.remove(self.id);
        }
        let _ = s.make_room(0);
    }
}

pub(crate) fn buffer(len: u64) -> Result<Vec<u8>> {
    usize::try_from(len)
        .ok()
        .and_then(|n| bytemuck::allocation::try_zeroed_vec(n).ok())
        .ok_or_else(|| at!(io::Error::from(io::ErrorKind::OutOfMemory)))
}
