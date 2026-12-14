#![cfg(feature = "disk-cache")]
use std::{fs, io::ErrorKind};
use zenpsy_runner::cache::DiskCache;

#[test]
fn hard_quota_lru_pins_and_recovery() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("zenpsy-v1");
    let open = |limit| DiskCache::open(tmp.path(), limit).unwrap();
    let cache = open(12);
    assert!(DiskCache::open(tmp.path(), 12).is_err());
    let first = cache.put(b"p", b"1234").unwrap();
    for key in *b"ab" {
        drop(cache.put(&[key], &[key; 4]).unwrap());
    }
    drop(cache.pin(b"a").unwrap());
    let pin = cache.put(b"c", b"cccc").unwrap();
    assert!(cache.pin(b"b").is_none());
    assert!(cache.pin(b"a").is_some());
    assert_eq!(
        cache.put(b"x", &[1; 13]).err().unwrap().error().kind(),
        ErrorKind::FileTooLarge
    );
    assert_eq!(
        cache.put(b"y", &[1; 9]).err().unwrap().error().kind(),
        ErrorKind::WouldBlock
    );
    drop(pin);
    for i in 0..100u8 {
        drop(cache.put(&[1, i], &[i; 5]).unwrap());
        let used: u64 = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().metadata().unwrap().len())
            .sum();
        assert_eq!(cache.used(), used);
        assert!(used <= 12);
        assert_eq!(first.read().unwrap(), b"1234");
    }
    drop((first, cache));
    fs::write(dir.join("pending"), [1, 2]).unwrap();
    let cache = open(9);
    assert!(!dir.join("pending").exists());
    assert_eq!(cache.used(), 9);
    assert_eq!(cache.pin(&[1, 99]).unwrap().read().unwrap(), [99; 5]);
    drop(cache);
    assert!(open(4).used() <= 4);
}

#[test]
fn corruption_and_truncation_never_return_wrong_bytes() {
    let tmp = tempfile::tempdir().unwrap();
    let cache = DiskCache::open(tmp.path(), 100).unwrap();
    let pin = cache.put(b"key", b"data").unwrap();
    let file = fs::read_dir(tmp.path().join("zenpsy-v1"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.metadata().unwrap().len() == 4)
        .unwrap();
    fs::write(&file, b"oops").unwrap();
    assert_eq!(
        pin.read().unwrap_err().error().kind(),
        ErrorKind::InvalidData
    );
    fs::write(&file, b"cut").unwrap();
    assert!(pin.read().is_err());
    drop((pin, cache));
    assert_eq!(DiskCache::open(tmp.path(), 100).unwrap().used(), 0);
}
