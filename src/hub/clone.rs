//! Block cloning behind one trait ([`Cloner`]) and the accounting of what a set of files really
//! occupies ([`Usage`]: FIEMAP where the filesystem answers, allocated blocks otherwise).

use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::Mutex;

/// What happened to one range handed to [`Cloner::clone_range`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloneOutcome {
    /// The two files now share the blocks.
    Shared,
    /// The bytes were copied; nothing is shared.
    Copied,
}

/// Shares, or failing that copies, a byte range of one file into another.
pub trait Cloner: Send + Sync {
    fn name(&self) -> &'static str;
    /// Whether [`Cloner::clone_range`] can ever answer [`CloneOutcome::Shared`].
    fn supported(&self) -> bool;
    /// The granularity offsets and lengths must be a multiple of to share.
    fn block_size(&self) -> u64;
    /// Makes `dst[dst_off..dst_off+len]` equal `src[src_off..src_off+len]`.
    /// For a shared result, offsets and `len` are multiples of
    /// [`Cloner::block_size`]; any other range is copied.
    fn clone_range(
        &self,
        src: &File,
        src_off: u64,
        dst: &File,
        dst_off: u64,
        len: u64,
    ) -> io::Result<CloneOutcome>;
}

/// Copies a range with pread and pwrite: the portable fallback.
pub fn copy_range(src: &File, src_off: u64, dst: &File, dst_off: u64, len: u64) -> io::Result<()> {
    let mut buf = vec![0u8; (1 << 20).min(len.max(1) as usize)];
    let mut done = 0u64;
    while done < len {
        let want = buf.len().min((len - done) as usize);
        let n = super::chunker::read_full_at(src, &mut buf[..want], src_off + done)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "source ended inside a copied range",
            ));
        }
        write_all_at(dst, &buf[..n], dst_off + done)?;
        done += n as u64;
    }
    Ok(())
}

pub(crate) fn write_all_at(file: &File, buf: &[u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::write_all_at(file, buf, offset)
    }
    #[cfg(not(unix))]
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut f = file.try_clone()?;
        f.seek(SeekFrom::Start(offset))?;
        f.write_all(buf)
    }
}

/// The portable cloner: always copies.
pub struct CopyCloner;

impl Cloner for CopyCloner {
    fn name(&self) -> &'static str {
        "copy"
    }
    fn supported(&self) -> bool {
        false
    }
    fn block_size(&self) -> u64 {
        4096
    }
    fn clone_range(
        &self,
        src: &File,
        src_off: u64,
        dst: &File,
        dst_off: u64,
        len: u64,
    ) -> io::Result<CloneOutcome> {
        copy_range(src, src_off, dst, dst_off, len)?;
        Ok(CloneOutcome::Copied)
    }
}

#[cfg(target_os = "linux")]
pub use linux::LinuxCloner;

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use std::os::fd::AsRawFd;

    const FICLONERANGE: u64 = 0x4020_940d;

    #[repr(C)]
    struct FileCloneRange {
        src_fd: i64,
        src_offset: u64,
        src_length: u64,
        dest_offset: u64,
    }

    /// FICLONERANGE where the filesystem supports it (btrfs, XFS with
    /// reflink, bcachefs, ZFS block cloning), else `copy_file_range`, else
    /// pread/pwrite.
    pub struct LinuxCloner {
        block: u64,
        reflink: bool,
    }

    impl LinuxCloner {
        /// Probes the filesystem holding `dir` by cloning between two scratch files.
        pub fn probe(dir: &Path) -> LinuxCloner {
            for block in [4096u64, 8192, 16384, 65536, 131072] {
                if probe_once(dir, block).unwrap_or(false) {
                    return LinuxCloner {
                        block,
                        reflink: true,
                    };
                }
            }
            LinuxCloner {
                block: 4096,
                reflink: false,
            }
        }

        pub fn with(block: u64, reflink: bool) -> LinuxCloner {
            LinuxCloner { block, reflink }
        }
    }

    fn ioctl_clone(src: &File, src_off: u64, dst: &File, dst_off: u64, len: u64) -> io::Result<()> {
        let arg = FileCloneRange {
            src_fd: i64::from(src.as_raw_fd()),
            src_offset: src_off,
            src_length: len,
            dest_offset: dst_off,
        };
        // SAFETY: `arg` is a valid file_clone_range for the duration of the call.
        let rc = unsafe { libc::ioctl(dst.as_raw_fd(), FICLONERANGE as _, &arg) };
        if rc == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }

    fn probe_once(dir: &Path, block: u64) -> io::Result<bool> {
        let tag = format!(
            ".reflink-probe-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        );
        let (a, b) = (dir.join(format!("{tag}-a")), dir.join(format!("{tag}-b")));
        let result = (|| {
            let src = File::create_new(&a)?;
            let dst = File::create_new(&b)?;
            let data = vec![0x5au8; (block * 2) as usize];
            write_all_at(&src, &data, 0)?;
            write_all_at(&dst, &data, 0)?;
            src.sync_all()?;
            match ioctl_clone(&src, 0, &dst, block, block) {
                Ok(()) => Ok(true),
                Err(_) => Ok(false),
            }
        })();
        let _ = std::fs::remove_file(&a);
        let _ = std::fs::remove_file(&b);
        result
    }

    fn copy_file_range(
        src: &File,
        src_off: u64,
        dst: &File,
        dst_off: u64,
        len: u64,
    ) -> io::Result<bool> {
        let mut done = 0u64;
        while done < len {
            let mut so = (src_off + done) as i64;
            let mut dof = (dst_off + done) as i64;
            let want = (len - done).min(1 << 30) as usize;
            // SAFETY: both offsets are valid in-out pointers for the call.
            let n = unsafe {
                libc::copy_file_range(src.as_raw_fd(), &mut so, dst.as_raw_fd(), &mut dof, want, 0)
            };
            if n < 0 {
                let err = io::Error::last_os_error();
                if done == 0 {
                    return match err.raw_os_error() {
                        Some(libc::ENOSYS | libc::EXDEV | libc::EINVAL | libc::EOPNOTSUPP) => {
                            Ok(false)
                        }
                        _ => Err(err),
                    };
                }
                return Err(err);
            }
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "source ended inside a copied range",
                ));
            }
            done += n as u64;
        }
        Ok(true)
    }

    impl Cloner for LinuxCloner {
        fn name(&self) -> &'static str {
            if self.reflink {
                "ficlonerange"
            } else {
                "copy_file_range"
            }
        }
        fn supported(&self) -> bool {
            self.reflink
        }
        fn block_size(&self) -> u64 {
            self.block
        }
        fn clone_range(
            &self,
            src: &File,
            src_off: u64,
            dst: &File,
            dst_off: u64,
            len: u64,
        ) -> io::Result<CloneOutcome> {
            let aligned = src_off.is_multiple_of(self.block)
                && dst_off.is_multiple_of(self.block)
                && len.is_multiple_of(self.block);
            if self.reflink
                && aligned
                && len > 0
                && ioctl_clone(src, src_off, dst, dst_off, len).is_ok()
            {
                return Ok(CloneOutcome::Shared);
            }
            if !copy_file_range(src, src_off, dst, dst_off, len)? {
                copy_range(src, src_off, dst, dst_off, len)?;
            }
            Ok(CloneOutcome::Copied)
        }
    }
}

/// The cloner for the filesystem holding `dir`.
pub fn detect(dir: &Path) -> Box<dyn Cloner> {
    #[cfg(target_os = "linux")]
    {
        Box::new(LinuxCloner::probe(dir))
    }
    #[cfg(not(target_os = "linux"))]
    {
        // macOS `clonefile` shares whole files only, and a blob that equals
        // another whole file has the same digest and is stored once already,
        // so there is no sub-file sharing to offer there; Windows has no
        // portable range clone. Both copy.
        let _ = dir;
        Box::new(CopyCloner)
    }
}

/// One call a [`RecordingCloner`] saw.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloneCall {
    pub src_off: u64,
    pub dst_off: u64,
    pub len: u64,
    pub shared: bool,
}

/// A cloner for tests: copies the bytes (so files stay correct), records every
/// call and reports a range as shared when it is aligned, as a reflink
/// filesystem would.
pub struct RecordingCloner {
    block: u64,
    pub calls: Mutex<Vec<CloneCall>>,
}

impl RecordingCloner {
    pub fn new(block: u64) -> Self {
        RecordingCloner {
            block,
            calls: Mutex::new(Vec::new()),
        }
    }

    /// Bytes reported shared so far.
    pub fn shared_bytes(&self) -> u64 {
        self.calls
            .lock()
            .unwrap()
            .iter()
            .filter(|c| c.shared)
            .map(|c| c.len)
            .sum()
    }
}

impl Cloner for RecordingCloner {
    fn name(&self) -> &'static str {
        "recording"
    }
    fn supported(&self) -> bool {
        true
    }
    fn block_size(&self) -> u64 {
        self.block
    }
    fn clone_range(
        &self,
        src: &File,
        src_off: u64,
        dst: &File,
        dst_off: u64,
        len: u64,
    ) -> io::Result<CloneOutcome> {
        copy_range(src, src_off, dst, dst_off, len)?;
        let shared = src_off.is_multiple_of(self.block)
            && dst_off.is_multiple_of(self.block)
            && len.is_multiple_of(self.block)
            && len > 0;
        self.calls.lock().unwrap().push(CloneCall {
            src_off,
            dst_off,
            len,
            shared,
        });
        Ok(if shared {
            CloneOutcome::Shared
        } else {
            CloneOutcome::Copied
        })
    }
}

/// A byte range of a stored blob that matches a range of the new file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Run {
    pub dst_off: u64,
    pub len: u64,
    pub src: u32,
    pub src_off: u64,
}

/// A clone the block size allows: whole blocks of a [`Run`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloneOp {
    pub dst_off: u64,
    pub len: u64,
    pub src: u32,
    pub src_off: u64,
}

/// The clones of `runs` at `block` granularity. A run only shares when the
/// source and destination offsets are congruent modulo the block size; the
/// partial blocks at its ends are left to be written. Returns the ops and the
/// number of matched bytes that could not be shared.
pub fn align_runs(runs: &[Run], block: u64) -> (Vec<CloneOp>, u64) {
    let mut ops = Vec::new();
    let mut lost = 0u64;
    for run in runs {
        let first = run.dst_off.div_ceil(block) * block;
        let last = (run.dst_off + run.len) / block * block;
        let skew = first - run.dst_off;
        if last <= first || !(run.src_off + skew).is_multiple_of(block) {
            lost += run.len;
            continue;
        }
        ops.push(CloneOp {
            dst_off: first,
            len: last - first,
            src: run.src,
            src_off: run.src_off + skew,
        });
        lost += run.len - (last - first);
    }
    (ops, lost)
}

/// What a set of files occupies on disk.
#[derive(Debug, Default, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Usage {
    /// Sum of file sizes.
    pub logical_bytes: u64,
    /// Sum of `st_blocks * 512` over distinct inodes (counts a shared block once per file).
    pub allocated_bytes: u64,
    /// Bytes of distinct physical extents, from FIEMAP; `None` where the
    /// filesystem has no FIEMAP.
    pub physical_bytes: Option<u64>,
    /// Bytes of distinct physical extents the filesystem flags as shared with
    /// another file (counted once, however many of the files reference them).
    pub shared_extent_bytes: Option<u64>,
    pub files: u64,
}

impl Usage {
    /// The bytes actually occupied: FIEMAP's distinct extents when known, else allocated blocks.
    pub fn stored_bytes(&self) -> u64 {
        self.physical_bytes.unwrap_or(self.allocated_bytes)
    }
}

#[derive(Default)]
pub struct Accountant {
    usage: Usage,
    inodes: std::collections::HashSet<(u64, u64)>,
    extents: Vec<(u64, u64)>,
    fiemap_ok: bool,
    fiemap_failed: bool,
    shared: Vec<(u64, u64)>,
    unplaced: u64,
}

/// Bytes covered by the union of `(start, length)` ranges.
fn union_len(mut ranges: Vec<(u64, u64)>) -> u64 {
    ranges.sort_unstable();
    let mut total = 0u64;
    let mut end = 0u64;
    for (start, len) in ranges {
        let stop = start + len;
        if stop > end {
            total += stop - start.max(end);
            end = stop;
        }
    }
    total
}

impl Accountant {
    pub fn new() -> Self {
        Accountant::default()
    }

    pub fn add(&mut self, path: &Path) -> io::Result<()> {
        let file = File::open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Ok(());
        }
        #[cfg(unix)]
        let (dev, ino, blocks) = {
            use std::os::unix::fs::MetadataExt;
            (meta.dev(), meta.ino(), meta.blocks())
        };
        #[cfg(not(unix))]
        let (dev, ino, blocks) = (0u64, self.usage.files, meta.len().div_ceil(512));
        if !self.inodes.insert((dev, ino)) {
            return Ok(());
        }
        self.usage.files += 1;
        self.usage.logical_bytes += meta.len();
        self.usage.allocated_bytes += blocks * 512;
        match fiemap(&file, meta.len()) {
            Some(extents) => {
                self.fiemap_ok = true;
                for e in extents {
                    if e.physical_known {
                        self.extents.push((e.physical, e.length));
                        if e.shared {
                            self.shared.push((e.physical, e.length));
                        }
                    } else {
                        self.unplaced += e.length;
                    }
                }
            }
            None => self.fiemap_failed = true,
        }
        Ok(())
    }

    pub fn finish(mut self) -> Usage {
        if self.fiemap_ok && !self.fiemap_failed {
            let total = union_len(self.extents);
            // Extents with no physical address (inline data, unplaced) cannot
            // be shared, so each counts in full.
            self.usage.physical_bytes = Some(total + self.unplaced);
            self.usage.shared_extent_bytes = Some(union_len(self.shared));
        }
        self.usage
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Extent {
    pub physical: u64,
    pub length: u64,
    pub shared: bool,
    pub physical_known: bool,
}

/// The extents of `file`, or `None` where FIEMAP is unavailable.
#[cfg(target_os = "linux")]
pub fn fiemap(file: &File, len: u64) -> Option<Vec<Extent>> {
    use std::os::fd::AsRawFd;
    const FS_IOC_FIEMAP: u64 = 0xC020_660B;
    const FIEMAP_FLAG_SYNC: u32 = 1;
    const SHARED: u32 = 0x2000;
    const UNKNOWN_LOCATION: u32 = 0x2;
    const DELALLOC: u32 = 0x4;
    const NOT_ALIGNED: u32 = 0x100;
    const INLINE: u32 = 0x200;
    const LAST: u32 = 0x1;
    const BATCH: usize = 512;
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct FiemapExtent {
        logical: u64,
        physical: u64,
        length: u64,
        reserved: [u64; 2],
        flags: u32,
        reserved2: [u32; 3],
    }
    #[repr(C)]
    struct Request {
        start: u64,
        length: u64,
        flags: u32,
        mapped: u32,
        count: u32,
        reserved: u32,
        extents: [FiemapExtent; BATCH],
    }
    if len == 0 {
        return Some(Vec::new());
    }
    let mut out = Vec::new();
    let mut start = 0u64;
    let mut req = Box::new(Request {
        start: 0,
        length: 0,
        flags: 0,
        mapped: 0,
        count: 0,
        reserved: 0,
        extents: [FiemapExtent::default(); BATCH],
    });
    loop {
        req.start = start;
        req.length = u64::MAX - start;
        req.flags = FIEMAP_FLAG_SYNC;
        req.mapped = 0;
        req.count = BATCH as u32;
        // SAFETY: `req` is a fiemap header followed by BATCH extents, as the ioctl expects.
        let rc = unsafe {
            libc::ioctl(
                file.as_raw_fd(),
                FS_IOC_FIEMAP as _,
                &mut *req as *mut Request,
            )
        };
        if rc != 0 {
            return None;
        }
        if req.mapped == 0 {
            break;
        }
        let mut last = false;
        for e in &req.extents[..req.mapped as usize] {
            out.push(Extent {
                physical: e.physical,
                length: e.length,
                shared: e.flags & SHARED != 0,
                physical_known: e.flags & (UNKNOWN_LOCATION | DELALLOC | NOT_ALIGNED | INLINE) == 0,
            });
            start = e.logical + e.length;
            last |= e.flags & LAST != 0;
        }
        if last {
            break;
        }
    }
    Some(out)
}

#[cfg(not(target_os = "linux"))]
pub fn fiemap(_file: &File, _len: u64) -> Option<Vec<Extent>> {
    None
}

/// Usage of every file in `paths`.
pub fn usage_of<I: IntoIterator<Item = std::path::PathBuf>>(paths: I) -> Usage {
    let mut acc = Accountant::new();
    for p in paths {
        let _ = acc.add(&p);
    }
    acc.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn aligned_runs_become_clones_and_the_rest_is_counted_lost() {
        let block = 4096;
        let runs = vec![
            // starts and ends off-block, source and destination congruent
            Run {
                dst_off: 1000,
                len: 20_000,
                src: 0,
                src_off: 1000,
            },
            // not congruent: nothing can be shared
            Run {
                dst_off: 100_000,
                len: 50_000,
                src: 1,
                src_off: 100_001,
            },
            // shorter than a block
            Run {
                dst_off: 200_000,
                len: 100,
                src: 0,
                src_off: 200_000,
            },
        ];
        let (ops, lost) = align_runs(&runs, block);
        assert_eq!(
            ops,
            vec![CloneOp {
                dst_off: 4096,
                len: 16384,
                src: 0,
                src_off: 4096
            }]
        );
        assert_eq!(lost, 20_000 - 16384 + 50_000 + 100);
    }

    #[test]
    fn a_shifted_copy_shares_nothing_but_a_block_multiple_shift_shares_everything() {
        let run = |shift: u64| Run {
            dst_off: 4096 + shift,
            len: 40_960,
            src: 0,
            src_off: 4096,
        };
        let (ops, _) = align_runs(&[run(32)], 4096);
        assert!(ops.is_empty());
        let (ops, _) = align_runs(&[run(8192)], 4096);
        assert_eq!(ops.iter().map(|o| o.len).sum::<u64>(), 40_960);
    }

    #[test]
    fn recording_cloner_copies_and_models_sharing() {
        let dir = tempfile::tempdir().unwrap();
        let mut a = File::create(dir.path().join("a")).unwrap();
        a.write_all(&vec![7u8; 16384]).unwrap();
        let a = File::open(dir.path().join("a")).unwrap();
        let b = std::fs::OpenOptions::new()
            .write(true)
            .read(true)
            .create(true)
            .truncate(true)
            .open(dir.path().join("b"))
            .unwrap();
        b.set_len(16384).unwrap();
        let c = RecordingCloner::new(4096);
        assert_eq!(
            c.clone_range(&a, 4096, &b, 8192, 8192).unwrap(),
            CloneOutcome::Shared
        );
        assert_eq!(
            c.clone_range(&a, 1, &b, 0, 100).unwrap(),
            CloneOutcome::Copied
        );
        assert_eq!(c.shared_bytes(), 8192);
        let mut got = vec![0u8; 8192];
        super::super::chunker::read_full_at(&b, &mut got, 8192).unwrap();
        assert!(got.iter().all(|x| *x == 7));
    }

    #[cfg(unix)]
    #[test]
    fn usage_counts_a_hardlink_once_and_reports_allocation() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("f");
        std::fs::write(&p, vec![1u8; 100_000]).unwrap();
        std::fs::hard_link(&p, dir.path().join("g")).unwrap();
        let u = usage_of([p.clone(), dir.path().join("g")]);
        assert_eq!(u.files, 1);
        assert_eq!(u.logical_bytes, 100_000);
        assert!(u.allocated_bytes >= 100_000);
        if let Some(phys) = u.physical_bytes {
            assert!(phys >= 100_000 / 2 && phys <= u.allocated_bytes + 8192);
        }
    }

    /// Runs against the real syscall only where the data dir's filesystem clones.
    #[cfg(target_os = "linux")]
    #[test]
    fn real_reflink_when_the_filesystem_has_it() {
        let dir = tempfile::tempdir_in(std::env::temp_dir()).unwrap();
        let cloner = LinuxCloner::probe(dir.path());
        if !cloner.supported() {
            eprintln!(
                "SKIPPED real_reflink_when_the_filesystem_has_it: {} does not support FICLONERANGE; \
                 run this test on btrfs, XFS with reflink or bcachefs to verify physical sub-file sharing",
                dir.path().display()
            );
            return;
        }
        let block = cloner.block_size() as usize;
        let src_path = dir.path().join("src");
        std::fs::write(&src_path, vec![9u8; block * 64]).unwrap();
        let src = File::open(&src_path).unwrap();
        let dst_path = dir.path().join("dst");
        std::fs::write(&dst_path, vec![0u8; block * 64]).unwrap();
        let dst = std::fs::OpenOptions::new()
            .write(true)
            .read(true)
            .open(&dst_path)
            .unwrap();
        assert_eq!(
            cloner
                .clone_range(&src, 0, &dst, 0, (block * 64) as u64)
                .unwrap(),
            CloneOutcome::Shared
        );
        dst.sync_all().unwrap();
        let u = usage_of([src_path, dst_path]);
        assert!(u.physical_bytes.unwrap() < u.logical_bytes, "{u:?}");
        let shared = u.shared_extent_bytes.unwrap();
        assert!(
            shared >= (block * 64) as u64 && shared <= u.logical_bytes,
            "shared extents must count each distinct shared extent once: {u:?}"
        );
    }

    #[test]
    fn overlapping_ranges_are_counted_once() {
        assert_eq!(
            union_len(vec![(100, 50), (120, 100), (500, 10), (0, 10)]),
            140
        );
        assert_eq!(union_len(Vec::new()), 0);
    }
}
