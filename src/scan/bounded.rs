//! Bounded file access shared by every scanner.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

/// Opens a regular file without following a symlink or waiting on a FIFO.
pub(crate) fn open_regular(path: &Path) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::custom_flags(&mut opts, libc::O_NOFOLLOW | libc::O_NONBLOCK);
    #[cfg(not(unix))]
    if path.symlink_metadata()?.file_type().is_symlink() {
        return Err(io::Error::other("is a symbolic link"));
    }
    let file = opts.open(path)?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::other("not a regular file"));
    }
    Ok(file)
}

/// Up to `len` bytes at `offset`; fewer at the end of the file.
pub(crate) fn read_at(file: &mut File, offset: u64, len: usize) -> io::Result<Vec<u8>> {
    file.seek(SeekFrom::Start(offset))?;
    let mut buf = Vec::new();
    (&mut *file).take(len as u64).read_to_end(&mut buf)?;
    Ok(buf)
}

/// Exactly `len` bytes at `offset`; a short file is an error.
pub(crate) fn read_exact_at(file: &mut File, offset: u64, len: usize) -> io::Result<Vec<u8>> {
    file.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf)?;
    Ok(buf)
}

/// The first `cap` bytes of the file, and whether there were more.
pub(crate) fn read_capped(file: &mut File, cap: u64) -> io::Result<(Vec<u8>, bool)> {
    let mut buf = Vec::new();
    file.seek(SeekFrom::Start(0))?;
    file.take(cap + 1).read_to_end(&mut buf)?;
    let more = buf.len() as u64 > cap;
    buf.truncate(cap as usize);
    Ok((buf, more))
}

/// Feeds `len` bytes from `offset` to `f`, one megabyte at a time.
pub(crate) fn for_chunks(
    file: &mut File,
    offset: u64,
    len: u64,
    mut f: impl FnMut(&[u8], u64),
) -> io::Result<()> {
    file.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; 1 << 20];
    let (mut at, end) = (offset, offset.saturating_add(len));
    while at < end {
        let want = buf.len().min((end - at) as usize);
        file.read_exact(&mut buf[..want])?;
        f(&buf[..want], at);
        at += want as u64;
    }
    Ok(())
}
