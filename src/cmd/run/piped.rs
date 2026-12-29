//! What is piped into a one-shot `llmman run`.

use std::io::{self, BufRead, BufReader, IsTerminal, Read};
use std::sync::mpsc;
use std::time::Duration;

use anyhow::Context;

/// The most text read from stdin: more than any context window holds, and
/// within the daemon's 32 MiB body limit once escaped as JSON.
const MAX_MIB: usize = 16;

/// How long a run that already has a prompt waits for the first byte. An open
/// pipe nobody writes to looks the same as one whose writer is still busy.
const PATIENCE: Duration = Duration::from_secs(5);

/// The text on stdin for a one-shot run, empty when there is none. Without a
/// prompt of its own the run waits for it (one line from a terminal); with
/// one, a terminal is not read and a silent pipe is given up on.
pub(super) fn text(has_prompt: bool) -> anyhow::Result<String> {
    let stdin = io::stdin();
    if !stdin.is_terminal() {
        return text_from(stdin, has_prompt, PATIENCE);
    }
    let mut line = String::new();
    if !has_prompt {
        stdin.read_line(&mut line)?;
    }
    Ok(line.trim().to_string())
}

fn text_from(
    input: impl Read + Send + 'static,
    has_prompt: bool,
    patience: Duration,
) -> anyhow::Result<String> {
    let text = if has_prompt {
        read_if_sent(input, patience)?
    } else {
        read_all(input)?
    };
    // Only the end: the first line's indentation can matter.
    Ok(text.trim_end().to_string())
}

/// `piped`, a newline, `prompt`; just the one when the other is empty.
pub(super) fn join(piped: &str, prompt: String) -> String {
    match (piped, prompt.as_str()) {
        ("", _) => prompt,
        (_, "") => piped.to_string(),
        _ => format!("{piped}\n{prompt}"),
    }
}

/// [`read_all`], or nothing when no byte and no end of input came within
/// `patience`. The thread left reading then ends with the process.
fn read_if_sent(input: impl Read + Send + 'static, patience: Duration) -> anyhow::Result<String> {
    let (started, wait) = mpsc::channel();
    let reader = std::thread::spawn(move || {
        let mut input = BufReader::new(input);
        // An error comes up again in `read_all`.
        let _ = input.fill_buf();
        let _ = started.send(());
        read_all(input)
    });
    if wait.recv_timeout(patience) == Err(mpsc::RecvTimeoutError::Timeout) {
        eprintln!(
            "[llmman] warning: nothing on stdin after {} s, sending the prompt alone \
             (`< /dev/null` skips the wait; save slow output to a file and use `< file`)",
            patience.as_secs()
        );
        return Ok(String::new());
    }
    reader.join().expect("stdin reader panicked")
}

/// All of `input`, which must be UTF-8 and at most [`MAX_MIB`].
pub(super) fn read_all(input: impl Read) -> anyhow::Result<String> {
    let max = MAX_MIB << 20;
    let mut bytes = Vec::new();
    input
        .take(max as u64 + 1)
        .read_to_end(&mut bytes)
        .context("read stdin")?;
    anyhow::ensure!(
        bytes.len() <= max,
        "stdin is larger than the {MAX_MIB} MiB `llmman run` accepts"
    );
    String::from_utf8(bytes).map_err(|e| {
        let at = e.utf8_error().valid_up_to();
        anyhow::anyhow!("stdin is not UTF-8 text (invalid byte at offset {at})")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Long enough that only an input that never starts could reach it.
    const FOREVER: Duration = Duration::MAX;

    /// `bytes`, then a pipe that stays open until the sender is dropped.
    struct OpenPipe(io::Cursor<Vec<u8>>, mpsc::Receiver<()>);

    impl Read for OpenPipe {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            match self.0.read(buf)? {
                0 => {
                    let _ = self.1.recv();
                    Ok(0)
                }
                n => Ok(n),
            }
        }
    }

    fn open_pipe(bytes: &[u8]) -> (mpsc::Sender<()>, OpenPipe) {
        let (writer, open) = mpsc::channel();
        (writer, OpenPipe(io::Cursor::new(bytes.to_vec()), open))
    }

    #[test]
    fn every_line_is_read_with_and_without_a_prompt() {
        for has_prompt in [true, false] {
            let input: &[u8] = b"  one\n\ntwo\r\nthree\n\n";
            let text = text_from(input, has_prompt, FOREVER).unwrap();
            assert_eq!(text, "  one\n\ntwo\r\nthree");
        }
    }

    #[test]
    fn blank_input_is_no_input() {
        for has_prompt in [true, false] {
            for input in ["", "\n", " \r\n\t\n"] {
                let text = text_from(input.as_bytes(), has_prompt, FOREVER).unwrap();
                assert_eq!(text, "", "{input:?}");
            }
        }
        assert_eq!(join("", "why?".into()), "why?");
        assert_eq!(join("log", "why?".into()), "log\nwhy?");
        assert_eq!(join("log", String::new()), "log");
    }

    #[test]
    fn a_silent_open_pipe_does_not_hold_up_a_prompt() {
        let (_writer, pipe) = open_pipe(b"");
        assert_eq!(text_from(pipe, true, Duration::ZERO).unwrap(), "");
    }

    #[test]
    fn input_that_is_not_utf8_or_too_large_is_an_error() {
        let max = (MAX_MIB as u64) << 20;
        for has_prompt in [true, false] {
            let err = text_from(&b"ok \xff\xfe"[..], has_prompt, FOREVER).unwrap_err();
            assert!(err.to_string().contains("not UTF-8"), "{err:#}");
            assert!(err.to_string().contains("offset 3"), "{err:#}");
            let err = text_from(io::repeat(b'a'), has_prompt, FOREVER).unwrap_err();
            assert!(err.to_string().contains("16 MiB"), "{err:#}");
        }
        let text = read_all(io::repeat(b'a').take(max)).unwrap();
        assert_eq!(text.len() as u64, max);
    }
}
