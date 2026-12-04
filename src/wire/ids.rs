//! Identifiers and timestamps the translators mint: response and message
//! ids, tool-call ids, and the `created_at` an Ollama chunk carries.
//!
//! Randomness comes from the operating system through `getrandom`; there is
//! no other state and nothing is read from the environment or a file.

/// 16 random bytes as 32 lowercase hex characters, falling back to the
/// wall clock if the OS random source is unavailable.
pub fn gen_id() -> String {
    gen_id_with(random_hex, std::time::SystemTime::now)
}

fn random_hex() -> anyhow::Result<String> {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).map_err(|e| anyhow::anyhow!("no randomness: {e}"))?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

fn gen_id_with(
    random: impl FnOnce() -> anyhow::Result<String>,
    now: impl FnOnce() -> std::time::SystemTime,
) -> String {
    random().unwrap_or_else(|_| {
        let nanos = now()
            .duration_since(std::time::SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        format!("{nanos:032x}")
    })
}

/// Seconds since the Unix epoch, 0 if the clock is before it.
pub fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_default()
}

/// `unix` seconds as RFC 3339 in UTC with a `Z` suffix and whole seconds,
/// the shape Ollama's `created_at` has.
pub fn rfc3339(unix: u64) -> String {
    let days = (unix / 86_400) as i64;
    let secs = unix % 86_400;
    // Days since 1970-01-01 to a civil date (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        secs / 3_600,
        secs % 3_600 / 60,
        secs % 60
    )
}

/// The current time as [`rfc3339`].
pub fn now_rfc3339() -> String {
    rfc3339(now_unix())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gen_id_produces_distinct_lowercase_hex_ids() {
        let a = gen_id();
        let b = gen_id();
        assert_eq!(a.len(), 32, "{a}");
        assert_eq!(b.len(), 32, "{b}");
        assert!(a.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')));
        assert!(b.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')));
        assert_ne!(a, b);
    }

    #[test]
    fn gen_id_falls_back_to_clock_when_randomness_fails() {
        use std::time::{Duration, UNIX_EPOCH};

        assert_eq!(
            gen_id_with(
                || Ok("0123456789abcdef0123456789abcdef".into()),
                || panic!("clock must not be read when randomness succeeds"),
            ),
            "0123456789abcdef0123456789abcdef"
        );

        // Multiple of 100 ns so Windows FILETIME-backed SystemTime preserves it exactly.
        let fixed = Duration::new(1_700_000_000, 123_456_700);
        let fallback = gen_id_with(
            || Err(anyhow::anyhow!("no randomness")),
            || UNIX_EPOCH + fixed,
        );
        assert_eq!(fallback, format!("{:032x}", fixed.as_nanos()));
        assert_eq!(fallback.len(), 32, "{fallback}");
        assert!(fallback
            .bytes()
            .all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')));

        let pre_epoch = gen_id_with(
            || Err(anyhow::anyhow!("no randomness")),
            || UNIX_EPOCH - Duration::from_secs(1),
        );
        assert_eq!(pre_epoch, "00000000000000000000000000000000");
    }
    #[test]
    fn rfc3339_matches_known_instants() {
        assert_eq!(rfc3339(0), "1970-01-01T00:00:00Z");
        assert_eq!(rfc3339(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(rfc3339(1_700_000_000), "2023-11-14T22:13:20Z");
        assert_eq!(rfc3339(4_102_444_799), "2099-12-31T23:59:59Z");
    }
}
