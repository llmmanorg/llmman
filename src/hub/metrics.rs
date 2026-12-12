//! Prometheus text-format metrics for `/metrics`, in the shape of
//! [`crate::metrics`]: counters and duration sums keyed by name and an
//! already rendered label string, behind one lock.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Duration;

#[derive(Default)]
pub struct Metrics {
    inner: Mutex<Inner>,
    access_log: std::sync::atomic::AtomicBool,
}

/// One structured log line (JSON, one object per line) on stderr.
pub fn log_event(level: &str, event: &str, fields: serde_json::Value) {
    let mut line = serde_json::json!({
        "ts": chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
        "level": level,
        "event": event,
    });
    if let (Some(obj), Some(extra)) = (line.as_object_mut(), fields.as_object()) {
        obj.extend(extra.clone());
    }
    eprintln!("{line}");
}

#[derive(Default)]
struct Inner {
    counters: BTreeMap<String, u64>,
    /// (count, seconds) per labelled family.
    durations: BTreeMap<String, (u64, f64)>,
}

fn escape(v: &str) -> String {
    v.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

impl Metrics {
    pub fn inc(&self, name: &str) {
        self.add(name, 1);
    }

    pub fn add(&self, name: &str, n: u64) {
        *self
            .inner
            .lock()
            .unwrap()
            .counters
            .entry(name.to_string())
            .or_default() += n;
    }

    /// Logs every request as a structured line (off by default: it costs a write per request).
    pub fn set_access_log(&self, on: bool) {
        self.access_log
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn request(&self, proto: &str, route: &str, status: u16, took: Duration) {
        if self.access_log.load(std::sync::atomic::Ordering::Relaxed) || status >= 500 {
            log_event(
                if status >= 500 { "error" } else { "info" },
                "request",
                serde_json::json!({ "protocol": proto, "route": route, "status": status, "ms": took.as_secs_f64() * 1000.0 }),
            );
        }
        let mut g = self.inner.lock().unwrap();
        let labels = format!(
            "protocol=\"{proto}\",route=\"{}\",status=\"{status}\"",
            escape(route)
        );
        *g.counters
            .entry(format!("llmman_hub_requests_total{{{labels}}}"))
            .or_default() += 1;
        let d = g
            .durations
            .entry(format!(
                "{{protocol=\"{proto}\",route=\"{}\"}}",
                escape(route)
            ))
            .or_default();
        d.0 += 1;
        d.1 += took.as_secs_f64();
    }

    pub fn render(&self, gauges: &[(&str, f64)]) -> String {
        let g = self.inner.lock().unwrap();
        let mut out = String::new();
        out.push_str("# HELP llmman_hub_requests_total Requests by protocol, route and status.\n# TYPE llmman_hub_requests_total counter\n");
        for (k, v) in g
            .counters
            .iter()
            .filter(|(k, _)| k.starts_with("llmman_hub_requests_total{"))
        {
            out.push_str(&format!("{k} {v}\n"));
        }
        out.push_str("# HELP llmman_hub_request_seconds Time spent answering requests.\n# TYPE llmman_hub_request_seconds summary\n");
        for (k, (n, s)) in &g.durations {
            let labels = k.trim_end_matches('}');
            out.push_str(&format!("llmman_hub_request_seconds_count{k} {n}\nllmman_hub_request_seconds_sum{labels}}} {s}\n"));
        }
        for (k, v) in g
            .counters
            .iter()
            .filter(|(k, _)| !k.starts_with("llmman_hub_requests_total{"))
        {
            let name = format!("llmman_hub_{k}");
            out.push_str(&format!("# TYPE {name} counter\n{name} {v}\n"));
        }
        for (name, v) in gauges {
            out.push_str(&format!(
                "# TYPE llmman_hub_{name} gauge\nllmman_hub_{name} {v}\n"
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_prometheus_text() {
        let m = Metrics::default();
        m.request("oci", "blob", 200, Duration::from_millis(5));
        m.request("oci", "blob", 200, Duration::from_millis(5));
        m.inc("scans_total");
        let text = m.render(&[("blobs", 3.0)]);
        assert!(text
            .contains(r#"llmman_hub_requests_total{protocol="oci",route="blob",status="200"} 2"#));
        assert!(text.contains(r#"llmman_hub_request_seconds_count{protocol="oci",route="blob"} 2"#));
        assert!(text.contains("llmman_hub_scans_total 1"));
        assert!(text.contains("llmman_hub_blobs 3"));
    }
}
