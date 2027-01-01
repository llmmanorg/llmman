//! One web page, fetched by llmman itself.
//!
//! The URL can come from a model that read it on some page, so it is hostile
//! input: only http(s), only public addresses, on every redirect, checked
//! where the connection is made so a name cannot resolve to one address for
//! the check and to another for the connection.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use futures::future::BoxFuture;
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use reqwest::header::{CONTENT_ENCODING, CONTENT_TYPE, LOCATION};
use reqwest::Url;

use super::{html, Failure, FailureKind, Page};
use crate::wire::websearch::cut;

const MAX_REDIRECTS: usize = 5;

/// The whole fetch, redirects included.
const DEADLINE: Duration = Duration::from_secs(30);

/// Most of a page that is read; the rest is left.
const MAX_PAGE_BYTES: usize = 5 << 20;

/// Most of a page's text that is returned.
pub(super) const MAX_PAGE_CHARS: usize = 100_000;

/// A page's text, cut to what is returned.
pub(super) fn cut_page(text: &str) -> String {
    cut(text, MAX_PAGE_CHARS)
}

fn refused(message: String) -> Failure {
    Failure::new(FailureKind::Request, message)
}

// ---------------------------------------------------------------------------
// Addresses
// ---------------------------------------------------------------------------

/// Whether `ip` is on the public internet: not loopback, private,
/// link-local, shared, reserved, multicast or a cloud's metadata service.
pub(crate) fn is_public(ip: IpAddr) -> bool {
    match ip.to_canonical() {
        IpAddr::V4(ip) => is_public_v4(ip),
        IpAddr::V6(ip) => is_public_v6(ip),
    }
}

fn is_public_v4(ip: Ipv4Addr) -> bool {
    let [a, b, c, _] = ip.octets();
    !(ip.is_private()
        || ip.is_loopback()
        || ip.is_link_local()
        || ip.is_documentation()
        || a == 0
        || a >= 224
        || (a == 100 && (64..128).contains(&b))
        || (a == 192 && b == 0 && c == 0)
        || (a == 198 && (b == 18 || b == 19))
        // Azure's WireServer, on every VM, in otherwise public space.
        || ip == Ipv4Addr::new(168, 63, 129, 16))
}

fn is_public_v6(ip: Ipv6Addr) -> bool {
    let s = ip.segments();
    // NAT64: the IPv4 address it stands for is what is reached.
    if s[..6] == [0x64, 0xff9b, 0, 0, 0, 0] {
        let [.., a, b, c, d] = ip.octets();
        return is_public_v4(Ipv4Addr::new(a, b, c, d));
    }
    // Global unicast, less the blocks in it that tunnel to an IPv4 address
    // (Teredo, 6to4) or are set aside.
    (s[0] & 0xe000) == 0x2000
        && !(s[0] == 0x2001 && s[1] < 0x200)
        && !(s[0] == 0x2001 && s[1] == 0xdb8)
        && s[0] != 0x2002
        && !(s[0] == 0x3fff && s[1] < 0x1000)
}

/// An address the fetch may not connect to, as the resolver's error.
#[derive(Debug)]
struct NotPublic(String);

impl std::fmt::Display for NotPublic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} is not a public internet address", self.0)
    }
}

impl std::error::Error for NotPublic {}

/// `url` if it may be fetched as far as the URL alone says. `https://` is
/// assumed where there is no scheme.
pub(super) fn public_url(url: &str) -> Result<Url, Failure> {
    checked_url(url, is_public)
}

fn checked_url(url: &str, public: fn(IpAddr) -> bool) -> Result<Url, Failure> {
    let url = url.trim();
    let absolute = if url.contains("://") {
        url.to_string()
    } else {
        format!("https://{url}")
    };
    let parsed =
        Url::parse(&absolute).map_err(|e| refused(format!("{url:?} is not a URL: {e}")))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(refused(format!(
            "only http and https pages can be fetched, not {}",
            parsed.scheme()
        )));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(refused(
            "a URL with a user name or password in it is not fetched".into(),
        ));
    }
    let literal = match parsed.host() {
        Some(url::Host::Ipv4(ip)) => Some(IpAddr::V4(ip)),
        Some(url::Host::Ipv6(ip)) => Some(IpAddr::V6(ip)),
        Some(url::Host::Domain(name)) => {
            let name = name.trim_end_matches('.').to_ascii_lowercase();
            let local = ["localhost", "local", "internal"]
                .iter()
                .any(|tld| name.rsplit('.').next() == Some(*tld));
            if local {
                return Err(refused(NotPublic(name).to_string()));
            }
            None
        }
        None => return Err(refused(format!("{url:?} names no host"))),
    };
    match literal {
        Some(ip) if !public(ip) => Err(refused(NotPublic(ip.to_string()).to_string())),
        _ => Ok(parsed),
    }
}

/// Resolves a host name; the system's resolver outside tests.
type Lookup = Arc<dyn Fn(String) -> BoxFuture<'static, std::io::Result<Vec<IpAddr>>> + Send + Sync>;

/// The client's resolver: its answer is what the client connects to.
struct PublicOnly {
    lookup: Lookup,
    public: fn(IpAddr) -> bool,
}

impl Resolve for PublicOnly {
    fn resolve(&self, name: Name) -> Resolving {
        let host = name.as_str().to_string();
        let found = (self.lookup)(host.clone());
        let public = self.public;
        Box::pin(async move {
            let found = found.await?;
            // One bad address condemns the name: which one a client would
            // use is up to it.
            if let Some(ip) = found.iter().find(|ip| !public(**ip)) {
                return Err(NotPublic(format!("{host} ({ip})")).into());
            }
            Ok(Box::new(found.into_iter().map(|ip| SocketAddr::new(ip, 0))) as Addrs)
        })
    }
}

// ---------------------------------------------------------------------------
// Fetching
// ---------------------------------------------------------------------------

/// Fetches pages. No proxy, no cookies, no credentials.
#[derive(Clone)]
pub(crate) struct Fetcher {
    client: reqwest::Client,
    public: fn(IpAddr) -> bool,
}

impl std::fmt::Debug for Fetcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Fetcher")
    }
}

impl Fetcher {
    pub(super) fn new() -> anyhow::Result<Self> {
        let lookup: Lookup = Arc::new(|host| {
            Box::pin(async move {
                let found = tokio::net::lookup_host((host, 0)).await?;
                Ok(found.map(|addr| addr.ip()).collect())
            })
        });
        Self::with(lookup, is_public)
    }

    pub(super) fn with(lookup: Lookup, public: fn(IpAddr) -> bool) -> anyhow::Result<Self> {
        let client = crate::auth::trusted_client()?
            .dns_resolver(Arc::new(PublicOnly { lookup, public }))
            // A proxy would resolve the name itself, out of reach of the check.
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(10))
            .user_agent(concat!("llmman/", env!("CARGO_PKG_VERSION")))
            .build()
            .context("build the web fetch client")?;
        Ok(Self { client, public })
    }

    pub(super) async fn fetch(&self, url: &str) -> Result<Page, Failure> {
        tokio::time::timeout(DEADLINE, self.follow(url))
            .await
            .unwrap_or_else(|_| {
                Err(Failure::new(
                    FailureKind::Unreachable,
                    format!("the page did not arrive in {} s", DEADLINE.as_secs()),
                ))
            })
    }

    async fn follow(&self, url: &str) -> Result<Page, Failure> {
        let mut url = checked_url(url, self.public)?;
        for _ in 0..=MAX_REDIRECTS {
            let reply = self
                .client
                .get(url.clone())
                .header("accept", "text/html, text/*;q=0.9, */*;q=0.1")
                .send()
                .await
                .map_err(|e| unreachable(&url, e))?;
            let status = reply.status();
            let next = reply
                .headers()
                .get(LOCATION)
                .filter(|_| status.is_redirection());
            let Some(next) = next else {
                if !status.is_success() {
                    return Err(Failure::new(
                        FailureKind::Refused,
                        format!("{url} answered {status}"),
                    ));
                }
                return read_page(&url, reply).await;
            };
            let next = String::from_utf8_lossy(next.as_bytes());
            let joined = url
                .join(&next)
                .map_err(|e| refused(format!("{url} redirects to a bad URL: {e}")))?;
            url = checked_url(joined.as_str(), self.public)?;
        }
        Err(refused(format!(
            "the page redirects more than {MAX_REDIRECTS} times"
        )))
    }
}

/// A failed request as its cause: a refused address is the caller's error.
fn unreachable(url: &Url, e: reqwest::Error) -> Failure {
    let e = anyhow::Error::new(e.without_url());
    if let Some(not_public) = e.chain().find_map(|c| c.downcast_ref::<NotPublic>()) {
        return refused(not_public.to_string());
    }
    Failure::new(
        FailureKind::Unreachable,
        format!("{url} could not be reached: {e:#}"),
    )
}

/// Up to `max` bytes of a reply's body, and whether that was all of it.
pub(crate) async fn read_capped(
    mut reply: reqwest::Response,
    max: usize,
) -> reqwest::Result<(Vec<u8>, bool)> {
    let mut body = Vec::new();
    while let Some(chunk) = reply.chunk().await? {
        let room = max - body.len();
        if chunk.len() > room {
            body.extend_from_slice(&chunk[..room]);
            return Ok((body, false));
        }
        body.extend_from_slice(&chunk);
    }
    Ok((body, true))
}

async fn read_page(url: &Url, reply: reqwest::Response) -> Result<Page, Failure> {
    let header = |name| {
        reply
            .headers()
            .get(name)
            .and_then(|v: &reqwest::header::HeaderValue| v.to_str().ok())
            .unwrap_or_default()
            .to_ascii_lowercase()
    };
    let content_type = header(CONTENT_TYPE);
    let essence = content_type.split(';').next().unwrap_or_default().trim();
    let is_html = matches!(essence, "text/html" | "application/xhtml+xml" | "");
    let is_text = is_html
        || essence.starts_with("text/")
        || ["json", "xml", "javascript", "yaml"]
            .iter()
            .any(|kind| essence.ends_with(kind));
    if !is_text {
        return Err(refused(format!("{url} is {essence}, not text")));
    }
    // None was asked for, and unpacking one could take any amount of memory.
    if !matches!(header(CONTENT_ENCODING).as_str(), "" | "identity") {
        return Err(refused(format!("{url} was sent compressed")));
    }
    let (body, _) = read_capped(reply, MAX_PAGE_BYTES)
        .await
        .map_err(|e| unreachable(url, e))?;
    let text = decode(&content_type, body).await;
    Ok(if is_html {
        let page = html::read(&text, url);
        Page {
            content: cut_page(&page.content),
            ..page
        }
    } else {
        Page {
            content: cut_page(&text),
            ..Page::default()
        }
    })
}

/// `body` in the charset its header or, failing that, its `<meta>` names.
async fn decode(content_type: &str, body: Vec<u8>) -> String {
    let mut content_type = content_type.to_string();
    if !content_type.contains("charset=") {
        let head = String::from_utf8_lossy(&body[..body.len().min(1024)]).to_ascii_lowercase();
        if let Some((_, rest)) = head.split_once("charset=") {
            let name: String = rest
                .trim_start_matches(['"', '\''])
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || "-_".contains(*c))
                .collect();
            content_type = format!("text/html; charset={name}");
        }
    }
    let mut whole = axum::http::Response::new(body);
    if let Ok(value) = content_type.parse() {
        whole.headers_mut().insert(CONTENT_TYPE, value);
    }
    reqwest::Response::from(whole)
        .text()
        .await
        .unwrap_or_default()
}
