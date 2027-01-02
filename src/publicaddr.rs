//! Whether an IP address is on the public internet, so that a server may
//! connect to it for a caller it does not trust: the guard against
//! server-side request forgery.
//!
//! # Which function
//!
//! - [`is_public`] judges the address as it is. Use it by default, and for an
//!   address that is stored or handed to another program.
//! - [`is_public_translated`] also accepts a public IPv4 address written as
//!   IPv6, IPv4-mapped (`::ffff:a.b.c.d`) or behind NAT64
//!   (`64:ff9b::a.b.c.d`). Use it for a program that itself connects to what a
//!   resolver returned and has to work on an IPv6-only network, where DNS64
//!   answers with such addresses.
//!
//! # Limits
//!
//! Both judge an address, not a name, and only the address they are given.
//! The caller must check the address it really connects to:
//!
//! - Resolve a name once, check every address found, and connect to one of
//!   those. A client that resolves the name again can be given another address
//!   (DNS rebinding).
//! - Check again on every redirect.
//! - Use no proxy, which would resolve the name itself.
//!
//! An address in public space is public here even if only your network reaches
//! it: an internal service on a public address, or a NAT64 prefix of the
//! network's own. Refuse those yourself.
//!
//! # Example
//!
//! ```
//! use std::net::SocketAddr;
//!
//! use llmman::publicaddr::is_public;
//!
//! /// What a name resolved to, if all of it may be connected to.
//! fn checked(found: Vec<SocketAddr>) -> Option<Vec<SocketAddr>> {
//!     let public = found.iter().all(|addr| is_public(addr.ip()));
//!     (public && !found.is_empty()).then_some(found)
//! }
//!
//! let public: SocketAddr = "8.8.8.8:443".parse().unwrap();
//! let metadata: SocketAddr = "169.254.169.254:80".parse().unwrap();
//! assert_eq!(checked(vec![public]), Some(vec![public]));
//! assert_eq!(checked(vec![public, metadata]), None);
//! ```

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

/// The addresses whose first `len` bits are those of `first`.
struct Block {
    first: IpAddr,
    len: u32,
}

const fn v4(a: u8, b: u8, c: u8, d: u8, len: u32) -> Block {
    let first = IpAddr::V4(Ipv4Addr::new(a, b, c, d));
    Block { first, len }
}

/// The block `a:b:c::/len`.
const fn v6(a: u16, b: u16, c: u16, len: u32) -> Block {
    let first = IpAddr::V6(Ipv6Addr::new(a, b, c, 0, 0, 0, 0, 0));
    Block { first, len }
}

impl Block {
    fn contains(&self, ip: IpAddr) -> bool {
        let shared = match (self.first, ip) {
            (IpAddr::V4(a), IpAddr::V4(b)) => (u32::from(a) ^ u32::from(b)).leading_zeros(),
            (IpAddr::V6(a), IpAddr::V6(b)) => (u128::from(a) ^ u128::from(b)).leading_zeros(),
            _ => return false,
        };
        shared >= self.len
    }
}

/// All of IPv6 that is handed out as public unicast. Everything outside it,
/// such as loopback, mapped, NAT64, unique local, link-local and multicast
/// addresses, is refused without a row below.
const GLOBAL_UNICAST_V6: Block = v6(0x2000, 0, 0, 3);

/// What is refused: the IANA special-purpose registries, also where they call
/// a block or a part of it globally reachable, multicast, and cloud platform
/// addresses in public space.
#[rustfmt::skip]
const REFUSED: &[Block] = &[
    v4(0, 0, 0, 0, 8),              // this network
    v4(10, 0, 0, 0, 8),             // private
    v4(100, 64, 0, 0, 10),          // shared (carrier NAT, Alibaba Cloud metadata)
    v4(127, 0, 0, 0, 8),            // loopback
    v4(168, 63, 129, 16, 32),       // Azure's platform address, on every VM
    v4(169, 254, 0, 0, 16),         // link-local (cloud metadata)
    v4(172, 16, 0, 0, 12),          // private
    v4(192, 0, 0, 0, 24),           // protocol assignments (Oracle Cloud metadata)
    v4(192, 0, 2, 0, 24),           // documentation
    v4(192, 31, 196, 0, 24),        // AS112 (DNS sink, often a local node)
    v4(192, 52, 193, 0, 24),        // AMT multicast relays
    v4(192, 88, 99, 0, 24),         // 6to4 relays, deprecated
    v4(192, 168, 0, 0, 16),         // private
    v4(192, 175, 48, 0, 24),        // AS112, direct delegation
    v4(198, 18, 0, 0, 15),          // benchmarking
    v4(198, 51, 100, 0, 24),        // documentation
    v4(203, 0, 113, 0, 24),         // documentation
    v4(224, 0, 0, 0, 3),            // multicast, reserved, broadcast
    v6(0x2001, 0, 0, 23),           // protocol assignments (Teredo, ORCHID, AMT, AS112)
    v6(0x2001, 0xdb8, 0, 32),       // documentation
    v6(0x2002, 0, 0, 16),           // 6to4, which tunnels to an IPv4 address
    v6(0x2620, 0x4f, 0x8000, 48),   // AS112, direct delegation
    v6(0x3fff, 0, 0, 20),           // documentation
];

/// Whether `ip`, as it is, is a public unicast address.
///
/// An IPv6 address that stands for an IPv4 one (IPv4-mapped, IPv4-compatible,
/// NAT64, 6to4, Teredo) is not, whatever the IPv4 address; see
/// [`is_public_translated`]. The [module documentation](self) says what the
/// caller must do for the answer to hold.
#[must_use]
pub fn is_public(ip: IpAddr) -> bool {
    (ip.is_ipv4() || GLOBAL_UNICAST_V6.contains(ip))
        && !REFUSED.iter().any(|block| block.contains(ip))
}

/// [`is_public`] of the address reached through `ip`: the embedded IPv4
/// address of an IPv4-mapped (`::ffff:0:0/96`) or NAT64 (`64:ff9b::/96`)
/// address, else `ip` itself.
///
/// For a program that connects to what a resolver returned and has to work on
/// NAT64/DNS64 networks. The other embeddings stay refused, the local-use
/// NAT64 block `64:ff9b:1::/48` among them.
///
/// ```
/// use llmman::publicaddr::{is_public, is_public_translated};
///
/// let public = "64:ff9b::8.8.8.8".parse().unwrap();
/// assert!(is_public_translated(public) && !is_public(public));
/// assert!(!is_public_translated("64:ff9b::10.0.0.1".parse().unwrap()));
/// ```
#[must_use]
pub fn is_public_translated(ip: IpAddr) -> bool {
    is_public(match ip {
        IpAddr::V6(v6) => match v6.segments() {
            [0, 0, 0, 0, 0, 0xffff, ..] | [0x64, 0xff9b, 0, 0, 0, 0, ..] => {
                let [.., a, b, c, d] = v6.octets();
                Ipv4Addr::new(a, b, c, d).into()
            }
            _ => ip,
        },
        IpAddr::V4(_) => ip,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap_or_else(|e| panic!("{s}: {e}"))
    }

    /// First and last address of every refused block, and the public
    /// addresses just outside it ("" where there is none).
    const EDGES: &[[&str; 4]] = &[
        ["", "0.0.0.0", "0.255.255.255", "1.0.0.0"],
        ["9.255.255.255", "10.0.0.0", "10.255.255.255", "11.0.0.0"],
        [
            "100.63.255.255",
            "100.64.0.0",
            "100.127.255.255",
            "100.128.0.0",
        ],
        [
            "126.255.255.255",
            "127.0.0.0",
            "127.255.255.255",
            "128.0.0.0",
        ],
        [
            "168.63.129.15",
            "168.63.129.16",
            "168.63.129.16",
            "168.63.129.17",
        ],
        [
            "169.253.255.255",
            "169.254.0.0",
            "169.254.255.255",
            "169.255.0.0",
        ],
        [
            "172.15.255.255",
            "172.16.0.0",
            "172.31.255.255",
            "172.32.0.0",
        ],
        ["191.255.255.255", "192.0.0.0", "192.0.0.255", "192.0.1.0"],
        ["192.0.1.255", "192.0.2.0", "192.0.2.255", "192.0.3.0"],
        [
            "192.31.195.255",
            "192.31.196.0",
            "192.31.196.255",
            "192.31.197.0",
        ],
        [
            "192.52.192.255",
            "192.52.193.0",
            "192.52.193.255",
            "192.52.194.0",
        ],
        [
            "192.88.98.255",
            "192.88.99.0",
            "192.88.99.255",
            "192.88.100.0",
        ],
        [
            "192.167.255.255",
            "192.168.0.0",
            "192.168.255.255",
            "192.169.0.0",
        ],
        [
            "192.175.47.255",
            "192.175.48.0",
            "192.175.48.255",
            "192.175.49.0",
        ],
        [
            "198.17.255.255",
            "198.18.0.0",
            "198.19.255.255",
            "198.20.0.0",
        ],
        [
            "198.51.99.255",
            "198.51.100.0",
            "198.51.100.255",
            "198.51.101.0",
        ],
        [
            "203.0.112.255",
            "203.0.113.0",
            "203.0.113.255",
            "203.0.114.0",
        ],
        ["223.255.255.255", "224.0.0.0", "255.255.255.255", ""],
        [
            "2000:ffff:ffff:ffff:ffff:ffff:ffff:ffff",
            "2001::",
            "2001:1ff:ffff:ffff:ffff:ffff:ffff:ffff",
            "2001:200::",
        ],
        [
            "2001:db7:ffff:ffff:ffff:ffff:ffff:ffff",
            "2001:db8::",
            "2001:db8:ffff:ffff:ffff:ffff:ffff:ffff",
            "2001:db9::",
        ],
        [
            "2001:ffff:ffff:ffff:ffff:ffff:ffff:ffff",
            "2002::",
            "2002:ffff:ffff:ffff:ffff:ffff:ffff:ffff",
            "2003::",
        ],
        [
            "2620:4f:7fff:ffff:ffff:ffff:ffff:ffff",
            "2620:4f:8000::",
            "2620:4f:8000:ffff:ffff:ffff:ffff:ffff",
            "2620:4f:8001::",
        ],
        [
            "3ffe:ffff:ffff:ffff:ffff:ffff:ffff:ffff",
            "3fff::",
            "3fff:fff:ffff:ffff:ffff:ffff:ffff:ffff",
            "3fff:1000::",
        ],
    ];

    #[test]
    fn a_block_is_refused_to_its_edges_and_no_further() {
        for [before, first, last, after] in EDGES {
            for refused in [first, last] {
                assert!(!is_public(ip(refused)), "{refused}");
                assert!(!is_public_translated(ip(refused)), "{refused}");
            }
            for public in [before, after].into_iter().filter(|s| !s.is_empty()) {
                assert!(is_public(ip(public)), "{public}");
                assert!(is_public_translated(ip(public)), "{public}");
            }
        }
    }

    /// The table and the boundaries written by hand name the same blocks.
    #[test]
    fn every_block_of_the_table_has_its_edges_tested() {
        let table: Vec<(IpAddr, IpAddr)> = REFUSED
            .iter()
            .map(|block| {
                let last = match block.first {
                    IpAddr::V4(a) => IpAddr::from(Ipv4Addr::from(
                        u32::from(a) | (u32::MAX >> (block.len - 1) >> 1),
                    )),
                    IpAddr::V6(a) => IpAddr::from(Ipv6Addr::from(
                        u128::from(a) | (u128::MAX >> (block.len - 1) >> 1),
                    )),
                };
                (block.first, last)
            })
            .collect();
        let edges: Vec<(IpAddr, IpAddr)> = EDGES
            .iter()
            .map(|[_, first, last, _]| (ip(first), ip(last)))
            .collect();
        assert_eq!(table, edges);
    }

    #[test]
    fn only_global_unicast_ipv6_is_public() {
        for public in ["2000::", "3fff:ffff:ffff:ffff:ffff:ffff:ffff:ffff"] {
            assert!(is_public(ip(public)), "{public}");
        }
        for refused in [
            "::",
            "::1",
            "100::1",
            "100:0:0:1::1",
            "1fff:ffff:ffff:ffff:ffff:ffff:ffff:ffff",
            "4000::",
            "5f00::1",
            "fc00::",
            "fd00:ec2::254",
            "fd20:ce::254",
            "fe80::1",
            "fec0::1",
            "ff02::1",
            "ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff",
        ] {
            assert!(!is_public(ip(refused)), "{refused}");
            assert!(!is_public_translated(ip(refused)), "{refused}");
        }
    }

    #[test]
    fn ordinary_public_addresses_are_public() {
        for public in [
            "8.8.8.8",
            "1.1.1.1",
            "2606:4700:4700::1111",
            "2a00:1450:4001:81b::200e",
        ] {
            assert!(is_public(ip(public)), "{public}");
            assert!(is_public_translated(ip(public)), "{public}");
        }
    }

    /// An exception IANA lists as reachable inside a refused block.
    #[test]
    fn a_reachable_exception_is_refused_too() {
        for refused in [
            "192.0.0.9",
            "192.0.0.10",
            "2001:1::1",
            "2001:4:112::1",
            "2001:20::1",
        ] {
            assert!(!is_public(ip(refused)), "{refused}");
        }
    }

    #[test]
    fn an_embedded_ipv4_address_counts_only_when_translated() {
        let v4s = EDGES.iter().flatten().filter(|s| s.contains('.'));
        for v4 in v4s.chain(&["8.8.8.8", "1.1.1.1", "169.254.169.254"]) {
            for prefix in ["::ffff:", "64:ff9b::"] {
                let embedded = ip(&format!("{prefix}{v4}"));
                assert!(!is_public(embedded), "{embedded}");
                assert_eq!(
                    is_public_translated(embedded),
                    is_public(ip(v4)),
                    "{embedded}"
                );
            }
        }
    }

    /// Of a public IPv4 address, 8.8.8.8, in each.
    #[test]
    fn any_other_embedding_is_refused_by_both() {
        for refused in [
            "::8.8.8.8",
            "::fffe:8.8.8.8",
            "::ffff:0:8.8.8.8",
            "64:ff9b:0:0:0:1:808:808",
            "64:ff9b:1::8.8.8.8",
            "64:ff9b:1:808:8:800::",
            "2002:808:808::1",
            "2001:0:808:808::1",
        ] {
            assert!(!is_public(ip(refused)), "{refused}");
            assert!(!is_public_translated(ip(refused)), "{refused}");
        }
    }
}
