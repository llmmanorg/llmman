//! Moving models between machines that run llmman, over ssh: `llmman push
//! user@host:model`, `llmman pull user@host:model`, `llmman list user@host:`.
//! See docs/ssh.md. The chunk negotiation is the hub's (`crate::hub::chunker`,
//! `crate::hub::recipe`, `crate::hub::store`); only the framing differs.

pub mod client;
pub mod engine;
pub mod graph;
pub mod launch;
pub mod policy;
pub mod proto;
pub mod reap;
pub mod remote;
pub mod server;

pub use remote::Remote;

#[cfg(test)]
mod tests;
