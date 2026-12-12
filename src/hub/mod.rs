//! llmman-hub: a self-hostable model registry that speaks the OCI
//! Distribution API and the Hugging Face Hub API over one llmman OCI store.
//! See docs/hub.md.

pub mod auth;
pub mod chunker;
pub mod client;
pub mod clone;
pub mod copy;
pub mod hf_api;
pub mod hf_store;
pub mod hf_view;
pub mod http;
pub mod hub_proto;
pub mod image;
pub mod maint;
pub mod metrics;
pub mod names;
pub mod oci_api;
pub mod recipe;
pub mod registry;
pub mod scan;
pub mod server;
pub mod sign;
pub mod ssh;
pub mod store;
pub mod xet;

pub use registry::{Hub, HubOptions};
pub use server::{serve, Limits, ServeConfig};
