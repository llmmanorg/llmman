use clap::Args;

use crate::sources::ngc;
use crate::{ffi, hf, logins};

#[derive(Args, Debug)]
pub struct LogoutArgs {
    /// Server to log out of: an OCI registry host, a HuggingFace host (hf.co,
    /// huggingface.co) or ngc.nvidia.com. Defaults to docker.io when omitted.
    #[arg(value_name = "SERVER")]
    pub server: Option<String>,

    /// Remove the stored login for a hosted provider (see `llmman login
    /// --provider`) instead of logging out of a registry.
    #[arg(long, value_name = "ID", conflicts_with = "server")]
    pub provider: Option<String>,

    /// Remove the stored key of a web search service (see `llmman login
    /// --search`) instead of logging out of a registry.
    #[arg(long, value_name = "ID", conflicts_with_all = ["server", "provider"])]
    pub search: Option<String>,
}

pub fn run(args: &LogoutArgs) -> anyhow::Result<()> {
    if let Some(provider) = &args.provider {
        return logins::logout(provider);
    }
    if let Some(service) = &args.search {
        let service = crate::websearch::Service::parse(service).map_err(anyhow::Error::msg)?;
        return crate::websearch::logout(service);
    }
    let server = args
        .server
        .clone()
        .unwrap_or_else(|| "docker.io".to_string());

    if hf::is_hf_host(&server) {
        hf::logout()?;
        println!("Logged out of {server}");
        return Ok(());
    }

    if ngc::is_login_host(&server) {
        match ngc::logout()? {
            true => println!("Logged out of {server}"),
            false => println!("Not logged in to {server}"),
        }
        return Ok(());
    }

    ffi::logout(&server)?;
    println!("Logged out of {server}");
    Ok(())
}
