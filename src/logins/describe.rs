//! What each login method needs from the user, for clients that are not the terminal:
//! its shape and the inputs it reads.

use serde::Serialize;

/// How a method is carried out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// Paste a key or token; done within the request.
    Secret,
    /// A code and a link are shown, the daemon polls until it is approved.
    Device,
    /// Sign in at a URL; the browser returns to a loopback listener of the daemon.
    Browser,
    /// Reads files, commands or services of the daemon's own machine.
    Local,
}

/// One input of a method, by where the request carries it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Input {
    /// `token`, `file`, `command` or `param`.
    pub field: &'static str,
    /// The `params` key for a `param`; the field's own name otherwise.
    pub name: &'static str,
    pub label: &'static str,
    pub required: bool,
}

/// What [`spec`] says about one method.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Spec {
    pub kind: Kind,
    pub inputs: Vec<Input>,
}

const fn input(field: &'static str, label: &'static str, required: bool) -> Input {
    Input {
        field,
        name: field,
        label,
        required,
    }
}

const fn param(name: &'static str, label: &'static str, required: bool) -> Input {
    Input {
        field: "param",
        name,
        label,
        required,
    }
}

fn make(kind: Kind, inputs: &[Input]) -> Option<Spec> {
    Some(Spec {
        kind,
        inputs: inputs.to_vec(),
    })
}

/// The shape of `method` for `provider`, or `None` if there is no such method.
pub fn spec(provider: &str, method: &str) -> Option<Spec> {
    use Kind::{Browser, Device, Local, Secret};
    match method {
        "key" => make(Secret, &[input("token", "API key", true)]),
        "setup-token" => make(Secret, &[input("token", "Setup token", true)]),
        "apikey" => make(Secret, &[input("token", "IBM Cloud API key", true)]),
        "service-key" => make(
            Secret,
            &[
                input("token", "Service key (JSON)", false),
                input("file", "or the path of a service key file", false),
            ],
        ),
        "client-credentials" => make(
            Secret,
            &[
                input("token", "Client secret", true),
                param("token_url", "Token URL", true),
                param("client_id", "Client id", true),
                param("scope", "Scope", false),
                param("audience", "Audience", false),
            ],
        ),
        "oauth-m2m" => make(
            Secret,
            &[
                input("token", "Client secret", true),
                param("client_id", "Service principal client id", true),
                param("host", "Workspace host", false),
            ],
        ),
        "entra" => make(
            Secret,
            &[
                input("token", "Client secret", true),
                param("tenant_id", "Tenant id or domain", true),
                param("client_id", "Application (client) id", true),
                param("scope", "Scope", false),
            ],
        ),
        "command" => make(
            Local,
            &[input("command", "Command that prints the key", true)],
        ),
        "token-file" => make(Local, &[input("file", "Path of the key file", true)]),
        "import-claude" | "import-codex" => make(
            Local,
            &[input(
                "file",
                "Login file, if not in its usual place",
                false,
            )],
        ),
        "aws-chain" => make(Local, &[param("region", "Region", false)]),
        "aws-profile" => make(
            Local,
            &[
                param("profile", "AWS profile name", true),
                param("region", "Region", false),
            ],
        ),
        "adc" => make(
            Local,
            &[
                param("project", "Project", false),
                param("location", "Location", false),
            ],
        ),
        "service-account" => make(
            Local,
            &[
                input("file", "Path of the service account key", true),
                param("project", "Project", false),
                param("location", "Location", false),
            ],
        ),
        "managed-identity" => make(
            Local,
            &[param(
                "client_id",
                "Client id of a user-assigned identity",
                false,
            )],
        ),
        "federated" => make(
            Local,
            &[
                input("file", "Path of the federated token file", true),
                param("tenant_id", "Tenant id or domain", true),
                param("client_id", "Application (client) id", true),
            ],
        ),
        "cli" => make(Local, &[]),
        "jwt-bearer" => make(
            Local,
            &[
                input("file", "Path of the private key (PEM)", true),
                param("token_url", "Token URL", true),
                param("issuer", "Issuer", true),
                param("subject", "Subject", false),
                param("audience", "Audience", false),
                param("scope", "Scope", false),
            ],
        ),
        "device" => make(Device, &[]),
        "pkce" if provider == "gitlab" => make(
            Browser,
            &[param(
                "instance_url",
                "GitLab address, for a self-managed instance",
                false,
            )],
        ),
        "oauth" if provider == "snowflake-cortex" => make(
            Browser,
            &[
                param("account", "Snowflake account (myorg-myaccount)", false),
                param("role", "Role", false),
            ],
        ),
        "oauth" if provider == "chutes" => make(
            Browser,
            &[param(
                "client_id",
                "Chutes OAuth client id (cid_...)",
                false,
            )],
        ),
        "oauth" | "browser" => make(Browser, &[]),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logins::{methods, ADVANCED, PROFILES};

    #[test]
    fn every_method_of_every_provider_has_a_shape() {
        let mut providers: Vec<&str> = PROFILES.iter().map(|p| p.provider).collect();
        providers.push("openai");
        for provider in providers {
            for m in methods(provider).into_iter().chain(ADVANCED.iter()) {
                assert!(spec(provider, m.name).is_some(), "{provider} {}", m.name);
            }
        }
    }

    #[test]
    fn the_four_shapes_are_assigned_as_documented() {
        let kind = |p, m| spec(p, m).unwrap().kind;
        assert_eq!(kind("openai", "key"), Kind::Secret);
        assert_eq!(kind("anthropic", "setup-token"), Kind::Secret);
        assert_eq!(kind("openai-chatgpt", "device"), Kind::Device);
        assert_eq!(kind("github-copilot", "device"), Kind::Device);
        assert_eq!(kind("openrouter", "oauth"), Kind::Browser);
        assert_eq!(kind("gitlab", "pkce"), Kind::Browser);
        assert_eq!(kind("poe", "browser"), Kind::Browser);
        for local in [
            "import-claude",
            "import-codex",
            "aws-chain",
            "adc",
            "service-account",
            "managed-identity",
            "command",
            "token-file",
        ] {
            assert_eq!(kind("x", local), Kind::Local, "{local}");
        }
        assert!(spec("x", "nonsense").is_none());
    }

    #[test]
    fn a_secret_method_asks_for_its_secret() {
        for provider in ["openai", "anthropic", "databricks", "watsonx", "azure"] {
            for m in methods(provider) {
                let s = spec(provider, m.name).unwrap();
                if s.kind == Kind::Secret && m.name != "service-key" {
                    assert!(
                        s.inputs.iter().any(|i| i.field == "token" && i.required),
                        "{provider} {}",
                        m.name
                    );
                }
            }
        }
    }
}
