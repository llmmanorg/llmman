//! Where the cloud providers' OpenAI-compatible endpoints live and which
//! values may go into their URLs: pure functions of a region, project or
//! location. `crate::aws` and `crate::gcp` re-export them.

pub mod aws {
    /// The catalog id of Bedrock's OpenAI-compatible provider.
    pub const PROVIDER_ID: &str = "amazon-bedrock";

    /// The region when nothing names one: opencode `bedrock-auth.ts`
    /// `resolveRegion`.
    pub const DEFAULT_REGION: &str = "us-east-1";

    /// Whether `region` is shaped like an AWS region name, which lands in a
    /// host name.
    pub fn region_ok(region: &str) -> Result<(), String> {
        if !region.is_empty()
            && region.len() <= 32
            && region
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
            && !region.starts_with('-')
        {
            Ok(())
        } else {
            Err(format!("region: {region:?} is not an AWS region name"))
        }
    }

    /// The DNS suffix of `region`'s partition: `amazonaws.com.cn` in China,
    /// the isolated partitions' own suffixes, and `amazonaws.com` otherwise,
    /// GovCloud included (AWS's partition metadata).
    pub fn dns_suffix(region: &str) -> &'static str {
        const PARTITIONS: &[(&str, &str)] = &[
            ("cn-", "amazonaws.com.cn"),
            ("us-gov-", "amazonaws.com"),
            ("us-isob-", "sc2s.sgov.gov"),
            ("us-isof-", "csp.hci.ic.gov"),
            ("us-iso-", "c2s.ic.gov"),
            ("eu-isoe-", "cloud.adc-e.uk"),
        ];
        PARTITIONS
            .iter()
            .find(|(prefix, _)| region.starts_with(prefix))
            .map_or("amazonaws.com", |(_, suffix)| suffix)
    }

    /// The SigV4 signing name of `bedrock-runtime` and its control plane.
    pub const SIGNING_NAME: &str = "bedrock";

    /// The origin of `region`'s `bedrock-runtime` endpoint, with the DNS
    /// suffix of the region's partition: the host a path such as
    /// `/model/<id>/invoke`, `/v1/messages` or `/v1/responses` is under.
    pub fn runtime_origin(region: &str) -> String {
        format!("https://bedrock-runtime.{region}.{}", dns_suffix(region))
    }

    /// The `anthropic-beta` values Bedrock's Messages API accepts. It answers
    /// 400 to one outside this set, where Anthropic's own API ignores it.
    pub const ANTHROPIC_BETAS: [&str; 10] = [
        "computer-use-2025-01-24",
        "token-efficient-tools-2025-02-19",
        "interleaved-thinking-2025-05-14",
        "output-128k-2025-02-19",
        "dev-full-thinking-2025-05-14",
        "context-1m-2025-08-07",
        "context-management-2025-06-27",
        "effort-2025-11-24",
        "tool-search-tool-2025-10-19",
        "tool-examples-2025-10-29",
    ];

    /// A client's `anthropic-beta` list reduced to what Bedrock accepts
    /// ([`ANTHROPIC_BETAS`]); `None` when nothing survives.
    pub fn anthropic_betas(value: &str) -> Option<String> {
        let kept: Vec<&str> = value
            .split(',')
            .map(str::trim)
            .filter(|beta| ANTHROPIC_BETAS.contains(beta))
            .collect();
        (!kept.is_empty()).then(|| kept.join(", "))
    }

    /// `bedrock-runtime`'s OpenAI-compatible Chat Completions base:
    /// `https://bedrock-runtime.{region}.amazonaws.com/openai/v1`, AWS's
    /// "Responses API" guide for Bedrock lists it as the recommended
    /// endpoint.
    pub fn runtime_base(region: &str) -> String {
        format!("{}/openai/v1", runtime_origin(region))
    }

    /// `bedrock-mantle`'s: `https://bedrock-mantle.{region}.api.aws/v1`
    /// (opencode `providers/amazon-bedrock-mantle.ts`).
    pub fn mantle_base(region: &str) -> String {
        format!("https://bedrock-mantle.{region}.api.aws/v1")
    }

    /// The region a Bedrock endpoint's host names, which is the region its
    /// requests must be signed for.
    pub fn region_of_host(url: &str) -> Option<String> {
        let host = url::Url::parse(url).ok()?.host_str()?.to_ascii_lowercase();
        let rest = host
            .strip_prefix("bedrock-runtime-fips.")
            .or_else(|| host.strip_prefix("bedrock-runtime."))
            .or_else(|| host.strip_prefix("bedrock-mantle."))?;
        let region = rest.split('.').next()?;
        region_ok(region).ok().map(|_| region.to_string())
    }
}

pub mod gcp {
    /// The catalog id of Vertex AI's OpenAI-compatible provider.
    pub const PROVIDER_ID: &str = "google-vertex";

    /// A project id or number: letters, digits, `-`, `_`, `.`, `:` (domain-scoped
    /// ids). It lands in a URL path, so nothing else.
    pub(crate) fn project_ok(project: &str) -> Result<(), String> {
        if !project.is_empty()
            && project.len() <= 128
            && project
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.:".contains(&b))
        {
            Ok(())
        } else {
            Err(format!(
                "project: {project:?} is not a Google Cloud project id"
            ))
        }
    }

    /// `global`, `us`, `eu` or a region: a host label and a path segment.
    pub(crate) fn location_ok(location: &str) -> Result<(), String> {
        if !location.is_empty()
            && location.len() <= 40
            && location
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
            && !location.starts_with('-')
        {
            Ok(())
        } else {
            Err(format!(
                "location: {location:?} is not a Vertex AI location"
            ))
        }
    }

    /// The host of `location`'s Vertex endpoint: `aiplatform.googleapis.com`
    /// for `global`, `aiplatform.<us|eu>.rep.googleapis.com` for the
    /// multi-regions, `<region>-aiplatform.googleapis.com` otherwise (Google's
    /// Vertex AI locations page; opencode `google-vertex-shared.ts` `host`).
    pub fn host(location: &str) -> String {
        match location {
            "global" => "aiplatform.googleapis.com".to_string(),
            "eu" | "us" => format!("aiplatform.{location}.rep.googleapis.com"),
            other => format!("{other}-aiplatform.googleapis.com"),
        }
    }

    /// Vertex AI's OpenAI-compatible Chat Completions base:
    /// `https://<host>/v1/projects/<p>/locations/<l>/endpoints/openapi`
    /// (Google's "Using OpenAI libraries" guide; opencode
    /// `google-vertex-chat.ts`).
    pub fn openapi_base(project: &str, location: &str) -> String {
        format!(
            "https://{}/v1/projects/{project}/locations/{location}/endpoints/openapi",
            host(location)
        )
    }

    /// The model id Vertex's OpenAI-compatible endpoint wants: `google/<id>` for
    /// Google's own models, where models.dev lists the bare name.
    pub fn wire_model(model: &str) -> String {
        if model.starts_with("gemini") && !model.contains('/') {
            format!("google/{model}")
        } else {
            model.to_string()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bedrock_runtime_hosts_follow_the_regions_partition() {
        assert_eq!(
            aws::runtime_origin("eu-west-1"),
            "https://bedrock-runtime.eu-west-1.amazonaws.com"
        );
        assert_eq!(
            aws::runtime_origin("cn-north-1"),
            "https://bedrock-runtime.cn-north-1.amazonaws.com.cn"
        );
        assert_eq!(
            aws::runtime_base("us-east-1"),
            "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1"
        );
        assert_eq!(aws::SIGNING_NAME, "bedrock");
    }

    #[test]
    fn betas_are_reduced_to_what_bedrock_accepts() {
        assert_eq!(
            aws::anthropic_betas("context-1m-2025-08-07, files-api-2025-04-14,effort-2025-11-24")
                .as_deref(),
            Some("context-1m-2025-08-07, effort-2025-11-24")
        );
        assert_eq!(aws::anthropic_betas("files-api-2025-04-14"), None);
        assert_eq!(aws::anthropic_betas(""), None);
    }
}
