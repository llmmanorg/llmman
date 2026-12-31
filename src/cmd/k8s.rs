//! `llmman k8s` - Kubernetes manifests for a model, printed and never
//! applied. The model comes from an `llmman-csi` volume in every one.
//! Routing and scaling are KServe's and llm-d's: the manifests are their
//! resources, for the versions pinned below (docs/kubernetes.md).

use clap::{Args, ValueEnum};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::shortnames;

const LLMMAN_IMAGE: &str = "docker.io/ai/llmman:server";
const LLAMA_IMAGE: &str = "docker.io/ai/llmman:server-cuda";
/// The engine image llm-d v1.1.0 pins.
const SGLANG_IMAGE: &str = "docker.io/lmsysorg/sglang:v0.5.23";
const EPP_IMAGE: &str = "ghcr.io/llm-d/llm-d-router-endpoint-picker:v1.1.0";
/// The Gateway llm-d's guides create.
const LLM_D_GATEWAY: &str = "llm-d-inference-gateway";
const KEYS_SECRET: &str = "llmman-api-keys";
const NAME_LABEL: &str = "app.kubernetes.io/name";
const PORT: u16 = 17434;
/// Leaves room for `-epp` in a 63-character Service name.
const MAX_NAME: usize = 50;

/// Multi-arch, for a CUDA 13 node.
fn vllm_image() -> String {
    format!(
        "docker.io/vllm/vllm-openai:{}",
        crate::container::default_vllm_release()
    )
}

/// The llm-d router chart's default plugins: scores each pod by the queue and
/// KV-cache use its engine reports, and by the prompts it has seen.
const EPP_CONFIG: &str = "\
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: queue-scorer
- type: kv-cache-utilization-scorer
- type: prefix-cache-scorer
- type: metrics-data-source
  parameters:
    scheme: http
    path: /metrics
- type: core-metrics-extractor
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: queue-scorer
    weight: 2
  - pluginRef: kv-cache-utilization-scorer
    weight: 2
  - pluginRef: prefix-cache-scorer
    weight: 3
";

#[derive(Args, Debug)]
pub struct K8sArgs {
    /// Model to serve, any reference `llmman pull` takes but a local path
    #[arg(value_name = "MODEL")]
    pub model: String,

    /// What to print manifests for
    #[arg(long, value_enum, default_value = "deployment")]
    pub target: Target,

    /// Engine to run: llama-server for a GGUF model (deployment only), vllm
    /// or sglang for a safetensors one (kserve: vllm only)
    #[arg(long, value_enum, default_value = "vllm")]
    pub engine: Engine,

    /// Model server pods
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=i32::MAX as i64))]
    pub replicas: u32,

    /// GPUs per pod
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=1024))]
    pub gpus: u32,

    /// Namespace to put in the manifests (default: none, for `kubectl -n`)
    #[arg(short, long, value_parser = parse_namespace)]
    pub namespace: Option<String>,

    /// Name of the resources (default: from the model's)
    #[arg(long, value_parser = parse_name)]
    pub name: Option<String>,

    /// Engine image (default: a pinned release; kserve: KServe's own)
    #[arg(long, value_parser = parse_image)]
    pub image: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Target {
    /// `llmman serve` in a Deployment, behind a Service
    Deployment,
    /// A KServe LLMInferenceService
    Kserve,
    /// llm-d's router (InferencePool, endpoint picker, HTTPRoute) over
    /// `llmman serve` pods
    #[value(name = "llm-d")]
    LlmD,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Engine {
    Vllm,
    Sglang,
    LlamaServer,
}

pub fn run(args: &K8sArgs) -> anyhow::Result<()> {
    print!("{}", render(args)?);
    Ok(())
}

/// A lowercase DNS label that starts with a letter, as a Service name must.
fn is_dns_label(s: &str) -> bool {
    s.starts_with(|c: char| c.is_ascii_lowercase())
        && !s.ends_with('-')
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn parse_name(s: &str) -> Result<String, String> {
    if is_dns_label(s) && s.len() <= MAX_NAME {
        return Ok(s.to_string());
    }
    Err(format!(
        "must be at most {MAX_NAME} lowercase letters, digits and dashes, starting with a letter \
         and not ending with a dash"
    ))
}

fn parse_namespace(s: &str) -> Result<String, String> {
    // Unlike a Service's, a namespace's name can start with a digit.
    if is_dns_label(&format!("n{s}")) && !s.is_empty() && !s.starts_with('-') && s.len() <= 63 {
        return Ok(s.to_string());
    }
    Err("must be a DNS label".into())
}

fn parse_image(s: &str) -> Result<String, String> {
    if s.is_empty() || s.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err("must be an image reference".into());
    }
    Ok(s.to_string())
}

/// A resource name for `reference`: its last component and tag as a DNS
/// label. One that is too long ends in a hash, so it still tells two apart.
fn resource_name(reference: &str) -> String {
    let last = reference
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or_default();
    let (base, revision) = last.split_once('@').unwrap_or((last, ""));
    let base = base.strip_suffix(":latest").unwrap_or(base);
    let revision: String = revision
        .trim_start_matches("sha256:")
        .chars()
        .take(12)
        .collect();
    let mut name = String::new();
    for c in format!("{base}-{revision}").chars() {
        if c.is_ascii_alphanumeric() {
            name.push(c.to_ascii_lowercase());
        } else if !name.is_empty() && !name.ends_with('-') {
            name.push('-');
        }
    }
    let mut name = name.trim_end_matches('-').to_string();
    if !name.starts_with(|c: char| c.is_ascii_lowercase()) {
        name = format!("model-{name}").trim_end_matches('-').to_string();
    }
    if name.len() > MAX_NAME {
        let hash = hex::encode(&Sha256::digest(reference)[..4]);
        name.truncate(MAX_NAME - hash.len() - 1);
        name = format!("{}-{hash}", name.trim_end_matches('-'));
    }
    name
}

/// The YAML documents for `args`, after a comment on what they need.
fn render(args: &K8sArgs) -> anyhow::Result<String> {
    anyhow::ensure!(
        !crate::providers::is_remote_ref(&args.model),
        "{} is served by a hosted provider: there is nothing to deploy",
        args.model
    );
    let reference = shortnames::resolve(&args.model)?;
    anyhow::ensure!(
        !reference.starts_with('/') && !crate::sources::torrent::is_metainfo_path(&reference),
        "{reference} is a path on this machine, which a cluster cannot pull: push the model to a \
         registry and name it there"
    );
    // What llmman-csi's validateReference refuses and `resolve` does not.
    anyhow::ensure!(
        reference.len() <= 1024 && !reference.contains(' '),
        "llmman-csi mounts no reference with a space in it or longer than 1024 bytes"
    );
    let name = args
        .name
        .clone()
        .unwrap_or_else(|| resource_name(&reference));
    let manifest = Manifest {
        // An `s3://` key or a torrent is no name for clients to send.
        model: if shortnames::is_registry_or_hf_ref(&reference) {
            shortnames::display_name(&reference).to_string()
        } else {
            name.clone()
        },
        reference,
        name,
        args,
    };
    let (notes, documents) = match args.target {
        Target::Deployment => manifest.deployment(),
        Target::Kserve => manifest.kserve()?,
        Target::LlmD => manifest.llm_d()?,
    };
    let mut out = String::from("# Generated by `llmman k8s`.\n");
    for line in notes.lines() {
        out.push_str(format!("# {line}").trim_end());
        out.push('\n');
    }
    for (i, document) in documents.iter().enumerate() {
        if i > 0 {
            out.push_str("---\n");
        }
        write_yaml(&mut out, document, 0);
    }
    Ok(out)
}

/// `value`, a non-empty object or array, as block YAML. Not a serializer's:
/// they follow YAML 1.2, where `off` is a string, and kubectl reads YAML 1.1,
/// where it is false.
fn write_yaml(out: &mut String, value: &Value, indent: usize) {
    let pad = " ".repeat(indent);
    match value {
        Value::Object(map) => {
            let mut entries: Vec<_> = map.iter().collect();
            // As people write them; the rest sorted.
            entries.sort_by_key(|&(key, _)| {
                let first = ["apiVersion", "kind", "metadata", "name"]
                    .iter()
                    .position(|first| first == key)
                    .unwrap_or(usize::MAX);
                (first, key)
            });
            for (key, value) in entries {
                out.push_str(&format!("{pad}{}:", yaml_string(key)));
                write_yaml_value(out, value, indent + 2);
            }
        }
        Value::Array(items) => {
            for item in items {
                // An item's first line goes on the dash's.
                let mut block = String::new();
                write_yaml_value(&mut block, item, indent + 2);
                out.push_str(&format!("{pad}- {}", block.trim_start()));
            }
        }
        scalar => write_yaml_value(out, scalar, indent),
    }
}

/// What follows a `key:` or a `-`.
fn write_yaml_value(out: &mut String, value: &Value, indent: usize) {
    match value {
        Value::Object(map) if !map.is_empty() => {
            out.push('\n');
            write_yaml(out, value, indent);
        }
        Value::Array(items) if !items.is_empty() => {
            out.push('\n');
            write_yaml(out, value, indent);
        }
        Value::String(s) if s == EPP_CONFIG => {
            out.push_str(" |\n");
            for line in s.lines() {
                out.push_str(&format!("{}{line}\n", " ".repeat(indent)));
            }
        }
        Value::String(s) => out.push_str(&format!(" {}\n", yaml_string(s))),
        other => out.push_str(&format!(" {other}\n")),
    }
}

/// `s` as it is where no YAML version reads it as anything but a string, else
/// quoted: a JSON string is a YAML one.
fn yaml_string(s: &str) -> String {
    let plain = s.starts_with(|c: char| c.is_ascii_alphabetic() || c == '/')
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"/._-".contains(&b))
        && !["y", "n", "yes", "no", "on", "off", "true", "false", "null"]
            .contains(&s.to_ascii_lowercase().as_str());
    if plain {
        s.to_string()
    } else {
        Value::from(s).to_string()
    }
}

struct Manifest<'a> {
    args: &'a K8sArgs,
    reference: String,
    /// What clients send as `model`.
    model: String,
    name: String,
}

impl Manifest<'_> {
    fn metadata(&self, name: &str) -> Value {
        let mut metadata = json!({ "name": name, "labels": { NAME_LABEL: name } });
        if let Some(namespace) = &self.args.namespace {
            metadata["namespace"] = json!(namespace);
        }
        metadata
    }

    fn model_volume(&self) -> Value {
        json!({
            "name": "model",
            "csi": {
                "driver": "model.csi.modelpack.org",
                "volumeAttributes": { "model.csi.modelpack.org/reference": self.reference },
            },
        })
    }

    /// `kubectl -n` for the commands in a note.
    fn kubectl(&self) -> String {
        match &self.args.namespace {
            Some(namespace) => format!("kubectl -n {namespace}"),
            None => "kubectl".into(),
        }
    }

    fn deployment(&self) -> (String, Vec<Value>) {
        let notes = format!(
            "llmman serve in a pod, serving an llmman-csi volume. The API is on port\n\
             {PORT}; clients ask for the model as {model}.\n\
             \n\
             llmman refuses to start without API keys. Create them first:\n\
             \n\
             \x20 {kubectl} create secret generic {KEYS_SECRET} --from-literal=keys=\"$(openssl rand -hex 24)\"\n\
             \n\
             {MODEL_NOTE}",
            model = self.model,
            kubectl = self.kubectl(),
        );
        let keys = json!([{
            "name": "LLMMAN_API_KEYS",
            "valueFrom": { "secretKeyRef": { "name": KEYS_SECRET, "key": "keys" } },
        }]);
        let service = json!({
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": self.metadata(&self.name),
            "spec": {
                "selector": { NAME_LABEL: self.name },
                "ports": [{ "name": "api", "port": PORT, "targetPort": "api" }],
            },
        });
        (notes, vec![self.model_server(keys, json!({})), service])
    }

    fn kserve(&self) -> anyhow::Result<(String, Vec<Value>)> {
        anyhow::ensure!(
            self.args.engine == Engine::Vllm,
            "KServe's template runs vLLM: drop --engine, or use --target deployment"
        );
        let notes = format!(
            "A KServe v0.21.0 LLMInferenceService. KServe's own template runs vLLM and\n\
             its own router; the model comes from an llmman-csi volume in place of\n\
             KServe's storage initializer. Clients ask for the model as\n\
             {model}.\n\
             \n\
             The model must be safetensors.",
            model = self.model,
        );
        let mut container = json!({
            "name": "main",
            "resources": { "limits": { "nvidia.com/gpu": self.args.gpus } },
            "volumeMounts": [{ "name": "model", "mountPath": "/mnt/models", "readOnly": true }],
        });
        if let Some(image) = &self.args.image {
            container["image"] = json!(image);
        }
        let mut spec = json!({
            "model": { "uri": self.uri(), "name": self.model },
            "storageInitializer": { "enabled": false },
            "replicas": self.args.replicas,
            "router": { "scheduler": {}, "route": {}, "gateway": {} },
            "template": { "containers": [container], "volumes": [self.model_volume()] },
        });
        if self.args.gpus > 1 {
            spec["parallelism"] = json!({ "tensor": self.args.gpus });
        }
        let service = json!({
            "apiVersion": "serving.kserve.io/v1alpha2",
            "kind": "LLMInferenceService",
            "metadata": self.metadata(&self.name),
            "spec": spec,
        });
        Ok((notes, vec![service]))
    }

    /// The reference as the URI KServe requires. Nothing fetches it: the
    /// volume is the model.
    fn uri(&self) -> String {
        let r = &self.reference;
        if let Some(repo) = r.strip_prefix("hf.co/") {
            format!("hf://{repo}")
        } else if r.contains("://") {
            // An object key's own `%` is no escape.
            r.replace('%', "%25")
        } else {
            format!("oci://{r}")
        }
    }

    fn llm_d(&self) -> anyhow::Result<(String, Vec<Value>)> {
        let engine = match self.args.engine {
            Engine::Vllm => "vllm",
            Engine::Sglang => "sglang",
            Engine::LlamaServer => anyhow::bail!(
                "llm-d's router reads vLLM and SGLang metrics, not llama-server's: use --engine \
                 vllm or sglang with a safetensors model, or --target deployment"
            ),
        };
        let notes = format!(
            "llm-d v1.1.0's router over `llmman serve` pods: the endpoint picker reads\n\
             each engine's queue and KV-cache use from the pod's /metrics. Clients ask for\n\
             the model as {model}, through the Gateway {LLM_D_GATEWAY}.\n\
             \n\
             The cluster needs the Gateway API v1.7.0 and Inference Extension v1.6.2 CRDs,\n\
             and that Gateway, in this namespace.\n\
             \n\
             The picker cannot send an API key, so the pods take none (LLMMAN_AUTH=off):\n\
             the NetworkPolicy admits this namespace only, the route forwards /v1 only, and\n\
             LLMMAN_VERIFY=enforce with no trusted key refuses to pull another model.\n\
             Authenticate clients at the Gateway. If its proxy runs in another namespace or\n\
             outside the cluster, add it to the NetworkPolicy.\n\
             \n\
             The route takes all of the Gateway's /v1, whatever model a request names: to\n\
             serve another model there, give each HTTPRoute its own hostnames.\n\
             \n\
             {MODEL_NOTE}",
            model = self.model,
        );
        let epp = format!("{}-epp", self.name);
        let open = json!([
            { "name": "LLMMAN_AUTH", "value": "off" },
            { "name": "LLMMAN_VERIFY", "value": "enforce" },
            { "name": "LLMMAN_VERIFY_SOURCES", "value": "deny" },
            { "name": "LLMMAN_METRICS", "value": "1" },
        ]);
        let mut documents = vec![
            self.model_server(open, json!({ "llm-d.ai/engine-type": engine })),
            json!({
                "apiVersion": "networking.k8s.io/v1",
                "kind": "NetworkPolicy",
                "metadata": self.metadata(&self.name),
                "spec": {
                    "podSelector": { "matchLabels": { NAME_LABEL: self.name } },
                    "policyTypes": ["Ingress"],
                    "ingress": [{
                        "from": [{ "podSelector": {} }],
                        "ports": [{ "port": PORT, "protocol": "TCP" }],
                    }],
                },
            }),
            json!({
                "apiVersion": "inference.networking.k8s.io/v1",
                "kind": "InferencePool",
                "metadata": self.metadata(&self.name),
                "spec": {
                    "selector": { "matchLabels": { NAME_LABEL: self.name } },
                    "targetPorts": [{ "number": PORT }],
                    "appProtocol": "http",
                    "endpointPickerRef": {
                        "name": epp,
                        "port": { "number": 9002 },
                        "failureMode": "FailOpen",
                    },
                },
            }),
            json!({
                "apiVersion": "gateway.networking.k8s.io/v1",
                "kind": "HTTPRoute",
                "metadata": self.metadata(&self.name),
                "spec": {
                    "parentRefs": [{ "name": LLM_D_GATEWAY }],
                    "rules": [{
                        "matches": [{ "path": { "type": "PathPrefix", "value": "/v1" } }],
                        "backendRefs": [{
                            "group": "inference.networking.k8s.io",
                            "kind": "InferencePool",
                            "name": self.name,
                        }],
                        "timeouts": { "request": "300s" },
                    }],
                },
            }),
        ];
        documents.extend(self.endpoint_picker(&epp));
        Ok((notes, documents))
    }

    /// llm-d's endpoint picker as its router chart (llm-d-router-gateway
    /// v1.1.0) renders it, less the ClusterRole that lets Prometheus
    /// authenticate to the picker's own metrics.
    fn endpoint_picker(&self, epp: &str) -> Vec<Value> {
        let probe = |service: &str, period: u32| json!({ "grpc": { "port": 9003, "service": service }, "periodSeconds": period });
        let mut startup = probe("liveness", 5);
        startup["failureThreshold"] = json!(60);
        vec![
            json!({
                "apiVersion": "v1",
                "kind": "ServiceAccount",
                "metadata": self.metadata(epp),
            }),
            json!({
                "apiVersion": "rbac.authorization.k8s.io/v1",
                "kind": "Role",
                "metadata": self.metadata(epp),
                "rules": [
                    {
                        "apiGroups": [""],
                        "resources": ["pods"],
                        "verbs": ["get", "watch", "list"],
                    },
                    {
                        "apiGroups": ["inference.networking.k8s.io"],
                        "resources": ["inferencepools"],
                        "verbs": ["get", "watch", "list"],
                    },
                    {
                        "apiGroups": ["llm-d.ai"],
                        "resources": ["inferenceobjectives", "inferencemodelrewrites"],
                        "verbs": ["get", "watch", "list"],
                    },
                ],
            }),
            json!({
                "apiVersion": "rbac.authorization.k8s.io/v1",
                "kind": "RoleBinding",
                "metadata": self.metadata(epp),
                // The binding's namespace, without one here.
                "subjects": [{ "kind": "ServiceAccount", "name": epp }],
                "roleRef": {
                    "apiGroup": "rbac.authorization.k8s.io",
                    "kind": "Role",
                    "name": epp,
                },
            }),
            json!({
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "metadata": self.metadata(epp),
                "data": { "plugins.yaml": EPP_CONFIG },
            }),
            json!({
                "apiVersion": "v1",
                "kind": "Service",
                "metadata": self.metadata(epp),
                "spec": {
                    "selector": { NAME_LABEL: epp },
                    "ports": [
                        { "name": "grpc-ext-proc", "port": 9002, "appProtocol": "kubernetes.io/h2c" },
                        { "name": "http-metrics", "port": 9090 },
                    ],
                },
            }),
            json!({
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": self.metadata(epp),
                "spec": {
                    // It keeps what it has routed in memory: one at a time.
                    "replicas": 1,
                    "strategy": { "type": "Recreate" },
                    "selector": { "matchLabels": { NAME_LABEL: epp } },
                    "template": {
                        "metadata": { "labels": { NAME_LABEL: epp } },
                        "spec": {
                            "serviceAccountName": epp,
                            "terminationGracePeriodSeconds": 130,
                            "containers": [{
                                "name": "epp",
                                "image": EPP_IMAGE,
                                "args": [
                                    "--pool-name", self.name,
                                    "--pool-group", "inference.networking.k8s.io",
                                    "--config-file", "/config/plugins.yaml",
                                    "--grpc-health-port", "9003",
                                    "--zap-encoder", "json",
                                    "--tracing=false",
                                ],
                                "env": [
                                    {
                                        "name": "NAMESPACE",
                                        "valueFrom": { "fieldRef": { "fieldPath": "metadata.namespace" } },
                                    },
                                    {
                                        "name": "POD_NAME",
                                        "valueFrom": { "fieldRef": { "fieldPath": "metadata.name" } },
                                    },
                                    {
                                        "name": "GOMEMLIMIT",
                                        "valueFrom": { "resourceFieldRef": { "resource": "limits.memory" } },
                                    },
                                ],
                                "ports": [
                                    { "name": "grpc", "containerPort": 9002 },
                                    { "name": "grpc-health", "containerPort": 9003 },
                                    { "name": "metrics", "containerPort": 9090 },
                                ],
                                "startupProbe": startup,
                                "livenessProbe": probe("liveness", 10),
                                "readinessProbe": probe("readiness", 2),
                                "lifecycle": { "preStop": { "sleep": { "seconds": 5 } } },
                                "resources": {
                                    "requests": { "cpu": "4", "memory": "8Gi" },
                                    "limits": { "memory": "16Gi" },
                                },
                                "volumeMounts": [{ "name": "config", "mountPath": "/config" }],
                            }],
                            "volumes": [{ "name": "config", "configMap": { "name": epp } }],
                        },
                    },
                },
            }),
        ]
    }

    /// The Deployment of `llmman serve` pods. The llama-server image is
    /// llmman's; into any other an init container copies the `llmman` binary,
    /// which starts the image's own engine (`LLMMAN_RUNTIME=path`).
    fn model_server(&self, access: Value, pod_labels: Value) -> Value {
        let vllm_image = vllm_image();
        let (default_image, engine_env, tensor_parallel) = match self.args.engine {
            Engine::Vllm => (
                vllm_image.as_str(),
                Some(("LLMMAN_SAFETENSORS_ENGINE", "vllm")),
                Some(("LLMMAN_VLLM_ARGS", "--tensor-parallel-size")),
            ),
            Engine::Sglang => (
                SGLANG_IMAGE,
                Some(("LLMMAN_SAFETENSORS_ENGINE", "sglang")),
                Some(("LLMMAN_SGLANG_ARGS", "--tp-size")),
            ),
            Engine::LlamaServer => (LLAMA_IMAGE, None, None),
        };
        let copied = self.args.engine != Engine::LlamaServer;
        let llmman = if copied {
            "/llmman/llmman"
        } else {
            "/usr/local/bin/llmman"
        };

        let mut env = vec![
            json!({ "name": "LLMMAN_RUNTIME", "value": "path" }),
            json!({ "name": "LLMMAN_HOST", "value": format!("0.0.0.0:{PORT}") }),
            json!({ "name": "LLMMAN_MODELS", "value": "/llmman/store" }),
            json!({ "name": "LLMMAN_MODEL_DIRS", "value": format!("{}=/model", self.model) }),
            json!({ "name": "LLMMAN_KEEP_ALIVE", "value": "-1" }),
        ];
        env.extend(engine_env.map(|(name, value)| json!({ "name": name, "value": value })));
        if let Some((name, flag)) = tensor_parallel.filter(|_| self.args.gpus > 1) {
            env.push(json!({ "name": name, "value": format!("{flag} {}", self.args.gpus) }));
        }
        env.extend(access.as_array().into_iter().flatten().cloned());

        let mut labels = pod_labels;
        labels[NAME_LABEL] = json!(self.name);
        let mut pod = json!({
            "containers": [{
                "name": "llmman",
                "image": self.args.image.as_deref().unwrap_or(default_image),
                "command": [llmman, "serve", self.model],
                "env": env,
                "ports": [{ "name": "api", "containerPort": PORT }],
                // Not ready until the model is loaded; restarted if it is not after
                // 25 minutes, a little over LLMMAN_LOAD_TIMEOUT.
                "startupProbe": {
                    "exec": { "command": ["sh", "-c", format!("{llmman} ps | tail -n +2 | grep -q .")] },
                    "periodSeconds": 10,
                    "timeoutSeconds": 10,
                    "failureThreshold": 150,
                },
                "readinessProbe": { "tcpSocket": { "port": "api" } },
                "resources": { "limits": { "nvidia.com/gpu": self.args.gpus } },
                "volumeMounts": [
                    { "name": "llmman", "mountPath": "/llmman" },
                    { "name": "model", "mountPath": "/model", "readOnly": true },
                    { "name": "shm", "mountPath": "/dev/shm" },
                ],
            }],
            "volumes": [
                { "name": "llmman", "emptyDir": {} },
                self.model_volume(),
                { "name": "shm", "emptyDir": { "medium": "Memory", "sizeLimit": "16Gi" } },
            ],
        });
        if copied {
            pod["initContainers"] = json!([{
                "name": "llmman-binary",
                "image": LLMMAN_IMAGE,
                "command": ["cp", "/usr/local/bin/llmman", llmman],
                "volumeMounts": [{ "name": "llmman", "mountPath": "/llmman" }],
            }]);
        }
        json!({
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": self.metadata(&self.name),
            "spec": {
                "replicas": self.args.replicas,
                // The first rollout pulls the model and the engine image.
                "progressDeadlineSeconds": 3600,
                // A replacement pod needs the GPUs of the one it replaces.
                "strategy": {
                    "type": "RollingUpdate",
                    "rollingUpdate": { "maxSurge": 0, "maxUnavailable": 1 },
                },
                "selector": { "matchLabels": { NAME_LABEL: self.name } },
                "template": { "metadata": { "labels": labels }, "spec": pod },
            },
        })
    }
}

/// The last note on every `llmman serve` manifest.
const MODEL_NOTE: &str = "\
A pod is ready once its model is loaded, which can take many minutes. vLLM and
SGLang need a safetensors model. Pin the llmman image to a release
(server-<version>).";

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: K8sArgs,
    }

    fn parse(argv: &[&str]) -> Result<K8sArgs, clap::Error> {
        Cli::try_parse_from([&["k8s"], argv].concat()).map(|cli| cli.args)
    }

    fn yaml(argv: &[&str]) -> String {
        render(&parse(argv).unwrap()).unwrap()
    }

    fn documents(argv: &[&str]) -> Vec<Value> {
        yaml(argv)
            .split("\n---\n")
            .map(|document| yaml_serde::from_str(document).unwrap())
            .collect()
    }

    fn error(argv: &[&str]) -> String {
        render(&parse(argv).unwrap()).unwrap_err().to_string()
    }

    fn find<'a>(documents: &'a [Value], kind: &str, name: &str) -> &'a Value {
        documents
            .iter()
            .find(|d| d["kind"] == kind && d["metadata"]["name"] == name)
            .unwrap_or_else(|| panic!("no {kind} {name}"))
    }

    fn env<'a>(deployment: &'a Value, name: &str) -> Option<&'a Value> {
        deployment["spec"]["template"]["spec"]["containers"][0]["env"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["name"] == name)
    }

    const TARGETS: [&str; 3] = ["deployment", "kserve", "llm-d"];

    /// The examples are this command's output. To write them again:
    /// `LLMMAN_WRITE_EXAMPLES=1 cargo test --lib cmd::k8s`.
    #[test]
    fn the_examples_are_what_the_command_prints() {
        let model = "qwen3.8:27b-nvfp4";
        for (file, target) in [
            ("llmman-serve-vllm.yaml", "deployment"),
            ("kserve-llminferenceservice.yaml", "kserve"),
            ("llm-d-router.yaml", "llm-d"),
        ] {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("deploy/examples")
                .join(file);
            let printed = yaml(&[model, "--target", target]);
            if std::env::var_os("LLMMAN_WRITE_EXAMPLES").is_some() {
                std::fs::write(&path, &printed).unwrap();
            }
            // A Windows checkout can have CRLF line endings.
            let example = std::fs::read_to_string(&path)
                .unwrap()
                .replace("\r\n", "\n");
            assert_eq!(example, printed, "{file} is out of date");
        }
    }

    #[test]
    fn the_vllm_pod_example_runs_the_pinned_release() {
        // Not include_str!: the published crate has no deploy/.
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("deploy/examples/vllm-pod.yaml");
        // A Windows checkout can have CRLF line endings.
        let example = std::fs::read_to_string(path).unwrap().replace("\r\n", "\n");
        assert!(example.contains(&format!("image: {}\n", vllm_image()).replace("docker.io/", "")));
    }

    #[test]
    fn any_reference_gives_a_valid_name() {
        let sha = "a".repeat(64);
        let long = "x".repeat(200);
        for (reference, expected) in [
            ("docker.io/ai/qwen3.8:27b-nvfp4", "qwen3-8-27b-nvfp4"),
            ("docker.io/ai/gemma4:latest", "gemma4"),
            ("docker.io/ai/gemma4", "gemma4"),
            (
                "hf.co/unsloth/Qwen4_35B.A3B-GGUF:Q4_K_M",
                "qwen4-35b-a3b-gguf-q4-k-m",
            ),
            ("hf.co/o/r@main", "r-main"),
            ("hf.co/01-ai/01_model", "model-01-model"),
            ("s3://bucket/models/Qwen 3/", "qwen-3"),
            ("s3://bucket/___", "model"),
            ("s3://bucket/模型", "model"),
            ("localhost:5000/m:-1-", "m-1"),
            (&format!("r.io/m@sha256:{sha}"), "m-aaaaaaaaaaaa"),
        ] {
            assert_eq!(resource_name(reference), expected, "{reference}");
            assert_eq!(parse_name(expected).as_deref(), Ok(expected));
        }
        let (a, b) = (
            resource_name(&format!("r.io/{long}:a")),
            resource_name(&format!("r.io/{long}:b")),
        );
        assert_ne!(a, b);
        assert_eq!((a.len(), b.len()), (MAX_NAME, MAX_NAME));
        assert!(is_dns_label(&a) && is_dns_label(&b));
        // The cut can fall on a dash.
        let dashed = resource_name(&format!("r.io/{}", "ab-".repeat(40)));
        assert!(is_dns_label(&dashed) && !dashed.contains("--"), "{dashed}");
    }

    #[test]
    fn names_and_counts_kubernetes_refuses_are_refused() {
        let long = "x".repeat(MAX_NAME + 1);
        for bad in ["", "-a", "a-", "1a", "A", "a.b", "a_b", "é", &long] {
            assert!(parse(&["m", &format!("--name={bad}")]).is_err(), "{bad}");
        }
        for bad in ["", "-a", "a-", "A", "a.b", &"x".repeat(64)] {
            assert!(
                parse(&["m", &format!("--namespace={bad}")]).is_err(),
                "{bad}"
            );
        }
        assert!(parse(&["m", "--namespace=1a"]).is_ok());
        for bad in [
            "--gpus=0",
            "--gpus=-1",
            "--replicas=0",
            "--image=",
            "--image=a b",
        ] {
            assert!(parse(&["m", bad]).is_err(), "{bad}");
        }
    }

    #[test]
    fn every_target_mounts_the_resolved_reference() {
        for target in TARGETS {
            let docs = documents(&["unsloth/Qwen4", "--target", target]);
            let pod = &docs[0]["spec"]["template"];
            let volumes = if target == "kserve" {
                &pod["volumes"]
            } else {
                &pod["spec"]["volumes"]
            };
            let model = volumes
                .as_array()
                .unwrap()
                .iter()
                .find(|v| v["name"] == "model")
                .unwrap();
            assert_eq!(
                model["csi"]["volumeAttributes"]["model.csi.modelpack.org/reference"],
                "hf.co/unsloth/Qwen4",
                "{target}"
            );
        }
    }

    /// kubectl reads YAML 1.1: `off` unquoted is false, and `0b1` is 1.
    #[test]
    fn only_strings_no_yaml_version_misreads_are_unquoted() {
        for plain in [
            "vllm",
            "/llmman/store",
            "app.kubernetes.io/name",
            "Qwen4_a-b",
        ] {
            assert_eq!(yaml_string(plain), plain);
        }
        for quoted in [
            "off",
            "No",
            "y",
            "null",
            "TRUE",
            "1",
            "-1",
            "0b1",
            "1e3",
            "12:30",
            "2026-12-29",
            "",
            "a: b",
            "a #b",
            "a:1",
            "*a",
            "&a",
            "{a",
            "- a",
            ".inf",
            "~",
            "a ",
            "é",
            "a\nb",
            "a\"b",
        ] {
            assert_eq!(yaml_string(quoted), Value::from(quoted).to_string());
        }
        assert!(yaml(&["m", "--target", "llm-d"]).contains("value: \"off\"\n"));
    }

    #[test]
    fn the_yaml_reads_back_as_the_value() {
        let value = json!({
            "name": "on", "n": 1, "t": true, "empty": {}, "none": [], "config": EPP_CONFIG,
            "list": ["-1", { "name": "a", "b": [[1, "2"], { "c": "d: e" }] }, []],
            "a:b": { "c d": "é\n\"" },
        });
        let mut out = String::new();
        write_yaml(&mut out, &value, 0);
        assert_eq!(yaml_serde::from_str::<Value>(&out).unwrap(), value, "{out}");
        assert!(out.starts_with("name: \"on\"\n"), "{out}");
    }

    /// Selectors, labels, the picker's name and the ports agree.
    #[test]
    fn the_llm_d_resources_refer_to_each_other() {
        let docs = documents(&[
            "qwen3.8:27b",
            "--target",
            "llm-d",
            "--name",
            "q",
            "--replicas",
            "3",
        ]);
        let server = find(&docs, "Deployment", "q");
        let labels = &server["spec"]["template"]["metadata"]["labels"];
        assert_eq!(server["spec"]["replicas"], 3);
        assert_eq!(labels["llm-d.ai/engine-type"], "vllm");
        let pool = &find(&docs, "InferencePool", "q")["spec"];
        assert_eq!(
            pool["selector"]["matchLabels"][NAME_LABEL],
            labels[NAME_LABEL]
        );
        assert_eq!(
            pool["targetPorts"][0]["number"],
            server["spec"]["template"]["spec"]["containers"][0]["ports"][0]["containerPort"]
        );
        let picker = pool["endpointPickerRef"]["name"].as_str().unwrap();
        let service = &find(&docs, "Service", picker)["spec"];
        let epp = &find(&docs, "Deployment", picker)["spec"]["template"];
        assert_eq!(service["selector"], epp["metadata"]["labels"]);
        assert_eq!(
            service["ports"][0]["port"],
            pool["endpointPickerRef"]["port"]["number"]
        );
        for kind in ["ServiceAccount", "Role", "RoleBinding", "ConfigMap"] {
            find(&docs, kind, picker);
        }
        let route = &find(&docs, "HTTPRoute", "q")["spec"]["rules"][0];
        assert_eq!(route["backendRefs"][0]["name"], "q");
        assert_eq!(
            find(&docs, "NetworkPolicy", "q")["spec"]["podSelector"],
            pool["selector"]
        );
    }

    /// Without keys the pod takes nothing but the model it was given.
    #[test]
    fn only_the_llm_d_pods_run_without_keys() {
        let docs = documents(&["m", "--target", "llm-d"]);
        let server = &docs[0];
        for (name, value) in [
            ("LLMMAN_AUTH", "off"),
            ("LLMMAN_VERIFY", "enforce"),
            ("LLMMAN_VERIFY_SOURCES", "deny"),
            ("LLMMAN_METRICS", "1"),
        ] {
            assert_eq!(env(server, name).unwrap()["value"], value);
        }
        let docs = documents(&["m"]);
        assert!(env(&docs[0], "LLMMAN_AUTH").is_none());
        let keys = env(&docs[0], "LLMMAN_API_KEYS").unwrap();
        assert_eq!(keys["valueFrom"]["secretKeyRef"]["name"], KEYS_SECRET);
        assert!(keys["value"].is_null());
    }

    #[test]
    fn the_engine_picks_the_image_and_its_gpu_flag() {
        for (engine, image, var) in [
            ("vllm", &*vllm_image(), Some("LLMMAN_VLLM_ARGS")),
            ("sglang", SGLANG_IMAGE, Some("LLMMAN_SGLANG_ARGS")),
            ("llama-server", LLAMA_IMAGE, None),
        ] {
            let docs = documents(&["m", "--engine", engine, "--gpus", "4"]);
            let pod = &docs[0]["spec"]["template"]["spec"];
            let container = &pod["containers"][0];
            assert_eq!(container["image"], image);
            assert_eq!(container["resources"]["limits"]["nvidia.com/gpu"], 4);
            assert_eq!(pod["initContainers"].is_null(), engine == "llama-server");
            if let Some(var) = var {
                let value = env(&docs[0], var).unwrap()["value"].as_str().unwrap();
                assert!(value.ends_with(" 4"), "{value}");
                assert!(env(&documents(&["m", "--engine", engine])[0], var).is_none());
            }
        }
        let docs = documents(&["m", "--image", "r.io/vllm:1"]);
        let image = &docs[0]["spec"]["template"]["spec"]["containers"][0]["image"];
        assert_eq!(image, "r.io/vllm:1");
        assert!(error(&["m", "--target", "kserve", "--engine", "sglang"]).contains("vLLM"));
        assert!(error(&["m", "--target", "llm-d", "--engine", "llama-server"]).contains("vllm"));
    }

    #[test]
    fn kserve_gets_the_volume_instead_of_a_download() {
        let docs = documents(&["qwen3.8:27b", "--target", "kserve", "--gpus", "2"]);
        let spec = &docs[0]["spec"];
        assert_eq!(spec["model"]["uri"], "oci://docker.io/ai/qwen3.8:27b");
        assert_eq!(spec["model"]["name"], "qwen3.8:27b");
        assert_eq!(spec["storageInitializer"]["enabled"], false);
        assert_eq!(spec["parallelism"]["tensor"], 2);
        let container = &spec["template"]["containers"][0];
        assert_eq!(container["volumeMounts"][0]["mountPath"], "/mnt/models");
        assert!(container["image"].is_null());
        for (model, uri) in [
            ("unsloth/Qwen4", "hf://unsloth/Qwen4"),
            ("s3://b/a%zz", "s3://b/a%25zz"),
        ] {
            let docs = documents(&[model, "--target", "kserve"]);
            assert_eq!(docs[0]["spec"]["model"]["uri"], uri);
        }
    }

    /// KServe puts the name in a route's path, and `LLMMAN_MODEL_DIRS`
    /// splits on `,` and `=`.
    #[test]
    fn a_reference_that_is_no_model_name_is_served_under_the_resource_name() {
        for reference in ["s3://b/a,b=c/Qwen_3", "ms://owner/Qwen-3"] {
            let docs = documents(&[reference, "--target", "kserve"]);
            assert_eq!(docs[0]["spec"]["model"]["name"], "qwen-3");
            let docs = documents(&[reference]);
            let dirs = env(&docs[0], "LLMMAN_MODEL_DIRS").unwrap()["value"]
                .as_str()
                .unwrap()
                .to_string();
            assert_eq!(dirs, "qwen-3=/model");
            // `/model` is not absolute on Windows; the pod is Linux.
            #[cfg(unix)]
            assert!(crate::cmd::serve::mounted::MountedModels::parse(Some(&dirs)).is_ok());
        }
    }

    #[test]
    fn a_namespace_goes_on_every_resource_or_none() {
        for target in TARGETS {
            for doc in documents(&["m", "--target", target, "-n", "models"]) {
                assert_eq!(doc["metadata"]["namespace"], "models", "{}", doc["kind"]);
            }
            for doc in documents(&["m", "--target", target]) {
                assert!(doc["metadata"]["namespace"].is_null(), "{}", doc["kind"]);
            }
        }
        assert!(yaml(&["m", "-n", "models"]).contains("kubectl -n models create secret"));
    }

    #[test]
    fn what_a_cluster_cannot_pull_is_refused_and_no_credential_is_printed() {
        assert!(error(&["/models/qwen"]).contains("path on this machine"));
        assert!(error(&["llmman.provider/openrouter/gpt-5"]).contains("hosted provider"));
        let long = format!("s3://b/{}", "x".repeat(1024));
        for unmountable in ["s3://b/Qwen 3", &long] {
            assert!(
                error(&[unmountable]).contains("llmman-csi"),
                "{unmountable}"
            );
        }
        for target in TARGETS {
            let out = yaml(&[
                "https://user:hunter2@models.example/m.torrent?sig=hunter2",
                "--target",
                target,
            ]);
            assert!(!out.contains("hunter2"), "{out}");
        }
    }
}
