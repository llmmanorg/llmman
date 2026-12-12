//! Signing and verification in cosign's simple-signing layout (go-shim/sigstore.go,
//! docs/verification.md): the signature of `sha256:<hex>` is the layer of the manifest at the tag
//! `sha256-<hex>.sig`, annotated with the base64 DER ECDSA P-256 signature of the layer's bytes.

use std::path::Path;

use anyhow::{anyhow, bail, Context};
use base64::Engine as _;
use ring::rand::SystemRandom;
use ring::signature::{
    EcdsaKeyPair, UnparsedPublicKey, ECDSA_P256_SHA256_ASN1, ECDSA_P256_SHA256_ASN1_SIGNING,
};
use sha2::Digest as _;

pub const SIGNATURE_MEDIA_TYPE: &str = "application/vnd.dev.cosign.simplesigning.v1+json";
pub const SIGNATURE_ANNOTATION: &str = "dev.cosignproject.cosign/signature";
pub const SIGNATURE_TYPE: &str = "cosign container image signature";
pub const EMPTY_CONFIG_MEDIA_TYPE: &str = "application/vnd.oci.image.config.v1+json";
pub const EMPTY_CONFIG: &[u8] = b"{}";
/// Most signatures one manifest carries, as in the reader (`maxSignatureCount`).
pub const MAX_SIGNATURES: usize = 64;

/// DER prefix of a P-256 SubjectPublicKeyInfo, followed by the 65 byte point.
const SPKI_P256_PREFIX: [u8; 26] = [
    0x30, 0x59, 0x30, 0x13, 0x06, 0x07, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01, 0x06, 0x08, 0x2a,
    0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07, 0x03, 0x42, 0x00,
];

/// The tag a signature of `digest` is published at.
pub fn signature_tag(digest: &str) -> String {
    format!("{}.sig", digest.replacen(':', "-", 1))
}

/// If `tag` is a signature tag, the digest it signs.
pub fn signed_digest(tag: &str) -> Option<String> {
    let rest = tag.strip_suffix(".sig")?.strip_prefix("sha256-")?;
    (rest.len() == 64 && rest.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
        .then(|| format!("sha256:{rest}"))
}

/// The payload bytes cosign signs, byte for byte as the shim writes them.
pub fn payload(repository: &str, digest: &str) -> Vec<u8> {
    let s = |v: &str| serde_json::to_string(v).expect("string");
    format!(
        "{{\"critical\":{{\"identity\":{{\"docker-reference\":{}}},\"image\":{{\"docker-manifest-digest\":{}}},\"type\":{}}},\"optional\":null}}",
        s(repository),
        s(digest),
        s(SIGNATURE_TYPE)
    )
    .into_bytes()
}

pub struct Signer {
    pair: EcdsaKeyPair,
    public_pem: String,
}

impl std::fmt::Debug for Signer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Signer(ECDSA P-256)")
    }
}

fn pem_wrap(label: &str, der: &[u8]) -> String {
    let b64 = base64::engine::general_purpose::STANDARD.encode(der);
    let mut out = format!("-----BEGIN {label}-----\n");
    for line in b64.as_bytes().chunks(64) {
        out.push_str(std::str::from_utf8(line).expect("base64 is ascii"));
        out.push('\n');
    }
    out.push_str(&format!("-----END {label}-----\n"));
    out
}

pub fn spki_pem(point: &[u8]) -> String {
    let mut der = SPKI_P256_PREFIX.to_vec();
    der.extend_from_slice(point);
    pem_wrap("PUBLIC KEY", &der)
}

impl Signer {
    /// A plain PKCS#8 EC P-256 private key in PEM, as `openssl genpkey` writes it.
    pub fn from_pem(pem: &str) -> anyhow::Result<Signer> {
        let (label, der) = crate::jwt::pem_block(pem)?;
        if label != "PRIVATE KEY" {
            bail!("a {label:?} block is not a PKCS#8 private key; convert it with `openssl pkcs8 -topk8 -nocrypt`");
        }
        let pair =
            EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, &der, &SystemRandom::new())
                .map_err(|_| anyhow!("not a usable unencrypted PKCS#8 EC P-256 private key"))?;
        let public_pem = spki_pem(ring::signature::KeyPair::public_key(&pair).as_ref());
        Ok(Signer { pair, public_pem })
    }

    pub fn load(path: &Path) -> anyhow::Result<Signer> {
        let pem = std::fs::read_to_string(path)
            .with_context(|| format!("read signing key {}", path.display()))?;
        Signer::from_pem(&pem).with_context(|| format!("signing key {}", path.display()))
    }

    /// Writes a new key to `path` (mode 0600) unless one is there, and loads it.
    pub fn load_or_generate(path: &Path) -> anyhow::Result<Signer> {
        if !path.exists() {
            let rng = SystemRandom::new();
            let doc = EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, &rng)
                .map_err(|_| anyhow!("could not generate a signing key"))?;
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            crate::fsutil::write_private(path, pem_wrap("PRIVATE KEY", doc.as_ref()).as_bytes())
                .with_context(|| format!("write {}", path.display()))?;
        }
        Signer::load(path)
    }

    pub fn public_pem(&self) -> &str {
        &self.public_pem
    }

    pub fn sign(&self, message: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.pair
            .sign(&SystemRandom::new(), message)
            .map(|s| s.as_ref().to_vec())
            .map_err(|_| anyhow!("signing failed"))
    }

    /// Key id: the sha256 of the public key DER.
    pub fn key_id(&self) -> String {
        hex::encode(sha2::Sha256::digest(
            public_key_point(&self.public_pem).unwrap_or_default(),
        ))
    }
}

/// The uncompressed point of a P-256 public key PEM (SPKI).
pub fn public_key_point(pem: &str) -> anyhow::Result<Vec<u8>> {
    let begin = pem
        .find("-----BEGIN PUBLIC KEY-----")
        .ok_or_else(|| anyhow!("not a PEM public key"))?;
    let body = &pem[begin + 26..];
    let end = body
        .find("-----END PUBLIC KEY-----")
        .ok_or_else(|| anyhow!("unterminated PEM public key"))?;
    let b64: String = body[..end].chars().filter(|c| !c.is_whitespace()).collect();
    let der = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .context("public key is not base64")?;
    if der.len() != SPKI_P256_PREFIX.len() + 65 || der[..SPKI_P256_PREFIX.len()] != SPKI_P256_PREFIX
    {
        bail!("only EC P-256 public keys are supported as trust roots");
    }
    Ok(der[SPKI_P256_PREFIX.len()..].to_vec())
}

/// Public keys signatures are checked against.
#[derive(Debug, Clone, Default)]
pub struct TrustSet {
    keys: Vec<(String, Vec<u8>)>,
}

impl TrustSet {
    pub fn add_pem(&mut self, name: &str, pem: &str) -> anyhow::Result<()> {
        self.keys.push((name.to_string(), public_key_point(pem)?));
        Ok(())
    }

    pub fn add_file(&mut self, path: &Path) -> anyhow::Result<()> {
        let pem = std::fs::read_to_string(path)
            .with_context(|| format!("read trust key {}", path.display()))?;
        self.add_pem(&path.display().to_string(), &pem)
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// The name of the key that verifies `signature` (DER) over `message`.
    pub fn verify(&self, message: &[u8], signature: &[u8]) -> Option<&str> {
        self.keys.iter().find_map(|(name, point)| {
            UnparsedPublicKey::new(&ECDSA_P256_SHA256_ASN1, point)
                .verify(message, signature)
                .ok()
                .map(|_| name.as_str())
        })
    }
}

/// One signature found in a signature manifest.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SignatureInfo {
    pub payload_digest: String,
    pub signer: Option<String>,
    pub verified: bool,
    pub claimed_reference: String,
}

/// Checks one layer: payload shape, digest binding, identity binding, then the
/// signature against the trust keys. `identities` are the repository spellings
/// the claim may name (the hub's public host and the repository).
pub fn check_layer(
    payload: &[u8],
    b64sig: &str,
    digest: &str,
    identities: &[String],
    trust: &TrustSet,
) -> Result<String, String> {
    let doc: serde_json::Value =
        serde_json::from_slice(payload).map_err(|e| format!("parse payload: {e}"))?;
    if doc["critical"]["type"] != SIGNATURE_TYPE {
        return Err("unexpected payload type".into());
    }
    if doc["critical"]["image"]["docker-manifest-digest"] != digest {
        return Err("payload signs another digest".into());
    }
    let claimed = doc["critical"]["identity"]["docker-reference"]
        .as_str()
        .unwrap_or("");
    let canon = |s: &str| crate::verify::canonical_repository(crate::verify::repository_of(s));
    if claimed.trim().is_empty() || !identities.iter().any(|i| canon(i) == canon(claimed)) {
        return Err(format!(
            "payload claims identity {claimed:?}, which is not this repository"
        ));
    }
    let sig = base64::engine::general_purpose::STANDARD
        .decode(b64sig)
        .map_err(|_| "signature is not valid base64".to_string())?;
    trust
        .verify(payload, &sig)
        .map(str::to_string)
        .ok_or_else(|| "no trusted key accepted this signature".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn payload_matches_the_shim_byte_for_byte() {
        let p = payload("hub.example/owner/m", "sha256:abc");
        assert_eq!(
            std::str::from_utf8(&p).unwrap(),
            r#"{"critical":{"identity":{"docker-reference":"hub.example/owner/m"},"image":{"docker-manifest-digest":"sha256:abc"},"type":"cosign container image signature"},"optional":null}"#
        );
    }

    #[test]
    fn tags_round_trip() {
        let d = format!("sha256:{}", "ab".repeat(32));
        let t = signature_tag(&d);
        assert_eq!(t, format!("sha256-{}.sig", "ab".repeat(32)));
        assert_eq!(signed_digest(&t), Some(d));
        assert_eq!(signed_digest("sha256-zz.sig"), None);
        assert_eq!(signed_digest("latest"), None);
    }

    #[test]
    fn a_generated_key_signs_and_verifies_and_is_private() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("k.pem");
        let signer = Signer::load_or_generate(&path).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        let again = Signer::load_or_generate(&path).unwrap();
        assert_eq!(again.public_pem(), signer.public_pem());
        let mut trust = TrustSet::default();
        trust.add_pem("hub", signer.public_pem()).unwrap();
        let msg = payload("h/o/m", "sha256:00");
        let sig = signer.sign(&msg).unwrap();
        assert_eq!(trust.verify(&msg, &sig), Some("hub"));
        assert!(trust.verify(b"other", &sig).is_none());
        let b64 = base64::engine::general_purpose::STANDARD.encode(&sig);
        assert!(check_layer(&msg, &b64, "sha256:00", &["h/o/m".into()], &trust).is_ok());
        assert!(check_layer(&msg, &b64, "sha256:01", &["h/o/m".into()], &trust).is_err());
        assert!(check_layer(&msg, &b64, "sha256:00", &["h/o/other".into()], &trust).is_err());
    }

    #[test]
    fn rejects_keys_that_are_not_p256_pkcs8() {
        assert!(Signer::from_pem(
            "-----BEGIN EC PRIVATE KEY-----\nAAAA\n-----END EC PRIVATE KEY-----\n"
        )
        .is_err());
        assert!(Signer::from_pem("nonsense").is_err());
        assert!(public_key_point("nonsense").is_err());
    }
}
