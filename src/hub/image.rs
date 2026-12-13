//! Container images on the hub: what makes a manifest an ordinary image and not a model, an
//! artifact or a signature. The hub stores and serves an image byte for byte; this only decides
//! how the model features treat it (scanning, the Hugging Face view, statistics).

use super::registry::ManifestInfo;
use crate::storage::oci::Descriptor;

pub const MT_DOCKER_CONFIG: &str = "application/vnd.docker.container.image.v1+json";
pub const MT_OCI_CONFIG: &str = "application/vnd.oci.image.config.v1+json";

/// The scan status of an ordinary image (`x-llmman-hub-scan`, `hub stats`).
pub const SCAN_NOT_APPLICABLE: &str = "not-applicable";

const FILESYSTEM_LAYERS: &[&str] = &[
    "application/vnd.oci.image.layer.v1.tar",
    "application/vnd.oci.image.layer.v1.tar+gzip",
    "application/vnd.oci.image.layer.v1.tar+zstd",
    "application/vnd.oci.image.layer.nondistributable.v1.tar",
    "application/vnd.oci.image.layer.nondistributable.v1.tar+gzip",
    "application/vnd.oci.image.layer.nondistributable.v1.tar+zstd",
    "application/vnd.docker.image.rootfs.diff.tar",
    "application/vnd.docker.image.rootfs.diff.tar.gzip",
    "application/vnd.docker.image.rootfs.foreign.diff.tar.gzip",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// An image config and filesystem layers (or attestation statements).
    Image,
    /// An OCI index or a Docker manifest list.
    Index,
    /// Anything else: a model, a signature, an attestation, another artifact.
    Other,
}

pub fn is_image_config(media_type: &str) -> bool {
    matches!(media_type, MT_DOCKER_CONFIG | MT_OCI_CONFIG)
}

pub fn is_image_layer(media_type: &str) -> bool {
    FILESYSTEM_LAYERS.contains(&media_type)
}

const MT_IN_TOTO: &str = "application/vnd.in-toto+json";
const ANNOTATION_IN_TOTO_PREDICATE: &str = "in-toto.io/predicate-type";

/// A BuildKit attestation (provenance, SBOM) that an image's index carries: an in-toto statement.
pub fn is_attestation_layer(d: &Descriptor) -> bool {
    d.media_type == MT_IN_TOTO
        && d.annotations
            .as_ref()
            .is_some_and(|a| a.contains_key(ANNOTATION_IN_TOTO_PREDICATE))
}

/// Layers a registry names but need not hold: the client fetches them from their own `urls`.
pub fn is_foreign_layer(media_type: &str) -> bool {
    media_type.contains(".foreign.") || media_type.contains(".nondistributable.")
}

pub fn classify(info: &ManifestInfo) -> Kind {
    if info.is_index {
        return Kind::Index;
    }
    let config_is_image = info
        .config
        .as_ref()
        .is_some_and(|c| is_image_config(&c.media_type));
    let only_filesystems = info
        .layers
        .iter()
        .all(|l| is_image_layer(&l.media_type) || is_attestation_layer(l));
    if config_is_image && only_filesystems && info.subject.is_none() && info.artifact_type.is_none()
    {
        Kind::Image
    } else {
        Kind::Other
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hub::registry::parse_manifest;

    fn info(json: &str) -> ManifestInfo {
        parse_manifest(json.as_bytes(), None).unwrap()
    }

    const D: &str = "sha256:0000000000000000000000000000000000000000000000000000000000000000";

    fn manifest(config: &str, layer: &str, extra: &str) -> String {
        format!(
            r#"{{"schemaVersion":2,"config":{{"mediaType":"{config}","digest":"{D}","size":2}},"layers":[{{"mediaType":"{layer}","digest":"{D}","size":2}}]{extra}}}"#
        )
    }

    #[test]
    fn an_image_has_an_image_config_and_filesystem_layers() {
        for (c, l) in [
            (MT_OCI_CONFIG, "application/vnd.oci.image.layer.v1.tar+gzip"),
            (
                MT_DOCKER_CONFIG,
                "application/vnd.docker.image.rootfs.diff.tar.gzip",
            ),
            (MT_OCI_CONFIG, "application/vnd.oci.image.layer.v1.tar+zstd"),
            (MT_OCI_CONFIG, "application/vnd.oci.image.layer.v1.tar"),
        ] {
            assert_eq!(classify(&info(&manifest(c, l, ""))), Kind::Image, "{c} {l}");
        }
    }

    #[test]
    fn models_signatures_and_artifacts_are_not_images() {
        let model = manifest(
            "application/vnd.cncf.model.config.v1+json",
            "application/vnd.cncf.model.weight.v1.raw",
            "",
        );
        assert_eq!(classify(&info(&model)), Kind::Other);
        let sig = manifest(
            MT_OCI_CONFIG,
            "application/vnd.dev.cosign.simplesigning.v1+json",
            "",
        );
        assert_eq!(classify(&info(&sig)), Kind::Other);
        let referrer = manifest(
            MT_OCI_CONFIG,
            "application/vnd.oci.image.layer.v1.tar",
            &format!(r#","subject":{{"mediaType":"x","digest":"{D}","size":2}}"#),
        );
        assert_eq!(classify(&info(&referrer)), Kind::Other);
    }

    #[test]
    fn a_buildkit_attestation_is_part_of_an_image_but_a_bare_in_toto_layer_is_not() {
        let attestation = |extra: &str| {
            format!(
                r#"{{"schemaVersion":2,"config":{{"mediaType":"{MT_OCI_CONFIG}","digest":"{D}","size":2}},"layers":[{{"mediaType":"application/vnd.in-toto+json","digest":"{D}","size":2{extra}}}]}}"#
            )
        };
        let with = attestation(
            r#","annotations":{"in-toto.io/predicate-type":"https://slsa.dev/provenance/v0.2"}"#,
        );
        assert_eq!(classify(&info(&with)), Kind::Image);
        assert_eq!(classify(&info(&attestation(""))), Kind::Other);
    }

    #[test]
    fn foreign_layers_are_named_not_stored() {
        assert!(is_foreign_layer(
            "application/vnd.docker.image.rootfs.foreign.diff.tar.gzip"
        ));
        assert!(is_foreign_layer(
            "application/vnd.oci.image.layer.nondistributable.v1.tar+gzip"
        ));
        assert!(!is_foreign_layer(
            "application/vnd.oci.image.layer.v1.tar+gzip"
        ));
        assert!(is_image_layer(
            "application/vnd.docker.image.rootfs.foreign.diff.tar.gzip"
        ));
    }
}
