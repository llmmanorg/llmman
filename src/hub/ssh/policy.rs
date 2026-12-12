//! The `[verify]` policy for a model that arrives over ssh: the registry pull's decisions, notices
//! and errors, applied to the signatures in the offer before any blob moves.

use anyhow::{bail, Result};

use super::graph::Received;
use crate::ffi::{SignatureMatch, VerifyReport};
use crate::hub::sign::{self, TrustSet};

/// Applies the policy for `recv.offer.reference` to the offer. Returns the
/// notices to show; an error means the model must not be stored.
pub fn check_offer(recv: &Received) -> Result<Vec<String>> {
    let reference = &recv.offer.reference;
    let verdict = crate::verify::check_offered(reference, |keys, claims, identity| {
        if identity.is_some() {
            bail!(
                "a keyless (issuer and subject) rule cannot be checked against signatures received \
                 over ssh; use a `keys` rule for models moved this way"
            );
        }
        report(recv, keys, claims)
    })?;
    Ok(verdict.notices)
}

fn report(recv: &Received, keys: &[String], claims: &str) -> Result<VerifyReport> {
    let reference = &recv.offer.reference;
    let root = &recv.offer.root;
    let mut trust = TrustSet::default();
    for k in keys {
        trust.add_file(std::path::Path::new(k))?;
    }
    let tag = sign::signature_tag(root);
    let mut found = 0u32;
    let mut matches = Vec::new();
    let mut last_reason = String::new();
    let own = crate::verify::repository_of(reference).to_string();
    if let Some(aux) = recv.offer.aux.iter().find(|a| a.tag == tag) {
        let idx = recv
            .offer
            .manifests
            .iter()
            .position(|m| m.digest == aux.digest);
        let doc: serde_json::Value = idx
            .and_then(|i| serde_json::from_slice(&recv.manifests[i]).ok())
            .unwrap_or_default();
        for layer in doc["layers"].as_array().into_iter().flatten() {
            let Some(b64) = layer["annotations"][sign::SIGNATURE_ANNOTATION].as_str() else {
                continue;
            };
            found += 1;
            let Some(payload) = layer["digest"].as_str().and_then(|d| recv.inline.get(d)) else {
                last_reason = "a signature payload did not travel with the model".into();
                continue;
            };
            let claimed = serde_json::from_slice::<serde_json::Value>(payload)
                .ok()
                .and_then(|v| {
                    v["critical"]["identity"]["docker-reference"]
                        .as_str()
                        .map(str::to_string)
                })
                .unwrap_or_default();
            let identities = if claims.is_empty() {
                vec![own.clone()]
            } else if crate::verify::glob_match(
                claims,
                &crate::verify::canonical_repository(crate::verify::repository_of(&claimed)),
            ) {
                vec![claimed.clone()]
            } else {
                Vec::new()
            };
            match sign::check_layer(payload, b64, root, &identities, &trust) {
                Ok(key) => matches.push(SignatureMatch {
                    signer: key.clone(),
                    key_path: key,
                    identity: claimed,
                }),
                Err(why) => last_reason = why,
            }
        }
    }
    let verified = !matches.is_empty();
    let reason = if verified {
        String::new()
    } else if found == 0 {
        "no signature travelled with it".to_string()
    } else {
        last_reason
    };
    Ok(VerifyReport {
        reference: reference.clone(),
        digest: root.clone(),
        verified,
        signatures_found: found,
        matches,
        reason,
    })
}
