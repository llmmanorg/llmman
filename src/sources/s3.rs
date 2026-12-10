//! AWS S3 and S3-compatible object stores (`s3://bucket/prefix`).
//!
//! The official SDK rather than a hand-rolled signer, so the whole
//! credential chain behaves as it did under aws-sdk-go-v2: env vars,
//! `~/.aws` profiles, SSO, `credential_process`, assume-role and
//! EC2/ECS instance roles. `AWS_ENDPOINT_URL` and
//! `AWS_S3_USE_PATH_STYLE=true` point it at MinIO and friends.

use anyhow::{Context, Result};
use aws_config::BehaviorVersion;
use aws_sdk_s3::error::{DisplayErrorContext, SdkError};
use aws_sdk_s3::operation::get_object::GetObjectError;

use super::{Body, Target};
use crate::hf::client::HttpStatusError;

/// `reference` is the full `s3://…` reference (kept verbatim as the
/// stored ref); `rest` is it with the scheme stripped.
pub(crate) async fn pull(reference: &str, rest: &str, target: &Target<'_>) -> Result<()> {
    let (bucket, prefix) = super::split_bucket_prefix(rest, reference)?;

    if target.report_cached(reference, rest)? {
        return Ok(());
    }

    // Pinned explicitly rather than via the `behavior-version-latest`
    // feature, so an SDK upgrade changing a default is a visible edit to
    // this line, not a silent change on `cargo update`.
    let config = aws_config::defaults(BehaviorVersion::v2026_01_12())
        .load()
        .await;
    let mut s3 = aws_sdk_s3::config::Builder::from(&config);
    if let Ok(endpoint) = std::env::var("AWS_ENDPOINT_URL") {
        if !endpoint.is_empty() {
            s3 = s3.endpoint_url(endpoint);
        }
    }
    if std::env::var("AWS_S3_USE_PATH_STYLE").as_deref() == Ok("true") {
        s3 = s3.force_path_style(true);
    }
    let client = aws_sdk_s3::Client::from_conf(s3.build());

    let mut pages = client
        .list_objects_v2()
        .bucket(bucket)
        .prefix(prefix)
        .into_paginator()
        .send();
    let mut keys: Vec<(String, i64)> = Vec::new();
    while let Some(page) = pages.next().await {
        let page = page.map_err(anyhow::Error::from).context("S3 list")?;
        for obj in page.contents() {
            if let (Some(key), Some(size)) = (obj.key(), obj.size()) {
                keys.push((key.to_string(), size));
            }
        }
    }
    if keys.is_empty() {
        anyhow::bail!("no objects found at s3://{bucket}/{prefix}");
    }
    let packable = super::packable_paths(
        keys.iter()
            .filter_map(|(key, _)| super::relative_to_prefix(key, prefix)),
    );
    super::ensure_room(
        reference,
        target,
        keys.iter()
            .filter(|(key, _)| {
                super::relative_to_prefix(key, prefix).is_some_and(|p| packable.contains(p))
            })
            .map(|(_, size)| *size),
    )?;

    let wanted: Vec<(&str, &str, i64)> = keys
        .iter()
        .filter_map(|(key, size)| {
            let rel_path = super::relative_to_prefix(key, prefix)?;
            packable
                .contains(rel_path)
                .then_some((key.as_str(), rel_path, *size))
        })
        .collect();
    let client = &client;
    // Bounded by LLMMAN_MAX_TRANSFER_STREAMS; the manifest keeps the listing's order.
    let packed = super::download_all(wanted, |(key, rel_path, size)| async move {
        super::download_to_pack_file(target, "s3", "S3", rel_path, size, |_| async move {
            let object = client
                .get_object()
                .bucket(bucket)
                .key(key)
                .send()
                .await
                .map_err(|e| status_error(format!("S3 download {key}"), e))?;
            // Always from the start: a retry fetches the whole object again.
            let total = object.content_length.and_then(|n| u64::try_from(n).ok());
            Ok(Body::new(
                0,
                tokio_util::io::ReaderStream::new(object.body.into_async_read()),
            )
            .with_total(total))
        })
        .await
    })
    .await?;

    super::pack_as_model_pack(
        target,
        reference,
        rest,
        packed,
        format!("no model files found at s3://{bucket}/{prefix}"),
    )
}

/// `err` as an [`HttpStatusError`] when the service answered, so a 403 or 404 is not retried.
/// An error without an answer is returned as it is.
fn status_error(prefix: String, err: SdkError<GetObjectError>) -> anyhow::Error {
    match err.raw_response().map(|r| r.status().as_u16()) {
        Some(status) => HttpStatusError::new(
            format!("{prefix}: {}", DisplayErrorContext(&err)),
            status,
            &reqwest::header::HeaderMap::new(),
        )
        .into(),
        None => anyhow::Error::from(err).context(prefix),
    }
}
