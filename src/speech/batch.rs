//! The HTTP side and clip splitting of the families that transcribe whole
//! files without timestamps of their own.
use anyhow::Result;
use axum::{
    body::Body,
    extract::{DefaultBodyLimit, State},
    http::HeaderMap,
    response::Response,
    routing::post,
    Router,
};
use std::sync::{atomic::AtomicBool, Arc, Mutex};
use tokio::sync::Semaphore;

use super::{
    salm_server,
    server::{self, Clip, Error},
};
use crate::mediagen::{backend::Backend, http};

pub(super) trait Recognizer: Send + 'static {
    const FAMILY: &'static str;
    type Config: Send + Sync + 'static;

    fn config(&self) -> Arc<Self::Config>;

    /// The index of the request's language, `None` to detect it.
    fn language(cfg: &Self::Config, language: Option<&str>) -> Result<Option<usize>, Error>;

    /// The clips of `samples` and the code of their language.
    fn transcribe(
        &mut self,
        samples: &[i16],
        language: Option<usize>,
        gone: Arc<AtomicBool>,
    ) -> Result<(Vec<Clip>, String), Error>;
}

struct Server<R: Recognizer> {
    // Validate the language before waiting for another transcription.
    cfg: Arc<R::Config>,
    worker: Mutex<R>,
    inflight: Arc<Semaphore>,
    limits: server::Limits,
}

async fn transcriptions<R: Recognizer>(
    State(s): State<Arc<Server<R>>>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, Error> {
    let (permit, body, content_type) =
        server::read_transcription_with(&s.inflight, &headers, body, &s.limits, true).await?;
    let (form, format) = server::clip_form(&body, &content_type, &s.limits).await?;
    drop(body);
    let language = R::language(&s.cfg, form.language.as_deref())?;
    let samples = server::decode_wav(&form.file, &s.limits)?;
    drop(form.file);
    salm_server::check_max_length(samples.len())?;
    server::transcription_task(permit, format, move |gone| {
        if samples.is_empty() {
            return Err(Error::Invalid("the audio is empty".into()));
        }
        let mut worker = s.worker.lock().unwrap_or_else(|e| e.into_inner());
        worker.transcribe(&samples, language, gone)
    })
    .await
}

/// Batch transcription and discovery, with no realtime route.
pub(super) fn router<R: Recognizer>(worker: R, model_name: String, model_path: String) -> Router {
    let limits = salm_server::limits();
    let s = Arc::new(Server {
        cfg: worker.config(),
        worker: Mutex::new(worker),
        inflight: Arc::new(Semaphore::new(limits.max_inflight)),
        limits,
    });
    Router::new()
        .route(
            "/v1/audio/transcriptions",
            post(transcriptions::<R>).layer(DefaultBodyLimit::disable()),
        )
        .with_state(s)
        .merge(http::discovery_routes(server::discovery(
            R::FAMILY,
            model_name,
            model_path,
        )))
        .merge(http::text_routes_refused(server::NOT_SUPPORTED))
}

/// Runs `decode` on a clip unless it is silent or the client has left.
pub(super) fn decode_clip<T>(
    be: &Backend,
    pcm: &[i16],
    decode: impl FnOnce() -> Result<Option<T>>,
) -> Result<Option<T>, Error> {
    if be.cancelled() {
        return Err(Error::Cancelled);
    }
    if server::is_silent(pcm) {
        return Ok(None);
    }
    decode().map_err(|e| server::compute_error(e, be.cancelled()))
}

/// The text `decode` gives for each clip. `cut` says how much of the samples
/// left is the next one.
pub(super) fn clips(
    mut samples: &[i16],
    cut: impl Fn(&[i16]) -> usize,
    mut decode: impl FnMut(&[i16]) -> Result<String, Error>,
) -> Result<Vec<Clip>, Error> {
    let len = samples.len();
    let mut clips = Vec::new();
    while !samples.is_empty() {
        let (pcm, tail) = samples.split_at(cut(samples));
        samples = tail;
        clips.push(Clip {
            text: decode(pcm)?,
            end: len - tail.len(),
        });
    }
    Ok(clips)
}
