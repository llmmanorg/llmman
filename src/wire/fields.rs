//! Readers for the fields most native requests share: the `model`, the
//! `stream` flag, a number that goes by one of several names, and the typed
//! parts of a message. Each error is a message fit to send a client as a
//! `400`; none quotes the request.
//!
//! ```
//! use llmman::wire::fields::{model_of, stream_of};
//!
//! let request = serde_json::json!({ "model": "gpt-x", "stream": true });
//! let object = request.as_object().unwrap();
//! assert_eq!(model_of(object).unwrap(), "gpt-x");
//! assert_eq!(stream_of(object, true), Ok(true));
//! assert_eq!(stream_of(object, false).unwrap_err(), "this API cannot be streamed");
//! ```

use serde_json::{Map, Value};

/// The required `model` field: a string that is not empty.
pub fn model_of(object: &Map<String, Value>) -> Result<String, String> {
    object
        .get("model")
        .and_then(Value::as_str)
        .filter(|model| !model.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| "model must be a non-empty string".to_owned())
}

/// The optional boolean `stream` field: absent or `null` is `false`, any
/// other type is an error, and `true` is an error where `can_stream` says the
/// API has no streamed reply.
pub fn stream_of(object: &Map<String, Value>, can_stream: bool) -> Result<bool, String> {
    let stream = match object.get("stream") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(stream)) => *stream,
        Some(_) => return Err("stream must be a boolean".to_owned()),
    };
    if stream && !can_stream {
        return Err("this API cannot be streamed".to_owned());
    }
    Ok(stream)
}

/// The first of `fields`, in order, that is present as an unsigned integer:
/// for a limit that goes by `max_tokens` on one API and
/// `max_completion_tokens` on another. A field of another type is passed
/// over, not an error.
pub fn first_u64(object: &Map<String, Value>, fields: &[&str]) -> Option<u64> {
    fields
        .iter()
        .find_map(|field| object.get(*field).and_then(Value::as_u64))
}

/// Whether any content part in `parts`, an array of objects, has a `type` in
/// `types`. `None`, a value that is not an array, and parts with no string
/// `type` have none.
pub fn has_part(parts: Option<&Value>, types: &[&str]) -> bool {
    parts.and_then(Value::as_array).is_some_and(|parts| {
        parts.iter().any(|part| {
            part.get("type")
                .and_then(Value::as_str)
                .is_some_and(|kind| types.contains(&kind))
        })
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn object(value: Value) -> Map<String, Value> {
        match value {
            Value::Object(object) => object,
            other => panic!("not an object: {other}"),
        }
    }

    #[test]
    fn the_model_is_a_required_nonempty_string() {
        assert_eq!(
            model_of(&object(json!({ "model": "gpt-x" }))).unwrap(),
            "gpt-x"
        );
        for bad in [
            json!({}),
            json!({ "model": "" }),
            json!({ "model": null }),
            json!({ "model": 7 }),
            json!({ "model": ["gpt-x"] }),
        ] {
            assert_eq!(
                model_of(&object(bad.clone())).unwrap_err(),
                "model must be a non-empty string",
                "{bad}"
            );
        }
    }

    #[test]
    fn stream_is_an_optional_boolean() {
        for can_stream in [true, false] {
            for unset in [
                json!({}),
                json!({ "stream": null }),
                json!({ "stream": false }),
            ] {
                assert_eq!(stream_of(&object(unset), can_stream), Ok(false));
            }
        }
        assert_eq!(
            stream_of(&object(json!({ "stream": true })), true),
            Ok(true)
        );
        for bad in [json!("true"), json!(1), json!(0), json!([]), json!({})] {
            for can_stream in [true, false] {
                assert_eq!(
                    stream_of(&object(json!({ "stream": bad })), can_stream),
                    Err("stream must be a boolean".to_owned()),
                    "{bad}"
                );
            }
        }
    }

    #[test]
    fn stream_true_is_refused_where_the_api_cannot_stream() {
        assert_eq!(
            stream_of(&object(json!({ "stream": true })), false),
            Err("this API cannot be streamed".to_owned())
        );
    }

    #[test]
    fn the_first_field_that_is_an_unsigned_integer_wins() {
        let fields = ["max_completion_tokens", "max_tokens"];
        let first = |value| first_u64(&object(value), &fields);
        assert_eq!(first(json!({ "max_tokens": 5 })), Some(5));
        assert_eq!(
            first(json!({ "max_completion_tokens": 9, "max_tokens": 5 })),
            Some(9)
        );
        assert_eq!(
            first(json!({ "max_completion_tokens": 0, "max_tokens": 5 })),
            Some(0)
        );
        assert_eq!(
            first(json!({ "max_completion_tokens": null, "max_tokens": 5 })),
            Some(5),
            "a field of another type is passed over"
        );
        assert_eq!(
            first(json!({ "max_completion_tokens": -1, "max_tokens": "5" })),
            None
        );
        assert_eq!(first(json!({ "max_tokens": 1.5 })), None);
        assert_eq!(first(json!({})), None);
        assert_eq!(first_u64(&object(json!({ "max_tokens": 5 })), &[]), None);
    }

    #[test]
    fn a_part_is_found_by_its_type() {
        let parts = json!([
            { "type": "text", "text": "hi" },
            { "type": "input_image", "image_url": "x" },
            { "text": "no type" },
            { "type": 3 },
        ]);
        assert!(has_part(Some(&parts), &["input_image"]));
        assert!(has_part(Some(&parts), &["input_audio", "text"]));
        assert!(!has_part(Some(&parts), &["input_audio"]));
        assert!(!has_part(Some(&parts), &[]));
        assert!(!has_part(Some(&json!([])), &["text"]));
    }

    #[test]
    fn what_is_not_a_list_of_parts_has_none() {
        assert!(!has_part(None, &["text"]));
        assert!(!has_part(Some(&json!("text")), &["text"]));
        assert!(!has_part(Some(&json!({ "type": "text" })), &["text"]));
        assert!(!has_part(Some(&Value::Null), &["text"]));
    }
}
