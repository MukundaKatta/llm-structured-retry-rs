//! Integration tests that exercise the public API the way an external crate
//! would: building correction messages and driving a full retry loop until the
//! (simulated) model produces valid JSON or attempts run out.

use llm_structured_retry::{RetryBuilder, RetryResult, RetrySession};
use serde_json::{json, Value};

/// A fake model that returns invalid output for the first `fail_times` calls,
/// then valid JSON. It also asserts the corrective message was appended.
struct FakeModel {
    fail_times: u32,
    calls: u32,
}

impl FakeModel {
    fn new(fail_times: u32) -> Self {
        Self {
            fail_times,
            calls: 0,
        }
    }

    fn respond(&mut self, messages: &[Value]) -> String {
        self.calls += 1;
        // The conversation always ends with a user message.
        assert_eq!(messages.last().unwrap()["role"], "user");
        if self.calls <= self.fail_times {
            "{ not valid json ".to_string()
        } else {
            "{\"name\": \"Alice\"}".to_string()
        }
    }
}

fn validate(raw: &str) -> Result<Value, String> {
    serde_json::from_str(raw).map_err(|e| e.to_string())
}

#[test]
fn build_messages_appends_single_correction() {
    let messages = vec![
        json!({"role": "user", "content": "Return JSON."}),
        json!({"role": "assistant", "content": "nope"}),
    ];
    let rb = RetryBuilder::new(messages, "missing closing brace");
    let out = rb.build_messages();

    assert_eq!(out.len(), 3);
    assert_eq!(out[2]["role"], "user");
    assert!(out[2]["content"]
        .as_str()
        .unwrap()
        .contains("missing closing brace"));
}

#[test]
fn retry_loop_succeeds_after_failures() {
    let mut model = FakeModel::new(2); // fail twice, then succeed
    let mut session = RetrySession::new(5);
    let mut messages = vec![json!({"role": "user", "content": "Return JSON with a name."})];

    let mut result = RetryResult::Pending;
    while !session.is_exhausted() {
        let raw = model.respond(&messages);
        match validate(&raw) {
            Ok(value) => {
                result = RetryResult::Success(value);
                break;
            }
            Err(err) => {
                session.record_failure(err.clone());
                // Append the assistant's bad output and the correction prompt.
                messages.push(json!({"role": "assistant", "content": raw}));
                let rb = RetryBuilder::new(std::mem::take(&mut messages), err);
                messages = rb.build_messages();
            }
        }
    }

    assert!(result.is_success(), "expected success, got {result:?}");
    assert_eq!(result.value(), Some(&json!({"name": "Alice"})));
    assert_eq!(session.attempts_used(), 2);
    assert_eq!(model.calls, 3);
}

#[test]
fn retry_loop_exhausts_attempts() {
    let mut model = FakeModel::new(100); // always fails
    let mut session = RetrySession::new(3);
    let mut messages = vec![json!({"role": "user", "content": "Return JSON."})];

    let mut result = RetryResult::Pending;
    while !session.is_exhausted() {
        let raw = model.respond(&messages);
        match validate(&raw) {
            Ok(value) => {
                result = RetryResult::Success(value);
                break;
            }
            Err(err) => {
                session.record_failure(err.clone());
                let rb = RetryBuilder::new(std::mem::take(&mut messages), err);
                messages = rb.build_messages();
            }
        }
    }
    if !result.is_success() && session.is_exhausted() {
        result = RetryResult::MaxAttemptsReached;
    }

    assert_eq!(result, RetryResult::MaxAttemptsReached);
    assert_eq!(session.attempts_used(), 3);
    assert_eq!(session.failures().len(), 3);
    assert_eq!(session.remaining(), 0);
}

#[test]
fn builder_next_attempt_chain_stops_at_max() {
    let rb = RetryBuilder::new(vec![], "err").max_attempts(3).attempt(1);
    let rb = rb.next_attempt().expect("attempt 2");
    assert_eq!(rb.attempt_number(), 2);
    let rb = rb.next_attempt().expect("attempt 3");
    assert_eq!(rb.attempt_number(), 3);
    assert!(rb.next_attempt().is_none(), "should be exhausted past max");
}

#[test]
fn custom_template_is_rendered() {
    let rb = RetryBuilder::new(
        vec![json!({"role": "user", "content": "go"})],
        "schema mismatch",
    )
    .correction_template("ERROR: {error}. Respond with valid JSON only.");
    let out = rb.build_messages();
    assert_eq!(
        out[1]["content"],
        "ERROR: schema mismatch. Respond with valid JSON only."
    );
}
