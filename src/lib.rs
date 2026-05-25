/*!
llm-structured-retry: build retry message sequences for failed LLM outputs.

When an LLM returns malformed or invalid output, inject the validation error
as a follow-up user message so the model can self-correct on the next call.
This crate builds those corrective message sequences — it does not make HTTP
calls itself (BYO HTTP client).

```rust
use llm_structured_retry::{RetryBuilder, RetryResult};
use serde_json::json;

let messages = vec![
    json!({"role": "user", "content": "Return JSON with a name field."}),
    json!({"role": "assistant", "content": "Sure! {name: Alice}"}),
];
let rb = RetryBuilder::new(messages, "invalid JSON: missing quotes around key");
let retry_msgs = rb.build_messages();
assert_eq!(retry_msgs.len(), 3); // original 2 + correction prompt
```
*/

use serde_json::{json, Value};

/// Status of a structured output attempt.
#[derive(Debug, Clone, PartialEq)]
pub enum RetryResult {
    Success(Value),
    MaxAttemptsReached,
    Pending,
}

/// Builds a corrective message sequence for a failed LLM output.
#[derive(Debug)]
pub struct RetryBuilder {
    messages: Vec<Value>,
    error: String,
    correction_template: String,
    max_attempts: u32,
    attempt: u32,
}

impl RetryBuilder {
    /// Create a new retry builder with the conversation so far and the error message.
    pub fn new(messages: Vec<Value>, error: impl Into<String>) -> Self {
        Self {
            messages,
            error: error.into(),
            correction_template: "Your previous response was invalid: {error}\n\nPlease try again and return valid output.".into(),
            max_attempts: 3,
            attempt: 1,
        }
    }

    pub fn correction_template(mut self, t: impl Into<String>) -> Self {
        self.correction_template = t.into();
        self
    }

    pub fn max_attempts(mut self, n: u32) -> Self {
        self.max_attempts = n;
        self
    }

    pub fn attempt(mut self, n: u32) -> Self {
        self.attempt = n;
        self
    }

    /// True if we have exceeded the maximum allowed attempts.
    pub fn is_exhausted(&self) -> bool {
        self.attempt > self.max_attempts
    }

    /// Render the correction prompt by substituting {error} in the template.
    pub fn correction_prompt(&self) -> String {
        self.correction_template.replace("{error}", &self.error)
    }

    /// Build the message list: original messages + one correction user message.
    pub fn build_messages(&self) -> Vec<Value> {
        let mut msgs = self.messages.clone();
        msgs.push(json!({
            "role": "user",
            "content": self.correction_prompt()
        }));
        msgs
    }

    /// Current attempt number.
    pub fn attempt_number(&self) -> u32 { self.attempt }

    /// Max attempts allowed.
    pub fn max_attempts_allowed(&self) -> u32 { self.max_attempts }

    /// Remaining attempts (0 if exhausted).
    pub fn remaining_attempts(&self) -> u32 {
        self.max_attempts.saturating_sub(self.attempt)
    }

    /// Advance to the next attempt, returning None if exhausted.
    pub fn next_attempt(mut self) -> Option<Self> {
        self.attempt += 1;
        if self.attempt > self.max_attempts {
            None
        } else {
            Some(self)
        }
    }

    /// Create the next attempt with updated conversation history.
    pub fn next_with_messages(mut self, messages: Vec<Value>) -> Option<Self> {
        self.attempt += 1;
        if self.attempt > self.max_attempts {
            None
        } else {
            self.messages = messages;
            Some(self)
        }
    }
}

/// Tracks a multi-attempt retry session.
#[derive(Debug)]
pub struct RetrySession {
    pub max_attempts: u32,
    pub current_attempt: u32,
    history: Vec<String>, // errors per attempt
}

impl RetrySession {
    pub fn new(max_attempts: u32) -> Self {
        Self { max_attempts, current_attempt: 0, history: Vec::new() }
    }

    pub fn record_failure(&mut self, error: impl Into<String>) {
        self.current_attempt += 1;
        self.history.push(error.into());
    }

    pub fn is_exhausted(&self) -> bool {
        self.current_attempt >= self.max_attempts
    }

    pub fn failures(&self) -> &[String] { &self.history }

    pub fn attempts_used(&self) -> u32 { self.current_attempt }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_messages() -> Vec<Value> {
        vec![
            json!({"role": "user", "content": "Give me JSON."}),
            json!({"role": "assistant", "content": "{ bad }"}),
        ]
    }

    #[test]
    fn build_messages_appends_correction() {
        let rb = RetryBuilder::new(base_messages(), "parse error");
        let msgs = rb.build_messages();
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[2]["role"], "user");
    }

    #[test]
    fn correction_contains_error() {
        let rb = RetryBuilder::new(vec![], "bad JSON");
        let prompt = rb.correction_prompt();
        assert!(prompt.contains("bad JSON"));
    }

    #[test]
    fn custom_template() {
        let rb = RetryBuilder::new(vec![], "oops")
            .correction_template("Fix this: {error}");
        assert_eq!(rb.correction_prompt(), "Fix this: oops");
    }

    #[test]
    fn not_exhausted_at_attempt_1() {
        let rb = RetryBuilder::new(vec![], "err").max_attempts(3).attempt(1);
        assert!(!rb.is_exhausted());
    }

    #[test]
    fn exhausted_when_attempt_exceeds_max() {
        let rb = RetryBuilder::new(vec![], "err").max_attempts(3).attempt(4);
        assert!(rb.is_exhausted());
    }

    #[test]
    fn remaining_attempts() {
        let rb = RetryBuilder::new(vec![], "err").max_attempts(3).attempt(1);
        assert_eq!(rb.remaining_attempts(), 2);
    }

    #[test]
    fn remaining_zero_when_exhausted() {
        let rb = RetryBuilder::new(vec![], "err").max_attempts(3).attempt(4);
        assert_eq!(rb.remaining_attempts(), 0);
    }

    #[test]
    fn next_attempt_increments() {
        let rb = RetryBuilder::new(vec![], "err").max_attempts(3).attempt(1);
        let next = rb.next_attempt().unwrap();
        assert_eq!(next.attempt_number(), 2);
    }

    #[test]
    fn next_attempt_returns_none_at_max() {
        let rb = RetryBuilder::new(vec![], "err").max_attempts(3).attempt(3);
        assert!(rb.next_attempt().is_none());
    }

    #[test]
    fn next_with_messages_updates_history() {
        let rb = RetryBuilder::new(base_messages(), "err").max_attempts(3);
        let next = rb.next_with_messages(vec![json!({"role": "user", "content": "retry"})]).unwrap();
        assert_eq!(next.build_messages().len(), 2);
    }

    #[test]
    fn session_tracks_failures() {
        let mut sess = RetrySession::new(3);
        sess.record_failure("err1");
        sess.record_failure("err2");
        assert_eq!(sess.failures().len(), 2);
        assert_eq!(sess.attempts_used(), 2);
    }

    #[test]
    fn session_not_exhausted_before_max() {
        let mut sess = RetrySession::new(3);
        sess.record_failure("e1");
        assert!(!sess.is_exhausted());
    }

    #[test]
    fn session_exhausted_at_max() {
        let mut sess = RetrySession::new(2);
        sess.record_failure("e1");
        sess.record_failure("e2");
        assert!(sess.is_exhausted());
    }

    #[test]
    fn build_messages_empty_base() {
        let rb = RetryBuilder::new(vec![], "err");
        assert_eq!(rb.build_messages().len(), 1);
    }
}
