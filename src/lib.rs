//! `llm-structured-retry`: build retry message sequences for failed LLM outputs.
//!
//! When an LLM returns malformed or invalid output, inject the validation error
//! as a follow-up user message so the model can self-correct on the next call.
//! This crate builds those corrective message sequences — it does not make HTTP
//! calls itself (BYO HTTP client).
//!
//! # Quick start
//!
//! ```rust
//! use llm_structured_retry::{RetryBuilder, RetryResult};
//! use serde_json::json;
//!
//! let messages = vec![
//!     json!({"role": "user", "content": "Return JSON with a name field."}),
//!     json!({"role": "assistant", "content": "Sure! {name: Alice}"}),
//! ];
//! let rb = RetryBuilder::new(messages, "invalid JSON: missing quotes around key");
//! let retry_msgs = rb.build_messages();
//! assert_eq!(retry_msgs.len(), 3); // original 2 + correction prompt
//! ```
//!
//! # Retry loop sketch
//!
//! The typical usage is a loop that keeps appending corrections until the model
//! produces valid output or attempts are exhausted:
//!
//! ```rust
//! use llm_structured_retry::RetryBuilder;
//! use serde_json::{json, Value};
//!
//! # fn call_llm(_messages: &[Value]) -> String { "{\"name\": \"Alice\"}".into() }
//! # fn validate(raw: &str) -> Result<Value, String> {
//! #     serde_json::from_str(raw).map_err(|e| e.to_string())
//! # }
//! let mut messages = vec![json!({"role": "user", "content": "Return JSON."})];
//! let raw = call_llm(&messages);
//! match validate(&raw) {
//!     Ok(value) => { /* success on first try */ let _ = value; }
//!     Err(err) => {
//!         let rb = RetryBuilder::new(messages.clone(), err).max_attempts(3);
//!         messages = rb.build_messages();
//!         // ...send `messages` back to the model, validate again, repeat...
//!     }
//! }
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use serde_json::{json, Value};

/// Status of a structured output attempt.
#[derive(Debug, Clone, PartialEq)]
pub enum RetryResult {
    /// The model produced valid output, carrying the parsed [`Value`].
    Success(Value),
    /// All allowed attempts were used without producing valid output.
    MaxAttemptsReached,
    /// A result is not yet available (e.g. the call is still in flight).
    Pending,
}

impl RetryResult {
    /// Returns `true` if this is a [`RetryResult::Success`].
    pub fn is_success(&self) -> bool {
        matches!(self, RetryResult::Success(_))
    }

    /// Returns a reference to the inner [`Value`] if this is a
    /// [`RetryResult::Success`], otherwise `None`.
    pub fn value(&self) -> Option<&Value> {
        match self {
            RetryResult::Success(v) => Some(v),
            _ => None,
        }
    }

    /// Consumes the result, returning the inner [`Value`] on success.
    pub fn into_value(self) -> Option<Value> {
        match self {
            RetryResult::Success(v) => Some(v),
            _ => None,
        }
    }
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

    /// Override the correction template. The literal substring `{error}` is
    /// replaced with the error message when the prompt is rendered.
    pub fn correction_template(mut self, t: impl Into<String>) -> Self {
        self.correction_template = t.into();
        self
    }

    /// Set the maximum number of attempts allowed (defaults to `3`).
    pub fn max_attempts(mut self, n: u32) -> Self {
        self.max_attempts = n;
        self
    }

    /// Set the current attempt number (1-based, defaults to `1`).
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

    /// Current attempt number (1-based).
    pub fn attempt_number(&self) -> u32 {
        self.attempt
    }

    /// Max attempts allowed.
    pub fn max_attempts_allowed(&self) -> u32 {
        self.max_attempts
    }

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

/// Tracks a multi-attempt retry session and the error from each failed attempt.
#[derive(Debug, Clone)]
pub struct RetrySession {
    /// Maximum number of attempts allowed before the session is exhausted.
    pub max_attempts: u32,
    /// Number of attempts recorded so far via [`RetrySession::record_failure`].
    pub current_attempt: u32,
    history: Vec<String>, // errors per attempt
}

impl RetrySession {
    /// Create a new session that allows up to `max_attempts` attempts.
    pub fn new(max_attempts: u32) -> Self {
        Self {
            max_attempts,
            current_attempt: 0,
            history: Vec::new(),
        }
    }

    /// Record a failed attempt, incrementing the counter and storing `error`.
    pub fn record_failure(&mut self, error: impl Into<String>) {
        self.current_attempt += 1;
        self.history.push(error.into());
    }

    /// Returns `true` once the number of recorded attempts reaches
    /// `max_attempts`.
    pub fn is_exhausted(&self) -> bool {
        self.current_attempt >= self.max_attempts
    }

    /// Number of attempts remaining before the session is exhausted.
    pub fn remaining(&self) -> u32 {
        self.max_attempts.saturating_sub(self.current_attempt)
    }

    /// The recorded error messages, oldest first.
    pub fn failures(&self) -> &[String] {
        &self.history
    }

    /// The most recently recorded error, if any.
    pub fn last_failure(&self) -> Option<&str> {
        self.history.last().map(|s| s.as_str())
    }

    /// Number of attempts used so far.
    pub fn attempts_used(&self) -> u32 {
        self.current_attempt
    }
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
        let rb = RetryBuilder::new(vec![], "oops").correction_template("Fix this: {error}");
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
        let next = rb
            .next_with_messages(vec![json!({"role": "user", "content": "retry"})])
            .unwrap();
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

    #[test]
    fn build_messages_does_not_mutate_original() {
        let rb = RetryBuilder::new(base_messages(), "err");
        let _ = rb.build_messages();
        // build_messages takes &self, so calling it again yields the same count.
        assert_eq!(rb.build_messages().len(), 3);
    }

    #[test]
    fn correction_template_without_placeholder_is_unchanged() {
        let rb = RetryBuilder::new(vec![], "boom").correction_template("static text");
        assert_eq!(rb.correction_prompt(), "static text");
    }

    #[test]
    fn retry_result_helpers() {
        let ok = RetryResult::Success(json!({"name": "Alice"}));
        assert!(ok.is_success());
        assert_eq!(ok.value(), Some(&json!({"name": "Alice"})));
        assert_eq!(ok.clone().into_value(), Some(json!({"name": "Alice"})));

        let pending = RetryResult::Pending;
        assert!(!pending.is_success());
        assert_eq!(pending.value(), None);
        assert_eq!(pending.into_value(), None);

        let maxed = RetryResult::MaxAttemptsReached;
        assert!(!maxed.is_success());
        assert_eq!(maxed.value(), None);
    }

    #[test]
    fn session_remaining_and_last_failure() {
        let mut sess = RetrySession::new(3);
        assert_eq!(sess.remaining(), 3);
        assert_eq!(sess.last_failure(), None);
        sess.record_failure("first");
        sess.record_failure("second");
        assert_eq!(sess.remaining(), 1);
        assert_eq!(sess.last_failure(), Some("second"));
    }

    #[test]
    fn session_remaining_saturates_at_zero() {
        let mut sess = RetrySession::new(1);
        sess.record_failure("a");
        sess.record_failure("b"); // over max
        assert_eq!(sess.remaining(), 0);
        assert!(sess.is_exhausted());
    }
}
