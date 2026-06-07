# llm-structured-retry

[![CI](https://github.com/MukundaKatta/llm-structured-retry-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/MukundaKatta/llm-structured-retry-rs/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/llm-structured-retry.svg)](https://crates.io/crates/llm-structured-retry)
[![docs.rs](https://img.shields.io/docsrs/llm-structured-retry)](https://docs.rs/llm-structured-retry)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](#license)

Build retry message sequences for failed LLM structured-output calls.

When an LLM returns malformed or schema-invalid output, the most effective fix
is usually to send the validation error back to the model as a follow-up user
message so it can self-correct on the next call. This crate builds those
corrective message sequences for you.

It is deliberately small and transport-agnostic: it **does not make any HTTP
calls** and has no async runtime. You bring your own HTTP client (`reqwest`,
`ureq`, the official SDKs, etc.); this crate just assembles the messages and
tracks attempt/error state. Its only dependency is [`serde_json`].

## What it does

- Appends a corrective user message (containing the validation error) to an
  existing conversation via [`RetryBuilder`].
- Lets you customize the correction prompt with a `{error}` placeholder.
- Tracks attempt counts and remaining attempts so you can cap retries.
- Records the error from each failed attempt via [`RetrySession`].
- Models the outcome of a structured-output attempt with [`RetryResult`].

## Install

Add it to your `Cargo.toml`:

```toml
[dependencies]
llm-structured-retry = "0.1"
serde_json = "1"
```

Or with cargo:

```sh
cargo add llm-structured-retry serde_json
```

## Usage

### Build a single correction sequence

```rust
use llm_structured_retry::RetryBuilder;
use serde_json::json;

let messages = vec![
    json!({"role": "user", "content": "Return JSON with a name field."}),
    json!({"role": "assistant", "content": "Sure! {name: Alice}"}),
];

let rb = RetryBuilder::new(messages, "invalid JSON: missing quotes around key");
let retry_messages = rb.build_messages();

// Original 2 messages + 1 appended correction prompt.
assert_eq!(retry_messages.len(), 3);
assert_eq!(retry_messages[2]["role"], "user");
```

### A full retry loop

`build_messages` only appends the correction; you own the loop. A typical flow:
call the model, validate, and on failure feed the error back in until the model
succeeds or you run out of attempts.

```rust
use llm_structured_retry::{RetryBuilder, RetryResult, RetrySession};
use serde_json::{json, Value};

// Stand-ins for your real HTTP client and schema validator.
fn call_llm(_messages: &[Value]) -> String {
    // pretend the model finally returns valid JSON
    "{\"name\": \"Alice\"}".to_string()
}
fn validate(raw: &str) -> Result<Value, String> {
    serde_json::from_str(raw).map_err(|e| e.to_string())
}

let mut session = RetrySession::new(3);
let mut messages = vec![json!({"role": "user", "content": "Return JSON with a name."})];
let mut result = RetryResult::Pending;

while !session.is_exhausted() {
    let raw = call_llm(&messages);
    match validate(&raw) {
        Ok(value) => {
            result = RetryResult::Success(value);
            break;
        }
        Err(err) => {
            session.record_failure(err.clone());
            // Keep the model's bad answer in context, then append a correction.
            messages.push(json!({"role": "assistant", "content": raw}));
            messages = RetryBuilder::new(messages, err).build_messages();
        }
    }
}

if !result.is_success() && session.is_exhausted() {
    result = RetryResult::MaxAttemptsReached;
}

assert!(result.is_success());
assert_eq!(result.value(), Some(&json!({"name": "Alice"})));
```

### Custom correction prompt

The template's `{error}` placeholder is replaced with the error message:

```rust
use llm_structured_retry::RetryBuilder;

let rb = RetryBuilder::new(vec![], "expected an integer for `age`")
    .correction_template("Validation failed: {error}\nReturn ONLY valid JSON.");

assert_eq!(
    rb.correction_prompt(),
    "Validation failed: expected an integer for `age`\nReturn ONLY valid JSON.",
);
```

## API overview

### `RetryBuilder`

Assembles the corrective message sequence for one retry.

| Method | Description |
| --- | --- |
| `new(messages, error)` | Create a builder from the conversation so far and the error. |
| `correction_template(t)` | Override the template (use `{error}` as the placeholder). |
| `max_attempts(n)` | Set the maximum attempts (default `3`). |
| `attempt(n)` | Set the current 1-based attempt number (default `1`). |
| `correction_prompt() -> String` | Render the correction prompt. |
| `build_messages() -> Vec<Value>` | Original messages plus one appended correction. |
| `is_exhausted() -> bool` | `true` once the current attempt exceeds `max_attempts`. |
| `remaining_attempts() -> u32` | Attempts left (saturates at `0`). |
| `attempt_number()` / `max_attempts_allowed()` | Read the current state. |
| `next_attempt()` | Advance to the next attempt; `None` when exhausted. |
| `next_with_messages(msgs)` | Advance and replace the conversation history. |

### `RetrySession`

Tracks attempt counts and the error from each failed attempt.

| Method | Description |
| --- | --- |
| `new(max_attempts)` | Create a session. |
| `record_failure(error)` | Record a failure and increment the counter. |
| `is_exhausted() -> bool` | `true` once attempts reach `max_attempts`. |
| `remaining() -> u32` | Attempts left (saturates at `0`). |
| `failures() -> &[String]` | All recorded errors, oldest first. |
| `last_failure() -> Option<&str>` | The most recent error. |
| `attempts_used() -> u32` | How many attempts have been recorded. |

### `RetryResult`

The outcome of a structured-output attempt: `Success(Value)`,
`MaxAttemptsReached`, or `Pending`. Helpers: `is_success()`, `value()`,
`into_value()`.

## Development

```sh
cargo build
cargo test            # unit tests, integration tests, and doctests
cargo fmt --check
cargo clippy --all-targets -- -D warnings
```

## License

Licensed under the [MIT License](https://opensource.org/licenses/MIT).

[`serde_json`]: https://docs.rs/serde_json
[`RetryBuilder`]: https://docs.rs/llm-structured-retry/latest/llm_structured_retry/struct.RetryBuilder.html
[`RetrySession`]: https://docs.rs/llm-structured-retry/latest/llm_structured_retry/struct.RetrySession.html
[`RetryResult`]: https://docs.rs/llm-structured-retry/latest/llm_structured_retry/enum.RetryResult.html
