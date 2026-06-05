# llm-structured-retry

Build retry message sequences for failed LLM outputs.

When an LLM returns malformed or invalid output (for example, broken JSON when
you asked for structured data), the simplest recovery strategy is to inject the
validation error back into the conversation as a follow-up user message and ask
the model to try again. This crate builds those corrective message sequences.

It is deliberately transport-agnostic: it **does not make any HTTP calls**. You
bring your own HTTP client and LLM provider — this crate only constructs the
`messages` array you send on the retry.

## Features

- `RetryBuilder` — takes the conversation so far plus the error message and
  produces the original messages with a correction prompt appended.
- Customizable correction template (with `{error}` substitution).
- Attempt accounting: `max_attempts`, `remaining_attempts`, `is_exhausted`,
  and `next_attempt` / `next_with_messages` to advance a retry loop.
- `RetrySession` — tracks failures and attempts used across a multi-attempt run.

## Installation

Add the crate to your `Cargo.toml`:

```toml
[dependencies]
llm-structured-retry = "0.1"
serde_json = "1"
```

## Usage

### Build a single corrective message sequence

```rust
use llm_structured_retry::RetryBuilder;
use serde_json::json;

let messages = vec![
    json!({"role": "user", "content": "Return JSON with a name field."}),
    json!({"role": "assistant", "content": "Sure! {name: Alice}"}),
];

let rb = RetryBuilder::new(messages, "invalid JSON: missing quotes around key");
let retry_msgs = rb.build_messages();

// original 2 messages + 1 correction prompt
assert_eq!(retry_msgs.len(), 3);

// Send `retry_msgs` to your LLM provider with your own HTTP client.
```

### Customize the correction prompt

```rust
use llm_structured_retry::RetryBuilder;

let rb = RetryBuilder::new(vec![], "missing field `email`")
    .correction_template("Fix this and return valid JSON: {error}");

assert_eq!(rb.correction_prompt(), "Fix this and return valid JSON: missing field `email`");
```

### Drive a retry loop with attempt accounting

```rust
use llm_structured_retry::RetryBuilder;

let mut builder = Some(
    RetryBuilder::new(vec![], "first error").max_attempts(3).attempt(1),
);

while let Some(rb) = builder {
    if rb.is_exhausted() {
        break;
    }

    let _messages = rb.build_messages();
    // ... call your LLM with `_messages`, validate the response ...
    // on failure, advance to the next attempt:
    builder = rb.next_attempt();
}
```

### Track a session

```rust
use llm_structured_retry::RetrySession;

let mut session = RetrySession::new(3);
session.record_failure("invalid JSON");
session.record_failure("missing field");

assert_eq!(session.attempts_used(), 2);
assert_eq!(session.failures().len(), 2);
assert!(!session.is_exhausted());
```

## Tech stack

- **Language:** Rust (edition 2021)
- **Dependencies:** [`serde_json`](https://crates.io/crates/serde_json) for the
  JSON message values.

## Development

```sh
cargo build
cargo test
```

## License

Licensed under the [MIT License](LICENSE).
