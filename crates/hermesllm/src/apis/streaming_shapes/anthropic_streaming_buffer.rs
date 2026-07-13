use crate::apis::anthropic::{
    MessagesMessageDelta, MessagesStopReason, MessagesStreamEvent, MessagesUsage,
};
use crate::apis::streaming_shapes::sse::{SseEvent, SseStreamBufferTrait};
use crate::providers::streaming_response::ProviderStreamResponseType;
use log::warn;
use std::collections::HashSet;

/// SSE Stream Buffer for Anthropic Messages API streaming.
///
/// This buffer manages the wire format for Anthropic Messages API streaming,
/// handling the specific event sequencing requirements:
/// - MessageStart → ContentBlockStart → ContentBlockDelta(s) → ContentBlockStop → MessageDelta → MessageStop
///
/// When converting from OpenAI to Anthropic format, this buffer injects the required
/// ContentBlockStart and ContentBlockStop events to maintain proper Anthropic protocol.
///
/// Guarantees (Anthropic Messages API contract):
/// 1. `message_stop` is never emitted unless a matching `message_start` was emitted first.
/// 2. `message_stop` is emitted at most once per stream (no double-close).
/// 3. If upstream terminates with no content (empty/filtered/errored response), a
///    minimal but well-formed envelope is synthesized so the client's state machine
///    stays consistent.
pub struct AnthropicMessagesStreamBuffer {
    /// Buffered SSE events ready to be written to wire
    buffered_events: Vec<SseEvent>,

    /// Track if we've emitted a message_start event
    message_started: bool,

    /// Track if we've emitted a terminal message_stop event (for idempotency /
    /// double-close protection).
    message_stopped: bool,

    /// Track content block indices that have received ContentBlockStart events
    content_block_start_indices: HashSet<i32>,

    /// Index of the currently-open content block (if any). A block stays open
    /// until we see a `content_block_start` for a *different* index, or a
    /// terminal `message_delta` / `message_stop`, at which point we inject the
    /// matching `content_block_stop`. Replaces the previous single-block
    /// `needs_content_block_stop` flag so multi-block streams (e.g. a thinking
    /// block followed by a text block, from the Responses API) stay balanced.
    open_block_index: Option<i32>,

    /// Track if we've seen a MessageDelta (so we need to send MessageStop at the end)
    seen_message_delta: bool,

    /// Track whether a `tool_use` block was streamed. Some upstreams (Codex)
    /// report an empty `response.completed.output`, which would otherwise map to
    /// `end_turn`; if we actually streamed a tool call we rewrite the terminal
    /// stop reason to `tool_use`.
    saw_tool_use: bool,

    /// Model name to use when generating message_start events
    model: Option<String>,
}

impl Default for AnthropicMessagesStreamBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl AnthropicMessagesStreamBuffer {
    pub fn new() -> Self {
        Self {
            buffered_events: Vec::new(),
            message_started: false,
            message_stopped: false,
            content_block_start_indices: HashSet::new(),
            open_block_index: None,
            seen_message_delta: false,
            saw_tool_use: false,
            model: None,
        }
    }

    /// Inject a `message_start` event into the buffer if one hasn't been emitted yet.
    /// This is the single source of truth for opening a message — every handler
    /// that can legitimately be the first event on the wire must call this before
    /// pushing its own event.
    fn ensure_message_started(&mut self) {
        if self.message_started {
            return;
        }
        let model = self.model.as_deref().unwrap_or("unknown");
        let message_start = AnthropicMessagesStreamBuffer::create_message_start_event(model);
        self.buffered_events.push(message_start);
        self.message_started = true;
    }

    /// Inject a synthetic `message_delta` with `end_turn` / zero usage.
    /// Used when we must close a message but upstream never produced a terminal
    /// event (e.g. `[DONE]` arrives with no prior `finish_reason`).
    fn push_synthetic_message_delta(&mut self) {
        let event = MessagesStreamEvent::MessageDelta {
            delta: MessagesMessageDelta {
                stop_reason: MessagesStopReason::EndTurn,
                stop_sequence: None,
            },
            usage: MessagesUsage {
                input_tokens: 0,
                output_tokens: 0,
                cache_creation_input_tokens: None,
                cache_read_input_tokens: None,
            },
        };
        let sse_string: String = event.clone().into();
        self.buffered_events.push(SseEvent {
            data: None,
            event: Some("message_delta".to_string()),
            raw_line: sse_string.clone(),
            sse_transformed_lines: sse_string,
            provider_stream_response: Some(ProviderStreamResponseType::MessagesStreamEvent(event)),
        });
        self.seen_message_delta = true;
    }

    /// Inject a `message_stop` event into the buffer, marking the stream as closed.
    /// Idempotent — subsequent calls are no-ops.
    fn push_message_stop(&mut self) {
        if self.message_stopped {
            return;
        }
        let message_stop = MessagesStreamEvent::MessageStop;
        let sse_string: String = message_stop.into();
        self.buffered_events.push(SseEvent {
            data: None,
            event: Some("message_stop".to_string()),
            raw_line: sse_string.clone(),
            sse_transformed_lines: sse_string,
            provider_stream_response: None,
        });
        self.message_stopped = true;
        self.seen_message_delta = false;
    }

    /// Check if a content_block_start event has been sent for the given index
    fn has_content_block_start_been_sent(&self, index: i32) -> bool {
        self.content_block_start_indices.contains(&index)
    }

    /// Mark that a content_block_start event has been sent for the given index
    fn set_content_block_start_sent(&mut self, index: i32) {
        self.content_block_start_indices.insert(index);
    }

    /// Helper to create and format a Text ContentBlockStart SSE event for the
    /// given block index. Used for the injected-start path (a delta arrives with
    /// no explicit start); explicit thinking/tool starts come from the transform.
    fn create_content_block_start_event(index: i32) -> SseEvent {
        let content_block_start = MessagesStreamEvent::ContentBlockStart {
            index: index.max(0) as u32,
            content_block: crate::apis::anthropic::MessagesContentBlock::Text {
                text: String::new(),
                cache_control: None,
            },
        };
        let sse_string: String = content_block_start.into();

        SseEvent {
            data: None,
            event: Some("content_block_start".to_string()),
            raw_line: sse_string.clone(),
            sse_transformed_lines: sse_string,
            provider_stream_response: None,
        }
    }

    /// Build a `message_delta` SseEvent from an explicit stop reason and usage.
    fn build_message_delta_event(
        stop_reason: MessagesStopReason,
        usage: MessagesUsage,
    ) -> SseEvent {
        let event = MessagesStreamEvent::MessageDelta {
            delta: MessagesMessageDelta {
                stop_reason,
                stop_sequence: None,
            },
            usage,
        };
        let sse_string: String = event.clone().into();
        SseEvent {
            data: None,
            event: Some("message_delta".to_string()),
            raw_line: sse_string.clone(),
            sse_transformed_lines: sse_string,
            provider_stream_response: Some(ProviderStreamResponseType::MessagesStreamEvent(event)),
        }
    }

    /// If a block is open at a different index than `next_index`, inject its
    /// `content_block_stop` and clear the open-block tracker. This keeps
    /// content_block_start/stop pairs balanced when the stream moves from one
    /// block to the next (e.g. thinking -> text -> tool_use).
    fn close_open_block_for_new_index(&mut self, next_index: i32) {
        if let Some(open) = self.open_block_index {
            if open != next_index {
                let stop = AnthropicMessagesStreamBuffer::create_content_block_stop_event(open);
                self.buffered_events.push(stop);
                self.open_block_index = None;
            }
        }
    }

    /// Helper to create and format a MessageStart SSE event
    fn create_message_start_event(model: &str) -> SseEvent {
        let message_start = MessagesStreamEvent::MessageStart {
            message: crate::apis::anthropic::MessagesStreamMessage {
                id: format!("msg_{}", uuid::Uuid::new_v4().to_string().replace("-", "")),
                obj_type: "message".to_string(),
                role: crate::apis::anthropic::MessagesRole::Assistant,
                content: vec![],
                model: model.to_string(),
                stop_reason: None,
                stop_sequence: None,
                usage: crate::apis::anthropic::MessagesUsage {
                    input_tokens: 0,
                    output_tokens: 0,
                    cache_creation_input_tokens: None,
                    cache_read_input_tokens: None,
                },
            },
        };
        let sse_string: String = message_start.into();

        SseEvent {
            data: None,
            event: Some("message_start".to_string()),
            raw_line: sse_string.clone(),
            sse_transformed_lines: sse_string,
            provider_stream_response: None,
        }
    }

    /// Helper to create and format a ContentBlockStop SSE event for the given index
    fn create_content_block_stop_event(index: i32) -> SseEvent {
        let content_block_stop = MessagesStreamEvent::ContentBlockStop {
            index: index.max(0) as u32,
        };
        let sse_string: String = content_block_stop.into();

        SseEvent {
            data: None,
            event: Some("content_block_stop".to_string()),
            raw_line: sse_string.clone(),
            sse_transformed_lines: sse_string,
            provider_stream_response: None,
        }
    }
}

impl SseStreamBufferTrait for AnthropicMessagesStreamBuffer {
    fn add_transformed_event(&mut self, event: SseEvent) {
        // Skip ping messages
        if event.should_skip() {
            return;
        }

        // FIRST: Try to extract model name from the raw event data before transformation
        // The provider_stream_response has already been transformed to Anthropic format,
        // so we need to extract the model from the original raw data if available
        if self.model.is_none() {
            if let Some(data) = &event.data {
                // Try to parse as JSON and extract model field
                if let Ok(json) = serde_json::from_str::<serde_json::Value>(data) {
                    if let Some(model) = json.get("model").and_then(|m| m.as_str()) {
                        self.model = Some(model.to_string());
                    }
                }
            }
        }

        // Drop `Ping` events (lifecycle no-ops from upstreams such as the
        // Responses API). Done after model extraction above so a lifecycle event
        // that carries the model name (e.g. `response.created`) can still seed it.
        if matches!(
            &event.provider_stream_response,
            Some(ProviderStreamResponseType::MessagesStreamEvent(
                MessagesStreamEvent::Ping
            ))
        ) {
            return;
        }

        // Drop upstream standalone `event: <type>` lines that carry no data
        // payload (Responses upstreams emit one before every data line). For
        // cross-API transforms the event name is already encoded in the
        // transformed data frame, so a bare event line would be noise.
        if event.is_event_only() && event.provider_stream_response.is_none() {
            return;
        }

        // Match directly on the provider response type to handle event processing
        // We match on a reference first to determine the type, then move the event
        match &event.provider_stream_response {
            Some(ProviderStreamResponseType::MessagesStreamEvent(evt)) => {
                // If the message has already been closed, drop any trailing events
                // to avoid emitting data after `message_stop` (protocol violation).
                // This typically indicates a duplicate `[DONE]` from upstream or a
                // replay of previously-buffered bytes — worth surfacing so we can
                // spot misbehaving providers.
                if self.message_stopped {
                    warn!(
                        "anthropic stream buffer: dropping event after message_stop (variant={})",
                        match evt {
                            MessagesStreamEvent::MessageStart { .. } => "message_start",
                            MessagesStreamEvent::ContentBlockStart { .. } => "content_block_start",
                            MessagesStreamEvent::ContentBlockDelta { .. } => "content_block_delta",
                            MessagesStreamEvent::ContentBlockStop { .. } => "content_block_stop",
                            MessagesStreamEvent::MessageDelta { .. } => "message_delta",
                            MessagesStreamEvent::MessageStop => "message_stop",
                            MessagesStreamEvent::Ping => "ping",
                        }
                    );
                    return;
                }

                match evt {
                    MessagesStreamEvent::MessageStart { .. } => {
                        // Add the message_start event
                        self.buffered_events.push(event);
                        self.message_started = true;
                    }
                    MessagesStreamEvent::ContentBlockStart {
                        index,
                        content_block,
                    } => {
                        let index = *index as i32;
                        // Remember whether this is a tool_use block before we move `event`.
                        let is_tool_use = matches!(
                            content_block,
                            crate::apis::anthropic::MessagesContentBlock::ToolUse { .. }
                        );
                        self.ensure_message_started();

                        // Close any block still open at a different index so pairs stay balanced.
                        self.close_open_block_for_new_index(index);

                        // Add the content_block_start event (thinking / text / tool_use).
                        self.buffered_events.push(event);
                        self.set_content_block_start_sent(index);
                        self.open_block_index = Some(index);
                        if is_tool_use {
                            self.saw_tool_use = true;
                        }
                    }
                    MessagesStreamEvent::ContentBlockDelta { index, .. } => {
                        let index = *index as i32;
                        self.ensure_message_started();

                        // Check if ContentBlockStart was sent for this index
                        if !self.has_content_block_start_been_sent(index) {
                            // A delta arrived with no explicit start for this index.
                            // Close any block open at a different index, then inject
                            // a Text start (the injected-start path is Text-only).
                            self.close_open_block_for_new_index(index);
                            let content_block_start =
                                AnthropicMessagesStreamBuffer::create_content_block_start_event(
                                    index,
                                );
                            self.buffered_events.push(content_block_start);
                            self.set_content_block_start_sent(index);
                            self.open_block_index = Some(index);
                        }

                        // Content deltas are between ContentBlockStart and ContentBlockStop
                        self.buffered_events.push(event);
                    }
                    MessagesStreamEvent::MessageDelta { delta, usage } => {
                        // `message_delta` is only meaningful inside an open message.
                        // Upstream can send it with no prior content (empty completion,
                        // content filter, etc.), so we must open a message first.
                        self.ensure_message_started();

                        // Inject ContentBlockStop for the still-open block, if any.
                        if let Some(open) = self.open_block_index.take() {
                            let content_block_stop =
                                AnthropicMessagesStreamBuffer::create_content_block_stop_event(
                                    open,
                                );
                            self.buffered_events.push(content_block_stop);
                        }

                        // If we streamed a tool_use block but upstream reports
                        // `end_turn` (e.g. empty `response.completed.output`),
                        // rewrite the terminal stop reason to `tool_use`.
                        let mut stop_reason = delta.stop_reason.clone();
                        if stop_reason == MessagesStopReason::EndTurn && self.saw_tool_use {
                            stop_reason = MessagesStopReason::ToolUse;
                        }
                        let usage = usage.clone();

                        // Check if the last event was also a MessageDelta - if so, merge them
                        // This handles Bedrock's split of stop_reason (MessageStop) and usage (Metadata)
                        if let Some(last_event) = self.buffered_events.last_mut() {
                            if let Some(ProviderStreamResponseType::MessagesStreamEvent(
                                MessagesStreamEvent::MessageDelta {
                                    usage: last_usage, ..
                                },
                            )) = &mut last_event.provider_stream_response
                            {
                                // Merge: take stop_reason from first, usage from second (if non-zero)
                                if usage.input_tokens > 0 || usage.output_tokens > 0 {
                                    *last_usage = usage;
                                }
                                // Mark that we've seen MessageDelta (need to send MessageStop later)
                                self.seen_message_delta = true;
                                // Don't push the new event, we've merged it
                                return;
                            }
                        }

                        // No previous MessageDelta to merge with. Push a freshly
                        // built event so any stop_reason rewrite is reflected on the wire.
                        self.buffered_events.push(
                            AnthropicMessagesStreamBuffer::build_message_delta_event(
                                stop_reason,
                                usage,
                            ),
                        );
                        self.seen_message_delta = true;
                    }
                    MessagesStreamEvent::ContentBlockStop { index } => {
                        // ContentBlockStop received from upstream (e.g., Bedrock)
                        let index = *index as i32;
                        self.ensure_message_started();
                        // Upstream closed the block itself; clear tracking so we
                        // don't inject a duplicate stop for it later.
                        if self.open_block_index == Some(index) {
                            self.open_block_index = None;
                        }
                        self.buffered_events.push(event);
                    }
                    MessagesStreamEvent::MessageStop => {
                        // MessageStop received from upstream (e.g., OpenAI via [DONE]).
                        //
                        // The Anthropic protocol requires the full envelope
                        //   message_start → [content blocks] → message_delta → message_stop
                        // so we must not emit a bare `message_stop`. Synthesize whatever
                        // is missing to keep the client's state machine consistent.
                        self.ensure_message_started();

                        if let Some(open) = self.open_block_index.take() {
                            let content_block_stop =
                                AnthropicMessagesStreamBuffer::create_content_block_stop_event(
                                    open,
                                );
                            self.buffered_events.push(content_block_stop);
                        }

                        // If no message_delta has been emitted yet (empty/filtered upstream
                        // response), synthesize a minimal one carrying `end_turn`.
                        if !self.seen_message_delta {
                            // If we also never opened a content block, open and close one
                            // so clients that expect at least one block are happy.
                            if self.content_block_start_indices.is_empty() {
                                let content_block_start =
                                    AnthropicMessagesStreamBuffer::create_content_block_start_event(
                                        0,
                                    );
                                self.buffered_events.push(content_block_start);
                                self.set_content_block_start_sent(0);
                                let content_block_stop =
                                    AnthropicMessagesStreamBuffer::create_content_block_stop_event(
                                        0,
                                    );
                                self.buffered_events.push(content_block_stop);
                            }
                            self.push_synthetic_message_delta();
                        }

                        // Push the upstream-provided message_stop and mark closed.
                        // `push_message_stop` is idempotent but we want to reuse the
                        // original SseEvent so raw passthrough semantics are preserved.
                        self.buffered_events.push(event);
                        self.message_stopped = true;
                        self.seen_message_delta = false;
                    }
                    _ => {
                        // Other Anthropic event types (Ping, etc.), just accumulate
                        self.buffered_events.push(event);
                    }
                }
            }
            _ => {
                // Non-Anthropic events or events without provider_stream_response, just accumulate
                self.buffered_events.push(event);
            }
        }
    }

    fn to_bytes(&mut self) -> Vec<u8> {
        // Convert all accumulated events to bytes and clear buffer.
        //
        // NOTE: We do NOT inject ContentBlockStop here because it's injected when we see MessageDelta
        // or MessageStop. Injecting it here causes premature ContentBlockStop in the middle of streaming.
        //
        // Inject a synthetic `message_stop` only when:
        //   1. A `message_delta` has been seen (otherwise we'd violate the Anthropic
        //      protocol by emitting `message_stop` without a preceding `message_delta`), AND
        //   2. We haven't already emitted `message_stop` (either synthetic from a
        //      previous flush, or real from an upstream `[DONE]`).
        //
        // Without the `!message_stopped` guard, a stream whose `finish_reason` chunk
        // and `[DONE]` marker land in separate HTTP body chunks would receive two
        // `message_stop` events, triggering Claude Code's "Received message_stop
        // without a current message" error.
        if self.seen_message_delta && !self.message_stopped {
            self.push_message_stop();
        }

        let mut buffer = Vec::new();
        for event in self.buffered_events.drain(..) {
            let event_bytes: Vec<u8> = event.into();
            buffer.extend_from_slice(&event_bytes);
        }
        buffer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::apis::anthropic::AnthropicApi;
    use crate::apis::openai::OpenAIApi;
    use crate::apis::streaming_shapes::sse::SseStreamIter;
    use crate::clients::{SupportedAPIsFromClient, SupportedUpstreamAPIs};

    #[test]
    fn test_openai_to_anthropic_complete_transformation() {
        // OpenAI ChatCompletions input that will be transformed to Anthropic Messages API
        let raw_input = r#"data: {"id":"chatcmpl-123","object":"chat.completion.chunk","created":1234567890,"model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant","content":"Hello"},"finish_reason":null}]}

data: {"id":"chatcmpl-123","object":"chat.completion.chunk","created":1234567890,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":" world"},"finish_reason":null}]}

data: {"id":"chatcmpl-123","object":"chat.completion.chunk","created":1234567890,"model":"gpt-4o","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]"#;

        println!("\n{}", "=".repeat(80));
        println!("TEST 1: OpenAI → Anthropic Messages API Complete Transformation");
        println!("{}", "=".repeat(80));
        println!("\nRAW INPUT (OpenAI ChatCompletions):");
        println!("{}", "-".repeat(80));
        println!("{}", raw_input);

        // Setup API configuration for transformation (client wants Anthropic, upstream is OpenAI)
        let client_api = SupportedAPIsFromClient::AnthropicMessagesAPI(AnthropicApi::Messages);
        let upstream_api = SupportedUpstreamAPIs::OpenAIChatCompletions(OpenAIApi::ChatCompletions);

        // Parse events and apply transformation
        let stream_iter = SseStreamIter::try_from(raw_input.as_bytes()).unwrap();
        let mut buffer = AnthropicMessagesStreamBuffer::new();

        for raw_event in stream_iter {
            let transformed_event =
                SseEvent::try_from((raw_event, &client_api, &upstream_api)).unwrap();
            buffer.add_transformed_event(transformed_event);
        }

        let output_bytes = buffer.to_bytes();
        let output = String::from_utf8_lossy(&output_bytes);

        println!("\nTRANSFORMED OUTPUT (Anthropic Messages API):");
        println!("{}", "-".repeat(80));
        println!("{}", output);

        // Assertions
        assert!(!output_bytes.is_empty(), "Should have output");
        assert!(
            output.contains("event: message_start"),
            "Should have message_start"
        );
        assert!(
            output.contains("event: content_block_start"),
            "Should have content_block_start (injected)"
        );

        let delta_count = output.matches("event: content_block_delta").count();
        assert_eq!(
            delta_count, 2,
            "Should have exactly 2 content_block_delta events"
        );

        // Verify both pieces of content are present
        assert!(
            output.contains("\"text\":\"Hello\""),
            "Should have first content delta 'Hello'"
        );
        assert!(
            output.contains("\"text\":\" world\""),
            "Should have second content delta ' world'"
        );

        assert!(
            output.contains("event: content_block_stop"),
            "Should have content_block_stop (injected)"
        );
        assert!(
            output.contains("event: message_delta"),
            "Should have message_delta"
        );
        assert!(
            output.contains("event: message_stop"),
            "Should have message_stop"
        );

        println!("\nVALIDATION SUMMARY:");
        println!("{}", "-".repeat(80));
        println!("✓ Complete transformation: OpenAI ChatCompletions → Anthropic Messages API");
        println!(
            "✓ Injected lifecycle events: message_start, content_block_start, content_block_stop"
        );
        println!(
            "✓ Content deltas: {} events (BOTH 'Hello' and ' world' preserved!)",
            delta_count
        );
        println!("✓ Complete stream with message_stop");
        println!("✓ Proper Anthropic protocol sequencing\n");
    }

    #[test]
    fn test_openai_to_anthropic_partial_transformation() {
        // Partial OpenAI ChatCompletions stream - no [DONE]
        let raw_input = r#"data: {"id":"chatcmpl-456","object":"chat.completion.chunk","created":1234567890,"model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant","content":"The weather"},"finish_reason":null}]}

data: {"id":"chatcmpl-456","object":"chat.completion.chunk","created":1234567890,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":" in San Francisco"},"finish_reason":null}]}

data: {"id":"chatcmpl-456","object":"chat.completion.chunk","created":1234567890,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":" is"},"finish_reason":null}]}"#;

        println!("\n{}", "=".repeat(80));
        println!("TEST 2: OpenAI → Anthropic Partial Transformation (NO [DONE])");
        println!("{}", "=".repeat(80));
        println!("\nRAW INPUT (OpenAI ChatCompletions - NO [DONE]):");
        println!("{}", "-".repeat(80));
        println!("{}", raw_input);

        // Setup API configuration for transformation
        let client_api = SupportedAPIsFromClient::AnthropicMessagesAPI(AnthropicApi::Messages);
        let upstream_api = SupportedUpstreamAPIs::OpenAIChatCompletions(OpenAIApi::ChatCompletions);

        // Parse and transform events
        let stream_iter = SseStreamIter::try_from(raw_input.as_bytes()).unwrap();
        let mut buffer = AnthropicMessagesStreamBuffer::new();

        for raw_event in stream_iter {
            let transformed_event =
                SseEvent::try_from((raw_event, &client_api, &upstream_api)).unwrap();
            buffer.add_transformed_event(transformed_event);
        }

        let output_bytes = buffer.to_bytes();
        let output = String::from_utf8_lossy(&output_bytes);

        println!("\nTRANSFORMED OUTPUT (Anthropic Messages API):");
        println!("{}", "-".repeat(80));
        println!("{}", output);

        // Assertions
        assert!(!output_bytes.is_empty(), "Should have output");
        assert!(
            output.contains("event: message_start"),
            "Should have message_start"
        );
        assert!(
            output.contains("event: content_block_start"),
            "Should have content_block_start (injected)"
        );

        let delta_count = output.matches("event: content_block_delta").count();
        assert_eq!(
            delta_count, 3,
            "Should have exactly 3 content_block_delta events"
        );

        // Verify all three pieces of content are present
        assert!(
            output.contains("\"text\":\"The weather\""),
            "Should have first content delta"
        );
        assert!(
            output.contains("\"text\":\" in San Francisco\""),
            "Should have second content delta"
        );
        assert!(
            output.contains("\"text\":\" is\""),
            "Should have third content delta"
        );

        // For partial streams (no finish_reason, no [DONE]), we do NOT inject content_block_stop
        // because the stream may continue. This is correct behavior - only inject lifecycle events
        // when we have explicit signals from upstream (finish_reason, [DONE], etc.)
        assert!(
            !output.contains("event: content_block_stop"),
            "Should NOT have content_block_stop for partial stream"
        );

        // Should NOT have completion events
        assert!(
            !output.contains("event: message_delta"),
            "Should NOT have message_delta"
        );
        assert!(
            !output.contains("event: message_stop"),
            "Should NOT have message_stop"
        );

        println!("\nVALIDATION SUMMARY:");
        println!("{}", "-".repeat(80));
        println!("✓ Partial transformation: OpenAI → Anthropic (stream interrupted)");
        println!("✓ Injected: message_start, content_block_start at beginning");
        println!(
            "✓ Incremental deltas: {} events (ALL content preserved!)",
            delta_count
        );
        println!("✓ NO completion events (partial stream, no [DONE])");
        println!("✓ Buffer maintains Anthropic protocol for active streams\n");
    }

    #[test]
    fn test_openai_tool_calling_to_anthropic_transformation() {
        // OpenAI ChatCompletions tool calling stream
        let raw_input = r#"data: {"id":"chatcmpl-Cgx6pZPBgfLcMqfT0ILIH2mID2zWQ","object":"chat.completion.chunk","created":1764353027,"model":"gpt-4o-2024-08-06","service_tier":"default","system_fingerprint":"fp_7eeb46f068","choices":[{"index":0,"delta":{"role":"assistant","content":null,"tool_calls":[{"index":0,"id":"call_2Uzw0AEZQeOex2CP2TKjcLKc","type":"function","function":{"name":"get_weather","arguments":""}}],"refusal":null},"logprobs":null,"finish_reason":null}],"obfuscation":"uSpCcO"}

data: {"id":"chatcmpl-Cgx6pZPBgfLcMqfT0ILIH2mID2zWQ","object":"chat.completion.chunk","created":1764353027,"model":"gpt-4o-2024-08-06","service_tier":"default","system_fingerprint":"fp_7eeb46f068","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\""}}]},"logprobs":null,"finish_reason":null}],"obfuscation":""}

data: {"id":"chatcmpl-Cgx6pZPBgfLcMqfT0ILIH2mID2zWQ","object":"chat.completion.chunk","created":1764353027,"model":"gpt-4o-2024-08-06","service_tier":"default","system_fingerprint":"fp_7eeb46f068","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"location"}}]},"logprobs":null,"finish_reason":null}],"obfuscation":"24WSqt08jtf"}

data: {"id":"chatcmpl-Cgx6pZPBgfLcMqfT0ILIH2mID2zWQ","object":"chat.completion.chunk","created":1764353027,"model":"gpt-4o-2024-08-06","service_tier":"default","system_fingerprint":"fp_7eeb46f068","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\":\""}}]},"logprobs":null,"finish_reason":null}],"obfuscation":"6CleV8twTxkKYg"}

data: {"id":"chatcmpl-Cgx6pZPBgfLcMqfT0ILIH2mID2zWQ","object":"chat.completion.chunk","created":1764353027,"model":"gpt-4o-2024-08-06","service_tier":"default","system_fingerprint":"fp_7eeb46f068","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"San"}}]},"logprobs":null,"finish_reason":null}],"obfuscation":""}

data: {"id":"chatcmpl-Cgx6pZPBgfLcMqfT0ILIH2mID2zWQ","object":"chat.completion.chunk","created":1764353027,"model":"gpt-4o-2024-08-06","service_tier":"default","system_fingerprint":"fp_7eeb46f068","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":" Francisco"}}]},"logprobs":null,"finish_reason":null}],"obfuscation":"1XLz89l3v"}

data: {"id":"chatcmpl-Cgx6pZPBgfLcMqfT0ILIH2mID2zWQ","object":"chat.completion.chunk","created":1764353027,"model":"gpt-4o-2024-08-06","service_tier":"default","system_fingerprint":"fp_7eeb46f068","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":","}}]},"logprobs":null,"finish_reason":null}],"obfuscation":"sh"}

data: {"id":"chatcmpl-Cgx6pZPBgfLcMqfT0ILIH2mID2zWQ","object":"chat.completion.chunk","created":1764353027,"model":"gpt-4o-2024-08-06","service_tier":"default","system_fingerprint":"fp_7eeb46f068","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":" CA"}}]},"logprobs":null,"finish_reason":null}],"obfuscation":""}

data: {"id":"chatcmpl-Cgx6pZPBgfLcMqfT0ILIH2mID2zWQ","object":"chat.completion.chunk","created":1764353027,"model":"gpt-4o-2024-08-06","service_tier":"default","system_fingerprint":"fp_7eeb46f068","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"}"}}]},"logprobs":null,"finish_reason":null}],"obfuscation":""}

data: {"id":"chatcmpl-Cgx6pZPBgfLcMqfT0ILIH2mID2zWQ","object":"chat.completion.chunk","created":1764353027,"model":"gpt-4o-2024-08-06","service_tier":"default","system_fingerprint":"fp_7eeb46f068","choices":[{"index":0,"delta":{},"logprobs":null,"finish_reason":"tool_calls"}],"obfuscation":"I"}

data: [DONE]"#;

        println!("\n{}", "=".repeat(80));
        println!("TEST 3: OpenAI Tool Calling → Anthropic Messages API Transformation");
        println!("{}", "=".repeat(80));
        println!("\nRAW INPUT (OpenAI ChatCompletions with Tool Calls):");
        println!("{}", "-".repeat(80));
        println!("{}", raw_input);

        // Setup API configuration for transformation
        let client_api = SupportedAPIsFromClient::AnthropicMessagesAPI(AnthropicApi::Messages);
        let upstream_api = SupportedUpstreamAPIs::OpenAIChatCompletions(OpenAIApi::ChatCompletions);

        // Parse and transform events
        let stream_iter = SseStreamIter::try_from(raw_input.as_bytes()).unwrap();
        let mut buffer = AnthropicMessagesStreamBuffer::new();

        for raw_event in stream_iter {
            let transformed_event =
                SseEvent::try_from((raw_event, &client_api, &upstream_api)).unwrap();
            buffer.add_transformed_event(transformed_event);
        }

        let output_bytes = buffer.to_bytes();
        let output = String::from_utf8_lossy(&output_bytes);

        println!("\nTRANSFORMED OUTPUT (Anthropic Messages API):");
        println!("{}", "-".repeat(80));
        println!("{}", output);

        // Assertions for tool calling transformation
        assert!(!output_bytes.is_empty(), "Should have output");

        // Should have lifecycle events (injected by buffer)
        assert!(
            output.contains("event: message_start"),
            "Should have message_start (injected)"
        );
        assert!(
            output.contains("event: content_block_start"),
            "Should have content_block_start"
        );
        assert!(
            output.contains("event: content_block_stop"),
            "Should have content_block_stop (injected)"
        );
        assert!(
            output.contains("event: message_delta"),
            "Should have message_delta"
        );
        assert!(
            output.contains("event: message_stop"),
            "Should have message_stop"
        );

        // Should have tool_use content block
        assert!(
            output.contains("\"type\":\"tool_use\""),
            "Should have tool_use type"
        );
        assert!(
            output.contains("\"name\":\"get_weather\""),
            "Should have correct function name"
        );
        assert!(
            output.contains("\"id\":\"call_2Uzw0AEZQeOex2CP2TKjcLKc\""),
            "Should have correct tool call ID"
        );

        // Count input_json_delta events - should match the number of argument chunks
        let delta_count = output.matches("event: content_block_delta").count();
        assert!(
            delta_count >= 8,
            "Should have at least 8 input_json_delta events"
        );

        // Verify argument deltas are present
        assert!(
            output.contains("\"type\":\"input_json_delta\""),
            "Should have input_json_delta type"
        );
        assert!(
            output.contains("\"partial_json\":"),
            "Should have partial_json field"
        );

        // Verify the accumulated arguments contain the location
        assert!(output.contains("San"), "Arguments should contain 'San'");
        assert!(
            output.contains("Francisco"),
            "Arguments should contain 'Francisco'"
        );
        assert!(output.contains("CA"), "Arguments should contain 'CA'");

        // Verify stop reason is tool_use
        assert!(
            output.contains("\"stop_reason\":\"tool_use\""),
            "Should have stop_reason as tool_use"
        );

        println!("\nVALIDATION SUMMARY:");
        println!("{}", "-".repeat(80));
        println!("✓ Complete tool calling transformation: OpenAI → Anthropic Messages API");
        println!("✓ Injected lifecycle: message_start, content_block_stop");
        println!("✓ Tool metadata: name='get_weather', id='call_2Uzw0AEZQeOex2CP2TKjcLKc'");
        println!("✓ Argument deltas: {} events", delta_count);
        println!("✓ Complete JSON arguments: '{{\"location\":\"San Francisco, CA\"}}'");
        println!("✓ Stop reason: tool_use");
        println!("✓ Proper Anthropic tool_use protocol\n");
    }

    /// Regression test for:
    ///   Claude Code CLI error: "Received message_stop without a current message"
    ///
    /// Reproduces the *double-close* scenario: OpenAI's final `finish_reason`
    /// chunk and the `[DONE]` marker arrive in **separate** HTTP body chunks, so
    /// `to_bytes()` is called between them. Before the fix, this produced two
    /// `message_stop` events on the wire (one synthetic, one from `[DONE]`).
    #[test]
    fn test_openai_to_anthropic_emits_single_message_stop_across_chunk_boundary() {
        let client_api = SupportedAPIsFromClient::AnthropicMessagesAPI(AnthropicApi::Messages);
        let upstream_api = SupportedUpstreamAPIs::OpenAIChatCompletions(OpenAIApi::ChatCompletions);
        let mut buffer = AnthropicMessagesStreamBuffer::new();

        // --- HTTP chunk 1: content + finish_reason (no [DONE] yet) -----------
        let chunk_1 = r#"data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant","content":"Hi"},"finish_reason":null}]}

data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"gpt-4o","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#;

        for raw in SseStreamIter::try_from(chunk_1.as_bytes()).unwrap() {
            let e = SseEvent::try_from((raw, &client_api, &upstream_api)).unwrap();
            buffer.add_transformed_event(e);
        }
        let out_1 = String::from_utf8(buffer.to_bytes()).unwrap();

        // --- HTTP chunk 2: just the [DONE] marker ----------------------------
        let chunk_2 = "data: [DONE]";
        for raw in SseStreamIter::try_from(chunk_2.as_bytes()).unwrap() {
            let e = SseEvent::try_from((raw, &client_api, &upstream_api)).unwrap();
            buffer.add_transformed_event(e);
        }
        let out_2 = String::from_utf8(buffer.to_bytes()).unwrap();

        let combined = format!("{}{}", out_1, out_2);
        let start_count = combined.matches("event: message_start").count();
        let stop_count = combined.matches("event: message_stop").count();

        assert_eq!(
            start_count, 1,
            "Must emit exactly one message_start across chunks, got {start_count}. Output:\n{combined}"
        );
        assert_eq!(
            stop_count, 1,
            "Must emit exactly one message_stop across chunks (no double-close), got {stop_count}. Output:\n{combined}"
        );
        // Every message_stop must be preceded by a message_start earlier in the stream.
        let start_pos = combined.find("event: message_start").unwrap();
        let stop_pos = combined.find("event: message_stop").unwrap();
        assert!(
            start_pos < stop_pos,
            "message_start must come before message_stop. Output:\n{combined}"
        );
    }

    /// Regression test for:
    ///   "Received message_stop without a current message" on empty upstream responses.
    ///
    /// OpenAI returns only `[DONE]` with no content deltas and no `finish_reason`
    /// (this happens with content filters, truncated upstream streams, and some
    /// 5xx recoveries). Before the fix, the buffer emitted a bare `message_stop`
    /// with no preceding `message_start`. After the fix, it synthesizes a
    /// minimal but well-formed envelope.
    #[test]
    fn test_openai_done_only_stream_synthesizes_valid_envelope() {
        let client_api = SupportedAPIsFromClient::AnthropicMessagesAPI(AnthropicApi::Messages);
        let upstream_api = SupportedUpstreamAPIs::OpenAIChatCompletions(OpenAIApi::ChatCompletions);
        let mut buffer = AnthropicMessagesStreamBuffer::new();

        let raw_input = "data: [DONE]";
        for raw in SseStreamIter::try_from(raw_input.as_bytes()).unwrap() {
            let e = SseEvent::try_from((raw, &client_api, &upstream_api)).unwrap();
            buffer.add_transformed_event(e);
        }
        let out = String::from_utf8(buffer.to_bytes()).unwrap();

        assert!(
            out.contains("event: message_start"),
            "Empty upstream must still produce message_start. Output:\n{out}"
        );
        assert!(
            out.contains("event: message_delta"),
            "Empty upstream must produce a synthesized message_delta. Output:\n{out}"
        );
        assert_eq!(
            out.matches("event: message_stop").count(),
            1,
            "Empty upstream must produce exactly one message_stop. Output:\n{out}"
        );

        // Protocol ordering: start < delta < stop.
        let p_start = out.find("event: message_start").unwrap();
        let p_delta = out.find("event: message_delta").unwrap();
        let p_stop = out.find("event: message_stop").unwrap();
        assert!(
            p_start < p_delta && p_delta < p_stop,
            "Bad ordering. Output:\n{out}"
        );
    }

    /// Regression test: events arriving after `message_stop` (e.g. a stray `[DONE]`
    /// echo, or late-arriving deltas from a racing upstream) must be dropped
    /// rather than written after the terminal frame.
    #[test]
    fn test_events_after_message_stop_are_dropped() {
        let client_api = SupportedAPIsFromClient::AnthropicMessagesAPI(AnthropicApi::Messages);
        let upstream_api = SupportedUpstreamAPIs::OpenAIChatCompletions(OpenAIApi::ChatCompletions);
        let mut buffer = AnthropicMessagesStreamBuffer::new();

        let first = r#"data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}

data: [DONE]"#;
        for raw in SseStreamIter::try_from(first.as_bytes()).unwrap() {
            let e = SseEvent::try_from((raw, &client_api, &upstream_api)).unwrap();
            buffer.add_transformed_event(e);
        }
        let _ = buffer.to_bytes();

        // Simulate a duplicate / late `[DONE]` after the stream was already closed.
        let late = "data: [DONE]";
        for raw in SseStreamIter::try_from(late.as_bytes()).unwrap() {
            let e = SseEvent::try_from((raw, &client_api, &upstream_api)).unwrap();
            buffer.add_transformed_event(e);
        }
        let tail = String::from_utf8(buffer.to_bytes()).unwrap();
        assert!(
            tail.is_empty(),
            "No bytes should be emitted after message_stop, got: {tail:?}"
        );
    }

    // ========================================================================
    // Responses API upstream -> Anthropic Messages client
    // ========================================================================

    use crate::apis::streaming_shapes::sse_chunk_processor::{
        SseChunkProcessor, GPT56_RESPONSES_STREAM,
    };
    use crate::providers::streaming_response::ProviderStreamResponseType;

    /// Feed raw Responses-API SSE `chunks` through the real chunk processor +
    /// AnthropicMessagesStreamBuffer and return the concatenated wire output.
    fn run_responses_to_anthropic(chunks: &[&[u8]]) -> String {
        let client_api = SupportedAPIsFromClient::AnthropicMessagesAPI(AnthropicApi::Messages);
        let upstream_api = SupportedUpstreamAPIs::OpenAIResponsesAPI(OpenAIApi::Responses);
        let mut processor = SseChunkProcessor::new();
        let mut buffer = AnthropicMessagesStreamBuffer::new();
        let mut out = String::new();
        for chunk in chunks {
            let events = processor
                .process_chunk(chunk, &client_api, &upstream_api)
                .expect("chunk processing should not fail");
            for event in events {
                buffer.add_transformed_event(event);
            }
            out.push_str(&String::from_utf8(buffer.to_bytes()).unwrap());
        }
        out
    }

    /// Synthetic Responses SSE stream with a single function_call item.
    const RESPONSES_TOOL_CALL_STREAM: &str = concat!(
        "event: response.output_item.added\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"status\":\"in_progress\",\"call_id\":\"call_abc\",\"name\":\"get_weather\",\"arguments\":null},\"sequence_number\":0}\n\n",
        "event: response.function_call_arguments.delta\n",
        "data: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"item_id\":\"fc_1\",\"delta\":\"{\\\"city\\\":\\\"SF\\\"}\",\"sequence_number\":1}\n\n",
        "event: response.function_call_arguments.done\n",
        "data: {\"type\":\"response.function_call_arguments.done\",\"output_index\":0,\"item_id\":\"fc_1\",\"arguments\":\"{\\\"city\\\":\\\"SF\\\"}\",\"sequence_number\":2}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"created_at\":1,\"status\":\"completed\",\"error\":null,\"incomplete_details\":null,\"model\":\"gpt-5.6\",\"output\":[{\"type\":\"function_call\",\"id\":\"fc_1\",\"status\":\"completed\",\"call_id\":\"call_abc\",\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"SF\\\"}\"}],\"usage\":{\"input_tokens\":10,\"output_tokens\":5,\"total_tokens\":15},\"parallel_tool_calls\":true,\"tools\":[],\"tool_choice\":\"auto\",\"temperature\":1.0,\"top_p\":1.0,\"metadata\":{}},\"sequence_number\":3}\n\n",
    );

    #[test]
    fn responses_stream_produces_balanced_anthropic_ladder() {
        let out = run_responses_to_anthropic(&[GPT56_RESPONSES_STREAM.as_bytes()]);

        // Exactly one message_start / message_delta / message_stop.
        assert_eq!(
            out.matches("event: message_start").count(),
            1,
            "one message_start. Output:\n{out}"
        );
        assert_eq!(
            out.matches("event: message_delta").count(),
            1,
            "one message_delta. Output:\n{out}"
        );
        assert_eq!(
            out.matches("event: message_stop").count(),
            1,
            "exactly one message_stop. Output:\n{out}"
        );

        // Terminal usage carried through from response.completed (17 in / 16 out).
        assert!(
            out.contains("\"input_tokens\":17"),
            "message_delta must carry input usage 17. Output:\n{out}"
        );
        assert!(
            out.contains("\"output_tokens\":16"),
            "message_delta must carry output usage 16. Output:\n{out}"
        );

        // A thinking block (from the reasoning item) and a text block ("Hi").
        assert!(
            out.contains("\"type\":\"thinking\""),
            "must open a thinking block. Output:\n{out}"
        );
        assert!(
            out.contains("\"type\":\"text_delta\",\"text\":\"Hi\"")
                || out.contains("\"text\":\"Hi\""),
            "must stream text 'Hi'. Output:\n{out}"
        );

        // Balanced content_block_start / content_block_stop pairs.
        let starts = out.matches("event: content_block_start").count();
        let stops = out.matches("event: content_block_stop").count();
        assert_eq!(
            starts, stops,
            "content_block_start/stop must be balanced ({starts} vs {stops}). Output:\n{out}"
        );
        assert_eq!(
            starts, 2,
            "expected two blocks (thinking + text). Output:\n{out}"
        );

        // No stray ping / upstream event lines leaked onto the Anthropic wire.
        assert!(
            !out.contains("event: ping"),
            "pings must be dropped. Output:\n{out}"
        );
        assert!(
            !out.contains("event: response."),
            "upstream event lines must be dropped. Output:\n{out}"
        );

        // Ordering: start < thinking < message_delta < message_stop.
        let p_start = out.find("event: message_start").unwrap();
        let p_thinking = out.find("\"type\":\"thinking\"").unwrap();
        let p_delta = out.find("event: message_delta").unwrap();
        let p_stop = out.find("event: message_stop").unwrap();
        assert!(
            p_start < p_thinking && p_thinking < p_delta && p_delta < p_stop,
            "bad ordering. Output:\n{out}"
        );
    }

    #[test]
    fn responses_tool_call_stream_produces_tool_use_block() {
        let out = run_responses_to_anthropic(&[RESPONSES_TOOL_CALL_STREAM.as_bytes()]);

        assert!(
            out.contains("\"type\":\"tool_use\""),
            "must open a tool_use block. Output:\n{out}"
        );
        assert!(
            out.contains("\"name\":\"get_weather\""),
            "tool block must carry the function name. Output:\n{out}"
        );
        assert!(
            out.contains("\"id\":\"call_abc\""),
            "tool block must carry the call id. Output:\n{out}"
        );
        assert!(
            out.contains("\"type\":\"input_json_delta\""),
            "must stream tool arguments as input_json_delta. Output:\n{out}"
        );
        assert!(
            out.contains("\"stop_reason\":\"tool_use\""),
            "stop_reason must be tool_use. Output:\n{out}"
        );
        assert_eq!(
            out.matches("event: message_stop").count(),
            1,
            "exactly one message_stop. Output:\n{out}"
        );
        let starts = out.matches("event: content_block_start").count();
        let stops = out.matches("event: content_block_stop").count();
        assert_eq!(starts, stops, "balanced blocks. Output:\n{out}");
    }

    /// Directly exercise the auto-close-across-indices behaviour: an open block
    /// at index 0 must be closed before a start for index 1 is emitted.
    #[test]
    fn content_block_start_for_new_index_closes_prior_block() {
        fn anthropic_event(evt: MessagesStreamEvent) -> SseEvent {
            let sse: String = evt.clone().into();
            SseEvent {
                data: None,
                event: None,
                raw_line: sse.clone(),
                sse_transformed_lines: sse,
                provider_stream_response: Some(ProviderStreamResponseType::MessagesStreamEvent(
                    evt,
                )),
            }
        }

        let mut buffer = AnthropicMessagesStreamBuffer::new();
        buffer.add_transformed_event(anthropic_event(MessagesStreamEvent::ContentBlockStart {
            index: 0,
            content_block: crate::apis::anthropic::MessagesContentBlock::Thinking {
                thinking: String::new(),
                signature: None,
                cache_control: None,
            },
        }));
        buffer.add_transformed_event(anthropic_event(MessagesStreamEvent::ContentBlockStart {
            index: 1,
            content_block: crate::apis::anthropic::MessagesContentBlock::Text {
                text: String::new(),
                cache_control: None,
            },
        }));
        let out = String::from_utf8(buffer.to_bytes()).unwrap();

        let stop0 = out
            .find("event: content_block_stop")
            .expect("a content_block_stop must be injected");
        // The second content_block_start (index 1) must appear after the injected stop(0).
        let start1 = out
            .match_indices("event: content_block_start")
            .nth(1)
            .expect("two content_block_start events")
            .0;
        assert!(
            stop0 < start1,
            "content_block_stop(0) must be injected before content_block_start(1). Output:\n{out}"
        );
        assert!(
            out.contains("\"index\":0") && out.contains("\"index\":1"),
            "both block indices present. Output:\n{out}"
        );
    }

    /// Replace the randomly-generated `msg_<uuid>` id in `message_start` with a
    /// fixed placeholder so two independent runs can be compared byte-for-byte.
    /// The id is the only non-deterministic part of the wire output.
    fn normalize_msg_id(s: &str) -> String {
        let needle = "\"id\":\"msg_";
        let mut result = s.to_string();
        if let Some(pos) = result.find(needle) {
            let id_start = pos + needle.len();
            // uuid v4 with dashes stripped = 32 hex chars.
            result.replace_range(id_start..id_start + 32, "0".repeat(32).as_str());
        }
        result
    }

    /// Split a raw SSE stream into one chunk per event (on `\n\n` boundaries),
    /// preserving the terminator so each chunk is a self-contained event. This
    /// mirrors the live gpt-5.4 stream shape where the terminal events —
    /// including `response.completed` — each arrive as their own isolated
    /// TCP/decompression chunk.
    fn split_into_event_chunks(stream: &str) -> Vec<Vec<u8>> {
        let mut chunks = Vec::new();
        let mut rest = stream;
        while let Some(idx) = rest.find("\n\n") {
            let end = idx + 2;
            chunks.push(rest.as_bytes()[..end].to_vec());
            rest = &rest[end..];
        }
        if !rest.is_empty() {
            chunks.push(rest.as_bytes().to_vec());
        }
        chunks
    }

    /// Regression for the live gpt-5.4 truncation: the terminal events (and in
    /// particular `response.completed`) arrive as isolated final chunks, and
    /// `to_bytes()` is flushed after every chunk. The full Anthropic closing
    /// ladder (content_block_stop -> message_delta -> message_stop) must still be
    /// emitted, exactly once.
    #[test]
    fn responses_completed_as_isolated_final_chunk_emits_closing_ladder() {
        let chunks = split_into_event_chunks(GPT56_RESPONSES_STREAM);
        // Sanity: the last chunk is exactly the `response.completed` event.
        let last = String::from_utf8(chunks.last().unwrap().clone()).unwrap();
        assert!(
            last.contains("response.completed") && !last.contains("output_item.done"),
            "final chunk must be the isolated response.completed event, got:\n{last}"
        );

        let chunk_refs: Vec<&[u8]> = chunks.iter().map(|c| c.as_slice()).collect();
        let out = run_responses_to_anthropic(&chunk_refs);

        assert_eq!(
            out.matches("event: content_block_stop").count(),
            out.matches("event: content_block_start").count(),
            "content_block_start/stop must stay balanced. Output:\n{out}"
        );
        assert_eq!(
            out.matches("event: message_delta").count(),
            1,
            "closing message_delta must be emitted exactly once. Output:\n{out}"
        );
        assert_eq!(
            out.matches("event: message_stop").count(),
            1,
            "exactly one message_stop must be emitted. Output:\n{out}"
        );
        assert!(
            out.contains("\"output_tokens\":16"),
            "terminal usage must be carried through. Output:\n{out}"
        );
    }

    // gpt-5.4-shaped stream whose terminal `response.completed` OMITS the
    // config-echo fields temperature/top_p/tool_choice — the backend leaves them
    // off when the request carried no sampling params (the Anthropic leg sends
    // none). This is the live Smoke 3b shape: text streams, then the closing
    // ladder is dropped because the completed event fails to deserialize.
    const GPT54_COMPLETED_NO_SAMPLING: &str = concat!(
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"content_index\":0,\"delta\":\"hello codex\",\"item_id\":\"msg_1\",\"output_index\":0,\"sequence_number\":4}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"created_at\":1,\"status\":\"completed\",\"error\":null,\"incomplete_details\":null,\"model\":\"gpt-5.4\",\"output\":[{\"type\":\"message\",\"id\":\"msg_1\",\"status\":\"completed\",\"content\":[{\"type\":\"output_text\",\"annotations\":[],\"text\":\"hello codex\"}],\"role\":\"assistant\"}],\"usage\":{\"input_tokens\":44,\"output_tokens\":7,\"total_tokens\":51},\"parallel_tool_calls\":true,\"tools\":[],\"metadata\":{}},\"sequence_number\":5}\n\n",
    );

    /// Regression for the live gpt-5.4 truncation (Smoke 3b): when the terminal
    /// `response.completed` omits config-echo fields (temperature/top_p/
    /// tool_choice), it must still deserialize and drive the full Anthropic
    /// closing ladder — not be silently dropped, which left the client hanging
    /// after the last text delta with no content_block_stop/message_delta/
    /// message_stop.
    #[test]
    fn responses_completed_without_sampling_fields_still_closes_stream() {
        let out = run_responses_to_anthropic(&[GPT54_COMPLETED_NO_SAMPLING.as_bytes()]);
        assert_eq!(
            out.matches("event: content_block_stop").count(),
            1,
            "must close the text block. Output:\n{out}"
        );
        assert_eq!(
            out.matches("event: message_delta").count(),
            1,
            "must emit the closing message_delta. Output:\n{out}"
        );
        assert_eq!(
            out.matches("event: message_stop").count(),
            1,
            "must emit exactly one message_stop. Output:\n{out}"
        );
        assert!(
            out.contains("\"output_tokens\":7"),
            "terminal usage must carry through. Output:\n{out}"
        );
    }

    /// Terminal `response.incomplete` (truncation, e.g. max_output_tokens)
    /// arrives INSTEAD OF `response.completed`. Some text streams, then the
    /// stream terminates with `response.incomplete`; the full Anthropic closing
    /// ladder must still emit (content_block_stop -> message_delta -> message_stop)
    /// with stop_reason max_tokens — otherwise the client hangs on a truncated 200.
    const GPT56_RESPONSE_INCOMPLETE: &str = concat!(
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"content_index\":0,\"delta\":\"partial answer\",\"item_id\":\"msg_1\",\"output_index\":0,\"sequence_number\":4}\n\n",
        "event: response.incomplete\n",
        "data: {\"type\":\"response.incomplete\",\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"created_at\":1,\"status\":\"incomplete\",\"error\":null,\"incomplete_details\":{\"reason\":\"max_output_tokens\"},\"model\":\"gpt-5.6\",\"output\":[],\"usage\":{\"input_tokens\":20,\"output_tokens\":100,\"total_tokens\":120},\"metadata\":{}},\"sequence_number\":5}\n\n",
    );

    #[test]
    fn responses_incomplete_terminal_event_emits_closing_ladder() {
        let out = run_responses_to_anthropic(&[GPT56_RESPONSE_INCOMPLETE.as_bytes()]);
        assert_eq!(
            out.matches("event: content_block_stop").count(),
            out.matches("event: content_block_start").count(),
            "content_block_start/stop must stay balanced. Output:\n{out}"
        );
        assert_eq!(
            out.matches("event: message_delta").count(),
            1,
            "closing message_delta must be emitted exactly once. Output:\n{out}"
        );
        assert_eq!(
            out.matches("event: message_stop").count(),
            1,
            "exactly one message_stop must be emitted. Output:\n{out}"
        );
        assert!(
            out.contains("\"stop_reason\":\"max_tokens\""),
            "truncation must surface stop_reason max_tokens. Output:\n{out}"
        );
        assert!(
            out.contains("\"output_tokens\":100"),
            "terminal usage must carry through. Output:\n{out}"
        );
    }

    /// Terminal `response.failed` (server error/moderation/rate-limit) arrives
    /// INSTEAD OF `response.completed`. The closing ladder must still emit.
    const GPT56_RESPONSE_FAILED: &str = concat!(
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"content_index\":0,\"delta\":\"so far\",\"item_id\":\"msg_1\",\"output_index\":0,\"sequence_number\":4}\n\n",
        "event: response.failed\n",
        "data: {\"type\":\"response.failed\",\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"created_at\":1,\"status\":\"failed\",\"error\":{\"code\":\"server_error\",\"message\":\"boom\"},\"incomplete_details\":null,\"model\":\"gpt-5.6\",\"output\":[],\"usage\":null,\"metadata\":{}},\"sequence_number\":5}\n\n",
    );

    #[test]
    fn responses_failed_terminal_event_emits_closing_ladder() {
        let out = run_responses_to_anthropic(&[GPT56_RESPONSE_FAILED.as_bytes()]);
        assert_eq!(
            out.matches("event: content_block_stop").count(),
            out.matches("event: content_block_start").count(),
            "content_block_start/stop must stay balanced. Output:\n{out}"
        );
        assert_eq!(
            out.matches("event: message_delta").count(),
            1,
            "closing message_delta must be emitted exactly once. Output:\n{out}"
        );
        assert_eq!(
            out.matches("event: message_stop").count(),
            1,
            "exactly one message_stop must be emitted. Output:\n{out}"
        );
    }

    /// A top-level `error` frame is terminal on the Responses wire. The stream
    /// must close (message_delta + message_stop) rather than hang.
    const GPT56_ERROR_FRAME: &str = concat!(
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"content_index\":0,\"delta\":\"partial\",\"item_id\":\"msg_1\",\"output_index\":0,\"sequence_number\":4}\n\n",
        "event: error\n",
        "data: {\"type\":\"error\",\"code\":\"rate_limit_exceeded\",\"message\":\"slow down\",\"sequence_number\":5}\n\n",
    );

    #[test]
    fn responses_error_frame_emits_closing_ladder() {
        let out = run_responses_to_anthropic(&[GPT56_ERROR_FRAME.as_bytes()]);
        assert_eq!(
            out.matches("event: message_delta").count(),
            1,
            "closing message_delta must be emitted exactly once. Output:\n{out}"
        );
        assert_eq!(
            out.matches("event: message_stop").count(),
            1,
            "exactly one message_stop must be emitted. Output:\n{out}"
        );
        assert_eq!(
            out.matches("event: content_block_stop").count(),
            out.matches("event: content_block_start").count(),
            "content_block_start/stop must stay balanced. Output:\n{out}"
        );
    }

    /// Finding-7 guard: Codex streams a tool call via `output_item.added` (which
    /// opens a tool_use block, setting `saw_tool_use`) yet returns an EMPTY
    /// `response.completed.output`, so the transform derives stop_reason
    /// `end_turn`. The buffer's `saw_tool_use` rewrite must flip that to
    /// `tool_use`, or Anthropic clients would never execute the streamed call.
    const RESPONSES_TOOL_CALL_EMPTY_OUTPUT_ANTHROPIC: &str = concat!(
        "event: response.output_item.added\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"status\":\"in_progress\",\"call_id\":\"call_abc\",\"name\":\"get_weather\",\"arguments\":null},\"sequence_number\":0}\n\n",
        "event: response.function_call_arguments.delta\n",
        "data: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"item_id\":\"fc_1\",\"delta\":\"{\\\"city\\\":\\\"SF\\\"}\",\"sequence_number\":1}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"created_at\":1,\"status\":\"completed\",\"error\":null,\"incomplete_details\":null,\"model\":\"gpt-5.6\",\"output\":[],\"usage\":{\"input_tokens\":10,\"output_tokens\":5,\"total_tokens\":15},\"parallel_tool_calls\":true,\"tools\":[],\"tool_choice\":\"auto\",\"temperature\":1.0,\"top_p\":1.0,\"metadata\":{}},\"sequence_number\":2}\n\n",
    );

    #[test]
    fn responses_tool_call_empty_output_rewrites_end_turn_to_tool_use() {
        let out =
            run_responses_to_anthropic(&[RESPONSES_TOOL_CALL_EMPTY_OUTPUT_ANTHROPIC.as_bytes()]);
        assert!(
            out.contains("\"type\":\"tool_use\""),
            "must open a tool_use block. Output:\n{out}"
        );
        assert!(
            out.contains("\"stop_reason\":\"tool_use\""),
            "empty completed output must still yield stop_reason tool_use (buffer rewrite). Output:\n{out}"
        );
        assert!(
            !out.contains("\"stop_reason\":\"end_turn\""),
            "end_turn must not leak after a streamed tool call. Output:\n{out}"
        );
        assert_eq!(
            out.matches("event: message_stop").count(),
            1,
            "exactly one message_stop. Output:\n{out}"
        );
    }

    #[test]
    fn responses_stream_replay_is_stable_across_chunk_boundaries() {
        let whole = normalize_msg_id(&run_responses_to_anthropic(&[
            GPT56_RESPONSES_STREAM.as_bytes()
        ]));
        let bytes = GPT56_RESPONSES_STREAM.as_bytes();

        for offset in (64..bytes.len()).step_by(64) {
            let (a, b) = bytes.split_at(offset);
            let split = normalize_msg_id(&run_responses_to_anthropic(&[a, b]));
            assert_eq!(
                split, whole,
                "output must be identical when split at offset {offset}"
            );
        }
    }
}
