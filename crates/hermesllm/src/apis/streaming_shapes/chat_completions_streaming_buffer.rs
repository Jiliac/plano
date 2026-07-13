use crate::apis::streaming_shapes::sse::{SseEvent, SseStreamBufferTrait};
use crate::providers::streaming_response::ProviderStreamResponseType;

///  OpenAI Chat Completions SSE Stream Buffer for when client and upstream APIs match.
///
/// For most upstreams the transformation layer already emits the terminal
/// `data: [DONE]` marker, so this buffer just accumulates events. The exception
/// is the Responses API upstream, which never sends `[DONE]`: after a
/// finish_reason-bearing chunk the buffer synthesizes one so ChatCompletions
/// clients see a well-formed end-of-stream. The `done_emitted` guard keeps this
/// idempotent — if the upstream already delivered `[DONE]`, or a finish_reason
/// chunk and `[DONE]` land in separate HTTP body chunks, we never double-emit.
pub struct OpenAIChatCompletionsStreamBuffer {
    /// Buffered SSE events ready to be written to wire
    buffered_events: Vec<SseEvent>,

    /// Whether a chunk carrying a `finish_reason` has been seen. Signals that the
    /// stream is logically complete and a terminal `[DONE]` is expected.
    saw_finish_reason: bool,

    /// Whether a `[DONE]` marker has already been emitted (from upstream or
    /// synthesized) — guards against double-emit.
    done_emitted: bool,
}

impl Default for OpenAIChatCompletionsStreamBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenAIChatCompletionsStreamBuffer {
    pub fn new() -> Self {
        Self {
            buffered_events: Vec::new(),
            saw_finish_reason: false,
            done_emitted: false,
        }
    }

    /// Build a `data: [DONE]` SSE event.
    fn done_event() -> SseEvent {
        let line = "data: [DONE]\n\n".to_string();
        SseEvent {
            data: Some("[DONE]".to_string()),
            event: None,
            raw_line: line.clone(),
            sse_transformed_lines: line,
            provider_stream_response: None,
        }
    }
}

impl SseStreamBufferTrait for OpenAIChatCompletionsStreamBuffer {
    fn add_transformed_event(&mut self, event: SseEvent) {
        // Skip ping messages
        if event.should_skip() {
            return;
        }

        // Drop upstream standalone `event: <type>` lines that carry no data
        // payload (Responses upstreams emit one before every data line). OpenAI
        // ChatCompletions clients don't expect separate event: lines.
        if event.is_event_only() && event.provider_stream_response.is_none() {
            return;
        }

        // If the upstream already delivered `[DONE]`, remember it so we don't
        // synthesize a duplicate; still forward the marker below.
        if event.data.as_deref() == Some("[DONE]") {
            self.done_emitted = true;
        }

        // Track finish_reason so `to_bytes` can synthesize `[DONE]` for upstreams
        // (Responses) that never send one.
        if let Some(ProviderStreamResponseType::ChatCompletionsStreamResponse(resp)) =
            &event.provider_stream_response
        {
            if resp.choices.iter().any(|c| c.finish_reason.is_some()) {
                self.saw_finish_reason = true;
            }
        }

        // Events are already properly transformed; accumulate for wire transmission.
        self.buffered_events.push(event);
    }

    fn to_bytes(&mut self) -> Vec<u8> {
        // Synthesize a terminal `[DONE]` only when the stream is logically
        // complete (a finish_reason was seen) and no `[DONE]` has been emitted
        // yet. This covers the Responses upstream, which never sends `[DONE]`,
        // while staying idempotent across chunk boundaries.
        if self.saw_finish_reason && !self.done_emitted {
            self.buffered_events
                .push(OpenAIChatCompletionsStreamBuffer::done_event());
            self.done_emitted = true;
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
    use crate::apis::openai::OpenAIApi;
    use crate::apis::streaming_shapes::sse_chunk_processor::{
        SseChunkProcessor, GPT56_RESPONSES_STREAM,
    };
    use crate::clients::{SupportedAPIsFromClient, SupportedUpstreamAPIs};

    /// Feed raw SSE `chunks` through the real chunk processor +
    /// OpenAIChatCompletionsStreamBuffer for the given client/upstream pairing
    /// and return the concatenated wire output.
    fn run(
        chunks: &[&[u8]],
        client_api: SupportedAPIsFromClient,
        upstream_api: SupportedUpstreamAPIs,
    ) -> String {
        let mut processor = SseChunkProcessor::new();
        let mut buffer = OpenAIChatCompletionsStreamBuffer::new();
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

    #[test]
    fn responses_upstream_synthesizes_single_done() {
        let out = run(
            &[GPT56_RESPONSES_STREAM.as_bytes()],
            SupportedAPIsFromClient::OpenAIChatCompletions(OpenAIApi::ChatCompletions),
            SupportedUpstreamAPIs::OpenAIResponsesAPI(OpenAIApi::Responses),
        );

        // Assistant text streamed through as a content delta.
        assert!(
            out.contains("\"content\":\"Hi\""),
            "must stream text content 'Hi'. Output:\n{out}"
        );
        // Terminal finish_reason carried through from response.completed.
        assert!(
            out.contains("\"finish_reason\":\"stop\""),
            "must carry finish_reason stop. Output:\n{out}"
        );
        // Responses upstream never sends [DONE]; buffer synthesizes exactly one.
        assert_eq!(
            out.matches("data: [DONE]").count(),
            1,
            "exactly one synthesized [DONE]. Output:\n{out}"
        );
        // [DONE] must be the final marker on the wire.
        assert!(
            out.trim_end().ends_with("data: [DONE]"),
            "[DONE] must be last. Output:\n{out}"
        );
    }

    #[test]
    fn responses_upstream_synthesizes_single_done_across_chunk_boundaries() {
        let bytes = GPT56_RESPONSES_STREAM.as_bytes();
        // Split the stream so the finish_reason chunk and the flush that would
        // synthesize [DONE] straddle a chunk boundary.
        for offset in (64..bytes.len()).step_by(64) {
            let (a, b) = bytes.split_at(offset);
            let out = run(
                &[a, b],
                SupportedAPIsFromClient::OpenAIChatCompletions(OpenAIApi::ChatCompletions),
                SupportedUpstreamAPIs::OpenAIResponsesAPI(OpenAIApi::Responses),
            );
            assert_eq!(
                out.matches("data: [DONE]").count(),
                1,
                "exactly one [DONE] when split at offset {offset}. Output:\n{out}"
            );
        }
    }

    #[test]
    fn chatcompletions_upstream_with_done_is_not_duplicated() {
        // Identity ChatCompletions upstream already terminates with [DONE];
        // the buffer must not synthesize a second one.
        let raw = concat!(
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hi\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n",
        );
        let out = run(
            &[raw.as_bytes()],
            SupportedAPIsFromClient::OpenAIChatCompletions(OpenAIApi::ChatCompletions),
            SupportedUpstreamAPIs::OpenAIChatCompletions(OpenAIApi::ChatCompletions),
        );
        assert_eq!(
            out.matches("data: [DONE]").count(),
            1,
            "upstream [DONE] must not be duplicated. Output:\n{out}"
        );
    }
}
