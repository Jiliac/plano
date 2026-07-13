use crate::apis::openai::FinishReason;
use crate::apis::streaming_shapes::sse::{SseEvent, SseStreamBufferTrait};
use crate::providers::streaming_response::ProviderStreamResponseType;
use std::collections::HashMap;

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

    /// Whether any tool-call delta has been streamed. Lets `to_bytes`'s upstream
    /// (Responses) rewrite a terminal `stop` into `tool_calls` when Codex reports
    /// an empty `response.completed.output` after streaming function calls.
    saw_tool_use: bool,

    /// Maps a Responses `output_index` (as emitted on `tool_calls[].index`) to a
    /// contiguous 0-based ordinal, so ChatCompletions clients see tool calls
    /// numbered 0,1,2,… regardless of where they sit in the Responses output
    /// array (which also counts reasoning / message items).
    tool_call_indices: HashMap<u32, u32>,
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
            saw_tool_use: false,
            tool_call_indices: HashMap::new(),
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
    fn add_transformed_event(&mut self, mut event: SseEvent) {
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

        // Normalize ChatCompletions chunks translated from a Responses upstream.
        // Both fixups only ever apply to that leg (identity ChatCompletions
        // upstreams already emit conformant chunks and never trip these branches).
        if let Some(ProviderStreamResponseType::ChatCompletionsStreamResponse(resp)) =
            event.provider_stream_response.as_mut()
        {
            let mut changed = false;
            for choice in resp.choices.iter_mut() {
                // (1) Tool-call `index` must be a contiguous 0-based ordinal per
                // tool. The Responses transform emits the upstream `output_index`,
                // which also counts reasoning / message items (reasoning is item 0
                // for Codex), so a lone tool call would otherwise arrive at
                // index >= 1 and OpenAI accumulators would grow the list to
                // index+1, inserting a phantom empty call at index 0.
                if let Some(tool_calls) = choice.delta.tool_calls.as_mut() {
                    for call in tool_calls.iter_mut() {
                        let next = self.tool_call_indices.len() as u32;
                        let ordinal = *self.tool_call_indices.entry(call.index).or_insert(next);
                        if call.index != ordinal {
                            call.index = ordinal;
                            changed = true;
                        }
                        self.saw_tool_use = true;
                    }
                }

                // (2) Rewrite finish_reason Stop -> ToolCalls when tool-call
                // deltas were streamed but `response.completed.output` was empty
                // (a Codex quirk the Anthropic leg guards against the same way):
                // OpenAI clients gate tool execution on finish_reason ==
                // "tool_calls", so a bare "stop" would silently drop the call.
                if let Some(finish_reason) = choice.finish_reason.as_mut() {
                    self.saw_finish_reason = true;
                    if self.saw_tool_use && *finish_reason == FinishReason::Stop {
                        *finish_reason = FinishReason::ToolCalls;
                        changed = true;
                    }
                }
            }

            // Re-serialize the wire line only when a field was rewritten;
            // `sse_transformed_lines` was rendered from the pre-mutation struct.
            if changed {
                event.sse_transformed_lines = format!(
                    "data: {}\n\n",
                    serde_json::to_string(resp).unwrap_or_default()
                );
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

    /// The terminal `response.completed` usage numbers must reach the
    /// ChatCompletions wire. GPT56_RESPONSES_STREAM carries input=17, output=16,
    /// total=33, cached=0, reasoning=9. Guards against a transpose or a dropped
    /// field in `responses_usage_to_openai` — the only place a ChatCompletions
    /// client sees these billing numbers.
    #[test]
    fn responses_upstream_usage_reaches_the_wire() {
        let out = run(
            &[GPT56_RESPONSES_STREAM.as_bytes()],
            SupportedAPIsFromClient::OpenAIChatCompletions(OpenAIApi::ChatCompletions),
            SupportedUpstreamAPIs::OpenAIResponsesAPI(OpenAIApi::Responses),
        );
        assert!(
            out.contains("\"prompt_tokens\":17"),
            "prompt_tokens must be 17. Output:\n{out}"
        );
        assert!(
            out.contains("\"completion_tokens\":16"),
            "completion_tokens must be 16. Output:\n{out}"
        );
        assert!(
            out.contains("\"total_tokens\":33"),
            "total_tokens must be 33. Output:\n{out}"
        );
        assert!(
            out.contains("\"reasoning_tokens\":9"),
            "reasoning_tokens must be 9. Output:\n{out}"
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

    /// Codex numbers output items positionally: reasoning is item 0, so a lone
    /// tool call lands at output_index 1, and `response.completed.output` can come
    /// back empty. Both quirks are captured here.
    const RESPONSES_TOOL_CALL_EMPTY_OUTPUT_STREAM: &str = concat!(
        "event: response.output_item.added\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"status\":\"in_progress\",\"call_id\":\"call_abc\",\"name\":\"get_weather\",\"arguments\":null},\"sequence_number\":0}\n\n",
        "event: response.function_call_arguments.delta\n",
        "data: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":1,\"item_id\":\"fc_1\",\"delta\":\"{\\\"city\\\":\\\"SF\\\"}\",\"sequence_number\":1}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"created_at\":1,\"status\":\"completed\",\"error\":null,\"incomplete_details\":null,\"model\":\"gpt-5.6\",\"output\":[],\"usage\":{\"input_tokens\":10,\"output_tokens\":5,\"total_tokens\":15},\"parallel_tool_calls\":true,\"tools\":[],\"tool_choice\":\"auto\",\"temperature\":1.0,\"top_p\":1.0,\"metadata\":{}},\"sequence_number\":2}\n\n",
    );

    /// Two parallel tool calls at output_index 1 and 2 (reasoning is item 0). The
    /// completed output carries both, so finish_reason is already tool_calls.
    const RESPONSES_PARALLEL_TOOL_CALLS_STREAM: &str = concat!(
        "event: response.output_item.added\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"status\":\"in_progress\",\"call_id\":\"call_a\",\"name\":\"get_weather\",\"arguments\":null},\"sequence_number\":0}\n\n",
        "event: response.function_call_arguments.delta\n",
        "data: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":1,\"item_id\":\"fc_1\",\"delta\":\"{\\\"city\\\":\\\"SF\\\"}\",\"sequence_number\":1}\n\n",
        "event: response.output_item.added\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":2,\"item\":{\"type\":\"function_call\",\"id\":\"fc_2\",\"status\":\"in_progress\",\"call_id\":\"call_b\",\"name\":\"get_time\",\"arguments\":null},\"sequence_number\":2}\n\n",
        "event: response.function_call_arguments.delta\n",
        "data: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":2,\"item_id\":\"fc_2\",\"delta\":\"{\\\"tz\\\":\\\"PT\\\"}\",\"sequence_number\":3}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"created_at\":1,\"status\":\"completed\",\"error\":null,\"incomplete_details\":null,\"model\":\"gpt-5.6\",\"output\":[{\"type\":\"function_call\",\"id\":\"fc_1\",\"status\":\"completed\",\"call_id\":\"call_a\",\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"SF\\\"}\"},{\"type\":\"function_call\",\"id\":\"fc_2\",\"status\":\"completed\",\"call_id\":\"call_b\",\"name\":\"get_time\",\"arguments\":\"{\\\"tz\\\":\\\"PT\\\"}\"}],\"usage\":{\"input_tokens\":10,\"output_tokens\":5,\"total_tokens\":15},\"parallel_tool_calls\":true,\"tools\":[],\"tool_choice\":\"auto\",\"temperature\":1.0,\"top_p\":1.0,\"metadata\":{}},\"sequence_number\":4}\n\n",
    );

    #[test]
    fn tool_call_index_renumbered_and_empty_output_rewrites_finish_reason() {
        let out = run(
            &[RESPONSES_TOOL_CALL_EMPTY_OUTPUT_STREAM.as_bytes()],
            SupportedAPIsFromClient::OpenAIChatCompletions(OpenAIApi::ChatCompletions),
            SupportedUpstreamAPIs::OpenAIResponsesAPI(OpenAIApi::Responses),
        );

        // The tool call arrives at Responses output_index 1 (reasoning is item 0),
        // but ChatCompletions clients treat tool_calls[].index positionally, so it
        // must be renumbered to a 0-based ordinal.
        assert!(
            out.contains("\"index\":0"),
            "tool_call index must be renumbered to 0. Output:\n{out}"
        );
        assert!(
            !out.contains("\"index\":1"),
            "raw output_index 1 must not leak to the wire. Output:\n{out}"
        );
        assert!(
            out.contains("\"name\":\"get_weather\"") && out.contains("call_abc"),
            "tool name and call id must stream through. Output:\n{out}"
        );

        // response.completed.output is empty, which maps to stop; the buffer must
        // rewrite it to tool_calls so the client executes the streamed call.
        assert!(
            out.contains("\"finish_reason\":\"tool_calls\""),
            "empty completed output must still yield finish_reason tool_calls. Output:\n{out}"
        );
        assert!(
            !out.contains("\"finish_reason\":\"stop\""),
            "stop must not leak after a streamed tool call. Output:\n{out}"
        );
        assert_eq!(
            out.matches("data: [DONE]").count(),
            1,
            "exactly one synthesized [DONE]. Output:\n{out}"
        );
    }

    #[test]
    fn parallel_tool_calls_get_contiguous_zero_based_indices() {
        let out = run(
            &[RESPONSES_PARALLEL_TOOL_CALLS_STREAM.as_bytes()],
            SupportedAPIsFromClient::OpenAIChatCompletions(OpenAIApi::ChatCompletions),
            SupportedUpstreamAPIs::OpenAIResponsesAPI(OpenAIApi::Responses),
        );

        // output_index 1 -> ordinal 0, output_index 2 -> ordinal 1.
        assert!(
            out.contains("\"index\":0") && out.contains("\"index\":1"),
            "tool calls must be numbered 0 and 1. Output:\n{out}"
        );
        assert!(
            !out.contains("\"index\":2"),
            "raw output_index 2 must not leak. Output:\n{out}"
        );
        // Both distinct tool calls survive.
        assert!(
            out.contains("call_a") && out.contains("call_b"),
            "both tool call ids must stream through. Output:\n{out}"
        );
        // Completed output already lists both calls -> finish_reason tool_calls.
        assert!(
            out.contains("\"finish_reason\":\"tool_calls\""),
            "finish_reason must be tool_calls. Output:\n{out}"
        );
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
