use crate::apis::amazon_bedrock::{ConverseStreamEvent, StopReason};
use crate::apis::anthropic::{
    MessagesContentBlock, MessagesContentDelta, MessagesStopReason, MessagesStreamEvent,
};
use crate::apis::openai::{
    ChatCompletionsStreamResponse, CompletionTokensDetails, FinishReason, FunctionCallDelta,
    MessageDelta, PromptTokensDetails, Role, StreamChoice, ToolCallDelta, Usage,
};
use crate::apis::openai_responses::{
    IncompleteReason, OutputItem, ResponseStatus, ResponseUsage, ResponsesAPIResponse,
    ResponsesAPIStreamEvent,
};

use crate::clients::TransformError;
use crate::transforms::lib::*;

// ============================================================================
// PROVIDER STREAMING TRANSFORMATIONS TO OPENAI FORMAT
// ============================================================================
//
// This module handles business logic for converting streaming events from
// various providers (Anthropic, Bedrock, etc.) into OpenAI's ChatCompletions format.
//
// # Architecture Separation
//
// **Provider Transformations** (this module):
// - Business logic for converting between provider formats
// - Uses Rust traits (TryFrom, Into) for type-safe conversions
// - Stateless event-by-event transformation
// - Example: MessagesStreamEvent → ChatCompletionsStreamResponse
//
// **Wire Format Buffering** (`apis/streaming_shapes/`):
// - SSE protocol handling (data:, event: lines)
// - State accumulation and lifecycle management
// - Buffering for stateful APIs (v1/responses)
// - Example: ChatCompletionsToResponsesTransformer
//
// # Flow
//
// ```text
// Anthropic Event → [Provider Transform] → OpenAI Event → [Wire Buffer] → SSE Wire Format
//    (business)          (this module)        (protocol)    (streaming_shapes)    (network)
// ```
//
// ============================================================================

impl TryFrom<MessagesStreamEvent> for ChatCompletionsStreamResponse {
    type Error = TransformError;

    fn try_from(event: MessagesStreamEvent) -> Result<Self, Self::Error> {
        match event {
            MessagesStreamEvent::MessageStart { message } => Ok(create_openai_chunk(
                &message.id,
                &message.model,
                MessageDelta {
                    role: Some(Role::Assistant),
                    content: None,
                    refusal: None,
                    function_call: None,
                    tool_calls: None,
                },
                None,
                None,
            )),

            MessagesStreamEvent::ContentBlockStart {
                content_block,
                index,
            } => convert_content_block_start(content_block, index),

            MessagesStreamEvent::ContentBlockDelta { delta, index } => {
                convert_content_delta(delta, index)
            }

            MessagesStreamEvent::ContentBlockStop { .. } => Ok(create_empty_openai_chunk()),

            MessagesStreamEvent::MessageDelta { delta, usage } => {
                let finish_reason: Option<FinishReason> = Some(delta.stop_reason.into());
                let openai_usage: Option<Usage> = Some(usage.into());

                Ok(create_openai_chunk(
                    "stream",
                    "unknown",
                    MessageDelta {
                        role: None,
                        content: None,
                        refusal: None,
                        function_call: None,
                        tool_calls: None,
                    },
                    finish_reason,
                    openai_usage,
                ))
            }

            MessagesStreamEvent::MessageStop => Ok(create_openai_chunk(
                "stream",
                "unknown",
                MessageDelta {
                    role: None,
                    content: None,
                    refusal: None,
                    function_call: None,
                    tool_calls: None,
                },
                Some(FinishReason::Stop),
                None,
            )),

            MessagesStreamEvent::Ping => Ok(ChatCompletionsStreamResponse {
                id: "stream".to_string(),
                object: Some("chat.completion.chunk".to_string()),
                created: current_timestamp(),
                model: "unknown".to_string(),
                choices: vec![],
                usage: None,
                system_fingerprint: None,
                service_tier: None,
            }),
        }
    }
}

impl TryFrom<ConverseStreamEvent> for ChatCompletionsStreamResponse {
    type Error = TransformError;

    fn try_from(event: ConverseStreamEvent) -> Result<Self, Self::Error> {
        match event {
            ConverseStreamEvent::MessageStart(start_event) => {
                let role = match start_event.role {
                    crate::apis::amazon_bedrock::ConversationRole::User => Role::User,
                    crate::apis::amazon_bedrock::ConversationRole::Assistant => Role::Assistant,
                };

                Ok(create_openai_chunk(
                    "stream",
                    "unknown",
                    MessageDelta {
                        role: Some(role),
                        content: None,
                        refusal: None,
                        function_call: None,
                        tool_calls: None,
                    },
                    None,
                    None,
                ))
            }

            ConverseStreamEvent::ContentBlockStart(start_event) => {
                use crate::apis::amazon_bedrock::ContentBlockStart;

                match start_event.start {
                    ContentBlockStart::ToolUse { tool_use } => Ok(create_openai_chunk(
                        "stream",
                        "unknown",
                        MessageDelta {
                            role: None,
                            content: None,
                            refusal: None,
                            function_call: None,
                            tool_calls: Some(vec![ToolCallDelta {
                                index: start_event.content_block_index as u32,
                                id: Some(tool_use.tool_use_id),
                                call_type: Some("function".to_string()),
                                function: Some(FunctionCallDelta {
                                    name: Some(tool_use.name),
                                    arguments: Some("".to_string()),
                                }),
                            }]),
                        },
                        None,
                        None,
                    )),
                }
            }

            ConverseStreamEvent::ContentBlockDelta(delta_event) => {
                use crate::apis::amazon_bedrock::ContentBlockDelta;

                match delta_event.delta {
                    ContentBlockDelta::Text { text } => Ok(create_openai_chunk(
                        "stream",
                        "unknown",
                        MessageDelta {
                            role: None,
                            content: Some(text),
                            refusal: None,
                            function_call: None,
                            tool_calls: None,
                        },
                        None,
                        None,
                    )),
                    ContentBlockDelta::ToolUse { tool_use } => Ok(create_openai_chunk(
                        "stream",
                        "unknown",
                        MessageDelta {
                            role: None,
                            content: None,
                            refusal: None,
                            function_call: None,
                            tool_calls: Some(vec![ToolCallDelta {
                                index: delta_event.content_block_index as u32,
                                id: None,
                                call_type: None,
                                function: Some(FunctionCallDelta {
                                    name: None,
                                    arguments: Some(tool_use.input),
                                }),
                            }]),
                        },
                        None,
                        None,
                    )),
                }
            }

            ConverseStreamEvent::ContentBlockStop(_) => Ok(create_empty_openai_chunk()),

            ConverseStreamEvent::MessageStop(stop_event) => {
                let finish_reason = match stop_event.stop_reason {
                    StopReason::EndTurn => FinishReason::Stop,
                    StopReason::ToolUse => FinishReason::ToolCalls,
                    StopReason::MaxTokens => FinishReason::Length,
                    StopReason::StopSequence => FinishReason::Stop,
                    StopReason::GuardrailIntervened => FinishReason::ContentFilter,
                    StopReason::ContentFiltered => FinishReason::ContentFilter,
                };

                Ok(create_openai_chunk(
                    "stream",
                    "unknown",
                    MessageDelta {
                        role: None,
                        content: None,
                        refusal: None,
                        function_call: None,
                        tool_calls: None,
                    },
                    Some(finish_reason),
                    None,
                ))
            }

            ConverseStreamEvent::Metadata(metadata_event) => {
                let usage = Usage {
                    prompt_tokens: metadata_event.usage.input_tokens,
                    completion_tokens: metadata_event.usage.output_tokens,
                    total_tokens: metadata_event.usage.total_tokens,
                    prompt_tokens_details: None,
                    completion_tokens_details: None,
                };

                Ok(create_openai_chunk(
                    "stream",
                    "unknown",
                    MessageDelta {
                        role: None,
                        content: None,
                        refusal: None,
                        function_call: None,
                        tool_calls: None,
                    },
                    None,
                    Some(usage),
                ))
            }

            // Error events - convert to empty chunks (errors should be handled elsewhere)
            ConverseStreamEvent::InternalServerException(_)
            | ConverseStreamEvent::ModelStreamErrorException(_)
            | ConverseStreamEvent::ServiceUnavailableException(_)
            | ConverseStreamEvent::ThrottlingException(_)
            | ConverseStreamEvent::ValidationException(_) => Ok(create_empty_openai_chunk()),
        }
    }
}

/// Convert content block start to OpenAI chunk
fn convert_content_block_start(
    content_block: MessagesContentBlock,
    index: u32,
) -> Result<ChatCompletionsStreamResponse, TransformError> {
    match content_block {
        MessagesContentBlock::Text { .. } => {
            // No immediate output for text block start
            Ok(create_empty_openai_chunk())
        }
        MessagesContentBlock::ToolUse { id, name, .. }
        | MessagesContentBlock::ServerToolUse { id, name, .. }
        | MessagesContentBlock::McpToolUse { id, name, .. } => {
            // Tool use start → OpenAI chunk with tool_calls
            Ok(create_openai_chunk(
                "stream",
                "unknown",
                MessageDelta {
                    role: None,
                    content: None,
                    refusal: None,
                    function_call: None,
                    tool_calls: Some(vec![ToolCallDelta {
                        index,
                        id: Some(id),
                        call_type: Some("function".to_string()),
                        function: Some(FunctionCallDelta {
                            name: Some(name),
                            arguments: Some("".to_string()),
                        }),
                    }]),
                },
                None,
                None,
            ))
        }
        _ => Err(TransformError::UnsupportedContent(
            "Unsupported content block type in stream start".to_string(),
        )),
    }
}

/// Convert content delta to OpenAI chunk
fn convert_content_delta(
    delta: MessagesContentDelta,
    index: u32,
) -> Result<ChatCompletionsStreamResponse, TransformError> {
    match delta {
        MessagesContentDelta::TextDelta { text } => Ok(create_openai_chunk(
            "stream",
            "unknown",
            MessageDelta {
                role: None,
                content: Some(text),
                refusal: None,
                function_call: None,
                tool_calls: None,
            },
            None,
            None,
        )),
        MessagesContentDelta::ThinkingDelta { thinking } => Ok(create_openai_chunk(
            "stream",
            "unknown",
            MessageDelta {
                role: None,
                content: Some(format!("thinking: {}", thinking)),
                refusal: None,
                function_call: None,
                tool_calls: None,
            },
            None,
            None,
        )),
        MessagesContentDelta::InputJsonDelta { partial_json } => Ok(create_openai_chunk(
            "stream",
            "unknown",
            MessageDelta {
                role: None,
                content: None,
                refusal: None,
                function_call: None,
                tool_calls: Some(vec![ToolCallDelta {
                    index,
                    id: None,
                    call_type: None,
                    function: Some(FunctionCallDelta {
                        name: None,
                        arguments: Some(partial_json),
                    }),
                }]),
            },
            None,
            None,
        )),
        MessagesContentDelta::SignatureDelta { signature: _ } => {
            // Signature delta is cryptographic verification metadata, not content
            // Create an empty delta chunk to maintain stream continuity
            Ok(create_openai_chunk(
                "stream",
                "unknown",
                MessageDelta {
                    role: None,
                    content: None,
                    refusal: None,
                    function_call: None,
                    tool_calls: None,
                },
                None,
                None,
            ))
        }
    }
}

/// Helper to create OpenAI streaming chunk
fn create_openai_chunk(
    id: &str,
    model: &str,
    delta: MessageDelta,
    finish_reason: Option<FinishReason>,
    usage: Option<Usage>,
) -> ChatCompletionsStreamResponse {
    ChatCompletionsStreamResponse {
        id: id.to_string(),
        object: Some("chat.completion.chunk".to_string()),
        created: current_timestamp(),
        model: model.to_string(),
        choices: vec![StreamChoice {
            index: 0,
            delta,
            finish_reason,
            logprobs: None,
        }],
        usage,
        system_fingerprint: None,
        service_tier: None,
    }
}

/// Helper to create empty OpenAI streaming chunk
fn create_empty_openai_chunk() -> ChatCompletionsStreamResponse {
    create_openai_chunk(
        "stream",
        "unknown",
        MessageDelta {
            role: None,
            content: None,
            refusal: None,
            function_call: None,
            tool_calls: None,
        },
        None,
        None,
    )
}

// Stop Reason Conversions
impl From<MessagesStopReason> for FinishReason {
    fn from(val: MessagesStopReason) -> Self {
        match val {
            MessagesStopReason::EndTurn => FinishReason::Stop,
            MessagesStopReason::MaxTokens => FinishReason::Length,
            MessagesStopReason::StopSequence => FinishReason::Stop,
            MessagesStopReason::ToolUse => FinishReason::ToolCalls,
            MessagesStopReason::PauseTurn => FinishReason::Stop,
            MessagesStopReason::Refusal => FinishReason::ContentFilter,
        }
    }
}

impl TryFrom<ChatCompletionsStreamResponse> for ResponsesAPIStreamEvent {
    type Error = TransformError;

    fn try_from(chunk: ChatCompletionsStreamResponse) -> Result<Self, TransformError> {
        // Stateless conversion - just extract the delta information
        // The buffer will manage state, item IDs, and sequence numbers

        // Extract first choice if available
        if let Some(choice) = chunk.choices.first() {
            let delta = &choice.delta;

            // Tool call with function name and/or arguments
            if let Some(tool_calls) = &delta.tool_calls {
                if let Some(tool_call) = tool_calls.first() {
                    // Extract call_id and name if available (metadata from initial event)
                    let call_id = tool_call.id.clone();
                    let function_name = tool_call.function.as_ref().and_then(|f| f.name.clone());

                    // Check if we have function metadata (name, id)
                    if let Some(function) = &tool_call.function {
                        // If we have arguments delta, return that
                        if let Some(args) = &function.arguments {
                            return Ok(
                                ResponsesAPIStreamEvent::ResponseFunctionCallArgumentsDelta {
                                    output_index: choice.index as i32,
                                    item_id: "".to_string(), // Buffer will fill this
                                    delta: args.clone(),
                                    sequence_number: 0, // Buffer will fill this
                                    call_id,
                                    name: function_name,
                                },
                            );
                        }

                        // If we have function name but no arguments yet (initial tool call event)
                        // Return an empty arguments delta so the buffer knows to create the item
                        if function.name.is_some() {
                            return Ok(
                                ResponsesAPIStreamEvent::ResponseFunctionCallArgumentsDelta {
                                    output_index: choice.index as i32,
                                    item_id: "".to_string(), // Buffer will fill this
                                    delta: "".to_string(), // Empty delta signals this is the initial event
                                    sequence_number: 0,    // Buffer will fill this
                                    call_id,
                                    name: function_name,
                                },
                            );
                        }
                    }
                }
            }

            // Text content delta
            if let Some(content) = &delta.content {
                if !content.is_empty() {
                    return Ok(ResponsesAPIStreamEvent::ResponseOutputTextDelta {
                        item_id: "".to_string(), // Buffer will fill this
                        output_index: choice.index as i32,
                        content_index: 0,
                        delta: content.clone(),
                        logprobs: vec![],
                        obfuscation: None,
                        sequence_number: 0, // Buffer will fill this
                    });
                }
            }

            // Handle finish_reason - this is a completion signal.
            // Emit an explicit Done marker so the buffering layer can finalize
            // even if an upstream [DONE] marker is missing/delayed.
            if choice.finish_reason.is_some() {
                return Ok(ResponsesAPIStreamEvent::Done {
                    sequence_number: 0, // Buffer will assign final sequence
                });
            }

            // Empty delta with role only (common at stream start)
            if delta.role.is_some() {
                // This is typically the first chunk establishing the assistant role
                // Return an empty text delta that the buffer can use to initialize state
                return Ok(ResponsesAPIStreamEvent::ResponseOutputTextDelta {
                    item_id: "".to_string(),
                    output_index: choice.index as i32,
                    content_index: 0,
                    delta: "".to_string(),
                    logprobs: vec![],
                    obfuscation: None,
                    sequence_number: 0,
                });
            }
        }

        // Empty chunk or no convertible content (e.g., keep-alive chunks with delta: {})
        // These are valid in OpenAI streaming and should be silently ignored
        // Return error so the caller can skip these chunks without warnings
        Err(TransformError::UnsupportedConversion(
            "Empty or keep-alive chunk with no convertible content".to_string(),
        ))
    }
}

/// Direct, stateless mapping from an OpenAI Responses API stream event to an
/// OpenAI ChatCompletions stream chunk.
///
/// Text and tool-call events map to their ChatCompletions equivalents;
/// `response.completed` becomes the final chunk carrying `finish_reason` and
/// usage. Reasoning is dropped (ChatCompletions has no reasoning surface).
/// Lifecycle / reasoning / unknown events have no ChatCompletions representation
/// and return `Err` so the SSE processor skips them (the codebase's "skip"
/// signal for stream transforms).
impl TryFrom<ResponsesAPIStreamEvent> for ChatCompletionsStreamResponse {
    type Error = TransformError;

    fn try_from(event: ResponsesAPIStreamEvent) -> Result<Self, TransformError> {
        match event {
            // Incremental assistant text.
            ResponsesAPIStreamEvent::ResponseOutputTextDelta { delta, .. } => {
                Ok(create_openai_chunk(
                    "stream",
                    "unknown",
                    MessageDelta {
                        role: None,
                        content: Some(delta),
                        refusal: None,
                        function_call: None,
                        tool_calls: None,
                    },
                    None,
                    None,
                ))
            }

            // Tool call opened: emit id + name with empty arguments.
            ResponsesAPIStreamEvent::ResponseOutputItemAdded {
                output_index,
                item: OutputItem::FunctionCall { call_id, name, .. },
                ..
            } => Ok(create_openai_chunk(
                "stream",
                "unknown",
                MessageDelta {
                    role: None,
                    content: None,
                    refusal: None,
                    function_call: None,
                    // Emits the raw Responses `output_index`; the ChatCompletions
                    // stream buffer renumbers it to a contiguous 0-based tool
                    // ordinal (reasoning/message items also consume output_index).
                    tool_calls: Some(vec![ToolCallDelta {
                        index: output_index.max(0) as u32,
                        id: Some(call_id),
                        call_type: Some("function".to_string()),
                        function: Some(FunctionCallDelta {
                            name,
                            arguments: Some(String::new()),
                        }),
                    }]),
                },
                None,
                None,
            )),

            // Incremental tool call arguments.
            ResponsesAPIStreamEvent::ResponseFunctionCallArgumentsDelta {
                output_index,
                delta,
                ..
            } => Ok(create_openai_chunk(
                "stream",
                "unknown",
                MessageDelta {
                    role: None,
                    content: None,
                    refusal: None,
                    function_call: None,
                    // Raw Responses `output_index`; renumbered to a 0-based tool
                    // ordinal by the ChatCompletions stream buffer (see above).
                    tool_calls: Some(vec![ToolCallDelta {
                        index: output_index.max(0) as u32,
                        id: None,
                        call_type: None,
                        function: Some(FunctionCallDelta {
                            name: None,
                            arguments: Some(delta),
                        }),
                    }]),
                },
                None,
                None,
            )),

            // Terminal events: final chunk with finish_reason + usage. Codex sends
            // no `[DONE]`, so the buffer synthesizes it off the finish_reason —
            // making these the only stream closers. `response.incomplete`
            // (truncation) and `response.failed` (server error/moderation/
            // rate-limit) arrive INSTEAD OF `response.completed`; without a
            // finish_reason chunk the buffer never emits `[DONE]` and the client
            // hangs on a truncated 200.
            ResponsesAPIStreamEvent::ResponseCompleted { response, .. }
            | ResponsesAPIStreamEvent::ResponseIncomplete { response, .. }
            | ResponsesAPIStreamEvent::ResponseFailed { response, .. } => {
                let finish_reason = responses_finish_reason(&response);
                let usage = responses_usage_to_openai(response.usage.as_ref());
                Ok(create_openai_chunk(
                    "stream",
                    &response.model,
                    MessageDelta {
                        role: None,
                        content: None,
                        refusal: None,
                        function_call: None,
                        tool_calls: None,
                    },
                    Some(finish_reason),
                    Some(usage),
                ))
            }

            // A top-level `error` frame is terminal on the Responses wire (no
            // `response.completed` follows). Emit a final chunk with a
            // finish_reason so the buffer still synthesizes `[DONE]` rather than
            // leaving the client hanging.
            ResponsesAPIStreamEvent::Error { .. } => Ok(create_openai_chunk(
                "stream",
                "unknown",
                MessageDelta {
                    role: None,
                    content: None,
                    refusal: None,
                    function_call: None,
                    tool_calls: None,
                },
                Some(FinishReason::Stop),
                None,
            )),

            // Reasoning, lifecycle, content-part boundaries, unknown events: no
            // ChatCompletions representation. Skip via Err (matches the empty /
            // keep-alive handling above).
            _ => Err(TransformError::UnsupportedConversion(
                "Responses event has no ChatCompletions representation".to_string(),
            )),
        }
    }
}

/// Derive the ChatCompletions finish reason from a completed Responses response.
fn responses_finish_reason(response: &ResponsesAPIResponse) -> FinishReason {
    if response
        .output
        .iter()
        .any(|item| matches!(item, OutputItem::FunctionCall { .. }))
    {
        return FinishReason::ToolCalls;
    }

    let hit_max_tokens = matches!(
        &response.incomplete_details,
        Some(details) if matches!(details.reason, IncompleteReason::MaxOutputTokens)
    ) || matches!(response.status, ResponseStatus::Incomplete);
    if hit_max_tokens {
        return FinishReason::Length;
    }

    FinishReason::Stop
}

/// Convert Responses API usage (signed i32 fields) to ChatCompletions usage (u32).
fn responses_usage_to_openai(usage: Option<&ResponseUsage>) -> Usage {
    match usage {
        Some(usage) => Usage {
            prompt_tokens: usage.input_tokens.max(0) as u32,
            completion_tokens: usage.output_tokens.max(0) as u32,
            total_tokens: usage.total_tokens.max(0) as u32,
            prompt_tokens_details: usage.input_tokens_details.as_ref().map(|details| {
                PromptTokensDetails {
                    cached_tokens: Some(details.cached_tokens.max(0) as u32),
                    audio_tokens: None,
                }
            }),
            completion_tokens_details: usage.output_tokens_details.as_ref().map(|details| {
                CompletionTokensDetails {
                    reasoning_tokens: Some(details.reasoning_tokens.max(0) as u32),
                    audio_tokens: None,
                    accepted_prediction_tokens: None,
                    rejected_prediction_tokens: None,
                }
            }),
        },
        None => Usage::default(),
    }
}

#[cfg(test)]
mod responses_to_openai_tests {
    use super::*;

    fn event(json: &str) -> ResponsesAPIStreamEvent {
        serde_json::from_str(json).expect("valid Responses stream event")
    }

    /// The five usage fields (prompt/completion/total/cached/reasoning) must map
    /// through onto the terminal ChatCompletions chunk. Guards against a
    /// transpose (input<->output) or a dropped reasoning_tokens in a refactor —
    /// the only path any ChatCompletions client sees these billing numbers.
    #[test]
    fn completed_maps_all_usage_fields_onto_terminal_chunk() {
        let evt = event(
            r#"{"type":"response.completed","response":{"id":"resp_1","object":"response","created_at":1,"status":"completed","error":null,"incomplete_details":null,"model":"gpt-5.6","output":[],"usage":{"input_tokens":17,"output_tokens":16,"total_tokens":33,"input_tokens_details":{"cached_tokens":4},"output_tokens_details":{"reasoning_tokens":9}},"metadata":{}},"sequence_number":10}"#,
        );
        let chunk: ChatCompletionsStreamResponse = evt.try_into().unwrap();
        let usage = chunk.usage.expect("terminal chunk must carry usage");
        assert_eq!(usage.prompt_tokens, 17);
        assert_eq!(usage.completion_tokens, 16);
        assert_eq!(usage.total_tokens, 33);
        assert_eq!(
            usage.prompt_tokens_details.and_then(|d| d.cached_tokens),
            Some(4)
        );
        assert_eq!(
            usage
                .completion_tokens_details
                .and_then(|d| d.reasoning_tokens),
            Some(9)
        );
        assert_eq!(chunk.choices[0].finish_reason, Some(FinishReason::Stop));
    }

    /// `response.completed` whose output carries a function_call -> tool_calls.
    #[test]
    fn completed_with_function_call_maps_to_tool_calls_finish_reason() {
        let evt = event(
            r#"{"type":"response.completed","response":{"id":"resp_1","object":"response","created_at":1,"status":"completed","error":null,"incomplete_details":null,"model":"gpt-5.6","output":[{"type":"function_call","id":"fc_1","status":"completed","call_id":"call_a","name":"get_weather","arguments":"{}"}],"usage":null,"metadata":{}},"sequence_number":10}"#,
        );
        let chunk: ChatCompletionsStreamResponse = evt.try_into().unwrap();
        assert_eq!(
            chunk.choices[0].finish_reason,
            Some(FinishReason::ToolCalls)
        );
    }

    /// Terminal `response.incomplete` (max_output_tokens) -> finish_reason length,
    /// exercising the `responses_finish_reason` Length path.
    #[test]
    fn incomplete_max_tokens_maps_to_length_finish_reason() {
        let evt = event(
            r#"{"type":"response.incomplete","response":{"id":"resp_1","object":"response","created_at":1,"status":"incomplete","error":null,"incomplete_details":{"reason":"max_output_tokens"},"model":"gpt-5.6","output":[],"usage":{"input_tokens":20,"output_tokens":100,"total_tokens":120},"metadata":{}},"sequence_number":10}"#,
        );
        let chunk: ChatCompletionsStreamResponse = evt.try_into().unwrap();
        assert_eq!(chunk.choices[0].finish_reason, Some(FinishReason::Length));
        assert_eq!(chunk.usage.unwrap().completion_tokens, 100);
    }

    /// Terminal `response.failed` produces a terminal chunk with a finish_reason
    /// so the buffer synthesizes `[DONE]` rather than hanging.
    #[test]
    fn failed_maps_to_terminal_chunk_with_finish_reason() {
        let evt = event(
            r#"{"type":"response.failed","response":{"id":"resp_1","object":"response","created_at":1,"status":"failed","error":{"code":"server_error","message":"boom"},"incomplete_details":null,"model":"gpt-5.6","output":[],"usage":null,"metadata":{}},"sequence_number":10}"#,
        );
        let chunk: ChatCompletionsStreamResponse = evt.try_into().unwrap();
        assert!(chunk.choices[0].finish_reason.is_some());
    }

    /// A top-level `error` frame maps to a terminal chunk (finish_reason present).
    #[test]
    fn error_frame_maps_to_terminal_chunk() {
        let evt = event(
            r#"{"type":"error","code":"rate_limit_exceeded","message":"slow down","sequence_number":10}"#,
        );
        let chunk: ChatCompletionsStreamResponse = evt.try_into().unwrap();
        assert!(chunk.choices[0].finish_reason.is_some());
    }

    /// Negative Responses usage values must clamp to zero, not wrap.
    #[test]
    fn usage_negative_values_clamp_to_zero() {
        let usage: ResponseUsage =
            serde_json::from_str(r#"{"input_tokens":-1,"output_tokens":-5,"total_tokens":-3}"#)
                .unwrap();
        let out = responses_usage_to_openai(Some(&usage));
        assert_eq!(out.prompt_tokens, 0);
        assert_eq!(out.completion_tokens, 0);
        assert_eq!(out.total_tokens, 0);
    }
}
