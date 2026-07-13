use crate::apis::amazon_bedrock::{ContentBlockDelta, ConverseStreamEvent};
use crate::apis::anthropic::{
    MessagesContentBlock, MessagesContentDelta, MessagesMessageDelta, MessagesRole,
    MessagesStopReason, MessagesStreamEvent, MessagesStreamMessage, MessagesUsage,
};
use crate::apis::openai::{ChatCompletionsStreamResponse, ToolCallDelta};
use crate::apis::openai_responses::{
    IncompleteReason, OutputItem, ResponseUsage, ResponsesAPIResponse, ResponsesAPIStreamEvent,
};
use crate::clients::TransformError;
use serde_json::Value;

impl TryFrom<ChatCompletionsStreamResponse> for MessagesStreamEvent {
    type Error = TransformError;

    fn try_from(resp: ChatCompletionsStreamResponse) -> Result<Self, Self::Error> {
        if resp.choices.is_empty() {
            return Ok(MessagesStreamEvent::Ping);
        }

        let choice = &resp.choices[0];

        // Handle final chunk with usage
        let has_usage = resp.usage.is_some();
        if let Some(usage) = resp.usage {
            if let Some(finish_reason) = &choice.finish_reason {
                let anthropic_stop_reason: MessagesStopReason = finish_reason.clone().into();
                return Ok(MessagesStreamEvent::MessageDelta {
                    delta: MessagesMessageDelta {
                        stop_reason: anthropic_stop_reason,
                        stop_sequence: None,
                    },
                    usage: usage.into(),
                });
            }
        }

        // NOTE: We do NOT emit MessageStart here anymore!
        // The AnthropicMessagesStreamBuffer will inject message_start and content_block_start
        // when it sees the first content_block_delta. This solves the problem where OpenAI
        // sends both role and content in the same chunk - we can only return one event here,
        // so we prioritize the content and let the buffer handle lifecycle events.

        // Handle content delta (even if role is present in the same chunk)
        if let Some(content) = &choice.delta.content {
            if !content.is_empty() {
                return Ok(MessagesStreamEvent::ContentBlockDelta {
                    index: 0,
                    delta: MessagesContentDelta::TextDelta {
                        text: content.clone(),
                    },
                });
            }
        }

        // Handle tool calls
        if let Some(tool_calls) = &choice.delta.tool_calls {
            return convert_tool_call_deltas(tool_calls.clone());
        }

        // Handle finish reason - generate MessageDelta only (MessageStop comes later)
        if let Some(finish_reason) = &choice.finish_reason {
            // If we have usage data, it was already handled above
            // If not, we need to generate MessageDelta with default usage
            if !has_usage {
                let anthropic_stop_reason: MessagesStopReason = finish_reason.clone().into();
                return Ok(MessagesStreamEvent::MessageDelta {
                    delta: MessagesMessageDelta {
                        stop_reason: anthropic_stop_reason,
                        stop_sequence: None,
                    },
                    usage: MessagesUsage {
                        input_tokens: 0,
                        output_tokens: 0,
                        cache_creation_input_tokens: None,
                        cache_read_input_tokens: None,
                    },
                });
            }
            // If usage was already handled above, we don't need to do anything more here
            // MessageStop will be handled when [DONE] is encountered
        }

        // Default to ping for unhandled cases
        Ok(MessagesStreamEvent::Ping)
    }
}

impl From<MessagesStreamEvent> for String {
    fn from(val: MessagesStreamEvent) -> Self {
        let transformed_json = serde_json::to_string(&val).unwrap_or_default();
        let event_type = match &val {
            MessagesStreamEvent::MessageStart { .. } => "message_start",
            MessagesStreamEvent::ContentBlockStart { .. } => "content_block_start",
            MessagesStreamEvent::ContentBlockDelta { .. } => "content_block_delta",
            MessagesStreamEvent::ContentBlockStop { .. } => "content_block_stop",
            MessagesStreamEvent::MessageDelta { .. } => "message_delta",
            MessagesStreamEvent::MessageStop => "message_stop",
            MessagesStreamEvent::Ping => "ping",
        };

        let event = format!("event: {}\n", event_type);
        let data = format!("data: {}\n\n", transformed_json);
        event + &data
    }
}

impl TryFrom<ConverseStreamEvent> for MessagesStreamEvent {
    type Error = TransformError;

    fn try_from(event: ConverseStreamEvent) -> Result<Self, Self::Error> {
        match event {
            // MessageStart - convert to Anthropic MessageStart
            ConverseStreamEvent::MessageStart(start_event) => {
                let role = match start_event.role {
                    crate::apis::amazon_bedrock::ConversationRole::User => MessagesRole::User,
                    crate::apis::amazon_bedrock::ConversationRole::Assistant => {
                        MessagesRole::Assistant
                    }
                };

                Ok(MessagesStreamEvent::MessageStart {
                    message: MessagesStreamMessage {
                        id: format!(
                            "bedrock-stream-{}",
                            std::time::SystemTime::now()
                                .duration_since(std::time::UNIX_EPOCH)
                                .unwrap_or_default()
                                .as_nanos()
                        ),
                        obj_type: "message".to_string(),
                        role,
                        content: vec![],
                        model: "bedrock-model".to_string(),
                        stop_reason: None,
                        stop_sequence: None,
                        usage: MessagesUsage {
                            input_tokens: 0,
                            output_tokens: 0,
                            cache_creation_input_tokens: None,
                            cache_read_input_tokens: None,
                        },
                    },
                })
            }

            // ContentBlockStart - convert to Anthropic ContentBlockStart
            ConverseStreamEvent::ContentBlockStart(start_event) => {
                // Note: Bedrock sends tool_use_id and name at start, with input coming in subsequent deltas
                // Anthropic expects the same pattern, so we initialize with an empty input object
                match start_event.start {
                    crate::apis::amazon_bedrock::ContentBlockStart::ToolUse { tool_use } => {
                        Ok(MessagesStreamEvent::ContentBlockStart {
                            index: start_event.content_block_index as u32,
                            content_block: MessagesContentBlock::ToolUse {
                                id: tool_use.tool_use_id,
                                name: tool_use.name,
                                input: Value::Object(serde_json::Map::new()), // Empty - will be filled by deltas
                                cache_control: None,
                            },
                        })
                    }
                }
            }

            // ContentBlockDelta - convert to Anthropic ContentBlockDelta
            ConverseStreamEvent::ContentBlockDelta(delta_event) => {
                let delta = match delta_event.delta {
                    ContentBlockDelta::Text { text } => MessagesContentDelta::TextDelta { text },
                    ContentBlockDelta::ToolUse { tool_use } => {
                        MessagesContentDelta::InputJsonDelta {
                            partial_json: tool_use.input,
                        }
                    }
                };

                Ok(MessagesStreamEvent::ContentBlockDelta {
                    index: delta_event.content_block_index as u32,
                    delta,
                })
            }

            // ContentBlockStop - convert to Anthropic ContentBlockStop
            ConverseStreamEvent::ContentBlockStop(stop_event) => {
                Ok(MessagesStreamEvent::ContentBlockStop {
                    index: stop_event.content_block_index as u32,
                })
            }

            // MessageStop - convert to Anthropic MessageDelta with stop reason
            // Note: Bedrock sends Metadata separately with usage info, creating a second MessageDelta
            // The client should merge these or use the final one with complete usage
            ConverseStreamEvent::MessageStop(stop_event) => {
                let anthropic_stop_reason = match stop_event.stop_reason {
                    crate::apis::amazon_bedrock::StopReason::EndTurn => MessagesStopReason::EndTurn,
                    crate::apis::amazon_bedrock::StopReason::ToolUse => MessagesStopReason::ToolUse,
                    crate::apis::amazon_bedrock::StopReason::MaxTokens => {
                        MessagesStopReason::MaxTokens
                    }
                    crate::apis::amazon_bedrock::StopReason::StopSequence => {
                        MessagesStopReason::EndTurn
                    }
                    crate::apis::amazon_bedrock::StopReason::GuardrailIntervened => {
                        MessagesStopReason::Refusal
                    }
                    crate::apis::amazon_bedrock::StopReason::ContentFiltered => {
                        MessagesStopReason::Refusal
                    }
                };

                Ok(MessagesStreamEvent::MessageDelta {
                    delta: MessagesMessageDelta {
                        stop_reason: anthropic_stop_reason,
                        stop_sequence: None,
                    },
                    usage: MessagesUsage {
                        input_tokens: 0,
                        output_tokens: 0,
                        cache_creation_input_tokens: None,
                        cache_read_input_tokens: None,
                    },
                })
            }

            // Metadata - convert usage information to MessageDelta
            ConverseStreamEvent::Metadata(metadata_event) => {
                Ok(MessagesStreamEvent::MessageDelta {
                    delta: MessagesMessageDelta {
                        stop_reason: MessagesStopReason::EndTurn,
                        stop_sequence: None,
                    },
                    usage: MessagesUsage {
                        input_tokens: metadata_event.usage.input_tokens,
                        output_tokens: metadata_event.usage.output_tokens,
                        cache_creation_input_tokens: metadata_event.usage.cache_write_input_tokens,
                        cache_read_input_tokens: metadata_event.usage.cache_read_input_tokens,
                    },
                })
            }

            // Exception events - convert to Ping (could be enhanced to return error events)
            ConverseStreamEvent::InternalServerException(_)
            | ConverseStreamEvent::ModelStreamErrorException(_)
            | ConverseStreamEvent::ServiceUnavailableException(_)
            | ConverseStreamEvent::ThrottlingException(_)
            | ConverseStreamEvent::ValidationException(_) => {
                // TODO: Consider adding proper error handling/events
                Ok(MessagesStreamEvent::Ping)
            }
        }
    }
}

/// Direct, stateless mapping from an OpenAI Responses API stream event to a
/// single Anthropic Messages stream event.
///
/// Reasoning maps to Anthropic `thinking` blocks (with the encrypted reasoning
/// payload surfaced as a `signature_delta`), text maps to `text` blocks, and
/// function calls map to `tool_use` blocks. Lifecycle / no-op events collapse to
/// `Ping` (which the `AnthropicMessagesStreamBuffer` drops). The Anthropic block
/// `index` is the Responses `output_index`.
///
/// `MessageDelta` is emitted ONLY for the TERMINAL events `response.completed`,
/// `response.incomplete`, `response.failed`, and the top-level `error` frame —
/// the buffer keys its synthesized `message_stop` on seeing a `MessageDelta`, so
/// emitting one for any other event would close the stream prematurely, and NOT
/// emitting one on a terminal event would leave the stream unterminated (client
/// hang). Codex sends no `[DONE]`, so these are the only stream closers.
impl TryFrom<ResponsesAPIStreamEvent> for MessagesStreamEvent {
    type Error = TransformError;

    fn try_from(event: ResponsesAPIStreamEvent) -> Result<Self, Self::Error> {
        match event {
            // Output item added: opens a content block.
            ResponsesAPIStreamEvent::ResponseOutputItemAdded {
                output_index, item, ..
            } => match item {
                OutputItem::Reasoning { .. } => Ok(MessagesStreamEvent::ContentBlockStart {
                    index: output_index.max(0) as u32,
                    content_block: MessagesContentBlock::Thinking {
                        thinking: String::new(),
                        signature: None,
                        cache_control: None,
                    },
                }),
                OutputItem::Message { .. } => Ok(MessagesStreamEvent::ContentBlockStart {
                    index: output_index.max(0) as u32,
                    content_block: MessagesContentBlock::Text {
                        text: String::new(),
                        cache_control: None,
                    },
                }),
                OutputItem::FunctionCall { call_id, name, .. } => {
                    Ok(MessagesStreamEvent::ContentBlockStart {
                        index: output_index.max(0) as u32,
                        content_block: MessagesContentBlock::ToolUse {
                            id: call_id,
                            name: name.unwrap_or_default(),
                            input: Value::Object(serde_json::Map::new()),
                            cache_control: None,
                        },
                    })
                }
                // Other output item kinds are not surfaced as Anthropic blocks.
                _ => Ok(MessagesStreamEvent::Ping),
            },

            // Reasoning deltas (summary or raw text) -> thinking delta.
            ResponsesAPIStreamEvent::ResponseReasoningSummaryTextDelta {
                output_index,
                delta,
                ..
            }
            | ResponsesAPIStreamEvent::ResponseReasoningTextDelta {
                output_index,
                delta,
                ..
            } => Ok(MessagesStreamEvent::ContentBlockDelta {
                index: output_index.max(0) as u32,
                delta: MessagesContentDelta::ThinkingDelta { thinking: delta },
            }),

            // Output text delta -> text delta.
            ResponsesAPIStreamEvent::ResponseOutputTextDelta {
                output_index,
                delta,
                ..
            } => Ok(MessagesStreamEvent::ContentBlockDelta {
                index: output_index.max(0) as u32,
                delta: MessagesContentDelta::TextDelta { text: delta },
            }),

            // Function call argument deltas -> input_json delta.
            ResponsesAPIStreamEvent::ResponseFunctionCallArgumentsDelta {
                output_index,
                delta,
                ..
            } => Ok(MessagesStreamEvent::ContentBlockDelta {
                index: output_index.max(0) as u32,
                delta: MessagesContentDelta::InputJsonDelta {
                    partial_json: delta,
                },
            }),

            // Output item done: only a reasoning item carrying an encrypted payload
            // produces a signature delta; everything else is a no-op (the buffer
            // synthesizes the matching content_block_stop). Non-reasoning /
            // no-signature `output_item.done` events fall through to the catch-all.
            ResponsesAPIStreamEvent::ResponseOutputItemDone {
                output_index,
                item:
                    OutputItem::Reasoning {
                        encrypted_content: Some(signature),
                        ..
                    },
                ..
            } => Ok(MessagesStreamEvent::ContentBlockDelta {
                index: output_index.max(0) as u32,
                delta: MessagesContentDelta::SignatureDelta { signature },
            }),

            // Terminal events: carry stop_reason + usage. These are the ONLY
            // sources of MessageDelta. `response.incomplete` (truncation, e.g.
            // max_output_tokens) and `response.failed` (server error/moderation/
            // rate-limit) arrive INSTEAD OF `response.completed`; without a
            // MessageDelta the buffer never emits the closing ladder and the
            // client hangs on a truncated 200.
            ResponsesAPIStreamEvent::ResponseCompleted { response, .. }
            | ResponsesAPIStreamEvent::ResponseIncomplete { response, .. }
            | ResponsesAPIStreamEvent::ResponseFailed { response, .. } => {
                Ok(MessagesStreamEvent::MessageDelta {
                    delta: MessagesMessageDelta {
                        stop_reason: responses_stop_reason(&response),
                        stop_sequence: None,
                    },
                    usage: responses_usage_to_anthropic(response.usage.as_ref()),
                })
            }

            // A top-level `error` frame is terminal on the Responses wire (no
            // `response.completed` follows). Emit a MessageDelta so the stream
            // still closes cleanly rather than hanging; Anthropic has no
            // mid-stream error event to carry the code/message.
            ResponsesAPIStreamEvent::Error { .. } => Ok(MessagesStreamEvent::MessageDelta {
                delta: MessagesMessageDelta {
                    stop_reason: MessagesStopReason::EndTurn,
                    stop_sequence: None,
                },
                usage: responses_usage_to_anthropic(None),
            }),

            // Lifecycle, content-part boundaries, reasoning-summary part/done,
            // *.done text/reasoning events, arguments.done, unknown/unmodeled
            // events, and all other kinds are no-ops on the Anthropic wire.
            _ => Ok(MessagesStreamEvent::Ping),
        }
    }
}

/// Derive the Anthropic stop reason from a completed Responses API response.
fn responses_stop_reason(response: &ResponsesAPIResponse) -> MessagesStopReason {
    // A function call in the output means the model wants to invoke a tool.
    if response
        .output
        .iter()
        .any(|item| matches!(item, OutputItem::FunctionCall { .. }))
    {
        return MessagesStopReason::ToolUse;
    }

    // Truncated because the model hit its output token budget. `incomplete_details`
    // is populated on `response.incomplete` terminal events (and echoed on some
    // `response.completed` payloads with status "incomplete").
    let hit_max_tokens = matches!(
        &response.incomplete_details,
        Some(details) if matches!(details.reason, IncompleteReason::MaxOutputTokens)
    );
    if hit_max_tokens {
        return MessagesStopReason::MaxTokens;
    }

    MessagesStopReason::EndTurn
}

/// Convert Responses API usage (signed i32 fields) to Anthropic usage (u32),
/// clamping negatives to zero and mapping cached input tokens to the Anthropic
/// cache-read counter.
///
/// Responses `usage.input_tokens` INCLUDES cached tokens, but Anthropic
/// Messages semantics have `usage.input_tokens` EXCLUDE cache reads (which are
/// reported separately via `cache_read_input_tokens`). Subtract the cached
/// count so a cache hit doesn't get counted twice.
fn responses_usage_to_anthropic(usage: Option<&ResponseUsage>) -> MessagesUsage {
    match usage {
        Some(usage) => {
            let cached_tokens = usage
                .input_tokens_details
                .as_ref()
                .map(|details| details.cached_tokens.max(0) as u32);
            MessagesUsage {
                input_tokens: (usage.input_tokens.max(0) as u32)
                    .saturating_sub(cached_tokens.unwrap_or(0)),
                output_tokens: usage.output_tokens.max(0) as u32,
                cache_creation_input_tokens: None,
                cache_read_input_tokens: cached_tokens,
            }
        }
        None => MessagesUsage {
            input_tokens: 0,
            output_tokens: 0,
            cache_creation_input_tokens: None,
            cache_read_input_tokens: None,
        },
    }
}

/// Convert tool call deltas to Anthropic stream events
fn convert_tool_call_deltas(
    tool_calls: Vec<ToolCallDelta>,
) -> Result<MessagesStreamEvent, TransformError> {
    for tool_call in tool_calls {
        if let Some(id) = &tool_call.id {
            // Tool call start
            if let Some(function) = &tool_call.function {
                if let Some(name) = &function.name {
                    return Ok(MessagesStreamEvent::ContentBlockStart {
                        index: tool_call.index,
                        content_block: MessagesContentBlock::ToolUse {
                            id: id.clone(),
                            name: name.clone(),
                            input: Value::Object(serde_json::Map::new()),
                            cache_control: None,
                        },
                    });
                }
            }
        } else if let Some(function) = &tool_call.function {
            if let Some(arguments) = &function.arguments {
                // Tool arguments delta
                return Ok(MessagesStreamEvent::ContentBlockDelta {
                    index: tool_call.index,
                    delta: MessagesContentDelta::InputJsonDelta {
                        partial_json: arguments.clone(),
                    },
                });
            }
        }
    }

    // Fallback to ping if no valid tool call found
    Ok(MessagesStreamEvent::Ping)
}

#[cfg(test)]
mod responses_to_anthropic_tests {
    use super::*;
    use crate::apis::openai_responses::{OutputItem, OutputItemStatus, ResponsesAPIStreamEvent};

    fn reasoning_item(encrypted: Option<&str>) -> OutputItem {
        OutputItem::Reasoning {
            id: "rs_1".to_string(),
            summary: vec![],
            content: vec![],
            encrypted_content: encrypted.map(|s| s.to_string()),
            status: Some(OutputItemStatus::Completed),
        }
    }

    fn message_item() -> OutputItem {
        OutputItem::Message {
            id: "msg_1".to_string(),
            status: OutputItemStatus::InProgress,
            role: "assistant".to_string(),
            content: vec![],
        }
    }

    fn function_call_item() -> OutputItem {
        OutputItem::FunctionCall {
            id: "fc_1".to_string(),
            status: OutputItemStatus::InProgress,
            call_id: "call_abc".to_string(),
            name: Some("get_weather".to_string()),
            arguments: None,
        }
    }

    /// Build a `response.completed` event with the given output/status/incomplete
    /// details/usage JSON fragments.
    fn completed_event(
        output_json: &str,
        status: &str,
        incomplete_json: &str,
        usage_json: &str,
    ) -> ResponsesAPIStreamEvent {
        let json = format!(
            r#"{{"type":"response.completed","response":{{"id":"resp_1","object":"response","created_at":1,"status":"{status}","error":null,"incomplete_details":{incomplete_json},"model":"gpt-5.6","output":{output_json},"usage":{usage_json},"parallel_tool_calls":true,"tools":[],"tool_choice":"auto","temperature":1.0,"top_p":1.0,"metadata":{{}}}},"sequence_number":10}}"#
        );
        serde_json::from_str(&json).expect("valid response.completed json")
    }

    #[test]
    fn reasoning_item_added_maps_to_thinking_block_start() {
        let event = ResponsesAPIStreamEvent::ResponseOutputItemAdded {
            output_index: 0,
            item: reasoning_item(None),
            sequence_number: 2,
        };
        let out: MessagesStreamEvent = event.try_into().unwrap();
        match out {
            MessagesStreamEvent::ContentBlockStart {
                index,
                content_block:
                    MessagesContentBlock::Thinking {
                        thinking,
                        signature,
                        ..
                    },
            } => {
                assert_eq!(index, 0);
                assert_eq!(thinking, "");
                assert_eq!(signature, None);
            }
            other => panic!("expected thinking ContentBlockStart, got {other:?}"),
        }
    }

    #[test]
    fn reasoning_summary_text_delta_maps_to_thinking_delta() {
        let event = ResponsesAPIStreamEvent::ResponseReasoningSummaryTextDelta {
            item_id: "rs_1".to_string(),
            output_index: 0,
            summary_index: 0,
            delta: "pondering".to_string(),
            sequence_number: 3,
        };
        let out: MessagesStreamEvent = event.try_into().unwrap();
        match out {
            MessagesStreamEvent::ContentBlockDelta {
                index,
                delta: MessagesContentDelta::ThinkingDelta { thinking },
            } => {
                assert_eq!(index, 0);
                assert_eq!(thinking, "pondering");
            }
            other => panic!("expected ThinkingDelta, got {other:?}"),
        }
    }

    #[test]
    fn reasoning_text_delta_maps_to_thinking_delta() {
        let event = ResponsesAPIStreamEvent::ResponseReasoningTextDelta {
            item_id: "rs_1".to_string(),
            output_index: 0,
            content_index: 0,
            delta: "step".to_string(),
            sequence_number: 3,
        };
        let out: MessagesStreamEvent = event.try_into().unwrap();
        match out {
            MessagesStreamEvent::ContentBlockDelta {
                index,
                delta: MessagesContentDelta::ThinkingDelta { thinking },
            } => {
                assert_eq!(index, 0);
                assert_eq!(thinking, "step");
            }
            other => panic!("expected ThinkingDelta, got {other:?}"),
        }
    }

    #[test]
    fn reasoning_item_done_with_encrypted_content_maps_to_signature_delta() {
        let event = ResponsesAPIStreamEvent::ResponseOutputItemDone {
            output_index: 0,
            item: reasoning_item(Some("ZW5jcnlwdGVk")),
            sequence_number: 3,
        };
        let out: MessagesStreamEvent = event.try_into().unwrap();
        match out {
            MessagesStreamEvent::ContentBlockDelta {
                index,
                delta: MessagesContentDelta::SignatureDelta { signature },
            } => {
                assert_eq!(index, 0);
                assert_eq!(signature, "ZW5jcnlwdGVk");
            }
            other => panic!("expected SignatureDelta, got {other:?}"),
        }
    }

    #[test]
    fn reasoning_item_done_without_encrypted_content_maps_to_ping() {
        let event = ResponsesAPIStreamEvent::ResponseOutputItemDone {
            output_index: 0,
            item: reasoning_item(None),
            sequence_number: 3,
        };
        let out: MessagesStreamEvent = event.try_into().unwrap();
        assert!(matches!(out, MessagesStreamEvent::Ping));
    }

    #[test]
    fn message_item_added_maps_to_text_block_start() {
        let event = ResponsesAPIStreamEvent::ResponseOutputItemAdded {
            output_index: 1,
            item: message_item(),
            sequence_number: 4,
        };
        let out: MessagesStreamEvent = event.try_into().unwrap();
        match out {
            MessagesStreamEvent::ContentBlockStart {
                index,
                content_block: MessagesContentBlock::Text { text, .. },
            } => {
                assert_eq!(index, 1);
                assert_eq!(text, "");
            }
            other => panic!("expected text ContentBlockStart, got {other:?}"),
        }
    }

    #[test]
    fn output_text_delta_maps_to_text_delta() {
        let event = ResponsesAPIStreamEvent::ResponseOutputTextDelta {
            item_id: "msg_1".to_string(),
            output_index: 1,
            content_index: 0,
            delta: "Hi".to_string(),
            logprobs: vec![],
            obfuscation: None,
            sequence_number: 6,
        };
        let out: MessagesStreamEvent = event.try_into().unwrap();
        match out {
            MessagesStreamEvent::ContentBlockDelta {
                index,
                delta: MessagesContentDelta::TextDelta { text },
            } => {
                assert_eq!(index, 1);
                assert_eq!(text, "Hi");
            }
            other => panic!("expected TextDelta, got {other:?}"),
        }
    }

    #[test]
    fn function_call_item_added_maps_to_tool_use_block_start() {
        let event = ResponsesAPIStreamEvent::ResponseOutputItemAdded {
            output_index: 2,
            item: function_call_item(),
            sequence_number: 4,
        };
        let out: MessagesStreamEvent = event.try_into().unwrap();
        match out {
            MessagesStreamEvent::ContentBlockStart {
                index,
                content_block:
                    MessagesContentBlock::ToolUse {
                        id, name, input, ..
                    },
            } => {
                assert_eq!(index, 2);
                assert_eq!(id, "call_abc");
                assert_eq!(name, "get_weather");
                assert_eq!(input, serde_json::json!({}));
            }
            other => panic!("expected tool_use ContentBlockStart, got {other:?}"),
        }
    }

    #[test]
    fn function_call_arguments_delta_maps_to_input_json_delta() {
        let event = ResponsesAPIStreamEvent::ResponseFunctionCallArgumentsDelta {
            output_index: 2,
            item_id: "fc_1".to_string(),
            delta: "{\"city\":".to_string(),
            sequence_number: 5,
            call_id: Some("call_abc".to_string()),
            name: None,
        };
        let out: MessagesStreamEvent = event.try_into().unwrap();
        match out {
            MessagesStreamEvent::ContentBlockDelta {
                index,
                delta: MessagesContentDelta::InputJsonDelta { partial_json },
            } => {
                assert_eq!(index, 2);
                assert_eq!(partial_json, "{\"city\":");
            }
            other => panic!("expected InputJsonDelta, got {other:?}"),
        }
    }

    #[test]
    fn function_call_arguments_done_maps_to_ping() {
        let event = ResponsesAPIStreamEvent::ResponseFunctionCallArgumentsDone {
            output_index: 2,
            item_id: "fc_1".to_string(),
            arguments: "{}".to_string(),
            sequence_number: 6,
        };
        let out: MessagesStreamEvent = event.try_into().unwrap();
        assert!(matches!(out, MessagesStreamEvent::Ping));
    }

    /// Regression: Responses `usage.input_tokens` INCLUDES cached tokens, but
    /// Anthropic Messages `usage.input_tokens` EXCLUDES cache reads (reported
    /// separately via `cache_read_input_tokens`). Without subtracting, a cache
    /// hit was counted in both `input_tokens` AND `cache_read_input_tokens`,
    /// double-counting billed/reported tokens.
    #[test]
    fn completed_end_turn_maps_to_message_delta_with_usage() {
        let event = completed_event(
            "[]",
            "completed",
            "null",
            r#"{"input_tokens":17,"input_tokens_details":{"cached_tokens":5},"output_tokens":16,"total_tokens":33}"#,
        );
        let out: MessagesStreamEvent = event.try_into().unwrap();
        match out {
            MessagesStreamEvent::MessageDelta { delta, usage } => {
                assert_eq!(delta.stop_reason, MessagesStopReason::EndTurn);
                // 17 total input tokens minus 5 cached == 12 non-cached input tokens.
                assert_eq!(usage.input_tokens, 12);
                assert_eq!(usage.output_tokens, 16);
                assert_eq!(usage.cache_read_input_tokens, Some(5));
            }
            other => panic!("expected MessageDelta, got {other:?}"),
        }
    }

    /// Regression (Round-2 live defect): gpt-5.4's terminal `response.completed`
    /// carries `"reasoning":{"effort":"none",...}`. Before `ReasoningEffort::None`
    /// existed the whole event failed to deserialize (`unknown variant 'none'`) and
    /// was silently dropped, truncating the Anthropic ladder (no message_delta /
    /// message_stop). This is the exact live gpt-5.4 payload lifted from envoy.log.
    #[test]
    fn completed_with_reasoning_effort_none_deserializes_and_maps_to_message_delta() {
        let live = r#"{"type":"response.completed","response":{"id":"resp_0abd7f75f81d09a7016a552583aa248191ad085315fd8b07af","object":"response","created_at":1783965059,"status":"completed","background":false,"completed_at":1783965060,"error":null,"frequency_penalty":0.0,"incomplete_details":null,"instructions":"You are Codex, based on GPT-5.","max_output_tokens":null,"max_tool_calls":null,"model":"gpt-5.4","moderation":null,"output":[],"parallel_tool_calls":true,"presence_penalty":0.0,"previous_response_id":null,"prompt_cache_key":"32c04e62-7a32-4165-951b-6cd4226bb944","prompt_cache_retention":"24h","reasoning":{"context":"current_turn","effort":"none","mode":"standard","summary":null},"safety_identifier":"user-ASm7xuWg1H4kyWre5YNcPs87","service_tier":"default","store":false,"temperature":1.0,"text":{"format":{"type":"text"},"verbosity":"medium"},"tool_choice":"auto","tools":[],"top_logprobs":0,"top_p":0.98,"truncation":"disabled","usage":{"input_tokens":44,"input_tokens_details":{"cache_write_tokens":0,"cached_tokens":0},"output_tokens":7,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":51},"user":null,"metadata":{}},"sequence_number":10}"#;

        let event: ResponsesAPIStreamEvent =
            serde_json::from_str(live).expect("effort:\"none\" must deserialize");
        let out: MessagesStreamEvent = event.try_into().unwrap();
        match out {
            MessagesStreamEvent::MessageDelta { delta, usage } => {
                assert_eq!(delta.stop_reason, MessagesStopReason::EndTurn);
                assert_eq!(usage.input_tokens, 44);
                assert_eq!(usage.output_tokens, 7);
            }
            other => panic!("expected MessageDelta, got {other:?}"),
        }
    }

    #[test]
    fn completed_with_function_call_output_maps_to_tool_use_stop_reason() {
        let output = r#"[{"type":"function_call","id":"fc_1","status":"completed","call_id":"call_abc","name":"get_weather","arguments":"{}"}]"#;
        let event = completed_event(output, "completed", "null", "null");
        let out: MessagesStreamEvent = event.try_into().unwrap();
        match out {
            MessagesStreamEvent::MessageDelta { delta, .. } => {
                assert_eq!(delta.stop_reason, MessagesStopReason::ToolUse);
            }
            other => panic!("expected MessageDelta, got {other:?}"),
        }
    }

    #[test]
    fn completed_incomplete_max_tokens_maps_to_max_tokens_stop_reason() {
        let event = completed_event(
            "[]",
            "incomplete",
            r#"{"reason":"max_output_tokens"}"#,
            "null",
        );
        let out: MessagesStreamEvent = event.try_into().unwrap();
        match out {
            MessagesStreamEvent::MessageDelta { delta, .. } => {
                assert_eq!(delta.stop_reason, MessagesStopReason::MaxTokens);
            }
            other => panic!("expected MessageDelta, got {other:?}"),
        }
    }

    /// A terminal `response.incomplete` (truncation) must map to a MessageDelta
    /// so the Anthropic closing ladder is emitted — it arrives INSTEAD OF
    /// `response.completed`. Its max_output_tokens reason maps to `max_tokens`.
    #[test]
    fn incomplete_event_maps_to_message_delta_with_max_tokens() {
        let event: ResponsesAPIStreamEvent = serde_json::from_str(
            r#"{"type":"response.incomplete","response":{"id":"resp_1","object":"response","created_at":1,"status":"incomplete","error":null,"incomplete_details":{"reason":"max_output_tokens"},"model":"gpt-5.6","output":[],"usage":{"input_tokens":20,"output_tokens":100,"total_tokens":120},"metadata":{}},"sequence_number":9}"#,
        )
        .expect("response.incomplete must deserialize");
        assert!(matches!(
            event,
            ResponsesAPIStreamEvent::ResponseIncomplete { .. }
        ));
        let out: MessagesStreamEvent = event.try_into().unwrap();
        match out {
            MessagesStreamEvent::MessageDelta { delta, usage } => {
                assert_eq!(delta.stop_reason, MessagesStopReason::MaxTokens);
                assert_eq!(usage.input_tokens, 20);
                assert_eq!(usage.output_tokens, 100);
            }
            other => panic!("expected MessageDelta, got {other:?}"),
        }
    }

    /// A terminal `response.failed` (server error/moderation/rate-limit) must map
    /// to a MessageDelta so the stream still closes cleanly.
    #[test]
    fn failed_event_maps_to_message_delta() {
        let event: ResponsesAPIStreamEvent = serde_json::from_str(
            r#"{"type":"response.failed","response":{"id":"resp_1","object":"response","created_at":1,"status":"failed","error":{"code":"server_error","message":"boom"},"incomplete_details":null,"model":"gpt-5.6","output":[],"usage":null,"metadata":{}},"sequence_number":9}"#,
        )
        .expect("response.failed must deserialize");
        assert!(matches!(
            event,
            ResponsesAPIStreamEvent::ResponseFailed { .. }
        ));
        let out: MessagesStreamEvent = event.try_into().unwrap();
        assert!(matches!(out, MessagesStreamEvent::MessageDelta { .. }));
    }

    /// A `response.failed` whose `error.code` is not one this crate models must
    /// still deserialize (via the `ResponseErrorCode::Unknown` catch-all) so the
    /// terminal event is not silently dropped.
    #[test]
    fn failed_event_with_unmodeled_error_code_still_deserializes() {
        let event: ResponsesAPIStreamEvent = serde_json::from_str(
            r#"{"type":"response.failed","response":{"id":"resp_1","object":"response","created_at":1,"status":"failed","error":{"code":"moderation_blocked","message":"blocked"},"incomplete_details":null,"model":"gpt-5.6","output":[],"usage":null,"metadata":{}},"sequence_number":9}"#,
        )
        .expect("response.failed with unmodeled error code must deserialize");
        let out: MessagesStreamEvent = event.try_into().unwrap();
        assert!(matches!(out, MessagesStreamEvent::MessageDelta { .. }));
    }

    /// A top-level `error` frame is terminal on the Responses wire; it must map
    /// to a MessageDelta (not Ping) so the stream closes instead of hanging.
    #[test]
    fn error_event_maps_to_message_delta() {
        let event: ResponsesAPIStreamEvent = serde_json::from_str(
            r#"{"type":"error","code":"rate_limit_exceeded","message":"slow down","sequence_number":9}"#,
        )
        .expect("error frame must deserialize");
        assert!(matches!(event, ResponsesAPIStreamEvent::Error { .. }));
        let out: MessagesStreamEvent = event.try_into().unwrap();
        assert!(matches!(out, MessagesStreamEvent::MessageDelta { .. }));
    }

    #[test]
    fn lifecycle_events_map_to_ping() {
        let created: ResponsesAPIStreamEvent = serde_json::from_str(
            r#"{"type":"response.content_part.added","item_id":"msg_1","output_index":1,"content_index":0,"part":{"type":"output_text","text":"","annotations":[],"logprobs":[]},"sequence_number":5}"#,
        )
        .unwrap();
        let out: MessagesStreamEvent = created.try_into().unwrap();
        assert!(matches!(out, MessagesStreamEvent::Ping));
    }

    #[test]
    fn unknown_event_maps_to_ping() {
        let unknown: ResponsesAPIStreamEvent =
            serde_json::from_str(r#"{"type":"response.some_future_event","foo":1}"#).unwrap();
        assert!(matches!(unknown, ResponsesAPIStreamEvent::Unknown));
        let out: MessagesStreamEvent = unknown.try_into().unwrap();
        assert!(matches!(out, MessagesStreamEvent::Ping));
    }
}
