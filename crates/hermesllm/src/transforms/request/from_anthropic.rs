use crate::apis::amazon_bedrock::{
    AnyChoice, AutoChoice, ContentBlock, ConversationRole, ConverseRequest, ImageBlock,
    ImageSource, InferenceConfiguration, Message as BedrockMessage, SystemContentBlock,
    Tool as BedrockTool, ToolChoice as BedrockToolChoice, ToolChoiceSpec, ToolConfiguration,
    ToolInputSchema, ToolResultBlock, ToolResultContentBlock, ToolResultStatus, ToolSpecDefinition,
    ToolUseBlock,
};
use crate::apis::anthropic::{
    MessagesContentBlock, MessagesImageSource, MessagesMessage, MessagesMessageContent,
    MessagesRequest, MessagesRole, MessagesStopReason, MessagesSystemPrompt, MessagesTool,
    MessagesToolChoice, MessagesToolChoiceType, MessagesUsage, ToolResultContent,
};
use crate::apis::openai::{
    ChatCompletionsRequest, ContentPart, FinishReason, Function, FunctionChoice, Message,
    MessageContent, Role, Tool, ToolCall, ToolChoice, ToolChoiceType, Usage,
};
use crate::apis::openai_responses::{
    IncludeEnum, InputContent, InputItem, InputMessage, InputParam,
    MessageContent as ResponsesMessageContent, MessageRole as ResponsesMessageRole, NamedFunction,
    Reasoning, ReasoningEffort, ResponsesAPIRequest, Tool as ResponsesTool,
    ToolChoice as ResponsesToolChoice,
};
use crate::clients::TransformError;
use crate::transforms::lib::*;

type AnthropicMessagesRequest = MessagesRequest;

// Conversion from Anthropic MessagesRequest to OpenAI ChatCompletionsRequest
impl TryFrom<AnthropicMessagesRequest> for ChatCompletionsRequest {
    type Error = TransformError;

    fn try_from(req: AnthropicMessagesRequest) -> Result<Self, Self::Error> {
        let mut openai_messages: Vec<Message> = Vec::new();

        // Convert system prompt to system message if present
        if let Some(system) = req.system {
            openai_messages.push(system.into());
        }

        // Convert messages
        for message in req.messages {
            let converted_messages: Vec<Message> = message.try_into()?;
            openai_messages.extend(converted_messages);
        }

        // Convert tools and tool choice
        let openai_tools = req.tools.map(convert_anthropic_tools);
        let (openai_tool_choice, parallel_tool_calls) =
            convert_anthropic_tool_choice(req.tool_choice);

        let mut _chat_completions_req: ChatCompletionsRequest = ChatCompletionsRequest {
            model: req.model,
            messages: openai_messages,
            temperature: req.temperature,
            top_p: req.top_p,
            max_completion_tokens: Some(req.max_tokens),
            stream: req.stream,
            stop: req.stop_sequences,
            tools: openai_tools,
            tool_choice: openai_tool_choice,
            parallel_tool_calls,
            ..Default::default()
        };
        _chat_completions_req.suppress_max_tokens_if_o3();
        _chat_completions_req.fix_temperature_if_gpt5();
        Ok(_chat_completions_req)
    }
}

// Conversion from Anthropic MessagesRequest to OpenAI Responses API request.
//
// This is a DIRECT transform (no chaining through ChatCompletions) so that reasoning
// blocks survive: Anthropic `thinking`/`redacted_thinking` map onto Responses
// `reasoning` items with their signature carried as `encrypted_content`.
impl TryFrom<AnthropicMessagesRequest> for ResponsesAPIRequest {
    type Error = TransformError;

    fn try_from(req: AnthropicMessagesRequest) -> Result<Self, Self::Error> {
        // system -> instructions (Codex preamble is prepended later in normalize_for_upstream).
        let instructions = req.system.map(|system| match system {
            MessagesSystemPrompt::Single(text) => text,
            MessagesSystemPrompt::Blocks(blocks) => blocks.extract_text(),
        });

        // messages -> ordered input items.
        let mut input_items: Vec<InputItem> = Vec::new();
        for message in req.messages {
            append_responses_input_items(message, &mut input_items)?;
        }

        // tools -> flat function tools.
        let tools = req.tools.map(|tools| {
            tools
                .into_iter()
                .map(|tool| ResponsesTool::Function {
                    name: tool.name,
                    description: tool.description,
                    parameters: Some(tool.input_schema),
                    strict: None,
                })
                .collect::<Vec<_>>()
        });

        let (tool_choice, parallel_tool_calls) =
            convert_anthropic_tool_choice_responses(req.tool_choice);

        // Anthropic thinking config -> nested reasoning object + encrypted-content include.
        // `enabled` with a budget maps by the locked thresholds; `adaptive` (Claude Code's
        // default, no budget_tokens) maps to Medium; `disabled` emits no reasoning object.
        let reasoning = req
            .thinking
            .as_ref()
            .and_then(|thinking| match thinking.thinking_type.as_str() {
                "disabled" => None,
                "adaptive" => Some(ReasoningEffort::Medium),
                _ => Some(match thinking.budget_tokens.unwrap_or(0) {
                    b if b < 8000 => ReasoningEffort::Low,
                    b if b < 24000 => ReasoningEffort::Medium,
                    _ => ReasoningEffort::High,
                }),
            })
            .map(|effort| Reasoning {
                effort: Some(effort),
                summary: None,
            });
        let include = if reasoning.is_some() {
            Some(vec![IncludeEnum::ReasoningEncryptedContent])
        } else {
            None
        };

        // metadata.user_id -> user (if present); metadata itself is passed through.
        let user = req
            .metadata
            .as_ref()
            .and_then(|m| m.get("user_id"))
            .and_then(|v| v.as_str())
            .map(str::to_string);

        Ok(ResponsesAPIRequest {
            model: req.model,
            input: InputParam::Items(input_items),
            include,
            parallel_tool_calls,
            store: None,
            instructions,
            // stream is preserved verbatim so normalize_for_upstream can reject stream=false clearly.
            stream: req.stream,
            stream_options: None,
            conversation: None,
            tools,
            tool_choice,
            // Provider-agnostic here; normalize_for_upstream strips it for ChatGPT upstream.
            max_output_tokens: Some(req.max_tokens as i32),
            temperature: req.temperature,
            top_p: req.top_p,
            metadata: req.metadata,
            previous_response_id: None,
            modalities: None,
            audio: None,
            text: None,
            reasoning,
            truncation: None,
            user,
            max_tool_calls: None,
            service_tier: None,
            background: None,
            top_logprobs: None,
            // stop_sequences and top_k are dropped: the Responses API has no equivalent.
        })
    }
}

/// Append the Responses API input items for a single Anthropic message, preserving order.
///
/// Consecutive text blocks fold into a single plain-string `Message` item (the proven-live
/// shape); image blocks attach to that message as typed `input_image` content. Reasoning,
/// tool-use and tool-result blocks flush any pending message and emit their own items so the
/// replayed order (reasoning -> message -> function call/output) is preserved.
fn append_responses_input_items(
    message: MessagesMessage,
    items: &mut Vec<InputItem>,
) -> Result<(), TransformError> {
    let role = match message.role {
        MessagesRole::User => ResponsesMessageRole::User,
        MessagesRole::Assistant => ResponsesMessageRole::Assistant,
        MessagesRole::System => ResponsesMessageRole::System,
    };

    match message.content {
        MessagesMessageContent::Single(text) => {
            items.push(InputItem::Message(InputMessage {
                role,
                content: ResponsesMessageContent::Text(text),
            }));
        }
        MessagesMessageContent::Blocks(blocks) => {
            let mut text_segments: Vec<String> = Vec::new();
            let mut image_contents: Vec<InputContent> = Vec::new();

            for block in blocks {
                match block {
                    MessagesContentBlock::Text { text, .. } => {
                        text_segments.push(text);
                    }
                    MessagesContentBlock::Image { source } => {
                        let image_url = match source {
                            MessagesImageSource::Base64 { media_type, data } => {
                                format!("data:{};base64,{}", media_type, data)
                            }
                            MessagesImageSource::Url { url } => url,
                        };
                        image_contents.push(InputContent::InputImage {
                            image_url,
                            detail: None,
                        });
                    }
                    MessagesContentBlock::Thinking { signature, .. } => {
                        flush_responses_message(
                            &role,
                            &mut text_segments,
                            &mut image_contents,
                            items,
                        );
                        // id: None is deliberate: normalize only drops id-bearing reasoning items.
                        items.push(InputItem::Reasoning {
                            item_type: "reasoning".to_string(),
                            id: None,
                            summary: Vec::new(),
                            content: Vec::new(),
                            encrypted_content: signature,
                        });
                    }
                    MessagesContentBlock::RedactedThinking { data, .. } => {
                        flush_responses_message(
                            &role,
                            &mut text_segments,
                            &mut image_contents,
                            items,
                        );
                        items.push(InputItem::Reasoning {
                            item_type: "reasoning".to_string(),
                            id: None,
                            summary: Vec::new(),
                            content: Vec::new(),
                            encrypted_content: Some(data),
                        });
                    }
                    MessagesContentBlock::ToolUse {
                        id, name, input, ..
                    } => {
                        flush_responses_message(
                            &role,
                            &mut text_segments,
                            &mut image_contents,
                            items,
                        );
                        items.push(InputItem::FunctionCall {
                            item_type: "function_call".to_string(),
                            id: None,
                            name,
                            arguments: serde_json::to_string(&input)?,
                            call_id: id,
                        });
                    }
                    MessagesContentBlock::ToolResult {
                        tool_use_id,
                        content,
                        ..
                    } => {
                        flush_responses_message(
                            &role,
                            &mut text_segments,
                            &mut image_contents,
                            items,
                        );
                        items.push(InputItem::FunctionCallOutput {
                            item_type: "function_call_output".to_string(),
                            call_id: tool_use_id,
                            output: serde_json::Value::String(content.extract_text()),
                        });
                    }
                    // Other block kinds (documents, server/MCP tool traffic) have no Responses
                    // API input equivalent and are dropped.
                    _ => {}
                }
            }

            flush_responses_message(&role, &mut text_segments, &mut image_contents, items);
        }
    }

    Ok(())
}

/// Flush accumulated text/image content into a single `Message` input item.
///
/// Text-only content becomes plain-string message content; when images are present the message
/// carries a typed content array (`input_text`/`output_text` + `input_image`).
fn flush_responses_message(
    role: &ResponsesMessageRole,
    text_segments: &mut Vec<String>,
    image_contents: &mut Vec<InputContent>,
    items: &mut Vec<InputItem>,
) {
    if text_segments.is_empty() && image_contents.is_empty() {
        return;
    }

    let content = if image_contents.is_empty() {
        ResponsesMessageContent::Text(text_segments.join("\n"))
    } else {
        let mut contents: Vec<InputContent> = Vec::new();
        if !text_segments.is_empty() {
            let text = text_segments.join("\n");
            contents.push(match role {
                ResponsesMessageRole::Assistant => InputContent::OutputText { text },
                _ => InputContent::InputText { text },
            });
        }
        contents.append(image_contents);
        ResponsesMessageContent::Items(contents)
    };

    items.push(InputItem::Message(InputMessage {
        role: role.clone(),
        content,
    }));

    text_segments.clear();
    image_contents.clear();
}

/// Convert an Anthropic tool choice into a Responses API tool choice + parallel-calls flag.
fn convert_anthropic_tool_choice_responses(
    tool_choice: Option<MessagesToolChoice>,
) -> (Option<ResponsesToolChoice>, Option<bool>) {
    match tool_choice {
        Some(choice) => {
            let responses_choice = match choice.kind {
                MessagesToolChoiceType::Auto => {
                    Some(ResponsesToolChoice::String("auto".to_string()))
                }
                MessagesToolChoiceType::Any => {
                    Some(ResponsesToolChoice::String("required".to_string()))
                }
                MessagesToolChoiceType::None => {
                    Some(ResponsesToolChoice::String("none".to_string()))
                }
                MessagesToolChoiceType::Tool => {
                    choice.name.map(|name| ResponsesToolChoice::Named {
                        tool_type: "function".to_string(),
                        function: NamedFunction { name },
                    })
                }
            };
            let parallel = choice.disable_parallel_tool_use.map(|disable| !disable);
            (responses_choice, parallel)
        }
        None => (None, None),
    }
}

// Conversion from Anthropic MessagesRequest to Amazon Bedrock ConverseRequest
impl TryFrom<AnthropicMessagesRequest> for ConverseRequest {
    type Error = TransformError;

    fn try_from(req: AnthropicMessagesRequest) -> Result<Self, Self::Error> {
        // Convert system prompt to SystemContentBlock if present
        let system: Option<Vec<SystemContentBlock>> = req.system.map(|system_prompt| {
            let text = match system_prompt {
                MessagesSystemPrompt::Single(text) => text,
                MessagesSystemPrompt::Blocks(blocks) => blocks.extract_text(),
            };
            vec![SystemContentBlock::Text { text }]
        });

        // Convert messages to Bedrock format
        let messages = if req.messages.is_empty() {
            None
        } else {
            let mut bedrock_messages = Vec::new();
            for anthropic_message in req.messages {
                let bedrock_message: BedrockMessage = anthropic_message.try_into()?;
                bedrock_messages.push(bedrock_message);
            }
            Some(bedrock_messages)
        };

        // Build inference configuration
        // Anthropic always requires max_tokens, so we should always include inferenceConfig
        let inference_config = Some(InferenceConfiguration {
            max_tokens: Some(req.max_tokens),
            temperature: req.temperature,
            top_p: req.top_p,
            stop_sequences: req.stop_sequences,
        });

        // Convert tools and tool choice to ToolConfiguration
        // Only include toolConfig if we have actual tools (Bedrock requires at least 1 tool)
        let tool_config = req.tools.and_then(|anthropic_tools| {
            if anthropic_tools.is_empty() {
                return None;
            }

            let tools = anthropic_tools
                .into_iter()
                .map(|tool| BedrockTool::ToolSpec {
                    tool_spec: ToolSpecDefinition {
                        name: tool.name,
                        description: tool.description,
                        input_schema: ToolInputSchema {
                            json: tool.input_schema,
                        },
                    },
                })
                .collect();

            let tool_choice = req.tool_choice.map(|choice| {
                match choice.kind {
                    MessagesToolChoiceType::Auto => BedrockToolChoice::Auto {
                        auto: AutoChoice {},
                    },
                    MessagesToolChoiceType::Any => BedrockToolChoice::Any { any: AnyChoice {} },
                    MessagesToolChoiceType::None => BedrockToolChoice::Auto {
                        auto: AutoChoice {},
                    }, // Bedrock doesn't have explicit "none"
                    MessagesToolChoiceType::Tool => {
                        if let Some(name) = choice.name {
                            BedrockToolChoice::Tool {
                                tool: ToolChoiceSpec { name },
                            }
                        } else {
                            BedrockToolChoice::Auto {
                                auto: AutoChoice {},
                            }
                        }
                    }
                }
            });

            Some(ToolConfiguration {
                tools: Some(tools),
                tool_choice,
            })
        });

        Ok(ConverseRequest {
            model_id: req.model,
            messages,
            system,
            inference_config,
            tool_config,
            stream: req.stream.unwrap_or(false),
            guardrail_config: None,
            additional_model_request_fields: None,
            additional_model_response_field_paths: None,
            performance_config: None,
            prompt_variables: None,
            request_metadata: None,
            metadata: None,
        })
    }
}

// Message Conversions
impl TryFrom<MessagesMessage> for Vec<Message> {
    type Error = TransformError;

    fn try_from(message: MessagesMessage) -> Result<Self, Self::Error> {
        let mut result = Vec::new();

        match message.content {
            MessagesMessageContent::Single(text) => {
                result.push(Message {
                    role: message.role.into(),
                    content: Some(MessageContent::Text(text)),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                });
            }
            MessagesMessageContent::Blocks(blocks) => {
                let (content_parts, tool_calls, tool_results) = blocks.split_for_openai()?;
                // Add tool result messages
                for (tool_use_id, result_text, _is_error) in tool_results {
                    result.push(Message {
                        role: Role::Tool,
                        content: Some(MessageContent::Text(result_text)),
                        name: None,
                        tool_calls: None,
                        tool_call_id: Some(tool_use_id),
                    });
                }

                // Only create main message if there's actual content or tool calls
                // Skip creating empty content messages (e.g., when message only contains tool_result blocks)
                if !content_parts.is_empty() || !tool_calls.is_empty() {
                    let content = build_openai_content(content_parts, &tool_calls);
                    let main_message = Message {
                        role: message.role.into(),
                        content,
                        name: None,
                        tool_calls: if tool_calls.is_empty() {
                            None
                        } else {
                            Some(tool_calls)
                        },
                        tool_call_id: None,
                    };
                    result.push(main_message);
                }
            }
        }

        Ok(result)
    }
}

// Role Conversions
impl From<MessagesRole> for Role {
    fn from(val: MessagesRole) -> Self {
        match val {
            MessagesRole::User => Role::User,
            MessagesRole::Assistant => Role::Assistant,
            MessagesRole::System => Role::System,
        }
    }
}

impl From<FinishReason> for MessagesStopReason {
    fn from(val: FinishReason) -> Self {
        match val {
            FinishReason::Stop => MessagesStopReason::EndTurn,
            FinishReason::Length => MessagesStopReason::MaxTokens,
            FinishReason::ToolCalls => MessagesStopReason::ToolUse,
            FinishReason::ContentFilter => MessagesStopReason::Refusal,
            FinishReason::FunctionCall => MessagesStopReason::ToolUse,
        }
    }
}

impl From<Usage> for MessagesUsage {
    fn from(val: Usage) -> Self {
        MessagesUsage {
            input_tokens: val.prompt_tokens,
            output_tokens: val.completion_tokens,
            cache_creation_input_tokens: None,
            cache_read_input_tokens: None,
        }
    }
}

// System Prompt Conversions
impl From<MessagesSystemPrompt> for Message {
    fn from(val: MessagesSystemPrompt) -> Self {
        let system_content = match val {
            MessagesSystemPrompt::Single(text) => MessageContent::Text(text),
            MessagesSystemPrompt::Blocks(blocks) => MessageContent::Text(blocks.extract_text()),
        };

        Message {
            role: Role::System,
            content: Some(system_content),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }
}

//Utility Functions
/// Convert Anthropic tools to OpenAI format
fn convert_anthropic_tools(tools: Vec<MessagesTool>) -> Vec<Tool> {
    tools
        .into_iter()
        .map(|tool| Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: tool.name,
                description: tool.description,
                parameters: tool.input_schema,
                strict: None,
            },
        })
        .collect()
}

/// Convert Anthropic tool choice to OpenAI format
fn convert_anthropic_tool_choice(
    tool_choice: Option<MessagesToolChoice>,
) -> (Option<ToolChoice>, Option<bool>) {
    match tool_choice {
        Some(choice) => {
            let openai_choice = match choice.kind {
                MessagesToolChoiceType::Auto => ToolChoice::Type(ToolChoiceType::Auto),
                MessagesToolChoiceType::Any => ToolChoice::Type(ToolChoiceType::Required),
                MessagesToolChoiceType::None => ToolChoice::Type(ToolChoiceType::None),
                MessagesToolChoiceType::Tool => {
                    if let Some(name) = choice.name {
                        ToolChoice::Function {
                            choice_type: "function".to_string(),
                            function: FunctionChoice { name },
                        }
                    } else {
                        ToolChoice::Type(ToolChoiceType::Auto)
                    }
                }
            };
            let parallel = choice.disable_parallel_tool_use.map(|disable| !disable);
            (Some(openai_choice), parallel)
        }
        None => (None, None),
    }
}

/// Build OpenAI message content from parts and tool calls
fn build_openai_content(
    content_parts: Vec<ContentPart>,
    tool_calls: &[ToolCall],
) -> Option<MessageContent> {
    if content_parts.is_empty() && !tool_calls.is_empty() {
        // For assistant messages with only tool calls, content is optional
        None
    } else if content_parts.len() == 1 && tool_calls.is_empty() {
        match &content_parts[0] {
            ContentPart::Text { text } => Some(MessageContent::Text(text.clone())),
            _ => Some(MessageContent::Parts(content_parts)),
        }
    } else if content_parts.is_empty() {
        Some(MessageContent::Text("".to_string()))
    } else {
        Some(MessageContent::Parts(content_parts))
    }
}

impl TryFrom<MessagesMessage> for BedrockMessage {
    type Error = TransformError;

    fn try_from(message: MessagesMessage) -> Result<Self, Self::Error> {
        let role = match message.role {
            MessagesRole::User => ConversationRole::User,
            MessagesRole::Assistant => ConversationRole::Assistant,
            MessagesRole::System => {
                return Err(TransformError::UnsupportedConversion(
                    "System messages must be set via the system prompt, not messages".to_string(),
                ));
            }
        };

        let mut content_blocks = Vec::new();

        // Convert content blocks
        match message.content {
            MessagesMessageContent::Single(text) => {
                if !text.is_empty() {
                    content_blocks.push(ContentBlock::Text { text });
                }
            }
            MessagesMessageContent::Blocks(blocks) => {
                for block in blocks {
                    match block {
                        crate::apis::anthropic::MessagesContentBlock::Text { text, .. }
                            if !text.is_empty() =>
                        {
                            content_blocks.push(ContentBlock::Text { text });
                        }
                        crate::apis::anthropic::MessagesContentBlock::ToolUse {
                            id,
                            name,
                            input,
                            ..
                        } => {
                            content_blocks.push(ContentBlock::ToolUse {
                                tool_use: ToolUseBlock {
                                    tool_use_id: id,
                                    name,
                                    input,
                                },
                            });
                        }
                        crate::apis::anthropic::MessagesContentBlock::ToolResult {
                            tool_use_id,
                            is_error,
                            content,
                            ..
                        } => {
                            // Convert Anthropic ToolResultContent to Bedrock ToolResultContentBlock
                            let tool_result_content = match content {
                                ToolResultContent::Text(text) => {
                                    vec![ToolResultContentBlock::Text { text }]
                                }
                                ToolResultContent::Blocks(blocks) => {
                                    let mut result_blocks = Vec::new();
                                    for result_block in blocks {
                                        if let crate::apis::anthropic::MessagesContentBlock::Text { text, .. } = result_block {
                                            result_blocks.push(ToolResultContentBlock::Text { text });
                                        }
                                    }
                                    result_blocks
                                }
                            };

                            // Ensure we have at least one content block
                            let final_content = if tool_result_content.is_empty() {
                                vec![ToolResultContentBlock::Text {
                                    text: " ".to_string(),
                                }]
                            } else {
                                tool_result_content
                            };

                            let status = if is_error.unwrap_or(false) {
                                Some(ToolResultStatus::Error)
                            } else {
                                Some(ToolResultStatus::Success)
                            };

                            content_blocks.push(ContentBlock::ToolResult {
                                tool_result: ToolResultBlock {
                                    tool_use_id,
                                    content: final_content,
                                    status,
                                },
                            });
                        }
                        crate::apis::anthropic::MessagesContentBlock::Image { source } => {
                            // Convert Anthropic image to Bedrock image format
                            match source {
                                crate::apis::anthropic::MessagesImageSource::Base64 {
                                    media_type,
                                    data,
                                } => {
                                    content_blocks.push(ContentBlock::Image {
                                        image: ImageBlock {
                                            source: ImageSource::Base64 { media_type, data },
                                        },
                                    });
                                }
                                crate::apis::anthropic::MessagesImageSource::Url { .. } => {
                                    // Bedrock doesn't support URL-based images, skip for now
                                    // Could potentially download and convert to base64, but not implemented
                                }
                            }
                        }
                        // Skip other content types for now (Thinking, Document, etc.)
                        _ => {}
                    }
                }
            }
        }

        // Ensure we have at least one content block
        if content_blocks.is_empty() {
            content_blocks.push(ContentBlock::Text {
                text: " ".to_string(),
            });
        }

        Ok(BedrockMessage {
            role,
            content: content_blocks,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::apis::amazon_bedrock::{
        ContentBlock, ConversationRole, ConverseRequest, SystemContentBlock,
        ToolChoice as BedrockToolChoice,
    };
    use crate::apis::anthropic::{
        MessagesMessage, MessagesMessageContent, MessagesRequest, MessagesRole,
        MessagesSystemPrompt, MessagesTool, MessagesToolChoice, MessagesToolChoiceType,
    };
    use serde_json::json;

    #[test]
    fn test_anthropic_to_bedrock_basic_request() {
        let anthropic_request = MessagesRequest {
            model: "claude-3-5-sonnet-20241022".to_string(),
            messages: vec![MessagesMessage {
                role: MessagesRole::User,
                content: MessagesMessageContent::Single("Hello, how are you?".to_string()),
            }],
            max_tokens: 1000,
            container: None,
            mcp_servers: None,
            system: Some(MessagesSystemPrompt::Single(
                "You are a helpful assistant.".to_string(),
            )),
            metadata: None,
            service_tier: None,
            thinking: None,
            temperature: Some(0.7),
            top_p: Some(0.9),
            top_k: None,
            stream: Some(false),
            stop_sequences: Some(vec!["STOP".to_string()]),
            tools: None,
            tool_choice: None,
        };

        let bedrock_request: ConverseRequest = anthropic_request.try_into().unwrap();

        assert_eq!(bedrock_request.model_id, "claude-3-5-sonnet-20241022");
        assert!(bedrock_request.system.is_some());
        assert_eq!(bedrock_request.system.as_ref().unwrap().len(), 1);
        assert!(bedrock_request.messages.is_some());
        let messages = bedrock_request.messages.as_ref().unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].role, ConversationRole::User);

        if let ContentBlock::Text { text } = &messages[0].content[0] {
            assert_eq!(text, "Hello, how are you?");
        } else {
            panic!("Expected text content block");
        }

        let inference_config = bedrock_request.inference_config.as_ref().unwrap();
        assert_eq!(inference_config.temperature, Some(0.7));
        assert_eq!(inference_config.top_p, Some(0.9));
        assert_eq!(inference_config.max_tokens, Some(1000));
        assert_eq!(
            inference_config.stop_sequences,
            Some(vec!["STOP".to_string()])
        );
    }

    #[test]
    fn test_anthropic_to_bedrock_with_tools() {
        let anthropic_request = MessagesRequest {
            model: "claude-3-5-sonnet-20241022".to_string(),
            messages: vec![MessagesMessage {
                role: MessagesRole::User,
                content: MessagesMessageContent::Single("What's the weather like?".to_string()),
            }],
            max_tokens: 1000,
            container: None,
            mcp_servers: None,
            system: None,
            metadata: None,
            service_tier: None,
            thinking: None,
            temperature: None,
            top_p: None,
            top_k: None,
            stream: None,
            stop_sequences: None,
            tools: Some(vec![MessagesTool {
                name: "get_weather".to_string(),
                description: Some("Get current weather information".to_string()),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city name"
                        }
                    },
                    "required": ["location"]
                }),
            }]),
            tool_choice: Some(MessagesToolChoice {
                kind: MessagesToolChoiceType::Tool,
                name: Some("get_weather".to_string()),
                disable_parallel_tool_use: None,
            }),
        };

        let bedrock_request: ConverseRequest = anthropic_request.try_into().unwrap();

        assert_eq!(bedrock_request.model_id, "claude-3-5-sonnet-20241022");
        assert!(bedrock_request.tool_config.is_some());

        let tool_config = bedrock_request.tool_config.as_ref().unwrap();
        assert!(tool_config.tools.is_some());
        let tools = tool_config.tools.as_ref().unwrap();
        assert_eq!(tools.len(), 1);
        let crate::apis::amazon_bedrock::Tool::ToolSpec { tool_spec } = &tools[0];
        assert_eq!(tool_spec.name, "get_weather");
        assert_eq!(
            tool_spec.description,
            Some("Get current weather information".to_string())
        );

        if let Some(BedrockToolChoice::Tool { tool }) = &tool_config.tool_choice {
            assert_eq!(tool.name, "get_weather");
        } else {
            panic!("Expected specific tool choice");
        }
    }

    #[test]
    fn test_anthropic_to_bedrock_auto_tool_choice() {
        let anthropic_request = MessagesRequest {
            model: "claude-3-5-sonnet-20241022".to_string(),
            messages: vec![MessagesMessage {
                role: MessagesRole::User,
                content: MessagesMessageContent::Single("Help me with something".to_string()),
            }],
            max_tokens: 500,
            container: None,
            mcp_servers: None,
            system: None,
            metadata: None,
            service_tier: None,
            thinking: None,
            temperature: None,
            top_p: None,
            top_k: None,
            stream: None,
            stop_sequences: None,
            tools: Some(vec![MessagesTool {
                name: "help_tool".to_string(),
                description: Some("A helpful tool".to_string()),
                input_schema: json!({
                    "type": "object",
                    "properties": {}
                }),
            }]),
            tool_choice: Some(MessagesToolChoice {
                kind: MessagesToolChoiceType::Auto,
                name: None,
                disable_parallel_tool_use: None,
            }),
        };

        let bedrock_request: ConverseRequest = anthropic_request.try_into().unwrap();

        assert!(bedrock_request.tool_config.is_some());
        let tool_config = bedrock_request.tool_config.as_ref().unwrap();
        assert!(matches!(
            tool_config.tool_choice,
            Some(BedrockToolChoice::Auto { .. })
        ));
    }

    #[test]
    fn test_anthropic_to_bedrock_multi_message_conversation() {
        let anthropic_request = MessagesRequest {
            model: "claude-3-5-sonnet-20241022".to_string(),
            messages: vec![
                MessagesMessage {
                    role: MessagesRole::User,
                    content: MessagesMessageContent::Single("Hello".to_string()),
                },
                MessagesMessage {
                    role: MessagesRole::Assistant,
                    content: MessagesMessageContent::Single(
                        "Hi there! How can I help you?".to_string(),
                    ),
                },
                MessagesMessage {
                    role: MessagesRole::User,
                    content: MessagesMessageContent::Single("What's 2+2?".to_string()),
                },
            ],
            max_tokens: 100,
            container: None,
            mcp_servers: None,
            system: Some(MessagesSystemPrompt::Single("Be concise".to_string())),
            metadata: None,
            service_tier: None,
            thinking: None,
            temperature: Some(0.5),
            top_p: None,
            top_k: None,
            stream: None,
            stop_sequences: None,
            tools: None,
            tool_choice: None,
        };

        let bedrock_request: ConverseRequest = anthropic_request.try_into().unwrap();

        assert!(bedrock_request.messages.is_some());
        let messages = bedrock_request.messages.as_ref().unwrap();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0].role, ConversationRole::User);
        assert_eq!(messages[1].role, ConversationRole::Assistant);
        assert_eq!(messages[2].role, ConversationRole::User);

        // Check system prompt
        assert!(bedrock_request.system.is_some());
        if let SystemContentBlock::Text { text } = &bedrock_request.system.as_ref().unwrap()[0] {
            assert_eq!(text, "Be concise");
        } else {
            panic!("Expected system text block");
        }
    }

    #[test]
    fn test_anthropic_message_to_bedrock_conversion() {
        let anthropic_message = MessagesMessage {
            role: MessagesRole::User,
            content: MessagesMessageContent::Single("Test message".to_string()),
        };

        let bedrock_message: BedrockMessage = anthropic_message.try_into().unwrap();

        assert_eq!(bedrock_message.role, ConversationRole::User);
        assert_eq!(bedrock_message.content.len(), 1);

        if let ContentBlock::Text { text } = &bedrock_message.content[0] {
            assert_eq!(text, "Test message");
        } else {
            panic!("Expected text content block");
        }
    }

    #[test]
    fn test_anthropic_to_responses_multi_turn_reasoning_and_tools() {
        use crate::apis::anthropic::{MessagesContentBlock, ThinkingConfig, ToolResultContent};

        let anthropic_request = MessagesRequest {
            model: "claude-sonnet-4".to_string(),
            messages: vec![
                MessagesMessage {
                    role: MessagesRole::User,
                    content: MessagesMessageContent::Single("What's the weather?".to_string()),
                },
                MessagesMessage {
                    role: MessagesRole::Assistant,
                    content: MessagesMessageContent::Blocks(vec![
                        MessagesContentBlock::Thinking {
                            thinking: "The user wants weather info".to_string(),
                            signature: Some("sig-123".to_string()),
                            cache_control: None,
                        },
                        MessagesContentBlock::Text {
                            text: "Let me check the weather.".to_string(),
                            cache_control: None,
                        },
                        MessagesContentBlock::ToolUse {
                            id: "toolu_1".to_string(),
                            name: "get_weather".to_string(),
                            input: json!({"location": "Paris"}),
                            cache_control: None,
                        },
                    ]),
                },
                MessagesMessage {
                    role: MessagesRole::User,
                    content: MessagesMessageContent::Blocks(vec![
                        MessagesContentBlock::ToolResult {
                            tool_use_id: "toolu_1".to_string(),
                            is_error: None,
                            content: ToolResultContent::Text("Sunny, 24C".to_string()),
                            cache_control: None,
                        },
                    ]),
                },
            ],
            max_tokens: 500,
            container: None,
            mcp_servers: None,
            system: Some(MessagesSystemPrompt::Single(
                "You are a helpful assistant.".to_string(),
            )),
            metadata: None,
            service_tier: None,
            thinking: Some(ThinkingConfig {
                thinking_type: "enabled".to_string(),
                budget_tokens: Some(10000),
            }),
            temperature: Some(0.5),
            top_p: None,
            top_k: Some(40),
            stream: Some(true),
            stop_sequences: Some(vec!["STOP".to_string()]),
            tools: Some(vec![MessagesTool {
                name: "get_weather".to_string(),
                description: Some("Get the weather".to_string()),
                input_schema: json!({"type": "object", "properties": {}}),
            }]),
            tool_choice: Some(MessagesToolChoice {
                kind: MessagesToolChoiceType::Auto,
                name: None,
                disable_parallel_tool_use: Some(true),
            }),
        };

        let responses_req: ResponsesAPIRequest = anthropic_request.try_into().unwrap();

        // system -> instructions.
        assert_eq!(
            responses_req.instructions.as_deref(),
            Some("You are a helpful assistant.")
        );

        // max_tokens -> max_output_tokens; stream preserved verbatim.
        assert_eq!(responses_req.max_output_tokens, Some(500));
        assert_eq!(responses_req.stream, Some(true));

        // thinking config (budget 10000) -> Medium effort + encrypted-content include.
        assert!(matches!(
            responses_req
                .reasoning
                .as_ref()
                .and_then(|r| r.effort.as_ref()),
            Some(ReasoningEffort::Medium)
        ));
        assert!(responses_req
            .include
            .as_ref()
            .unwrap()
            .iter()
            .any(|i| matches!(i, IncludeEnum::ReasoningEncryptedContent)));

        // disable_parallel_tool_use: true -> parallel_tool_calls: false.
        assert_eq!(responses_req.parallel_tool_calls, Some(false));

        // tool_choice auto.
        assert!(matches!(
            responses_req.tool_choice,
            Some(ResponsesToolChoice::String(ref s)) if s == "auto"
        ));

        // tools mapped to flat function form.
        let tools = responses_req.tools.as_ref().unwrap();
        assert_eq!(tools.len(), 1);
        assert!(matches!(
            &tools[0],
            ResponsesTool::Function { name, .. } if name == "get_weather"
        ));

        // Ordered input items: user msg, reasoning, assistant msg, function call, function output.
        let InputParam::Items(items) = &responses_req.input else {
            panic!("expected items input");
        };
        assert_eq!(items.len(), 5);

        assert!(matches!(
            &items[0],
            InputItem::Message(InputMessage {
                role: ResponsesMessageRole::User,
                content: ResponsesMessageContent::Text(t),
            }) if t == "What's the weather?"
        ));

        // Thinking -> Reasoning{id:None, encrypted_content = signature}.
        assert!(matches!(
            &items[1],
            InputItem::Reasoning {
                id: None,
                encrypted_content: Some(sig),
                ..
            } if sig == "sig-123"
        ));

        assert!(matches!(
            &items[2],
            InputItem::Message(InputMessage {
                role: ResponsesMessageRole::Assistant,
                content: ResponsesMessageContent::Text(t),
            }) if t == "Let me check the weather."
        ));

        // ToolUse -> FunctionCall with call_id linkage and id: None.
        assert!(matches!(
            &items[3],
            InputItem::FunctionCall {
                id: None,
                name,
                call_id,
                arguments,
                ..
            } if name == "get_weather" && call_id == "toolu_1" && arguments.contains("Paris")
        ));

        // ToolResult -> FunctionCallOutput with matching call_id and text output.
        assert!(matches!(
            &items[4],
            InputItem::FunctionCallOutput {
                call_id,
                output,
                ..
            } if call_id == "toolu_1"
                && output.as_str() == Some("Sunny, 24C")
        ));
    }

    #[test]
    fn test_anthropic_to_responses_no_thinking_no_include() {
        let anthropic_request = MessagesRequest {
            model: "claude-sonnet-4".to_string(),
            messages: vec![MessagesMessage {
                role: MessagesRole::User,
                content: MessagesMessageContent::Single("Hello".to_string()),
            }],
            max_tokens: 128,
            container: None,
            mcp_servers: None,
            system: None,
            metadata: None,
            service_tier: None,
            thinking: None,
            temperature: None,
            top_p: None,
            top_k: None,
            stream: Some(false),
            stop_sequences: None,
            tools: None,
            tool_choice: None,
        };

        let responses_req: ResponsesAPIRequest = anthropic_request.try_into().unwrap();

        assert!(responses_req.reasoning.is_none());
        assert!(responses_req.include.is_none());
        // stream=false is preserved so downstream normalize can reject it clearly.
        assert_eq!(responses_req.stream, Some(false));
    }

    #[test]
    fn test_anthropic_to_responses_thinking_budget_tiers() {
        use crate::apis::anthropic::ThinkingConfig;

        let build = |budget: u32| MessagesRequest {
            model: "claude-sonnet-4".to_string(),
            messages: vec![MessagesMessage {
                role: MessagesRole::User,
                content: MessagesMessageContent::Single("Hi".to_string()),
            }],
            max_tokens: 128,
            container: None,
            mcp_servers: None,
            system: None,
            metadata: None,
            service_tier: None,
            thinking: Some(ThinkingConfig {
                thinking_type: "enabled".to_string(),
                budget_tokens: Some(budget),
            }),
            temperature: None,
            top_p: None,
            top_k: None,
            stream: None,
            stop_sequences: None,
            tools: None,
            tool_choice: None,
        };

        let effort = |r: &ResponsesAPIRequest| r.reasoning.as_ref().and_then(|x| x.effort.clone());

        let low: ResponsesAPIRequest = build(4000).try_into().unwrap();
        assert!(matches!(effort(&low), Some(ReasoningEffort::Low)));

        let medium: ResponsesAPIRequest = build(8000).try_into().unwrap();
        assert!(matches!(effort(&medium), Some(ReasoningEffort::Medium)));

        let high: ResponsesAPIRequest = build(30000).try_into().unwrap();
        assert!(matches!(effort(&high), Some(ReasoningEffort::High)));
    }

    fn thinking_request(thinking_type: &str, budget_tokens: Option<u32>) -> MessagesRequest {
        use crate::apis::anthropic::ThinkingConfig;
        MessagesRequest {
            model: "claude-sonnet-4".to_string(),
            messages: vec![MessagesMessage {
                role: MessagesRole::User,
                content: MessagesMessageContent::Single("Hi".to_string()),
            }],
            max_tokens: 128,
            container: None,
            mcp_servers: None,
            system: None,
            metadata: None,
            service_tier: None,
            thinking: Some(ThinkingConfig {
                thinking_type: thinking_type.to_string(),
                budget_tokens,
            }),
            temperature: None,
            top_p: None,
            top_k: None,
            stream: None,
            stop_sequences: None,
            tools: None,
            tool_choice: None,
        }
    }

    /// Regression (Round-2 live defect): a thinking request must serialize the
    /// NESTED `reasoning:{effort}` object the Codex Responses backend requires,
    /// never a top-level `reasoning_effort` (Codex 400s on that, blocking Claude
    /// Code on its first request).
    #[test]
    fn thinking_serializes_nested_reasoning_object_not_top_level_effort() {
        let responses_req: ResponsesAPIRequest =
            thinking_request("enabled", Some(10000)).try_into().unwrap();
        let json = serde_json::to_string(&responses_req).unwrap();
        assert!(
            json.contains(r#""reasoning":{"effort":"medium"}"#),
            "expected nested reasoning object, got: {json}"
        );
        assert!(
            !json.contains("reasoning_effort"),
            "must not emit top-level reasoning_effort, got: {json}"
        );
    }

    /// Claude Code always sends `thinking:{"type":"adaptive"}` (no budget_tokens);
    /// it must map to Medium effort (sane default, never a 400) and still request
    /// encrypted reasoning content.
    #[test]
    fn adaptive_thinking_maps_to_medium_effort_with_include() {
        let responses_req: ResponsesAPIRequest =
            thinking_request("adaptive", None).try_into().unwrap();
        assert!(matches!(
            responses_req
                .reasoning
                .as_ref()
                .and_then(|r| r.effort.as_ref()),
            Some(ReasoningEffort::Medium)
        ));
        assert!(responses_req
            .include
            .as_ref()
            .is_some_and(|inc| inc.iter().any(|i| matches!(
                i,
                crate::apis::openai_responses::IncludeEnum::ReasoningEncryptedContent
            ))));
    }

    /// `thinking:{"type":"disabled"}` emits no reasoning object and no include.
    #[test]
    fn disabled_thinking_emits_no_reasoning() {
        let responses_req: ResponsesAPIRequest =
            thinking_request("disabled", None).try_into().unwrap();
        assert!(responses_req.reasoning.is_none());
        assert!(responses_req.include.is_none());
    }
}
