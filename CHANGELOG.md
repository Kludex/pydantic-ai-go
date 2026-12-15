# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). This project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `Workspace.Move` and `Workspace.Copy` move and copy files and directory trees, through a backend's optional `ai.WorkspaceMove` and `ai.WorkspaceCopy`. `LocalWorkspaceBackend` moves with an atomic rename and copies beside the destination before renaming the copy into place.
- `CompactionPart.EncryptedContent` holds the provider's opaque compacted history, and `CompactionPart.Kind` says whether the part is a `summary`, an `opaque` payload, or a `truncation`. `CompactionEvent` carries both. Serialized history keeps a copy under `provider_details["encrypted_content"]`, and `CompactionPart.Encrypted()` reads either.
- Usage attributes include `gen_ai.usage.reasoning.output_tokens` from `Usage.ReasoningTokens`.
- Z.AI streamed requests with tools to GLM 4.6 through 5.4 send `tool_stream: true`, so tool call arguments stream.
- Meta Muse Ember models get the Muse behavior on `meta.NewModel` and `meta.NewChatModel`.
- `ai.WithMaxToolConcurrency` caps how many tool calls, output tools included, run at once in each run, and `ai.WithToolConcurrencyGate` shares one limit across runs or agents.
- `ai.WithInstrumentationMessageHistory(false)` records only the current request in each model request span's `gen_ai.input.messages`.
- `openaicodex.StartDeviceLogin` and `openaicodex.WaitForDeviceAuthorization` sign in to OpenAI Codex with a device code, for a machine without a browser.
- `MessageSanitizationReport.DroppedProviderFileURLs` counts dropped file URLs that a provider resolves with the application's credentials.
- Google `gemini-nano-banana-2.1` and `gemini-nano-banana-3` generate images, with their thinking levels and geometry. `ai.ImageGenerationSize8K` and `google.ImageSize8K` request Nano Banana 3's 8K tier.
- GPT Image 2.5 and 2.6 Flare and Sunburst models take GPT Image 2 geometry, and the image-generation subagent rejects them as dedicated image models.
- Google maps the `MALFORMED_RESPONSE`, `MISSING_THOUGHT_SIGNATURE`, `ESCALATION`, and `PUP_LIMITED_DISABLED` finish reasons.
- `ai.WithInstrumentationSpanMetadataKeys` records chosen run metadata keys on the run span and each of its model request, tool, and output function spans as `pydantic_ai.run.metadata.<key>` attributes.
- `Instrumentation` records each deferred approval decision as a `pydantic_ai.approval.decision` span event: on the approved call's `execute_tool` span, or on the run span for a denied call.
- Trace messages mark a `ToolAvailabilityDeltaPart` with `kind: "tool-availability-delta"`, so a viewer does not read it as a system prompt.
- `agui.Config.KeepaliveInterval` and `vercel.Config.KeepaliveInterval` make `Handler` send a `: keepalive` SSE comment after 15 seconds without an event, so proxies and load balancers keep a quiet run's connection open. A negative interval sends none.
- Instrumentation records `pydantic_ai.instructions` on run and model request spans: the source, name, and dynamic flag of each instruction block, even with content disabled.
- OpenAI `gpt-6.3-astra` gets the GPT-6 Astra behavior: it always reasons and rejects Chat tools while reasoning.

- `ai.ToolReturnOutcomeSkipped` marks the result of a call the run did not execute because a final result was already processed. The AG-UI adapter carries it across round trips, and MCP sampling does not report it as an error.
- `openai.ChatCompatibility.SingleSystemMessage` joins leading Chat system messages into one. Crusoe sets it for Qwen models, whose chat template rejects a second leading system message.
- `mistral.WithUserMessageAfterToolMessage` decides whether a request puts an assistant `OK` message between a tool message and a following user message.
- `gemini-4-live` realtime sessions declare blocking tools explicitly, schedule async tool results, accept image and text tool results, and always send the `MINIMAL` thinking level.
- `ai/models/openrouterdecisions` and the `openrouter-decisions:` inference prefix run OpenRouter's decision models, such as `liquid/d1.2`, and report OpenRouter's cost.
- The Vercel AI adapter ignores an `approval-responded` part whose message also holds that call's output, as a chat restored from a snapshot can send.
- Groq sends mid-conversation system prompts to `openai/gpt-oss-*` models as `<system>` user text, which keeps the cached prefix intact.
- `mistral-large-latest` maps `Thinking` to `reasoning_effort` like Mistral Large 4, which it now points at.
- Bedrock Converse inlines `$defs` in DeepSeek V3.2 tool and output schemas, which it otherwise answers with JSON-string arguments.
- Local keyword tool search matches words in any script, so queries such as `прогноз` or `接口` find their tools.
- Bedrock Converse drops sampling settings and caches for 30 minutes on GPT-6.2 Sol and Astra.
- The AG-UI adapter keeps a caller-set `Identifier` on multimodal content across round trips, and loads native tool returns ahead of the function calls that follow their native call.
- `MessageSanitizationOptions.StripProviderPartState` drops the provider state on response parts: native tool calls and returns, except a paired native tool search, part provider IDs, and unlisted `ProviderDetails` keys.
- OpenAI Responses sends `gpt-6.3-astra` audio as `input_audio`.

### Changed

- The AG-UI and Vercel AI adapters always set `StripProviderPartState`, so client-held history no longer carries native tool parts or provider item IDs into a request.
- `MarshalMessages` and `UnmarshalMessages` drop user info from `provider_url` and replace each query value with `REDACTED-` and a short digest.
- `openai.ChatCompatibility.SingleSystemMessage` also sends later system prompts as `<system>`-tagged user text.
- OpenRouter OpenAI GPT-5.6 and GPT-6 routes send `cache_control` instead of `prompt_cache_breakpoint`, take `CacheInstructions` and `CacheMessages`, and keep at most four breakpoints.
- `openaicodex` and `openaichatgpt` token requests do not follow redirects.
- `UsageLimits.OutputTokenLimit` is also checked before each request, so output usage a run carries over the limit stops it before the next request is sent.
- Anthropic and OpenAI Responses restate the current instructions after the first request that follows a provider compaction, so an instruction changed since the compaction wins over the one it carries.
- Anthropic lowers a thinking budget picked from a level to `MaxTokens - 4096`, at least 1024, when an explicit `MaxTokens` is at or below it on Claude models. The Claude API rejects such requests.
- Anthropic leaves out a signed thinking block that leaving out inactive advisor blocks would put directly after another thinking block, which the API rejects.
- Anthropic and OpenAI Responses compaction parts now carry their payload in `EncryptedContent` rather than `ProviderDetails["encrypted_content"]`. Read it with `CompactionPart.Encrypted()`, which also reads older histories.
- `SanitizeMessages` drops client file URLs that a provider resolves with the application's credentials, such as Gemini Files API and Cloud Storage URLs and URLs without a scheme, unless `AllowUploadedFiles` is set.
- File URL media types are inferred from the upstream PydanticAI table. It knows many more extensions, ignores `;` path parameters, and reads `.gz`-style suffixes as encodings. `.3gp` is now `audio/3gpp`, `.avi` is `video/vnd.avi`, and `.m4a` is `audio/mp4`; pass `MediaType` to keep the old values.
- Output-tool and function-tool calls skipped after a final result are recorded with `ToolReturnOutcomeSkipped` instead of `ToolReturnOutcomeSuccess`.
- Mistral no longer sends the assistant `OK` separator after tool messages on `api.mistral.ai`, which accepts a user message right after a tool message. Other hosts keep it.
- OpenAI-compatible Chat streams release text held back as a possible `<think>` tag before a provider-executed tool result, so it keeps its place ahead of the result.
- Gemini 4 Neon snaps thinking levels to `LOW` through `XHIGH` on Vertex AI too, which also rejects `MINIMAL`.
- Azure AI Foundry `gpt-oss` deployments send `tool_choice: auto` instead of `required`, `qwen` and `glm-5.3` deployments inline `$defs`, and `qwen-3-coder` deployments do both and skip strict tools.
- Image generation and the GPT-Live tool results each share the 500 MiB file URL download total, as model requests already did.
- Google sends `videoMetadata` for inline and uploaded files only when their media type is video or unknown.
- OpenAI Chat returns `openai.RequestRejectedError` before sending tools to GPT-5.4 (not Pro) and GPT-5.6 with reasoning on, as it does for GPT-6.
- A Chat stream that misses the finish reason `ChatCompatibility.RequireFinishReason` promises returns `ai.ModelTransportError` instead of `openai.APIError`. Both remain fallback-eligible.
- On Vercel AI SDK v6+, a tool call the run discarded or a run error interrupted closes with `tool-input-error` instead of `tool-input-available`, so the frontend does not run it through `onToolCall`. The adapter loads such a call's `rawInput`.
- OpenAI, Azure, and xAI realtime connections skip a tool batch's held-back follow-up `response.create` when nothing joined the conversation since the last one, which made the model repeat its last tool call. A request the caller made is still sent, and a held-back request now goes out before the follow-up to the response that just ended.
- `SanitizeMessages` also drops client YouTube URLs unless `AllowUploadedFiles` is set, because Google fetches them, with the application's credentials on Vertex AI.
- `gen_ai.system_instructions` holds one text part per instruction block instead of one joined part.
- Google counts the web searches of a Gemini 3 response that has `web_search` tool calls but no grounding metadata, as when it searches and then calls a function.
- `openai.NewModel` and `openai.NewResponsesModel` send `tool_choice: auto` instead of `required` for Meta Muse models on the `openai` provider, as through an OpenAI-compatible gateway, because Meta's API rejects a forced tool choice.

## [0.8.0] - 2026-11-28

### Added

- On the `openai` provider, `ThinkingLevelMinimal` sends `low` to GPT-5.1 through GPT-5.5, and `gpt-5-search-api` sends no reasoning effort and no sampling settings, which the API rejects.
- On the Gemini API, `ThinkingLevelDisabled` sends a 128-token budget to `gemini-2.5-flash` ahead of its reroute to a model that rejects 0, and `ThinkingLevelMinimal` sends 512 to `gemini-2.5-flash-lite`. `gemini-4-neon` takes `LOW`, `MEDIUM`, `HIGH`, and `XHIGH` there.
- OpenAI Chat counts the thinking tokens Gemini reports only in `total_tokens` as output and reasoning tokens, for `gemini*` models on the `openai` provider.
- Anthropic token counting leaves out the `container_upload` blocks of `CodeExecutionTool.Files`, which the endpoint rejects.
- Anthropic skips content blocks and deltas of an unknown type with a `slog` warning instead of failing the response.
- OpenAI Chat and Mistral inline `+yaml` structured-suffix binary content as text.
- OpenAI Responses records `input_transformations` in `ProviderDetails`, static and streamed, and drops the `fc_` or `tsc_` item ID the API rejects when replaying a client tool search.
- Safe downloads also block `192.88.99.2` and `2001::/23`, except the globally reachable assignments inside it.
- The Vercel AI adapter keeps a caller-set `Identifier` on user files across round trips.
- GPT-Live takes a custom voice through `LiveSettings.VoiceID` or `openai_voice` as `{"id": ...}`.
- Claude Fable 5.2 and Claude Mythos 5.2 fall back to automatic output-tool selection and retry stale thinking blocks, as Fable 5.1 does.
- Gemini 4 Carbon snaps thinking levels to `LOW`, `MEDIUM`, or `HIGH`.
- Anthropic responses that ran in fast mode record `speed: fast` in `ProviderDetails`, the price context `genai-prices` uses for fast mode rates.
- `ai/models/googledecisions` and the `google-decisions:` inference prefix run Gemini Decision models on the Gemini API's decisions endpoint.
- `WorkspaceCommand.Dir` starts a command in another directory on any backend with commands.
- Bedrock Converse maps `Thinking` to `reasoning_effort` for Z.AI GLM and DeepSeek V3.2. GLM takes an output tool without forcing it while it thinks; DeepSeek V3.2 rejects output tools while it thinks.
- Gemini 4 Hydrogen takes `ai.ThinkingLevelXHigh` as `XHIGH` and snaps the levels below `low` to `low`.
- `openaicodex.WithBaseURL` and `openaichatgpt.WithBaseURL` send requests to another HTTPS endpoint, such as a gateway, and inject credentials only on requests to its host and port.
- Bedrock Converse inlines `$defs` in Z.AI GLM-5.3 tool and output schemas, since GLM-5.3 stringifies nested arguments whose schema is a `$ref`.
- `anthropic.Settings.InferenceGeo` sends Anthropic's `inference_geo` data-residency parameter and reports where the request ran in `ProviderDetails["inference_geo"]`. The legacy Bedrock client ignores it with a warning.
- Bedrock Converse omits temperature and top-p for GPT-6.1 Terra, and reports a 30-minute `DefaultCacheRetention` for GPT-5.6, GPT-6, and GPT-6.1 models.
- OpenAI Responses tool search reveals deferred tools that a `tool_search_output` returns wrapped in a namespace.
- `groq.Settings.ServiceTier` requests Groq's `auto`, `on_demand`, `flex`, or enterprise `performance` tier. Portable `ModelSettings.ServiceTier` maps `default` to `on_demand` and omits `priority`, which Groq lacks.
- `openai.ChatCompatibility.InlineSchemaDefinitions` inlines `$defs` in Chat tool and output schemas. Together and Bedrock Converse set it for published MiniMax models, which stringify nested arguments whose schema is a `$ref`.
- Cerebras sends portable `Thinking` as `reasoning_effort` to Kimi reasoning models, such as `kimi-k2.6`.
- DeepSeek, Together, and vLLM treat V4 point releases such as `deepseek-v4.1-flash` and `deepseek-v4p1-flash` like V4 for thinking and forced tool choice.
- `ModelProfile.RejectsUnpairedToolCalls` pairs tool-search history translated from another provider: a result naming no call takes the oldest unanswered call's ID in its response, and a call with no result gets an interrupted one. OpenAI and the direct Anthropic API set it.
- `openai.Settings.SafetyIdentifier` sends OpenAI's `safety_identifier` on Chat Completions and Responses.
- xAI sends portable `ServiceTier` `default` and `priority`, and reports the served tier in `ProviderDetails["service_tier"]`.
- Gemma 4 on the Google adapter takes portable `Thinking` as `MINIMAL` or `HIGH` thinking levels.
- `openai.RequestRejectedError` is returned before an OpenAI Chat request that sends tools to a GPT-6 model with reasoning on, which the API rejects. It is eligible for model fallback.
- GPT-6.2 Sol and Astra are GPT-6 models on OpenAI: they reason by default, cannot turn reasoning off, and reject Chat tools while reasoning.
- Cohere keeps the `tool_plan` it writes before tool calls as a `ThinkingPart` with `ProviderDetails["tool_plan"]`, and sends it back as `tool_plan` on later requests.
- Hugging Face turns the `reasoning` field of static and streamed responses into `ThinkingPart`s.
- Groq forwards `Thinking` to `meta-models/muse-spark-open` and `minimaxai/minimax-m2.7` as a parsed reasoning format.
- OpenRouter's `qwen/qwen3.8-flash` reasons by default, so a forced output tool falls back to `auto`, and an explicit forced `tool_choice` returns a fallback-eligible `openai.RequestRejectedError` before sending.

### Changed

- The module requires Go 1.26 or newer, up from Go 1.25.
- `agui` and `vercel` wrap errors caused by the client's request in `ErrInvalidInput`, and their `Handler` answers them with `400 Bad Request` instead of a stream error with status 200.
- `agui.NewAdapter` and `vercel.NewAdapter` panic on invalid `Config.Sanitization`, which previously failed every request.
- AG-UI rejects duplicate frontend tool names, invalid frontend tool schemas, resumes for calls that are not pending, and external results that do not decode before the run starts.
- Vercel AI checks the trigger on approval and external-result resumes, rejects resumes that do not match exactly one local tool call, and rejects a missing chat `id` instead of panicking.
- Tool and output schemas no longer load relative `$ref` targets from the filesystem.
- Native tool-search history is translated for the selected model in `PrepareModelMessages`, so each `FallbackModel` candidate translates it for its own provider. Capability middleware and request spans now see the translated history.
- GPT-6.1 Terra is treated as a GPT-6 model for default reasoning, minimal effort, prompt-cache breakpoints, and Responses phases on OpenAI.
- Bedrock Mantle stores GPT-5 tool call IDs as `call_0_<hash>`, a hash of the response ID or, without one, of the response timestamp, instead of `<response ID>:call_0`. The new form stays within the `[a-zA-Z0-9_-]` set Anthropic and Bedrock require when the history moves to them. Only responses from the same Mantle endpoint are restored to the provider's IDs, and stored `<response ID>:call_0` IDs still restore. A streamed call that arrives before the response ID is kept as sent.
- `mcp.LoadToolsets` runs `command` for an entry that also has `url`, as PydanticAI does, instead of rejecting it.
- Bedrock Converse drops `StopSequences` with an `UnsupportedSettingWarning` on the models that reject them: OpenAI, xAI, Qwen, Google, Z.AI, Moonshot AI, MiniMax, and NVIDIA models, DeepSeek V3.2, Writer Palmyra Vision, and Mistral's Devstral, Magistral, Ministral 3, Mistral Large 3, and Voxtral.
- xAI uploads a document once per model and reuses its file ID when the same bytes are sent again.
- Groq returns an error before sending native output with function tools, which the API rejects.
- An OpenAI Realtime `response.done` without a response ID ends the active response, so its answered tool calls get their follow-up response.

- The file URLs one model request downloads share a 500 MiB total on top of the 50 MiB per-file limit. Pass larger inputs as `BinaryContent`.

- A `MaxTokens` above a Claude model's maximum output is lowered to it on Anthropic and Bedrock, which reject it otherwise. An `output-` beta in the `anthropic-beta` header keeps the larger value.

### Fixed

- Mistral Large 4 maps `Thinking` to its `low`, `medium`, and `high` `reasoning_effort` values. It cannot turn reasoning off, so disabled thinking sends `low` instead of the rejected `none`.
- Gemini `IMAGE_RECITATION` finish reasons map to `content_filter` and `TOO_MANY_TOOL_CALLS` to `error`. Cohere `TIMEOUT` maps to `error`.
- `fakes.TestModel` generates integers inside `minimum`, `maximum`, and exclusive bounds, and values for list-form `type` schemas, instead of `0` and `null`.
- System One accepts unrounded probabilities and scores, such as a vLLM softmax, within float error.
- A `FallbackModel` that rejected a billed response and then returned an error it does not fall back on keeps that attempt, so an outer fallback and the run still count its tokens and cost.
- Anthropic tool-search calls replay every input field the model sent, such as `limit`, so a thinking block after the search keeps a valid signature.
- Decision models send a structured tool return in their history as JSON, not as Go's `fmt` formatting.
- Google embeddings return `ai.ModelTransportError` for connection and response-read failures, so `FallbackModel` falls back on them like on other provider failures.
- `StreamedRun.Result` returns nil when an event-stream capability fails after the run finished, as its documentation says.

## [0.7.1] - 2026-11-10

### Fixed

- A realtime session no longer hangs without a `TurnCompleteEvent` when the provider's final reply arrives before the session finishes recording a sent tool result.

## [0.7.0] - 2026-11-10

### Added

- ElevenLabs Agents realtime sessions through `ai/realtime/elevenlabs` and the `elevenlabs-agents:` inference prefix, with override-toggle preflight, tool sync, hosted MCP tool parts, and audio-tag stripping.
- `ai/models/openaichatgpt` and the `openai-chatgpt:` inference prefix let your app's users sign in with ChatGPT and use their plan.
- `UnsupportedSettingWarning`, `WithUnsupportedSettingSink`, and `WarnUnsupportedSettings` report settings a model ignores, such as `StopSequences` on OpenAI Responses or disabled parallel tool calls on Google, Bedrock, and Cohere. Warnings go to `slog` by default.
- `SystemPromptPart.Metadata` identifies system prompts across merged requests and continued conversations.
- `WithToolKind` accepts namespaced `namespace.name` kinds, and AG-UI and Vercel AI frontends keep them on every outcome.
- `openairt.Settings.PruneToolItems` and `KeepToolItems`, or `openai_prune_tool_items` and `openai_keep_tool_items`, delete answered tool rounds from OpenAI and Azure GA Realtime conversations.
- `anthropic.WithAutomaticCaching` overrides whether a model uses automatic prompt caching. Bedrock Claude Opus 4.7 and later use it by default.
- `openai.ChatCompatibility.DeveloperSystemPrompts` sends system prompts with the `developer` role.
- GPT-Live `openai_live_delegation` accepts `reasoning_summary`.
- Anthropic `thinking_tokens` usage is reported as reasoning tokens.
- `openai.ChatCompatibility.ReasoningContentOnToolCalls` sends an empty `reasoning_content` on current-turn tool calls whenever the request reasons. DeepSeek uses it, so a run that falls back to DeepSeek or resumes with thinking is not rejected.
- OpenAI Responses sends `FileSearchTool.MaxNumResults` as `max_num_results`.
- OpenAI accepts its own `scale`, `fast`, and `ultrafast` service tiers in `ModelSettings.ServiceTier`.
- `retries.WaitRetryAfter` honors the `retry-after-ms` header OpenAI and Anthropic send, ahead of `Retry-After`.
- `deepseek-flash` thinks by default, like DeepSeek V4.

### Changed

- **Breaking:** `SystemPromptPart` is no longer comparable with `==`, because its new `Metadata` field is a map.
- A dropped GPT-Live session without a reconnect policy, or whose reconnect fails, ends with a non-recoverable `SessionErrorEvent` after settling its open turns.
- Realtime `TurnCompleteEvent` waits until every pending response and tool call has finished.
- Realtime retained-audio accounting costs the same per frame however long the session runs.
- `FormatAsXML` writes map keys that are not valid XML names as `<item key="...">` elements.
- Anthropic strict schemas give untyped `const` values a type, so described choices stay strict.
- GLM-5.3 tool schemas are sent with inlined definitions on Z.AI, Mistral, OpenRouter, and vLLM.
- Vercel AI frontends keep separate user prompts through a round trip, and a run that hits its context deadline aborts with "The agent run timed out."
- OpenAI Codex keeps a refreshed token it could not save instead of reverting to the stored one it spent.
- DeepSeek Chat sends `MaxTokens` as `max_tokens`, which DeepSeek honors, instead of `max_completion_tokens`, which it ignores.
- Mistral streams accumulate tool-call argument fragments that share an index into one call, keeping the first name and ID.
- OpenAI-compatible Chat Completions responses whose `content` is a list of parts keep the text parts.
- Gemini tool returns that contain a `$ref` key are sent as JSON text, which Gemini otherwise rejects. `gemini-2.5-flash-image` is no longer sent a thinking configuration.
- Downloads and web fetches treat `fec0::/10`, `::ffff:0:0:0/96`, `100:0:0:1::/64`, `2001:2::/48`, `3fff::/20`, and `5f00::/16` as private addresses.
- OpenAI Responses history replays reasoning items with their required `summary` array, grouping consecutive reasoning parts that share an ID. A follow-up turn after a web search no longer fails with `Missing required parameter: 'input[3].summary'`.

## [0.6.0] - 2026-10-18

### Added

- Meta Muse models through `ai/models/meta` (`NewModel` on the Responses API, `NewChatModel` on Chat Completions) and the `meta:` inference prefix.
- `SystemPromptPart.Scope` with `SystemPromptScopeRequest` for system prompts that apply to one request only. Anthropic sends them natively as `clear_at` system entries; other models receive each one only with its own request.
- `ModelProfile.ToolCallIDLength` replaces tool call IDs a model rejects with stable hashes in requests while history keeps the originals. Mistral models, directly or through other providers, use nine characters.
- `ModelProfile.MimicsAssistantMessageFormatting`: Anthropic and Bedrock Claude send reasoning they cannot replay natively in a user turn. Opt out with `anthropic.WithMimicsAssistantMessageFormatting(false)`.
- `openai.Settings.TextVerbosity` for Chat Completions and Responses.
- MCP Apps: tool results of UI-backed tools reach AG-UI and Vercel AI frontends, and `mcp.Session.CallToolForApp` relays an app's tool calls with visibility checks.
- AG-UI and Vercel AI frontends receive messages enqueued with `RunContext.Enqueue` as hidden history they send back.
- Gemini 4 Argon long decode: Google requests continue past the per-request output cap, and `MarkInitialInputTokens` keeps context-window usage and per-request input limits on the first request's input.
- Gemini agentic media processing through `VendorMetadata["media_processing"]` and normalized `media_processing` native tool parts.
- `WithFallbackWarningHandler` receives the warning `FallbackModel` reports when a streamed request skips response predicates.
- `TruncateOutput.ItemID` truncates a specific realtime output item.
- OpenAI Decisions through `ai/models/openaidecisions` and the `openai-decisions:` inference prefix, with image input and request limits checked before transport.
- `ModelResponse.FailedAttempts`, `ModelRequestAttempt`, and `FallbackExhaustedError.Attempts` record each failed or rejected `FallbackModel` attempt with its model, provider, timing, error, and usage.
- `BinaryContentFromDataURI` decodes base64 data URIs, including percent-encoded payloads.
- `NewContentFilterError` builds an inspectable content-filter error from a response.
- GPT-Live `LiveSettings.IdleAudio` and `openai_live_idle_audio` stream silence so text-only sessions work without a microphone.
- GPT-Live `LiveModel.AnswerWebRTCOfferWithHistory` continues a conversation on a WebRTC call. `ConnectWebRTC` accepts the same history and rejects a sideband whose history differs.
- Azure Voice Live semantic VAD, end-of-utterance detection, noise suppression, and echo cancellation settings.
- `APIError.Hint` explains the Bedrock data retention mode that Claude Fable 5 and 5.1 require.

### Changed

- **Breaking:** an expired deadline on the run's context ends the run like `RunContext.Cancel` and returns a `*RunCancelledError` that keeps completed history, usage, and metadata, and also matches `context.DeadlineExceeded`. `RunCancelledError.Unwrap` now returns `[]error`; use `errors.Is` and `errors.As` instead of `errors.Unwrap`.
- `FallbackModel` falls back when a stream fails before its first event.
- `RunStream` returns `UnexpectedModelBehaviorError` when a model request hook asks to retry a response it already streamed as final output. `Run` and `StartRun` still retry it.
- `ReinjectSystemPrompt{ReplaceExisting: true}` replaces only the system prompts the run started with and keeps ones added during the run.
- A run resumed from a suspended response counts only the usage billed beyond that response.
- A tool's prepare function sees its own name and retry count, also under `PrefixToolset` and `RenameToolset`.
- Tool results are sent in the order of their calls, so UI round trips keep the prompt cache.
- Native tools whose domain, use, or live-access constraints a model cannot apply are treated as unsupported, so the local fallback runs instead of silently dropping the constraint.
- Price responses at their reported service tier and price OpenAI Decisions separately from OpenAI. `genai-prices` is now v0.1.13.
- Realtime: a late transcript joins the part its output item already ended, interrupting a finished reply records it as interrupted, seeded history marks interrupted speech, and xAI sessions reconnect past `max_duration` when a reconnect policy is set.
- Mistral forces a single tool natively and supports adjustable reasoning on Mistral Large 4. OpenAI Codex sends no explicit prompt-cache fields. `gpt-5.4-nano` gets no native tool search.
- The legacy Anthropic Bedrock transport retries stale thinking blocks, sends required betas, and withholds structured output from models Bedrock rejects it for.
- Tokens and cost of responses a `FallbackModel` rejected count toward run usage and token and cost limits, but not `RequestLimit`. Rejected cost is no longer folded into the accepted response's `Usage.CostUSD`.
- xAI realtime reconnects start a new provider conversation and replay local history, because xAI conversation resumption drops typed user turns and tool calls.
- Anthropic automatic caching also caches instructions and tool definitions. Anthropic, Bedrock, and OpenRouter raise an earlier cache boundary to a later, longer lifetime.
- `webchat` returns 422 instead of 400 or a streamed error for undecodable requests and unsupported triggers.
- Support GPT-6.1 Sol on Bedrock Converse and Claude Haiku 5.5.
- OpenAI Decisions keeps a single output type's questions beside the route question when speculating on every route would exceed the question limit.

### Fixed

- Document that `RunStream` ends the run at the first matching output, and how to run to completion while observing events.
- Replay Gemini tool-call thought signatures (`extra_content`) through OpenAI-compatible Chat Completions, and backfill an empty thinking field on current-turn tool calls.
- Attach a leading OpenRouter `CachePoint` to the previous user message instead of failing.
- Accept a `CachePoint` after a replayed Anthropic MCP tool result.
- Keep tool reveals on assistant messages when a Vercel AI frontend rebuilds history.
- Replay an empty Bedrock Nova code interpreter result as `null`.
- Keep OpenAI's implicit prompt cache when stable-prefix-only caching cannot place an explicit boundary.
- Return fallback-eligible model API errors for non-JSON 200 responses from OpenAI Responses token counting, and wrap transport failures from Google, Mistral, Cohere, Anthropic, and Bedrock in `ModelTransportError`.
- Repair repeated tool-call IDs within one response first in, first out.
- Keep OpenAI Responses tool-call arguments that arrive only in, or disagree with, `done` events.
- Treat media types with parameters, such as `text/plain; charset=utf-8`, as text-like.
- Pair Gemini native tool returns without IDs with their calls, first in, first out per tool kind, in both static and streamed responses.
- Add grounding `sources` to the last Gemini 3 Google Search return while replaying Gemini's original `toolResponse`, stop replaying search, URL context, and file search parts reconstructed from metadata, and stream reconstructed search parts after the answer they ground.
- Persist extensionless file URLs with a `null` media type instead of failing.

## [0.5.0] - 2026-10-08

### Added

- Portable prompt caching with `ModelSettings.Cache`, `CacheConfig`, and the composable `Caching` capability. Provider-local cache settings take precedence. Retention snaps to supported tiers, and stable-prefix-only caching avoids writing one-off conversations.
- Once-per-conversation cache-configuration telemetry for long requests to models that need caching enabled explicitly. Harness-only upstream commits `d9a8a4bb` and `2132206f` remain permanently excluded with no Go code.
- Serializable `Conversation` bundles that preserve history, cumulative usage, identity, and deferred requests across runs.
- Core workspaces with local command and filesystem backends, read-only policy, trusted persisted references, and run-scoped selection.
- System One decision models through `ai/models/systemone`, including custom and Ollama-compatible `/v1/systemone` endpoints.
- TypeSafe Jev generation through `ai/models/typesafe` and provider-prefixed model inference.
- Runtime described output choices through `Choice`, `NewChoices`, `NewStringChoices`, and `NewChoicesAgent`.
- A once-per-process interactive first-run banner with resolved agent, model, output, tool, and capability details; coding-agent detection; CI, test, environment, API, and instrumentation suppression; and terminal CLI placement.

### Changed

- Send a generic System One question for option-described scalar outputs with no instructions. Set `systemone.Profile.RequiresInstructions` to false for compatible servers that permit omitted instructions.
- Index local keyword tool-search terms and refresh the index when the corpus changes. Preserve undiscovered-first ranking and current corpus-order ties across concurrent runs.
- Respect provider-honored cache tiers in cache outlook, preserve previous request boundaries after wide Bedrock and OpenRouter tool turns, and prefer explicit final Anthropic cache markers over automatic caching.
- Add provider cache-outlook defaults, current OpenRouter routing values, current Anthropic output limits, and GPT-6.1 Sol behavior.
- Reject forced tool choice in persistent OpenAI-protocol realtime sessions, support Vertex Gemini Live text output, expose realtime context-window usage, and classify dated Gemini 3.8 Live models correctly.
- Accept TOML as text input, reject duplicate model tool-call IDs before execution, expose detached history repair, and hide MCP Apps tools that are not visible to the model.
- Align TypeSafe Jev routing with decision-model behavior: named routes, speculative field questions, opt-in route thresholds, route handoffs, reasoning-aware history, route premises, and a 32,000-token context window. `typesafe.Settings.ToolCallThreshold` is deprecated and ignored; use `RouteThreshold` to hand low-confidence routes to a fallback model instead of silently selecting the output route.
- Expose the current prompt and routed request to model selectors.
- Price one-hour Anthropic cache writes, realtime image input, and duration-billed voice usage with dedicated usage counters.
- Add Gemini 3.8 Live behavior, five-minute audio-view buffering, refused-input rollback, stalled-exchange tracking, and recoverable OpenAI realtime response failures.
- Add GitHub Copilot device authorization, realtime `WaitForReply`, and terminal error delivery through every realtime consumer path.
- Forward Vertex AI `gs://` image references, require Gemini Developer API `v1alpha` for proactive audio, and default future Gemini models to thinking-level behavior.
- Extend TypeSafe Jev with described boolean criteria, whole-number choices, described null choices, and omission of selected optional defaults.
- Omit unsupported sampling settings for Bedrock Converse GPT-5.6 Sol/Luna/Terra and GPT-6 Sol/Luna/Astra models.
- Add GPT-6 Sol, GPT-6 Luna, and Claude Opus 5.5 model behavior, and upgrade `genai-prices` to v0.1.8.
- Extend TypeSafe Jev with bounded-number scaling, boolean option maps, ten-level rubric limits, recursive and fixed-array rejection, route descriptions and attribution, stable tool handoff history, and argument-bearing output functions.
- Require JSON request media types by default in AG-UI and Vercel handlers, redact telemetry errors and instruction content when content capture is disabled, and harden local web fetching against equivalent domain spellings and invalid charsets.
- Add stable `RunResult` JSON, realtime enqueue delivery events, playback draining and automatic response pricing, and Bedrock adaptive and `xhigh` thinking behavior.

### Deprecated

- `ResolvePromptCacheRetention` and `PromptCacheRetentionModel` are deprecated in favor of `ResolveCacheRetention` and `CacheRetentionModel`.

### Fixed

- Make standard and realtime message enqueueing safe against concurrent run or session completion, and reject retained contexts after shutdown.
- Forward blocked domains to OpenAI Responses web search and pair multiple anonymous hosted tool-search calls and results in provider order.

## [0.4.0] - 2026-09-14

### Added

- Context-aware background pricing updates with immediate and hourly downloads, atomic last-good snapshots, shared workers, bounded responses, and caller-provided clients and error handling.
- A typed agent loop with structured output, tools, retries, usage limits, cancellation, deferred execution, message enqueueing, manual runs, and synchronous or streamed results.
- OpenAI Chat Completions and Responses, OpenAI Codex subscription authentication with OAuth PKCE and safe credential rotation, Amazon Bedrock Converse with streaming, native output, prompt caching, token counting, Nova code interpreter, inference profiles, guardrails, performance options, request metadata, and prompt variables, Anthropic Messages with legacy Bedrock InvokeModel generation, streaming, and token counting, Google Gemini and Vertex AI, Azure OpenAI, GitHub Copilot, vLLM, Groq, OpenRouter, and Z.AI model providers.
- Provider-neutral native tools for web search, web fetch, code execution, image generation, file search, MCP servers, advisors, memory, and X search where providers support them.
- Capability middleware for runs, model requests, tool validation and execution, output validation and processing, instructions, history processing, event streams, and deferred calls.
- MCP clients and toolsets for Streamable HTTP, SSE, stdio, shared sessions, OAuth, sampling, elicitation, prompts, resources, and configuration files.
- MCP server guidance and a client-sampling model with basic, multimodal, tool-enabled, and structured-output requests.
- AG-UI and Vercel AI adapters with secure client-history sanitization, multimodal input, text, reasoning, and tool streaming, standalone transformation, and SSE HTTP serving. AG-UI emits version-gated thinking or reasoning events, timestamps every event, preserves compaction and tool-availability activities, registers frontend tools for external execution, emits resumable external-work interrupts, optionally round-trips generated and provider-hosted files through reserved activities, and completes canceled runs without an unsupported outcome. Both protocols also support approval requests, strict resume decisions, and replacement arguments. Vercel AI accepts file input, streams generated files, emits custom data and source chunks from tool metadata, round-trips compaction, tool-availability, provider, and message metadata, supports dynamic tool history, resumes external deferred tools, emits version-correct invalid-input and denied-output lifecycles, closes open tool inputs before errors, and emits cancellation chunks.
- An official A2A Go SDK executor with sanitized task history, streamed artifacts, dependency resolution, and task lifecycle states.
- Terminal and browser chat entry points with provider-prefixed model inference, MCP configuration, streamed tool status, and session history.
- Durable operation backend contracts with stable naming, codecs, cache identity, explicit model ownership, and Temporal, DBOS, and Prefect registration policies.
- Typed embedding clients for OpenAI-compatible APIs, Google Gemini and Vertex AI, Cohere, VoyageAI, Amazon Bedrock, and local Ollama models.
- Direct image generation and editing through OpenAI, Google Gemini and Vertex AI, and xAI, with native-or-local capability fallback, portable geometry, provider settings, batches, wrappers, deterministic fakes, and OpenTelemetry instrumentation. xAI uses its official gRPC protocol.
- Typed prompt templates and deterministic XML formatting for structured prompt data.
- Agent delegation through typed tools with nested usage and limit propagation.
- OpenTelemetry tracing and metrics for agents, model requests, tools, output functions, compaction, and embeddings.
- Bidirectional realtime sessions with portable speech history, audio and transcript taps, concurrent tools, interruption, reconnection, OpenAI Realtime, Azure OpenAI and Voice Live, Gemini Live, and xAI Grok Voice transports.
- A runnable Logfire OTLP export example with privacy-safe defaults.
- PydanticAI-compatible message serialization, multimodal content, speech history, compaction boundaries, cache points, sanitization, and history repair.
- Evaluation task adapters for `pydantic-evals-go`.
- Recorded generation and Google Gemini/AWS Bedrock embedding provider tests, deterministic fake models, race tests, and per-package 100% statement coverage.

### Changed

- `images.NewImageGenerationCapability` now returns `*images.ImageGenerationCapability[Deps]` so repeated declarations merge direct settings and native configuration. Pass it through `ai.WithCapabilities` as before. If you passed its result to `Agent.AddNativeOrLocal`, use `ai.WithCapabilities` instead.
- Preserve separate OpenAI Chat text parts when streamed tool calls appear between text chunks, including tagged thinking streams.
- Capabilities with stable IDs now combine within one registration layer and are replaced as complete wrapper subtrees by matching run capabilities. Invalid collisions and unsafe default merges fail before execution.
- Dynamic image-generation and X-search fallback subagents now resolve the same native configuration as the outer path. Models without native tool-availability deltas receive provider-neutral synthetic search exchanges without splitting parallel result batches.
- All library packages now live under `ai/`. The core package uses `github.com/Kludex/pydantic-ai-go/ai`, and subpackages use paths such as `github.com/Kludex/pydantic-ai-go/ai/models/openai`.
- Browser chat now serves PydanticAI's official `@pydantic/ai-chat-ui` with cached remote or local HTML, model and native-tool selectors, approval continuation, and configuration and health endpoints. `webchat.Config.AllowedHosts` now permits only IP addresses and localhost by default; set it to `[]string{"*"}` only to restore unrestricted host access behind an authentication boundary.
- Forward visible typed custom events through AG-UI and Vercel AI, and add capability-owned attribution, immediate decision dispatch, ordered listeners, listener timeouts, and durable event envelopes.
- Preserve kind-colliding application tool-return maps, restore uploaded-file serialization defaults, and normalize Vercel URL and JavaScript binary tool outputs.
- Resolve bundled standard and realtime model context windows from `genai-prices` v0.1.6 metadata, while preserving explicit and unknown profile values.
- Add Logfire messages and JSON schemas to model and tool spans, including model-visible retry and terminal-failure results.
- Widen Vercel AI `Chunk.Data` and `UIMessagePart.Data` from object-only maps to arbitrary JSON values. Existing map values remain valid.
- Emit Vercel AI response metadata through the protocol's final `message-metadata` chunk instead of attaching it to `finish`.
- Widen AG-UI `Message.Content` from text to arbitrary protocol content so typed multimodal input and structured tool results can round-trip.
- Default AG-UI streams to protocol version `0.1.19`; set `Config.Version` or `StreamConfig.Version` for an older frontend.
- Widen AG-UI `Event.Content` to carry either tool-result text or structured activity snapshots.
- Add opt-in AG-UI file preservation without weakening the separate uploaded-file trust setting.
- Forward detached AG-UI state, context, custom properties, and resolved run IDs to dependencies implementing `RunInputReceiver`.
- Add a run-scoped AG-UI queue for state snapshots, JSON Patch deltas, and custom events.
- Widen AG-UI `Event.Delta` to carry state patch arrays as well as streamed text.
- Preserve AG-UI developer messages, typed-tool kinds, failed outcomes, and provider-native identities through encrypted metadata and echoed history.
- Infer embedding models for the audited OpenAI-compatible provider aliases, including environment-configured LiteLLM, Snowflake, vLLM, and GitHub Copilot endpoints.
- Preserve Anthropic stale-thinking recovery and active-turn container uploads, normalize OpenAI-compatible finish behavior, and map Anthropic web-search usage for pricing.
- Send native JSON Schema output through Anthropic `output_config.format` on supported Claude model families.
- Extend reflected JSON Schema with embedded structs, nullable pointers, JSON/time/text/base64 representations, and common validation annotations.
- Add typed Gemini and Vertex cached-content references with API-required system and tool omission.
- Add typed Vertex Model Armor prompt and response screening configuration for non-streaming requests.
- Add typed Anthropic container reuse, managed skills, fresh-container requests, and model-gated code execution versions.
- Add profile-aware Anthropic adaptive thinking, effort mapping, and model-specific reasoning restrictions.
- Add OpenAI Chat Completions input for provider-hosted document file IDs.
- Add names, descriptions, extension URIs, and detached metadata to streamed A2A artifacts.
- Expand reflected JSON Schema annotations with required fields, constants, compositions, conditions, containment, content metadata, and comma-safe JSON values.
- Add sanitized A2A related-task histories and artifacts to agent context.
- Resume A2A deferred calls and approvals from authoritative stored task state without repeating completed tool side effects.
- Adapt official A2A clients into blocking static and streamed models with multimodal requests, task continuity, extension and push configuration, artifact metadata, and inspectable failures.
- Configure implicit native web search on Groq compound models with validated domain filters.
- Translate portable reasoning by Groq model family and report Qwen 3 effort overrides.
- Normalize Groq compound search executions into provider-native call and return parts.
- Restrict Groq multimodal prompts to supported URL and inline images before transport.
- Recover Groq `tool_use_failed` payloads as retryable static and streamed model output.
- Read terminal Groq streaming usage from the `x_groq` envelope.
- Split Groq `<think>` content across static and streamed chunk boundaries.
- Align reflected schemas with custom JSON marshalers, `json:",string"`, fixed arrays, JSON-compatible map keys, numeric JSON values, and Go's embedded-field selection rules.
- Complete Draft 2020-12 reflected-schema annotations with structured merge and replacement escapes.
- Normalize tagged Chat Completions reasoning, moderation metadata, and `o1-mini` instruction roles.
- Add local and Ollama Cloud Chat Completions models with image, reasoning, and structured-output support.
- Add Cerebras Chat Completions models with GLM and GPT-OSS reasoning behavior.
- Add Hugging Face Inference Providers with routed endpoints, tagged reasoning, images, and function tools.
- Add Cohere v2 Chat models with thinking, function tools, structured output, and billed usage.
- Add Crusoe Serverless Inference models with guided output and family-aware reasoning.
- Infer uploaded-file media types and stable identifiers when callers omit them.
- Complete the audited OpenAI Responses, native-tool, compaction, and serialized-content surfaces.
- Preserve Bedrock static and streamed request IDs, traces, performance settings, and additional response fields.
- Preserve Gemini static and streamed traffic-type metadata and complete its native-tool audit.
- Preserve Anthropic static and streamed text citations as detached part metadata.
- Complete OpenRouter downstream profile handling with safe non-leading system-prompt fallback.
- Add native Mistral Chat Completions with streaming, thinking, tools, caching, and multimodal input.
- Add Snowflake Cortex models with account-scoped endpoints and Claude reasoning.
- Add Amazon Bedrock Mantle models with endpoint routing, bearer or SigV4 authentication, and response-scoped tool-call IDs.
- Add xAI generation models with reasoning, uploaded files, native tools, and X and collections search.

### Deprecated

- Nothing is deprecated.

### Removed

- Nothing has been removed.

### Fixed

- Accept OpenAI Responses web-search progress events without aborting streamed runs.
- Keep realtime sessions open when automatic barge-in is enabled for a model without interruption support.
- Let a realtime tool close its session without racing the connection pump into waiting on that tool.

### Security

- No security fixes have been released yet.

[Unreleased]: https://github.com/Kludex/pydantic-ai-go/compare/v0.8.0...HEAD
[0.8.0]: https://github.com/Kludex/pydantic-ai-go/compare/v0.7.1...v0.8.0
[0.7.1]: https://github.com/Kludex/pydantic-ai-go/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/Kludex/pydantic-ai-go/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/Kludex/pydantic-ai-go/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/Kludex/pydantic-ai-go/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/Kludex/pydantic-ai-go/commits/v0.4.0
