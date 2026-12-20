# Compatibility policy

This project follows [Semantic Versioning](https://semver.org/).

## Version guarantees

The module is currently in the `v0` development series. A minor release may change a public API when the change is required for correctness or PydanticAI parity. Each breaking change must appear in the GitHub release notes with a migration path. Patch releases do not intentionally break documented public APIs.

After `v1.0.0`, incompatible public API changes require a major release. Additive APIs and backward-compatible behavior changes may ship in a minor release. Compatible bug fixes may ship in a patch release.

Deprecated APIs remain available for at least one minor release when a compatibility shim is practical. A security issue, data-corruption bug, or upstream provider removal may require immediate removal. The release notes will state the reason.

## Public Go API

The compatibility promise covers exported identifiers in the `ai` package and its provider, embedding, MCP, retry, workspace, and evaluation packages. It also covers documented option precedence, lifecycle ownership, concurrency behavior, and errors intended for `errors.Is` or `errors.As`.

The following details are not stable contracts:

- Identifiers below an `internal/` directory.
- Exact error strings.
- Examples and test helpers not exposed from a library package.
- Undocumented provider metadata fields.
- Private OpenTelemetry attributes. Use documented `gen_ai.*`, `pydantic_ai.*`, and versioned instrumentation fields.

Adding a method to a required Go interface is a breaking change. New provider features should use optional interfaces discovered by type assertion. Adding a field to a public struct is compatible for keyed literals, but consumers should not use unkeyed literals for library structs.

## Go versions

The `go` directive in `go.mod` is the minimum supported Go version. CI tests that version and the next Go release.

Raising the minimum Go version may happen in a minor release before `v1.0.0`. After `v1.0.0`, it requires a major release unless the old Go version no longer receives upstream security fixes.

## Persisted messages

`MarshalMessages`, `UnmarshalMessages`, and `Conversation` JSON are the stable persistence boundary. The project preserves documented discriminators and continues to decode supported legacy aliases. New optional fields may appear in serialized messages without a major release.

Compatibility claims apply to the PydanticAI baseline recorded in `CHECKLIST.md` and `.upstream-sync.json`. A checklist item marked partial does not promise compatibility for the missing upstream variants, and an upstream change the checklist lists as open is not claimed.

Application-defined values in metadata or tool returns must remain valid for the application's own decoder. Provider-specific opaque values may stop replaying when a provider removes the corresponding API.

## Providers

Provider APIs change independently of this module. A compatible release may add model names, settings, metadata, finish reasons, or native tools. Removing a provider package or a documented setting follows the version guarantees above.

A provider can reject a model or feature that its remote API no longer supports. This is not a Go API compatibility break. The library should return an inspectable error instead of silently changing the request.

## Audited upstream additions

The port includes these applicable changes through the baseline recorded in `.upstream-sync.json`. Changes `CHECKLIST.md` lists as open are not included:

| Commit | Go behavior |
| --- | --- |
| `e6eee68add2178c45d0e5603ae57f52b248d0d7d` | Generic System One questions when options provide the meaning but instructions are absent; `systemone.Profile.RequiresInstructions` can explicitly disable the fallback |
| `5855737715205bafee933f842b413f7cb483ffa1` | Indexed keyword tool-search corpus, invalidated by names, descriptions, membership, and order; concurrency-safe ranking preserves undiscovered-first and corpus-order ties |
| `5274216031eeceef1523d78e835c34410e13b376` | Portable `ModelSettings.Cache`, `CacheConfig`, and `Caching`; provider-local precedence, retention snapping, stable-prefix-only caching, wide-turn boundaries, honored-tier outlook, and missing-configuration telemetry |
| `db506e2ede9295885d8691c91d6c415fc717910b` | OpenAI stable-prefix-only caching keeps the implicit breakpoint when the final Chat or Responses request has no explicit breakpoint; caller-supplied provider options still take precedence |
| `d1696e53f54db0c48eb0ac226d9b1be4a4c625bc` | `ModelResponse.FailedAttempts` and `FallbackExhaustedError.Attempts` record failed and rejected fallback attempts; their tokens and cost count toward run usage and limits but not `RequestLimit` |
| `7db7a4d8c4b7b7b85b8636cf0b6e3305bafb5167` | `ai/models/openaidecisions` with image input and pre-transport limits |
| `9dc19d568a1303b32a6b2c9a432ed23f2540b329` | `LiveModel.AnswerWebRTCOfferWithHistory` seeds GPT-Live history through the offer, and `ConnectWebRTC` rejects a sideband whose history differs |
| `9e0099f70e862f82d7c1eaced2116762cde028e5` | `webchat` returns 422 for undecodable requests and unsupported triggers |
| `209e15e1c2b87d0b40059940b1b15e96fce240fe` | An expired run-context deadline ends the run like `RunContext.Cancel`; `RunCancelledError` also matches `context.DeadlineExceeded`, and its `Unwrap` returns `[]error` |
| `687ed343c152a96a48db60d5c5cfde31ae31f185` | `SystemPromptPart.Scope` and `SystemPromptScopeRequest`, sent natively as Anthropic `clear_at` system entries |
| `7de6c8099d8c1fa2ad45b03e5195ff2d16ff738b` | `ModelProfile.ToolCallIDLength` replaces unfit tool call IDs in requests with stable hashes; Mistral models use nine characters |
| `8a93bcbb23c09e4987d73edd3bcce6c57d74568e` | `ModelProfile.MimicsAssistantMessageFormatting` carries foreign reasoning in a user turn on Anthropic and Bedrock Claude |
| `281549b20d70b04212145c5c23728e922e639dc7` | Native tools whose constraints a model cannot apply report unsupported, so local fallbacks run |
| `dd5749fe17623975885a3aaeb9c21ae33f5f5f6d` | `ai/models/meta` and the `meta:` inference prefix |
| `69b8fb456fd594c9c4512b54d6052d648dc41dcc` | Responses are priced with their string provider details as `genai-prices` price context, including the reported service tier |
| `4ed2399c84dd0a86f2781eaf029976fe7a81a5ee` | `ai/realtime/elevenlabs` runs realtime sessions on hosted ElevenLabs Agents; Go's `ToolChoice` has no allow-list, so only `ToolChoiceNone` narrows the agent's tools |
| `4dd2e0fa69222cbe32c34e09d464bd1f0e5551ed` | `ai/models/openaichatgpt` and the `openai-chatgpt:` prefix sign app users in with ChatGPT |
| `bbe9f1afad18501322629e0e109c8895f466116e` | `UnsupportedSettingWarning` reports ignored settings through `slog` or `WithUnsupportedSettingSink`; Python's `timeout` and `max_retries` client settings have no Go counterpart |
| `47f87229b1d4523d9f2fd1a6da0707ff3e7923bb` | A dropped GPT-Live session without a working reconnect ends with a non-recoverable `SessionErrorEvent` |
| `5049c94cb94b529ab6da092c59564fb3bc19cdf2` | Realtime `TurnCompleteEvent` waits for every pending response and tool call |
| `977e56bbb62fa93b641d5b04305447264725c306` | `FormatAsXML` writes keys that are not XML names as `<item key="...">` |
| `478f1a2a1cea49417426da9d45ef22a124d87806` | `WithToolKind` accepts validated `namespace.name` kinds; Python's typed tool-part registry has no Go counterpart |
| `4645db8f1bee825a2648b7e613520996139ec671` | `ChatCompatibility.ReasoningContentOnToolCalls` sends an empty `reasoning_content` on current-turn tool calls when the request reasons; Go keeps its current-turn-only backfill instead of Python's every-turn `'field'` mode |
| `8404728a6de1b741a3371defefd285961e8acc3e` | OpenAI accepts `scale`, `fast`, and `ultrafast` through the open `ServiceTier` string; the portable constants are unchanged |
| `f252a8d3776b5af305d08aa22f3d5e975d04de70` | Claude Fable 5.2 and Mythos 5.2 fall back to automatic output-tool selection and retry stale thinking blocks; Go has no `anthropic_speed` setting or mid-conversation effort parts to extend |
| `e8c98cec474bbb828161d9d63867a54c926e9135` | Gemini 4 Carbon snaps thinking levels to `LOW`, `MEDIUM`, or `HIGH` |
| `c5a1d4e2dabe828d0b08e0e6ca1a09c50da2a24f` | Anthropic fast-mode responses record `speed: fast` in `ProviderDetails` for `genai-prices` |
| `26e5816bad12419b70ee6e49c2bfaaa86858743b` | File URL downloads for one provider request share a 500 MiB total alongside the 50 MiB per-file limit |
| `c8f4a6e4e676dadd53066d7e8232b2814262f710` | `StreamedRun.Result` is nil when the stream fails after the run finished |
| `d8bcca9ce06da5cdb998c8e15275cb1ae0865280` | `ai/models/googledecisions` and the `google-decisions:` prefix run Gemini Decision models on the Gemini API only |
| `7ae4e2c8a418121ad044fc2d222b903af678b4b6` | A `MaxTokens` above a Claude model's maximum output is lowered to it on Anthropic and Bedrock Converse, unless an `output-` Anthropic beta is requested |
| `451c51eb77c449b03387ed2d659cad61bc332ebc` | Bedrock Converse sends `reasoning_effort` for Z.AI GLM and DeepSeek V3.2; Go has no per-step output-mode fallback, so DeepSeek V3.2 rejects output tools while it thinks |
| `ff0c4ddf9ab58aa9395ca722c3d0c6df0bf425b9` | `WorkspaceCommand.Dir` starts a command elsewhere through `/bin/sh` |
| `2652686fad85bfeb48693ee2c4cfd2e42136967c` | Gemini 4 Hydrogen takes `XHIGH`; other Gemini models still snap `ThinkingLevelXHigh` to `HIGH` |
| `db141af6d7c4f215259cb16d6cbf48de73018b76` | A nested `FallbackModel`'s rejected attempts ride on an error it does not fall back on, so outer fallbacks and run usage count them |
| `75ef1a9bd9b6a841efc320adc9a27668bd689bb1` | Google embeddings return `ModelTransportError` for connection and read failures |
| `8a04f26304ec86f3588feece8689f6fa14c6ed41` | Bedrock Converse inlines `$defs` in Z.AI GLM-5.3 tool and output schemas |
| `44443816fc816a5bc3ede57c54f60ccd12c1227f` | Bedrock Mantle GPT-5 Responses tool call IDs are stored as `call_0_<hash>` of the response ID or timestamp and restored only for the same Mantle endpoint; Go has no portable `ModelProfile` flag for other OpenAI-compatible endpoints |
| `b34a8fa230b0939a6103d3387137e69f0231e507` | `mcp.LoadToolsets` runs `command` for an entry that also has `url` |
| `86d9ad923931d600f78bb100d402b9921b2db467` | `anthropic.Settings.InferenceGeo` sends `inference_geo` and reports it in `ProviderDetails` only when sent; the legacy Bedrock client ignores it with a warning |
| `55ab870d5eacbe77355ea509003ffb6a055e347b` | `groq.Settings.ServiceTier` sends Groq tiers, including `performance`; portable `default` becomes `on_demand` and `priority` is omitted |
| `ba805d5d431e1dc6c0b1eb6202201907f727d234` | Mistral Large 4 maps `Thinking` to `low`, `medium`, or `high`; disabled thinking sends `low` because the model cannot turn reasoning off |
| `b1fce8f412b927ac7f8b60c7ddcc644aefb75242` | Together and Bedrock Converse inline `$defs` for published MiniMax models; Python's MiniMax thinking flags have no Go counterpart |
| `6dae6b4fc7ab83cf77f9683f693170493addcf99` | `ModelProfile.RejectsUnpairedToolCalls` pairs translated tool-search history for OpenAI and the direct Anthropic API, per fallback candidate |
| `6f0aff79a6cbbf5579e16dddbd1be32add89e5e6` | OpenAI Chat returns the fallback-eligible `openai.RequestRejectedError` before sending tools to GPT-6 with reasoning on |
| `16a89753961db3e431b5728fdaacc37d03b851de` | `openai.Settings.SafetyIdentifier` sends `safety_identifier` on Chat Completions and Responses, not on token counting |
| `b5dcf1bdb4c51714c424a1b85c8f4d12544edd9d` | xAI sends portable `default` and `priority` service tiers, omits `auto` and `flex`, and reports the served tier |
| `43f82e2653dd56d7a26361b1299d0afcb437f4ec` | Gemma 4 on Google takes `MINIMAL` or `HIGH` thinking levels and keeps strict tools off |
| `6ee7f29f03a746653de405cf9494e14a68ccd317` | `openaicodex.WithBaseURL` and `openaichatgpt.WithBaseURL` take an HTTPS base URL and scope credentials to its host and port; the other OpenAI-compatible packages already had `WithBaseURL` |
| `3fedb529d67e300e9e6a91268800f8baaed76bef` | GPT-6.2 Sol and Astra always reason on OpenAI and reject Chat tools while reasoning |
| `ce86fde1f4a74d19e5fd1712fdb1fc0bffee7a64` | Bedrock Converse drops `StopSequences` with an `UnsupportedSettingWarning` for the model families that reject them |
| `c4e8f349a8d493046e8b643fe3630c34a9b9356a` | Anthropic tool-search calls replay input fields beyond the query from `ProviderDetails["extra_input"]` |
| `ba082ea2c8429998d36a23e7a73b2402ba83031d` | Cohere `tool_plan` becomes a `ThinkingPart` with `ProviderDetails["tool_plan"]` and replays as `tool_plan` |
| `55b80a96ccba15990a3f24c8afc5ba37b90a301a` | Hugging Face `reasoning` fields become `ThinkingPart`s |
| `7fd63b57fe46a0c11c749e628005b73dff9c0ccd` | Groq forwards `Thinking` to Muse Spark Open and MiniMax M2.7 and rejects native output with function tools before sending |
| `a2df543325761f0750f9209fb34fb6b03d95b3f3` | OpenRouter `qwen/qwen3.8-flash` relaxes a resolved forced output tool while reasoning and returns `openai.RequestRejectedError` for an explicit forcing |
| `e80413569727eb2185b8b1cd58519a6dfdffb393` | xAI uploads each distinct document once per model |
| `7b517b1e44338adad21b589588a895c90bd8d793` | An id-less OpenAI Realtime `response.done` closes the active response's tool batch |
| `4326c21272d2bbe3cdda6fb68898c5af0f1e964c` | On the `openai` provider, minimal effort sends `low` to GPT-5.1 through GPT-5.5 |
| `8833aee26d9f69e4de93125c29d5b0c26cd27976` | On the `openai` provider, `gpt-5-search-api` sends no reasoning effort and no sampling settings |
| `6954c15ce9078ae74e3fd0e2d4013aeb58d71538` | On the Gemini API, disabled thinking sends a 128-token budget to `gemini-2.5-flash` |
| `d2863ab24f7df13c7ac6e55e603e1088e3cf4723` | On the Gemini API, minimal thinking sends a 512-token budget to `gemini-2.5-flash-lite` |
| `0dbd1e646a7c8318dd1c15d8cebf921280d47f49` | On the Gemini API, `gemini-4-neon` takes `LOW`, `MEDIUM`, `HIGH`, and `XHIGH` |
| `792caee15441bb51e32603f9df849f070f2ce439` | OpenAI Chat counts Gemini thinking reported only in `total_tokens` as output and reasoning tokens |
| `dbc3d126836528c59c76ddac00fa38b00a1b1e74` | Anthropic token counts leave out `container_upload` blocks |
| `94a91072200f96fe128935e9c81bb2a3bf5f94b5` | Anthropic skips unknown content blocks and deltas with a warning |
| `03201f889abd88131c2dcf4c84367bdec20affb9` | OpenAI Chat and Mistral inline `+yaml` binary content as text |
| `c95a241d9f4a3f123522d5ee56e611f40566839c` | OpenAI Responses omits an `fc_` item ID on a replayed client `tool_search_call` |
| `1c470a38a343519bf988c4f103e5e46be9618ffa` | OpenAI Responses omits a `tsc_` item ID on a tool search replayed as a `function_call` |
| `d682f0acc07b2fb7ef420b49707dd1e92329f295` | OpenAI Responses records `input_transformations` in `ProviderDetails`; there is no span event |
| `4f624a87b58099fe31fe4cbf19fe11681f9f54e2` | Safe downloads block `192.88.99.2` and `2001::/23`, except its globally reachable assignments |
| `f1890796f19b2e51fa31d4bee1920a016e86eb00` | Vercel AI user files keep a caller-set `Identifier` across round trips |
| `10cdc94c17d29e8677b34f401f4e3d0243d4c711` | GPT-Live takes a custom voice through `LiveSettings.VoiceID` or `openai_voice` as `{"id": ...}` |
| `acbd14a6c7e1712a95addc50b5dddfb10f6f04b5` | OpenAI Chat returns `openai.RequestRejectedError` before sending tools to GPT-5.4 (not Pro) and GPT-5.6 with reasoning on |
| `aa012ea601fe09c1a6976b901dbd853f2a51cdc1` | Groq sends mid-conversation system prompts to `openai/gpt-oss-*` as `<system>` user text |
| `bbee45c7d7d87bd36341dfbaa6dee85b9aba0e84` | A Chat stream missing the finish reason `ChatCompatibility.RequireFinishReason` promises returns `ModelTransportError` |
| `d2b4ca306dc2fab63f52ac12e6dc4ea7050c06d9` | `mistral-large-latest` maps `Thinking` like Mistral Large 4 |
| `549f19aaae83c399eda6a2982894d6082f666a27` | Bedrock Converse inlines `$defs` for DeepSeek V3.2 |
| `fe05fb0763e2a8d4c525f1b46366518ccc59c7cf` | AG-UI loads native tool returns ahead of the function calls that follow their native call |
| `e3bc117dd9cd5e339888b791b00a66c4295bd11e` | AG-UI multimodal content keeps a caller-set `Identifier` across round trips |
| `8085ad743d6b0b1cbb97c445abe2a745119f2524` | Vercel AI SDK v6+ closes a discarded or interrupted tool call with `tool-input-error`, and loads its `rawInput` |
| `0b52adf8a6813d1a783e9e2222771532036c12c7` | Local keyword tool search matches words in any script; Latin words and ASCII numbers stay separate from neighbouring scripts |
| `88fcd52ec5d06f1145aa2c7701c31ee9fb9f0f55` | Google sends `videoMetadata` for inline and uploaded files only when their media type is video or `application/octet-stream` |
| `d4930a2f6df9dafe919b6f20d5fa8e805c454b73` | Bedrock Converse drops sampling settings and caches for 30 minutes on GPT-6.2 Sol and Astra |
| `d542e2b9e6990c060f5238858f874276ca89b286` | `gemini-4-neon` takes `LOW`, `MEDIUM`, `HIGH`, and `XHIGH` on Vertex AI as on the Gemini API |
| `b020c2f07c2f390a76e358d9d41e99f5fcb55966` | Azure AI Foundry `gpt-oss`, `qwen`, and `glm-5.3` deployments get their family's tool-choice, schema, and strict-tool traits; Kimi's thinking flag has no Go counterpart |
| `d759b21dfd1a6b2cf3454c680541f748037362cc` | Image generation and each GPT-Live tool result share the 500 MiB file URL download total |
| `d0b3744f22c91c47f545caf4dde8e96e3851365f` | `ai/models/openrouterdecisions` and the `openrouter-decisions:` prefix run OpenRouter decision models on `/systemone`, with refusals as `ContentFilterError`, OpenRouter-reported (and BYOK upstream) cost in `Usage.CostUSD`, and no image input yet |
| `52fa940b737a309a9451ef641f53b9456bcf7f3a` | The Vercel AI adapter skips an `approval-responded` part whose own message also holds that call's output part |
| `e6c3b725afc751f8c6b8af224dd3b00cf806a2e6` | Calls skipped after a final result carry `ToolReturnOutcomeSkipped`, which AG-UI round-trips; the Go Vercel AI loader has no outcome-claim channel, so a skipped call reloads as a success there |
| `9ddc3ecd6b47a512a723ffaaa8035b8eb52b87b8` | Mistral sends a user message right after a tool message on `api.mistral.ai` and keeps the `OK` separator on other hosts; `mistral.WithUserMessageAfterToolMessage` overrides the host default |
| `8144088469e637301d0631b9d28a3da46c6c9ee6` | Crusoe joins leading system messages into one for `Qwen/` models through `openai.ChatCompatibility.SingleSystemMessage` |
| `f12542698e445de594d9203316a095f46fb196e7` | `gemini-4-live` and its snapshots, but not `gemini-4-live-translate`, get the `gemini-3.8-live` tool behavior and always send `MINIMAL` thinking |
| `391b9c06934574872342e8349c8bc386777ceee3` | OpenAI-compatible Chat streams already held back partial `<think>` tags across deltas; they now also release held text before a provider-executed tool result |
| `d8fba198ce41ddc78656d2e64a99287416eece46` | `SanitizeMessages` drops Gemini Files API, Cloud Storage, and scheme-less file URLs unless `AllowUploadedFiles` is set, and counts them in `DroppedProviderFileURLs`; a host Go's URL parser rejects, such as one with a percent-escaped dot, fails sanitization instead |
| `ce97776014d4fbbc6a652c3dd58af893f9d39b73` | File URL and uploaded-file media types come from the upstream fixed extension table, ignoring `;` path parameters and reading `.gz`-style suffixes as encodings; Go has no `BinaryContent.from_path` or document-format lookup to change |
| `f2eae9f9ae228664e53718d12c69f6fd4217f426` | `WithMaxToolConcurrency` gives each run its own tool-call limit and `WithToolConcurrencyGate` shares one, both counting output tools and naming an unknown tool `tool:unknown`; Go realtime sessions are not limited |
| `46254774a6349a0c35d5fc8db356adc79a7f5856` | `WithInstrumentationMessageHistory(false)` records only the current request in `gen_ai.input.messages` |
| `00c4fc4159b9459757e74674721331247fa9da38` | `openaicodex.StartDeviceLogin` and `WaitForDeviceAuthorization` run the Codex device-code login without following redirects |
| `6a0ed55dd99a67d90fdf36a7ccf0f464e251974b` | `gemini-nano-banana-2.1` and `gemini-nano-banana-3` generate images with their thinking levels and geometry, and only Nano Banana 3 takes the 8K tier; Go has no tool, structured-output, or penalty profile flags to set for them |
| `93c9ef5365d39ecc9e9a4d59e14dfb69fcd780fa` | GPT Image 2.5 and 2.6 Flare and Sunburst take GPT Image 2 geometry and are rejected as subagent models |
| `32d8f94f160006fb92bfa68906d558feae14dc2e` | Google maps the `MALFORMED_RESPONSE`, `MISSING_THOUGHT_SIGNATURE`, `ESCALATION`, and `PUP_LIMITED_DISABLED` finish reasons; the SDK API-version pinning has no Go counterpart |
| `959108abd3febbde7140abf07d9809a566f033f3` | Anthropic lowers a level-picked thinking budget to fit an explicit `MaxTokens` on Claude models on the direct API, unless the `interleaved-thinking-2025-05-14` beta is requested |
| `cdb8f6509dc27c53fca02163a1812193d1f1eb19` | Anthropic leaves out a signed thinking block that leaving out inactive advisor history would put directly after another; Go has no `redacted_thinking` blocks |
| `c91351ad84480c14933b48e2bb29fb6cbb2b8614` | `UsageLimits.OutputTokenLimit` refuses the next request when carried output usage is already over it |
| `ce1390e0b1976e743ec785a3a0593fcdc4e97ef3` | Usage attributes include `gen_ai.usage.reasoning.output_tokens` from `Usage.ReasoningTokens` |
| `7d29564256dd220b55c5a3f1fd755f43dc8b9ee5` | Meta `muse-ember-` models get the Muse profile |
| `fc145da59c59eba33553bec7867f429813aa8301` | Z.AI sends `tool_stream: true` on streamed tool requests to GLM 4.6 through 5.4, never through a gateway |
| `59b91f6d2208d6eecc3a9d00babe5492f3d119c2` | `CompactionPart.EncryptedContent` and `CompactionPart.Kind` serialize as `encrypted_content` and `kind`, with the legacy `provider_details` copy kept and read back; Go's `CompactionPart` stays response-only |
| `241d47d55e8b3cc58c54aaa0f729653281d833fa` | Anthropic and OpenAI Responses restate the current instructions as a system part at the end of the first request after the compaction they send; Go has no instruction delta parts to order it against |
| `c30a98f6f8fc3bc92f495edcf70572a2c78099d9` | `Workspace.Move`, `Workspace.Copy`, `WorkspaceMove`, and `WorkspaceCopy`; a local move across filesystems does not keep the source's group or POSIX ACL |
| `edd841b83c306be9aeb5dd302ac4180993d3028b` | OpenAI, Azure, and xAI realtime connections skip a tool batch's held-back follow-up when nothing joined the conversation since the last `response.create`, and send a held-back request before the ending response's follow-up |
| `fe15d631e582627c3cfc1f7b61c6d8e25925b5cb` | `Instrumentation` records `pydantic_ai.approval.decision` span events; Go has no `answered_by` attribute or durable replay state to read |
| `dfbd1bfdb915ecb914d18ec6fcee4f5085834c34` | `WithInstrumentationSpanMetadataKeys` records chosen run metadata keys on run, model request, tool, and output function spans |
| `79c24a0ce7e8b2218a2196bdf818ea15f059efb2` | Trace messages mark a `ToolAvailabilityDeltaPart` with `kind`; Go has no settings or capability-load delta parts |
| `d436dee7480fcbb109f710a3eff9c6a0c4328173` | `gpt-6.3-astra` always reasons and rejects Chat tools while reasoning; Go has no `reasoning.mode` or stable-instructions-as-input setting to gate |
| `ca91b246d041c456d43b063fd471c1ae8a4cb480` | OpenAI Chat and Responses send `tool_choice: auto` for Muse models on the `openai` provider |
| `ec987267f2321683e21749bf049398d0e1edbb32` | `SanitizeMessages` drops YouTube URLs unless `AllowUploadedFiles` is set |
| `d33b248c133a0aeeaff4aa459c44e64b4aaaeeaf` | Google counts `web_search` tool-call queries when a Gemini 3 response has no grounding metadata, in static and streamed responses |
| `2b20c9307237886a9174f199ddb8c7bdcd21db65` | AG-UI and Vercel AI `Handler` streams send `: keepalive` comments after `KeepaliveInterval`, 15 seconds by default |
| `62a16cb75649b34f0df6c2aee4f38602b529a13c` | `gen_ai.system_instructions` holds one text part per instruction, and `pydantic_ai.instructions` records each one's source, name, and dynamic flag; Go MCP toolsets take explicit IDs, so no URL-derived toolset ID is withheld |
| `14fe0e18a7ab181c586af65ede1f5e3d29626447` | Gemini requests put each run of function responses in its own user content, apart from other request parts |
| `7b515f88b668db4eef15827969be69dd19a74f18` | OpenRouter OpenAI GPT-5.6 and GPT-6 routes send `cache_control` without a TTL for cache points, instructions, and messages, keeping at most four breakpoints |
| `a22ab6d87060abe198435b4475946bebfdb7fe18` | `openai.ChatCompatibility.SingleSystemMessage` also sends later system prompts as `<system>`-tagged user text |
| `310b2e111a85ba3924107a03f2dd6609e046a893` | OpenAI Responses sends `gpt-6.3-astra` WAV, MP3, MP4, WebM, and Ogg audio as `input_audio`; Go has no profile flag to opt other models in |
| `d66b0c1f60ceaa8418ca0c5e6ab6969f72293f07` | `openaicodex` and `openaichatgpt` token requests do not follow redirects |
| `014b3525257678a61d18d3b8607cd4b2a338a55b` | `MessageSanitizationOptions.StripProviderPartState`, always set by the AG-UI and Vercel AI adapters, drops native tool parts, part provider IDs, and unlisted `ProviderDetails` keys, keeping paired native tool searches |
| `cac520ad1d459f478007bbf270d15a419817b76a` | `MarshalMessages` and `UnmarshalMessages` drop user info and digest query values in `provider_url`; in-memory `ModelResponse.ProviderURL` is unchanged |
| `6ebd8bfa0aa9d956506b672f973e5ac68dea9ca8` | `openai.Settings.ReasoningDeadline` configures experimental persistent reasoning on Responses, adding the hosted `clock` tool, mapping `reasoning_deadline_exceeded` to `FinishReasonLength`, and round-tripping timing items while the deadline is set |
| `cd81cb11810c4e3b143018dc86ad9e5c6ebec6c3` | OpenAI Responses normalizes `audio/x-m4a`, `application/ogg`, `audio/x-wav`, and `audio/mp3` to their registered media types for `input_audio`, and keeps Responses audio input on its own prefix list |
| `1d407ac99dc33cc89938e57d757bd782b8106738` | OpenAI, Azure, xAI, and ElevenLabs realtime WebSocket dials refuse redirects to another scheme, host, or port |
| `239b459b6c43e9ef0f8458cb8a3043585134c8cf` | OpenAI-compatible endpoints render mid-conversation system prompts as `<system>` user turns by default unless opted in with `openai.WithInlineSystemPrompts(true)`; `openai`, Azure OpenAI, Bedrock Mantle OpenAI Responses, Groq (except `gpt-oss`), and Hugging Face keep the native role, and `gpt-oss` merges leading system messages |
| `19f831be747953e15a10cdeb7bd6e65444d5105a` | Structured text outputs strip Markdown JSON fences, and `StreamedRun.Outputs` streams partial outputs while a single fenced JSON block is still open |
| `5399d7fad39b68c8be97f972d88d94fa84bc3e73` | `ModelProfile.RestrictsToolCallIDCharacters` replaces tool call IDs outside `[a-zA-Z0-9_-]+` (including empty IDs) with stable 24-character base62 hashes while `ToolCallIDLength` takes precedence; direct Anthropic enables it by default and `anthropic.WithRestrictsToolCallIDCharacters` overrides it |
| `46b7a554aa16d357cebd3f2060cbcc1629b87e6f` | Vercel AI streams report `ContentFilterError` with a `finish` chunk (`finishReason: "content-filter"`) and `[DONE]`, with no `error` chunk; Go has no ACP adapter |
| `93eb5cebe974ec26034db46bfd73dbd65cea82bc` | AG-UI `PrepareInput` reads `provider_name` and `provider_details` from `AssistantMessage` and `ToolCall` `encryptedValue` under the `pydantic_ai` namespace and lets `SanitizeMessages` keep only safe keys such as Gemini thought signatures; Go has no AG-UI `DumpMessages` or `canonical_system` |
| `1f313767c2176d378b3025fb8d91e21736e0d523` | `Workspace.ReadFile` reads a file as `BinaryContent` with an extension-inferred media type (or `application/octet-stream`) |
| `0b39513fdc7aac79dccbc73fe5eec19a634810b6` | Typed function-tool argument decoding resets `ForceDownload` on nested `ImageURL`, `VideoURL`, `AudioURL`, and `DocumentURL` values before validators and tool handlers run |
| `4b88a0ffd0d2ae9eddea7ba459a2386ffde7506a` | Google Gemini rejects unsupported response parts and nameless function calls with `UnexpectedModelBehaviorError` identically in static and streamed responses; Go's OpenAI Responses adapter keeps returning explicit errors on `mcp_approval_request` |
| `bada94f5184549e84dde0778afaf7901ed3134e6` | Workspace operations inside an instrumented run record `workspace {operation}` spans with workspace identity, redacted file paths when `include_content` is false, file size, exit code, and `FileNotFoundError` left unset |
| `9a4dfcbc464022acb27bc1f04ed8b20757e1f8b0` | Safe downloads block Oracle (`fd00:c1::a9fe:a9fe`), Akamai (`fd00:a9fe:a9fe::1`), and OpenStack (`fe80::a9fe:a9fe`) IPv6 cloud metadata endpoints |
| `1c6f53b3c1048a26619049592304e34ce08f856b` | Safe download `BlockedDomains` matches every IPv4 (`inet_aton`), IPv6, zone-qualified, and IPv4-embedding IPv6 spelling of a blocked IP address while `AllowedDomains` keeps exact spelling |
| `7c1779a24e3462c2d06c386bf094a722b3c721d0` | Bedrock Converse wraps non-object JSON `toolResult` values (except `null`) in `{"return_value": ...}` so Mistral models accept them |
| `c42354300545716520f5391ac37658944f90d242` | `workspace run` spans record `process.command_args` or `process.command_line` when instrumentation content is enabled |
| `6e27dd2f76e91e58fefc5d2d4336136ec802c891` | `gemini-helium` accepts `MINIMAL`, `LOW`, `MEDIUM`, `HIGH`, and `XHIGH` thinking levels on Google Gemini and Vertex AI |
| `2c168f3a325f28419ffcdc928fb2453932e860cb` | Vercel AI user messages flush preceding text/file prompt content before a `data-tool-availability-delta` part so the delta stays behind it |
| `d78d05eaade07f52225e95dc02175fe9a1a15da0` | `SanitizeMessages` strips framework-reserved `__pydantic_ai__` keys from `ModelRequest`, `ModelResponse`, and `ToolReturnPart` metadata and counts them in `StrippedReservedMetadata` |
| `0c23b18c0f9b0acb7eca56f35ab8467c77e34b72` | `ai/models/typesafe` sends image inputs as multipart `/v1/systemone` `assets` with the `TypeSafe-Danger-Zone-Images: true` header |
| `1b0316608fdf7749bfdd7eee4cd67e5d042c1ec7` | Bedrock Converse exposes `additionalModelResponseFields` on `ConverseStream` `messageStop` events too and omits gateway-only cost keys (`logfire_ai_gateway`, `pydantic_ai_gateway`) |
| `14bce54845a69e0825a45224fd3f95e0803b4e8c` | OpenAI Responses derives generated image media types from image bytes when `output_format` is omitted, falling back to `image/png` |
| `8a81d0c4773492fe338df7a743c30713b9c8a67f` | Structured output, output function, and union alternative decoders reset `ForceDownload` on model-chosen `FileUrl` values |
| `534f298add2f4a4fd7cf829519b4ea7e791d8978` | Anthropic labels force-downloaded `ImageURL` content from its explicit override (when it differs from the URL's implied type), else sniffed image bytes (PNG, JPEG, WebP, GIF87a/GIF89a), else the URL's implied media type |

Go keeps its existing tool-search limit contract: zero selects ten results and negative values are rejected. It does not adopt Python's negative slice behavior. Portable caching uses a typed configuration instead of Python's boolean/string/dictionary union. Nil is unset, an empty `CacheConfig` enables caching, and `CacheRetentionDisabled` disables it.

These upstream changes are permanently excluded. No Go code is added for them:

- `d9a8a4bbee3f37d990a7a9e9bfdc71c8ddba4d33`: canonical session events in the gh-aw clai2 runner. This port does not own a harness runner.
- `2132206fb5d6b7cbe0abaef6e17a4825bddde409`: relocate `MCPReadOnlyNoToolsWarning` to keep Python harness imports light. There is no corresponding library behavior or Go import-time warning mechanism.
- `f55bfd2d7b190c68ac7f78371f5da89fa9b11164`: change Harness spend accrual around durable continuation retries. The core change only documents a private Python observer consumed by that version-pinned Harness package.
- `36529f3a8ebc5a5675129fe6262223b9da0815ec`: cancel a Python graph stream when a parallel Harness `InputGuardrail` replaces it. This port has no Harness guardrail package or graph stream, and its synchronous Go `ModelRequestWrapper` contract does not expose a background handler task or `SkipModelRequest` replacement semantics.

- `90051ef7f6441552fa731e7bf6feb8cf3aa0ef42` and `3742e5c52f262dbb26200942192ace319ea40e74`: Python schema-def merging and `Agent.output_json_schema` introspection. Go namespaces union `$defs` and has no output-schema introspection API.
- `18a7211d0b79dfcd9554f85384d0db24b9ba8f0e`: list-form `tool_choice` naming output tools. Go exposes no portable list-form tool choice.
- `299bd60a76117cee235c751d69ee369751435e66`: a private request-context observer read by Harness `SpendLimits`. Go run usage already counts rejected attempts.

- `4e0d5caf19632884f4759bbfd1c42fe3f3889216` and `bbe2790190c2d7c704fa80a338bed9a70938f988`: Python's public realtime lifecycle contract and session-core tool dispatch with `request_limit`. Go's `realtime.Session` already owns dispatch and boundaries through `CodecEvent`s; adopting the Python contract would add required methods to `realtime.Connection`.
- `d585ba81623ee6b12015ff91ba7ff2dea1a928ee`: `ModelSettings['max_retries']` for provider SDK retries. Go adapters use direct HTTP with caller-owned clients and the `ai/retries` transport.
- `c0128863f56fc5d034cc894aac8d9a720da477df`: `xai_sdk` gRPC tool-result replay. Go's xAI adapter uses the Responses HTTP API.

Upstream patches are reference data, not executable inputs. These additions do not introduce harness capability loading or self-extension.

## Reporting compatibility problems

Open an issue with the module version, Go version, provider, model name, and a minimal reproducer. Include serialized messages only after removing credentials and private content.
