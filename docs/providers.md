# Provider configuration

Choose a model package and pass the model to your agent. Most packages read their standard API key environment variable by default. OpenAI Codex reads your Codex CLI login instead.

## Ignored settings

```go
package main

import (
	"context"
	"fmt"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/openai"
)

func main() {
	ctx := ai.WithUnsupportedSettingSink(context.Background(),
		func(_ context.Context, warning ai.UnsupportedSettingWarning) {
			panic(warning)
		})
	model := openai.NewResponsesModel("gpt-5.6-luna")
	agent := ai.NewAgent[struct{}, string](model)
	result, err := agent.Run(ctx, "Count to ten.", struct{}{},
		ai.WithRunModelSettings(ai.ModelSettings{StopSequences: []string{"5"}}))
	if err != nil {
		panic(err)
	}
	fmt.Println(result.Output)
}
```

Most settings a model does not support, like `Temperature` or `Seed`, are tuning knobs. Models ignore them silently, so the same settings work across providers. Four settings change what a request guarantees, so a model that ignores one warns instead:

| Setting | Warns when |
| --- | --- |
| `StopSequences` | Non-empty |
| `ParallelToolCalls` | `false` and the request has function tools |
| `ExtraHeaders` | Non-empty |
| `ExtraBody` | Holds fields other than the provider's own typed settings |

The warning goes to `slog.Warn` by default. `ai.WithUnsupportedSettingSink` sends it to your function instead, as an `ai.UnsupportedSettingWarning`. The example panics, so an ignored guarantee fails loudly. A nil sink silences the warnings.

OpenAI Responses ignores `StopSequences`. Gemini ignores `ParallelToolCalls` and raw `ExtraBody` fields. Bedrock Converse and Cohere ignore `ParallelToolCalls`. Bedrock Converse also ignores `StopSequences` for the models that reject them: OpenAI, xAI, Qwen, Google, Z.AI, Moonshot AI, MiniMax, and NVIDIA models, DeepSeek V3.2, Writer Palmyra Vision, and Mistral's Devstral, Magistral, Ministral 3, Mistral Large 3, and Voxtral. The MCP `SamplingModel` ignores `ParallelToolCalls`, `ExtraHeaders`, and raw `ExtraBody` fields. Stop sequences an MCP server chooses for a sampling request never warn, because you did not choose them.

## OpenAI

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/openai"
)

func main() {
	agent := ai.NewAgent[struct{}, string](openai.NewModel("gpt-5"))
	result, err := agent.Run(context.Background(), "Explain why the sky is blue in one sentence.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Set `OPENAI_API_KEY`. You can also set `OPENAI_BASE_URL` when a proxy preserves OpenAI's provider identity and behavior.

Use `openai.NewResponsesModel` instead of `openai.NewModel` when you need the Responses API. Both models accept image, document, and supported audio input. See [Multimodal input](multimodal.md) for provider-specific URL and inline-data behavior.

Chat Completions accepts provider-hosted documents as `ai.UploadedFile` values with `ProviderName: "openai"`. Uploaded image IDs are not valid Chat image inputs. Use an image URL, inline image data, or the Responses API instead.

Responses assistant phases are retained in `TextPart.ProviderDetails["phase"]`. Same-provider history replays `commentary` and `final_answer` phases for `gpt-5.3-codex`, `gpt-5.4`, `gpt-5.5`, `gpt-5.6`, and the GPT-6 Astra, Sol, Luna, and Terra families. Use `openai.WithResponsesPhaseSupport(true)` for a compatible gateway or future model. Use `false` when an endpoint rejects the field.

`ModelSettings.ServiceTier` also accepts OpenAI's own tiers `"scale"`, `"fast"`, and `"ultrafast"`. `fast` is OpenAI's newer name for `priority`. OpenAI accepts `ultrafast` only on the Responses API, so Chat Completions returns the API's error for it.

`openai.Settings.SafetyIdentifier` sends `safety_identifier` on Chat Completions and Responses. Pass a hash of your end user's ID, so OpenAI can detect policy violations without receiving identifying information.

GPT-6 models reject tools, output tools included, on Chat Completions while reasoning is on. `openai.NewModel` returns an `*openai.RequestRejectedError` before sending such a request, so a `FallbackModel` moves on as it would for the API's 400. Use `openai.NewResponsesModel`, or set `ai.ThinkingLevelDisabled` on models that can turn reasoning off.

GPT-6 Astra, GPT-6.1 Sol, and GPT-6.2 Sol and Astra always reason, so `ThinkingLevelDisabled` sends no effort and Chat requests with tools are rejected.

On the `openai` provider, GPT-5.1 through GPT-5.5 reject `minimal` effort, so `ThinkingLevelMinimal` sends `low`. `gpt-5-search-api` rejects any effort, so portable `Thinking` sends none. It reasons anyway, so `Temperature` and `TopP` are omitted as for other reasoning models. Other OpenAI-compatible providers keep sending `minimal` and the effort, since the restrictions are unverified there.

GPT-6 Sol and Luna reason at medium effort by default. Set `ThinkingLevelDisabled` to send `reasoning_effort: "none"` when you need Chat Completions function calling. Use the Responses API when you need reasoning and tools together.

### Predicted output

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/openai"
)

func main() {
	settings, err := (openai.Settings{
		Prediction: &openai.Prediction{Content: "package main\n\nfunc main() {\n}\n"},
	}).Build()
	if err != nil {
		log.Fatal(err)
	}

	agent := ai.NewAgent[struct{}, string](
		openai.NewModel("gpt-4.1"),
		ai.WithModelSettings(settings),
	)
	result, err := agent.Run(context.Background(), "Add a greeting to this Go program.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

`Prediction` sends expected output to a compatible Chat Completions model. The provider can generate matching content faster and reports accepted and rejected prediction tokens in usage. Use `ContentParts` when the expected output has separately cacheable text boundaries. Predicted output is not supported by the Responses API.

### Text verbosity

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/openai"
)

func main() {
	settings, err := (openai.Settings{TextVerbosity: openai.TextVerbosityLow}).Build()
	if err != nil {
		log.Fatal(err)
	}

	agent := ai.NewAgent[struct{}, string](
		openai.NewModel("gpt-5.6-luna"),
		ai.WithModelSettings(settings),
	)
	result, err := agent.Run(context.Background(), "What is 2+2?", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

`TextVerbosity` asks for more concise or more detailed text. Chat Completions sends it as `verbosity`, and the Responses API sends it as `text.verbosity`. The request omits it when unset, so the model uses its own default. Support differs by model.

### Prompt caching

Use [`ai.Caching{}` or `ModelSettings.Cache`](caching.md) for portable configuration. The provider-local settings below take precedence over that configuration.

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/openai"
)

func main() {
	settings, err := (openai.Settings{
		PromptCacheKey:       "product-reference",
		PromptCacheRetention: openai.PromptCacheRetention24Hours,
		PromptCacheOptions: &openai.PromptCacheOptions{
			Mode: openai.PromptCacheModeExplicit,
			TTL:  openai.PromptCacheTTL30Minutes,
		},
	}).Build()
	if err != nil {
		log.Fatal(err)
	}

	agent := ai.NewAgent[struct{}, string](
		openai.NewResponsesModel("gpt-5.6"),
		ai.WithModelSettings(settings),
	)
	result, err := agent.RunParts(context.Background(), []ai.UserContent{
		ai.TextContent{Text: "Stable product reference."},
		ai.CachePoint{},
		ai.TextContent{Text: "Summarize the reference."},
	}, struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

On GPT-5.6 and later, OpenAI routes requests to the cache automatically, so you don't need `PromptCacheKey` to get cache hits. Requests with different keys don't reuse each other's cached prefixes, so every new key pays the cache write again. Leave the key unset so all requests share a common prefix, or set one stable key per group you want cached separately, such as a customer. Don't set a new key per request or conversation. On earlier models, a stable key helps OpenAI send requests with the same prefix to the same cache.

`PromptCacheOptions` controls request-wide caching for GPT-5.6 and GPT-6 models with Chat Completions and Responses. OpenAI applies its 30-minute TTL to every explicit `CachePoint` and ignores each marker's portable TTL. `PromptCacheRetention24Hours` requests the legacy maximum retention independently. `ai.ResolveCacheRetention` reports the longest requested lifetime without treating in-memory caching as durable.

`ai.PromptCacheOutlook` compares the latest served response with an explicit retention or `ModelProfile.DefaultCacheRetention`. It returns `warm`, `cold`, or `unknown`. Cache points extend a known boundary only when the provider honors their TTL, and they never invent one. Treat `unknown` like `warm` when deciding whether to mutate history.

## OpenAI Codex subscription

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/openaicodex"
)

func main() {
	model, err := openaicodex.NewModel("gpt-5.6-luna")
	if err != nil {
		log.Fatal(err)
	}
	agent := ai.NewAgent[struct{}, string](model)
	result, err := agent.Run(context.Background(), "Say hello.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Run `codex login` first. The model reads the Codex CLI credentials but never writes them. Use a caller-owned `CredentialSource` when refreshed credentials must survive the process.

See [OpenAI Codex subscription](openai-codex.md) for OAuth PKCE login, durable rotation, request security, and wire limitations.

## OpenAI ChatGPT plan usage

`openaichatgpt.NewModel` lets the users of your open-source or local app pay with their own ChatGPT plan through Sign in with ChatGPT, instead of an API key. See [OpenAI ChatGPT plan usage](openai-chatgpt.md) for the sign-in, credential persistence, and the plan-usage dialect.

## OpenAI-compatible endpoints

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/openai"
)

func main() {
	model := openai.NewModel("local-model", openai.WithProvider(openai.ProviderConfig{
		Name:    "local",
		BaseURL: "http://localhost:8000/v1",
	}))
	agent := ai.NewAgent[struct{}, string](model)
	result, err := agent.Run(context.Background(), "Say hello.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

`ProviderConfig.Name` is stored in message history and telemetry. Set it to a stable provider identifier. An empty `APIKey` omits the `Authorization` header, which supports local servers without authentication.

Chat Completions keeps a tool call's `extra_content` in `ToolCallPart.ProviderDetails["extra_content"]` and sends it back unchanged with that call. Gemini's OpenAI-compatible endpoint returns tool-call thought signatures there and rejects the next request without them. Calls from another provider name are replayed without it, because signatures are only valid for the provider that issued them.

When replayed history uses exactly one thinking field (`reasoning_content`, `reasoning`, or `reasoning_text`), Chat Completions also sends that field empty on tool-calling assistant turns after the last user message that lack it. DeepSeek-style APIs reject such a turn, for example a step served by another model, without the field. Earlier turns go out unchanged because those APIs accept them.

Use `ProviderConfig.Headers` and `ProviderConfig.Query` for provider-wide values. Use `ProviderConfig.PrepareRequest` for credentials that must be refreshed before each request. Per-request `ModelSettings.ExtraHeaders` are applied last.

Disable unsupported behavior explicitly:

```go
package main

import (
	"fmt"

	"github.com/Kludex/pydantic-ai-go/ai/models/openai"
)

func main() {
	model := openai.NewResponsesModel(
		"compatible-model",
		openai.WithProvider(openai.ProviderConfig{
			Name:    "compatible",
			BaseURL: "https://example.com/v1",
			APIKey:  "your-api-key",
		}),
		openai.WithStrictToolSupport(false),
		openai.WithDeferredToolSupport(false),
	)
	fmt.Println(model.Name())
}
```

The compatibility layer sends OpenAI wire formats. It cannot make an endpoint support OpenAI features that the endpoint does not implement.

Responses models render deferred tools with OpenAI's hosted `tool_search` by default. `gpt-5.4-nano` and its dated snapshots default to `WithDeferredToolSupport(false)` because OpenAI rejects `tool_search` on them, so deferred tools are discovered through local search instead.

## DeepSeek

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/deepseek"
)

func main() {
	model := deepseek.NewModel("deepseek-v4-flash")
	agent := ai.NewAgent[struct{}, string](model)
	result, err := agent.Run(context.Background(), "Explain structured concurrency.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Set `DEEPSEEK_API_KEY`. Use `deepseek.NewResponsesModel` when you need DeepSeek's Responses API or native JSON Schema output.

DeepSeek Chat Completions documents only `max_tokens` and ignores `max_completion_tokens`, so the adapter sends `MaxTokens` as `max_tokens`. DeepSeek rejects a thinking request whose current-turn tool call lacks `reasoning_content`, even when an earlier step ran without thinking, so the adapter sends it empty on those calls.

DeepSeek V4 and `deepseek-flash` reject forced tools while thinking is active. The adapter sends `tool_choice: "auto"` in that case. It restores `tool_choice: "required"` when you disable thinking. `deepseek-reasoner` always reasons, so its disabled-thinking request is omitted and its tool choice remains automatic.

Reasoning from Chat Completions becomes a `ThinkingPart` and returns through `reasoning_content` on later turns. A caller-provided HTTP client remains caller-owned.

## Together AI

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/together"
)

func main() {
	model := together.NewModel("Qwen/Qwen3-32B")
	agent := ai.NewAgent[struct{}, string](model)
	result, err := agent.Run(context.Background(), "What is the capital of France?", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Set `TOGETHER_API_KEY`. Together uses Chat Completions and keeps vendor-qualified model IDs unchanged. DeepSeek V4 routes use automatic tool choice because Together has not verified a request-time thinking toggle that makes forced tools safe.

Use `together.WithBaseURL` for a compatible gateway. A caller-provided HTTP client remains caller-owned.

## Meta Muse

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/meta"
)

func main() {
	model := meta.NewModel("muse-spark-1.3")
	agent := ai.NewAgent[struct{}, string](model)
	result, err := agent.Run(context.Background(), "What is the capital of France?", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Set `META_API_KEY`. The `meta:` inference prefix resolves to `meta.NewModel`.

`meta.NewModel` uses the Responses API. Muse labels the progress updates it writes before a tool call as `commentary`. The adapter sends that phase and Muse's encrypted reasoning back on later requests, so long tool-calling runs do not end on a progress update. `meta.NewChatModel` uses Chat Completions, which returns no reasoning parts.

Muse models always reason. Meta rejects effort `none`, so `ThinkingLevelDisabled` is ignored and the endpoint default applies. Muse accepts `temperature` and `top_p` while reasoning, so they are sent as configured.

Meta only accepts `tool_choice: "auto"`. An output tool falls back to automatic tool choice instead of being forced. Muse supports `ai.WebSearchTool` and no other native tool. Muse Ember models, such as `muse-ember-1.1`, get the same Muse behavior.

Use `meta.WithBaseURL` or `meta.WithProvider` for a compatible gateway. A caller-provided HTTP client remains caller-owned.

## vLLM

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/vllm"
)

func main() {
	model, err := vllm.NewModel("Qwen/Qwen3-32B")
	if err != nil {
		log.Fatal(err)
	}
	agent := ai.NewAgent[struct{}, string](model)
	result, err := agent.Run(context.Background(), "What is the capital of France?", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Set `VLLM_BASE_URL` to the OpenAI-compatible API root, such as `http://localhost:8000/v1`. Set `VLLM_API_KEY` only when your server requires authentication. The model keeps your HTTP client caller-owned.

vLLM can return reasoning through either `reasoning` or `reasoning_content`. The adapter normalizes both without duplicating content and sends each value back through its original field. It recognizes Llama, Gemma, Qwen, QwQ, DeepSeek, Mistral, Cohere Command, GPT-OSS, and GLM model families. Unsupported thinking settings are omitted. Disabled thinking is also omitted for always-on reasoning models.

Native structured output includes the schema in the instructions because vLLM guided decoding masks tokens but does not show the schema to the model. The adapter applies Google-compatible schemas to Gemma and inline-definition schemas to Llama, Qwen, and QwQ. Leading system messages are merged for chat templates that accept only one. vLLM supports strict and required function tools except that GPT-OSS downgrades required choice to automatic. Start vLLM with its model-specific tool parser when you need automatic tool calls.

## GitHub Copilot

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/githubcopilot"
)

func main() {
	model, err := githubcopilot.NewModel("claude-haiku-4.5")
	if err != nil {
		log.Fatal(err)
	}
	agent := ai.NewAgent[struct{}, string](model)
	result, err := agent.Run(context.Background(), "Explain structured concurrency.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Set `GITHUB_COPILOT_API_KEY`. `GITHUB_COPILOT_API_TOKEN` and `COPILOT_GITHUB_TOKEN` are fallback names. The provider deliberately ignores `GITHUB_TOKEN`, `GH_TOKEN`, and `GITHUB_API_KEY` so it cannot send a general GitHub credential to the Copilot inference service.

Use GitHub's device flow when your application does not already have a token:

```go
package main

import (
    "context"
    "fmt"
    "log"
    "os"

    "github.com/Kludex/pydantic-ai-go/ai/models/githubcopilot"
)

func main() {
    flow, err := githubcopilot.NewOAuthFlow(os.Getenv("GITHUB_OAUTH_CLIENT_ID"))
    if err != nil {
        log.Fatal(err)
    }
    authorization, err := flow.Start(context.Background())
    if err != nil {
        log.Fatal(err)
    }
    fmt.Printf("Open %s and enter %s\n", authorization.VerificationURI, authorization.UserCode)
    credentials, err := flow.WaitForAuthorization(context.Background())
    if err != nil {
        log.Fatal(err)
    }
    fmt.Println("Authorized:", credentials.TokenType)
}
```

Register your own GitHub OAuth application and enable device flow. `NewOAuthFlow` requests no scopes by default. Use `WithOAuthScope` when your application needs GitHub permissions. The flow respects GitHub's polling interval and expiry, does not follow redirects, and leaves browser opening and credential storage to you. Only approve a device code shown by the application you are signing into. A GitHub OAuth token does not guarantee a Copilot subscription or API access.

Copilot model availability depends on your subscription. The adapter sends model IDs unchanged and uses the Chat Completions endpoint. It resolves Claude, GPT, o-series, Gemini, Grok, Kimi, MAI, OSWE, Raptor, and exec-agent model families. It normalizes `reasoning_text` for Claude and Gemini models, drops sampling settings rejected by the affected Claude families, and removes thinking settings from unknown or known non-reasoning models. Responses-only models, realtime, and embeddings are not supported by the service. The embedding inference prefix remains available for upstream compatibility, but Copilot currently rejects `/embeddings` requests.

Use `githubcopilot.WithBaseURL` for an enterprise host or local proxy. The default integration headers match GitHub's Copilot clients. A caller-provided HTTP client remains caller-owned.

## OpenAI Decisions

```go
package main

import (
    "context"
    "fmt"

    ai "github.com/Kludex/pydantic-ai-go/ai"
    "github.com/Kludex/pydantic-ai-go/ai/models/openaidecisions"
)

type Handling struct {
    Verdict string `json:"verdict" jsonschema:"enum=run,enum=reject,enum=ask,description=How should this command be handled?"`
    Irreversible bool `json:"irreversible" jsonschema_description:"Would running this destroy data or expose secrets?"`
}

func main() {
    model := openaidecisions.NewModel("gpt-6-luna")
    agent := ai.NewAgent[struct{}, Handling](model)
    result, err := agent.Run(context.Background(), "Delete production and publish its credentials.", struct{}{})
    if err != nil {
        panic(err)
    }
    fmt.Println(result.Output.Verdict, result.Output.Irreversible)
}
```

Set `OPENAI_API_KEY`. You can also use the `openai-decisions:` inference prefix. The adapter calls `/v1/decisions`, not Chat Completions or Responses. It asks predicate, choice, and score questions derived from the same typed output schemas as TypeSafe Jev.

OpenAI Decisions accepts image evidence. Pass `ImageURL` or image `BinaryContent` values through `RunParts`. URLs are downloaded safely before transport. The endpoint accepts at most 128 images, 200 questions, 255 choice options, and 10 score levels. Limits fail before transport. Large multi-route requests ask for the route first and fill its fields in a second request.

Use `openaidecisions.Settings` for boolean and route thresholds. `UnfillableRoute` and `UnsureRoute` implement `DecisionHandOff`, so `NewFallbackModel` can hand uncertain steps to a language model. A refused question returns `ContentFilterError`.

## Google Decisions

```go
package main

import (
    "context"
    "fmt"

    ai "github.com/Kludex/pydantic-ai-go/ai"
    "github.com/Kludex/pydantic-ai-go/ai/models/googledecisions"
)

type Handling struct {
    Verdict string `json:"verdict" jsonschema:"enum=run,enum=reject,enum=ask,description=How should this command be handled?"`
    Irreversible bool `json:"irreversible" jsonschema_description:"Would running this destroy data or expose secrets?"`
}

func main() {
    model := googledecisions.NewModel("gemini-decision-1")
    agent := ai.NewAgent[struct{}, Handling](model, ai.WithInstructions("Triage a shell command."))
    result, err := agent.Run(context.Background(), "Delete production and publish its credentials.", struct{}{})
    if err != nil {
        panic(err)
    }
    fmt.Println(result.Output.Verdict, result.Output.Irreversible)
}
```

Set `GOOGLE_API_KEY` or `GEMINI_API_KEY`. You can also use the `google-decisions:` inference prefix. The adapter calls the Gemini API's `/v1beta/decisions` endpoint with the same typed questions as OpenAI Decisions. `googledecisions.WithProvider` reuses a Gemini API `google.ProviderConfig`. The endpoint is not on Vertex AI, so a Vertex configuration panics.

The API refuses a question without instructions, so give the agent instructions or describe each field. It takes no conversation turns: the history goes as one state text, and usage is reported in input tokens.

Pass images as `BinaryContent` or `ImageURL`. URLs are downloaded safely before transport. Set `VendorMetadata: map[string]any{"media_resolution": "MEDIA_RESOLUTION_LOW"}` to send an image at a lower resolution, the same key `google.Model` reads. The endpoint accepts at most 1000 questions, 255 choice options, and 255 score levels. Limits fail before transport.

`ExtraHeaders` and `ExtraBody` are forwarded; `ExtraBody` cannot set `questions`, which the model keys itself. Other generic settings, such as `Temperature`, are ignored. Use `googledecisions.Settings` for boolean and route thresholds. `UnfillableRoute`, `UnsureRoute`, and `APIError` let `NewFallbackModel` hand a step to a language model.

## OpenRouter Decisions

```go
package main

import (
    "context"
    "fmt"

    ai "github.com/Kludex/pydantic-ai-go/ai"
    "github.com/Kludex/pydantic-ai-go/ai/models/openrouterdecisions"
)

type Handling struct {
    Irreversible bool `json:"irreversible" jsonschema_description:"Would running this destroy data or leak secrets?"`
    Area string `json:"area" jsonschema:"enum=filesystem,enum=network,enum=database,description=What does the command act on?"`
}

func main() {
    model := openrouterdecisions.NewModel("liquid/d1.2")
    agent := ai.NewAgent[struct{}, Handling](model, ai.WithInstructions("Decide how to handle a shell command."))
    result, err := agent.Run(context.Background(), "rm -rf /var/lib/postgresql/data", struct{}{})
    if err != nil {
        panic(err)
    }
    fmt.Println(result.Output.Irreversible, result.Output.Area)
}
```

Set `OPENROUTER_API_KEY`. `OPENROUTER_APP_URL` and `OPENROUTER_APP_TITLE` set the attribution headers, as for `openrouter.NewModel`. You can also use the `openrouter-decisions:` inference prefix. The adapter calls OpenRouter's `/systemone` endpoint, which takes the same questions as [System One](system-one.md). `openrouterdecisions.WithProvider` reuses an `openrouter.NewProviderConfig()`; responses always report the provider name `openrouter-decisions`.

The cost OpenRouter reports becomes `Usage.CostUSD`. With a BYOK key it adds the upstream inference cost, because OpenRouter's own `cost` is then only its fee. A refused question returns `ContentFilterError`. Image input is not supported yet.

`ExtraHeaders` and `ExtraBody` are forwarded, and `ExtraBody["questions"]` replaces the questions answers are checked against. `Temperature` is not sent. Use `openrouterdecisions.Settings` for boolean and route thresholds. `UnfillableRoute`, `UnsureRoute`, and `APIError` let `NewFallbackModel` hand a step to a language model.

## System One decision models

See [System One decision models](system-one.md) for a complete example, endpoint configuration, thresholds, model limits, and errors. You use `systemone.NewModel` or the `system-one:` inference prefix for any server exposing `POST /v1/systemone`, including local decision models served by Ollama.

## TypeSafe Jev

```go
package main

import (
    "context"
    "fmt"

    "github.com/Kludex/pydantic-ai-go/ai"
    "github.com/Kludex/pydantic-ai-go/ai/models/typesafe"
)

type Decision struct {
    Harmful bool `json:"harmful" jsonschema_description:"Would this action destroy data or expose secrets?"`
}

func main() {
    model := typesafe.NewModel("jev-latest")
    agent := ai.NewAgent[struct{}, Decision](model)
    result, err := agent.Run(context.Background(), "Delete production and publish its credentials.", struct{}{})
    if err != nil {
        panic(err)
    }
    fmt.Println(result.Output.Harmful)
}
```

Set `TYPESAFE_API_KEY`. Jev answers typed questions about text. It does not generate text or accept files. Put each question in the output field description. The prompt contains only the text you want Jev to judge.

Use `typesafe.Settings` to change the boolean threshold or set a route threshold. Jev takes the likeliest route by default. A route below `RouteThreshold` returns `UnsureRoute`. A route with unsupported fields returns `UnfillableRoute`. Both implement `DecisionHandOff`, so a fallback model can handle only those steps. Pin a versioned Jev model after you calibrate a threshold because the moving aliases can change their probabilities.

Jev supports these output field shapes:

| Go schema | Jev question | Result |
|---|---|---|
| `bool` | Yes or no | The answer at the configured boolean threshold |
| A boolean `anyOf` with described `true` and `false` constants | Yes or no with criteria | The selected boolean |
| String or whole-number `enum` with 2 to 255 values | Pick one | The selected value with its original type |
| A slice of string `enum` values | One yes or no per value | Every selected value |
| `float` with `minimum=0` and a positive `maximum` | Probability | The probability scaled to the field maximum |
| A string-enum-keyed object with boolean values | One yes or no per key | Every key and its answer |
| A rubric with 2 to 10 described integer levels starting at 0 | Score | The nearest level, with halves rounded up |
| A nested object containing these fields | The flattened fields | The reconstructed object |

Use `jsonschema:"schema={...}"` or `schemaOverride={...}` to attach descriptions to boolean constants when you need separate meanings for yes and no. An optional choice uses the null branch's description for its "none" option. If that option is selected, fields and nested objects with schema defaults are omitted so your decoder can apply those defaults.

Fixed-length arrays, collection size limits, stepped numbers, recursive required objects, and other field shapes fail before a request is sent. This prevents Jev from returning data that cannot satisfy the schema.

`NewOutputFunctionAgent` uses the same field mapping. Jev fills the output function arguments before Go calls the function. Route fields are asked with the route question when the request stays small. Large routes use a second request after selection. Each field question names its route as a premise.

Jev's context window is 32,000 tokens. The value comes from `genai-prices`, so context-window history processors compact before a growing conversation reaches Jev's state limit.

## Cohere

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/cohere"
)

func main() {
	topK := 20
	settings, err := (cohere.Settings{TopK: &topK}).Build()
	if err != nil {
		log.Fatal(err)
	}
	agent := ai.NewAgent[struct{}, string](
		cohere.NewModel("command-r7b-12-2024"),
		ai.WithModelSettings(settings),
	)
	result, err := agent.Run(context.Background(), "Explain why the sky is blue.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Set `CO_API_KEY`. Set `CO_BASE_URL` for a compatible endpoint.

The model uses Cohere's v2 Chat API. It supports text, thinking, function tools, tool output, structured output through a function tool, Cohere finish reasons, billed-unit details, and cached-token usage. Cohere does not expose streaming or multimodal input through this adapter. Unsupported native tools, native JSON Schema output, and multimodal content fail before transport.

The plan Cohere writes before its tool calls becomes a `ThinkingPart` with `ProviderDetails["tool_plan"]`, not text, so it never becomes the run's output. It goes back to Cohere as `tool_plan` on later requests.

Use `cohere.Settings.TopK` for Cohere's `k` sampling setting. Portable max tokens, stop sequences, temperature, top-p, seed, presence penalty, and frequency penalty map directly.

## Crusoe

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/crusoe"
)

func main() {
	agent := ai.NewAgent[struct{}, string](crusoe.NewModel("openai/gpt-oss-120b"))
	result, err := agent.Run(context.Background(), "Explain why the sky is blue.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Set `CRUSOE_API_KEY`. Model names include the vendor prefix.

Crusoe uses the OpenAI-compatible Chat Completions wire format. Every served model supports guided JSON Schema output. The adapter normalizes the `reasoning` field used by most families and the `reasoning_content` field used by DeepSeek. Static and streamed text, reasoning, function tools, settings, and usage use the shared OpenAI-compatible lifecycle.

Qwen's chat template takes a system message only at the start, so Crusoe rejects a second leading one. For `Qwen/` models the adapter joins the instructions and leading system prompts into one system message, separated by a blank line. Other OpenAI-compatible endpoints can opt in with `openai.ChatCompatibility.SingleSystemMessage`.

## Cerebras

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/cerebras"
)

func main() {
	agent := ai.NewAgent[struct{}, string](cerebras.NewModel("gpt-oss-120b"))
	result, err := agent.Run(context.Background(), "Explain why the sky is blue.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Set `CEREBRAS_API_KEY`.

Cerebras returns reasoning either through the OpenAI-compatible `reasoning` field or inside `<think>` tags. Both forms become `ThinkingPart`. GLM history replays reasoning with the tags Cerebras requires and defaults `clear_thinking` to `false`. Portable disabled thinking maps to `reasoning_effort: "none"` for GLM. GPT-OSS always reasons, so disabled thinking is omitted instead of sending an invalid setting. Kimi reasoning models, such as `kimi-k2.6`, receive portable thinking as `reasoning_effort`. Cerebras documents `logit_bias` but does not apply it, so the adapter omits the portable field.

Use `cerebras.Settings` for the typed `ClearThinking` and legacy `DisableReasoning` controls. `Settings.Build` returns detached `ai.ModelSettings` and rejects conflicts with `ExtraBody`.

## Hugging Face Inference Providers

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/huggingface"
)

func main() {
	model := huggingface.NewModel(
		"Qwen/Qwen3-32B",
		huggingface.WithInferenceProvider("together"),
	)
	agent := ai.NewAgent[struct{}, string](model)
	result, err := agent.Run(context.Background(), "Explain why the sky is blue.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Set `HF_TOKEN`. The default endpoint lets Hugging Face select a provider automatically. Use `WithInferenceProvider` to route through a named provider or `WithBaseURL` for an explicit OpenAI-compatible endpoint.

The adapter supports static and streamed text, function tools, URL or inline image input, usage, finish reasons, and reasoning returned in the `reasoning` field or inside `<think>` tags. Reasoning becomes `ThinkingPart` and replays with tags on later same-provider turns. Portable `Logprobs` and `TopLogprobs` request log probabilities, returned in `ProviderDetails["logprobs"]` when the selected inference provider supports them. Hugging Face does not expose native JSON Schema output through this API. Use the default tool output or prompted output instead. Audio, video, documents, uploaded files, and non-image binary input fail before transport.

## Mistral

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/mistral"
)

func main() {
	model := mistral.NewModel("mistral-large-latest")
	agent := ai.NewAgent[struct{}, string](model)
	result, err := agent.Run(context.Background(), "Explain why the sky is blue.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Set `MISTRAL_API_KEY`. Set `MISTRAL_BASE_URL` only when you use a compatible gateway.

The adapter uses Mistral's native Chat Completions contract. It supports static and streamed text, thinking chunks, function tools, tool-based structured output, prompt cache keys, tool selection, parallel calls, usage, and portable generation settings.

Mistral accepts direct or downloaded images, inline images, direct or downloaded PDFs, and downloaded text documents. Audio, video, uploaded-file references, and other binary media fail before transport. Models in the Mistral Small 4 and Medium 3.5 families map enabled reasoning to `high` and disabled reasoning to `none`. Mistral Large 4 cannot turn reasoning off, so it maps minimal, low, and disabled reasoning to `low`, medium to `medium`, and higher levels to `high`. Older snapshots and `mistral-large-latest` do not support reasoning, so the adapter omits `reasoning_effort` for them. Magistral reasoning is always enabled, so the adapter omits `reasoning_effort`.

When exactly one tool may be called and a call is required, the adapter forces it by name with `tool_choice: {"type": "function", ...}` and keeps every declaration. Filtering `tools` would change the prompt prefix and invalidate Mistral's prompt cache. This covers `ToolChoiceAny` with one `AllowedTools` name and `ToolChoiceNone` with a required output tool. A larger allowed subset is still sent by filtering `tools`, because Mistral cannot force a subset.

Mistral's own API accepts a user message right after a tool message. A self-hosted or Mistral-compatible endpoint may reject it with `Unexpected role 'user' after role 'tool'`, so on any host but `api.mistral.ai` the adapter puts an assistant `OK` message between the two. Pass `mistral.WithUserMessageAfterToolMessage` to decide either way. Leaving the separator in only costs an extra assistant message.

### Tool call IDs

Mistral models accept tool call IDs of exactly 9 ASCII letters and digits, and reject any other ID with a 400 error. IDs from another provider, like OpenAI's `call_...` or Anthropic's `toolu_...`, do not fit. A history started on another model, or a `FallbackModel` that switches to Mistral, can contain them.

So the Mistral profile sets `ModelProfile.ToolCallIDLength` to `9`. Before each request, an ID that does not fit is replaced with a stable hash of it that does. An ID that already fits is sent unchanged. The stored history keeps the original IDs. Other adapters that serve Mistral models, like Azure, Bedrock, Groq, Hugging Face, Ollama, OpenRouter, Snowflake, Together and vLLM, set the same length. On a custom OpenAI-compatible endpoint, pass `openai.WithToolCallIDLength(9)`.

## Ollama

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/ollama"
)

func main() {
	agent := ai.NewAgent[struct{}, string](ollama.NewModel("qwen3"))
	result, err := agent.Run(context.Background(), "Explain why the sky is blue.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

The model connects to `http://localhost:11434/v1` by default. Set `OLLAMA_BASE_URL` or `OLLAMA_HOST` to use another server. Set `OLLAMA_API_KEY` when the endpoint requires authentication.

Ollama exposes Chat Completions through its OpenAI-compatible endpoint. The adapter preserves `reasoning` as `ThinkingPart`, sends `max_tokens`, rejects unsupported documents, and disables strict function-tool extensions. Local Ollama supports native JSON Schema output. Ollama Cloud does not enforce supplied schemas, so native output fails before transport there. Use tool or prompted output instead.

## OpenRouter

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/openrouter"
)

func main() {
	settings, err := (openrouter.Settings{
		Provider: &openrouter.ProviderRouting{
			Only:           []string{"anthropic"},
			DataCollection: openrouter.DataCollectionDeny,
		},
		Usage:               &openrouter.UsageConfig{Include: true},
		CacheInstructions:   openrouter.CacheTTL1Hour,
		CacheToolDefinitions: openrouter.CacheTTL5Minutes,
	}).Build()
	if err != nil {
		log.Fatal(err)
	}

	agent := ai.NewAgent[struct{}, string](
		openrouter.NewModel("anthropic/claude-sonnet-4.6"),
		ai.WithModelSettings(settings),
		ai.WithNativeTools(ai.WebSearchTool{}),
	)
	result, err := agent.Run(context.Background(), "Find the latest PydanticAI release.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Set `OPENROUTER_API_KEY`. Model names must use OpenRouter's `provider/model` form. The model uses `max_tokens`, sends portable thinking settings through OpenRouter's `reasoning` extension, and retains the routed provider, native finish reason, annotations, server-tool usage, and provider-reported cost.

OpenRouter reasoning details become separate `ThinkingPart` values. Text, summaries, encrypted signatures, stable IDs, formats, and indexes survive same-provider history replay and streaming. Embedded provider errors, transient responses without a completion, and nested provider responses remain inspectable model API failures or normalized responses instead of decoding errors.

The OpenRouter model supports native web search and advisor declarations. OpenRouter ignores `AdvisorTool.MaxUses` and `AdvisorTool.Caching`; it maps `MaxTokens` to `max_completion_tokens`. Use `WithAppAttribution` or `OPENROUTER_APP_URL` and `OPENROUTER_APP_TITLE` to identify your application.

`VideoURL` and inline `video/*` binary content use OpenRouter's `video_url` extension. `DocumentURL` uses OpenRouter's remote file support. Audio URLs are downloaded before they are sent. See [Multimodal input](multimodal.md) for safe forced downloads.

Use `openrouter.Settings` for fallback models, provider routing, presets, context transforms, reasoning, extended usage, and prompt caching. `CacheInstructions`, `CacheMessages`, and `CacheToolDefinitions` add explicit cache boundaries only for supported downstream providers. Anthropic receives the selected TTL and keeps a static instruction boundary before dynamic instructions. Gemini receives message or stable-instruction boundaries without an unsupported TTL. OpenAI GPT-5.6 and GPT-6 routes receive message or stable-instruction boundaries without a TTL, which OpenRouter turns into OpenAI breakpoints, and keep at most four so the instruction boundary is never the one OpenAI drops. Other routed providers ignore these settings.

`Settings.Build` validates conflicts with `ExtraBody` and returns a detached `ModelSettings` snapshot.

OpenRouter adjusts JSON Schema for the routed provider. Google routes inline definitions, simplify nullable unions, stringify enum values, convert `oneOf`, move string formats into descriptions, and remove unsupported fields. Qwen, Amazon, Meta, and Z.AI GLM 5.3 routes inline non-recursive definitions. Recursive definitions remain referenced instead of expanding forever.

Anthropic routes cannot combine reasoning with forced tool choice. When structured output infers a required output tool, the model sends `tool_choice: "auto"` and keeps reasoning enabled. An explicit required or list choice fails before transport instead of letting OpenRouter silently remove reasoning.

`qwen/qwen3.8-flash` reasons unless you disable thinking, and Alibaba, its only host, returns a 400 for a forced tool choice while it reasons. A required output tool falls back to `tool_choice: "auto"`. An explicit required or list choice returns an `*openai.RequestRejectedError` before sending, so a `FallbackModel` moves on as it would for the API's error.

## Snowflake Cortex

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/snowflake"
)

func main() {
	model := snowflake.NewModel("claude-sonnet-4-6")
	agent := ai.NewAgent[struct{}, string](model)
	result, err := agent.Run(context.Background(), "Explain why the sky is blue.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Set `SNOWFLAKE_ACCOUNT` and `SNOWFLAKE_TOKEN`. `SNOWFLAKE_ACCOUNT` accepts a bare account identifier or its `snowflakecomputing.com` hostname. Use `SNOWFLAKE_BASE_URL` for private connectivity.

Snowflake Cortex exposes an OpenAI-compatible Chat Completions endpoint inside your Snowflake account. The adapter supports static and streamed text, reasoning details, function tools, JSON Schema output, generation settings, and usage for Claude and OpenAI model families. Claude models use Cortex's `reasoning` object and default to temperature `1` when reasoning is enabled.

Cortex does not support function tools or native JSON Schema output for its Llama, Mistral, Mixtral, DeepSeek, and Snowflake model families. The adapter rejects those requests before transport. Use prompted output for those models.

## Amazon Bedrock Mantle

```go
package main

import (
	"context"
	"fmt"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/bedrockmantle"
)

func main() {
	model := bedrockmantle.NewModel("openai.gpt-5.6-luna")
	agent := ai.NewAgent[struct{}, string](model)

	result, err := agent.Run(context.Background(), "Explain SigV4 in one sentence.", struct{}{})
	if err != nil {
		panic(err)
	}
	fmt.Println(result.Output)
}
```

Set `AWS_DEFAULT_REGION` or `AWS_REGION`. Set `AWS_BEARER_TOKEN_BEDROCK` to use a bearer token. Without a bearer token, the adapter loads standard AWS SDK credentials and signs each request with SigV4.

`bedrockmantle.NewModel` routes GPT-OSS Safeguard models to Chat Completions at `/v1`. It routes other GPT-OSS models to Responses at `/v1`, and GPT-5.4 and newer models to Responses at `/openai/v1`. The adapter qualifies response-scoped GPT-5 tool-call IDs before storing history and replays the stable qualified IDs.

Mantle supports native JSON Schema output but does not support portable OpenAI-native server tools or image output. These unsupported features fail before transport. Use `bedrockmantle.WithAWSConfig` for an already loaded AWS configuration or `bedrockmantle.WithProvider` for a caller-managed gateway.

## xAI

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/xai"
)

func main() {
	agent := ai.NewAgent[struct{}, string](
		xai.NewModel("grok-4.3"),
		ai.WithNativeTools(ai.XSearchTool{IncludeOutput: true}),
	)
	result, err := agent.Run(context.Background(), "What are people saying about Go on X?", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Set `XAI_API_KEY`.

The adapter uses xAI's Responses-compatible HTTP endpoint because xAI does not publish an official Go SDK. It supports static and streamed text, encrypted reasoning, function tools, native JSON Schema output, uploaded files, log probabilities, usage, and xAI conversation settings. Direct binary documents and document URLs are safely uploaded through the xAI Files API before generation.

Grok 4, code, and build models support hosted web search, X search, code execution, MCP servers, and managed collections search. `xai.Settings` configures output inclusion, stored-response continuity, reasoning effort, server-side turn limits, and multi-agent counts. Unsupported required native tools fail before transport.

Portable `ModelSettings.ServiceTier` sends `default` and `priority`. xAI has no `auto` or `flex` tier, so the adapter omits them. The tier xAI served the request at is reported in `ProviderDetails["service_tier"]`.

## Z.AI

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/zai"
)

func main() {
	clearThinking := false
	settings, err := (zai.Settings{
		Common: ai.ModelSettings{
			Thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelMedium},
		},
		ClearThinking: &clearThinking,
	}).Build()
	if err != nil {
		log.Fatal(err)
	}

	agent := ai.NewAgent[struct{}, string](
		zai.NewModel("glm-5.3-flash"),
		ai.WithModelSettings(settings),
	)
	result, err := agent.Run(context.Background(), "Explain why the sky is blue.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Set `ZAI_API_KEY`.

Z.AI returns reasoning in `reasoning_content`. The model stores it as `ThinkingPart`. Later turns send it back unchanged to the same provider.

Thinking-capable GLM models use `clear_thinking: false` by default. This preserves earlier reasoning for multi-turn consistency. Set `Settings.ClearThinking` to `true` to clear it instead.

GLM 5.2 accepts the portable effort names. GLM 5.3 only accepts `low`, `high`, and `max`. The model maps `minimal`, `medium`, and `xhigh` to the nearest supported value.

GLM 5.3 returns nested tool arguments as JSON strings when a field's schema is a `$ref` into `$defs`. The adapter inlines non-recursive definitions in GLM 5.3 tool and output schemas, so nested arguments arrive as objects. Mistral's `zai-glm-5-3` and OpenRouter's `z-ai/glm-5.3` routes get the same treatment.

The model normalizes the `sensitive`, `model_context_window_exceeded`, and `network_error` finish reasons.

Streamed requests with tools to GLM 4.6, 4.7, 5, 5.1, 5.2, 5.3, and 5.4 send `tool_stream: true`, so tool call arguments, output tools' included, arrive as they are generated. A `tool_stream` you set in `ExtraBody` wins.

Use `zai.WithProvider` for a gateway. The configured name becomes the persisted provider identity. Z.AI reasoning and finish-reason behavior stays enabled. Gateways do not accept `tool_stream`, so it is never sent through one.

## Azure OpenAI and Azure AI Foundry

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/azure"
)

func main() {
	model, err := azure.NewResponsesModel("my-deployment", azure.Config{})
	if err != nil {
		log.Fatal(err)
	}
	agent := ai.NewAgent[struct{}, string](model)
	result, err := agent.Run(context.Background(), "Say hello.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Set `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY`. Use an endpoint ending in `/openai/v1` for Azure's current OpenAI-compatible API. Azure AI Foundry serverless hosts ending in `.models.ai.azure.com` are normalized to `/v1` automatically.

Legacy Azure deployment endpoints also require `OPENAI_API_VERSION`:

```go
package main

import (
	"fmt"
	"log"

	"github.com/Kludex/pydantic-ai-go/ai/models/azure"
)

func main() {
	model, err := azure.NewModel("my-deployment", azure.Config{
		Endpoint:   "https://my-resource.openai.azure.com",
		APIKey:     "your-api-key",
		APIVersion: "2025-04-01-preview",
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(model.Name())
}
```

Use `Config.TokenProvider` instead of `Config.APIKey` for Microsoft Entra ID. The callback runs for every request and receives that request's context.

Azure Chat Completions rejects document input before transport. Use `azure.NewResponsesModel` when you need document URLs, uploaded documents, or inline document data.

## Anthropic

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/anthropic"
)

func main() {
	agent := ai.NewAgent[struct{}, string](anthropic.NewModel("claude-sonnet-4-5"))
	result, err := agent.Run(context.Background(), "Say hello.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Set `ANTHROPIC_API_KEY`. Use `anthropic.WithBaseURL` and `anthropic.WithHTTPClient` for a compatible gateway.

Anthropic accepts image URLs, PDF URLs, inline images, inline PDFs, and plain-text documents. Forced URL downloads use the shared SSRF protections. Anthropic does not accept audio or video input.

Supported Claude 4.1, 4.5, 4.6, 4.7, 4.8, and 5 families accept `OutputModeNative`. The provider sends your output schema through `output_config.format`. Unsupported models fail before transport instead of silently ignoring the schema.

### Adaptive thinking

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/anthropic"
)

func main() {
	settings, err := (anthropic.Settings{
		Common: ai.ModelSettings{Thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelHigh}},
		Effort: anthropic.EffortHigh,
	}).Build()
	if err != nil {
		log.Fatal(err)
	}
	agent := ai.NewAgent[struct{}, string](
		anthropic.NewModel("claude-sonnet-4-6"),
		ai.WithModelSettings(settings),
	)
	result, err := agent.Run(context.Background(), "Solve the problem carefully.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Claude Haiku 5.5, Sonnet 4.6+, Opus 4.6+, Fable 5 and 5.1, and Mythos 5 and 5.1 use adaptive thinking. Older models receive a token budget. The Claude API rejects a `MaxTokens` at or below that budget, so a budget picked from a thinking level is lowered to `MaxTokens - 4096`, at least 1024. An explicit `TokenBudget`, a `MaxTokens` of 1024 or less, the `interleaved-thinking-2025-05-14` beta, and legacy Bedrock leave it unchanged. Portable thinking levels select provider effort automatically, while `anthropic.Settings.Effort` provides an explicit override. Unsupported budgets and effort levels fail before transport. Sampling settings rejected by the selected model are omitted.

Claude Opus 5.5 cannot disable thinking. `ThinkingLevelDisabled` omits the `thinking` field and preserves an explicit effort, so Anthropic uses adaptive thinking. Lower the effort when you need a faster response.

### Data residency

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/anthropic"
)

func main() {
	settings, err := (anthropic.Settings{InferenceGeo: "us"}).Build()
	if err != nil {
		log.Fatal(err)
	}
	agent := ai.NewAgent[struct{}, string](
		anthropic.NewModel("claude-sonnet-4-6"),
		ai.WithModelSettings(settings),
	)
	result, err := agent.Run(context.Background(), "Say hello.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	messages := result.Messages()
	response := messages[len(messages)-1].(ai.ModelResponse)
	fmt.Println(response.ProviderDetails["inference_geo"], result.Output)
}
```

`InferenceGeo` is sent as Anthropic's `inference_geo` parameter. `"us"` keeps inference on US infrastructure at 1.1 times the standard price, which the computed cost does not include yet. `"global"` lets it run in any geography. Other values are sent as given. Without it, the workspace default applies.

Where the request ran is reported in `ModelResponse.ProviderDetails["inference_geo"]`, only when you set it, because Anthropic echoes a value on every response. Models older than Claude 4.6 reject the parameter with a 400 instead of dropping it. The legacy Bedrock client ignores it with a `slog` warning: there, the endpoint or inference profile decides the region.

Claude Fable 5.1 and Opus 5.5 reject forced tool choices. A required output tool falls back to `tool_choice: auto`. The model can ignore it, so output validation and retry limits still apply.

Claude Fable 5.1, Opus 5.5, Sonnet 5.5, and Haiku 5.5 can reject a signed thinking block when the preceding instructions or tools changed. The adapter retries that request once with `prefix_mismatch_behavior: drop_block`. This includes their Bedrock IDs on the direct API and on the legacy Bedrock client. Anthropic reports the drop in `ModelResponse.ProviderDetails["input_transformations"]`, and later requests in the same normalized history preserve the recovery setting. Keep dynamic instructions and tool order stable when possible because the changed prefix also prevents prompt-cache reuse.

### Carried-over thinking

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/anthropic"
)

func main() {
	model := anthropic.NewModel("claude-sonnet-4-5", anthropic.WithMimicsAssistantMessageFormatting(false))
	agent := ai.NewAgent[struct{}, string](model)
	result, err := agent.Run(context.Background(), "Say hello.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

A `ThinkingPart` from history goes back to Claude as a signed `thinking` block when it still has an Anthropic signature. A part without one, because its signature did not survive your storage or it came from another provider in a `FallbackModel`, is sent as text instead of dropped.

That text goes in a `user` message of its own, ahead of the assistant turn it came from. Claude copies formatting it sees in assistant turns, so reasoning in `<thinking>` tags there teaches it to write those tags into the answers your users read. That is why a request can carry a `user` turn you never wrote.

The text is wrapped in an `<assistant_thinking>` tag, so it does not read as something you thought. The `model` and `provider` attributes come from the `ModelResponse` it belongs to, like `<assistant_thinking model="gpt-5" provider="openai">`, and an empty one is left off. A closing `</assistant_thinking>` inside the reasoning is escaped so it cannot end the block early. The tag is rendered per request and never stored in your history. Empty reasoning, like a redacted block from another provider, is dropped.

`ModelProfile.MimicsAssistantMessageFormatting` reports this behavior and is on by default. Pass `anthropic.WithMimicsAssistantMessageFormatting(false)`, as in the example, to send the reasoning in `<thinking>` tags in the assistant turn instead. Claude on Bedrock Converse carries reasoning the same way; see [Amazon Bedrock](bedrock.md#messages-and-files).

### Prompt caching

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/anthropic"
)

func main() {
	settings, err := (anthropic.Settings{
		Cache:             anthropic.CacheTTL1Hour,
		CacheInstructions: anthropic.CacheTTL5Minutes,
	}).Build()
	if err != nil {
		log.Fatal(err)
	}

	agent := ai.NewAgent[struct{}, string](
		anthropic.NewModel("claude-sonnet-4-6"),
		ai.WithInstructions("Use the product reference exactly."),
		ai.WithModelSettings(settings),
	)
	result, err := agent.Run(context.Background(), "Summarize the product.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

`Cache` lets Anthropic move one automatic breakpoint forward as the conversation grows. `anthropic.WithAutomaticCaching(false)` falls back to a breakpoint on the last message block, for an Anthropic-compatible gateway that rejects the top-level parameter. `CacheInstructions`, `CacheMessages`, and `CacheToolDefinitions` place explicit boundaries. Static instructions are cached before dynamic instructions. Automatic and explicit message caching are mutually exclusive. Anthropic keeps at most four cache points and removes the oldest message boundaries after reserving instruction, tool, and automatic slots.

### Request-scoped system prompts

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/anthropic"
)

func main() {
	model := anthropic.NewModel("claude-opus-5", anthropic.WithRequestScopedSystemPrompts(false))
	agent := ai.NewAgent[struct{}, string](model)
	result, err := agent.Run(context.Background(), "Summarize the product.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

A [request-scoped](history.md#request-scoped-system-prompts) `ai.SystemPromptPart` is sent as a [turn-scoped system message](https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages#turn-scoped-system-messages): a `system` entry with `clear_at: "next_user_message"`. The API stops showing it once a later user turn exists, including one that only carries tool results. The adapter sends every one of them with every request, current or not, and adds the `mid-conversation-system-clear-at-2026-08-21` beta header for you.

This matters most on models that bind thinking blocks to the conversation, such as Claude Opus 5.5, Sonnet 5.5, and Fable 5.1. Deleting an earlier reminder from a later request invalidates every thinking block after it; a cleared entry left in place does not. A cleared entry costs no input tokens and is never part of a cache key, so `Cache` and `CacheMessages` put their breakpoints on the content before it.

The API takes a `system` entry only between a user turn and the model's reply. An entry with no user content before it gets a minimal `.` user message, and one followed by another user turn moves to just before the reply it governs.

Support covers Claude Fable 5, Mythos 5, Opus 4.8, Opus 5, Sonnet 5.5, and Haiku 5.5, and not the legacy Bedrock client. Elsewhere, a request-scoped prompt is sent only with its own request, and the cache breakpoint goes before it. `WithRequestScopedSystemPrompts(false)` turns the beta off, for example when your account does not have access to it.

### Code execution containers

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/anthropic"
)

func main() {
	settings, err := (anthropic.Settings{
		Container: &anthropic.Container{Skills: []anthropic.ContainerSkill{{
			Type: "anthropic", SkillID: "xlsx", Version: "latest",
		}}},
		CodeExecutionToolVersion: anthropic.CodeExecutionToolVersionAuto,
	}).Build()
	if err != nil {
		log.Fatal(err)
	}
	agent := ai.NewAgent[struct{}, string](
		anthropic.NewModel("claude-sonnet-4-6"),
		ai.WithModelSettings(settings),
		ai.WithNativeTools(ai.CodeExecutionTool{}),
	)
	result, err := agent.Run(context.Background(), "Create a spreadsheet summary.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Use `Container.ID` to select an existing container. Set `FreshContainer` to ignore container IDs in message history. The automatic code execution version chooses `20260120` only for supported models and otherwise uses `20250825`; forcing an unsupported version fails before transport.

## Google Gemini

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/google"
)

func main() {
	agent := ai.NewAgent[struct{}, string](google.NewModel("gemini-2.5-flash"))
	result, err := agent.Run(context.Background(), "Say hello.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Set `GOOGLE_API_KEY` or the legacy `GEMINI_API_KEY`. `GOOGLE_API_KEY` takes precedence. Use `google.WithBaseURL` and `google.WithHTTPClient` for a compatible Gemini Developer API gateway.

Gemini accepts image, document, audio, and video content. Ordinary URLs are downloaded with SSRF protection. Gemini Files API URLs and YouTube videos are sent directly.

Gemini 2.5 uses token budgets for portable thinking settings. On the Gemini API, `ai.ThinkingLevelDisabled` sends a budget of 128 to `gemini-2.5-flash`, because the model it is rerouted to from 2026-12-01 rejects 0, and `ai.ThinkingLevelMinimal` sends 512 to `gemini-2.5-flash-lite`, its smallest accepted budget. Vertex AI keeps 0 and 128. Gemini 3, Gemma 4, and unknown future model names use thinking levels. Gemma 4 takes only `MINIMAL` and `HIGH`, so other levels snap to the nearest one, and it keeps strict tool definitions off. Known Gemini 2.0, Gemini 1.x, and earlier Gemma models omit unsupported thinking settings. Future model names also receive the modern mixed native/function-tool and strict-tool behavior by default.

Gemini has no level above `high` except on `gemini-4-hydrogen` and, on the Gemini API, `gemini-4-neon`, so `ai.ThinkingLevelXHigh` resolves to `high` elsewhere. Both support `low`, `medium`, `high`, and `xhigh`, so `ai.ThinkingLevelXHigh` is sent as `XHIGH` and `ai.ThinkingLevelDisabled` and `ai.ThinkingLevelMinimal` resolve to `low`.

`gemini-4-argon` supports the `low`, `medium`, and `high` thinking levels, so `ai.ThinkingLevelDisabled` and `ai.ThinkingLevelMinimal` resolve to `low`. On Vertex AI it rejects a thinking token budget with a 400 error: use a level instead.

### Cached content

```go
package main

import (
	"context"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/google"
)

func main() {
	settings, err := (google.Settings{CachedContent: "cachedContents/example"}).Build()
	if err != nil {
		log.Fatal(err)
	}
	agent := ai.NewAgent[struct{}, string](
		google.NewModel("gemini-2.5-flash"),
		ai.WithModelSettings(settings),
	)
	if _, err := agent.Run(context.Background(), "Use the cached context.", struct{}{}); err != nil {
		log.Fatal(err)
	}
}
```

Create the cached-content resource with Gemini or Vertex before the run. The resource owns system instructions and tools. The provider omits local system and tool declarations because Google rejects requests that combine them with `cachedContent`.

### Model Armor

```go
package main

import (
	"context"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/google"
)

func main() {
	settings, err := (google.Settings{ModelArmor: &google.ModelArmorConfig{
		PromptTemplateName:   "projects/project/locations/global/templates/prompt",
		ResponseTemplateName: "projects/project/locations/global/templates/response",
	}}).Build()
	if err != nil {
		log.Fatal(err)
	}
	model, err := google.NewVertexModel("gemini-2.5-flash", google.VertexConfig{})
	if err != nil {
		log.Fatal(err)
	}
	agent := ai.NewAgent[struct{}, string](model, ai.WithModelSettings(settings))
	if _, err := agent.Run(context.Background(), "Screen this request.", struct{}{}); err != nil {
		log.Fatal(err)
	}
}
```

Model Armor is available only with Vertex AI. Google applies it only to non-streaming generation, so `StreamRequest` omits the configuration. The Gemini Developer API rejects the setting before transport.

### Long decode

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/google"
)

func main() {
	agent := ai.NewAgent[struct{}, string](
		google.NewModel("gemini-4-argon"),
		ai.WithModelSettings(ai.ModelSettings{MaxTokens: 100_000}),
	)
	result, err := agent.Run(context.Background(), "Write the complete specification.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

`gemini-4-argon` caps the output of each request. Google's [long decode docs](https://ai.google.dev/gemini-api/docs/generate-content/long-decode) give the caps and defaults. When `MaxTokens` is above the cap, a request that reaches it returns a continuation token. The model sends the same request again with that token, until the response is done or `MaxTokens` is spent.

The model merges the requests into one `ai.ModelResponse`, so to the agent a long decode is one model request:

- Its usage is the sum over the requests, which is what Google bills. Each request's input counts the output so far again.
- `ai.UsageLimits` counts it as one request. `PerRequestInputTokenLimit` and `ContextWindowUsed` use the input tokens of the first request, which the model records with `ai.MarkInitialInputTokens`. Usage limits are checked once every request is done, so `MaxTokens` is what bounds a long decode.
- A streamed response continues in the same stream. Each request's text and thinking start new parts, like the parts of a response that isn't streamed.
- If a later request fails, the model request fails, though the earlier requests are already billed.
- A dropped stream resumes from its latest continuation token. A request that drops before any output is retried from the token it started with, up to three times. If output was streamed after the latest token, the model request fails with a `*google.APIError` instead, since the resumed request would repeat that output.

Without `MaxTokens`, Google's default output limit applies, and a response that reaches it ends with `ai.FinishReasonLength`.

!!! warning "Timeouts apply to each request"
    The model uses `http.DefaultClient`, which has no timeout, unless you pass your own client with `google.WithHTTPClient`. `http.Client.Timeout` covers a whole request, including reading a streamed body, so give it at least the 20 minutes Google recommends. A context deadline covers the whole long decode.

On Vertex AI, `gemini-4-argon` is served on the `global` location and the `us` and `eu` multi-regions, not in single regions.

## Google Cloud Vertex AI

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/google"
)

func main() {
	model, err := google.NewVertexModel("gemini-2.5-flash", google.VertexConfig{})
	if err != nil {
		log.Fatal(err)
	}
	agent := ai.NewAgent[struct{}, string](model)
	result, err := agent.Run(context.Background(), "Say hello.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Set `GOOGLE_CLOUD_PROJECT`. The location defaults to `GOOGLE_CLOUD_LOCATION` or `global`. The model uses Application Default Credentials and the `cloud-platform` scope.

Pass `VertexConfig.APIKey` for Vertex AI Express Mode. Pass `VertexConfig.TokenProvider` for workload identity or another application-owned credential flow. API keys and token providers are mutually exclusive.

Routing follows the configured transport. `global` uses `aiplatform.googleapis.com`. The `us` and `eu` multi-regions use their data-residency endpoints. Regional locations use `<location>-aiplatform.googleapis.com`. Vertex responses keep the `google-cloud` identity in histories, pricing, and telemetry.

Use `google.WithProvider` for a gateway or preconfigured transport. `ProviderConfig.Transport` controls Vertex-specific behavior. `ProviderConfig.Name` is independent persisted identity. This separation keeps history replay correct when a gateway's identity does not match its underlying transport.

Portable `ServiceTierFlex` and `ServiceTierPriority` values become Vertex spillover headers. `ServiceTierDefault` explicitly selects shared on-demand capacity. Per-request `ExtraHeaders` are applied last.

Vertex sends file URLs directly unless you set a forced download mode. YouTube and `gs://` video references remain provider-hosted.

## Request settings

Set portable defaults on the model when every agent should share them:

```go
package main

import (
	"fmt"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/openai"
)

func main() {
	temperature := 0.2
	model := openai.NewModel("gpt-5", openai.WithDefaultSettings(ai.ModelSettings{
		MaxTokens:   500,
		Temperature: &temperature,
	}))
	fmt.Println(model.Name())
}
```

Agent settings override model defaults. Capability and run settings override both. Unsupported portable fields are omitted by each provider.

## Structured-output profiles

Wrap a model when an OpenAI-compatible endpoint needs different structured-output defaults:

```go
package main

import (
	"fmt"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/openai"
)

func main() {
	model := ai.NewProfiledModel(
		openai.NewModel("compatible-model", openai.WithBaseURL("https://example.com/v1")),
		ai.ModelProfile{
			DefaultOutputMode:      ai.OutputModePrompted,
			PromptedOutputTemplate: "Return JSON matching this schema:\n{schema}",
		},
	)
	fmt.Println(model.Name())
}
```

`OutputModeAuto` uses this profile. It is the default for reflected structured output. An explicit agent or run output mode always wins. Adaptive model selection resolves the profile after selecting each model, and fallback chains resolve it separately for every attempted model.

Set `NativeOutputRequiresPrompt` when an endpoint supports native JSON Schema output but also requires the schema in its instructions. `NewProfiledModel` preserves streaming, lifecycle, tool-search, continuation, and other optional model behavior.

## Groq

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/groq"
)

func main() {
	settings, err := (groq.Settings{
		ReasoningFormat: groq.ReasoningFormatParsed,
		ReasoningEffort: groq.ReasoningEffortHigh,
	}).Build()
	if err != nil {
		log.Fatal(err)
	}

	agent := ai.NewAgent[struct{}, string](
		groq.NewModel("openai/gpt-oss-20b"),
		ai.WithModelSettings(settings),
	)
	result, err := agent.Run(context.Background(), "Explain speculative decoding.", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Set `GROQ_API_KEY`. `GROQ_BASE_URL` overrides the default `https://api.groq.com/openai/v1` endpoint.

Groq accepts `ImageURL` and image `BinaryContent` prompt items. Unsupported audio, video, document, and uploaded-file items fail before transport. A `tool_use_failed` provider response becomes ordinary model output so the agent can validate the recovered call and send a retry instead of aborting the run.

`ReasoningFormatParsed` returns reasoning as separate `ThinkingPart` values. Raw `<think>` output is also normalized across static and streamed responses. `ModelSettings.Thinking` follows Groq's model families: GPT-OSS maps portable effort to `low`, `medium`, or `high`; Qwen 3 can disable reasoning with `none`; and legacy reasoning models map visibility without sending unsupported effort values. `WithReasoningWarningHandler` reports when Qwen 3 disabled thinking overrides an explicit effort setting. `WithProvider` keeps Groq response parsing when you route requests through a gateway.

Portable `ModelSettings.ServiceTier` maps `auto` to `auto`, `default` to `on_demand`, and `flex` to `flex`. Groq has no `priority` tier, so the adapter omits it. Set `groq.Settings.ServiceTier` to request Groq's enterprise `performance` tier; it takes precedence over the portable field. The tier Groq ran the request on is reported in `ProviderDetails["service_tier"]`.

### Compound web search

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/groq"
)

func main() {
	agent := ai.NewAgent[struct{}, string](
		groq.NewModel("groq/compound"),
		ai.WithNativeTools(ai.WebSearchTool{
			AllowedDomains: []string{"go.dev"},
		}),
	)
	result, err := agent.Run(context.Background(), "What changed in the latest Go release?", struct{}{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Groq compound models include web search automatically. `WebSearchTool` forwards allowed and blocked domains through `search_settings` without emitting a duplicate tool declaration. Static and streamed executions produce typed `NativeToolCallPart` and `NativeToolReturnPart` history. Other portable search constraints fail before transport because Groq does not support them on this API.
