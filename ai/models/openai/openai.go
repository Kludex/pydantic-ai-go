// Package openai implements ai.Model against the OpenAI Chat Completions API.
package openai

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"net/http"
	"net/url"
	"os"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/internal/contextwindow"
	"github.com/Kludex/pydantic-ai-go/ai/internal/download"
	"github.com/Kludex/pydantic-ai-go/ai/internal/inlinesystem"
	"github.com/Kludex/pydantic-ai-go/ai/internal/promptcache"
	"github.com/Kludex/pydantic-ai-go/ai/internal/requestschema"
	jsonschema "github.com/Kludex/pydantic-ai-go/ai/internal/schema"
)

// Model calls the OpenAI Chat Completions API. Create one with NewModel.
type Model struct {
	name                          string
	providerName                  string
	apiKey                        string
	baseURL                       string
	httpClient                    *http.Client
	providerHeaders               http.Header
	providerQuery                 url.Values
	prepareRequest                RequestPreparationFunc
	strictToolSupport             bool
	deferredToolSupport           bool
	defaultSettings               ai.ModelSettings
	background                    *bool
	backgroundPollInterval        time.Duration
	responsesPhaseSupport         *bool
	responsesCodeExecutionOutputs bool
	responsesFileSearchResults    bool
	chatWebSearchSupport          *bool
	chatCompatibility             ChatCompatibility
	toolCallIDLength              int
	contextWindow                 int
}

// Option configures a Model.
type Option func(*Model)

// RequestPreparationFunc prepares an HTTP request after provider defaults and
// before per-request extra headers are applied. It can add dynamic credentials.
// The function must be safe for concurrent calls and must not retain the request.
type RequestPreparationFunc func(*http.Request) error

// ProviderConfig configures an OpenAI-compatible endpoint. Name is persisted
// in message history and telemetry. Headers and Query are copied.
type ProviderConfig struct {
	// Name is persisted in responses, usage, and telemetry.
	Name string
	// BaseURL is the OpenAI-compatible API endpoint.
	BaseURL string
	// APIKey is sent as a bearer token.
	APIKey string
	// HTTPClient performs requests. Nil uses the shared default client.
	HTTPClient *http.Client
	// Headers contains detached provider-wide request headers.
	Headers http.Header
	// Query contains detached provider-wide query parameters.
	Query url.Values
	// PrepareRequest adds dynamic authentication or routing data.
	PrepareRequest RequestPreparationFunc
}

// ChatNativeTool is one provider-managed Chat Completions tool declaration.
type ChatNativeTool struct {
	// Type is the provider-native tool discriminator.
	Type string `json:"type"`
	// Parameters contains detached provider-specific options.
	Parameters map[string]any `json:"parameters,omitempty"`
}

// ChatNativeToolFunc renders one provider-managed tool. The bool reports
// whether the endpoint supports the tool. The function must be safe for concurrent calls.
type ChatNativeToolFunc func(ai.NativeTool) (ChatNativeTool, bool, error)

// ChatCompatibility configures documented extensions to the OpenAI Chat
// Completions wire format. The configuration is intended for provider packages;
// applications should prefer a dedicated provider model.
type ChatCompatibility struct {
	// ReasoningContent enables the reasoning_content extension.
	ReasoningContent bool
	// Reasoning enables the unified reasoning extension.
	Reasoning bool
	// ReasoningText enables GitHub Copilot's reasoning_text extension.
	ReasoningText bool
	// ReasoningFallback enables vLLM reasoning with reasoning_content fallback.
	ReasoningFallback bool
	// ReasoningDetails enables OpenRouter-style reasoning details.
	ReasoningDetails bool
	// LegacyMaxTokens sends max_tokens instead of max_completion_tokens.
	LegacyMaxTokens bool
	// ExtendedMetadata preserves routed-provider and server-tool metadata.
	ExtendedMetadata bool
	// ExecutedTools enables Groq-style provider-executed search results.
	ExecutedTools bool
	// VideoInput enables video_url user content.
	VideoInput bool
	// FileURLInput enables remote file user content.
	FileURLInput bool
	// AudioInputDataURI enables audio data URLs.
	AudioInputDataURI bool
	// DisableDocumentInput rejects document user content before transport.
	DisableDocumentInput bool
	// NativeToolFunc renders provider-native Chat Completions tools.
	NativeToolFunc ChatNativeToolFunc
	// FinishReasons maps provider-specific stop reasons.
	FinishReasons map[string]ai.FinishReason
	// RequireFinishReason rejects a clean stream end without a terminal finish reason.
	RequireFinishReason bool
	// DisableRequiredToolChoice prevents tool_choice=required on endpoints that reject it.
	DisableRequiredToolChoice bool
	// DisableForcedToolChoiceWithThinking prevents forced tools while reasoning is active.
	DisableForcedToolChoiceWithThinking bool
	// ReasoningEnabledByDefault marks models that reason without an explicit effort.
	ReasoningEnabledByDefault bool
	// ReasoningContentOnToolCalls sends an empty reasoning_content on current-turn
	// tool calls whenever the request reasons, even before any response has.
	ReasoningContentOnToolCalls bool
	// ResponsesReasoningContent replays visible reasoning content in Responses history.
	ResponsesReasoningContent bool
	// ResponsesEncryptedReasoning requests encrypted reasoning content on Responses create requests.
	ResponsesEncryptedReasoning bool
	// SamplingWithReasoning keeps temperature and top_p while reasoning is active.
	SamplingWithReasoning bool
	// DeveloperSystemPrompts sends Responses system prompts with the developer
	// role, for endpoints that reject explicit system messages.
	DeveloperSystemPrompts bool
	// InlineSchemaDefinitions inlines $defs in Chat tool and output schemas, for
	// models that stringify nested arguments whose schema is a $ref.
	InlineSchemaDefinitions bool
	// SingleSystemMessage joins the leading Chat system messages into one and
	// sends later system prompts as <system>-tagged user text, for chat
	// templates that accept a system message only at the start.
	SingleSystemMessage bool
	// InlineSystemPrompts controls whether mid-conversation system prompts go out
	// as native system messages (true) or <system>-tagged user turns (false).
	// Nil defaults to true for the openai provider and false for compatible endpoints,
	// and always false for gpt-oss models.
	InlineSystemPrompts *bool
}

// WithChatCompatibility configures OpenAI-compatible response and history
// extensions. The configuration is detached and safe to reuse.
func WithChatCompatibility(compatibility ChatCompatibility) Option {
	finishReasons := maps.Clone(compatibility.FinishReasons)
	for reason, normalized := range finishReasons {
		if reason == "" {
			panic("openai: compatibility finish reason must not be empty")
		}
		switch normalized {
		case ai.FinishReasonStop, ai.FinishReasonLength, ai.FinishReasonContentFilter,
			ai.FinishReasonToolCall, ai.FinishReasonError:
		default:
			panic(fmt.Sprintf("openai: invalid compatibility finish reason %q", normalized))
		}
	}
	return func(model *Model) {
		model.chatCompatibility = compatibility
		model.chatCompatibility.FinishReasons = maps.Clone(finishReasons)
	}
}

// WithInlineSystemPrompts controls whether mid-conversation system prompts go
// out as native system messages (true) or <system>-tagged user turns (false).
func WithInlineSystemPrompts(enabled bool) Option {
	return func(model *Model) {
		value := enabled
		model.chatCompatibility.InlineSystemPrompts = &value
	}
}

// WithChatDocumentInput controls document input for a compatible Chat Completions endpoint.
func WithChatDocumentInput(enabled bool) Option {
	return func(model *Model) { model.chatCompatibility.DisableDocumentInput = !enabled }
}

// WithChatWebSearchSupport overrides Chat Completions web-search support detection.
func WithChatWebSearchSupport(enabled bool) Option {
	return func(model *Model) {
		supported := enabled
		model.chatWebSearchSupport = &supported
	}
}

// WithResponsesCodeExecutionOutputs includes code-interpreter logs and image outputs in Responses results.
func WithResponsesCodeExecutionOutputs(enabled bool) Option {
	return func(model *Model) { model.responsesCodeExecutionOutputs = enabled }
}

// WithResponsesFileSearchResults includes retrieved file-search results in Responses results.
func WithResponsesFileSearchResults(enabled bool) Option {
	return func(model *Model) { model.responsesFileSearchResults = enabled }
}

// WithProvider configures an OpenAI-compatible provider in one option.
func WithProvider(provider ProviderConfig) Option {
	if provider.Name == "" {
		panic("openai: provider name must not be empty")
	}
	if provider.BaseURL == "" {
		panic("openai: provider base URL must not be empty")
	}
	headers := provider.Headers.Clone()
	query := cloneURLValues(provider.Query)
	return func(m *Model) {
		m.providerName = provider.Name
		m.baseURL = strings.TrimRight(provider.BaseURL, "/")
		m.apiKey = provider.APIKey
		if provider.HTTPClient != nil {
			m.httpClient = provider.HTTPClient
		}
		m.providerHeaders = headers.Clone()
		m.providerQuery = cloneURLValues(query)
		m.prepareRequest = provider.PrepareRequest
	}
}

// WithProviderName changes the provider identity persisted in message history
// and telemetry. Use it with WithBaseURL for OpenAI-compatible endpoints.
func WithProviderName(name string) Option {
	if name == "" {
		panic("openai: provider name must not be empty")
	}
	return func(m *Model) { m.providerName = name }
}

// WithAPIKey sets the API key. The default is the OPENAI_API_KEY environment variable.
// An empty key disables the default Authorization header.
func WithAPIKey(key string) Option { return func(m *Model) { m.apiKey = key } }

// WithBaseURL points the model at a different endpoint, such as a proxy or
// an OpenAI-compatible provider. The default is OPENAI_BASE_URL or https://api.openai.com/v1.
func WithBaseURL(url string) Option {
	return func(m *Model) { m.baseURL = strings.TrimRight(url, "/") }
}

// WithHTTPClient sets the HTTP client used for requests.
func WithHTTPClient(c *http.Client) Option { return func(m *Model) { m.httpClient = c } }

// WithDefaultSettings sets request defaults overridden by agent and run settings.
func WithDefaultSettings(settings ai.ModelSettings) Option {
	return func(m *Model) { m.defaultSettings = settings.Clone() }
}

// WithStrictToolSupport configures whether an OpenAI-compatible endpoint
// accepts strict function definitions. OpenAI supports them by default.
func WithStrictToolSupport(enabled bool) Option {
	return func(m *Model) { m.strictToolSupport = enabled }
}

// WithDeferredToolSupport configures native deferred-tool rendering for the
// Responses API. It is enabled by default except on gpt-5.4-nano, which rejects
// tool_search. Disable it for OpenAI-compatible endpoints without tool_search.
func WithDeferredToolSupport(enabled bool) Option {
	return func(m *Model) { m.deferredToolSupport = enabled }
}

// WithToolCallIDLength sets the exact number of ASCII letters and digits the
// served model accepts in a tool call ID. Requests replace IDs that do not fit
// with stable hashes that do. Zero, the default, accepts any ID.
func WithToolCallIDLength(length int) Option {
	if length < 0 {
		panic("openai: tool call ID length must not be negative")
	}
	return func(m *Model) { m.toolCallIDLength = length }
}

// WithResponsesPhaseSupport overrides whether Responses API assistant-message
// phases are replayed. By default, support follows the bundled model profile.
func WithResponsesPhaseSupport(enabled bool) Option {
	return func(m *Model) { m.responsesPhaseSupport = &enabled }
}

// WithBackgroundMode enables server-side execution for Responses API requests.
// Pending responses are polled automatically by the agent.
func WithBackgroundMode(enabled bool) Option {
	return func(m *Model) { m.background = &enabled }
}

// WithBackgroundPollInterval sets the delay between Responses API background
// retrievals. The default is two seconds. Zero polls immediately.
func WithBackgroundPollInterval(interval time.Duration) Option {
	if interval < 0 {
		panic("openai: background poll interval must not be negative")
	}
	return func(m *Model) { m.backgroundPollInterval = interval }
}

// NewModel creates a Model for the named OpenAI model, e.g. "gpt-5".
func NewModel(name string, opts ...Option) *Model {
	baseURL := os.Getenv("OPENAI_BASE_URL")
	if baseURL == "" {
		baseURL = "https://api.openai.com/v1"
	}
	m := &Model{
		name:                   name,
		providerName:           "openai",
		apiKey:                 os.Getenv("OPENAI_API_KEY"),
		baseURL:                strings.TrimRight(baseURL, "/"),
		httpClient:             http.DefaultClient,
		strictToolSupport:      true,
		deferredToolSupport:    !strings.HasPrefix(strings.TrimPrefix(strings.ToLower(name), "openai."), "gpt-5.4-nano"),
		backgroundPollInterval: 2 * time.Second,
	}
	for _, opt := range opts {
		opt(m)
	}
	m.contextWindow = contextwindow.Lookup(m.name, m.providerName, m.baseURL)
	return m
}

// Name returns the model name.
func (m *Model) Name() string { return m.name }

// ModelProfile returns model behavior and the bundled context window when known.
func (m *Model) ModelProfile() ai.ModelProfile {
	profile := ai.ModelProfile{
		DefaultOutputMode: ai.OutputModeTool, ContextWindow: m.contextWindow, ToolCallIDLength: m.toolCallIDLength,
		RejectsUnpairedToolCalls: m.providerName == "openai",
	}
	if m.providerName == "openai" && supportsOpenAIPromptCache(m.name) {
		profile.DefaultCacheRetention = 30 * time.Minute
		if m.providerName == "openai" {
			profile.SupportsCache = true
			profile.SupportedCacheRetentions = []ai.CacheRetention{ai.CacheRetention30Minutes}
		}
	}
	return profile
}

// ContextWindow returns the bundled context window. Zero means unknown.
func (m *Model) ContextWindow() int { return m.contextWindow }

// SupportsNativeTool reports Chat Completions native-tool support.
func (m *Model) SupportsNativeTool(tool ai.NativeTool) bool {
	if err := ai.ValidateNativeTools([]ai.NativeTool{tool}); err != nil {
		return false
	}
	tool = tool.CloneNativeTool()
	if m.chatCompatibility.NativeToolFunc != nil {
		_, include, err := m.chatCompatibility.NativeToolFunc(tool)
		return err == nil && include
	}
	webSearch, ok := tool.(ai.WebSearchTool)
	return ok && supportsChatWebSearch(m.name, m.chatWebSearchSupport) && webSearch.AllowedDomains == nil &&
		webSearch.BlockedDomains == nil && webSearch.MaxUses == 0 &&
		(webSearch.ExternalWebAccess == nil || *webSearch.ExternalWebAccess)
}

// ProviderName returns the durable provider identity.
func (m *Model) ProviderName() string { return m.providerName }

// ProviderURL returns the configured provider API URL.
func (m *Model) ProviderURL() string { return m.baseURL }

// DefaultModelSettings returns this model's request defaults.
func (m *Model) DefaultModelSettings() ai.ModelSettings { return m.defaultSettings.Clone() }

// PromptCacheRetention reports extended OpenAI prompt-cache retention.
func (m *Model) PromptCacheRetention(settings ai.ModelSettings) (time.Duration, bool) {
	return cacheRetention(settings, m.ModelProfile())
}

// Request implements ai.Model.
func (m *Model) Request(ctx context.Context, msgs []ai.ModelMessage, params ai.ModelRequestParams) (*ai.ModelResponse, error) {
	payload, err := m.buildPayload(ctx, msgs, params)
	if err != nil {
		return nil, err
	}
	body, err := marshalRequest(payload, payload.ExtraBody)
	if err != nil {
		return nil, fmt.Errorf("openai: marshal request: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, m.baseURL+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if err := m.configureRequest(req, params.Settings.ExtraHeaders); err != nil {
		return nil, err
	}

	resp, err := m.httpClient.Do(req)
	if err != nil {
		return nil, ai.NewModelTransportError(ctx, m, "request", err)
	}
	defer func() { _ = resp.Body.Close() }()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, ai.NewModelTransportError(ctx, m, "read response", err)
	}
	if resp.StatusCode != http.StatusOK {
		if response := m.azureContentFilterResponse(resp.StatusCode, data); response != nil {
			return response, nil
		}
		return nil, &APIError{StatusCode: resp.StatusCode, Body: string(data), ProviderName: m.providerName}
	}
	response, err := m.parseResponse(data)
	if response != nil {
		response.ProviderName = m.providerName
		response.ProviderURL = m.baseURL
	}
	return response, err
}

func (m *Model) azureContentFilterResponse(statusCode int, data []byte) *ai.ModelResponse {
	if m.providerName != "azure" || statusCode != http.StatusBadRequest {
		return nil
	}
	var envelope struct {
		Error *struct {
			Code       string         `json:"code"`
			InnerError map[string]any `json:"innererror"`
		} `json:"error"`
		Code       string         `json:"code"`
		InnerError map[string]any `json:"innererror"`
	}
	if json.Unmarshal(data, &envelope) != nil {
		return nil
	}
	code, inner := envelope.Code, envelope.InnerError
	if envelope.Error != nil {
		code, inner = envelope.Error.Code, envelope.Error.InnerError
	}
	if code != "content_filter" {
		return nil
	}
	details := map[string]any{"finish_reason": "content_filter"}
	if result, ok := inner["content_filter_result"]; ok {
		details["content_filter_result"] = result
	}
	return &ai.ModelResponse{
		ModelName: m.name, ProviderName: m.providerName, ProviderURL: m.baseURL,
		FinishReason: ai.FinishReasonContentFilter, State: ai.ModelResponseStateComplete,
		ProviderDetails: details,
	}
}

// APIError is a provider API failure. StatusCode is zero when an OpenAI-compatible
// endpoint returns no completion and no explicit error envelope.
type APIError struct {
	// StatusCode is the HTTP response status, or zero for an empty completion.
	StatusCode int
	// Body is the provider error or diagnostic body.
	Body string
	// ProviderName identifies the endpoint that returned the error.
	ProviderName string
}

// Error formats the provider status and body.
func (e *APIError) Error() string {
	providerName := e.ProviderName
	if providerName == "" {
		providerName = "openai"
	}
	if e.StatusCode == 0 {
		return fmt.Sprintf("%s: %s", providerName, e.Body)
	}
	return fmt.Sprintf("%s: API returned status %d: %s", providerName, e.StatusCode, e.Body)
}

// IsModelAPIError marks provider API responses as eligible for default model fallback.
func (*APIError) IsModelAPIError() bool { return true }

// RequestRejectedError reports a request the API is known to reject, returned before it is sent.
// Another model may accept the request, so it is eligible for default model fallback.
type RequestRejectedError struct {
	// ModelName is the model the request was for.
	ModelName string
	// Reason says why the API rejects the request and how to change it.
	Reason string
}

// Error describes the rejected request.
func (e *RequestRejectedError) Error() string {
	return fmt.Sprintf("openai: request to %q rejected: %s", e.ModelName, e.Reason)
}

// IsModelAPIError marks the rejection as eligible for default model fallback.
func (*RequestRejectedError) IsModelAPIError() bool { return true }

type chatRequest struct {
	Model                string                `json:"model"`
	Messages             []chatMessage         `json:"messages"`
	Tools                []any                 `json:"tools,omitempty"`
	ToolChoice           any                   `json:"tool_choice,omitempty"`
	ParallelToolCalls    *bool                 `json:"parallel_tool_calls,omitempty"`
	MaxTokens            int                   `json:"max_completion_tokens,omitempty"`
	LegacyMaxTokens      int                   `json:"max_tokens,omitempty"`
	Temperature          *float64              `json:"temperature,omitempty"`
	TopP                 *float64              `json:"top_p,omitempty"`
	Seed                 *int                  `json:"seed,omitempty"`
	Stop                 []string              `json:"stop,omitempty"`
	Stream               bool                  `json:"stream,omitempty"`
	StreamOptions        *streamOptions        `json:"stream_options,omitempty"`
	ResponseFormat       *responseFormat       `json:"response_format,omitempty"`
	ReasoningEffort      string                `json:"reasoning_effort,omitempty"`
	PresencePenalty      *float64              `json:"presence_penalty,omitempty"`
	FrequencyPenalty     *float64              `json:"frequency_penalty,omitempty"`
	LogitBias            map[string]int        `json:"logit_bias,omitempty"`
	Logprobs             *bool                 `json:"logprobs,omitempty"`
	TopLogprobs          *int                  `json:"top_logprobs,omitempty"`
	ServiceTier          ai.ServiceTier        `json:"service_tier,omitempty"`
	PromptCacheKey       string                `json:"prompt_cache_key,omitempty"`
	SafetyIdentifier     string                `json:"safety_identifier,omitempty"`
	PromptCacheRetention PromptCacheRetention  `json:"prompt_cache_retention,omitempty"`
	PromptCacheOptions   *PromptCacheOptions   `json:"prompt_cache_options,omitempty"`
	Verbosity            TextVerbosity         `json:"verbosity,omitempty"`
	Prediction           *chatPrediction       `json:"prediction,omitempty"`
	WebSearchOptions     *chatWebSearchOptions `json:"web_search_options,omitempty"`
	ExtraBody            map[string]any        `json:"-"`
}

type chatMessage struct {
	Role             string            `json:"role"`
	Content          any               `json:"content,omitempty"` // string or []contentPart
	ReasoningContent *string           `json:"reasoning_content,omitempty"`
	Reasoning        *string           `json:"reasoning,omitempty"`
	ReasoningText    *string           `json:"reasoning_text,omitempty"`
	ReasoningDetails []reasoningDetail `json:"reasoning_details,omitempty"`
	ToolCalls        []toolCall        `json:"tool_calls,omitempty"`
	ToolCallID       string            `json:"tool_call_id,omitempty"`
}

type contentPart struct {
	Type                  string                       `json:"type"`
	Text                  string                       `json:"text,omitempty"`
	ImageURL              *imageURL                    `json:"image_url,omitempty"`
	VideoURL              *videoURL                    `json:"video_url,omitempty"`
	InputAudio            *inputAudio                  `json:"input_audio,omitempty"`
	File                  *chatFile                    `json:"file,omitempty"`
	CacheControl          *chatCacheControl            `json:"cache_control,omitempty"`
	PromptCacheBreakpoint *openAIPromptCacheBreakpoint `json:"prompt_cache_breakpoint,omitempty"`
	leadingCachePoint     bool
}

type imageURL struct {
	URL    string `json:"url"`
	Detail string `json:"detail,omitempty"`
}

type inputAudio struct {
	Data   string `json:"data"`
	Format string `json:"format"`
}

type chatFile struct {
	FileData string `json:"file_data,omitempty"`
	FileID   string `json:"file_id,omitempty"`
	Filename string `json:"filename,omitempty"`
}

type videoURL struct {
	URL string `json:"url"`
}

type toolCall struct {
	ID       string       `json:"id"`
	Type     string       `json:"type"`
	Function functionCall `json:"function"`
	// Gemini returns each call's thought signature here and rejects the next request unless it comes back unchanged.
	ExtraContent any `json:"extra_content,omitempty"`
}

type functionCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type chatExecutedTool struct {
	Index         int            `json:"index"`
	Type          string         `json:"type"`
	Arguments     string         `json:"arguments"`
	Output        any            `json:"output"`
	SearchResults map[string]any `json:"search_results"`
}

type chatTool struct {
	Type         string            `json:"type"`
	Function     chatFunction      `json:"function"`
	CacheControl *chatCacheControl `json:"cache_control,omitempty"`
}

type chatFunction struct {
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	Parameters  map[string]any `json:"parameters"`
	Strict      *bool          `json:"strict,omitempty"`
}

func (m *Model) buildPayload(
	ctx context.Context, msgs []ai.ModelMessage, params ai.ModelRequestParams,
) (*chatRequest, error) {
	ctx = download.WithRequestBudget(ctx)
	if !openAISupportsInlineSystemPrompts(m.providerName, m.name, m.chatCompatibility) {
		msgs, _ = inlinesystem.Rewrite(msgs)
	}
	params, err := ai.ResolveNativeToolPreferences(m, params)
	if err != nil {
		return nil, err
	}
	if m.chatCompatibility.InlineSchemaDefinitions {
		params = requestschema.Transform(params, jsonschema.InlineDefinitions)
	}
	translated, err := translateCache(params.Settings, m.ModelProfile())
	if err != nil {
		return nil, err
	}
	settings, promptCache, err := extractPromptCacheSettings(translated)
	if err != nil {
		return nil, err
	}
	settings, prediction, err := extractPredictionSettings(settings)
	if err != nil {
		return nil, err
	}
	settings, verbosity, err := extractTextVerbosity(settings)
	if err != nil {
		return nil, err
	}
	settings, safetyIdentifier, err := extractSafetyIdentifier(settings)
	if err != nil {
		return nil, err
	}
	settings, responseSettings, err := extractRawAnnotationSettings(settings)
	if err != nil {
		return nil, err
	}
	if responseSettings.annotationsConfigured {
		return nil, fmt.Errorf("openai: include raw annotations is only supported by Responses")
	}
	if _, exists := settings.ExtraBody[reasoningDeadlineSetting]; exists {
		return nil, fmt.Errorf("openai: reasoning deadline is only supported by Responses")
	}
	params.Settings = settings
	var webSearchOptions *chatWebSearchOptions
	if m.chatCompatibility.NativeToolFunc == nil {
		for _, nativeTool := range params.NativeTools {
			webSearch, isWebSearch := nativeTool.CloneNativeTool().(ai.WebSearchTool)
			if !isWebSearch {
				if nativeTool.IsOptional() {
					continue
				}
				return nil, fmt.Errorf(
					"%s: Chat Completions does not support native tool %q", m.providerName, nativeTool.Kind(),
				)
			}
			if !supportsChatWebSearch(m.name, m.chatWebSearchSupport) {
				if webSearch.Optional {
					continue
				}
				return nil, fmt.Errorf(
					"%s: Chat Completions does not support native tool %q for model %q; use NewResponsesModel instead",
					m.providerName, webSearch.Kind(), m.name,
				)
			}
			contextSize := webSearch.SearchContextSize
			if contextSize == "" {
				contextSize = ai.WebSearchContextMedium
			}
			webSearchOptions = &chatWebSearchOptions{SearchContextSize: contextSize}
			if webSearch.UserLocation != nil {
				webSearchOptions.UserLocation = &chatWebSearchUserLocation{
					Type: "approximate",
					Approximate: chatWebSearchUserLocationApproximate{
						City: webSearch.UserLocation.City, Country: webSearch.UserLocation.Country,
						Region: webSearch.UserLocation.Region, Timezone: webSearch.UserLocation.Timezone,
					},
				}
			}
		}
	}
	reasoningEffort, err := openAIThinkingEffortForModel(m.providerName, m.name, params.Settings.Thinking)
	if err != nil {
		return nil, err
	}
	if m.providerName == "openai" && (len(params.Tools) > 0 || params.OutputTool != nil) &&
		openAIChatToolsRequireReasoningOff(strings.ToLower(m.name)) &&
		openAIModelReasoningActive(m.name, reasoningEffort) {
		reason := "OpenAI rejects tools, output tools included, while reasoning is enabled on this model over " +
			"Chat Completions; use NewResponsesModel"
		disabled, _ := openAIThinkingEffortForModel(
			m.providerName, m.name, &ai.ThinkingSettings{Level: ai.ThinkingLevelDisabled},
		)
		if disabled == "none" {
			reason += " or ai.ThinkingLevelDisabled"
		}
		return nil, &RequestRejectedError{ModelName: m.name, Reason: reason}
	}
	serviceTier, err := openAIServiceTier(params.Settings.ServiceTier)
	if err != nil {
		return nil, err
	}
	req := &chatRequest{
		Model:                m.name,
		MaxTokens:            params.Settings.MaxTokens,
		Temperature:          params.Settings.Temperature,
		TopP:                 params.Settings.TopP,
		Seed:                 params.Settings.Seed,
		Stop:                 params.Settings.StopSequences,
		ReasoningEffort:      reasoningEffort,
		PresencePenalty:      params.Settings.PresencePenalty,
		FrequencyPenalty:     params.Settings.FrequencyPenalty,
		LogitBias:            params.Settings.LogitBias,
		Logprobs:             params.Settings.Logprobs,
		TopLogprobs:          params.Settings.TopLogprobs,
		ServiceTier:          serviceTier,
		PromptCacheKey:       promptCache.Key,
		SafetyIdentifier:     safetyIdentifier,
		PromptCacheRetention: promptCache.Retention,
		PromptCacheOptions:   promptCache.Options,
		Verbosity:            verbosity,
		Prediction:           prediction,
		WebSearchOptions:     webSearchOptions,
		ExtraBody:            params.Settings.ExtraBody,
	}
	if m.chatCompatibility.LegacyMaxTokens {
		req.LegacyMaxTokens = req.MaxTokens
		req.MaxTokens = 0
	}
	if openAIModelReasoningActive(m.name, reasoningEffort) && !m.chatCompatibility.SamplingWithReasoning {
		req.Temperature = nil
		req.TopP = nil
	}
	cache := chatPromptCacheFromContext(ctx)
	if cache.ExplicitMarkerStyle == "" && m.providerName == "openai" && supportsOpenAIPromptCache(m.name) {
		cache.ExplicitMarkerStyle = ChatPromptCacheMarkerBreakpoint
	}
	if params.Instructions != "" {
		if (cache.InstructionsTTL != "" || promptCache.Instructions && supportsOpenAIPromptCache(m.name)) && len(params.InstructionParts) > 0 {
			firstInstruction := len(req.Messages)
			lastStaticInstruction := -1
			hasDynamicInstructions := false
			for _, instruction := range params.InstructionParts {
				req.Messages = append(req.Messages, chatMessage{Role: m.chatSystemPromptRole(), Content: instruction.Content})
				if instruction.Dynamic {
					hasDynamicInstructions = true
				} else {
					lastStaticInstruction = len(req.Messages) - 1
				}
			}
			cacheIndex := len(req.Messages) - 1
			if hasDynamicInstructions {
				if cache.SupportsDynamicInstructions {
					cacheIndex = lastStaticInstruction
				} else {
					cacheIndex = -1
				}
			}
			if cacheIndex >= firstInstruction && cache.InstructionsTTL != "" {
				addChatMessageCache(&req.Messages[cacheIndex], cache.InstructionsTTL, cache.IncludeTTL)
			}
		} else {
			req.Messages = append(req.Messages, chatMessage{Role: m.chatSystemPromptRole(), Content: params.Instructions})
			if cache.InstructionsTTL != "" {
				addChatMessageCache(&req.Messages[len(req.Messages)-1], cache.InstructionsTTL, cache.IncludeTTL)
			}
		}
	}
	instructionCount := len(req.Messages)
	for _, msg := range msgs {
		converted, err := m.convertMessage(ctx, msg, cache)
		if err != nil {
			return nil, err
		}
		req.Messages = append(req.Messages, converted...)
	}
	// DeepSeek-style APIs reject current-turn tool calls that omit the one thinking field the request uses.
	history := req.Messages[instructionCount:]
	var usedField func(*chatMessage) **string
	usedFields := 0
	for _, field := range []func(*chatMessage) **string{
		func(message *chatMessage) **string { return &message.ReasoningContent },
		func(message *chatMessage) **string { return &message.Reasoning },
		func(message *chatMessage) **string { return &message.ReasoningText },
	} {
		if slices.ContainsFunc(history, func(message chatMessage) bool { return *field(&message) != nil }) {
			usedField = field
			usedFields++
		}
	}
	if usedFields == 0 && m.chatCompatibility.ReasoningContentOnToolCalls && reasoningEffort != "none" &&
		(reasoningEffort != "" || m.chatCompatibility.ReasoningEnabledByDefault) {
		usedField, usedFields = func(message *chatMessage) **string { return &message.ReasoningContent }, 1
	}
	if usedFields == 1 {
		lastUser := -1
		for index, message := range history {
			if message.Role == "user" {
				lastUser = index
			}
		}
		for index := lastUser + 1; index < len(history); index++ {
			if field := usedField(&history[index]); history[index].Role == "assistant" &&
				len(history[index].ToolCalls) > 0 && *field == nil {
				*field = new(string)
			}
		}
	}
	if promptCache.Instructions && supportsOpenAIPromptCache(m.name) && m.chatSystemPromptRole() != "user" {
		_, static, eligible := cacheableInstructions(msgs, params)
		if eligible {
			standingEnd := instructionCount
			for standingEnd < len(req.Messages) && req.Messages[standingEnd].Role == m.chatSystemPromptRole() {
				standingEnd++
			}
			standingCount := standingEnd - instructionCount
			req.Messages = slices.Concat(req.Messages[instructionCount:standingEnd], req.Messages[:instructionCount], req.Messages[standingEnd:])
			if target := standingCount + static - 1; target >= 0 {
				message := &req.Messages[target]
				if content, ok := message.Content.(string); ok {
					message.Content = []contentPart{{
						Type: "text", Text: content,
						PromptCacheBreakpoint: &openAIPromptCacheBreakpoint{Mode: "explicit"},
					}}
				}
			}
		}
	}
	for index := 0; index < len(req.Messages); index++ {
		content, ok := req.Messages[index].Content.([]contentPart)
		if req.Messages[index].Role != "user" || !ok || len(content) == 0 ||
			content[0].Type != "text" || content[0].Text != "" || content[0].PromptCacheBreakpoint == nil {
			continue
		}
		attached := false
		for previous := index - 1; previous >= 0 && !attached; previous-- {
			switch body := req.Messages[previous].Content.(type) {
			case string:
				if body != "" {
					req.Messages[previous].Content = []contentPart{{Type: "text", Text: body, PromptCacheBreakpoint: content[0].PromptCacheBreakpoint}}
					attached = true
				}
			case []contentPart:
				if len(body) > 0 {
					switch body[len(body)-1].Type {
					case "text", "image_url", "input_audio", "file":
						body[len(body)-1].PromptCacheBreakpoint = content[0].PromptCacheBreakpoint
						attached = true
					}
				}
			}
		}
		if !attached {
			return nil, fmt.Errorf("openai: cache point must follow user content")
		}
		if len(content) == 1 {
			req.Messages = slices.Delete(req.Messages, index, index+1)
			index--
		} else {
			req.Messages[index].Content = content[1:]
		}
	}
	for index := range req.Messages {
		content, ok := req.Messages[index].Content.([]contentPart)
		if !ok || len(content) == 0 || !content[0].leadingCachePoint {
			continue
		}
		earlier, attached := false, false
		for previous := index - 1; previous >= 0 && !attached && len(content) > 1; previous-- {
			message := &req.Messages[previous]
			if message.Role == "system" || message.Role == "developer" {
				continue
			}
			earlier = true
			// OpenRouter documents cache_control on user content, not on tool results.
			if message.Role != "user" {
				continue
			}
			switch body := message.Content.(type) {
			case string:
				if body != "" {
					message.Content = []contentPart{{Type: "text", Text: body, CacheControl: content[0].CacheControl}}
					attached = true
				}
			case []contentPart:
				if len(body) > 0 {
					if last := &body[len(body)-1]; last.CacheControl == nil || last.CacheControl.TTL != "1h" {
						last.CacheControl = content[0].CacheControl
					}
					attached = true
				}
			}
		}
		if !earlier {
			return nil, fmt.Errorf("openai: cache point must follow user content")
		}
		req.Messages[index].Content = content[1:]
	}
	if m.chatCompatibility.SingleSystemMessage || openAIIsGPTOSSModel(m.name) {
		req.Messages = mergeLeadingSystemMessages(req.Messages)
	}
	hasPromptCacheBreakpoint := false
	for _, message := range req.Messages {
		if content, ok := message.Content.([]contentPart); ok {
			for _, part := range content {
				hasPromptCacheBreakpoint = hasPromptCacheBreakpoint || part.PromptCacheBreakpoint != nil
			}
		}
	}
	keepImplicitCacheWithoutBreakpoints(&promptCache, hasPromptCacheBreakpoint)
	req.PromptCacheOptions = promptCache.Options
	if cache.MessagesTTL != "" && len(req.Messages) > 0 {
		roles := make([]string, len(req.Messages))
		counts := make([]int, len(req.Messages))
		for index, message := range req.Messages {
			roles[index] = message.Role
			switch content := message.Content.(type) {
			case string:
				if content != "" {
					counts[index] = 1
				}
			case []contentPart:
				counts[index] = len(content)
			}
			counts[index] += len(message.ToolCalls)
		}
		if previous := promptcache.PreviousTail(roles, counts); previous >= 0 {
			addChatMessageCache(&req.Messages[previous], cache.MessagesTTL, cache.IncludeTTL)
		}
		end, tail := len(req.Messages), cache.RequestScopedTail
		for end > 0 && len(tail) > 0 && req.Messages[end-1].Role == "user" &&
			req.Messages[end-1].Content == tail[len(tail)-1] {
			end, tail = end-1, tail[:len(tail)-1]
		}
		if end > 0 {
			addChatMessageCache(&req.Messages[end-1], cache.MessagesTTL, cache.IncludeTTL)
		}
	}
	for _, tool := range params.Tools {
		converted, err := convertTool(tool, m.strictToolSupport)
		if err != nil {
			return nil, err
		}
		req.Tools = append(req.Tools, converted)
	}
	if params.OutputTool != nil {
		converted, err := convertTool(*params.OutputTool, m.strictToolSupport)
		if err != nil {
			return nil, err
		}
		req.Tools = append(req.Tools, converted)
		reasoningActive := reasoningEffort != "none" &&
			(reasoningEffort != "" || m.chatCompatibility.ReasoningEnabledByDefault)
		if !params.AllowText {
			if m.chatCompatibility.DisableRequiredToolChoice || museOnOpenAIProvider(m.providerName, m.name) ||
				(m.chatCompatibility.DisableForcedToolChoiceWithThinking && reasoningActive) {
				req.ToolChoice = "auto"
			} else {
				req.ToolChoice = "required"
			}
		}
	}
	if cache.ToolsTTL != "" && len(req.Tools) > 0 {
		tool := req.Tools[len(req.Tools)-1].(chatTool)
		tool.CacheControl = newChatCacheControl(cache.ToolsTTL, cache.IncludeTTL)
		req.Tools[len(req.Tools)-1] = tool
	}
	if m.chatCompatibility.NativeToolFunc != nil {
		for _, nativeTool := range params.NativeTools {
			converted, supported, err := m.chatCompatibility.NativeToolFunc(nativeTool.CloneNativeTool())
			if err != nil {
				return nil, err
			}
			if !supported {
				if nativeTool.IsOptional() {
					continue
				}
				return nil, fmt.Errorf(
					"%s: Chat Completions does not support native tool %q", m.providerName, nativeTool.Kind(),
				)
			}
			if converted.Type == "" {
				return nil, fmt.Errorf("%s: native tool %q rendered an empty type", m.providerName, nativeTool.Kind())
			}
			req.Tools = append(req.Tools, converted)
		}
	}
	if len(req.Tools) > 0 {
		req.ParallelToolCalls = params.Settings.ParallelToolCalls
	}
	if err := limitChatCachePoints(req.Messages, req.Tools, cache.MaxPoints); err != nil {
		return nil, err
	}
	raiseChatCacheTTLs(req.Messages, req.Tools, cache)
	if params.OutputSchema != nil && params.OutputMode != ai.OutputModePrompted {
		strict := true
		schema, _, err := prepareOpenAISchema(params.OutputSchema, &strict)
		if err != nil {
			return nil, fmt.Errorf("openai: output schema: %w", err)
		}
		var strictFlag *bool
		if m.strictToolSupport {
			strictFlag = &strict
		}
		req.ResponseFormat = &responseFormat{
			Type:       "json_schema",
			JSONSchema: jsonSchemaFormat{Name: "final_result", Schema: schema, Strict: strictFlag},
		}
	}
	return req, nil
}

type responseFormat struct {
	Type       string           `json:"type"`
	JSONSchema jsonSchemaFormat `json:"json_schema"`
}

type jsonSchemaFormat struct {
	Name   string         `json:"name"`
	Schema map[string]any `json:"schema"`
	Strict *bool          `json:"strict,omitempty"`
}

func openAIServiceTier(tier ai.ServiceTier) (ai.ServiceTier, error) {
	switch tier {
	case "", ai.ServiceTierAuto, ai.ServiceTierDefault, ai.ServiceTierFlex, ai.ServiceTierPriority, "scale", "fast", "ultrafast":
		return tier, nil
	default:
		return "", fmt.Errorf("openai: invalid service tier %q", tier)
	}
}

func openAIThinkingEffortForModel(providerName, modelName string, settings *ai.ThinkingSettings) (string, error) {
	effort, err := openAIThinkingEffort(settings)
	if err != nil {
		return "", err
	}
	modelName = strings.TrimPrefix(strings.ToLower(modelName), "openai.")
	official := providerName == "openai"
	switch {
	case official && strings.HasPrefix(modelName, "gpt-5-search-api"):
		return "", nil
	case openAIGPT6RejectsNoReasoning(modelName) && effort == "none":
		return "", nil
	case effort == "minimal" && (strings.HasPrefix(modelName, "gpt-5.6") || openAIIsGPT6Model(modelName)):
		return "low", nil
	case effort == "minimal" && official && slices.ContainsFunc(
		[]string{"gpt-5.1", "gpt-5.2", "gpt-5.3", "gpt-5.4", "gpt-5.5"},
		func(prefix string) bool { return strings.HasPrefix(modelName, prefix) },
	):
		return "low", nil
	}
	return effort, nil
}

func openAIThinkingEffort(settings *ai.ThinkingSettings) (string, error) {
	if settings == nil || settings.Level == "" {
		return "", nil
	}
	switch settings.Level {
	case ai.ThinkingLevelDisabled:
		return "none", nil
	case ai.ThinkingLevelEnabled:
		return "medium", nil
	case ai.ThinkingLevelMinimal, ai.ThinkingLevelLow, ai.ThinkingLevelMedium,
		ai.ThinkingLevelHigh, ai.ThinkingLevelXHigh:
		return string(settings.Level), nil
	default:
		return "", fmt.Errorf("openai: invalid thinking level %q", settings.Level)
	}
}

func openAIModelReasoningActive(modelName, effort string) bool {
	modelName = strings.TrimPrefix(strings.ToLower(modelName), "openai.")
	return effort != "none" && (effort != "" || strings.HasPrefix(modelName, "gpt-5.6") ||
		strings.HasPrefix(modelName, "gpt-5-search-api") || openAIIsGPT6Model(modelName))
}

// gpt-oss's reference chat template keeps only the first system message and treats
// mid-conversation system turns weakly, so it merges leading system messages and
// renders later ones as <system> user turns on every host unless explicitly opted in.
func openAIIsGPTOSSModel(modelName string) bool {
	name := strings.ToLower(modelName)
	if idx := strings.LastIndexByte(name, '/'); idx >= 0 {
		name = name[idx+1:]
	}
	name = strings.TrimPrefix(name, "openai.")
	return strings.HasPrefix(name, "gpt-oss")
}

func openAISupportsInlineSystemPrompts(providerName, modelName string, compatibility ChatCompatibility) bool {
	if compatibility.InlineSystemPrompts != nil {
		return *compatibility.InlineSystemPrompts
	}
	if compatibility.SingleSystemMessage || openAIIsGPTOSSModel(modelName) {
		return false
	}
	return providerName == "openai"
}

func openAIIsGPT6Model(modelName string) bool {
	for _, prefix := range []string{
		"gpt-6-astra", "gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.2-astra",
		"gpt-6.3-astra",
	} {
		if strings.HasPrefix(modelName, prefix) {
			return true
		}
	}
	return false
}

// gpt-5.5 accepts tools at its default effort, and Chat Completions does not serve gpt-5.4-pro.
func openAIChatToolsRequireReasoningOff(modelName string) bool {
	return strings.HasPrefix(modelName, "gpt-5.4") && !strings.HasPrefix(modelName, "gpt-5.4-pro") ||
		strings.HasPrefix(modelName, "gpt-5.6") || openAIIsGPT6Model(modelName)
}

// Muse IDs reach the openai provider through compatible gateways, and Meta's API rejects a forced tool choice.
func museOnOpenAIProvider(providerName, modelName string) bool {
	name := modelName[strings.LastIndex(modelName, "/")+1:]
	return providerName == "openai" && slices.ContainsFunc(
		[]string{"muse-spark-", "muse-wonder-", "muse-ember-"},
		func(prefix string) bool { return strings.HasPrefix(name, prefix) },
	)
}

func openAIGPT6RejectsNoReasoning(modelName string) bool {
	for _, prefix := range []string{"gpt-6-astra", "gpt-6.1-sol", "gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.3-astra"} {
		if strings.HasPrefix(modelName, prefix) {
			return true
		}
	}
	return false
}

func (model *Model) convertMessage(
	ctx context.Context, msg ai.ModelMessage, cache ChatPromptCache,
) ([]chatMessage, error) {
	switch message := msg.(type) {
	case ai.ModelRequest:
		return model.convertRequest(ctx, message, cache)
	case ai.ModelResponse:
		return model.convertResponse(message)
	default:
		return nil, fmt.Errorf("openai: unknown message type %T", msg)
	}
}

func (model *Model) convertRequest(
	ctx context.Context, m ai.ModelRequest, cache ChatPromptCache,
) ([]chatMessage, error) {
	var out []chatMessage
	for _, part := range m.Parts {
		switch p := part.(type) {
		case ai.SpeechPart:
			return nil, ai.ErrUnpreparedSpeech
		case ai.SystemPromptPart:
			out = append(out, chatMessage{Role: model.chatSystemPromptRole(), Content: p.Content})
		case ai.UserPromptPart:
			msg, err := model.convertUserPrompt(ctx, p, cache)
			if err != nil {
				return nil, err
			}
			out = append(out, msg)
		case ai.ToolReturnPart:
			content, err := contentString(p.Content)
			if err != nil {
				return nil, err
			}
			out = append(out, chatMessage{Role: "tool", Content: content, ToolCallID: p.ToolCallID})
		case ai.ToolAvailabilityDeltaPart:
		case ai.RetryPromptPart:
			content := p.ModelResponse()
			if p.ToolCallID != "" {
				out = append(out, chatMessage{Role: "tool", Content: content, ToolCallID: p.ToolCallID})
			} else {
				out = append(out, chatMessage{Role: "user", Content: content})
			}
		default:
			return nil, fmt.Errorf("openai: unknown request part type %T", part)
		}
	}
	return out, nil
}

func (model *Model) convertResponse(m ai.ModelResponse) ([]chatMessage, error) {
	msg := chatMessage{Role: "assistant"}
	for _, part := range m.Parts {
		switch p := part.(type) {
		case ai.SpeechPart:
			return nil, ai.ErrUnpreparedSpeech
		case ai.TextPart:
			msg.Content = p.Content
		case ai.ThinkingPart:
			if p.ProviderName == "" || p.ProviderName == model.providerName {
				if model.chatCompatibility.ReasoningDetails {
					if detail, ok := reasoningDetailFromThinkingPart(p); ok {
						msg.ReasoningDetails = append(msg.ReasoningDetails, detail)
						continue
					}
				}
				appendReasoning := func(field **string) {
					text := p.Content
					if *field != nil {
						text = **field + text
					}
					*field = &text
				}
				if model.chatCompatibility.ReasoningContent {
					appendReasoning(&msg.ReasoningContent)
				}
				if model.chatCompatibility.Reasoning {
					appendReasoning(&msg.Reasoning)
				}
				if model.chatCompatibility.ReasoningText {
					appendReasoning(&msg.ReasoningText)
				}
				if model.chatCompatibility.ReasoningFallback {
					if p.ID == "reasoning_content" {
						appendReasoning(&msg.ReasoningContent)
					} else {
						appendReasoning(&msg.Reasoning)
					}
				}
			}
		case ai.ToolCallPart:
			call := toolCall{
				ID:       p.ToolCallID,
				Type:     "function",
				Function: functionCall{Name: p.ToolName, Arguments: string(p.Args)},
			}
			if p.ProviderName == model.providerName {
				call.ExtraContent = p.ProviderDetails["extra_content"]
			}
			msg.ToolCalls = append(msg.ToolCalls, call)
		}
	}
	return []chatMessage{msg}, nil
}

func convertTool(def ai.ToolDefinition, supportsStrict bool) (chatTool, error) {
	def, err := ai.PrepareToolReturnSchema(def, false)
	if err != nil {
		return chatTool{}, err
	}
	schema, strict, err := prepareOpenAITool(def, supportsStrict)
	if err != nil {
		return chatTool{}, err
	}
	return chatTool{
		Type:     "function",
		Function: chatFunction{Name: def.Name, Description: def.Description, Parameters: schema, Strict: strict},
	}, nil
}

type chatError struct {
	Code    any    `json:"code"`
	Message string `json:"message"`
}

func (err *chatError) apiError(providerName string) error {
	status := 0
	if code, ok := err.Code.(float64); ok {
		status = int(code)
	}
	body := err.Message
	if code, ok := err.Code.(string); ok && code != "" {
		body = code + ": " + body
	}
	return &APIError{StatusCode: status, Body: body, ProviderName: providerName}
}

// chatText decodes Chat Completions content that some compatible servers send
// as a list of parts, keeping only the text.
type chatText string

func (text *chatText) UnmarshalJSON(data []byte) error {
	var parts []json.RawMessage
	if json.Unmarshal(data, &parts) != nil {
		var value *string
		if err := json.Unmarshal(data, &value); err != nil {
			return err
		}
		if value != nil {
			*text = chatText(*value)
		}
		return nil
	}
	var joined strings.Builder
	for _, raw := range parts {
		var part struct {
			Type string `json:"type"`
			Text string `json:"text"`
		}
		var plain string
		if json.Unmarshal(raw, &plain) == nil {
			joined.WriteString(plain)
		} else if json.Unmarshal(raw, &part) == nil && part.Type == "text" {
			joined.WriteString(part.Text)
		}
	}
	*text = chatText(joined.String())
	return nil
}

type chatResponse struct {
	ID                string `json:"id"`
	Model             string `json:"model"`
	Provider          string `json:"provider"`
	Created           int64  `json:"created"`
	ServiceTier       string `json:"service_tier"`
	SystemFingerprint string `json:"system_fingerprint"`
	Choices           []struct {
		Message struct {
			Content          chatText           `json:"content"`
			Refusal          string             `json:"refusal"`
			ReasoningContent string             `json:"reasoning_content"`
			Reasoning        string             `json:"reasoning"`
			ReasoningText    string             `json:"reasoning_text"`
			ReasoningDetails []reasoningDetail  `json:"reasoning_details"`
			Annotations      []map[string]any   `json:"annotations"`
			ToolCalls        []toolCall         `json:"tool_calls"`
			ExecutedTools    []chatExecutedTool `json:"executed_tools"`
		} `json:"message"`
		FinishReason       string `json:"finish_reason"`
		NativeFinishReason string `json:"native_finish_reason"`
		Logprobs           *struct {
			Content []map[string]any `json:"content"`
		} `json:"logprobs"`
	} `json:"choices"`
	Usage      chatUsage      `json:"usage"`
	Moderation map[string]any `json:"moderation"`
	Error      *chatError     `json:"error"`
}

type chatUsage struct {
	PromptTokens        int      `json:"prompt_tokens"`
	CompletionTokens    int      `json:"completion_tokens"`
	Cost                *float64 `json:"cost"`
	IsBYOK              *bool    `json:"is_byok"`
	PromptTokensDetails struct {
		CachedTokens     int `json:"cached_tokens"`
		CacheWriteTokens int `json:"cache_write_tokens"`
		AudioTokens      int `json:"audio_tokens"`
	} `json:"prompt_tokens_details"`
	CostDetails struct {
		UpstreamInferenceCost            *float64 `json:"upstream_inference_cost"`
		UpstreamInferencePromptCost      *float64 `json:"upstream_inference_prompt_cost"`
		UpstreamInferenceCompletionsCost *float64 `json:"upstream_inference_completions_cost"`
	} `json:"cost_details"`
	ServerToolUseDetails struct {
		ToolCallsRequested *int `json:"tool_calls_requested"`
		ToolCallsExecuted  *int `json:"tool_calls_executed"`
		WebSearchRequests  *int `json:"web_search_requests"`
	} `json:"server_tool_use_details"`
	TotalTokens             int                          `json:"total_tokens"`
	CompletionTokensDetails *chatCompletionTokensDetails `json:"completion_tokens_details"`
}

type chatCompletionTokensDetails struct {
	ReasoningTokens          int `json:"reasoning_tokens"`
	AudioTokens              int `json:"audio_tokens"`
	AcceptedPredictionTokens int `json:"accepted_prediction_tokens"`
	RejectedPredictionTokens int `json:"rejected_prediction_tokens"`
}

// Gemini's OpenAI-compatible endpoint counts thinking only in total_tokens.
func (u chatUsage) usage(reasoningOnlyInTotal bool) ai.Usage {
	var completion chatCompletionTokensDetails
	output := u.CompletionTokens
	if u.CompletionTokensDetails != nil {
		completion = *u.CompletionTokensDetails
	} else if gap := u.TotalTokens - u.PromptTokens - u.CompletionTokens; reasoningOnlyInTotal && gap > 0 {
		completion.ReasoningTokens = gap
		output += gap
	}
	return ai.Usage{
		Requests: 1, InputTokens: u.PromptTokens, OutputTokens: output,
		CacheWriteTokens:         u.PromptTokensDetails.CacheWriteTokens,
		CacheReadTokens:          u.PromptTokensDetails.CachedTokens,
		InputAudioTokens:         u.PromptTokensDetails.AudioTokens,
		OutputAudioTokens:        completion.AudioTokens,
		ReasoningTokens:          completion.ReasoningTokens,
		AcceptedPredictionTokens: completion.AcceptedPredictionTokens,
		RejectedPredictionTokens: completion.RejectedPredictionTokens,
		CostUSD:                  u.Cost,
		Details: map[string]int{
			"reasoning_tokens":           completion.ReasoningTokens,
			"audio_tokens":               completion.AudioTokens,
			"accepted_prediction_tokens": completion.AcceptedPredictionTokens,
			"rejected_prediction_tokens": completion.RejectedPredictionTokens,
		},
	}
}

func (m *Model) chatReasoningOnlyInTotal() bool {
	return m.providerName == "openai" && strings.HasPrefix(strings.ToLower(m.name), "gemini")
}

func addExtendedChatUsageDetails(details map[string]any, usage chatUsage) {
	if usage.Cost != nil {
		details["cost"] = *usage.Cost
	}
	if usage.CostDetails.UpstreamInferenceCost != nil {
		details["upstream_inference_cost"] = *usage.CostDetails.UpstreamInferenceCost
	}
	if usage.CostDetails.UpstreamInferencePromptCost != nil {
		details["upstream_inference_prompt_cost"] = *usage.CostDetails.UpstreamInferencePromptCost
	}
	if usage.CostDetails.UpstreamInferenceCompletionsCost != nil {
		details["upstream_inference_completions_cost"] = *usage.CostDetails.UpstreamInferenceCompletionsCost
	}
	if usage.IsBYOK != nil {
		details["is_byok"] = *usage.IsBYOK
	}
	serverToolUse := map[string]int{}
	if usage.ServerToolUseDetails.ToolCallsRequested != nil {
		serverToolUse["tool_calls_requested"] = *usage.ServerToolUseDetails.ToolCallsRequested
	}
	if usage.ServerToolUseDetails.ToolCallsExecuted != nil {
		serverToolUse["tool_calls_executed"] = *usage.ServerToolUseDetails.ToolCallsExecuted
	}
	if usage.ServerToolUseDetails.WebSearchRequests != nil {
		serverToolUse["web_search_requests"] = *usage.ServerToolUseDetails.WebSearchRequests
	}
	if len(serverToolUse) > 0 {
		details["server_tool_use"] = serverToolUse
	}
}

func normalizeNestedChatResponse(data []byte) []byte {
	var envelope map[string]json.RawMessage
	if json.Unmarshal(data, &envelope) != nil {
		return data
	}
	provider := bytes.TrimSpace(envelope["provider"])
	if len(provider) == 0 || provider[0] != '{' {
		return data
	}
	var nested map[string]json.RawMessage
	_ = json.Unmarshal(provider, &nested)
	if len(nested["created"]) == 0 && len(envelope["created"]) > 0 {
		nested["created"] = envelope["created"]
	}
	if value := bytes.TrimSpace(nested["provider"]); len(value) == 0 || bytes.Equal(value, []byte("null")) {
		nested["provider"] = json.RawMessage(`"unknown"`)
	}
	normalized, _ := json.Marshal(nested)
	return normalized
}

func (model *Model) parseResponse(data []byte) (*ai.ModelResponse, error) {
	noCompletion := false
	if model.chatCompatibility.ExtendedMetadata {
		data = normalizeNestedChatResponse(data)
		var envelope struct {
			Choices json.RawMessage `json:"choices"`
		}
		_ = json.Unmarshal(data, &envelope)
		noCompletion = bytes.Equal(bytes.TrimSpace(envelope.Choices), []byte("null"))
	}
	var cr chatResponse
	if !utf8.Valid(data) {
		return nil, &APIError{Body: "response is not valid UTF-8", ProviderName: model.providerName}
	}
	if err := json.Unmarshal(data, &cr); err != nil {
		return nil, &APIError{Body: "decode response: " + err.Error(), ProviderName: model.providerName}
	}
	if cr.Error != nil {
		return nil, cr.Error.apiError(model.providerName)
	}
	if len(cr.Choices) == 0 {
		if noCompletion {
			modelName := cr.Model
			if modelName == "" {
				modelName = model.name
			}
			return nil, &APIError{
				Body:         "returned a response with null choices and no error for model " + modelName,
				ProviderName: model.providerName,
			}
		}
		return nil, fmt.Errorf("openai: response has no choices")
	}
	providerDetails := map[string]any{}
	if cr.Choices[0].FinishReason != "" {
		providerDetails["finish_reason"] = cr.Choices[0].FinishReason
	}
	if model.chatCompatibility.ExtendedMetadata {
		providerDetails["downstream_provider"] = cr.Provider
		if cr.Choices[0].NativeFinishReason != "" {
			providerDetails["finish_reason"] = cr.Choices[0].NativeFinishReason
		}
		addExtendedChatUsageDetails(providerDetails, cr.Usage)
		if len(cr.Choices[0].Message.Annotations) > 0 {
			providerDetails["annotations"] = cr.Choices[0].Message.Annotations
		}
	}
	timestamp := time.Now().UTC()
	if cr.Created != 0 {
		timestamp = time.Unix(cr.Created, 0).UTC()
	}
	providerDetails["timestamp"] = timestamp
	if len(cr.Moderation) > 0 {
		providerDetails["moderation"] = cr.Moderation
	}
	if cr.ServiceTier != "" {
		providerDetails["service_tier"] = cr.ServiceTier
	}
	if cr.SystemFingerprint != "" {
		providerDetails["system_fingerprint"] = cr.SystemFingerprint
	}
	if cr.Choices[0].Logprobs != nil {
		providerDetails["logprobs"] = cr.Choices[0].Logprobs.Content
	}
	if cr.Choices[0].Message.Refusal != "" {
		delete(providerDetails, "finish_reason")
		providerDetails["refusal"] = cr.Choices[0].Message.Refusal
	}
	resp := &ai.ModelResponse{
		ModelName: cr.Model, Timestamp: timestamp, Usage: cr.Usage.usage(model.chatReasoningOnlyInTotal()),
		ProviderDetails: providerDetails, ProviderResponseID: cr.ID,
		FinishReason: model.chatFinishReason(cr.Choices[0].FinishReason), State: ai.ModelResponseStateComplete,
	}
	msg := cr.Choices[0].Message
	if msg.Refusal != "" {
		resp.FinishReason = ai.FinishReasonContentFilter
		return resp, nil
	}
	if model.chatCompatibility.ReasoningDetails && len(msg.ReasoningDetails) > 0 {
		for _, detail := range msg.ReasoningDetails {
			part, err := thinkingPartFromReasoningDetail(detail, model.providerName)
			if err != nil {
				return nil, err
			}
			resp.Parts = append(resp.Parts, part)
		}
	} else {
		if model.chatCompatibility.ReasoningContent && msg.ReasoningContent != "" {
			resp.Parts = append(resp.Parts, ai.ThinkingPart{
				Content: msg.ReasoningContent, ID: "reasoning_content", ProviderName: model.providerName,
			})
		}
		if model.chatCompatibility.Reasoning && msg.Reasoning != "" {
			resp.Parts = append(resp.Parts, ai.ThinkingPart{
				Content: msg.Reasoning, ID: "reasoning", ProviderName: model.providerName,
			})
		}
		if model.chatCompatibility.ReasoningText && msg.ReasoningText != "" {
			resp.Parts = append(resp.Parts, ai.ThinkingPart{
				Content: msg.ReasoningText, ID: "reasoning_text", ProviderName: model.providerName,
			})
		}
		if model.chatCompatibility.ReasoningFallback {
			content, id := msg.Reasoning, "reasoning"
			if content == "" {
				content, id = msg.ReasoningContent, "reasoning_content"
			}
			if content != "" {
				resp.Parts = append(resp.Parts, ai.ThinkingPart{
					Content: content, ID: id, ProviderName: model.providerName,
				})
			}
		}
	}
	if model.chatCompatibility.ExecutedTools {
		for _, tool := range msg.ExecutedTools {
			call, result, ok, err := model.executedToolParts(tool)
			if err != nil {
				return nil, err
			}
			if ok {
				resp.Parts = append(resp.Parts, call, result)
			}
		}
	}
	if msg.Content != "" {
		resp.Parts = append(resp.Parts, ai.TextPart{Content: string(msg.Content), ProviderName: model.providerName})
	}
	for _, call := range msg.ToolCalls {
		if call.Type != "" && call.Type != "function" {
			return nil, fmt.Errorf("openai: unsupported chat tool call type %q", call.Type)
		}
		resp.Parts = append(resp.Parts, ai.ToolCallPart{
			ToolName:        call.Function.Name,
			Args:            json.RawMessage(call.Function.Arguments),
			ToolCallID:      call.ID,
			ProviderName:    model.providerName,
			ProviderDetails: toolCallProviderDetails(call.ExtraContent),
		})
	}
	splitTaggedThinking(resp)
	return resp, nil
}

func (model *Model) executedToolParts(
	tool chatExecutedTool,
) (ai.NativeToolCallPart, ai.NativeToolReturnPart, bool, error) {
	if tool.Type != "search" {
		return ai.NativeToolCallPart{}, ai.NativeToolReturnPart{}, false, nil
	}
	arguments := json.RawMessage(tool.Arguments)
	if !json.Valid(arguments) {
		return ai.NativeToolCallPart{}, ai.NativeToolReturnPart{}, false,
			fmt.Errorf("openai: parse executed search arguments: invalid JSON")
	}
	content, _ := executedToolContent(tool)
	callID := fmt.Sprintf("groq-search:%d", tool.Index)
	details := map[string]any{"index": tool.Index, "type": tool.Type}
	call := ai.NativeToolCallPart{
		ToolName: "web_search", Args: arguments, ToolCallID: callID,
		ToolKind: ai.ToolPartKindWebSearch, ID: callID, ProviderName: model.providerName,
		ProviderDetails: details,
	}
	result := ai.NativeToolReturnPart{
		ToolName: "web_search", Content: content, ToolCallID: callID,
		ToolKind: ai.ToolPartKindWebSearch, Outcome: ai.ToolReturnOutcomeSuccess, ProviderName: model.providerName,
		ProviderDetails: maps.Clone(details),
	}
	return call, result, true, nil
}

func executedToolContent(tool chatExecutedTool) (any, bool) {
	for _, key := range []string{"images", "results"} {
		if values, ok := tool.SearchResults[key].([]any); ok && len(values) > 0 {
			return tool.SearchResults, true
		}
	}
	return tool.Output, tool.Output != nil
}

func mergeLeadingSystemMessages(messages []chatMessage) []chatMessage {
	var contents []string
	for _, message := range messages {
		content, ok := message.Content.(string)
		if message.Role != "system" || !ok {
			break
		}
		contents = append(contents, content)
	}
	if len(contents) < 2 {
		return messages
	}
	merged := chatMessage{Role: "system", Content: strings.Join(contents, "\n\n")}
	return append([]chatMessage{merged}, messages[len(contents):]...)
}

func (model *Model) chatSystemPromptRole() string {
	if strings.HasPrefix(model.name, "o1-mini") {
		return "user"
	}
	return "system"
}

func (model *Model) chatFinishReason(reason string) ai.FinishReason {
	if normalized, exists := model.chatCompatibility.FinishReasons[reason]; exists {
		return normalized
	}
	return map[string]ai.FinishReason{
		"": ai.FinishReasonStop, "stop": ai.FinishReasonStop, "length": ai.FinishReasonLength,
		"content_filter": ai.FinishReasonContentFilter,
		"tool_calls":     ai.FinishReasonToolCall, "function_call": ai.FinishReasonToolCall,
	}[reason]
}

func contentString(content any) (string, error) {
	if s, ok := content.(string); ok {
		return s, nil
	}
	b, err := json.Marshal(content)
	if err != nil {
		return "", fmt.Errorf("openai: marshal tool return: %w", err)
	}
	return string(b), nil
}

func (model *Model) convertUserPrompt(
	ctx context.Context, p ai.UserPromptPart, cache ChatPromptCache,
) (chatMessage, error) {
	if len(p.Contents) == 0 {
		return chatMessage{Role: "user", Content: p.Content}, nil
	}
	parts := make([]contentPart, 0, len(p.Contents))
	for _, c := range p.Contents {
		switch item := c.(type) {
		case ai.CachePoint:
			ttl, err := item.ResolvedTTL()
			if err != nil {
				return chatMessage{}, err
			}
			if cache.ExplicitMarkerStyle == "" {
				continue
			}
			if len(parts) == 0 {
				parts = append(parts, contentPart{Type: "text", leadingCachePoint: true})
			}
			switch cache.ExplicitMarkerStyle {
			case ChatPromptCacheMarkerBreakpoint:
				parts[len(parts)-1].PromptCacheBreakpoint = &openAIPromptCacheBreakpoint{Mode: "explicit"}
			case ChatPromptCacheMarkerControl:
				parts[len(parts)-1].CacheControl = newChatCacheControl(string(ttl), cache.IncludeTTL)
			default:
				return chatMessage{}, fmt.Errorf(
					"openai: invalid chat prompt cache marker style %q", cache.ExplicitMarkerStyle,
				)
			}
		case ai.TextContent:
			parts = append(parts, contentPart{Type: "text", Text: item.Text})
		case ai.ImageURL:
			if err := item.ForceDownload.Validate(); err != nil {
				return chatMessage{}, err
			}
			location := item.URL
			if item.ForceDownload != ai.FileDownloadNever {
				downloaded, err := downloadFileContent(
					ctx, item.URL, item.ResolvedMediaType, item.ForceDownload,
				)
				if err != nil {
					return chatMessage{}, err
				}
				location = downloaded.dataURI
			}
			parts = append(parts, contentPart{
				Type: "image_url", ImageURL: &imageURL{URL: location, Detail: chatImageDetail(item.VendorMetadata)},
			})
		case ai.VideoURL:
			if !model.chatCompatibility.VideoInput {
				return chatMessage{}, fmt.Errorf("%s: Chat Completions does not support video URL input", model.providerName)
			}
			if err := item.ForceDownload.Validate(); err != nil {
				return chatMessage{}, err
			}
			location := item.URL
			if item.ForceDownload != ai.FileDownloadNever {
				if item.IsYouTube() {
					return chatMessage{}, fmt.Errorf("%s: downloading YouTube videos is not supported", model.providerName)
				}
				downloaded, err := downloadFileContent(
					ctx, item.URL, item.ResolvedMediaType, item.ForceDownload,
				)
				if err != nil {
					return chatMessage{}, err
				}
				location = downloaded.dataURI
			}
			parts = append(parts, contentPart{Type: "video_url", VideoURL: &videoURL{URL: location}})
		case ai.AudioURL:
			downloaded, err := downloadFileContent(ctx, item.URL, item.ResolvedMediaType, item.ForceDownload)
			if err != nil {
				return chatMessage{}, err
			}
			audioPart, err := model.chatAudioPart(downloaded.dataURI, downloaded.mediaType)
			if err != nil {
				return chatMessage{}, err
			}
			parts = append(parts, audioPart)
		case ai.DocumentURL:
			if err := item.ForceDownload.Validate(); err != nil {
				return chatMessage{}, err
			}
			mediaType, err := item.ResolvedMediaType()
			if err != nil {
				return chatMessage{}, err
			}
			if item.ForceDownload == ai.FileDownloadNever && model.chatCompatibility.FileURLInput {
				extension, err := fileExtension(mediaType)
				if err != nil {
					return chatMessage{}, err
				}
				parts = append(parts, contentPart{
					Type: "file", File: &chatFile{FileData: item.URL, Filename: "filename." + extension},
				})
				continue
			}
			downloaded, err := downloadFileContent(ctx, item.URL, item.ResolvedMediaType, item.ForceDownload)
			if err != nil {
				return chatMessage{}, err
			}
			documentPart, err := model.chatDocumentPart(
				downloaded.data, downloaded.dataURI, downloaded.mediaType, item.ResolvedIdentifier(),
			)
			if err != nil {
				return chatMessage{}, err
			}
			parts = append(parts, documentPart)
		case ai.UploadedFile:
			if item.ProviderName != model.providerName {
				return chatMessage{}, fmt.Errorf(
					"%s: uploaded file %q belongs to provider %q", model.providerName, item.FileID, item.ProviderName,
				)
			}
			if isImageMediaType(item.MediaType) {
				return chatMessage{}, fmt.Errorf(
					"%s: referencing uploaded images by file ID is not supported by Chat Completions", model.providerName,
				)
			}
			parts = append(parts, contentPart{Type: "file", File: &chatFile{FileID: item.FileID}})
		case ai.BinaryContent:
			location := fmt.Sprintf("data:%s;base64,%s", item.MediaType, base64.StdEncoding.EncodeToString(item.Data))
			switch {
			case isImageMediaType(item.MediaType):
				parts = append(parts, contentPart{
					Type: "image_url", ImageURL: &imageURL{
						URL: location, Detail: chatImageDetail(item.VendorMetadata),
					},
				})
			case isAudioMediaType(item.MediaType):
				audioPart, err := model.chatAudioPart(location, item.MediaType)
				if err != nil {
					return chatMessage{}, err
				}
				parts = append(parts, audioPart)
			case isVideoMediaType(item.MediaType):
				if !model.chatCompatibility.VideoInput {
					return chatMessage{}, fmt.Errorf(
						"%s: Chat Completions does not support inline video input", model.providerName,
					)
				}
				parts = append(parts, contentPart{Type: "video_url", VideoURL: &videoURL{URL: location}})
			case hasYAMLSuffix(item.MediaType) && fileExtensions[strings.ToLower(item.MediaType)] == "":
				parts = append(parts, inlinedTextFilePart(item.Data, item.MediaType, item.ResolvedIdentifier()))
			default:
				if !isTextLikeMediaType(item.MediaType) {
					if _, err := fileExtension(item.MediaType); err != nil {
						return chatMessage{}, err
					}
				}
				documentPart, err := model.chatDocumentPart(
					item.Data, location, item.MediaType, item.ResolvedIdentifier(),
				)
				if err != nil {
					return chatMessage{}, err
				}
				parts = append(parts, documentPart)
			}
		default:
			return chatMessage{}, fmt.Errorf("openai: unknown user content type %T", c)
		}
	}
	return chatMessage{Role: "user", Content: parts}, nil
}

func toolCallProviderDetails(extraContent any) map[string]any {
	if extraContent == nil {
		return nil
	}
	if content, ok := extraContent.(map[string]any); ok && len(content) == 0 {
		return nil
	}
	return map[string]any{"extra_content": extraContent}
}
