package openai

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/images"
	"github.com/Kludex/pydantic-ai-go/ai/internal/download"
	"github.com/Kludex/pydantic-ai-go/ai/internal/inlinesystem"
)

// ResponsesModel calls the OpenAI Responses API, the successor to Chat
// Completions. Create one with NewResponsesModel.
type ResponsesModel struct {
	name                   string
	providerName           string
	apiKey                 string
	baseURL                string
	httpClient             *http.Client
	providerHeaders        http.Header
	providerQuery          url.Values
	prepareRequest         RequestPreparationFunc
	strictToolSupport      bool
	deferredToolSupport    bool
	defaultSettings        ai.ModelSettings
	background             *bool
	backgroundPollInterval time.Duration
	phaseSupport           *bool
	codeExecutionOutputs   bool
	fileSearchResults      bool
	chatCompatibility      ChatCompatibility
	contextWindow          int
}

// NewResponsesModel creates a ResponsesModel for the named OpenAI model.
// It accepts the same options as NewModel.
func NewResponsesModel(name string, opts ...Option) *ResponsesModel {
	m := NewModel(name, opts...)
	var phaseSupport *bool
	if m.responsesPhaseSupport != nil {
		enabled := *m.responsesPhaseSupport
		phaseSupport = &enabled
	}
	return &ResponsesModel{
		name: m.name, providerName: m.providerName, apiKey: m.apiKey,
		baseURL: m.baseURL, httpClient: m.httpClient,
		providerHeaders: m.providerHeaders.Clone(), providerQuery: cloneURLValues(m.providerQuery),
		prepareRequest: m.prepareRequest, strictToolSupport: m.strictToolSupport,
		deferredToolSupport: m.deferredToolSupport, defaultSettings: m.defaultSettings,
		background: m.background, backgroundPollInterval: m.backgroundPollInterval,
		phaseSupport:         phaseSupport,
		codeExecutionOutputs: m.responsesCodeExecutionOutputs,
		fileSearchResults:    m.responsesFileSearchResults,
		chatCompatibility:    m.chatCompatibility,
		contextWindow:        m.contextWindow,
	}
}

// Name returns the model name.
func (m *ResponsesModel) Name() string { return m.name }

// SupportsNativeTool reports Responses native-tool support.
func (m *ResponsesModel) SupportsNativeTool(tool ai.NativeTool) bool {
	if err := ai.ValidateNativeTools([]ai.NativeTool{tool}); err != nil {
		return false
	}
	switch tool := tool.CloneNativeTool().(type) {
	case ai.WebSearchTool:
		return tool.MaxUses == 0 &&
			(m.providerName != "xai" || tool.ExternalWebAccess == nil || *tool.ExternalWebAccess)
	case ai.CodeExecutionTool, ai.FileSearchTool, ai.MCPServerTool:
		return true
	case ai.ImageGenerationTool:
		return m.providerName != "xai"
	case ai.XSearchTool:
		return m.providerName == "xai"
	default:
		return false
	}
}

// ModelProfile reports model behavior and the bundled context window when known.
func (m *ResponsesModel) ModelProfile() ai.ModelProfile {
	profile := ai.ModelProfile{
		DefaultOutputMode:             ai.OutputModeTool,
		SupportsImageOutput:           true,
		SupportsToolAvailabilityDelta: m.deferredToolSupport,
		ContextWindow:                 m.contextWindow,
		RejectsUnpairedToolCalls:      m.providerName == "openai",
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

// SupportsToolAvailabilityDelta reports whether this request enables hosted tool search.
func (m *ResponsesModel) SupportsToolAvailabilityDelta(params ai.ModelRequestParams) bool {
	if !m.deferredToolSupport || len(params.DeferredTools) == 0 {
		return false
	}
	for _, tool := range params.Tools {
		if tool.ToolKind == ai.ToolPartKindToolSearch {
			return true
		}
	}
	return false
}

// ContextWindow returns the bundled context window. Zero means unknown.
func (m *ResponsesModel) ContextWindow() int { return m.contextWindow }

// ProviderName returns the durable provider identity.
func (m *ResponsesModel) ProviderName() string { return m.providerName }

// ProviderURL returns the configured provider API URL.
func (m *ResponsesModel) ProviderURL() string { return m.baseURL }

// DefaultModelSettings returns this model's request defaults.
func (m *ResponsesModel) DefaultModelSettings() ai.ModelSettings { return m.defaultSettings.Clone() }

// PromptCacheRetention reports extended OpenAI prompt-cache retention.
func (m *ResponsesModel) PromptCacheRetention(settings ai.ModelSettings) (time.Duration, bool) {
	return cacheRetention(settings, m.ModelProfile())
}

// Request implements ai.Model.
func (m *ResponsesModel) Request(ctx context.Context, msgs []ai.ModelMessage, params ai.ModelRequestParams) (*ai.ModelResponse, error) {
	if responseID, ok := suspendedResponsesID(msgs, m.providerName); ok {
		_, responseSettings, err := extractResponsesSettings(params.Settings)
		if err != nil {
			return nil, err
		}
		return m.retrieveResponse(
			ctx, responseID, params.Settings.ExtraHeaders, responseSettings.IncludeRawAnnotations,
		)
	}
	ai.WarnUnsupportedSettings(ctx, m, params, ai.SettingStopSequences)
	payload, err := m.buildResponsesPayload(ctx, msgs, params, true)
	if err != nil {
		return nil, err
	}
	body, err := marshalRequest(payload, payload.ExtraBody)
	if err != nil {
		return nil, fmt.Errorf("openai: marshal request: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, m.baseURL+"/responses", bytes.NewReader(body))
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
		if response := (&Model{
			name: m.name, providerName: m.providerName, baseURL: m.baseURL,
		}).azureContentFilterResponse(resp.StatusCode, data); response != nil {
			return response, nil
		}
		return nil, &APIError{StatusCode: resp.StatusCode, Body: string(data), ProviderName: m.providerName}
	}
	response, err := parseResponsesResponse(data, payload.IncludeRawAnnotations, m.providerName)
	if response != nil {
		setResponsesProvider(response, m.providerName, m.baseURL)
	}
	return response, err
}

// CountTokens counts input tokens through the Responses input_tokens endpoint.
func (m *ResponsesModel) CountTokens(
	ctx context.Context, messages []ai.ModelMessage, params ai.ModelRequestParams,
) (ai.Usage, error) {
	if len(messages) == 0 {
		return ai.Usage{}, fmt.Errorf("openai: cannot count tokens without messages")
	}
	payload, err := m.buildResponsesPayload(ctx, messages, params, true)
	if err != nil {
		return ai.Usage{}, err
	}
	countPayload := struct {
		Model             string              `json:"model"`
		Instructions      string              `json:"instructions,omitempty"`
		Input             []responsesInput    `json:"input"`
		Tools             []responsesTool     `json:"tools,omitempty"`
		ToolChoice        any                 `json:"tool_choice,omitempty"`
		ParallelToolCalls *bool               `json:"parallel_tool_calls,omitempty"`
		Reasoning         *responsesReasoning `json:"reasoning,omitempty"`
	}{
		Model: payload.Model, Instructions: payload.Instructions, Input: payload.Input,
		Tools: payload.Tools, ToolChoice: payload.ToolChoice, ParallelToolCalls: payload.ParallelToolCalls,
		Reasoning: payload.Reasoning,
	}
	body, err := marshalRequest(countPayload, payload.ExtraBody)
	if err != nil {
		return ai.Usage{}, fmt.Errorf("openai: marshal token count request: %w", err)
	}
	req, err := http.NewRequestWithContext(
		ctx, http.MethodPost, m.baseURL+"/responses/input_tokens", bytes.NewReader(body),
	)
	if err != nil {
		return ai.Usage{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	if err := m.configureRequest(req, params.Settings.ExtraHeaders); err != nil {
		return ai.Usage{}, err
	}
	resp, err := m.httpClient.Do(req)
	if err != nil {
		return ai.Usage{}, ai.NewModelTransportError(ctx, m, "token count request", err)
	}
	defer func() { _ = resp.Body.Close() }()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return ai.Usage{}, ai.NewModelTransportError(ctx, m, "read token count response", err)
	}
	if resp.StatusCode != http.StatusOK {
		return ai.Usage{}, &APIError{StatusCode: resp.StatusCode, Body: string(data), ProviderName: m.providerName}
	}
	var counted struct {
		InputTokens int `json:"input_tokens"`
	}
	if err := json.Unmarshal(data, &counted); err != nil {
		return ai.Usage{}, &APIError{Body: "decode token count response: " + err.Error(), ProviderName: m.providerName}
	}
	return ai.Usage{InputTokens: counted.InputTokens}, nil
}

// CompactMessages calls the stateless Responses compaction endpoint.
func (m *ResponsesModel) CompactMessages(
	ctx context.Context, messages []ai.ModelMessage, params ai.ModelRequestParams,
) (*ai.ModelResponse, error) {
	payload, err := m.buildResponsesPayload(ctx, messages, params, false)
	if err != nil {
		return nil, err
	}
	body, _ := json.Marshal(struct {
		Model        string           `json:"model"`
		Instructions string           `json:"instructions,omitempty"`
		Input        []responsesInput `json:"input"`
	}{Model: payload.Model, Instructions: payload.Instructions, Input: payload.Input}) // The closed payload is JSON-safe.
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, m.baseURL+"/responses/compact", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if err := m.configureRequest(req, params.Settings.ExtraHeaders); err != nil {
		return nil, err
	}
	resp, err := m.httpClient.Do(req)
	if err != nil {
		return nil, ai.NewModelTransportError(ctx, m, "compact request", err)
	}
	defer func() { _ = resp.Body.Close() }()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, ai.NewModelTransportError(ctx, m, "read compaction response", err)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, &APIError{StatusCode: resp.StatusCode, Body: string(data), ProviderName: m.providerName}
	}
	compacted, err := parseResponsesResponse(data, false, m.providerName)
	if err != nil {
		return nil, err
	}
	if len(compacted.Parts) == 0 {
		return nil, fmt.Errorf("openai: compaction response contained no output")
	}
	part, ok := compacted.Parts[len(compacted.Parts)-1].(ai.CompactionPart)
	if !ok {
		return nil, fmt.Errorf("openai: last compaction response item has type %T", compacted.Parts[len(compacted.Parts)-1])
	}
	part.ProviderDetails = map[string]any{ai.StandingPromptPlantedKey: true}
	compacted.Parts[len(compacted.Parts)-1] = part
	setResponsesProvider(compacted, m.providerName, m.baseURL)
	return compacted, nil
}

// ContinuationDelay implements ai.ModelContinuationDelayer.
func (m *ResponsesModel) ContinuationDelay(response ai.ModelResponse) time.Duration {
	if response.State == ai.ModelResponseStateSuspended && providerBool(response.ProviderDetails, "background") {
		return m.backgroundPollInterval
	}
	return 0
}

// CancelSuspendedResponse implements ai.SuspendedResponseCanceler.
func (m *ResponsesModel) CancelSuspendedResponse(ctx context.Context, response ai.ModelResponse) error {
	if response.ProviderName != m.providerName || response.ProviderResponseID == "" ||
		!providerBool(response.ProviderDetails, "background") {
		return nil
	}
	req, err := http.NewRequestWithContext(
		ctx, http.MethodPost,
		m.baseURL+"/responses/"+url.PathEscape(response.ProviderResponseID)+"/cancel", nil,
	)
	if err != nil {
		return err
	}
	if err := m.configureRequest(req, nil); err != nil {
		return err
	}
	resp, err := m.httpClient.Do(req)
	if err != nil {
		return ai.NewModelTransportError(ctx, m, "cancel background response", err)
	}
	defer func() { _ = resp.Body.Close() }()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return ai.NewModelTransportError(ctx, m, "read cancel response", err)
	}
	if resp.StatusCode != http.StatusOK {
		return &APIError{StatusCode: resp.StatusCode, Body: string(data), ProviderName: m.providerName}
	}
	return nil
}

func (m *ResponsesModel) retrieveResponse(
	ctx context.Context, responseID string, headers map[string]string, includeRawAnnotations bool,
) (*ai.ModelResponse, error) {
	req, err := http.NewRequestWithContext(
		ctx, http.MethodGet, m.baseURL+"/responses/"+url.PathEscape(responseID), nil,
	)
	if err != nil {
		return nil, err
	}
	if err := m.configureRequest(req, headers); err != nil {
		return nil, err
	}
	resp, err := m.httpClient.Do(req)
	if err != nil {
		return nil, ai.NewModelTransportError(ctx, m, "retrieve background response", err)
	}
	defer func() { _ = resp.Body.Close() }()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, ai.NewModelTransportError(ctx, m, "read response", err)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, &APIError{StatusCode: resp.StatusCode, Body: string(data), ProviderName: m.providerName}
	}
	response, err := parseResponsesResponse(data, includeRawAnnotations, m.providerName)
	if response != nil {
		setResponsesProvider(response, m.providerName, m.baseURL)
	}
	return response, err
}

func suspendedResponsesID(messages []ai.ModelMessage, providerNames ...string) (string, bool) {
	providerName := "openai"
	if len(providerNames) > 0 {
		providerName = providerNames[0]
	}
	if len(messages) == 0 {
		return "", false
	}
	response, ok := messages[len(messages)-1].(ai.ModelResponse)
	if !ok || response.State != ai.ModelResponseStateSuspended || response.ProviderName != providerName ||
		response.ProviderResponseID == "" || !providerBool(response.ProviderDetails, "background") {
		return "", false
	}
	return response.ProviderResponseID, true
}

func providerBool(details map[string]any, key string) bool {
	value, _ := details[key].(bool)
	return value
}

func setResponsesProvider(response *ai.ModelResponse, providerName, providerURL string) {
	response.ProviderName = providerName
	response.ProviderURL = providerURL
	for index, responsePart := range response.Parts {
		switch part := responsePart.(type) {
		case ai.TextPart:
			part.ProviderName = providerName
			response.Parts[index] = part
		case ai.ThinkingPart:
			part.ProviderName = providerName
			response.Parts[index] = part
		case ai.FilePart:
			part.ProviderName = providerName
			response.Parts[index] = part
		case ai.ToolCallPart:
			part.ProviderName = providerName
			response.Parts[index] = part
		case ai.NativeToolCallPart:
			part.ProviderName = providerName
			response.Parts[index] = part
		case ai.NativeToolReturnPart:
			part.ProviderName = providerName
			response.Parts[index] = part
		case ai.CompactionPart:
			part.ProviderName = providerName
			response.Parts[index] = part
		}
	}
}

type responsesRequest struct {
	Model                 string                       `json:"model"`
	Instructions          string                       `json:"instructions,omitempty"`
	Input                 []responsesInput             `json:"input"`
	Tools                 []responsesTool              `json:"tools,omitempty"`
	ToolChoice            any                          `json:"tool_choice,omitempty"`
	ParallelToolCalls     *bool                        `json:"parallel_tool_calls,omitempty"`
	MaxTokens             int                          `json:"max_output_tokens,omitempty"`
	Temperature           *float64                     `json:"temperature,omitempty"`
	TopP                  *float64                     `json:"top_p,omitempty"`
	Stream                bool                         `json:"stream,omitempty"`
	Background            *bool                        `json:"background,omitempty"`
	Reasoning             *responsesReasoning          `json:"reasoning,omitempty"`
	Text                  *responsesText               `json:"text,omitempty"`
	TopLogprobs           *int                         `json:"top_logprobs,omitempty"`
	Include               []string                     `json:"include,omitempty"`
	ServiceTier           ai.ServiceTier               `json:"service_tier,omitempty"`
	PromptCacheKey        string                       `json:"prompt_cache_key,omitempty"`
	SafetyIdentifier      string                       `json:"safety_identifier,omitempty"`
	PromptCacheRetention  PromptCacheRetention         `json:"prompt_cache_retention,omitempty"`
	PromptCacheOptions    *responsesPromptCacheOptions `json:"prompt_cache_options,omitempty"`
	IncludeRawAnnotations bool                         `json:"-"`
	ExtraBody             map[string]any               `json:"-"`
}

type responsesPromptCacheOptions struct {
	PromptCacheOptions
	ComparisonResponseID string `json:"comparison_response_id,omitempty"`
}

type responsesReasoning struct {
	Effort       string         `json:"effort,omitempty"`
	Experimental map[string]any `json:"experimental,omitempty"`
}

type responsesText struct {
	Format    *responsesTextFormat `json:"format,omitempty"`
	Verbosity TextVerbosity        `json:"verbosity,omitempty"`
}

type responsesTextFormat struct {
	Type   string         `json:"type"`
	Name   string         `json:"name"`
	Schema map[string]any `json:"schema"`
	Strict *bool          `json:"strict,omitempty"`
}

type responsesInput struct {
	// message
	Role    string `json:"role,omitempty"`
	Content any    `json:"content,omitempty"`
	// function_call and function_call_output items
	Type             string                      `json:"type,omitempty"`
	ID               string                      `json:"id,omitempty"`
	CallID           any                         `json:"call_id,omitempty"`
	Name             string                      `json:"name,omitempty"`
	Arguments        any                         `json:"arguments,omitempty"`
	Action           json.RawMessage             `json:"action,omitempty"`
	Namespace        string                      `json:"namespace,omitempty"`
	Output           any                         `json:"output,omitempty"`
	Execution        string                      `json:"execution,omitempty"`
	Status           string                      `json:"status,omitempty"`
	Phase            string                      `json:"phase,omitempty"`
	Tools            *[]responsesTool            `json:"tools,omitempty"`
	EncryptedContent string                      `json:"encrypted_content,omitempty"`
	Summary          []responsesReasoningSummary `json:"summary,omitempty"`
	ContainerID      string                      `json:"container_id,omitempty"`
	Code             string                      `json:"code,omitempty"`
	Outputs          any                         `json:"outputs,omitempty"`
	Queries          []string                    `json:"queries,omitempty"`
	ServerLabel      string                      `json:"server_label,omitempty"`
	Raw              map[string]any              `json:"-"`
}

func (i responsesInput) MarshalJSON() ([]byte, error) {
	if i.Raw != nil {
		return json.Marshal(i.Raw)
	}
	type plain responsesInput
	if i.Type != "reasoning" {
		return json.Marshal(plain(i))
	}
	return json.Marshal(struct {
		plain
		Summary []responsesReasoningSummary `json:"summary"`
	}{plain(i), append([]responsesReasoningSummary{}, i.Summary...)})
}

type responsesReasoningSummary struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type responsesInputContent struct {
	Type                  string                       `json:"type"`
	Text                  string                       `json:"text,omitempty"`
	ImageURL              string                       `json:"image_url,omitempty"`
	FileID                string                       `json:"file_id,omitempty"`
	FileURL               string                       `json:"file_url,omitempty"`
	FileData              string                       `json:"file_data,omitempty"`
	AudioURL              string                       `json:"audio_url,omitempty"`
	Filename              string                       `json:"filename,omitempty"`
	Detail                string                       `json:"detail,omitempty"`
	PromptCacheBreakpoint *openAIPromptCacheBreakpoint `json:"prompt_cache_breakpoint,omitempty"`
}

type responsesTool struct {
	Type                     string                          `json:"type"`
	Name                     string                          `json:"name,omitempty"`
	Description              string                          `json:"description,omitempty"`
	Parameters               map[string]any                  `json:"parameters,omitempty"`
	Strict                   *bool                           `json:"strict,omitempty"`
	DeferLoading             bool                            `json:"defer_loading,omitempty"`
	Execution                string                          `json:"execution,omitempty"`
	SearchContextSize        ai.WebSearchContextSize         `json:"search_context_size,omitempty"`
	UserLocation             *responsesWebSearchLocation     `json:"user_location,omitempty"`
	Filters                  *responsesWebSearchFilters      `json:"filters,omitempty"`
	AllowedDomains           []string                        `json:"allowed_domains,omitempty"`
	ExcludedDomains          []string                        `json:"excluded_domains,omitempty"`
	ExternalWebAccess        *bool                           `json:"external_web_access,omitempty"`
	Container                *responsesCodeContainer         `json:"container,omitempty"`
	VectorStoreIDs           []string                        `json:"vector_store_ids,omitempty"`
	CollectionIDs            []string                        `json:"collection_ids,omitempty"`
	MaxNumResults            *int                            `json:"max_num_results,omitempty"`
	Instructions             string                          `json:"instructions,omitempty"`
	RetrievalMode            ai.FileSearchRetrievalMode      `json:"retrieval_mode,omitempty"`
	AllowedXHandles          []string                        `json:"allowed_x_handles,omitempty"`
	ExcludedXHandles         []string                        `json:"excluded_x_handles,omitempty"`
	FromDate                 string                          `json:"from_date,omitempty"`
	ToDate                   string                          `json:"to_date,omitempty"`
	EnableImageUnderstanding bool                            `json:"enable_image_understanding,omitempty"`
	EnableVideoUnderstanding bool                            `json:"enable_video_understanding,omitempty"`
	Action                   ai.ImageGenerationAction        `json:"action,omitempty"`
	Background               ai.ImageGenerationBackground    `json:"background,omitempty"`
	InputFidelity            ai.ImageGenerationInputFidelity `json:"input_fidelity,omitempty"`
	Moderation               ai.ImageGenerationModeration    `json:"moderation,omitempty"`
	Model                    string                          `json:"model,omitempty"`
	OutputCompression        *int                            `json:"output_compression,omitempty"`
	OutputFormat             ai.ImageGenerationOutputFormat  `json:"output_format,omitempty"`
	PartialImages            *int                            `json:"partial_images,omitempty"`
	Quality                  ai.ImageGenerationQuality       `json:"quality,omitempty"`
	Size                     ai.ImageGenerationSize          `json:"size,omitempty"`
	ServerLabel              string                          `json:"server_label,omitempty"`
	ServerURL                string                          `json:"server_url,omitempty"`
	ConnectorID              string                          `json:"connector_id,omitempty"`
	RequireApproval          string                          `json:"require_approval,omitempty"`
	Authorization            string                          `json:"authorization,omitempty"`
	AllowedTools             *[]string                       `json:"allowed_tools,omitempty"`
	ServerDescription        string                          `json:"server_description,omitempty"`
	Headers                  map[string]string               `json:"headers,omitempty"`
	InputSchema              map[string]any                  `json:"input_schema,omitempty"`
	Annotations              map[string]any                  `json:"annotations,omitempty"`
}

type responsesCodeContainer struct {
	Type    string   `json:"type"`
	FileIDs []string `json:"file_ids,omitempty"`
}

type responsesWebSearchLocation struct {
	Type     string `json:"type"`
	City     string `json:"city,omitempty"`
	Country  string `json:"country,omitempty"`
	Region   string `json:"region,omitempty"`
	Timezone string `json:"timezone,omitempty"`
}

type responsesWebSearchFilters struct {
	AllowedDomains []string `json:"allowed_domains,omitempty"`
	BlockedDomains []string `json:"blocked_domains,omitempty"`
}

func prepareResponsesNativeTool(nativeTool ai.NativeTool, providerName string) (responsesTool, bool, error) {
	var webSearch ai.WebSearchTool
	switch tool := nativeTool.(type) {
	case ai.WebSearchTool:
		webSearch = tool
	case *ai.WebSearchTool:
		webSearch = *tool
	case ai.CodeExecutionTool:
		return responsesCodeExecutionTool(tool, providerName), true, nil
	case *ai.CodeExecutionTool:
		return responsesCodeExecutionTool(*tool, providerName), true, nil
	case ai.ImageGenerationTool:
		prepared, err := responsesImageGenerationTool(tool)
		return prepared, true, err
	case *ai.ImageGenerationTool:
		prepared, err := responsesImageGenerationTool(*tool)
		return prepared, true, err
	case ai.FileSearchTool:
		return responsesFileSearchTool(tool, providerName), true, nil
	case *ai.FileSearchTool:
		return responsesFileSearchTool(*tool, providerName), true, nil
	case ai.XSearchTool:
		return responsesXSearchTool(tool, providerName)
	case *ai.XSearchTool:
		return responsesXSearchTool(*tool, providerName)
	case ai.MCPServerTool:
		return responsesMCPServerTool(tool), true, nil
	case *ai.MCPServerTool:
		return responsesMCPServerTool(*tool), true, nil
	default:
		if nativeTool.IsOptional() {
			return responsesTool{}, false, nil
		}
		return responsesTool{}, false, fmt.Errorf("openai: Responses does not support native tool %q", nativeTool.Kind())
	}
	tool := responsesTool{Type: "web_search"}
	if providerName != "xai" {
		contextSize := webSearch.SearchContextSize
		if contextSize == "" {
			contextSize = ai.WebSearchContextMedium
		}
		tool.SearchContextSize = contextSize
	}
	if webSearch.UserLocation != nil {
		tool.UserLocation = &responsesWebSearchLocation{
			Type: "approximate", City: webSearch.UserLocation.City, Country: webSearch.UserLocation.Country,
			Region: webSearch.UserLocation.Region, Timezone: webSearch.UserLocation.Timezone,
		}
	}
	if providerName == "xai" {
		tool.AllowedDomains = slices.Clone(webSearch.AllowedDomains)
		tool.ExcludedDomains = slices.Clone(webSearch.BlockedDomains)
		return tool, true, nil
	}
	if len(webSearch.AllowedDomains) > 0 || len(webSearch.BlockedDomains) > 0 {
		tool.Filters = &responsesWebSearchFilters{
			AllowedDomains: slices.Clone(webSearch.AllowedDomains),
			BlockedDomains: slices.Clone(webSearch.BlockedDomains),
		}
	}
	if webSearch.ExternalWebAccess != nil {
		external := *webSearch.ExternalWebAccess
		tool.ExternalWebAccess = &external
	}
	return tool, true, nil
}

func responsesFileSearchTool(tool ai.FileSearchTool, providerName string) responsesTool {
	prepared := responsesTool{Type: "file_search", VectorStoreIDs: slices.Clone(tool.FileStoreIDs)}
	if providerName == "xai" {
		prepared = responsesTool{
			Type: "collections_search", CollectionIDs: slices.Clone(tool.FileStoreIDs),
			Instructions: tool.Instructions, RetrievalMode: tool.RetrievalMode,
		}
	}
	if tool.MaxNumResults != nil {
		maximum := *tool.MaxNumResults
		prepared.MaxNumResults = &maximum
	}
	return prepared
}

func responsesXSearchTool(tool ai.XSearchTool, providerName string) (responsesTool, bool, error) {
	if providerName != "xai" {
		if tool.Optional {
			return responsesTool{}, false, nil
		}
		return responsesTool{}, false, fmt.Errorf("openai: Responses does not support native tool %q", tool.Kind())
	}
	prepared := responsesTool{
		Type: "x_search", AllowedXHandles: slices.Clone(tool.AllowedXHandles),
		ExcludedXHandles:         slices.Clone(tool.ExcludedXHandles),
		EnableImageUnderstanding: tool.EnableImageUnderstanding,
		EnableVideoUnderstanding: tool.EnableVideoUnderstanding,
	}
	if tool.FromDate != nil {
		prepared.FromDate = tool.FromDate.Format(time.DateOnly)
	}
	if tool.ToDate != nil {
		prepared.ToDate = tool.ToDate.Format(time.DateOnly)
	}
	return prepared, true, nil
}

func responsesMCPServerTool(tool ai.MCPServerTool) responsesTool {
	prepared := responsesTool{
		Type: "mcp", ServerLabel: tool.ID, RequireApproval: "never",
		Authorization: tool.AuthorizationToken, ServerDescription: tool.Description,
	}
	if strings.HasPrefix(tool.URL, "x-openai-connector:") {
		prepared.ConnectorID = strings.TrimPrefix(tool.URL, "x-openai-connector:")
	} else {
		prepared.ServerURL = tool.URL
	}
	if tool.AllowedTools != nil {
		allowed := slices.Clone(tool.AllowedTools)
		prepared.AllowedTools = &allowed
	}
	if len(tool.Headers) > 0 {
		prepared.Headers = make(map[string]string, len(tool.Headers))
		for name, value := range tool.Headers {
			prepared.Headers[name] = value
		}
	}
	return prepared
}

func responsesCodeExecutionTool(tool ai.CodeExecutionTool, providerName string) responsesTool {
	container := &responsesCodeContainer{Type: "auto"}
	for _, file := range tool.Files {
		if file.ProviderName == providerName {
			container.FileIDs = append(container.FileIDs, file.FileID)
		}
	}
	return responsesTool{Type: "code_interpreter", Container: container}
}

func responsesImageGenerationTool(tool ai.ImageGenerationTool) (responsesTool, error) {
	action := tool.Action
	if action == "" {
		action = ai.ImageGenerationActionAuto
	}
	background := tool.Background
	if background == "" {
		background = ai.ImageGenerationBackgroundAuto
	}
	moderation := tool.Moderation
	if moderation == "" {
		moderation = ai.ImageGenerationModerationAuto
	}
	compression := 100
	if tool.OutputCompression != nil {
		compression = *tool.OutputCompression
	}
	outputFormat := tool.OutputFormat
	if outputFormat == "" {
		outputFormat = ai.ImageGenerationOutputPNG
	}
	quality := tool.Quality
	if quality == "" {
		quality = ai.ImageGenerationQualityAuto
	}
	size, err := responsesImageGenerationSize(tool.Size, tool.AspectRatio)
	if err != nil {
		return responsesTool{}, err
	}
	partialImages := tool.PartialImages
	return responsesTool{
		Type: "image_generation", Action: action, Background: background, InputFidelity: tool.InputFidelity,
		Moderation: moderation, Model: tool.Model, OutputCompression: &compression, OutputFormat: outputFormat,
		PartialImages: &partialImages, Quality: quality, Size: size,
	}, nil
}

func responsesImageGenerationSize(size ai.ImageGenerationSize, aspectRatio ai.ImageAspectRatio) (ai.ImageGenerationSize, error) {
	if aspectRatio == "" {
		if size == "" {
			return ai.ImageGenerationSizeAuto, nil
		}
		switch size {
		case ai.ImageGenerationSizeAuto, ai.ImageGenerationSize1024x1024,
			ai.ImageGenerationSize1024x1536, ai.ImageGenerationSize1536x1024:
			return size, nil
		default:
			return "", fmt.Errorf("openai: unsupported image generation size %q", size)
		}
	}
	mapped := map[ai.ImageAspectRatio]ai.ImageGenerationSize{
		ai.ImageAspectRatio1x1: ai.ImageGenerationSize1024x1024,
		ai.ImageAspectRatio2x3: ai.ImageGenerationSize1024x1536,
		ai.ImageAspectRatio3x2: ai.ImageGenerationSize1536x1024,
	}[aspectRatio]
	if mapped == "" {
		return "", fmt.Errorf("openai: unsupported image generation aspect ratio %q", aspectRatio)
	}
	if size != "" && size != ai.ImageGenerationSizeAuto && size != mapped {
		return "", fmt.Errorf("openai: image generation aspect ratio %q conflicts with size %q", aspectRatio, size)
	}
	return mapped, nil
}

func (m *ResponsesModel) buildResponsesPayload(
	ctx context.Context, msgs []ai.ModelMessage, params ai.ModelRequestParams, nativeDeferred bool,
) (*responsesRequest, error) {
	ctx = download.WithRequestBudget(ctx)
	if !openAISupportsInlineSystemPrompts(m.providerName, m.name, m.chatCompatibility) {
		msgs, _ = inlinesystem.Rewrite(msgs)
	}
	params, err := ai.ResolveNativeToolPreferences(m, params)
	if err != nil {
		return nil, err
	}
	translated, err := translateCache(params.Settings, m.ModelProfile())
	if err != nil {
		return nil, err
	}
	settings, promptCache, err := extractPromptCacheSettings(translated)
	if err != nil {
		return nil, err
	}
	settings, responseSettings, err := extractResponsesSettings(settings)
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
	params.Settings = settings
	reasoningEffort, err := openAIThinkingEffortForModel(m.providerName, m.name, params.Settings.Thinking)
	if err != nil {
		return nil, err
	}
	serviceTier, err := openAIServiceTier(params.Settings.ServiceTier)
	if err != nil {
		return nil, err
	}
	req := &responsesRequest{
		Model:                 m.name,
		Instructions:          params.Instructions,
		MaxTokens:             params.Settings.MaxTokens,
		Temperature:           params.Settings.Temperature,
		TopP:                  params.Settings.TopP,
		Background:            m.background,
		TopLogprobs:           params.Settings.TopLogprobs,
		ServiceTier:           serviceTier,
		PromptCacheKey:        promptCache.Key,
		SafetyIdentifier:      safetyIdentifier,
		PromptCacheRetention:  promptCache.Retention,
		Include:               slices.Clone(responseSettings.Include),
		IncludeRawAnnotations: responseSettings.IncludeRawAnnotations,
		ExtraBody:             params.Settings.ExtraBody,
	}
	comparisonID := ""
	if promptCache.Diagnostics && m.providerName == "openai" && supportsOpenAIPromptCache(m.name) {
		for index := len(msgs) - 1; index >= 0; index-- {
			response, ok := msgs[index].(ai.ModelResponse)
			if !ok || response.ProviderName != m.providerName {
				continue
			}
			compacted, _ := response.ProviderDetails["compaction"].(bool)
			if !compacted && strings.HasPrefix(response.ProviderResponseID, "resp_") {
				comparisonID = response.ProviderResponseID
			}
			break
		}
	}
	if promptCache.Options != nil || comparisonID != "" {
		req.PromptCacheOptions = &responsesPromptCacheOptions{ComparisonResponseID: comparisonID}
		if promptCache.Options != nil {
			req.PromptCacheOptions.PromptCacheOptions = *promptCache.Options
		}
	}
	if params.Settings.Logprobs != nil && *params.Settings.Logprobs {
		req.Include = append(req.Include, "message.output_text.logprobs")
	}
	if m.chatCompatibility.ResponsesEncryptedReasoning {
		req.Include = appendResponsesInclude(req.Include, "reasoning.encrypted_content")
	}
	if verbosity != "" {
		req.Text = &responsesText{Verbosity: verbosity}
	}
	persistent := responseSettings.ReasoningDeadline != ""
	if persistent {
		req.Reasoning = persistentReasoning(responseSettings.ReasoningDeadline)
	} else if reasoningEffort != "" {
		req.Reasoning = &responsesReasoning{Effort: reasoningEffort}
	}
	reasoningActive := persistent || (reasoningEffort != "none" &&
		(reasoningEffort != "" || m.chatCompatibility.ReasoningEnabledByDefault ||
			openAIModelReasoningActive(m.name, reasoningEffort)))
	if reasoningActive && !m.chatCompatibility.SamplingWithReasoning {
		req.Temperature = nil
		req.TopP = nil
	}
	var searchTool *ai.ToolDefinition
	for _, tool := range params.Tools {
		if tool.ToolKind == ai.ToolPartKindToolSearch {
			definition := tool
			searchTool = &definition
			break
		}
	}
	if searchTool != nil &&
		(searchTool.ToolSearchStrategy == ai.ToolSearchStrategyBM25 ||
			searchTool.ToolSearchStrategy == ai.ToolSearchStrategyRegex) {
		return nil, fmt.Errorf(
			"openai: tool search strategy %q is not supported; use automatic, keywords, or custom search",
			searchTool.ToolSearchStrategy,
		)
	}
	activeToolSearch := searchTool != nil && nativeDeferred && m.deferredToolSupport && len(params.DeferredTools) > 0
	clientToolSearch := activeToolSearch &&
		(searchTool.ToolSearchStrategy == ai.ToolSearchStrategyKeywords ||
			searchTool.ToolSearchStrategy == ai.ToolSearchStrategyCustom)
	serverToolSearch := activeToolSearch && !clientToolSearch
	for _, nativeTool := range params.NativeTools {
		tool, include, err := prepareResponsesNativeTool(nativeTool, m.providerName)
		if err != nil {
			return nil, err
		}
		if include {
			req.Tools = append(req.Tools, tool)
			if tool.Type == "code_interpreter" && m.codeExecutionOutputs {
				req.Include = appendResponsesInclude(req.Include, "code_interpreter_call.outputs")
			}
			if tool.Type == "file_search" && m.fileSearchResults {
				req.Include = appendResponsesInclude(req.Include, "file_search_call.results")
			}
			if xSearch, ok := nativeTool.CloneNativeTool().(ai.XSearchTool); ok && xSearch.IncludeOutput {
				req.Include = appendResponsesInclude(req.Include, "x_search_call.outputs")
			}
		}
	}
	deferred := make(map[string]ai.ToolDefinition, len(params.DeferredTools))
	if activeToolSearch {
		for _, tool := range params.DeferredTools {
			deferred[tool.Name] = tool
		}
	}
	// The ChatGPT and Codex backends reject explicit prompt cache breakpoints.
	promptCacheBreakpoints := supportsOpenAIPromptCache(m.name) &&
		m.providerName != "openai-codex" && m.providerName != "openai-chatgpt"
	systemRole := "system"
	if m.chatCompatibility.DeveloperSystemPrompts {
		systemRole = "developer"
	}
	converter := responsesMessageConverter{
		ctx:                       ctx,
		providerName:              m.providerName,
		clientToolSearch:          activeToolSearch,
		serverToolSearch:          serverToolSearch,
		deferred:                  deferred,
		rendered:                  make(map[string]struct{}),
		strictSupport:             m.strictToolSupport,
		phaseSupport:              responsesPhaseSupported(m.name, m.phaseSupport),
		promptCacheBreakpoints:    promptCacheBreakpoints,
		audioInput:                responsesAudioInputSupported(m.name),
		responsesReasoningContent: m.chatCompatibility.ResponsesReasoningContent,
		storeDisabled:             params.Settings.ExtraBody["store"] == false,
		persistent:                persistent,
		systemRole:                systemRole,
	}
	for _, msg := range trimOpenAICompactionMessages(msgs, m.providerName, params.Instructions) {
		items, err := converter.convert(msg)
		if err != nil {
			return nil, err
		}
		req.Input = append(req.Input, items...)
	}
	if promptCache.Instructions && promptCacheBreakpoints &&
		params.Settings.ExtraBody["previous_response_id"] == nil && params.Settings.ExtraBody["conversation"] == nil {
		parts, static, eligible := cacheableInstructions(msgs, params)
		for _, message := range msgs {
			if response, ok := message.(ai.ModelResponse); ok {
				for _, part := range response.Parts {
					if compaction, ok := part.(ai.CompactionPart); ok &&
						(compaction.ProviderName == "" || compaction.ProviderName == m.providerName) {
						eligible = false
					}
				}
			}
		}
		standing := 0
		for standing < len(req.Input) && req.Input[standing].Role == "system" && req.Input[standing].Type == "" {
			standing++
		}
		if target := standing + static - 1; eligible && target >= 0 {
			instructions := make([]responsesInput, len(parts))
			for index, part := range parts {
				instructions[index] = responsesInput{Role: "system", Content: part.Content}
			}
			req.Input = slices.Concat(req.Input[:standing], instructions, req.Input[standing:])
			req.Instructions = ""
			if content, ok := req.Input[target].Content.(string); ok {
				req.Input[target].Content = []responsesInputContent{{
					Type: "input_text", Text: content,
					PromptCacheBreakpoint: &openAIPromptCacheBreakpoint{Mode: "explicit"},
				}}
			}
		}
	}
	for index := 0; index < len(req.Input); index++ {
		content, ok := req.Input[index].Content.([]responsesInputContent)
		if req.Input[index].Role != "user" || !ok || len(content) == 0 ||
			content[0].Type != "input_text" || content[0].Text != "" || content[0].PromptCacheBreakpoint == nil {
			continue
		}
		attached := false
		for previous := index - 1; previous >= 0 && !attached; previous-- {
			item := &req.Input[previous]
			if item.Role == "assistant" {
				continue
			}
			body := &item.Content
			if item.Type == "function_call_output" {
				body = &item.Output
			}
			switch value := (*body).(type) {
			case string:
				if value != "" {
					*body = []responsesInputContent{{Type: "input_text", Text: value, PromptCacheBreakpoint: content[0].PromptCacheBreakpoint}}
					attached = true
				}
			case []responsesInputContent:
				if len(value) > 0 {
					value[len(value)-1].PromptCacheBreakpoint = content[0].PromptCacheBreakpoint
					attached = true
				}
			}
		}
		if !attached {
			return nil, fmt.Errorf("openai: cache point must follow user content")
		}
		if len(content) == 1 {
			req.Input = slices.Delete(req.Input, index, index+1)
			index--
		} else {
			req.Input[index].Content = content[1:]
		}
	}
	hasPromptCacheBreakpoint := false
	for _, item := range req.Input {
		body := item.Content
		if item.Type == "function_call_output" {
			body = item.Output
		}
		if content, ok := body.([]responsesInputContent); ok {
			for _, part := range content {
				hasPromptCacheBreakpoint = hasPromptCacheBreakpoint || part.PromptCacheBreakpoint != nil
			}
		}
	}
	keepImplicitCacheWithoutBreakpoints(&promptCache, hasPromptCacheBreakpoint)
	if promptCache.Options != nil {
		if req.PromptCacheOptions == nil { // pragma: no cover - options initialize this request field above.
			req.PromptCacheOptions = &responsesPromptCacheOptions{}
		}
		req.PromptCacheOptions.PromptCacheOptions = *promptCache.Options
	}
	for _, tool := range params.Tools {
		if activeToolSearch && (tool.ToolKind == ai.ToolPartKindToolSearch || tool.DeferLoading) {
			continue
		}
		converted, err := prepareResponsesFunctionTool(tool, m.strictToolSupport)
		if err != nil {
			return nil, err
		}
		req.Tools = append(req.Tools, converted)
	}
	if activeToolSearch {
		for _, tool := range params.DeferredTools {
			converted, err := prepareResponsesFunctionTool(tool, m.strictToolSupport)
			if err != nil {
				return nil, err
			}
			converted.DeferLoading = true
			req.Tools = append(req.Tools, converted)
		}
	}
	if params.OutputTool != nil {
		converted, err := prepareResponsesFunctionTool(*params.OutputTool, m.strictToolSupport)
		if err != nil {
			return nil, err
		}
		req.Tools = append(req.Tools, converted)
		if !params.AllowText {
			if m.chatCompatibility.DisableRequiredToolChoice || museOnOpenAIProvider(m.providerName, m.name) ||
				(m.chatCompatibility.DisableForcedToolChoiceWithThinking && reasoningActive) {
				req.ToolChoice = "auto"
			} else {
				req.ToolChoice = "required"
			}
		}
	}
	if clientToolSearch {
		schema, _, err := prepareOpenAITool(*searchTool, m.strictToolSupport)
		if err != nil {
			return nil, err
		}
		req.Tools = append(req.Tools, responsesTool{
			Type: "tool_search", Description: searchTool.Description, Parameters: schema, Execution: "client",
		})
	} else if serverToolSearch {
		req.Tools = append(req.Tools, responsesTool{Type: "tool_search"})
	}
	if persistent {
		req.Tools = append(req.Tools, responsesTool{Type: "clock"})
	}
	if len(req.Tools) > 0 {
		req.ParallelToolCalls = params.Settings.ParallelToolCalls
	}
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
		req.Text = &responsesText{Format: &responsesTextFormat{
			Type: "json_schema", Name: "final_result", Schema: schema, Strict: strictFlag,
		}, Verbosity: verbosity}
	}
	return req, nil
}

func appendResponsesInclude(included []string, value string) []string {
	if slices.Contains(included, value) {
		return included
	}
	return append(included, value)
}

type incompleteDetails struct {
	Reason string `json:"reason"`
}

type responsesResponse struct {
	ID                     string             `json:"id"`
	Model                  string             `json:"model"`
	CreatedAt              float64            `json:"created_at"`
	Status                 string             `json:"status"`
	Background             bool               `json:"background"`
	PromptCacheDiagnostics map[string]any     `json:"prompt_cache_diagnostics"`
	InputTransformations   []map[string]any   `json:"input_transformations"`
	ServiceTier            string             `json:"service_tier"`
	IncompleteDetails      *incompleteDetails `json:"incomplete_details"`
	Error                  *struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
	Output    []responsesOutputItem `json:"output"`
	Citations []string              `json:"citations"`
	Usage     responsesUsage        `json:"usage"`
	ToolUsage struct {
		WebSearch struct {
			NumRequests *int `json:"num_requests"`
		} `json:"web_search"`
	} `json:"tool_usage"`
}

type responsesOutputItem struct {
	ID      string `json:"id"`
	Type    string `json:"type"`
	Content []struct {
		Type        string           `json:"type"`
		Text        string           `json:"text"`
		Refusal     string           `json:"refusal"`
		Logprobs    []map[string]any `json:"logprobs"`
		Annotations []map[string]any `json:"annotations"`
	} `json:"content"`
	CallID           *string          `json:"call_id"`
	Name             string           `json:"name"`
	Arguments        json.RawMessage  `json:"arguments"`
	Action           json.RawMessage  `json:"action"`
	Namespace        string           `json:"namespace"`
	Execution        string           `json:"execution"`
	Status           string           `json:"status"`
	Phase            string           `json:"phase"`
	Tools            []map[string]any `json:"tools"`
	EncryptedContent string           `json:"encrypted_content"`
	ContainerID      string           `json:"container_id"`
	Code             string           `json:"code"`
	Background       string           `json:"background"`
	Quality          string           `json:"quality"`
	Size             string           `json:"size"`
	RevisedPrompt    string           `json:"revised_prompt"`
	OutputFormat     string           `json:"output_format"`
	Result           string           `json:"result"`
	Queries          []string         `json:"queries"`
	Results          []map[string]any `json:"results"`
	ServerLabel      string           `json:"server_label"`
	Error            any              `json:"error"`
	Output           any              `json:"output"`
	Outputs          []struct {
		Type string `json:"type"`
		Logs string `json:"logs"`
		URL  string `json:"url"`
	} `json:"outputs"`
	Summary []struct {
		Text string `json:"text"`
	} `json:"summary"`
	raw json.RawMessage
}

func (item *responsesOutputItem) UnmarshalJSON(data []byte) error {
	type plain responsesOutputItem
	if err := json.Unmarshal(data, (*plain)(item)); err != nil {
		return err
	}
	item.raw = slices.Clone(data)
	return nil
}

type responsesUsage struct {
	InputTokens         int      `json:"input_tokens"`
	OutputTokens        int      `json:"output_tokens"`
	ServerSideToolsUsed []string `json:"server_side_tools_used"`
	InputTokensDetails  struct {
		CachedTokens     int `json:"cached_tokens"`
		CacheWriteTokens int `json:"cache_write_tokens"`
	} `json:"input_tokens_details"`
	OutputTokensDetails struct {
		ReasoningTokens int `json:"reasoning_tokens"`
	} `json:"output_tokens_details"`
}

func (u responsesUsage) usage() ai.Usage {
	details := map[string]int{"reasoning_tokens": u.OutputTokensDetails.ReasoningTokens}
	for _, tool := range u.ServerSideToolsUsed {
		details["server_side_tools_"+tool]++
	}
	return ai.Usage{
		Requests: 1, InputTokens: u.InputTokens, OutputTokens: u.OutputTokens,
		CacheWriteTokens: u.InputTokensDetails.CacheWriteTokens,
		CacheReadTokens:  u.InputTokensDetails.CachedTokens,
		ReasoningTokens:  u.OutputTokensDetails.ReasoningTokens,
		Details:          details,
	}
}

func (response responsesResponse) usage() ai.Usage {
	usage := response.Usage.usage()
	if response.Status == "queued" || response.Status == "in_progress" {
		return usage
	}
	searches := 0
	if count := response.ToolUsage.WebSearch.NumRequests; count != nil {
		searches = *count
	} else {
		for _, item := range response.Output {
			var action struct {
				Type string `json:"type"`
			}
			if item.Type == "web_search_call" && json.Unmarshal(item.Action, &action) == nil && action.Type == "search" {
				searches++
			}
		}
	}
	if searches > 0 {
		usage.Details["web_search_requests"] = searches
	}
	return usage
}

func responsesPhaseSupported(modelName string, override *bool) bool {
	if override != nil {
		return *override
	}
	modelName = strings.TrimPrefix(strings.ToLower(modelName), "openai.")
	return strings.HasPrefix(modelName, "gpt-5.3-codex") || strings.HasPrefix(modelName, "gpt-5.4") ||
		strings.HasPrefix(modelName, "gpt-5.5") || strings.HasPrefix(modelName, "gpt-5.6") ||
		openAIIsGPT6Model(modelName)
}

func openAIResponsesFinishReason(reason string) ai.FinishReason {
	return map[string]ai.FinishReason{
		"completed":                   ai.FinishReasonStop,
		"max_output_tokens":           ai.FinishReasonLength,
		"reasoning_deadline_exceeded": ai.FinishReasonLength,
		"content_filter":              ai.FinishReasonContentFilter,
		"cancelled":                   ai.FinishReasonError,
		"failed":                      ai.FinishReasonError,
	}[reason]
}

// Keep Responses audio input on its own model prefix list, apart from GPT-6.3's other traits.
func responsesAudioInputSupported(modelName string) bool {
	return strings.HasPrefix(modelName, "gpt-6.3-astra")
}

func openAIResponsesState(status string, background bool) ai.ModelResponseState {
	switch status {
	case "queued", "in_progress":
		if background {
			return ai.ModelResponseStateSuspended
		}
		return ai.ModelResponseStateIncomplete
	default:
		return ai.ModelResponseStateComplete
	}
}

func (response responsesResponse) metadata() (string, map[string]any, time.Time, ai.ModelResponseState) {
	status, details := response.Status, response.IncompleteDetails
	createdAt, background := response.CreatedAt, response.Background
	rawFinishReason := status
	if details != nil {
		rawFinishReason = details.Reason
	}
	providerDetails := map[string]any{}
	if rawFinishReason != "" {
		providerDetails["finish_reason"] = rawFinishReason
	}
	var timestamp time.Time
	if createdAt != 0 {
		seconds, fraction := math.Modf(createdAt)
		timestamp = time.Unix(int64(seconds), int64(fraction*float64(time.Second))).UTC()
		providerDetails["timestamp"] = timestamp
	}
	if background {
		providerDetails["background"] = true
	}
	if response.ServiceTier != "" {
		providerDetails["service_tier"] = response.ServiceTier
	}
	if response.PromptCacheDiagnostics != nil {
		providerDetails["prompt_cache_diagnostics"] = response.PromptCacheDiagnostics
	}
	if len(response.InputTransformations) > 0 {
		providerDetails["input_transformations"] = slices.Clone(response.InputTransformations)
	}
	if len(providerDetails) == 0 {
		providerDetails = nil
	}
	return rawFinishReason, providerDetails, timestamp, openAIResponsesState(status, background)
}

func parseResponsesResponse(data []byte, includeRawAnnotations bool, providerName string) (*ai.ModelResponse, error) {
	var rr responsesResponse
	if !utf8.Valid(data) {
		return nil, &APIError{Body: "response is not valid UTF-8", ProviderName: providerName}
	}
	if err := json.Unmarshal(data, &rr); err != nil {
		return nil, &APIError{Body: "decode response: " + err.Error(), ProviderName: providerName}
	}
	if rr.Error != nil {
		body := rr.Error.Message
		if rr.Error.Code != "" {
			body = rr.Error.Code + ": " + body
		}
		return nil, &APIError{Body: body, ProviderName: providerName}
	}
	if rr.Status == "failed" {
		return nil, &APIError{Body: "Responses API reported a failed response", ProviderName: providerName}
	}
	return modelResponseFromResponses(rr, includeRawAnnotations)
}

func responsesCodeExecutionParts(
	item responsesOutputItem, timestamp time.Time,
) (ai.NativeToolCallPart, []ai.FilePart, ai.NativeToolReturnPart, error) {
	args, _ := json.Marshal(struct {
		ContainerID string `json:"container_id"`
		Code        string `json:"code"`
	}{ContainerID: item.ContainerID, Code: item.Code})
	content := map[string]any{"status": item.Status}
	logs := make([]string, 0)
	files := make([]ai.FilePart, 0)
	for _, output := range item.Outputs {
		switch output.Type {
		case "logs":
			logs = append(logs, output.Logs)
		case "image":
			binary, err := responsesDataURI(output.URL)
			if err != nil {
				return ai.NativeToolCallPart{}, nil, ai.NativeToolReturnPart{}, err
			}
			files = append(files, ai.FilePart{Content: binary, ID: item.ID, ProviderName: "openai"})
		default:
			return ai.NativeToolCallPart{}, nil, ai.NativeToolReturnPart{}, fmt.Errorf(
				"openai: unknown code interpreter output type %q", output.Type,
			)
		}
	}
	if len(logs) > 0 {
		content["logs"] = logs
	}
	call := ai.NativeToolCallPart{
		ToolName: "code_execution", Args: args, ToolCallID: item.ID,
		ToolKind: ai.ToolPartKindCodeExecution, ID: item.ID, ProviderName: "openai",
	}
	result := ai.NativeToolReturnPart{
		ToolName: "code_execution", ToolCallID: item.ID, ToolKind: ai.ToolPartKindCodeExecution,
		Content: content, Timestamp: timestamp, ProviderName: "openai",
	}
	return call, files, result, nil
}

func responsesMCPParts(
	item responsesOutputItem, timestamp time.Time,
) (ai.NativeToolCallPart, ai.NativeToolReturnPart, error) {
	toolName := "mcp_server:" + item.ServerLabel
	var args json.RawMessage
	var content map[string]any
	switch item.Type {
	case "mcp_list_tools":
		args = json.RawMessage(`{"action":"list_tools"}`)
		content = map[string]any{"tools": item.Tools, "error": item.Error}
	case "mcp_call":
		toolArgs, err := normalizeResponsesArguments(item.Arguments)
		if err != nil {
			return ai.NativeToolCallPart{}, ai.NativeToolReturnPart{}, fmt.Errorf("openai: parse MCP tool arguments: %w", err)
		}
		var decoded any = map[string]any{}
		if len(toolArgs) > 0 {
			_ = json.Unmarshal(toolArgs, &decoded)
		}
		args, _ = json.Marshal(map[string]any{
			"action": "call_tool", "tool_name": item.Name, "tool_args": decoded,
		})
		content = map[string]any{"output": item.Output, "error": item.Error}
	}
	call := ai.NativeToolCallPart{
		ToolName: toolName, Args: args, ToolCallID: item.ID, ToolKind: ai.ToolPartKindMCPServer,
		ID: item.ID, ProviderName: "openai",
	}
	result := ai.NativeToolReturnPart{
		ToolName: toolName, ToolCallID: item.ID, ToolKind: ai.ToolPartKindMCPServer,
		Content: content, Timestamp: timestamp, ProviderName: "openai",
	}
	return call, result, nil
}

func responsesSearchParts(
	item responsesOutputItem, timestamp time.Time, toolName string, toolKind ai.ToolPartKind,
) (ai.NativeToolCallPart, ai.NativeToolReturnPart) {
	arguments := slices.Clone(item.Action)
	if len(arguments) == 0 || string(arguments) == "null" {
		arguments = json.RawMessage(`{}`)
	}
	content := map[string]any{"status": item.Status}
	if item.Output != nil {
		content["output"] = item.Output
	}
	if item.Results != nil {
		content["results"] = item.Results
	}
	call := ai.NativeToolCallPart{
		ToolName: toolName, Args: arguments, ToolCallID: item.ID, ToolKind: toolKind,
		ID: item.ID, ProviderName: "openai",
	}
	result := ai.NativeToolReturnPart{
		ToolName: toolName, ToolCallID: item.ID, ToolKind: toolKind,
		Content: content, Timestamp: timestamp, ProviderName: "openai",
	}
	return call, result
}

func responsesFileSearchParts(
	item responsesOutputItem, timestamp time.Time,
) (ai.NativeToolCallPart, ai.NativeToolReturnPart) {
	args, _ := json.Marshal(map[string]any{"queries": item.Queries})
	content := map[string]any{"status": item.Status}
	if item.Results != nil {
		content["results"] = item.Results
	}
	call := ai.NativeToolCallPart{
		ToolName: "file_search", Args: args, ToolCallID: item.ID, ToolKind: ai.ToolPartKindFileSearch,
		ID: item.ID, ProviderName: "openai",
	}
	result := ai.NativeToolReturnPart{
		ToolName: "file_search", ToolCallID: item.ID, ToolKind: ai.ToolPartKindFileSearch,
		Content: content, Timestamp: timestamp, ProviderName: "openai",
	}
	return call, result
}

func responsesImageGenerationParts(
	item responsesOutputItem, timestamp time.Time,
) (ai.NativeToolCallPart, *ai.FilePart, ai.NativeToolReturnPart, error) {
	content := map[string]any{"status": item.Status}
	if item.Background != "" {
		content["background"] = item.Background
	}
	if item.Quality != "" {
		content["quality"] = item.Quality
	}
	if item.Size != "" {
		content["size"] = item.Size
	}
	if item.RevisedPrompt != "" {
		content["revised_prompt"] = item.RevisedPrompt
	}
	var file *ai.FilePart
	if item.Result != "" {
		generated, err := responsesGeneratedImage(item.ID, item.Result, item.OutputFormat)
		if err != nil {
			return ai.NativeToolCallPart{}, nil, ai.NativeToolReturnPart{}, err
		}
		file = &generated
		content["status"] = "completed"
	}
	call := ai.NativeToolCallPart{
		ToolName: "image_generation", ToolCallID: item.ID, ToolKind: ai.ToolPartKindImageGeneration,
		ID: item.ID, ProviderName: "openai",
	}
	result := ai.NativeToolReturnPart{
		ToolName: "image_generation", ToolCallID: item.ID, ToolKind: ai.ToolPartKindImageGeneration,
		Content: content, Timestamp: timestamp, ProviderName: "openai",
	}
	return call, file, result, nil
}

func responsesGeneratedImage(itemID, encoded, outputFormat string) (ai.FilePart, error) {
	data, err := base64.StdEncoding.DecodeString(encoded)
	if err != nil {
		return ai.FilePart{}, fmt.Errorf("openai: decode generated image: %w", err)
	}
	mediaType := "image/" + outputFormat
	if outputFormat == "" {
		mediaType = images.MediaTypeFromBytes(data)
		if mediaType == "" {
			mediaType = "image/png"
		}
	}
	return ai.FilePart{
		Content: ai.BinaryContent{Data: data, MediaType: mediaType},
		ID:      itemID, ProviderName: "openai",
	}, nil
}

func responsesDataURI(value string) (ai.BinaryContent, error) {
	header, encoded, ok := strings.Cut(value, ",")
	if !ok || !strings.HasPrefix(header, "data:") || !strings.HasSuffix(header, ";base64") {
		return ai.BinaryContent{}, fmt.Errorf("openai: invalid code interpreter image data URI")
	}
	data, err := base64.StdEncoding.DecodeString(encoded)
	if err != nil {
		return ai.BinaryContent{}, fmt.Errorf("openai: decode code interpreter image: %w", err)
	}
	return ai.BinaryContent{Data: data, MediaType: strings.TrimSuffix(strings.TrimPrefix(header, "data:"), ";base64")}, nil
}

func modelResponseFromResponses(rr responsesResponse, includeRawAnnotations bool) (*ai.ModelResponse, error) {
	rawFinishReason, providerDetails, timestamp, state := rr.metadata()
	resp := &ai.ModelResponse{
		ModelName: rr.Model, Usage: rr.usage(), Timestamp: timestamp, ProviderDetails: providerDetails,
		ProviderResponseID: rr.ID, FinishReason: openAIResponsesFinishReason(rawFinishReason), State: state,
	}
	searchPairs, pairedOutputs := pairResponsesToolSearchItems(rr.Output)
	refusal := ""
	hasRefusal := false
	for itemIndex, item := range rr.Output {
		if timing, ok := persistentTimingPart(item.raw, "openai", timestamp); ok {
			resp.Parts = append(resp.Parts, timing)
			continue
		}
		switch item.Type {
		case "message":
			for _, content := range item.Content {
				switch content.Type {
				case "refusal":
					hasRefusal = true
					refusal = content.Refusal
				case "output_text":
					if content.Text == "" {
						continue
					}
					var details map[string]any
					if len(content.Logprobs) > 0 {
						details = map[string]any{"logprobs": content.Logprobs}
					}
					if includeRawAnnotations && len(content.Annotations) > 0 {
						if details == nil {
							details = map[string]any{}
						}
						details["annotations"] = content.Annotations
					}
					if item.Phase != "" {
						if details == nil {
							details = map[string]any{}
						}
						details["phase"] = item.Phase
					}
					resp.Parts = append(resp.Parts, ai.TextPart{
						Content: content.Text, ID: item.ID, ProviderName: "openai", ProviderDetails: details,
					})
				}
			}
		case "compaction":
			if item.EncryptedContent != "" {
				resp.Parts = append(resp.Parts, ai.CompactionPart{
					ID: item.ID, EncryptedContent: item.EncryptedContent, ProviderName: "openai",
				})
				if resp.ProviderDetails == nil {
					resp.ProviderDetails = map[string]any{}
				}
				resp.ProviderDetails["compaction"] = true
			}
		case "function_call":
			arguments, err := normalizeResponsesArguments(item.Arguments)
			if err != nil {
				return nil, err
			}
			var providerDetails map[string]any
			if item.Namespace != "" {
				providerDetails = map[string]any{"namespace": item.Namespace}
			}
			resp.Parts = append(resp.Parts, ai.ToolCallPart{
				ToolName: item.Name, Args: arguments, ToolCallID: responsesCallID(item.CallID),
				ID: item.ID, ProviderName: "openai", ProviderDetails: providerDetails,
			})
		case "code_interpreter_call":
			call, files, returned, err := responsesCodeExecutionParts(item, timestamp)
			if err != nil {
				return nil, err
			}
			resp.Parts = append(resp.Parts, call)
			for _, file := range files {
				resp.Parts = append(resp.Parts, file)
			}
			resp.Parts = append(resp.Parts, returned)
		case "file_search_call", "collections_search_call":
			call, returned := responsesFileSearchParts(item, timestamp)
			resp.Parts = append(resp.Parts, call, returned)
		case "x_search_call":
			call, returned := responsesSearchParts(item, timestamp, "x_search", ai.ToolPartKindXSearch)
			resp.Parts = append(resp.Parts, call, returned)
		case "attachment_search_call":
			call, returned := responsesSearchParts(item, timestamp, "attachment_search", ai.ToolPartKindFileSearch)
			resp.Parts = append(resp.Parts, call, returned)
		case "mcp_approval_request":
			return nil, fmt.Errorf("openai: MCP approval requests are not supported")
		case "mcp_list_tools", "mcp_call":
			call, returned, err := responsesMCPParts(item, timestamp)
			if err != nil {
				return nil, err
			}
			resp.Parts = append(resp.Parts, call, returned)
		case "image_generation_call":
			call, file, returned, err := responsesImageGenerationParts(item, timestamp)
			if err != nil {
				return nil, err
			}
			resp.Parts = append(resp.Parts, call)
			if file != nil {
				resp.Parts = append(resp.Parts, *file)
			}
			resp.Parts = append(resp.Parts, returned)
		case "web_search_call":
			arguments := slices.Clone(item.Action)
			if len(arguments) == 0 || string(arguments) == "null" {
				arguments = json.RawMessage(`{}`)
			}
			resp.Parts = append(resp.Parts,
				ai.NativeToolCallPart{
					ToolName: "web_search", Args: arguments, ToolCallID: item.ID, ToolKind: ai.ToolPartKindWebSearch,
					ID: item.ID, ProviderName: "openai", ProviderDetails: map[string]any{"status": item.Status},
				},
				ai.NativeToolReturnPart{
					ToolName: "web_search", ToolCallID: item.ID, ToolKind: ai.ToolPartKindWebSearch,
					Content: map[string]any{"status": item.Status}, Timestamp: timestamp, ProviderName: "openai",
				},
			)
		case "tool_search_call":
			arguments, err := normalizeResponsesToolSearchArguments(item.Arguments, item.Execution)
			if err != nil {
				return nil, err
			}
			callID := responsesEffectiveCallID(item)
			if item.Execution == "client" {
				resp.Parts = append(resp.Parts, ai.ToolCallPart{
					ToolName: ai.ToolSearchName, Args: arguments, ToolCallID: callID,
					ToolKind: ai.ToolPartKindToolSearch, ID: item.ID, ProviderName: "openai",
					ProviderDetails: map[string]any{"execution": item.Execution, "status": item.Status},
				})
				continue
			}
			if item.Execution != "server" {
				continue
			}
			resp.Parts = append(resp.Parts, ai.NativeToolCallPart{
				ToolName: ai.ToolSearchName, Args: arguments, ToolCallID: callID,
				ToolKind: ai.ToolPartKindToolSearch, ID: item.ID, ProviderName: "openai",
				ProviderDetails: map[string]any{
					"call_id": responsesNullableCallID(item.CallID), "execution": item.Execution, "status": item.Status,
				},
			})
			if outputIndex, ok := searchPairs[itemIndex]; ok {
				resp.Parts = append(resp.Parts, responsesToolSearchReturn(rr.Output[outputIndex], callID, timestamp, "openai"))
			}
		case "tool_search_output":
			if item.Execution != "server" || pairedOutputs[itemIndex] {
				continue
			}
			resp.Parts = append(resp.Parts, responsesToolSearchReturn(item, responsesEffectiveCallID(item), timestamp, "openai"))
		case "reasoning":
			if len(item.Summary) == 0 && len(item.Content) == 0 && item.EncryptedContent != "" {
				resp.Parts = append(resp.Parts, ai.ThinkingPart{
					ID: item.ID, Signature: item.EncryptedContent, ProviderName: "openai",
				})
			}
			reasoningParts := 0
			for _, content := range item.Content {
				if content.Type != "reasoning_text" {
					continue
				}
				signature := ""
				if reasoningParts == 0 {
					signature = item.EncryptedContent
				}
				resp.Parts = append(resp.Parts, ai.ThinkingPart{
					Content: content.Text, ID: item.ID, Signature: signature, ProviderName: "openai",
				})
				reasoningParts++
			}
			for _, summary := range item.Summary {
				signature := ""
				if reasoningParts == 0 {
					signature = item.EncryptedContent
				}
				resp.Parts = append(resp.Parts, ai.ThinkingPart{
					Content: summary.Text, ID: item.ID, Signature: signature, ProviderName: "openai",
				})
				reasoningParts++
			}
		}
	}
	if len(rr.Citations) > 0 {
		citations := slices.Clone(rr.Citations)
		for index, part := range resp.Parts {
			returned, ok := part.(ai.NativeToolReturnPart)
			if !ok || returned.ToolKind != ai.ToolPartKindXSearch {
				continue
			}
			content := returned.Content.(map[string]any)
			content["citations"] = slices.Clone(citations)
			returned.Content = content
			resp.Parts[index] = returned
		}
	}
	if hasRefusal {
		resp.Parts = nil
		resp.FinishReason = ai.FinishReasonContentFilter
		if resp.ProviderDetails == nil {
			resp.ProviderDetails = map[string]any{}
		}
		delete(resp.ProviderDetails, "finish_reason")
		resp.ProviderDetails["refusal"] = refusal
	}
	return resp, nil
}

func pairResponsesToolSearchItems(items []responsesOutputItem) (map[int]int, map[int]bool) {
	serverCallIndexes := make(map[string]int)
	pendingCallIDs := make([]string, 0)
	for index, item := range items {
		if item.Type != "tool_search_call" || item.Execution != "server" {
			continue
		}
		callID := responsesEffectiveCallID(item)
		serverCallIndexes[callID] = index
		if item.CallID == nil {
			pendingCallIDs = append(pendingCallIDs, callID)
		}
	}

	outputsByCallID := make(map[string]int)
	for index, item := range items {
		if item.Type != "tool_search_output" || item.Execution != "server" {
			continue
		}
		callID := responsesCallID(item.CallID)
		if callID != "" {
			if _, ok := serverCallIndexes[callID]; !ok {
				continue
			}
		}
		callID, pendingCallIDs = matchResponsesToolSearchCallID(callID, pendingCallIDs)
		if callID != "" {
			outputsByCallID[callID] = index
		}
	}

	pairs := make(map[int]int)
	pairedOutputs := make(map[int]bool)
	for callID, outputIndex := range outputsByCallID {
		callIndex := serverCallIndexes[callID]
		pairs[callIndex] = outputIndex
		pairedOutputs[outputIndex] = true
	}
	return pairs, pairedOutputs
}

func matchResponsesToolSearchCallID(outputCallID string, pendingCallIDs []string) (string, []string) {
	if outputCallID == "" {
		if len(pendingCallIDs) == 0 {
			return "", pendingCallIDs
		}
		return pendingCallIDs[0], pendingCallIDs[1:]
	}
	if index := slices.Index(pendingCallIDs, outputCallID); index >= 0 {
		pendingCallIDs = slices.Delete(pendingCallIDs, index, index+1)
	}
	return outputCallID, pendingCallIDs
}

func responsesToolSearchReturn(
	item responsesOutputItem, callID string, timestamp time.Time, providerName string,
) ai.NativeToolReturnPart {
	matches := make([]ai.ToolSearchMatch, 0, len(item.Tools))
	for _, tool := range item.Tools {
		candidates := []map[string]any{tool}
		if tool["type"] == "namespace" {
			inner, _ := tool["tools"].([]any)
			candidates = candidates[:0]
			for _, value := range inner {
				if function, ok := value.(map[string]any); ok {
					candidates = append(candidates, function)
				}
			}
		}
		for _, candidate := range candidates {
			name, _ := candidate["name"].(string)
			if candidate["type"] == "function" && name != "" {
				matches = append(matches, ai.ToolSearchMatch{Name: name})
			}
		}
	}
	return ai.NativeToolReturnPart{
		ToolName: ai.ToolSearchName, ToolCallID: callID, ToolKind: ai.ToolPartKindToolSearch,
		Content: ai.ToolSearchResult{DiscoveredTools: matches}, Timestamp: timestamp, ProviderName: providerName,
		ProviderDetails: map[string]any{
			"id": item.ID, "call_id": responsesNullableCallID(item.CallID),
			"execution": item.Execution, "status": item.Status,
		},
	}
}

func responsesCallID(callID *string) string {
	if callID == nil {
		return ""
	}
	return *callID
}

func responsesNullableCallID(callID *string) any {
	if callID == nil {
		return nil
	}
	return *callID
}

func responsesEffectiveCallID(item responsesOutputItem) string {
	if callID := responsesCallID(item.CallID); callID != "" {
		return callID
	}
	return item.ID
}

func normalizeResponsesToolSearchArguments(raw json.RawMessage, execution string) (json.RawMessage, error) {
	arguments, err := normalizeResponsesArguments(raw)
	if err != nil || execution != "server" {
		return arguments, err
	}
	var value map[string]any
	if json.Unmarshal(arguments, &value) != nil {
		return arguments, nil
	}
	queries, ok := value["paths"]
	if !ok {
		queries, ok = value["queries"]
	}
	if !ok {
		queries = []string{}
	}
	return json.Marshal(map[string]any{"queries": queries})
}

func normalizeResponsesArguments(raw json.RawMessage) (json.RawMessage, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return json.RawMessage(`{}`), nil
	}
	if raw[0] != '"' {
		return append(json.RawMessage(nil), raw...), nil
	}
	var arguments string
	_ = json.Unmarshal(raw, &arguments)
	if !json.Valid([]byte(arguments)) {
		return nil, fmt.Errorf("openai: invalid response arguments %q", arguments)
	}
	return json.RawMessage(arguments), nil
}

// SupportsToolSearchStrategy reports the required named strategies available
// through OpenAI Responses. OpenAI exposes hosted search without a named algorithm.
func (m *ResponsesModel) SupportsToolSearchStrategy(strategy ai.ToolSearchStrategy) bool {
	return strategy != ai.ToolSearchStrategyBM25 && strategy != ai.ToolSearchStrategyRegex
}

// NativeToolSearchProvider identifies histories this model can replay natively.
func (m *ResponsesModel) NativeToolSearchProvider() string {
	if !m.deferredToolSupport {
		return ""
	}
	return m.providerName
}

var (
	_ ai.Model                        = (*ResponsesModel)(nil)
	_ ai.ToolSearchStrategyModel      = (*ResponsesModel)(nil)
	_ ai.NativeToolSearchHistoryModel = (*ResponsesModel)(nil)
	_ ai.ModelContinuationDelayer     = (*ResponsesModel)(nil)
	_ ai.SuspendedResponseCanceler    = (*ResponsesModel)(nil)
)
