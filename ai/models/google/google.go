// Package google implements ai.Model against the Google Gemini API.
package google

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"net/http"
	"os"
	"slices"
	"strings"
	"time"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/internal/contextwindow"
	"github.com/Kludex/pydantic-ai-go/ai/internal/download"
	jsonschema "github.com/Kludex/pydantic-ai-go/ai/internal/schema"
)

// Model calls the Gemini generateContent API. Create one with NewModel.
type Model struct {
	name              string
	transport         Transport
	providerName      string
	apiKey            string
	baseURL           string
	httpClient        *http.Client
	prepareRequest    RequestPreparationFunc
	strictToolSupport bool
	defaultSettings   ai.ModelSettings
	contextWindow     int
}

// Option configures a Model.
type Option func(*Model)

// WithAPIKey sets the API key. The default is the GEMINI_API_KEY environment variable.
func WithAPIKey(key string) Option { return func(m *Model) { m.apiKey = key } }

// WithBaseURL points the model at a different endpoint. The default is
// https://generativelanguage.googleapis.com/v1beta.
func WithBaseURL(url string) Option { return func(m *Model) { m.baseURL = url } }

// WithHTTPClient sets the HTTP client used for requests.
func WithHTTPClient(c *http.Client) Option { return func(m *Model) { m.httpClient = c } }

// WithDefaultSettings sets request defaults overridden by agent and run settings.
func WithDefaultSettings(settings ai.ModelSettings) Option {
	return func(m *Model) { m.defaultSettings = settings.Clone() }
}

// WithStrictToolSupport overrides whether the model supports Gemini's
// VALIDATED function-calling mode. Use it for aliases and compatible proxies.
func WithStrictToolSupport(enabled bool) Option {
	return func(m *Model) { m.strictToolSupport = enabled }
}

// NewModel creates a Model for the named Gemini model, e.g. "gemini-2.5-flash".
func NewModel(name string, opts ...Option) *Model {
	apiKey := os.Getenv("GOOGLE_API_KEY")
	if apiKey == "" {
		apiKey = os.Getenv("GEMINI_API_KEY")
	}
	m := &Model{
		name: name, transport: TransportGeminiAPI, providerName: "google", apiKey: apiKey,
		baseURL: "https://generativelanguage.googleapis.com/v1beta", httpClient: http.DefaultClient,
		strictToolSupport: supportsStrictTools(name),
	}
	for _, opt := range opts {
		opt(m)
	}
	m.contextWindow = contextwindow.Lookup(m.name, m.providerName, m.baseURL)
	return m
}

// Name returns the model name.
func (m *Model) Name() string { return m.name }

// SupportsNativeTool reports Google native-tool support.
func (m *Model) SupportsNativeTool(tool ai.NativeTool) bool {
	if err := ai.ValidateNativeTools([]ai.NativeTool{tool}); err != nil {
		return false
	}
	switch tool := tool.CloneNativeTool().(type) {
	case ai.WebSearchTool:
		return tool.AllowedDomains == nil && tool.BlockedDomains == nil && tool.MaxUses == 0 &&
			(tool.ExternalWebAccess == nil || *tool.ExternalWebAccess)
	case ai.WebFetchTool:
		return tool.AllowedDomains == nil && tool.BlockedDomains == nil && tool.MaxUses == 0
	case ai.CodeExecutionTool, ai.FileSearchTool:
		return true
	case ai.ImageGenerationTool:
		return supportsImageOutput(m.name)
	default:
		return false
	}
}

// ModelProfile reports model behavior and the bundled context window when known.
func (m *Model) ModelProfile() ai.ModelProfile {
	return ai.ModelProfile{
		DefaultOutputMode:   ai.OutputModeTool,
		SupportsImageOutput: supportsImageOutput(m.name),
		ContextWindow:       m.contextWindow,
	}
}

// ContextWindow returns the bundled context window. Zero means unknown.
func (m *Model) ContextWindow() int { return m.contextWindow }

// Transport returns the configured Gemini Developer API or Vertex AI route.
func (m *Model) Transport() Transport { return m.transport }

// ProviderName returns the durable provider identity.
func (m *Model) ProviderName() string { return m.providerName }

// ProviderURL returns the configured provider API URL.
func (m *Model) ProviderURL() string { return m.baseURL }

// DefaultModelSettings returns this model's request defaults.
func (m *Model) DefaultModelSettings() ai.ModelSettings { return m.defaultSettings.Clone() }

// Request implements ai.Model.
func (m *Model) Request(ctx context.Context, msgs []ai.ModelMessage, params ai.ModelRequestParams) (*ai.ModelResponse, error) {
	m.warnUnsupportedSettings(ctx, params)
	payload, err := m.buildPayload(ctx, msgs, params)
	if err != nil {
		return nil, err
	}
	data, serviceTier, err := m.generateContent(ctx, payload, params.Settings)
	if err != nil {
		return nil, err
	}
	var first generateResponse
	continued := json.Unmarshal(data, &first) == nil && first.continuationToken() != ""
	if continued {
		data, serviceTier, err = m.continueGeneration(ctx, payload, params.Settings, data, first.continuationToken())
		if err != nil {
			return nil, err
		}
	}
	response, err := parseResponse(data, m.providerName, m.name, hasGoogleFileSearch(params.NativeTools))
	if response != nil {
		response.ProviderName = m.providerName
		response.ProviderURL = m.baseURL
		if serviceTier != "" {
			if response.ProviderDetails == nil {
				response.ProviderDetails = map[string]any{}
			}
			response.ProviderDetails["service_tier"] = strings.ToLower(serviceTier)
		}
		if continued {
			ai.MarkInitialInputTokens(response, first.UsageMetadata.usage().InputTokens)
		}
	}
	return response, err
}

func (m *Model) generateContent(
	ctx context.Context, payload *generateRequest, settings ai.ModelSettings,
) ([]byte, string, error) {
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, "", fmt.Errorf("google: marshal request: %w", err)
	}
	endpoint := fmt.Sprintf("%s/models/%s:generateContent", m.baseURL, m.name)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, "", err
	}
	if err := m.prepareHTTPRequest(req, settings); err != nil {
		return nil, "", err
	}
	resp, err := m.httpClient.Do(req)
	if err != nil {
		return nil, "", ai.NewModelTransportError(ctx, m, "request", err)
	}
	defer func() { _ = resp.Body.Close() }()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, "", ai.NewModelTransportError(ctx, m, "read response", err)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, "", &APIError{StatusCode: resp.StatusCode, Body: string(data)}
	}
	return data, resp.Header.Get("x-gemini-service-tier"), nil
}

// CountTokens counts prospective input tokens through the configured Google transport.
func (m *Model) CountTokens(
	ctx context.Context, messages []ai.ModelMessage, params ai.ModelRequestParams,
) (ai.Usage, error) {
	payload, err := m.buildPayload(ctx, messages, params)
	if err != nil {
		return ai.Usage{}, err
	}
	var countPayload any = struct {
		Contents []content `json:"contents"`
	}{Contents: payload.Contents}
	if m.transport == TransportVertexAI {
		generation := payload.GenerationConfig
		if generation == nil {
			generation = &generationConfig{}
		}
		countPayload = struct {
			SystemInstruction *content          `json:"systemInstruction,omitempty"`
			Contents          []content         `json:"contents"`
			Tools             []toolsParam      `json:"tools,omitempty"`
			GenerationConfig  *generationConfig `json:"generationConfig"`
		}{
			SystemInstruction: payload.SystemInstruction, Contents: payload.Contents,
			Tools: payload.Tools, GenerationConfig: generation,
		}
	}
	body, err := json.Marshal(countPayload)
	if err != nil {
		return ai.Usage{}, fmt.Errorf("google: marshal token count request: %w", err)
	}
	endpoint := fmt.Sprintf("%s/models/%s:countTokens", m.baseURL, m.name)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return ai.Usage{}, err
	}
	if err := m.prepareHTTPRequest(req, params.Settings); err != nil {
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
		return ai.Usage{}, &APIError{StatusCode: resp.StatusCode, Body: string(data)}
	}
	var counted struct {
		TotalTokens *int `json:"totalTokens"`
	}
	if err := json.Unmarshal(data, &counted); err != nil {
		return ai.Usage{}, ai.NewModelTransportError(ctx, m, "decode token count response", err)
	}
	if counted.TotalTokens == nil {
		return ai.Usage{}, &APIError{Body: "token count response omitted totalTokens"}
	}
	return ai.Usage{InputTokens: *counted.TotalTokens}, nil
}

// APIError is a non-200 response from the Gemini API.
type APIError struct {
	// StatusCode is the HTTP response status.
	StatusCode int
	// Body is the provider response body.
	Body string
}

// Error formats the provider status and body.
func (e *APIError) Error() string {
	return fmt.Sprintf("google: API returned status %d: %s", e.StatusCode, e.Body)
}

// IsModelAPIError marks provider API responses as eligible for default model fallback.
func (*APIError) IsModelAPIError() bool { return true }

type generateRequest struct {
	SystemInstruction *content          `json:"systemInstruction,omitempty"`
	Contents          []content         `json:"contents"`
	Tools             []toolsParam      `json:"tools,omitempty"`
	ToolConfig        *toolConfig       `json:"toolConfig,omitempty"`
	CachedContent     string            `json:"cachedContent,omitempty"`
	ModelArmorConfig  *ModelArmorConfig `json:"modelArmorConfig,omitempty"`
	GenerationConfig  *generationConfig `json:"generationConfig,omitempty"`
	ContinuationToken string            `json:"continuationToken,omitempty"`
}

type content struct {
	Role  string `json:"role,omitempty"`
	Parts []part `json:"parts"`
}

type part struct {
	Text                string               `json:"text,omitempty"`
	InlineData          *inlineData          `json:"inlineData,omitempty"`
	FileData            *fileData            `json:"fileData,omitempty"`
	FunctionCall        *functionCall        `json:"functionCall,omitempty"`
	FunctionResponse    *functionResponse    `json:"functionResponse,omitempty"`
	ExecutableCode      *executableCode      `json:"executableCode,omitempty"`
	CodeExecutionResult *codeExecutionResult `json:"codeExecutionResult,omitempty"`
	ToolCall            *googleToolCall      `json:"toolCall,omitempty"`
	ToolResponse        *googleToolResponse  `json:"toolResponse,omitempty"`
	Thought             bool                 `json:"thought,omitempty"`
	ThoughtSignature    string               `json:"thoughtSignature,omitempty"`
	VideoMetadata       map[string]any       `json:"videoMetadata,omitempty"`
	MediaResolution     any                  `json:"mediaResolution,omitempty"`
	MediaProcessing     any                  `json:"mediaProcessing,omitempty"`
	hasText             bool
	signatureOnly       bool
}

func (p *part) UnmarshalJSON(data []byte) error {
	type fields part
	if err := json.Unmarshal(data, (*fields)(p)); err != nil {
		return err
	}
	var keys map[string]json.RawMessage
	_ = json.Unmarshal(data, &keys) // cannot fail once the struct decode succeeded
	rawText, hasText := keys["text"]
	p.hasText = hasText && string(rawText) != "null"
	p.signatureOnly = p.ThoughtSignature != "" && len(keys) == 1
	return nil
}

type executableCode struct {
	Language string `json:"language"`
	Code     string `json:"code"`
}

type codeExecutionResult struct {
	Outcome string `json:"outcome"`
	Output  string `json:"output"`
}

type googleToolCall struct {
	ID       string         `json:"id,omitempty"`
	ToolType string         `json:"toolType"`
	Args     map[string]any `json:"args"`
}

type googleToolResponse struct {
	ID       string `json:"id,omitempty"`
	ToolType string `json:"toolType"`
	Response any    `json:"response"`
}

type inlineData struct {
	MimeType string `json:"mimeType"`
	Data     string `json:"data"`
}

type fileData struct {
	MimeType string `json:"mimeType,omitempty"`
	FileURI  string `json:"fileUri"`
}

func (model *Model) convertUserPrompt(ctx context.Context, p ai.UserPromptPart) ([]part, error) {
	if len(p.Contents) == 0 {
		return []part{{Text: p.Content}}, nil
	}
	parts := make([]part, 0, len(p.Contents))
	for _, c := range p.Contents {
		switch item := c.(type) {
		case ai.CachePoint:
			if _, err := item.ResolvedTTL(); err != nil {
				return nil, err
			}
			continue
		case ai.TextContent:
			parts = append(parts, part{Text: item.Text})
		case ai.BinaryContent:
			filePart := part{InlineData: &inlineData{
				MimeType: item.MediaType,
				Data:     base64.StdEncoding.EncodeToString(item.Data),
			}}
			applyGoogleFileMetadata(&filePart, item.VendorMetadata, mayBeVideo(item.MediaType))
			parts = append(parts, filePart)
		case ai.ImageURL:
			filePart, err := model.convertURLFile(ctx, googleURLFile{
				url: item.URL, resolveMediaType: item.ResolvedMediaType,
				forceDownload: item.ForceDownload, vendorMetadata: item.VendorMetadata,
			})
			if err != nil {
				return nil, err
			}
			parts = append(parts, filePart)
		case ai.VideoURL:
			filePart, err := model.convertURLFile(ctx, googleURLFile{
				url: item.URL, resolveMediaType: item.ResolvedMediaType,
				forceDownload: item.ForceDownload, vendorMetadata: item.VendorMetadata,
				directAlways: item.IsYouTube() ||
					model.transport == TransportVertexAI && strings.HasPrefix(item.URL, "gs://"),
				videoMetadata: true,
			})
			if err != nil {
				return nil, err
			}
			parts = append(parts, filePart)
		case ai.AudioURL:
			filePart, err := model.convertURLFile(ctx, googleURLFile{
				url: item.URL, resolveMediaType: item.ResolvedMediaType,
				forceDownload: item.ForceDownload, vendorMetadata: item.VendorMetadata,
			})
			if err != nil {
				return nil, err
			}
			parts = append(parts, filePart)
		case ai.DocumentURL:
			filePart, err := model.convertURLFile(ctx, googleURLFile{
				url: item.URL, resolveMediaType: item.ResolvedMediaType,
				forceDownload: item.ForceDownload, vendorMetadata: item.VendorMetadata,
			})
			if err != nil {
				return nil, err
			}
			parts = append(parts, filePart)
		case ai.UploadedFile:
			if item.ProviderName != model.providerName {
				return nil, fmt.Errorf("google: uploaded file %q belongs to provider %q", item.FileID, item.ProviderName)
			}
			if model.transport == TransportVertexAI && !strings.HasPrefix(item.FileID, "gs://") {
				return nil, fmt.Errorf("google: Vertex AI uploaded file must use a gs:// URI, got %q", item.FileID)
			}
			if model.transport != TransportVertexAI && !strings.HasPrefix(item.FileID, "https://") {
				return nil, fmt.Errorf("google: Gemini API uploaded file must use an https:// Files API URI, got %q", item.FileID)
			}
			mediaType := item.ResolvedMediaType()
			filePart := part{FileData: &fileData{MimeType: mediaType, FileURI: item.FileID}}
			applyGoogleFileMetadata(&filePart, item.VendorMetadata, mayBeVideo(mediaType))
			parts = append(parts, filePart)
		default:
			return nil, fmt.Errorf("google: unsupported user content type %T", c)
		}
	}
	return parts, nil
}

type googleURLFile struct {
	url              string
	resolveMediaType func() (string, error)
	forceDownload    ai.FileDownloadMode
	vendorMetadata   map[string]any
	directAlways     bool
	videoMetadata    bool
}

func (model *Model) convertURLFile(ctx context.Context, file googleURLFile) (part, error) {
	if err := file.forceDownload.Validate(); err != nil {
		return part{}, err
	}
	mediaType, err := file.resolveMediaType()
	if err != nil {
		return part{}, err
	}
	direct := file.directAlways || file.forceDownload == ai.FileDownloadNever &&
		(model.transport == TransportVertexAI ||
			strings.HasPrefix(file.url, "https://generativelanguage.googleapis.com/v1beta/files"))
	filePart := part{}
	if direct {
		filePart.FileData = &fileData{MimeType: mediaType, FileURI: file.url}
	} else {
		downloaded, err := download.Fetch(ctx, file.url, file.forceDownload == ai.FileDownloadAllowLocal)
		if err != nil {
			return part{}, err
		}
		if downloaded.MediaType != "" {
			mediaType = downloaded.MediaType
		}
		filePart.InlineData = &inlineData{
			MimeType: mediaType,
			Data:     base64.StdEncoding.EncodeToString(downloaded.Data),
		}
	}
	applyGoogleFileMetadata(&filePart, file.vendorMetadata, file.videoMetadata)
	return filePart, nil
}

// mayBeVideo treats an unknown media type as possibly video, such as a Google file URI without one.
func mayBeVideo(mediaType string) bool {
	return strings.HasPrefix(mediaType, "video/") || mediaType == "application/octet-stream"
}

func applyGoogleFileMetadata(filePart *part, metadata map[string]any, video bool) {
	metadata = cloneGoogleMap(metadata)
	if resolution, exists := metadata["media_resolution"]; exists {
		filePart.MediaResolution = resolution
		delete(metadata, "media_resolution")
	}
	if processing, exists := metadata["media_processing"]; exists {
		filePart.MediaProcessing = processing
		delete(metadata, "media_processing")
	}
	if !video {
		return
	}
	if start, exists := metadata["start_offset"]; exists {
		metadata["startOffset"] = start
		delete(metadata, "start_offset")
	}
	if end, exists := metadata["end_offset"]; exists {
		metadata["endOffset"] = end
		delete(metadata, "end_offset")
	}
	if len(metadata) > 0 {
		filePart.VideoMetadata = metadata
	}
}

type functionCall struct {
	ID   string         `json:"id,omitempty"`
	Name string         `json:"name"`
	Args map[string]any `json:"args"`
}

type functionResponse struct {
	ID       string         `json:"id,omitempty"`
	Name     string         `json:"name"`
	Response map[string]any `json:"response"`
}

type toolsParam struct {
	FunctionDeclarations []functionDeclaration `json:"functionDeclarations,omitempty"`
	GoogleSearch         *struct{}             `json:"googleSearch,omitempty"`
	URLContext           *struct{}             `json:"urlContext,omitempty"`
	CodeExecution        *struct{}             `json:"codeExecution,omitempty"`
	FileSearch           *fileSearchConfig     `json:"fileSearch,omitempty"`
}

type fileSearchConfig struct {
	FileSearchStoreNames []string `json:"fileSearchStoreNames"`
}

type functionDeclaration struct {
	Name                 string         `json:"name"`
	Description          string         `json:"description,omitempty"`
	ParametersJSONSchema map[string]any `json:"parametersJsonSchema,omitempty"`
	ResponseJSONSchema   map[string]any `json:"responseJsonSchema,omitempty"`
}

type toolConfig struct {
	FunctionCallingConfig            *functionCallingConfig `json:"functionCallingConfig,omitempty"`
	IncludeServerSideToolInvocations bool                   `json:"includeServerSideToolInvocations,omitempty"`
}

type functionCallingConfig struct {
	Mode string `json:"mode"`
}

type generationConfig struct {
	MaxOutputTokens    int             `json:"maxOutputTokens,omitempty"`
	Temperature        *float64        `json:"temperature,omitempty"`
	TopP               *float64        `json:"topP,omitempty"`
	StopSequences      []string        `json:"stopSequences,omitempty"`
	ResponseMimeType   string          `json:"responseMimeType,omitempty"`
	ResponseSchema     map[string]any  `json:"responseJsonSchema,omitempty"`
	ThinkingConfig     *thinkingConfig `json:"thinkingConfig,omitempty"`
	PresencePenalty    *float64        `json:"presencePenalty,omitempty"`
	FrequencyPenalty   *float64        `json:"frequencyPenalty,omitempty"`
	ResponseLogprobs   *bool           `json:"responseLogprobs,omitempty"`
	Logprobs           *int            `json:"logprobs,omitempty"`
	ServiceTier        string          `json:"serviceTier,omitempty"`
	ResponseModalities []string        `json:"responseModalities,omitempty"`
	ImageConfig        *imageConfig    `json:"imageConfig,omitempty"`
}

type imageConfig struct {
	AspectRatio              ai.ImageAspectRatio    `json:"aspectRatio,omitempty"`
	ImageSize                ai.ImageGenerationSize `json:"imageSize,omitempty"`
	OutputMimeType           string                 `json:"outputMimeType,omitempty"`
	OutputCompressionQuality *int                   `json:"outputCompressionQuality,omitempty"`
}

type thinkingConfig struct {
	IncludeThoughts *bool  `json:"includeThoughts,omitempty"`
	ThinkingBudget  *int   `json:"thinkingBudget,omitempty"`
	ThinkingLevel   string `json:"thinkingLevel,omitempty"`
}

func googleNativeTools(
	nativeTools []ai.NativeTool, modelName string, transport Transport,
) ([]toolsParam, *imageConfig, error) {
	var tools []toolsParam
	var generatedImageConfig *imageConfig
	for _, nativeTool := range nativeTools {
		switch tool := nativeTool.(type) {
		case ai.WebSearchTool, *ai.WebSearchTool:
			tools = append(tools, toolsParam{GoogleSearch: &struct{}{}})
		case ai.WebFetchTool, *ai.WebFetchTool:
			tools = append(tools, toolsParam{URLContext: &struct{}{}})
		case ai.CodeExecutionTool, *ai.CodeExecutionTool:
			tools = append(tools, toolsParam{CodeExecution: &struct{}{}})
		case ai.FileSearchTool:
			tools = append(tools, toolsParam{FileSearch: &fileSearchConfig{
				FileSearchStoreNames: slices.Clone(tool.FileStoreIDs),
			}})
		case *ai.FileSearchTool:
			tools = append(tools, toolsParam{FileSearch: &fileSearchConfig{
				FileSearchStoreNames: slices.Clone(tool.FileStoreIDs),
			}})
		case ai.ImageGenerationTool:
			config, err := googleImageGenerationConfig(tool, modelName, transport)
			if err != nil {
				if tool.Optional && !supportsImageOutput(modelName) {
					continue
				}
				return nil, nil, err
			}
			generatedImageConfig = config
		case *ai.ImageGenerationTool:
			config, err := googleImageGenerationConfig(*tool, modelName, transport)
			if err != nil {
				if tool.Optional && !supportsImageOutput(modelName) {
					continue
				}
				return nil, nil, err
			}
			generatedImageConfig = config
		default:
			if !nativeTool.IsOptional() {
				return nil, nil, fmt.Errorf("google: native tool %q is not implemented", nativeTool.Kind())
			}
		}
	}
	return tools, generatedImageConfig, nil
}

func hasGoogleServerNativeTool(tools []ai.NativeTool) bool {
	for _, tool := range tools {
		switch tool.(type) {
		case ai.WebSearchTool, *ai.WebSearchTool, ai.WebFetchTool, *ai.WebFetchTool,
			ai.CodeExecutionTool, *ai.CodeExecutionTool, ai.FileSearchTool, *ai.FileSearchTool:
			return true
		}
	}
	return false
}

func googleImageGenerationConfig(
	tool ai.ImageGenerationTool, modelName string, transport Transport,
) (*imageConfig, error) {
	if !supportsImageOutput(modelName) {
		return nil, fmt.Errorf("google: image generation requires a model with image output support")
	}
	config := &imageConfig{AspectRatio: tool.AspectRatio}
	if tool.Size != "" {
		switch tool.Size {
		case ai.ImageGenerationSize512, ai.ImageGenerationSize1K,
			ai.ImageGenerationSize2K, ai.ImageGenerationSize4K, ai.ImageGenerationSize8K:
			config.ImageSize = tool.Size
		default:
			return nil, fmt.Errorf("google: unsupported image generation size %q", tool.Size)
		}
	}
	if transport != TransportVertexAI {
		return config, nil
	}
	if tool.OutputFormat != "" {
		config.OutputMimeType = "image/" + string(tool.OutputFormat)
	}
	if tool.OutputCompression != nil {
		if tool.OutputFormat != "" && tool.OutputFormat != ai.ImageGenerationOutputJPEG {
			return nil, fmt.Errorf("google: image generation output compression requires JPEG format")
		}
		compression := *tool.OutputCompression
		config.OutputCompressionQuality = &compression
		if config.OutputMimeType == "" {
			config.OutputMimeType = "image/jpeg"
		}
	}
	return config, nil
}

func hasGoogleFileSearch(tools []ai.NativeTool) bool {
	for _, tool := range tools {
		switch tool.(type) {
		case ai.FileSearchTool, *ai.FileSearchTool:
			return true
		}
	}
	return false
}

func supportsImageOutput(modelName string) bool {
	name := strings.ToLower(modelName)
	return strings.Contains(name, "image") || strings.HasPrefix(name, "gemini-nano-banana-")
}

// warnUnsupportedSettings reports the guarantee settings Gemini has no field
// for. Its own typed settings travel in ExtraBody, so only other keys count.
func (m *Model) warnUnsupportedSettings(ctx context.Context, params ai.ModelRequestParams) {
	extra := maps.Clone(params.Settings.ExtraBody)
	delete(extra, cachedContentSetting)
	delete(extra, modelArmorSetting)
	params.Settings.ExtraBody = extra
	ai.WarnUnsupportedSettings(ctx, m, params, ai.SettingParallelToolCalls, ai.SettingExtraBody)
}

func (m *Model) buildPayload(
	ctx context.Context, msgs []ai.ModelMessage, params ai.ModelRequestParams,
) (*generateRequest, error) {
	ctx = download.WithRequestBudget(ctx)
	params, err := ai.ResolveNativeToolPreferences(m, params)
	if err != nil {
		return nil, err
	}
	nativeTools, generatedImageConfig, err := googleNativeTools(params.NativeTools, m.name, m.transport)
	if err != nil {
		return nil, err
	}
	if (len(nativeTools) > 0 || generatedImageConfig != nil) &&
		(len(params.Tools) > 0 || params.OutputTool != nil) && !googleIsModernModel(m.name) {
		return nil, fmt.Errorf("google: model %q does not support function and native tools together", m.name)
	}
	req := &generateRequest{Tools: nativeTools}
	if params.Instructions != "" {
		req.SystemInstruction = &content{Parts: []part{{Text: params.Instructions}}}
	}
	settings := params.Settings
	cachedContentName, err := cachedContent(settings)
	if err != nil {
		return nil, err
	}
	armor, err := modelArmor(settings)
	if err != nil {
		return nil, err
	}
	if armor != nil && m.transport != TransportVertexAI {
		return nil, fmt.Errorf("google: Model Armor is only supported by Vertex AI")
	}
	req.ModelArmorConfig = armor
	thinking, err := googleThinking(m.name, m.transport, settings.Thinking)
	if err != nil {
		return nil, err
	}
	serviceTier, err := googleServiceTier(m.transport, settings.ServiceTier)
	if err != nil {
		return nil, err
	}
	imageOutput := supportsImageOutput(m.name)
	if settings.MaxTokens != 0 || settings.Temperature != nil || settings.TopP != nil ||
		settings.PresencePenalty != nil || settings.FrequencyPenalty != nil || settings.Logprobs != nil ||
		settings.TopLogprobs != nil || serviceTier != "" || len(settings.StopSequences) > 0 || thinking != nil || imageOutput {
		req.GenerationConfig = &generationConfig{
			MaxOutputTokens:  settings.MaxTokens,
			Temperature:      settings.Temperature,
			TopP:             settings.TopP,
			StopSequences:    settings.StopSequences,
			ThinkingConfig:   thinking,
			PresencePenalty:  settings.PresencePenalty,
			FrequencyPenalty: settings.FrequencyPenalty,
			ResponseLogprobs: settings.Logprobs,
			Logprobs:         settings.TopLogprobs,
			ServiceTier:      serviceTier,
			ImageConfig:      generatedImageConfig,
		}
		if imageOutput {
			req.GenerationConfig.ResponseModalities = []string{"TEXT", "IMAGE"}
			if !params.AllowText {
				req.GenerationConfig.ResponseModalities = []string{"IMAGE"}
			}
		}
	}
	for _, msg := range msgs {
		converted, err := m.convertMessage(ctx, msg)
		if err != nil {
			return nil, err
		}
		req.Contents = append(req.Contents, converted...)
	}
	declarations := make([]functionDeclaration, 0, len(params.Tools)+1)
	strictDisabled := false
	for _, tool := range params.Tools {
		declarations = append(declarations, convertTool(tool))
		strictDisabled = strictDisabled || tool.Strict != nil && !*tool.Strict
	}
	if params.OutputTool != nil {
		declarations = append(declarations, convertTool(*params.OutputTool))
		strictDisabled = strictDisabled || params.OutputTool.Strict != nil && !*params.OutputTool.Strict
		if !params.AllowText {
			req.ToolConfig = &toolConfig{FunctionCallingConfig: &functionCallingConfig{Mode: "ANY"}}
		}
	}
	if req.ToolConfig == nil && len(declarations) > 0 {
		mode := "AUTO"
		if m.strictToolSupport && !strictDisabled {
			mode = "VALIDATED"
		}
		req.ToolConfig = &toolConfig{FunctionCallingConfig: &functionCallingConfig{Mode: mode}}
	}
	if params.OutputSchema != nil && params.OutputMode != ai.OutputModePrompted {
		if req.GenerationConfig == nil {
			req.GenerationConfig = &generationConfig{}
		}
		req.GenerationConfig.ResponseMimeType = "application/json"
		req.GenerationConfig.ResponseSchema = transformSchema(params.OutputSchema)
	}
	if len(declarations) > 0 {
		req.Tools = append(req.Tools, toolsParam{FunctionDeclarations: declarations})
	}
	if m.transport == TransportGeminiAPI && googleIsModernModel(m.name) && hasGoogleServerNativeTool(params.NativeTools) {
		if req.ToolConfig == nil {
			req.ToolConfig = &toolConfig{}
		}
		req.ToolConfig.IncludeServerSideToolInvocations = true
	}
	if cachedContentName != "" {
		req.CachedContent = cachedContentName
		req.SystemInstruction = nil
		req.Tools = nil
		req.ToolConfig = nil
	}
	return req, nil
}

func googleServiceTier(transport Transport, tier ai.ServiceTier) (string, error) {
	if transport == TransportVertexAI {
		switch tier {
		case "", ai.ServiceTierAuto, ai.ServiceTierDefault, ai.ServiceTierFlex, ai.ServiceTierPriority:
			return "", nil
		default:
			return "", fmt.Errorf("google: invalid service tier %q", tier)
		}
	}
	switch tier {
	case "", ai.ServiceTierAuto:
		return "", nil
	case ai.ServiceTierDefault:
		return "standard", nil
	case ai.ServiceTierFlex, ai.ServiceTierPriority:
		return string(tier), nil
	default:
		return "", fmt.Errorf("google: invalid service tier %q", tier)
	}
}

func googleThinking(modelName string, transport Transport, settings *ai.ThinkingSettings) (*thinkingConfig, error) {
	if settings == nil || settings.Level == "" && settings.TokenBudget == nil && settings.IncludeThoughts == nil ||
		!googleSupportsThinking(modelName) {
		return nil, nil
	}
	config := &thinkingConfig{}
	usesThinkingLevel := googleIsModernModel(modelName) || googleIsGemma4(modelName)
	if settings.Level == ai.ThinkingLevelDisabled {
		if settings.IncludeThoughts != nil {
			include := *settings.IncludeThoughts
			config.IncludeThoughts = &include
		}
		switch {
		case usesThinkingLevel:
			config.ThinkingLevel = googleThinkingLevel(modelName, transport, "MINIMAL")
		case transport == TransportGeminiAPI && strings.ToLower(modelName) == "gemini-2.5-flash":
			budget := 128
			config.ThinkingBudget = &budget
		default:
			budget := 0
			config.ThinkingBudget = &budget
		}
		return config, nil
	}
	include := true
	if settings.IncludeThoughts != nil {
		include = *settings.IncludeThoughts
	}
	config.IncludeThoughts = &include
	if settings.TokenBudget != nil {
		budget := *settings.TokenBudget
		config.ThinkingBudget = &budget
		return config, nil
	}
	if settings.Level == ai.ThinkingLevelEnabled || settings.Level == "" {
		return config, nil
	}
	if usesThinkingLevel {
		levels := map[ai.ThinkingLevel]string{
			ai.ThinkingLevelMinimal: "MINIMAL", ai.ThinkingLevelLow: "LOW",
			ai.ThinkingLevelMedium: "MEDIUM", ai.ThinkingLevelHigh: "HIGH", ai.ThinkingLevelXHigh: "XHIGH",
		}
		level, ok := levels[settings.Level]
		if !ok {
			return nil, fmt.Errorf("google: invalid thinking level %q", settings.Level)
		}
		config.ThinkingLevel = googleThinkingLevel(modelName, transport, level)
		return config, nil
	}
	budgets := map[ai.ThinkingLevel]int{
		ai.ThinkingLevelMinimal: 128, ai.ThinkingLevelLow: 2048, ai.ThinkingLevelMedium: 8192,
		ai.ThinkingLevelHigh: 24576, ai.ThinkingLevelXHigh: 24576,
	}
	if transport == TransportGeminiAPI && strings.ToLower(modelName) == "gemini-2.5-flash-lite" {
		budgets[ai.ThinkingLevelMinimal] = 512
	}
	budget, ok := budgets[settings.Level]
	if !ok {
		return nil, fmt.Errorf("google: invalid thinking level %q", settings.Level)
	}
	config.ThinkingBudget = &budget
	return config, nil
}

func googleIsModernModel(modelName string) bool {
	name := strings.ToLower(modelName)
	return !strings.Contains(name, "gemma") && !strings.Contains(name, "gemini-1") &&
		!strings.Contains(name, "gemini-2.")
}

func googleIsGemma4(modelName string) bool {
	name := strings.ToLower(modelName)
	return strings.HasPrefix(name, "gemma-4") || strings.HasPrefix(name, "gemma4")
}

func googleSupportsThinking(modelName string) bool {
	name := strings.ToLower(modelName)
	return !strings.Contains(name, "gemini-2.5-flash-image") &&
		(strings.Contains(name, "gemini-2.5") || googleIsModernModel(modelName) || googleIsGemma4(modelName))
}

func containsRef(node any) bool {
	switch node := node.(type) {
	case map[string]any:
		if _, ok := node["$ref"]; ok {
			return true
		}
		for _, value := range node {
			if containsRef(value) {
				return true
			}
		}
	case []any:
		return slices.ContainsFunc(node, containsRef)
	}
	return false
}

func googleThinkingLevel(modelName string, transport Transport, requested string) string {
	supported := []string{"MINIMAL", "LOW", "MEDIUM", "HIGH"}
	name := strings.ToLower(modelName)
	switch {
	case transport == TransportGeminiAPI && (strings.HasPrefix(name, "gemini-3.1-flash-image") ||
		strings.HasPrefix(name, "gemini-3.1-flash-lite-image")):
		supported = []string{"MINIMAL", "HIGH"}
	case transport == TransportGeminiAPI && strings.HasPrefix(name, "gemini-nano-banana-2.1"),
		strings.HasPrefix(name, "gemini-nano-banana-3"):
		supported = []string{"MINIMAL", "MEDIUM", "HIGH"}
	case strings.HasPrefix(name, "gemini-3.7-flash"), strings.HasPrefix(name, "gemini-3.8-flash"),
		strings.HasPrefix(name, "gemini-3.1-pro-preview"), strings.HasPrefix(name, "gemini-4-argon"),
		strings.HasPrefix(name, "gemini-4-carbon"):
		supported = []string{"LOW", "MEDIUM", "HIGH"}
	case strings.HasPrefix(name, "gemini-3-pro-preview"):
		supported = []string{"LOW", "HIGH"}
	case strings.HasPrefix(name, "gemini-4-hydrogen"), strings.HasPrefix(name, "gemini-4-neon"):
		supported = []string{"LOW", "MEDIUM", "HIGH", "XHIGH"}
	case strings.HasPrefix(name, "gemini-helium"):
		supported = []string{"MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH"}
	case strings.HasPrefix(name, "gemma-4"):
		supported = []string{"MINIMAL", "HIGH"}
	}
	order := map[string]int{"MINIMAL": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "XHIGH": 4}
	best := supported[0]
	bestDistance := len(order)
	for _, level := range supported {
		distance := order[level] - order[requested]
		if distance < 0 {
			distance = -distance
		}
		if distance < bestDistance || distance == bestDistance && order[level] < order[best] {
			best, bestDistance = level, distance
		}
	}
	return best
}

func (model *Model) convertMessage(ctx context.Context, msg ai.ModelMessage) ([]content, error) {
	switch message := msg.(type) {
	case ai.ModelRequest:
		return model.convertRequest(ctx, message)
	case ai.ModelResponse:
		return model.convertResponse(message)
	default:
		return nil, fmt.Errorf("google: unknown message type %T", msg)
	}
}

func (model *Model) convertRequest(ctx context.Context, m ai.ModelRequest) ([]content, error) {
	var parts []part
	for _, p := range m.Parts {
		switch rp := p.(type) {
		case ai.SpeechPart:
			return nil, ai.ErrUnpreparedSpeech
		case ai.SystemPromptPart:
			parts = append(parts, part{Text: rp.Content})
		case ai.UserPromptPart:
			converted, err := model.convertUserPrompt(ctx, rp)
			if err != nil {
				return nil, err
			}
			parts = append(parts, converted...)
		case ai.ToolReturnPart:
			key := "result"
			if rp.Outcome == ai.ToolReturnOutcomeFailed || rp.Outcome == ai.ToolReturnOutcomeInterrupted {
				key = "error"
			}
			content := rp.Content
			// Gemini reads any `$ref` key as a reference to a named function-response part.
			data, _ := json.Marshal(content)
			var decoded any
			if json.Unmarshal(data, &decoded) == nil && containsRef(decoded) {
				content = string(data)
			}
			parts = append(parts, part{FunctionResponse: &functionResponse{
				ID: rp.ToolCallID, Name: rp.ToolName, Response: map[string]any{key: content},
			}})
		case ai.ToolAvailabilityDeltaPart:
		case ai.RetryPromptPart:
			response := rp.ModelResponse()
			if rp.ToolName != "" {
				parts = append(parts, part{FunctionResponse: &functionResponse{
					ID:       rp.ToolCallID,
					Name:     rp.ToolName,
					Response: map[string]any{"error": response},
				}})
			} else {
				parts = append(parts, part{Text: response})
			}
		default:
			return nil, fmt.Errorf("google: unknown request part type %T", p)
		}
	}
	return splitFunctionResponses(parts), nil
}

// splitFunctionResponses gives function responses their own contents because Gemini reads a
// content holding a functionResponse as model-authored, even with role user.
func splitFunctionResponses(parts []part) []content {
	contents := []content{{Role: "user"}}
	for i, p := range parts {
		if i > 0 && (parts[i-1].FunctionResponse != nil) != (p.FunctionResponse != nil) {
			contents = append(contents, content{Role: "user"})
		}
		last := &contents[len(contents)-1]
		last.Parts = append(last.Parts, p)
	}
	return contents
}

func (model *Model) convertResponse(m ai.ModelResponse) ([]content, error) {
	var parts []part
	for _, p := range m.Parts {
		switch rp := p.(type) {
		case ai.SpeechPart:
			return nil, ai.ErrUnpreparedSpeech
		case ai.TextPart:
			parts = append(parts, part{Text: rp.Content, ThoughtSignature: model.googleThoughtSignature(
				rp.ProviderName, rp.ProviderDetails,
			)})
		case ai.ThinkingPart:
			if !model.matchesGoogleProvider(rp.ProviderName) {
				continue
			}
			parts = append(parts, part{
				Text: rp.Content, Thought: true,
				ThoughtSignature: model.googleThoughtSignature(rp.ProviderName, rp.ProviderDetails),
			})
		case ai.FilePart:
			parts = append(parts, part{
				InlineData: &inlineData{
					MimeType: rp.Content.MediaType,
					Data:     base64.StdEncoding.EncodeToString(rp.Content.Data),
				},
				ThoughtSignature: model.googleThoughtSignature(rp.ProviderName, rp.ProviderDetails),
			})
		case ai.NativeToolCallPart:
			toolType := googleNativeToolType(rp.ToolKind)
			if rp.ProviderName != model.providerName || toolType == "" || googleReconstructedID(rp.ToolName, rp.ToolCallID) {
				continue
			}
			args := map[string]any{}
			if len(rp.Args) > 0 {
				if err := json.Unmarshal(rp.Args, &args); err != nil {
					return nil, fmt.Errorf("google: native tool call args: %w", err)
				}
			}
			parts = append(parts, part{
				ToolCall:         &googleToolCall{ID: rp.ToolCallID, ToolType: toolType, Args: args},
				ThoughtSignature: model.googleThoughtSignature(rp.ProviderName, rp.ProviderDetails),
			})
		case ai.NativeToolReturnPart:
			toolType := googleNativeToolType(rp.ToolKind)
			if rp.ProviderName != model.providerName || toolType == "" || googleReconstructedID(rp.ToolName, rp.ToolCallID) {
				continue
			}
			response := rp.Content
			if result, ok := response.(map[string]any); ok && rp.ToolKind == ai.ToolPartKindWebSearch {
				result = maps.Clone(result)
				delete(result, "sources")
				response = result
			}
			parts = append(parts, part{
				ToolResponse:     &googleToolResponse{ID: rp.ToolCallID, ToolType: toolType, Response: response},
				ThoughtSignature: model.googleThoughtSignature(rp.ProviderName, rp.ProviderDetails),
			})
		case ai.ToolCallPart:
			var args map[string]any
			if len(rp.Args) > 0 {
				if err := json.Unmarshal(rp.Args, &args); err != nil {
					return nil, fmt.Errorf("google: tool call args: %w", err)
				}
			}
			parts = append(parts, part{
				FunctionCall:     &functionCall{ID: rp.ToolCallID, Name: rp.ToolName, Args: args},
				ThoughtSignature: model.googleThoughtSignature(rp.ProviderName, rp.ProviderDetails),
			})
		}
	}
	return []content{{Role: "model", Parts: parts}}, nil
}

// Gemini rejects the IDs the adapter invents when it reconstructs native tool parts from grounding metadata.
func googleReconstructedID(toolName, id string) bool {
	return id == toolName || strings.HasSuffix(id, ":"+toolName)
}

// googleWebSearchResult adds the grounding sources to Gemini's search response. Replay removes them again.
func googleWebSearchResult(response any, metadata map[string]any) any {
	sources := googleWebSearchSources(metadata)
	if len(sources) == 0 {
		return response
	}
	raw, _ := response.(map[string]any)
	result := maps.Clone(raw)
	if result == nil {
		result = map[string]any{}
	}
	result["sources"] = sources
	return result
}

func googleNativeToolType(kind ai.ToolPartKind) string {
	return map[ai.ToolPartKind]string{
		ai.ToolPartKindWebSearch:  "GOOGLE_SEARCH_WEB",
		ai.ToolPartKindWebFetch:   "URL_CONTEXT",
		ai.ToolPartKindFileSearch: "FILE_SEARCH",
	}[kind]
}

func googleNativeToolIdentity(toolType string, payload any) (string, ai.ToolPartKind, bool) {
	if googleMediaProcessingStep(toolType, payload) {
		return googleMediaProcessingToolName, "", true
	}
	identity, ok := map[string]struct {
		name string
		kind ai.ToolPartKind
	}{
		"GOOGLE_SEARCH_WEB": {name: "web_search", kind: ai.ToolPartKindWebSearch},
		"URL_CONTEXT":       {name: "web_fetch", kind: ai.ToolPartKindWebFetch},
		"FILE_SEARCH":       {name: "file_search", kind: ai.ToolPartKindFileSearch},
	}[toolType]
	return identity.name, identity.kind, ok
}

const googleMediaProcessingToolName = "media_processing"

// Gemini omits toolType on agentic media-processing steps, which are the only server-side steps without a payload.
func googleMediaProcessingStep(toolType string, payload any) bool {
	if toolType != "" {
		return toolType == "MEDIA_PROCESSING"
	}
	switch value := payload.(type) {
	case nil:
		return true
	case map[string]any:
		return len(value) == 0
	}
	return false
}

func googleToolType(name, toolType string) string {
	if name == googleMediaProcessingToolName {
		return "MEDIA_PROCESSING"
	}
	return toolType
}

func googleNativeInvocation(p part) bool {
	switch {
	case p.ToolCall != nil:
		return !googleMediaProcessingStep(p.ToolCall.ToolType, p.ToolCall.Args)
	case p.ToolResponse != nil:
		return !googleMediaProcessingStep(p.ToolResponse.ToolType, p.ToolResponse.Response)
	}
	return false
}

func googlePartMetadata(signature, providerName string) (string, map[string]any) {
	if signature == "" {
		return "", nil
	}
	return providerName, map[string]any{"thought_signature": signature}
}

func (model *Model) googleThoughtSignature(providerName string, details map[string]any) string {
	if !model.matchesGoogleProvider(providerName) {
		return ""
	}
	signature, _ := details["thought_signature"].(string)
	return signature
}

func (model *Model) matchesGoogleProvider(providerName string) bool {
	if providerName == "" || providerName == model.providerName {
		return true
	}
	if model.providerName != "google" && model.providerName != "google-cloud" &&
		model.providerName != "google-vertex" && model.providerName != "google-gla" {
		return false
	}
	if model.transport == TransportVertexAI {
		return providerName == "google-cloud" || providerName == "google-vertex"
	}
	return providerName == "google" || providerName == "google-gla"
}

func convertTool(def ai.ToolDefinition) functionDeclaration {
	def, _ = ai.PrepareToolReturnSchema(def, true)
	return functionDeclaration{
		Name:                 def.Name,
		Description:          def.Description,
		ParametersJSONSchema: transformSchema(def.Schema),
		ResponseJSONSchema:   transformSchema(def.ReturnSchema),
	}
}

func supportsStrictTools(name string) bool {
	return googleSupportsThinking(name) && !strings.Contains(strings.ToLower(name), "image") &&
		!strings.Contains(strings.ToLower(name), "gemma")
}

func transformSchema(source map[string]any) map[string]any {
	return jsonschema.Transform(source, func(schema map[string]any) {
		for _, key := range []string{"$schema", "discriminator", "examples", "title", "exclusiveMinimum", "exclusiveMaximum"} {
			delete(schema, key)
		}
		if value, ok := schema["const"]; ok {
			delete(schema, "const")
			schema["enum"] = []any{value}
			if _, ok := schema["type"]; !ok {
				switch value.(type) {
				case string:
					schema["type"] = "string"
				case bool:
					schema["type"] = "boolean"
				case int, int8, int16, int32, int64, uint, uint8, uint16, uint32, uint64:
					schema["type"] = "integer"
				case float32, float64:
					schema["type"] = "number"
				}
			}
		}
		if schema["type"] == "string" {
			if format, ok := schema["format"].(string); ok {
				delete(schema, "format")
				if description, ok := schema["description"].(string); ok && description != "" {
					schema["description"] = fmt.Sprintf("%s (format: %s)", description, format)
				} else {
					schema["description"] = "Format: " + format
				}
			}
		}
	})
}

type generateResponse struct {
	ResponseID   string `json:"responseId"`
	ModelVersion string `json:"modelVersion"`
	Candidates   []struct {
		Content struct {
			Parts []part `json:"parts"`
		} `json:"content"`
		FinishReason       string           `json:"finishReason"`
		SafetyRatings      []map[string]any `json:"safetyRatings"`
		LogprobsResult     map[string]any   `json:"logprobsResult"`
		AvgLogprobs        *float64         `json:"avgLogprobs"`
		GroundingMetadata  map[string]any   `json:"groundingMetadata"`
		URLContextMetadata map[string]any   `json:"urlContextMetadata"`
		ContinuationToken  string           `json:"continuationToken"`
	} `json:"candidates"`
	PromptFeedback struct {
		BlockReason        string           `json:"blockReason"`
		BlockReasonMessage string           `json:"blockReasonMessage"`
		SafetyRatings      []map[string]any `json:"safetyRatings"`
	} `json:"promptFeedback"`
	UsageMetadata googleUsage `json:"usageMetadata"`
}

type googleUsage struct {
	TrafficType                string        `json:"trafficType"`
	PromptTokenCount           int           `json:"promptTokenCount"`
	CandidatesTokenCount       int           `json:"candidatesTokenCount"`
	CachedContentTokenCount    int           `json:"cachedContentTokenCount"`
	ThoughtsTokenCount         int           `json:"thoughtsTokenCount"`
	ToolUsePromptTokenCount    int           `json:"toolUsePromptTokenCount"`
	PromptTokensDetails        []tokenDetail `json:"promptTokensDetails"`
	CacheTokensDetails         []tokenDetail `json:"cacheTokensDetails"`
	CandidatesTokensDetails    []tokenDetail `json:"candidatesTokensDetails"`
	ToolUsePromptTokensDetails []tokenDetail `json:"toolUsePromptTokensDetails"`
}

type tokenDetail struct {
	Modality   string `json:"modality"`
	TokenCount int    `json:"tokenCount"`
}

func (u googleUsage) hasTokens() bool {
	return u.PromptTokenCount != 0 || u.CandidatesTokenCount != 0 || u.CachedContentTokenCount != 0 ||
		u.ThoughtsTokenCount != 0 || u.ToolUsePromptTokenCount != 0 || len(u.PromptTokensDetails) > 0 ||
		len(u.CacheTokensDetails) > 0 || len(u.CandidatesTokensDetails) > 0 || len(u.ToolUsePromptTokensDetails) > 0
}

func (u googleUsage) usage() ai.Usage {
	usage := ai.Usage{
		Requests: 1, InputTokens: u.PromptTokenCount + u.ToolUsePromptTokenCount,
		OutputTokens:    u.CandidatesTokenCount + u.ThoughtsTokenCount,
		CacheReadTokens: u.CachedContentTokenCount, ReasoningTokens: u.ThoughtsTokenCount,
		Details: map[string]int{},
	}
	if u.CachedContentTokenCount != 0 {
		usage.Details["cached_content_tokens"] = u.CachedContentTokenCount
	}
	if u.ThoughtsTokenCount != 0 {
		usage.Details["thoughts_tokens"] = u.ThoughtsTokenCount
	}
	if u.ToolUsePromptTokenCount != 0 {
		usage.Details["tool_use_prompt_tokens"] = u.ToolUsePromptTokenCount
	}
	for _, detail := range u.PromptTokensDetails {
		if detail.Modality != "" && detail.TokenCount != 0 {
			usage.Details[strings.ToLower(detail.Modality)+"_prompt_tokens"] = detail.TokenCount
		}
		if detail.Modality == "AUDIO" {
			usage.InputAudioTokens += detail.TokenCount
		}
	}
	for _, detail := range u.CacheTokensDetails {
		if detail.Modality != "" && detail.TokenCount != 0 {
			usage.Details[strings.ToLower(detail.Modality)+"_cache_tokens"] = detail.TokenCount
		}
		if detail.Modality == "AUDIO" {
			usage.CacheAudioReadTokens += detail.TokenCount
		}
	}
	for _, detail := range u.CandidatesTokensDetails {
		if detail.Modality != "" && detail.TokenCount != 0 {
			usage.Details[strings.ToLower(detail.Modality)+"_candidates_tokens"] = detail.TokenCount
		}
		if detail.Modality == "AUDIO" {
			usage.OutputAudioTokens += detail.TokenCount
		}
	}
	for _, detail := range u.ToolUsePromptTokensDetails {
		if detail.Modality != "" && detail.TokenCount != 0 {
			usage.Details[strings.ToLower(detail.Modality)+"_tool_use_prompt_tokens"] = detail.TokenCount
		}
	}
	return usage
}

func googleFinishReason(reason string) ai.FinishReason {
	return map[string]ai.FinishReason{
		"STOP": ai.FinishReasonStop, "MAX_TOKENS": ai.FinishReasonLength, "CONTINUATION": ai.FinishReasonLength,
		"SAFETY": ai.FinishReasonContentFilter, "RECITATION": ai.FinishReasonContentFilter,
		"BLOCKLIST": ai.FinishReasonContentFilter, "PROHIBITED_CONTENT": ai.FinishReasonContentFilter,
		"SPII": ai.FinishReasonContentFilter, "IMAGE_SAFETY": ai.FinishReasonContentFilter,
		"IMAGE_PROHIBITED_CONTENT": ai.FinishReasonContentFilter, "MODEL_ARMOR": ai.FinishReasonContentFilter,
		"IMAGE_RECITATION": ai.FinishReasonContentFilter,
		"LANGUAGE":         ai.FinishReasonError, "MALFORMED_FUNCTION_CALL": ai.FinishReasonError,
		"UNEXPECTED_TOOL_CALL": ai.FinishReasonError, "TOO_MANY_TOOL_CALLS": ai.FinishReasonError,
		"NO_IMAGE": ai.FinishReasonError, "MALFORMED_RESPONSE": ai.FinishReasonError,
		"MISSING_THOUGHT_SIGNATURE": ai.FinishReasonError,
		"ESCALATION":                ai.FinishReasonContentFilter, "PUP_LIMITED_DISABLED": ai.FinishReasonContentFilter,
	}[reason]
}

func googleWebSearchParts(
	metadata map[string]any, responseID, providerName string, timestamp time.Time,
) (*ai.NativeToolCallPart, *ai.NativeToolReturnPart) {
	rawQueries, ok := metadata["webSearchQueries"].([]any)
	if !ok || len(rawQueries) == 0 {
		return nil, nil
	}
	queries := make([]string, 0, len(rawQueries))
	for _, rawQuery := range rawQueries {
		if query, ok := rawQuery.(string); ok {
			queries = append(queries, query)
		}
	}
	if len(queries) == 0 {
		return nil, nil
	}
	args, _ := json.Marshal(map[string]any{"queries": queries})
	results := googleWebSearchSources(metadata)
	callID := responseID + ":web_search"
	if responseID == "" {
		callID = "web_search"
	}
	call := &ai.NativeToolCallPart{
		ToolName: "web_search", ToolCallID: callID, ToolKind: ai.ToolPartKindWebSearch,
		Args: args, ProviderName: providerName,
	}
	result := &ai.NativeToolReturnPart{
		ToolName: "web_search", ToolCallID: callID, ToolKind: ai.ToolPartKindWebSearch,
		Content: results, Timestamp: timestamp, ProviderName: providerName,
	}
	return call, result
}

func googleWebFetchParts(
	metadata map[string]any, responseID, providerName string, timestamp time.Time,
) (*ai.NativeToolCallPart, *ai.NativeToolReturnPart) {
	rawMetadata, ok := metadata["urlMetadata"].([]any)
	if !ok || len(rawMetadata) == 0 {
		return nil, nil
	}
	urls := make([]string, 0, len(rawMetadata))
	results := make([]map[string]any, 0, len(rawMetadata))
	for _, rawResult := range rawMetadata {
		result, ok := rawResult.(map[string]any)
		if !ok {
			continue
		}
		cloned := make(map[string]any, len(result))
		for key, value := range result {
			cloned[key] = value
		}
		results = append(results, cloned)
		if url, _ := result["retrievedUrl"].(string); url != "" {
			urls = append(urls, url)
		}
	}
	args := json.RawMessage(`{}`)
	if len(urls) > 0 {
		args, _ = json.Marshal(map[string]any{"urls": urls})
	}
	callID := responseID + ":web_fetch"
	if responseID == "" {
		callID = "web_fetch"
	}
	call := &ai.NativeToolCallPart{
		ToolName: "web_fetch", ToolCallID: callID, ToolKind: ai.ToolPartKindWebFetch,
		Args: args, ProviderName: providerName,
	}
	result := &ai.NativeToolReturnPart{
		ToolName: "web_fetch", ToolCallID: callID, ToolKind: ai.ToolPartKindWebFetch,
		Content: results, Timestamp: timestamp, ProviderName: providerName,
	}
	return call, result
}

func cloneGoogleMap(source map[string]any) map[string]any {
	encoded, _ := json.Marshal(source)
	var cloned map[string]any
	_ = json.Unmarshal(encoded, &cloned)
	return cloned
}

func googleFileSearchContexts(metadata map[string]any) []map[string]any {
	rawChunks, ok := metadata["groundingChunks"].([]any)
	if !ok {
		return nil
	}
	var contexts []map[string]any
	for _, rawChunk := range rawChunks {
		chunk, ok := rawChunk.(map[string]any)
		if !ok {
			continue
		}
		rawContext, ok := chunk["retrievedContext"].(map[string]any)
		if !ok {
			continue
		}
		context := cloneGoogleMap(rawContext)
		if store, exists := context["fileSearchStore"]; exists {
			delete(context, "fileSearchStore")
			context["file_search_store"] = store
		}
		if custom, exists := context["customMetadata"]; exists {
			delete(context, "customMetadata")
			context["custom_metadata"] = custom
		}
		contexts = append(contexts, context)
	}
	return contexts
}

func googleFileSearchParts(
	metadata map[string]any, responseID, providerName string, timestamp time.Time,
) (*ai.NativeToolCallPart, *ai.NativeToolReturnPart) {
	contexts := googleFileSearchContexts(metadata)
	if len(contexts) == 0 {
		return nil, nil
	}
	callID := responseID + ":file_search"
	if responseID == "" {
		callID = "file_search"
	}
	call := &ai.NativeToolCallPart{
		ToolName: "file_search", Args: json.RawMessage(`{}`), ToolCallID: callID,
		ToolKind: ai.ToolPartKindFileSearch, ProviderName: providerName,
	}
	result := &ai.NativeToolReturnPart{
		ToolName: "file_search", ToolCallID: callID, ToolKind: ai.ToolPartKindFileSearch,
		Content: contexts, Timestamp: timestamp, ProviderName: providerName,
	}
	return call, result
}

// googleServerCalls pairs Gemini tool responses with their calls, oldest first per kind, because Gemini can omit IDs.
type googleServerCalls map[ai.ToolPartKind][]string

func (calls googleServerCalls) add(kind ai.ToolPartKind, id string) {
	calls[kind] = append(calls[kind], id)
}

func (calls googleServerCalls) pair(kind ai.ToolPartKind, id string) string {
	pending := calls[kind]
	index := 0
	if id != "" {
		index = slices.Index(pending, id)
	}
	if index < 0 || len(pending) == 0 {
		return id
	}
	id = pending[index]
	calls[kind] = slices.Delete(pending, index, index+1)
	return id
}

func googleNativeCallID(id, responseID, toolType string, index int) string {
	if id != "" {
		return id
	}
	prefix := responseID
	if prefix != "" {
		prefix += ":"
	}
	return fmt.Sprintf("%s%s:%d", prefix, strings.ToLower(toolType), index)
}

func googleFileSearchQuery(code string) (string, bool) {
	for _, quote := range []byte{'"', '\''} {
		prefix := "file_search.query(query=" + string(quote)
		start := strings.Index(code, prefix)
		if start < 0 {
			continue
		}
		start += len(prefix)
		var query strings.Builder
		escaped := false
		for index := start; index < len(code); index++ {
			character := code[index]
			if escaped {
				switch character {
				case '\\', '"', '\'':
					query.WriteByte(character)
				default:
					query.WriteByte('\\')
					query.WriteByte(character)
				}
				escaped = false
				continue
			}
			if character == '\\' {
				escaped = true
				continue
			}
			if character == quote {
				return query.String(), true
			}
			query.WriteByte(character)
		}
	}
	return "", false
}

func parseResponse(data []byte, providerName, modelName string, fileSearchEnabled bool) (*ai.ModelResponse, error) {
	var gr generateResponse
	if err := json.Unmarshal(data, &gr); err != nil {
		return nil, &ai.ModelTransportError{ProviderName: providerName, Operation: "parse response", Err: err}
	}
	if len(gr.Candidates) == 0 {
		if gr.PromptFeedback.BlockReason == "" {
			return nil, fmt.Errorf("google: response has no candidates")
		}
		providerDetails := map[string]any{"block_reason": gr.PromptFeedback.BlockReason}
		if gr.UsageMetadata.TrafficType != "" {
			providerDetails["traffic_type"] = gr.UsageMetadata.TrafficType
		}
		if gr.PromptFeedback.BlockReasonMessage != "" {
			providerDetails["block_reason_message"] = gr.PromptFeedback.BlockReasonMessage
		}
		if gr.PromptFeedback.SafetyRatings != nil {
			providerDetails["safety_ratings"] = gr.PromptFeedback.SafetyRatings
		}
		return &ai.ModelResponse{
			ModelName: gr.ModelVersion, Usage: gr.usage(modelName), ProviderDetails: providerDetails,
			ProviderResponseID: gr.ResponseID, FinishReason: ai.FinishReasonContentFilter,
			State: ai.ModelResponseStateComplete,
		}, nil
	}
	providerDetails := map[string]any{}
	if gr.UsageMetadata.TrafficType != "" {
		providerDetails["traffic_type"] = gr.UsageMetadata.TrafficType
	}
	if gr.Candidates[0].FinishReason != "" {
		providerDetails["finish_reason"] = gr.Candidates[0].FinishReason
	}
	if gr.Candidates[0].SafetyRatings != nil {
		providerDetails["safety_ratings"] = gr.Candidates[0].SafetyRatings
	}
	if gr.Candidates[0].LogprobsResult != nil {
		providerDetails["logprobs"] = gr.Candidates[0].LogprobsResult
	}
	if gr.Candidates[0].AvgLogprobs != nil {
		providerDetails["avg_logprobs"] = *gr.Candidates[0].AvgLogprobs
	}
	if gr.Candidates[0].GroundingMetadata != nil {
		providerDetails["grounding_metadata"] = gr.Candidates[0].GroundingMetadata
	}
	if gr.Candidates[0].URLContextMetadata != nil {
		providerDetails["url_context_metadata"] = gr.Candidates[0].URLContextMetadata
	}
	if len(providerDetails) == 0 {
		providerDetails = nil
	}
	resp := &ai.ModelResponse{
		ModelName: gr.ModelVersion, Usage: gr.usage(modelName), Timestamp: time.Now().UTC(),
		ProviderDetails: providerDetails, ProviderResponseID: gr.ResponseID,
		FinishReason: googleFinishReason(gr.Candidates[0].FinishReason), State: ai.ModelResponseStateComplete,
	}
	hasExplicitNativeTools := false
	for _, candidatePart := range gr.Candidates[0].Content.Parts {
		if googleNativeInvocation(candidatePart) {
			hasExplicitNativeTools = true
			break
		}
	}
	fileSearchReconstructed := false
	if !hasExplicitNativeTools {
		if call, returned := googleWebSearchParts(
			gr.Candidates[0].GroundingMetadata, gr.ResponseID, providerName, resp.Timestamp,
		); call != nil {
			resp.Parts = append(resp.Parts, *call, *returned)
		}
		if fileSearchEnabled {
			if call, returned := googleFileSearchParts(
				gr.Candidates[0].GroundingMetadata, gr.ResponseID, providerName, resp.Timestamp,
			); call != nil {
				resp.Parts = append(resp.Parts, *call, *returned)
				fileSearchReconstructed = true
			}
		}
		if call, returned := googleWebFetchParts(
			gr.Candidates[0].URLContextMetadata, gr.ResponseID, providerName, resp.Timestamp,
		); call != nil {
			resp.Parts = append(resp.Parts, *call, *returned)
		}
	}
	lastCodeCallID := ""
	serverCalls := googleServerCalls{}
	mediaCallWithoutID := -1
	lastWebSearchReturn := -1
	for index, p := range gr.Candidates[0].Content.Parts {
		partProviderName, providerDetails := googlePartMetadata(p.ThoughtSignature, providerName)
		switch {
		case p.ExecutableCode != nil:
			if fileSearchEnabled {
				if query, ok := googleFileSearchQuery(p.ExecutableCode.Code); ok {
					if !fileSearchReconstructed {
						callID := googleNativeCallID("", gr.ResponseID, "FILE_SEARCH", index)
						args, _ := json.Marshal(map[string]any{"query": query})
						resp.Parts = append(resp.Parts, ai.NativeToolCallPart{
							ToolName: "file_search", Args: args, ToolCallID: callID,
							ToolKind: ai.ToolPartKindFileSearch, ProviderName: providerName,
						})
					}
					continue
				}
			}
			lastCodeCallID = fmt.Sprintf("%s:code_execution:%d", gr.ResponseID, index)
			if gr.ResponseID == "" {
				lastCodeCallID = fmt.Sprintf("code_execution:%d", index)
			}
			args, _ := json.Marshal(map[string]any{
				"code": p.ExecutableCode.Code, "language": p.ExecutableCode.Language,
			})
			resp.Parts = append(resp.Parts, ai.NativeToolCallPart{
				ToolName: "code_execution", Args: args, ToolCallID: lastCodeCallID,
				ToolKind: ai.ToolPartKindCodeExecution, ProviderName: providerName,
			})
		case p.CodeExecutionResult != nil:
			if lastCodeCallID == "" {
				lastCodeCallID = fmt.Sprintf("%s:code_execution:%d", gr.ResponseID, index)
				if gr.ResponseID == "" {
					lastCodeCallID = fmt.Sprintf("code_execution:%d", index)
				}
			}
			resp.Parts = append(resp.Parts, ai.NativeToolReturnPart{
				ToolName: "code_execution", ToolCallID: lastCodeCallID, ToolKind: ai.ToolPartKindCodeExecution,
				Content: map[string]any{
					"outcome": p.CodeExecutionResult.Outcome, "output": p.CodeExecutionResult.Output,
				},
				Timestamp: resp.Timestamp, ProviderName: providerName,
			})
			lastCodeCallID = ""
		case p.ToolCall != nil:
			name, kind, ok := googleNativeToolIdentity(p.ToolCall.ToolType, p.ToolCall.Args)
			if !ok {
				return nil, fmt.Errorf("google: unknown native tool type %q", p.ToolCall.ToolType)
			}
			callID := googleNativeCallID(p.ToolCall.ID, gr.ResponseID, googleToolType(name, p.ToolCall.ToolType), index)
			args, _ := json.Marshal(p.ToolCall.Args)
			if name == googleMediaProcessingToolName {
				delete(serverCalls, kind)
				mediaCallWithoutID = -1
				if p.ToolCall.ID == "" {
					mediaCallWithoutID = len(resp.Parts)
				}
			}
			resp.Parts = append(resp.Parts, ai.NativeToolCallPart{
				ToolName: name, Args: args, ToolCallID: callID, ToolKind: kind,
				ProviderName: providerName, ProviderDetails: providerDetails,
			})
			serverCalls.add(kind, callID)
		case p.ToolResponse != nil:
			name, kind, ok := googleNativeToolIdentity(p.ToolResponse.ToolType, p.ToolResponse.Response)
			if !ok {
				return nil, fmt.Errorf("google: unknown native tool type %q", p.ToolResponse.ToolType)
			}
			callID := serverCalls.pair(kind, p.ToolResponse.ID)
			if p.ToolResponse.ID != "" && name == googleMediaProcessingToolName && mediaCallWithoutID >= 0 {
				call := resp.Parts[mediaCallWithoutID].(ai.NativeToolCallPart)
				call.ToolCallID = callID
				resp.Parts[mediaCallWithoutID] = call
			}
			if name == googleMediaProcessingToolName {
				delete(serverCalls, kind)
				mediaCallWithoutID = -1
			}
			callID = googleNativeCallID(callID, gr.ResponseID, googleToolType(name, p.ToolResponse.ToolType), index)
			response := p.ToolResponse.Response
			if kind == ai.ToolPartKindFileSearch && response == nil {
				if contexts := googleFileSearchContexts(gr.Candidates[0].GroundingMetadata); len(contexts) > 0 {
					response = contexts
				}
			}
			if kind == ai.ToolPartKindWebSearch {
				lastWebSearchReturn = len(resp.Parts)
			}
			resp.Parts = append(resp.Parts, ai.NativeToolReturnPart{
				ToolName: name, ToolCallID: callID, ToolKind: kind, Content: response,
				Timestamp: resp.Timestamp, ProviderName: providerName, ProviderDetails: providerDetails,
			})
		case p.InlineData != nil:
			if p.Thought {
				continue
			}
			file, err := googleInlineFilePart(*p.InlineData, partProviderName, providerDetails)
			if err != nil {
				return nil, err
			}
			resp.Parts = append(resp.Parts, file)
		case p.FunctionCall != nil:
			if p.FunctionCall.Name == "" {
				return nil, &ai.UnexpectedModelBehaviorError{Message: "google: unsupported response part"}
			}
			// args came from parsed JSON, so re-marshalling cannot fail
			args, _ := json.Marshal(p.FunctionCall.Args)
			resp.Parts = append(resp.Parts, ai.ToolCallPart{
				ToolName: p.FunctionCall.Name, Args: args, ToolCallID: p.FunctionCall.ID,
				ProviderName: partProviderName, ProviderDetails: providerDetails,
			})
		case p.signatureOnly:
			// Vertex AI reports agentic media-processing steps as signature-only parts that it rejects on replay.
		case p.hasText && p.Thought:
			resp.Parts = append(resp.Parts, ai.ThinkingPart{
				Content: p.Text, ProviderName: partProviderName, ProviderDetails: providerDetails,
			})
		case p.hasText:
			if p.Text != "" || providerDetails != nil {
				resp.Parts = append(resp.Parts, ai.TextPart{
					Content: p.Text, ProviderName: partProviderName, ProviderDetails: providerDetails,
				})
			}
		default:
			return nil, &ai.UnexpectedModelBehaviorError{Message: "google: unsupported response part"}
		}
	}
	if lastWebSearchReturn >= 0 {
		returned := resp.Parts[lastWebSearchReturn].(ai.NativeToolReturnPart)
		returned.Content = googleWebSearchResult(returned.Content, gr.Candidates[0].GroundingMetadata)
		resp.Parts[lastWebSearchReturn] = returned
	}
	return resp, nil
}

func googleInlineFilePart(
	data inlineData, providerName string, providerDetails map[string]any,
) (ai.FilePart, error) {
	if data.Data == "" || data.MimeType == "" {
		return ai.FilePart{}, fmt.Errorf("google: inline response data requires data and MIME type")
	}
	decoded, err := base64.StdEncoding.DecodeString(data.Data)
	if err != nil {
		return ai.FilePart{}, fmt.Errorf("google: decode inline response data: %w", err)
	}
	return ai.FilePart{
		Content:      ai.BinaryContent{Data: decoded, MediaType: data.MimeType},
		ProviderName: providerName, ProviderDetails: providerDetails,
	}, nil
}
