// Package openrouter implements ai.Model against OpenRouter's Chat Completions API.
package openrouter

import (
	"context"
	"fmt"
	"iter"
	"maps"
	"net/http"
	"os"
	"strings"
	"time"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/internal/inlinesystem"
	"github.com/Kludex/pydantic-ai-go/ai/models/openai"
)

const defaultBaseURL = "https://openrouter.ai/api/v1"

// Model calls models routed through OpenRouter.
type Model struct {
	*ai.ModelWrapper
	model *openai.Model
}

type config struct {
	options        []openai.Option
	appURL         string
	appTitle       string
	attributionSet bool
}

// Option configures an OpenRouter model.
type Option func(*config)

// WithAPIKey sets the API key. The default is OPENROUTER_API_KEY.
func WithAPIKey(key string) Option {
	return func(config *config) { config.options = append(config.options, openai.WithAPIKey(key)) }
}

// WithBaseURL points the model at an OpenRouter-compatible endpoint.
func WithBaseURL(baseURL string) Option {
	return func(config *config) { config.options = append(config.options, openai.WithBaseURL(baseURL)) }
}

// WithHTTPClient sets the HTTP client used for requests.
func WithHTTPClient(client *http.Client) Option {
	return func(config *config) { config.options = append(config.options, openai.WithHTTPClient(client)) }
}

// WithProvider configures a gateway while retaining OpenRouter request semantics.
func WithProvider(provider openai.ProviderConfig) Option {
	option := openai.WithProvider(provider)
	return func(config *config) { config.options = append(config.options, option) }
}

// WithDefaultSettings sets request defaults overridden by agent and run settings.
func WithDefaultSettings(settings ai.ModelSettings) Option {
	settings = settings.Clone()
	return func(config *config) {
		config.options = append(config.options, openai.WithDefaultSettings(settings))
	}
}

// WithAppAttribution identifies the application to OpenRouter rankings and analytics.
func WithAppAttribution(url string, title string) Option {
	return func(config *config) {
		config.appURL = url
		config.appTitle = title
		config.attributionSet = true
	}
}

// NewProviderConfig returns reusable OpenRouter endpoint and environment configuration.
func NewProviderConfig() openai.ProviderConfig {
	headers := http.Header{}
	if appURL := os.Getenv("OPENROUTER_APP_URL"); appURL != "" {
		headers.Set("HTTP-Referer", appURL)
	}
	if appTitle := os.Getenv("OPENROUTER_APP_TITLE"); appTitle != "" {
		headers.Set("X-Title", appTitle)
	}
	return openai.ProviderConfig{
		Name: "openrouter", BaseURL: defaultBaseURL, APIKey: os.Getenv("OPENROUTER_API_KEY"), Headers: headers,
	}
}

// NewModel creates a model. OpenRouter names use the "provider/model" form.
func NewModel(name string, options ...Option) *Model {
	configuration := config{}
	for _, option := range options {
		option(&configuration)
	}
	provider := NewProviderConfig()
	if configuration.attributionSet {
		provider.Headers = http.Header{}
		if configuration.appURL != "" {
			provider.Headers.Set("HTTP-Referer", configuration.appURL)
		}
		if configuration.appTitle != "" {
			provider.Headers.Set("X-Title", configuration.appTitle)
		}
	}
	openAIOptions := []openai.Option{
		openai.WithProvider(provider),
		openai.WithChatCompatibility(openai.ChatCompatibility{
			Reasoning: true, ReasoningDetails: true, LegacyMaxTokens: true, ExtendedMetadata: true,
			VideoInput: true, FileURLInput: true,
			NativeToolFunc: openRouterNativeTool,
			FinishReasons:  map[string]ai.FinishReason{"error": ai.FinishReasonError},
		}),
	}
	if strings.HasPrefix(strings.TrimPrefix(name, "~"), "mistralai/") {
		openAIOptions = append(openAIOptions, openai.WithToolCallIDLength(9))
	}
	openAIOptions = append(openAIOptions, configuration.options...)
	model := openai.NewModel(name, openAIOptions...)
	return &Model{ModelWrapper: ai.WrapModel(model), model: model}
}

// ModelProfile returns downstream cache defaults with the wrapped model behavior.
func (model *Model) ModelProfile() ai.ModelProfile {
	profile := model.ModelWrapper.ModelProfile()
	provider, routedModel, found := strings.Cut(strings.TrimPrefix(model.Name(), "~"), "/")
	if !found {
		return profile
	}
	switch {
	case provider == "anthropic":
		profile.DefaultCacheRetention = 5 * time.Minute
		profile.SupportsCache = true
		profile.SupportedCacheRetentions = []ai.CacheRetention{ai.CacheRetention5Minutes, ai.CacheRetention1Hour}
	case provider == "google" && (strings.HasPrefix(routedModel, "gemini-2.5") ||
		strings.HasPrefix(routedModel, "gemini-3") || strings.HasPrefix(routedModel, "gemini-4")):
		profile.DefaultCacheRetention = 5 * time.Minute
		profile.SupportsCache = true
	case provider == "openai" && (strings.HasPrefix(routedModel, "gpt-5.6") ||
		strings.HasPrefix(routedModel, "gpt-6-astra") || strings.HasPrefix(routedModel, "gpt-6-sol") ||
		strings.HasPrefix(routedModel, "gpt-6-luna") || strings.HasPrefix(routedModel, "gpt-6.1-sol")):
		profile.DefaultCacheRetention = 30 * time.Minute
	}
	return profile
}

// SupportsNativeTool reports native tools rendered by OpenRouter.
func (*Model) SupportsNativeTool(tool ai.NativeTool) bool {
	if err := ai.ValidateNativeTools([]ai.NativeTool{tool}); err != nil {
		return false
	}
	switch tool := tool.CloneNativeTool().(type) {
	case ai.WebSearchTool:
		return tool.ExternalWebAccess == nil || *tool.ExternalWebAccess
	case ai.AdvisorTool:
		return true
	default:
		return false
	}
}

// CacheRetention reports the longest downstream prompt-cache lifetime.
func (model *Model) CacheRetention(settings ai.ModelSettings) (time.Duration, bool) {
	return model.PromptCacheRetention(settings)
}

// PromptCacheRetention reports the longest downstream prompt-cache lifetime.
//
// Deprecated: use CacheRetention.
func (model *Model) PromptCacheRetention(settings ai.ModelSettings) (time.Duration, bool) {
	settings, err := model.translateCache(settings)
	if err != nil {
		return 0, false
	}
	_, cache, err := extractCacheSettings(settings)
	if err != nil {
		return 0, false
	}
	provider, _, found := strings.Cut(strings.TrimPrefix(model.Name(), "~"), "/")
	if !found {
		return 0, false
	}
	if provider != "anthropic" {
		return 0, false
	}
	values := []CacheTTL{cache[cacheInstructionsKey], cache[cacheMessagesKey], cache[cacheToolsKey]}
	for _, value := range values {
		if value == CacheTTL1Hour {
			return time.Hour, true
		}
	}
	for _, value := range values {
		if value == CacheTTL5Minutes {
			return 5 * time.Minute, true
		}
	}
	return 0, false
}

// Request implements ai.Model.
func (model *Model) Request(
	ctx context.Context, messages []ai.ModelMessage, params ai.ModelRequestParams,
) (*ai.ModelResponse, error) {
	messages, scopedTail := inlinesystem.Rewrite(messages)
	ctx, prepared, err := model.prepareParams(ctx, params, scopedTail)
	if err != nil {
		return nil, err
	}
	return model.model.Request(ctx, messages, prepared)
}

// StreamRequest implements ai.StreamingModel.
func (model *Model) StreamRequest(
	ctx context.Context, messages []ai.ModelMessage, params ai.ModelRequestParams,
) (iter.Seq2[ai.ModelStreamEvent, error], error) {
	messages, scopedTail := inlinesystem.Rewrite(messages)
	ctx, prepared, err := model.prepareParams(ctx, params, scopedTail)
	if err != nil {
		return nil, err
	}
	return model.model.StreamRequest(ctx, messages, prepared)
}

func (model *Model) prepareParams(
	ctx context.Context, params ai.ModelRequestParams, scopedTail []string,
) (context.Context, ai.ModelRequestParams, error) {
	params, err := ai.ResolveNativeToolPreferences(model, params)
	if err != nil {
		return ctx, ai.ModelRequestParams{}, err
	}
	name := strings.TrimPrefix(model.Name(), "~")
	provider, routedModel, found := strings.Cut(name, "/")
	if !found || provider == "" || routedModel == "" {
		return ctx, ai.ModelRequestParams{}, fmt.Errorf(
			"openrouter: model name %q must use the provider/model form", model.Name(),
		)
	}
	translated, err := model.translateCache(params.Settings)
	if err != nil {
		return ctx, ai.ModelRequestParams{}, err
	}
	settings, err := prepareSettings(translated)
	if err != nil {
		return ctx, ai.ModelRequestParams{}, err
	}
	settings, cacheSettings, err := extractCacheSettings(settings)
	if err != nil {
		return ctx, ai.ModelRequestParams{}, err
	}
	params = transformSchemas(params, provider, routedModel)
	// These routes reason by default and answer a forced tool choice while reasoning with a 400.
	rejectsForcingWhileReasoning := provider == "qwen" && strings.HasPrefix(strings.ToLower(routedModel), "qwen3.8-flash")
	thinkingActive := rejectsForcingWhileReasoning
	if reasoning, exists := settings.ExtraBody["reasoning"]; exists {
		switch reasoning := reasoning.(type) {
		case Reasoning:
			thinkingActive = reasoning.IsEnabled()
		case *Reasoning:
			thinkingActive = reasoning != nil && reasoning.IsEnabled()
		case map[string]any:
			enabled, hasEnabled := reasoning["enabled"].(bool)
			effort, _ := reasoning["effort"].(string)
			thinkingActive = len(reasoning) > 0 && (!hasEnabled || enabled) && effort != string(ReasoningEffortNone)
		default:
			thinkingActive = reasoning != nil
		}
	}
	if (provider == "anthropic" || rejectsForcingWhileReasoning) && thinkingActive {
		conflict := ""
		switch choice := settings.ExtraBody["tool_choice"].(type) {
		case string:
			if choice == "required" {
				conflict = fmt.Sprintf("tool choice %q cannot be forced", choice)
			}
		case []string, []any:
			conflict = "specific tools cannot be forced"
		}
		if conflict != "" && rejectsForcingWhileReasoning {
			return ctx, ai.ModelRequestParams{}, &openai.RequestRejectedError{
				ModelName: model.Name(), Reason: conflict + " while reasoning; use auto or disable thinking",
			}
		}
		if conflict != "" {
			return ctx, ai.ModelRequestParams{}, fmt.Errorf(
				"openrouter: %s with Anthropic thinking; use auto or disable thinking", conflict,
			)
		}
		if params.OutputTool != nil && !params.AllowText {
			params.AllowText = true
			if _, explicit := settings.ExtraBody["tool_choice"]; !explicit {
				settings.ExtraBody = maps.Clone(settings.ExtraBody)
				if settings.ExtraBody == nil {
					settings.ExtraBody = map[string]any{}
				}
				settings.ExtraBody["tool_choice"] = "auto"
			}
		}
	}
	cache := openai.ChatPromptCache{}
	switch provider {
	case "anthropic":
		cache = openai.ChatPromptCache{
			InstructionsTTL: string(cacheSettings[cacheInstructionsKey]),
			MessagesTTL:     string(cacheSettings[cacheMessagesKey]),
			ToolsTTL:        string(cacheSettings[cacheToolsKey]),
			IncludeTTL:      true, SupportsDynamicInstructions: true,
			ExplicitMarkerStyle: openai.ChatPromptCacheMarkerControl, MaxPoints: 4,
		}
	case "google":
		cache = openai.ChatPromptCache{
			InstructionsTTL:     string(cacheSettings[cacheInstructionsKey]),
			MessagesTTL:         string(cacheSettings[cacheMessagesKey]),
			ExplicitMarkerStyle: openai.ChatPromptCacheMarkerControl,
		}
	case "openai":
		routedModel = strings.ToLower(routedModel)
		if strings.HasPrefix(routedModel, "gpt-5.6") || strings.HasPrefix(routedModel, "gpt-6-astra") ||
			strings.HasPrefix(routedModel, "gpt-6-sol") || strings.HasPrefix(routedModel, "gpt-6-luna") ||
			strings.HasPrefix(routedModel, "gpt-6.1-sol") {
			// OpenRouter turns cache_control into OpenAI breakpoints, without a TTL. OpenAI keeps only a
			// request's last four, which would drop the instruction breakpoint first.
			cache = openai.ChatPromptCache{
				InstructionsTTL:     string(cacheSettings[cacheInstructionsKey]),
				MessagesTTL:         string(cacheSettings[cacheMessagesKey]),
				ExplicitMarkerStyle: openai.ChatPromptCacheMarkerControl, MaxPoints: 4,
			}
		}
	}
	cache.RequestScopedTail = scopedTail
	params.Settings = settings
	return openai.WithChatPromptCache(ctx, cache), params, nil
}
