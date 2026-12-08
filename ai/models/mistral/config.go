package mistral

import (
	"net/http"
	"net/url"
	"os"
	"strings"

	ai "github.com/Kludex/pydantic-ai-go/ai"
)

// Option configures a Mistral model.
type Option func(*Model)

// WithAPIKey sets the API key. The default is MISTRAL_API_KEY.
func WithAPIKey(key string) Option { return func(model *Model) { model.apiKey = key } }

// WithBaseURL points the model at a Mistral-compatible API root.
func WithBaseURL(baseURL string) Option {
	if baseURL == "" {
		panic("mistral: base URL must not be empty")
	}
	return func(model *Model) { model.baseURL = strings.TrimRight(baseURL, "/") }
}

// WithHTTPClient sets the caller-owned HTTP client.
func WithHTTPClient(client *http.Client) Option {
	return func(model *Model) { model.httpClient = client }
}

// WithProvider configures a Mistral-compatible endpoint.
func WithProvider(provider ProviderConfig) Option {
	if provider.Name == "" {
		panic("mistral: provider name must not be empty")
	}
	if provider.BaseURL == "" {
		panic("mistral: provider base URL must not be empty")
	}
	provider = provider.Clone()
	return func(model *Model) {
		model.providerName = provider.Name
		model.baseURL = strings.TrimRight(provider.BaseURL, "/")
		model.apiKey = provider.APIKey
		if provider.HTTPClient != nil {
			model.httpClient = provider.HTTPClient
		}
		model.headers = provider.Headers.Clone()
		model.prepareRequest = provider.PrepareRequest
	}
}

// WithDefaultSettings sets request defaults overridden by agent and run settings.
func WithDefaultSettings(settings ai.ModelSettings) Option {
	settings = settings.Clone()
	return func(model *Model) { model.defaultSettings = settings.Clone() }
}

// WithUserMessageAfterToolMessage sets whether the endpoint accepts a user
// message right after a tool message. When it does not, requests put an
// assistant "OK" message between the two, which endpoints that reject the
// sequence with "Unexpected role 'user' after role 'tool'" need. The default
// is true on Mistral's own API (api.mistral.ai) and false on any other host,
// since a self-hosted or Mistral-compatible endpoint may still reject it.
func WithUserMessageAfterToolMessage(supported bool) Option {
	return func(model *Model) { model.userAfterTool = &supported }
}

// NewProviderConfig returns reusable Mistral endpoint and environment configuration.
func NewProviderConfig() ProviderConfig {
	baseURL := os.Getenv("MISTRAL_BASE_URL")
	if baseURL == "" {
		baseURL = defaultBaseURL
	}
	return ProviderConfig{
		Name: "mistral", BaseURL: strings.TrimRight(baseURL, "/"), APIKey: os.Getenv("MISTRAL_API_KEY"),
	}
}

// NewModel creates a Mistral model, such as mistral-large-latest.
func NewModel(name string, options ...Option) *Model {
	provider := NewProviderConfig()
	model := &Model{
		name: name, providerName: provider.Name, baseURL: provider.BaseURL,
		apiKey: provider.APIKey, httpClient: http.DefaultClient,
	}
	for _, option := range options {
		option(model)
	}
	return model
}

// Name returns the configured model name.
func (model *Model) Name() string { return model.name }

// ProviderName returns the durable provider identity.
func (model *Model) ProviderName() string { return model.providerName }

func (model *Model) acceptsUserAfterTool() bool {
	if model.userAfterTool != nil {
		return *model.userAfterTool
	}
	parsed, err := url.Parse(model.baseURL)
	return err == nil && parsed.Hostname() == "api.mistral.ai"
}

// ProviderURL returns the configured Mistral API URL.
func (model *Model) ProviderURL() string { return model.baseURL }

// DefaultModelSettings returns a detached settings snapshot.
func (model *Model) DefaultModelSettings() ai.ModelSettings { return model.defaultSettings.Clone() }

// ModelProfile reports that Mistral models accept tool call IDs of exactly nine letters and digits.
// Requests rewrite IDs from other providers to fit, so a history started elsewhere keeps working.
func (*Model) ModelProfile() ai.ModelProfile {
	return ai.ModelProfile{DefaultOutputMode: ai.OutputModeTool, ToolCallIDLength: 9}
}
