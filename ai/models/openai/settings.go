package openai

import (
	"fmt"
	"maps"

	ai "github.com/Kludex/pydantic-ai-go/ai"
)

// PromptCacheMode selects implicit or caller-authored prompt cache boundaries.
type PromptCacheMode string

const (
	// PromptCacheModeImplicit lets OpenAI select cache boundaries.
	PromptCacheModeImplicit PromptCacheMode = "implicit"
	// PromptCacheModeExplicit uses caller-authored cache markers.
	PromptCacheModeExplicit PromptCacheMode = "explicit"
)

// PromptCacheTTL selects the minimum lifetime of an OpenAI prompt cache entry.
type PromptCacheTTL string

const (
	// PromptCacheTTL30Minutes requests at least 30 minutes of retention.
	PromptCacheTTL30Minutes PromptCacheTTL = "30m"
)

// PromptCacheRetention selects OpenAI's maximum prompt cache retention policy.
type PromptCacheRetention string

const (
	// PromptCacheRetentionInMemory keeps cached prefixes in volatile memory.
	PromptCacheRetentionInMemory PromptCacheRetention = "in_memory"
	// PromptCacheRetention24Hours permits retention for up to 24 hours.
	PromptCacheRetention24Hours PromptCacheRetention = "24h"
)

// TextVerbosity constrains how verbose the model's text response is.
type TextVerbosity string

const (
	// TextVerbosityLow asks for concise responses.
	TextVerbosityLow TextVerbosity = "low"
	// TextVerbosityMedium asks for the model's default level of detail.
	TextVerbosityMedium TextVerbosity = "medium"
	// TextVerbosityHigh asks for detailed responses.
	TextVerbosityHigh TextVerbosity = "high"
)

// ReasoningDeadline selects the deadline for a persistent reasoning Responses turn.
type ReasoningDeadline string

const (
	// ReasoningDeadline24Hours runs a 24-hour persistent reasoning turn on GPT-6.3 Astra.
	ReasoningDeadline24Hours ReasoningDeadline = "24h"
)

// PromptCacheOptions configures request-wide caching for GPT-5.6 and later models.
type PromptCacheOptions struct {
	// Mode selects implicit or explicit breakpoint placement.
	Mode PromptCacheMode `json:"mode,omitempty"`
	// TTL requests the minimum cache lifetime.
	TTL PromptCacheTTL `json:"ttl,omitempty"`
}

// Settings combines portable settings with OpenAI-specific request options.
type Settings struct {
	// Common contains portable model settings.
	Common ai.ModelSettings
	// Prediction supplies expected Chat Completions output.
	Prediction *Prediction
	// TextVerbosity constrains response verbosity. Chat Completions sends it as `verbosity`
	// and Responses as `text.verbosity`. Model support varies.
	TextVerbosity TextVerbosity
	// IncludeRawAnnotations retains Responses text annotations such as citations.
	IncludeRawAnnotations *bool
	// ResponsesInclude requests optional Responses output fields.
	ResponsesInclude []string
	// ReasoningDeadline configures an experimental persistent reasoning turn on Responses.
	// It adds the hosted clock tool and replaces reasoning effort, overriding portable Thinking.
	ReasoningDeadline ReasoningDeadline
	// PromptCacheKey groups requests that should reuse a cached prefix.
	PromptCacheKey string
	// SafetyIdentifier is a stable ID for the end user, which helps OpenAI detect usage policy
	// violations. Chat Completions and Responses send it as `safety_identifier`. Hash the user's
	// username or email address so no identifying information reaches OpenAI.
	SafetyIdentifier string
	// PromptCacheRetention selects the maximum cache retention policy.
	PromptCacheRetention PromptCacheRetention
	// PromptCacheOptions configures GPT-5.6 request-wide caching.
	PromptCacheOptions *PromptCacheOptions
	// CacheInstructions marks the last static instruction boundary on supported models.
	CacheInstructions bool
	// PromptCacheDiagnostics compares Responses requests with prior responses. Nil enables supported endpoints.
	PromptCacheDiagnostics *bool
}

const (
	predictionSetting             = "openai_prediction"
	includeRawAnnotationsSetting  = "openai_include_raw_annotations"
	responsesIncludeSetting       = "openai_responses_include"
	promptCacheKeySetting         = "openai_prompt_cache_key"
	promptCacheRetentionSetting   = "openai_prompt_cache_retention"
	promptCacheOptionsSetting     = "openai_prompt_cache_options"
	cacheInstructionsSetting      = "openai_cache_instructions"
	promptCacheDiagnosticsSetting = "openai_prompt_cache_diagnostics"
	textVerbositySetting          = "openai_text_verbosity"
	safetyIdentifierSetting       = "openai_safety_identifier"
	reasoningDeadlineSetting      = "openai_reasoning_deadline"
)

type promptCacheSettings struct {
	Key                string
	Retention          PromptCacheRetention
	Options            *PromptCacheOptions
	Instructions       bool
	Diagnostics        bool
	portablePrefixOnly bool
}

type portablePromptCacheOptions struct {
	PromptCacheOptions
	prefixOnly bool
}

// Build returns detached portable settings accepted by agents and direct requests.
func (settings Settings) Build() (ai.ModelSettings, error) {
	common := settings.Common.Clone()
	if err := validatePromptCacheRetention(settings.PromptCacheRetention); err != nil {
		return ai.ModelSettings{}, err
	}
	options, err := clonePromptCacheOptions(settings.PromptCacheOptions)
	if err != nil {
		return ai.ModelSettings{}, err
	}
	prediction, err := marshalPrediction(settings.Prediction)
	if err != nil {
		return ai.ModelSettings{}, err
	}
	extra := maps.Clone(common.ExtraBody)
	if extra == nil {
		extra = map[string]any{}
	}
	for _, name := range []string{
		predictionSetting, includeRawAnnotationsSetting, responsesIncludeSetting,
		promptCacheKeySetting, promptCacheRetentionSetting, promptCacheOptionsSetting,
		cacheInstructionsSetting, promptCacheDiagnosticsSetting, textVerbositySetting,
		safetyIdentifierSetting, reasoningDeadlineSetting,
	} {
		if _, exists := extra[name]; exists {
			return ai.ModelSettings{}, fmt.Errorf("openai: setting field %q is reserved", name)
		}
	}
	if settings.CacheInstructions {
		extra[cacheInstructionsSetting] = true
	}
	if settings.TextVerbosity != "" {
		if err := validateTextVerbosity(settings.TextVerbosity); err != nil {
			return ai.ModelSettings{}, err
		}
		extra[textVerbositySetting] = settings.TextVerbosity
	}
	if settings.ReasoningDeadline != "" {
		if err := validateReasoningDeadline(settings.ReasoningDeadline); err != nil {
			return ai.ModelSettings{}, err
		}
		extra[reasoningDeadlineSetting] = settings.ReasoningDeadline
	}
	if settings.PromptCacheDiagnostics != nil {
		extra[promptCacheDiagnosticsSetting] = *settings.PromptCacheDiagnostics
	}
	if prediction != nil {
		if _, exists := extra["prediction"]; exists {
			return ai.ModelSettings{}, fmt.Errorf("openai: extra body field %q conflicts with typed settings", "prediction")
		}
		extra[predictionSetting] = prediction
	}
	if settings.IncludeRawAnnotations != nil {
		extra[includeRawAnnotationsSetting] = *settings.IncludeRawAnnotations
	}
	if len(settings.ResponsesInclude) > 0 {
		included := make([]string, len(settings.ResponsesInclude))
		for index, value := range settings.ResponsesInclude {
			if value == "" {
				return ai.ModelSettings{}, fmt.Errorf("openai: Responses include values cannot be empty")
			}
			included[index] = value
		}
		extra[responsesIncludeSetting] = included
	}
	optionsValue := PromptCacheOptions{}
	if options != nil {
		optionsValue = *options
	}
	values := []struct {
		hidden string
		wire   string
		value  any
		set    bool
	}{
		{hidden: promptCacheKeySetting, wire: "prompt_cache_key", value: settings.PromptCacheKey,
			set: settings.PromptCacheKey != ""},
		{hidden: promptCacheRetentionSetting, wire: "prompt_cache_retention", value: settings.PromptCacheRetention,
			set: settings.PromptCacheRetention != ""},
		{hidden: promptCacheOptionsSetting, wire: "prompt_cache_options", value: optionsValue, set: options != nil},
		{hidden: safetyIdentifierSetting, wire: "safety_identifier", value: settings.SafetyIdentifier,
			set: settings.SafetyIdentifier != ""},
	}
	for _, field := range values {
		if !field.set {
			continue
		}
		if _, exists := extra[field.wire]; exists {
			return ai.ModelSettings{}, fmt.Errorf(
				"openai: extra body field %q conflicts with typed settings", field.wire,
			)
		}
		extra[field.hidden] = field.value
	}
	if len(extra) == 0 {
		extra = nil
	}
	common.ExtraBody = extra
	return common, nil
}

func extractPromptCacheSettings(settings ai.ModelSettings) (ai.ModelSettings, promptCacheSettings, error) {
	settings = settings.Clone()
	extra := maps.Clone(settings.ExtraBody)
	cache := promptCacheSettings{Diagnostics: true}
	for _, field := range []struct {
		name  string
		value *bool
	}{{cacheInstructionsSetting, &cache.Instructions}, {promptCacheDiagnosticsSetting, &cache.Diagnostics}} {
		if value, exists := extra[field.name]; exists {
			delete(extra, field.name)
			boolean, ok := value.(bool)
			if !ok {
				return ai.ModelSettings{}, promptCacheSettings{}, fmt.Errorf("openai: %s must be a boolean", field.name)
			}
			*field.value = boolean
		}
	}
	if value, exists := extra[promptCacheKeySetting]; exists {
		delete(extra, promptCacheKeySetting)
		key, ok := value.(string)
		if !ok {
			return ai.ModelSettings{}, promptCacheSettings{}, fmt.Errorf("openai: prompt cache key must be a string")
		}
		cache.Key = key
	}
	if value, exists := extra[promptCacheRetentionSetting]; exists {
		delete(extra, promptCacheRetentionSetting)
		retention, ok := value.(PromptCacheRetention)
		if !ok {
			return ai.ModelSettings{}, promptCacheSettings{}, fmt.Errorf(
				"openai: prompt cache retention must use PromptCacheRetention",
			)
		}
		if err := validatePromptCacheRetention(retention); err != nil {
			return ai.ModelSettings{}, promptCacheSettings{}, err
		}
		cache.Retention = retention
	}
	if value, exists := extra[promptCacheOptionsSetting]; exists {
		delete(extra, promptCacheOptionsSetting)
		var options PromptCacheOptions
		switch value := value.(type) {
		case PromptCacheOptions:
			options = value
		case portablePromptCacheOptions:
			options = value.PromptCacheOptions
			cache.portablePrefixOnly = value.prefixOnly
		default:
			return ai.ModelSettings{}, promptCacheSettings{}, fmt.Errorf(
				"openai: prompt cache options must use PromptCacheOptions",
			)
		}
		cloned, err := clonePromptCacheOptions(&options)
		if err != nil {
			return ai.ModelSettings{}, promptCacheSettings{}, err
		}
		cache.Options = cloned
	}
	if len(extra) == 0 {
		extra = nil
	}
	settings.ExtraBody = extra
	return settings, cache, nil
}

func clonePromptCacheOptions(options *PromptCacheOptions) (*PromptCacheOptions, error) {
	if options == nil {
		return nil, nil
	}
	cloned := *options
	switch cloned.Mode {
	case "", PromptCacheModeImplicit, PromptCacheModeExplicit:
	default:
		return nil, fmt.Errorf("openai: invalid prompt cache mode %q", cloned.Mode)
	}
	switch cloned.TTL {
	case "", PromptCacheTTL30Minutes:
	default:
		return nil, fmt.Errorf("openai: invalid prompt cache TTL %q", cloned.TTL)
	}
	return &cloned, nil
}

func validatePromptCacheRetention(retention PromptCacheRetention) error {
	switch retention {
	case "", PromptCacheRetentionInMemory, PromptCacheRetention24Hours:
		return nil
	default:
		return fmt.Errorf("openai: invalid prompt cache retention %q", retention)
	}
}

func extractSafetyIdentifier(settings ai.ModelSettings) (ai.ModelSettings, string, error) {
	value, exists := settings.ExtraBody[safetyIdentifierSetting]
	if !exists {
		return settings, "", nil
	}
	settings = settings.Clone()
	delete(settings.ExtraBody, safetyIdentifierSetting)
	if len(settings.ExtraBody) == 0 {
		settings.ExtraBody = nil
	}
	identifier, ok := value.(string)
	if !ok {
		return ai.ModelSettings{}, "", fmt.Errorf("openai: safety identifier must be a string")
	}
	return settings, identifier, nil
}

func extractTextVerbosity(settings ai.ModelSettings) (ai.ModelSettings, TextVerbosity, error) {
	value, exists := settings.ExtraBody[textVerbositySetting]
	if !exists {
		return settings, "", nil
	}
	settings = settings.Clone()
	delete(settings.ExtraBody, textVerbositySetting)
	if len(settings.ExtraBody) == 0 {
		settings.ExtraBody = nil
	}
	verbosity, ok := value.(TextVerbosity)
	if !ok {
		return ai.ModelSettings{}, "", fmt.Errorf("openai: text verbosity must use TextVerbosity")
	}
	return settings, verbosity, validateTextVerbosity(verbosity)
}

func validateTextVerbosity(verbosity TextVerbosity) error {
	switch verbosity {
	case TextVerbosityLow, TextVerbosityMedium, TextVerbosityHigh:
		return nil
	default:
		return fmt.Errorf("openai: invalid text verbosity %q", verbosity)
	}
}

func validateReasoningDeadline(deadline ReasoningDeadline) error {
	switch deadline {
	case ReasoningDeadline24Hours:
		return nil
	default:
		return fmt.Errorf("openai: invalid reasoning deadline %q", deadline)
	}
}
