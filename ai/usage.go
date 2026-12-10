package ai

import (
	"encoding/json"
	"fmt"
)

// Usage counts model requests and tokens across a run.
// The zero value is an empty count.
type Usage struct {
	// Requests is the number of model generation requests.
	Requests int `json:"requests,omitempty"`
	// ToolCalls is the number of successful local tool calls.
	ToolCalls int `json:"tool_calls,omitempty"`
	// InputTokens is the provider-reported input token count.
	InputTokens int `json:"input_tokens,omitempty"`
	// CacheWriteTokens is the number of input tokens written to a provider cache.
	CacheWriteTokens int `json:"cache_write_tokens,omitempty"`
	// CacheWrite1HTokens is the subset written with a one-hour retention period.
	CacheWrite1HTokens int `json:"cache_write_1h_tokens,omitempty"`
	// CacheReadTokens is the number of input tokens read from a provider cache.
	CacheReadTokens int `json:"cache_read_tokens,omitempty"`
	// InputAudioTokens is the audio subset of input tokens.
	InputAudioTokens int `json:"input_audio_tokens,omitempty"`
	// InputImageTokens is the image subset of input tokens.
	InputImageTokens int `json:"input_image_tokens,omitempty"`
	// CacheAudioReadTokens is the audio subset read from a provider cache.
	CacheAudioReadTokens int `json:"cache_audio_read_tokens,omitempty"`
	// CacheImageReadTokens is the image subset read from a provider cache.
	CacheImageReadTokens int `json:"cache_image_read_tokens,omitempty"`
	// OutputTokens is the provider-reported output token count.
	OutputTokens int `json:"output_tokens,omitempty"`
	// OutputAudioTokens is the audio subset of output tokens.
	OutputAudioTokens int `json:"output_audio_tokens,omitempty"`
	// ReasoningTokens is the reasoning subset of output tokens.
	ReasoningTokens int `json:"reasoning_tokens,omitempty"`
	// AcceptedPredictionTokens counts accepted predicted-output tokens.
	AcceptedPredictionTokens int `json:"accepted_prediction_tokens,omitempty"`
	// RejectedPredictionTokens counts rejected predicted-output tokens.
	RejectedPredictionTokens int `json:"rejected_prediction_tokens,omitempty"`
	// AudioSeconds is the billed duration for models priced by audio time.
	AudioSeconds float64 `json:"audio_seconds,omitempty"`
	// Details preserves provider-specific integer counters by name.
	Details map[string]int `json:"details,omitempty"`
	// CostUSD is the known request cost in US dollars. Nil means unknown.
	CostUSD *float64 `json:"cost,omitempty"`
}

// UnmarshalJSON accepts the upstream cost field and the legacy Go cost_usd alias.
func (u *Usage) UnmarshalJSON(data []byte) error {
	type usageAlias Usage
	var decoded usageAlias
	if err := json.Unmarshal(data, &decoded); err != nil {
		return err
	}
	if decoded.CostUSD == nil {
		var legacy struct {
			CostUSD *float64 `json:"cost_usd"`
		}
		if err := json.Unmarshal(data, &legacy); err != nil {
			return err
		}
		decoded.CostUSD = legacy.CostUSD
	}
	*u = Usage(decoded)
	return nil
}

// Clone returns a detached usage value.
func (u Usage) Clone() Usage {
	if u.Details != nil {
		details := make(map[string]int, len(u.Details))
		for key, value := range u.Details {
			details[key] = value
		}
		u.Details = details
	}
	if u.CostUSD != nil {
		cost := *u.CostUSD
		u.CostUSD = &cost
	}
	return u
}

// IsZero reports whether usage contains no counts, details, or known cost.
func (u Usage) IsZero() bool {
	return u.Requests == 0 && u.ToolCalls == 0 && u.InputTokens == 0 && u.CacheWriteTokens == 0 &&
		u.CacheWrite1HTokens == 0 && u.CacheReadTokens == 0 && u.InputAudioTokens == 0 && u.InputImageTokens == 0 &&
		u.CacheAudioReadTokens == 0 && u.CacheImageReadTokens == 0 && u.OutputTokens == 0 &&
		u.OutputAudioTokens == 0 && u.ReasoningTokens == 0 && u.AcceptedPredictionTokens == 0 &&
		u.RejectedPredictionTokens == 0 && u.AudioSeconds == 0 && len(u.Details) == 0 && u.CostUSD == nil
}

// TotalTokens returns input plus output tokens.
func (u Usage) TotalTokens() int { return u.InputTokens + u.OutputTokens }

// CacheHitRatio returns the fraction of input tokens read from a provider cache.
func (u Usage) CacheHitRatio() float64 {
	if u.InputTokens == 0 {
		return 0
	}
	return float64(u.CacheReadTokens) / float64(u.InputTokens)
}

// Add accumulates another usage count into u.
func (u *Usage) Add(other Usage) {
	u.Requests += other.Requests
	u.ToolCalls += other.ToolCalls
	u.InputTokens += other.InputTokens
	u.CacheWriteTokens += other.CacheWriteTokens
	u.CacheWrite1HTokens += other.CacheWrite1HTokens
	u.CacheReadTokens += other.CacheReadTokens
	u.InputAudioTokens += other.InputAudioTokens
	u.InputImageTokens += other.InputImageTokens
	u.CacheAudioReadTokens += other.CacheAudioReadTokens
	u.CacheImageReadTokens += other.CacheImageReadTokens
	u.OutputTokens += other.OutputTokens
	u.OutputAudioTokens += other.OutputAudioTokens
	u.ReasoningTokens += other.ReasoningTokens
	u.AcceptedPredictionTokens += other.AcceptedPredictionTokens
	u.RejectedPredictionTokens += other.RejectedPredictionTokens
	u.AudioSeconds += other.AudioSeconds
	if len(other.Details) > 0 {
		if u.Details == nil {
			u.Details = make(map[string]int, len(other.Details))
		}
		for key, value := range other.Details {
			u.Details[key] += value
		}
	}
	if other.CostUSD != nil {
		cost := *other.CostUSD
		if u.CostUSD != nil {
			cost += *u.CostUSD
		}
		u.CostUSD = &cost
	}
}

// usageBeyond is usage less baseline, the inverse of Add for token counts and
// details. Requests and tool calls are kept, so a resuming request still counts,
// and cost is subtracted only when both are known, so an unknown baseline errs
// towards counting too much.
func usageBeyond(usage, baseline Usage) Usage {
	beyond := usage.Clone()
	beyond.InputTokens -= baseline.InputTokens
	beyond.CacheWriteTokens -= baseline.CacheWriteTokens
	beyond.CacheWrite1HTokens -= baseline.CacheWrite1HTokens
	beyond.CacheReadTokens -= baseline.CacheReadTokens
	beyond.InputAudioTokens -= baseline.InputAudioTokens
	beyond.InputImageTokens -= baseline.InputImageTokens
	beyond.CacheAudioReadTokens -= baseline.CacheAudioReadTokens
	beyond.CacheImageReadTokens -= baseline.CacheImageReadTokens
	beyond.OutputTokens -= baseline.OutputTokens
	beyond.OutputAudioTokens -= baseline.OutputAudioTokens
	beyond.ReasoningTokens -= baseline.ReasoningTokens
	beyond.AcceptedPredictionTokens -= baseline.AcceptedPredictionTokens
	beyond.RejectedPredictionTokens -= baseline.RejectedPredictionTokens
	beyond.AudioSeconds -= baseline.AudioSeconds
	if len(baseline.Details) > 0 {
		if beyond.Details == nil {
			beyond.Details = make(map[string]int, len(baseline.Details))
		}
		for key, value := range baseline.Details {
			beyond.Details[key] -= value
		}
	}
	if beyond.CostUSD != nil && baseline.CostUSD != nil {
		*beyond.CostUSD -= *baseline.CostUSD
	}
	return beyond
}

func modelRequestAttemptsUsage(attempts []ModelRequestAttempt) Usage {
	var usage Usage
	for _, attempt := range attempts {
		if attempt.Usage == nil {
			continue
		}
		attributed := attempt.Usage.Clone()
		attributed.Requests = 0
		attributed.ToolCalls = 0
		usage.Add(attributed)
	}
	return usage
}

// UsageLimits bounds a run. The zero value means unlimited.
type UsageLimits struct {
	// RequestLimit caps model generation requests. Zero disables the limit.
	RequestLimit int
	// InputTokenLimit caps cumulative input tokens. Zero disables the limit.
	InputTokenLimit int
	// OutputTokenLimit caps cumulative output tokens. Zero disables the limit. A response is kept
	// when it crosses the limit, since its output is unknown until it arrives, but output usage
	// already over the limit, such as a conversation's, refuses the next request before it is sent.
	OutputTokenLimit int
	// TotalTokenLimit caps cumulative input and output tokens. Zero disables the limit.
	TotalTokenLimit int
	// PerRequestInputTokenLimit caps one request context. Zero disables the limit. A response merged
	// from several provider requests is checked against its MarkInitialInputTokens tokens.
	PerRequestInputTokenLimit int
	// CountTokensBeforeRequest checks projected input tokens and cost before generation.
	CountTokensBeforeRequest bool
	// ToolCallLimit caps successful local calls. Nil disables the limit.
	ToolCallLimit *int
	// CostLimitUSD caps known run cost in US dollars. Nil disables the limit.
	CostLimitUSD *float64
}

func (l UsageLimits) checkBeforeRequest(u Usage) error {
	if l.RequestLimit > 0 && u.Requests >= l.RequestLimit {
		return fmt.Errorf(
			"%w: the next request would exceed request limit %d", ErrUsageLimitExceeded, l.RequestLimit,
		)
	}
	if l.OutputTokenLimit > 0 && u.OutputTokens > l.OutputTokenLimit {
		return fmt.Errorf(
			"%w: the next request would exceed output token limit %d (output tokens %d)",
			ErrUsageLimitExceeded, l.OutputTokenLimit, u.OutputTokens,
		)
	}
	return nil
}

func (l UsageLimits) checkCountedRequest(current Usage, counted Usage) error {
	if l.PerRequestInputTokenLimit > 0 && counted.InputTokens > l.PerRequestInputTokenLimit {
		return usageLimitError("per-request input token", counted.InputTokens, l.PerRequestInputTokenLimit)
	}
	projected := current
	projected.Add(counted)
	if l.InputTokenLimit > 0 && projected.InputTokens > l.InputTokenLimit {
		return usageLimitError("input token", projected.InputTokens, l.InputTokenLimit)
	}
	if l.TotalTokenLimit > 0 && projected.TotalTokens() > l.TotalTokenLimit {
		return usageLimitError("total token", projected.TotalTokens(), l.TotalTokenLimit)
	}
	if l.CostLimitUSD != nil && projected.CostUSD != nil && *projected.CostUSD > *l.CostLimitUSD {
		return fmt.Errorf("%w: cost $%g exceeds limit $%g", ErrUsageLimitExceeded, *projected.CostUSD, *l.CostLimitUSD)
	}
	return nil
}

func (l UsageLimits) checkResponse(response ModelResponse) error {
	inputTokens := contextInputTokens(response)
	if l.PerRequestInputTokenLimit > 0 && inputTokens > l.PerRequestInputTokenLimit {
		return usageLimitError("per-request input token", inputTokens, l.PerRequestInputTokenLimit)
	}
	return nil
}

// MarkInitialInputTokens records on response the input tokens of the first of several provider
// requests merged into it, such as a Google long decode. The response's Usage sums the input of
// every request, which is what they cost but overstates the context the model was given, so
// ContextWindowUsed and UsageLimits.PerRequestInputTokenLimit read these tokens instead.
func MarkInitialInputTokens(response *ModelResponse, inputTokens int) {
	stampFallbackMetadata(response, "initial_input_tokens", inputTokens)
}

func contextInputTokens(response ModelResponse) int {
	namespace, _ := response.Metadata["__pydantic_ai__"].(map[string]any)
	switch tokens := namespace["initial_input_tokens"].(type) {
	case int:
		return tokens
	case float64:
		return int(tokens)
	}
	return response.Usage.InputTokens
}

func (l UsageLimits) check(u Usage) error {
	switch {
	case l.RequestLimit > 0 && u.Requests > l.RequestLimit:
		return usageLimitError("request", u.Requests, l.RequestLimit)
	case l.InputTokenLimit > 0 && u.InputTokens > l.InputTokenLimit:
		return usageLimitError("input token", u.InputTokens, l.InputTokenLimit)
	case l.OutputTokenLimit > 0 && u.OutputTokens > l.OutputTokenLimit:
		return usageLimitError("output token", u.OutputTokens, l.OutputTokenLimit)
	case l.TotalTokenLimit > 0 && u.TotalTokens() > l.TotalTokenLimit:
		return usageLimitError("total token", u.TotalTokens(), l.TotalTokenLimit)
	case l.CostLimitUSD != nil && u.CostUSD != nil && *u.CostUSD > *l.CostLimitUSD:
		return fmt.Errorf("%w: cost $%g exceeds limit $%g", ErrUsageLimitExceeded, *u.CostUSD, *l.CostLimitUSD)
	}
	return nil
}

func usageLimitError(kind string, used, limit int) error {
	return fmt.Errorf("%w: %s count %d exceeds limit %d", ErrUsageLimitExceeded, kind, used, limit)
}
