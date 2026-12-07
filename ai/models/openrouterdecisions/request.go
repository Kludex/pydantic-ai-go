package openrouterdecisions

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"net/http"
	"slices"
	"strings"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/internal/decision"
)

type wireResponse struct {
	ID      string                         `json:"id"`
	Model   *string                        `json:"model"`
	Answers map[string]decision.WireAnswer `json:"answers"`
	Usage   *struct {
		InputTokens  int      `json:"input_tokens"`
		OutputTokens int      `json:"output_tokens"`
		Cost         *float64 `json:"cost"`
		IsBYOK       bool     `json:"is_byok"`
		CostDetails  *struct {
			UpstreamInferenceCost *float64 `json:"upstream_inference_cost"`
		} `json:"cost_details"`
		InputTokensDetails *struct {
			CachedTokens int `json:"cached_tokens"`
		} `json:"input_tokens_details"`
	} `json:"usage"`
}

func (model *Model) call(
	ctx context.Context,
	state any,
	questions map[string]decision.Question,
	_ []ai.BinaryContent,
	settings ai.ModelSettings,
) (decision.Response, error) {
	body := map[string]any{"state": state, "model": model.name, "questions": questions}
	maps.Copy(body, settings.ExtraBody)
	data, err := json.Marshal(body)
	if err != nil {
		return decision.Response{}, fmt.Errorf("openrouter decisions: encode request: %w", err)
	}
	if _, overridden := settings.ExtraBody["questions"]; overridden {
		if questions, err = decision.SentQuestions(data); err != nil {
			return decision.Response{}, fmt.Errorf("openrouter decisions: %w", err)
		}
	}
	endpoint := model.provider.BaseURL + "/systemone"
	if len(model.provider.Query) > 0 {
		endpoint += "?" + model.provider.Query.Encode()
	}
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(data))
	if err != nil {
		return decision.Response{}, fmt.Errorf("openrouter decisions: %w", err)
	}
	request.Header = model.provider.Headers.Clone()
	if request.Header == nil {
		request.Header = make(http.Header)
	}
	request.Header.Set("Content-Type", "application/json")
	request.Header.Set("Accept", "application/json")
	if model.provider.APIKey != "" && request.Header.Get("Authorization") == "" {
		request.Header.Set("Authorization", "Bearer "+model.provider.APIKey)
	}
	if model.provider.PrepareRequest != nil {
		if err := model.provider.PrepareRequest(request); err != nil {
			return decision.Response{}, err
		}
	}
	for key, value := range settings.ExtraHeaders {
		request.Header.Set(key, value)
	}
	response, err := model.provider.HTTPClient.Do(request)
	if err != nil {
		return decision.Response{}, ai.NewModelTransportError(ctx, model, "request", err)
	}
	defer func() { _ = response.Body.Close() }()
	data, err = io.ReadAll(response.Body)
	if err != nil {
		return decision.Response{}, ai.NewModelTransportError(ctx, model, "read response", err)
	}
	if response.StatusCode < http.StatusOK || response.StatusCode >= http.StatusMultipleChoices {
		return decision.Response{}, &APIError{
			StatusCode: response.StatusCode, ModelName: model.name, Body: string(data), Headers: response.Header.Clone(),
		}
	}
	var wire wireResponse
	if err := json.Unmarshal(data, &wire); err != nil {
		return decision.Response{}, invalidResponse(err)
	}
	if wire.Model == nil || wire.Answers == nil || wire.Usage == nil {
		return decision.Response{}, invalidResponse(fmt.Errorf("missing model, answers, or usage"))
	}
	usage := ai.Usage{Requests: 1, InputTokens: wire.Usage.InputTokens, OutputTokens: wire.Usage.OutputTokens}
	if details := wire.Usage.InputTokensDetails; details != nil {
		usage.CacheReadTokens = details.CachedTokens
	}
	if usage.InputTokens < 0 || usage.OutputTokens < 0 || usage.CacheReadTokens < 0 {
		return decision.Response{}, invalidResponse(fmt.Errorf("usage tokens must be non-negative integers"))
	}
	if cost := wire.Usage.Cost; cost != nil {
		total := *cost
		// With a BYOK key, cost is only OpenRouter's fee; the upstream provider bills the inference to the key.
		if details := wire.Usage.CostDetails; wire.Usage.IsBYOK && details != nil && details.UpstreamInferenceCost != nil {
			total += *details.UpstreamInferenceCost
		}
		usage.CostUSD = &total
	}
	var refused []string
	for name, answer := range wire.Answers {
		if _, asked := questions[name]; asked && answer.Type == "refusal" {
			refused = append(refused, name)
		}
	}
	if len(refused) > 0 {
		questions = maps.Clone(questions)
		for _, name := range refused {
			delete(questions, name)
			delete(wire.Answers, name)
		}
	}
	answers, err := decision.DecodeAnswers(questions, wire.Answers)
	if err != nil {
		return decision.Response{}, invalidResponse(err)
	}
	if len(refused) > 0 {
		slices.Sort(refused)
		return decision.Response{}, ai.NewContentFilterError(
			"Content filter triggered. OpenRouter declined to answer: "+strings.Join(refused, ", "),
			ai.ModelResponse{
				ModelName: *wire.Model, ProviderName: providerName, ProviderURL: model.ProviderURL(),
				ProviderResponseID: wire.ID, FinishReason: ai.FinishReasonContentFilter, Usage: usage,
				ProviderDetails: map[string]any{"refused_questions": refused},
			},
		)
	}
	return decision.Response{Answers: answers, Model: *wire.Model, ProviderResponseID: wire.ID, Usage: usage}, nil
}

func invalidResponse(err error) error {
	return &ai.UnexpectedModelBehaviorError{Message: "openrouter decisions: invalid response: " + err.Error()}
}
