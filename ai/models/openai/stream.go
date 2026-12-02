package openai

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"iter"
	"net/http"
	"strings"
	"time"
	"unicode/utf8"

	ai "github.com/Kludex/pydantic-ai-go/ai"
)

// StreamRequest implements ai.StreamingModel using server-sent events.
// errMissingFinishReason marks a cut-off stream from a provider that promises a finish reason.
var errMissingFinishReason = errors.New("stream ended without a finish_reason")

func (m *Model) StreamRequest(ctx context.Context, msgs []ai.ModelMessage, params ai.ModelRequestParams) (iter.Seq2[ai.ModelStreamEvent, error], error) {
	payload, err := m.buildPayload(ctx, msgs, params)
	if err != nil {
		return nil, err
	}
	payload.Stream = true
	payload.StreamOptions = &streamOptions{IncludeUsage: true}
	body, err := marshalRequest(payload, payload.ExtraBody)
	if err != nil {
		return nil, fmt.Errorf("openai: marshal request: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, m.baseURL+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	if err := m.configureRequest(req, params.Settings.ExtraHeaders); err != nil {
		return nil, err
	}

	resp, err := m.httpClient.Do(req)
	if err != nil {
		return nil, ai.NewModelTransportError(ctx, m, "request", err)
	}
	if resp.StatusCode != http.StatusOK {
		data, err := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if err != nil {
			return nil, ai.NewModelTransportError(ctx, m, "read error response", err)
		}
		return nil, &APIError{StatusCode: resp.StatusCode, Body: string(data), ProviderName: m.providerName}
	}
	return splitTaggedThinkingEvents(m.eventStream(ctx, resp.Body)), nil
}

type streamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

type chatChunk struct {
	ID                string `json:"id"`
	Model             string `json:"model"`
	Provider          string `json:"provider"`
	Created           int64  `json:"created"`
	ServiceTier       string `json:"service_tier"`
	SystemFingerprint string `json:"system_fingerprint"`
	Choices           []struct {
		Delta struct {
			Content          chatText           `json:"content"`
			Refusal          string             `json:"refusal"`
			ReasoningContent string             `json:"reasoning_content"`
			Reasoning        string             `json:"reasoning"`
			ReasoningText    string             `json:"reasoning_text"`
			ReasoningDetails []reasoningDetail  `json:"reasoning_details"`
			Annotations      []map[string]any   `json:"annotations"`
			ExecutedTools    []chatExecutedTool `json:"executed_tools"`
			ToolCalls        []struct {
				Index    *int   `json:"index"`
				ID       string `json:"id"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
				ExtraContent any `json:"extra_content"`
			} `json:"tool_calls"`
		} `json:"delta"`
		FinishReason       string `json:"finish_reason"`
		NativeFinishReason string `json:"native_finish_reason"`
		Logprobs           *struct {
			Content []map[string]any `json:"content"`
		} `json:"logprobs"`
	} `json:"choices"`
	Usage *chatUsage `json:"usage"`
	XGroq *struct {
		Usage *chatUsage `json:"usage"`
	} `json:"x_groq"`
	Error *chatError `json:"error"`
}

func (m *Model) eventStream(
	ctx context.Context, body io.ReadCloser,
) iter.Seq2[ai.ModelStreamEvent, error] {
	return func(yield func(ai.ModelStreamEvent, error) bool) {
		defer func() { _ = body.Close() }()
		var usage ai.Usage
		modelName := m.name
		responseID := ""
		created := int64(0)
		finishReason := ""
		refusal := ""
		providerDetails := map[string]any{}
		var annotations []map[string]any
		startedTools := map[int]bool{}
		startedExecutedTools := map[int]bool{}
		returnedExecutedTools := map[int]bool{}

		scanner := bufio.NewScanner(body)
		scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
		for scanner.Scan() {
			line := scanner.Text()
			data, ok := strings.CutPrefix(line, "data: ")
			if !ok {
				continue
			}
			if data == "[DONE]" {
				if m.chatCompatibility.RequireFinishReason && finishReason == "" && ctx.Err() == nil {
					yield(nil, ai.NewModelTransportError(ctx, m, "read stream",
						errMissingFinishReason))
					return
				}
				var timestamp time.Time
				if created != 0 {
					timestamp = time.Unix(created, 0).UTC()
					providerDetails["timestamp"] = timestamp
				}
				if refusal != "" {
					delete(providerDetails, "finish_reason")
					providerDetails["refusal"] = refusal
					finishReason = "content_filter"
				} else if finishReason != "" {
					if _, exists := providerDetails["finish_reason"]; !exists || !m.chatCompatibility.ExtendedMetadata {
						providerDetails["finish_reason"] = finishReason
					}
				}
				if len(providerDetails) == 0 {
					providerDetails = nil
				}
				yield(ai.FinishEvent{
					Usage: usage, ModelName: modelName, Timestamp: timestamp,
					ProviderName: m.providerName, ProviderURL: m.baseURL, ProviderDetails: providerDetails,
					ProviderResponseID: responseID, FinishReason: m.chatFinishReason(finishReason),
					State: ai.ModelResponseStateComplete,
				}, nil)
				return
			}
			if !utf8.ValidString(data) {
				yield(nil, &APIError{Body: "stream event is not valid UTF-8", ProviderName: m.providerName})
				return
			}
			var chunk chatChunk
			if err := json.Unmarshal([]byte(data), &chunk); err != nil {
				yield(nil, &APIError{Body: "decode stream event: " + err.Error(), ProviderName: m.providerName})
				return
			}
			if chunk.Error != nil {
				yield(nil, chunk.Error.apiError(m.providerName))
				return
			}
			if m.chatCompatibility.ExtendedMetadata {
				var envelope struct {
					Choices json.RawMessage `json:"choices"`
					Model   string          `json:"model"`
				}
				_ = json.Unmarshal([]byte(data), &envelope)
				if bytes.Equal(bytes.TrimSpace(envelope.Choices), []byte("null")) {
					modelName := envelope.Model
					if modelName == "" {
						modelName = m.name
					}
					yield(nil, &APIError{
						Body:         "returned a response with null choices and no error for model " + modelName,
						ProviderName: m.providerName,
					})
					return
				}
			}
			if chunk.ID != "" {
				responseID = chunk.ID
			}
			if chunk.Model != "" {
				modelName = chunk.Model
			}
			if chunk.Created != 0 {
				created = chunk.Created
			}
			if chunk.ServiceTier != "" {
				providerDetails["service_tier"] = chunk.ServiceTier
			}
			if chunk.SystemFingerprint != "" {
				providerDetails["system_fingerprint"] = chunk.SystemFingerprint
			}
			if m.chatCompatibility.ExtendedMetadata && chunk.Provider != "" {
				providerDetails["downstream_provider"] = chunk.Provider
			}
			chunkUsage := chunk.Usage
			if chunkUsage == nil && m.chatCompatibility.ExecutedTools && chunk.XGroq != nil {
				chunkUsage = chunk.XGroq.Usage
			}
			if chunkUsage != nil {
				usage = chunkUsage.usage(m.chatReasoningOnlyInTotal())
				if m.chatCompatibility.ExtendedMetadata {
					addExtendedChatUsageDetails(providerDetails, *chunkUsage)
				}
			}
			if len(chunk.Choices) == 0 {
				continue
			}
			if chunk.Choices[0].FinishReason != "" {
				finishReason = chunk.Choices[0].FinishReason
			}
			if m.chatCompatibility.ExtendedMetadata && chunk.Choices[0].NativeFinishReason != "" {
				providerDetails["finish_reason"] = chunk.Choices[0].NativeFinishReason
			}
			if chunk.Choices[0].Logprobs != nil {
				logprobs, _ := providerDetails["logprobs"].([]map[string]any)
				providerDetails["logprobs"] = append(logprobs, chunk.Choices[0].Logprobs.Content...)
			}
			delta := chunk.Choices[0].Delta
			if delta.Refusal != "" {
				refusal += delta.Refusal
				finishReason = "content_filter"
			}
			if m.chatCompatibility.ReasoningDetails && len(delta.ReasoningDetails) > 0 {
				for index, detail := range delta.ReasoningDetails {
					part, err := thinkingPartFromReasoningDetail(detail, m.providerName)
					if err != nil {
						yield(nil, err)
						return
					}
					if !yield(ai.ThinkingDeltaEvent{
						PartID: reasoningDetailPartID(detail, index), Delta: part.Content, ID: part.ID,
						SignatureDelta: part.Signature, ProviderName: part.ProviderName,
						ProviderDetails: part.ProviderDetails,
					}, nil) {
						return
					}
				}
			} else {
				if m.chatCompatibility.ReasoningContent && delta.ReasoningContent != "" {
					if !yield(ai.ThinkingDeltaEvent{
						PartID: "thinking", Delta: delta.ReasoningContent, ProviderName: m.providerName,
					}, nil) {
						return
					}
				}
				if m.chatCompatibility.Reasoning && delta.Reasoning != "" {
					if !yield(ai.ThinkingDeltaEvent{
						PartID: "thinking", Delta: delta.Reasoning, ProviderName: m.providerName,
					}, nil) {
						return
					}
				}
				if m.chatCompatibility.ReasoningText && delta.ReasoningText != "" {
					if !yield(ai.ThinkingDeltaEvent{
						PartID: "thinking", Delta: delta.ReasoningText, ID: "reasoning_text",
						ProviderName: m.providerName,
					}, nil) {
						return
					}
				}
				if m.chatCompatibility.ReasoningFallback {
					content, id := delta.Reasoning, "reasoning"
					if content == "" {
						content, id = delta.ReasoningContent, "reasoning_content"
					}
					if content != "" && !yield(ai.ThinkingDeltaEvent{
						PartID: "thinking", Delta: content, ID: id, ProviderName: m.providerName,
					}, nil) {
						return
					}
				}
			}
			if m.chatCompatibility.ExtendedMetadata && len(delta.Annotations) > 0 {
				annotations = append(annotations, delta.Annotations...)
				providerDetails["annotations"] = annotations
			}
			if m.chatCompatibility.ExecutedTools {
				for _, tool := range delta.ExecutedTools {
					call, result, ok, err := m.executedToolParts(tool)
					if err != nil {
						yield(nil, err)
						return
					}
					if !ok {
						continue
					}
					partID := fmt.Sprintf("executed:%d:call", tool.Index)
					if !startedExecutedTools[tool.Index] {
						startedExecutedTools[tool.Index] = true
						if !yield(ai.ToolCallStartEvent{
							PartID: partID, ToolName: call.ToolName, ToolCallID: call.ToolCallID,
							ToolKind: call.ToolKind, ID: call.ID, ProviderName: call.ProviderName,
							ProviderDetails: call.ProviderDetails, Native: true,
						}, nil) || !yield(ai.ToolCallDeltaEvent{
							PartID: partID, ArgsDelta: string(call.Args),
						}, nil) {
							return
						}
					}
					_, resultAvailable := executedToolContent(tool)
					if resultAvailable && !returnedExecutedTools[tool.Index] {
						returnedExecutedTools[tool.Index] = true
						if !yield(ai.NativeToolReturnEvent{
							PartID: fmt.Sprintf("executed:%d:return", tool.Index), Part: result,
						}, nil) {
							return
						}
					}
				}
			}
			if delta.Content != "" {
				if !yield(ai.TextDeltaEvent{
					PartID: "text", Delta: string(delta.Content), ProviderName: m.providerName,
				}, nil) {
					return
				}
			}
			for _, call := range delta.ToolCalls {
				// Gemini omits the index, so a named call without one starts a new sequential part.
				partID, start := "", call.Function.Name != ""
				if call.Index != nil {
					partID = fmt.Sprintf("tool:%d", *call.Index)
					start = !startedTools[*call.Index]
					startedTools[*call.Index] = true
				}
				if start {
					if !yield(ai.ToolCallStartEvent{
						PartID: partID, ToolName: call.Function.Name, ToolCallID: call.ID,
						ProviderName: m.providerName, ProviderDetails: toolCallProviderDetails(call.ExtraContent),
					}, nil) {
						return
					}
				}
				if call.Function.Arguments != "" {
					if !yield(ai.ToolCallDeltaEvent{PartID: partID, ArgsDelta: call.Function.Arguments}, nil) {
						return
					}
				}
			}
		}
		if err := scanner.Err(); err != nil {
			yield(nil, ai.NewModelTransportError(ctx, m, "read stream", err))
			return
		}
		if m.chatCompatibility.RequireFinishReason && finishReason == "" && ctx.Err() == nil {
			yield(nil, ai.NewModelTransportError(ctx, m, "read stream", errMissingFinishReason))
			return
		}
		var timestamp time.Time
		if created != 0 {
			timestamp = time.Unix(created, 0).UTC()
			providerDetails["timestamp"] = timestamp
		}
		if finishReason != "" {
			providerDetails["finish_reason"] = finishReason
		}
		if len(providerDetails) == 0 {
			providerDetails = nil
		}
		yield(ai.FinishEvent{
			Usage: usage, ModelName: modelName, Timestamp: timestamp,
			ProviderName: m.providerName, ProviderURL: m.baseURL, ProviderDetails: providerDetails,
			ProviderResponseID: responseID, FinishReason: m.chatFinishReason(finishReason),
			State: ai.ModelResponseStateComplete,
		}, nil)
	}
}
