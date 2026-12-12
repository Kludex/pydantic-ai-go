package ai

import (
	"net/url"
	"strconv"
	"strings"

	"go.opentelemetry.io/otel/attribute"
)

func modelSettingAttributes(settings ModelSettings) []attribute.KeyValue {
	attributes := make([]attribute.KeyValue, 0, 8)
	if settings.MaxTokens != 0 {
		attributes = append(attributes, attribute.Int("gen_ai.request.max_tokens", settings.MaxTokens))
	}
	if settings.Temperature != nil {
		attributes = append(attributes, attribute.Float64("gen_ai.request.temperature", *settings.Temperature))
	}
	if settings.TopP != nil {
		attributes = append(attributes, attribute.Float64("gen_ai.request.top_p", *settings.TopP))
	}
	if settings.Seed != nil {
		attributes = append(attributes, attribute.Int("gen_ai.request.seed", *settings.Seed))
	}
	if settings.PresencePenalty != nil {
		attributes = append(attributes, attribute.Float64("gen_ai.request.presence_penalty", *settings.PresencePenalty))
	}
	if settings.FrequencyPenalty != nil {
		attributes = append(attributes, attribute.Float64("gen_ai.request.frequency_penalty", *settings.FrequencyPenalty))
	}
	if len(settings.StopSequences) > 0 {
		attributes = append(attributes, attribute.StringSlice("gen_ai.request.stop_sequences", settings.StopSequences))
	}
	return attributes
}

func responseTelemetryAttributes(response *ModelResponse) []attribute.KeyValue {
	attributes := usageTelemetryAttributes(response.Usage, "gen_ai.usage.")
	if response.ProviderName != "" {
		attributes = append(attributes,
			attribute.String("gen_ai.provider.name", response.ProviderName),
			attribute.String("gen_ai.system", response.ProviderName),
		)
	}
	if parsed, err := url.Parse(response.ProviderURL); err == nil && parsed.Hostname() != "" {
		attributes = append(attributes, attribute.String("server.address", parsed.Hostname()))
		if port, err := strconv.Atoi(parsed.Port()); err == nil && port != 0 {
			attributes = append(attributes, attribute.Int("server.port", port))
		}
	}
	if response.ModelName != "" {
		attributes = append(attributes, attribute.String("gen_ai.response.model", response.ModelName))
	}
	if response.ProviderResponseID != "" {
		attributes = append(attributes, attribute.String("gen_ai.response.id", response.ProviderResponseID))
	}
	if response.FinishReason != "" {
		attributes = append(attributes, attribute.StringSlice(
			"gen_ai.response.finish_reasons", []string{string(response.FinishReason)},
		))
	}
	if response.Usage.CostUSD != nil {
		attributes = append(attributes, attribute.Float64("operation.cost", *response.Usage.CostUSD))
	} else if calculation, err := response.Price(); err == nil {
		attributes = append(attributes, attribute.Float64("operation.cost", calculation.TotalPrice))
	}
	return attributes
}

func usageTelemetryAttributes(usage Usage, prefix string) []attribute.KeyValue {
	attributes := make([]attribute.KeyValue, 0, 12+len(usage.Details))
	if usage.InputTokens != 0 {
		attributes = append(attributes, attribute.Int(prefix+"input_tokens", usage.InputTokens))
	}
	if usage.OutputTokens != 0 {
		attributes = append(attributes, attribute.Int(prefix+"output_tokens", usage.OutputTokens))
	}
	if usage.ReasoningTokens != 0 {
		attributes = append(attributes, attribute.Int(prefix+"reasoning.output_tokens", usage.ReasoningTokens))
	}
	if usage.CacheWriteTokens != 0 {
		attributes = append(attributes, attribute.Int(prefix+"cache_creation.input_tokens", usage.CacheWriteTokens))
	}
	if usage.CacheReadTokens != 0 {
		attributes = append(attributes, attribute.Int(prefix+"cache_read.input_tokens", usage.CacheReadTokens))
	}
	details := make(map[string]int, len(usage.Details)+11)
	for key, value := range usage.Details {
		details[key] = value
	}
	for key, value := range map[string]int{
		"cache_write_tokens": usage.CacheWriteTokens, "cache_write_1h_tokens": usage.CacheWrite1HTokens,
		"cache_read_tokens": usage.CacheReadTokens, "input_audio_tokens": usage.InputAudioTokens,
		"input_image_tokens": usage.InputImageTokens, "cache_audio_read_tokens": usage.CacheAudioReadTokens,
		"cache_image_read_tokens": usage.CacheImageReadTokens,
		"output_audio_tokens":     usage.OutputAudioTokens, "reasoning_tokens": usage.ReasoningTokens,
		"accepted_prediction_tokens": usage.AcceptedPredictionTokens,
		"rejected_prediction_tokens": usage.RejectedPredictionTokens,
	} {
		if value != 0 {
			details[key] = value
		}
	}
	if usage.AudioSeconds != 0 {
		attributes = append(attributes, attribute.Float64(prefix+"details.audio_seconds", usage.AudioSeconds))
	}
	for key, value := range details {
		if key == "input_tokens" || key == "output_tokens" {
			continue
		}
		attributes = append(attributes, attribute.Int(prefix+"details."+key, value))
	}
	return attributes
}

func telemetryToolDefinitions(params ModelRequestParams) string {
	definitions := make([]map[string]any, 0, len(params.Tools)+1)
	for _, tool := range params.Tools {
		definitions = append(definitions, telemetryToolDefinition(tool))
	}
	if params.OutputTool != nil {
		definitions = append(definitions, telemetryToolDefinition(*params.OutputTool))
	}
	if len(definitions) == 0 {
		return ""
	}
	return telemetryJSON(definitions)
}

func telemetryToolDefinition(tool ToolDefinition) map[string]any {
	definition := map[string]any{"type": "function", "name": tool.Name}
	if tool.Description != "" {
		definition["description"] = tool.Description
	}
	if tool.Schema != nil {
		definition["parameters"] = tool.Schema
	}
	return definition
}

func telemetryRequestParameters(params ModelRequestParams, includeContent bool) string {
	var parts any = cloneInstructionParts(params.InstructionParts)
	if !includeContent {
		redacted := make([]map[string]any, len(params.InstructionParts))
		for index, part := range params.InstructionParts {
			redacted[index] = map[string]any{"dynamic": part.Dynamic, "name": part.Name, "id": part.ID}
		}
		parts = redacted
	}
	value := map[string]any{
		"function_tools": params.Tools, "deferred_tools": params.DeferredTools,
		"output_tool": params.OutputTool, "output_schema": params.OutputSchema,
		"output_mode": params.OutputMode, "allow_text_output": params.AllowText,
		"instruction_parts": parts,
	}
	return telemetryJSON(value)
}

// systemInstructionAttributes records one text part per non-blank instruction and, for parts that
// carry identities, who contributed each one. Identities hold no content, so they are always recorded.
func systemInstructionAttributes(
	parts []InstructionPart, identified, includeContent bool, properties map[string]any,
) []attribute.KeyValue {
	texts := make([]map[string]any, 0, len(parts))
	identities := make([]map[string]any, 0, len(parts))
	for _, part := range parts {
		if strings.TrimSpace(part.Content) == "" {
			continue
		}
		texts = append(texts, map[string]any{"type": "text", "content": part.Content})
		identities = append(identities, instructionIdentity(part))
	}
	if len(texts) == 0 {
		return nil
	}
	var attributes []attribute.KeyValue
	if includeContent {
		attributes = append(attributes, attribute.String("gen_ai.system_instructions", telemetryJSON(texts)))
		properties["gen_ai.system_instructions"] = map[string]any{"type": "array"}
	}
	if identified {
		attributes = append(attributes, attribute.String("pydantic_ai.instructions", telemetryJSON(identities)))
		properties["pydantic_ai.instructions"] = map[string]any{"type": "array"}
	}
	return attributes
}

func instructionIdentity(part InstructionPart) map[string]any {
	identity := map[string]any{"source": nil, "name": nil, "dynamic": part.Dynamic}
	if part.ID == nil {
		return identity
	}
	source := map[string]any{"kind": string(part.ID.Source.Kind)}
	if part.ID.Source.ID != "" {
		source["id"] = part.ID.Source.ID
	}
	identity["source"] = source
	if part.ID.Name != "" {
		identity["name"] = part.ID.Name
	}
	return identity
}

// requestInstructionParts returns the parts a request sent, or its joined instructions as one
// unidentified part when it carries no parts, as a direct request may.
func requestInstructionParts(params ModelRequestParams) ([]InstructionPart, bool) {
	if params.InstructionParts != nil {
		return params.InstructionParts, true
	}
	return []InstructionPart{{Content: params.Instructions}}, false
}
