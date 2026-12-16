package openai

import (
	"encoding/json"
	"maps"
	"time"

	ai "github.com/Kludex/pydantic-ai-go/ai"
)

func isPersistentTimingType(kind string) bool {
	switch kind {
	case "reasoning_deadline", "current_time_reminder", "clock_call", "clock_call_output":
		return true
	default:
		return false
	}
}

func persistentTimingPart(raw json.RawMessage, providerName string, timestamp time.Time) (ai.ResponsePart, bool) {
	if len(raw) == 0 {
		return nil, false
	}
	var data map[string]any
	if err := json.Unmarshal(raw, &data); err != nil {
		return nil, false
	}
	kind, _ := data["type"].(string)
	if !isPersistentTimingType(kind) {
		return nil, false
	}
	id, _ := data["id"].(string)
	details := map[string]any{"timing_item": data}
	switch kind {
	case "clock_call":
		callID, _ := data["call_id"].(string)
		return ai.NativeToolCallPart{
			ToolName: "clock", Args: json.RawMessage(`{}`), ToolCallID: callID, ID: id,
			ProviderName: providerName, ProviderDetails: details,
		}, true
	case "clock_call_output":
		callID, _ := data["call_id"].(string)
		return ai.NativeToolReturnPart{
			ToolName: "clock", ToolCallID: callID, Content: data["output"], Timestamp: timestamp,
			ProviderName: providerName, ProviderDetails: details,
		}, true
	default:
		return ai.ThinkingPart{ID: id, ProviderName: providerName, ProviderDetails: details}, true
	}
}

func persistentTimingInput(details map[string]any) (map[string]any, bool) {
	data, ok := details["timing_item"].(map[string]any)
	if !ok {
		return nil, false
	}
	kind, _ := data["type"].(string)
	if !isPersistentTimingType(kind) {
		return nil, false
	}
	return maps.Clone(data), true
}

func persistentReasoning(deadline ReasoningDeadline) *responsesReasoning {
	return &responsesReasoning{
		Experimental: map[string]any{
			"persistent": map[string]any{"deadline": string(deadline)},
		},
	}
}
