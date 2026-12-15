package ai

import (
	"encoding/json"
	"maps"
)

// Thinking IDs that name how thinking is sent back rather than an item the provider stored.
var kindThinkingPartIDs = map[string]struct{}{
	"redacted_thinking": {}, "redacted_content": {}, "content": {}, "reasoning": {}, "reasoning_content": {},
}

// Provider details keys that hold a label or the provider's own signature, not a reference to its state.
var keptPartDetailsKeys = map[string]struct{}{
	"phase": {}, "tool_plan": {}, "type": {}, "format": {}, "index": {}, "thought_signature": {},
}

func withoutProviderPartState(parts []ResponsePart) []ResponsePart {
	searchCalls, searchReturns := map[string]struct{}{}, map[string]struct{}{}
	for _, part := range parts {
		switch part := part.(type) {
		case NativeToolCallPart:
			if part.ToolKind == ToolPartKindToolSearch {
				searchCalls[part.ToolCallID] = struct{}{}
			}
		case NativeToolReturnPart:
			if part.ToolKind == ToolPartKindToolSearch {
				searchReturns[part.ToolCallID] = struct{}{}
			}
		}
	}
	paired := func(kind ToolPartKind, id string) bool {
		_, called := searchCalls[id]
		_, returned := searchReturns[id]
		return kind == ToolPartKindToolSearch && called && returned
	}
	kept := make([]ResponsePart, 0, len(parts))
	for _, part := range parts {
		switch part := part.(type) {
		case NativeToolCallPart:
			if paired(part.ToolKind, part.ToolCallID) {
				var args struct {
					Queries []string `json:"queries"`
				}
				_ = json.Unmarshal(part.Args, &args)
				part.Args, _ = json.Marshal(map[string]any{"queries": args.Queries})
				part.ID, part.ProviderDetails = "", toolSearchStrategyDetails(part.ProviderDetails)
				kept = append(kept, part)
			}
		case NativeToolReturnPart:
			if paired(part.ToolKind, part.ToolCallID) {
				var result ToolSearchResult
				encoded, _ := json.Marshal(part.Content)
				if text, isText := part.Content.(string); isText {
					encoded = []byte(text)
				}
				_ = json.Unmarshal(encoded, &result)
				if result.DiscoveredTools == nil {
					result.DiscoveredTools = []ToolSearchMatch{}
				}
				part.Content = result
				part.ProviderDetails = toolSearchStrategyDetails(part.ProviderDetails)
				kept = append(kept, part)
			}
		case TextPart:
			part.ID, part.ProviderDetails = "", keptPartDetails(part.ProviderDetails)
			kept = append(kept, part)
		case ThinkingPart:
			if _, kind := kindThinkingPartIDs[part.ID]; !kind {
				part.ID = ""
			}
			part.ProviderDetails = keptPartDetails(part.ProviderDetails)
			kept = append(kept, part)
		case FilePart:
			part.ID, part.ProviderDetails = "", keptPartDetails(part.ProviderDetails)
			kept = append(kept, part)
		case SpeechPart:
			part.ID, part.ProviderDetails = "", keptPartDetails(part.ProviderDetails)
			kept = append(kept, part)
		case ToolCallPart:
			part.ID, part.ProviderDetails = "", keptPartDetails(part.ProviderDetails)
			kept = append(kept, part)
		default:
			kept = append(kept, part)
		}
	}
	return kept
}

func toolSearchStrategyDetails(details map[string]any) map[string]any {
	if strategy, _ := details["strategy"].(string); strategy == "bm25" || strategy == "regex" {
		return map[string]any{"strategy": strategy}
	}
	return nil
}

func keptPartDetails(details map[string]any) map[string]any {
	kept := maps.Clone(details)
	maps.DeleteFunc(kept, func(key string, value any) bool {
		_, keep := keptPartDetailsKeys[key]
		return !keep && (key != "extra_content" || !isThoughtSignatureExtraContent(value))
	})
	if len(kept) == 0 {
		return nil
	}
	return kept
}

// Gemini's OpenAI-compatible API returns {"google": {"thought_signature": "..."}} on a tool
// call and rejects the next request without it.
func isThoughtSignatureExtraContent(value any) bool {
	content, ok := value.(map[string]any)
	if !ok || len(content) != 1 {
		return false
	}
	google, ok := content["google"].(map[string]any)
	if !ok || len(google) != 1 {
		return false
	}
	_, ok = google["thought_signature"].(string)
	return ok
}
