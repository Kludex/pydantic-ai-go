package ai

import (
	"fmt"
	"slices"

	"github.com/Kludex/pydantic-ai-go/ai/internal/toolcallid"
)

// The prompt cache is keyed on request bytes, so results go out in call order however history stored them.
func orderToolResultsByCall(messages []ModelMessage) {
	for index := 1; index < len(messages); index++ {
		request, isRequest := messages[index].(ModelRequest)
		response, followsResponse := messages[index-1].(ModelResponse)
		if !isRequest || !followsResponse {
			continue
		}
		order := make(map[string]int)
		for _, part := range response.Parts {
			if call, ok := part.(ToolCallPart); ok && call.ToolCallID != "" {
				if _, seen := order[call.ToolCallID]; !seen {
					order[call.ToolCallID] = len(order)
				}
			}
		}
		var slots []int
		var results []RequestPart
		for partIndex, part := range request.Parts {
			if _, answers := order[resultToolCallID(part)]; answers {
				slots = append(slots, partIndex)
				results = append(results, part)
			}
		}
		slices.SortStableFunc(results, func(a, b RequestPart) int {
			return order[resultToolCallID(a)] - order[resultToolCallID(b)]
		})
		for resultIndex, slot := range slots {
			request.Parts[slot] = results[resultIndex]
		}
	}
}

func resultToolCallID(part RequestPart) string {
	switch part := part.(type) {
	case ToolReturnPart:
		return part.ToolCallID
	case RetryPromptPart:
		if part.ToolName != "" {
			return part.ToolCallID
		}
	}
	return ""
}

// Replacements are assigned in history order, so an earlier ID never changes as the history grows.
func fitToolCallIDs(messages []ModelMessage, length int, restricted bool) error {
	mapper := toolcallid.NewMapper(length, restricted)
	fit := func(id string) (string, error) {
		replacement, ok := mapper.Fit(id)
		if !ok {
			return "", fmt.Errorf(
				"ai: the message history has more distinct tool call IDs than fit in %d alphanumeric characters "+
					"(the profile's ToolCallIDLength)", length,
			)
		}
		return replacement, nil
	}
	var err error
	for _, message := range messages {
		switch message := message.(type) {
		case ModelRequest:
			for index, part := range message.Parts {
				switch part := part.(type) {
				case ToolReturnPart:
					part.ToolCallID, err = fit(part.ToolCallID)
					message.Parts[index] = part
				case RetryPromptPart:
					if part.ToolName != "" || part.ToolCallID != "" {
						part.ToolCallID, err = fit(part.ToolCallID)
						message.Parts[index] = part
					}
				}
				if err != nil {
					return err
				}
			}
		case ModelResponse:
			for index, part := range message.Parts {
				if call, ok := part.(ToolCallPart); ok {
					if call.ToolCallID, err = fit(call.ToolCallID); err != nil {
						return err
					}
					message.Parts[index] = call
				}
			}
		}
	}
	return nil
}
