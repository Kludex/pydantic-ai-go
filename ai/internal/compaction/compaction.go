// Package compaction prepares the history that follows a provider's compaction boundary.
package compaction

import (
	"slices"

	ai "github.com/Kludex/pydantic-ai-go/ai"
)

// RestateInstructions sends instructions again at the end of the first request in after, the
// history that follows a compaction boundary. The boundary carries the instructions in force when
// it was made, at the authority the provider gives it, so one changed since would lose to it.
// The restatement is the same text on every request after that boundary, so the prompt cache keeps it.
func RestateInstructions(after []ai.ModelMessage, instructions string) []ai.ModelMessage {
	if instructions == "" {
		return after
	}
	for index, message := range after {
		request, ok := message.(ai.ModelRequest)
		if !ok {
			continue
		}
		request.Parts = append(slices.Clone(request.Parts), ai.SystemPromptPart{
			Content: instructions, Timestamp: request.Timestamp,
		})
		after = slices.Clone(after)
		after[index] = request
		return after
	}
	return after
}
