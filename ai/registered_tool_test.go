package ai_test

import (
	"context"
	"encoding/json"
	"testing"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/fakes"
)

func TestHasRegisteredTool(t *testing.T) {
	agent := ai.NewAgent[struct{}, string](fakes.NewTestModel())
	if agent.HasRegisteredTool("lookup") {
		t.Fatal("empty agent has a registered tool")
	}
	agent.AddRawTool(ai.ToolDefinition{Name: "lookup", Schema: map[string]any{"type": "object"}}, func(context.Context, json.RawMessage) (any, error) {
		return "ok", nil
	})
	if !agent.HasRegisteredTool("lookup") || agent.HasRegisteredTool("LOOKUP") || agent.HasRegisteredTool("other") {
		t.Fatal("registered tool lookup must be exact")
	}
	if _, err := agent.Run(t.Context(), "hello", struct{}{}); err != nil {
		t.Fatal(err)
	}
	if !agent.HasRegisteredTool("lookup") {
		t.Fatal("registered tool disappeared after a run")
	}
}
