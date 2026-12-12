package agui_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/fakes"
	"github.com/Kludex/pydantic-ai-go/ai/ui/agui"
)

func TestFrontendToolCollision(t *testing.T) {
	for _, transport := range []string{"http", "stream"} {
		for _, name := range []string{"lookup", "browser_lookup"} {
			t.Run(transport+"/"+name, func(t *testing.T) {
				requests, calls := 0, 0
				model := fakes.NewFunctionModel(func(context.Context, []ai.ModelMessage, ai.ModelRequestParams) (*ai.ModelResponse, error) {
					requests++
					return &ai.ModelResponse{Parts: []ai.ResponsePart{ai.TextPart{Content: "done"}}}, nil
				})
				agent := ai.NewAgent[struct{}, string](model)
				adapter := agui.NewAdapter(agent, agui.Config{})
				// Registration after adapter construction must still be visible.
				agent.AddRawTool(ai.ToolDefinition{Name: "lookup", Schema: map[string]any{"type": "object"}}, func(context.Context, json.RawMessage) (any, error) {
					calls++
					return "server", nil
				})
				input := agui.RunAgentInput{
					Messages: []agui.Message{{ID: "user", Role: "user", Content: "hello"}},
					Tools:    []agui.FrontendTool{{Name: name, Parameters: map[string]any{"type": "object"}}},
				}
				collision := name == "lookup"
				if transport == "http" {
					body, err := json.Marshal(input)
					if err != nil {
						t.Fatal(err)
					}
					req := httptest.NewRequest(http.MethodPost, "/", bytes.NewReader(body))
					req.Header.Set("Content-Type", "application/json")
					rec := httptest.NewRecorder()
					adapter.Handler(struct{}{}).ServeHTTP(rec, req)
					if collision {
						if rec.Code != http.StatusBadRequest || strings.Contains(rec.Body.String(), "RUN_STARTED") || strings.Contains(rec.Header().Get("Content-Type"), "text/event-stream") || !strings.Contains(rec.Body.String(), name) {
							t.Errorf("want plain HTTP 400 naming the collision before SSE, got %d %v %s", rec.Code, rec.Header(), rec.Body.String())
						}
					} else if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "RUN_FINISHED") {
						t.Errorf("valid request failed: %d %s", rec.Code, rec.Body.String())
					}
				} else {
					var events []agui.Event
					var got error
					for event, err := range adapter.RunStream(t.Context(), input, struct{}{}) {
						events = append(events, event)
						got = err
					}
					if collision {
						if !errors.Is(got, agui.ErrInvalidInput) || len(events) != 1 || events[0].Type != agui.EventRunError || !strings.Contains(got.Error(), name) {
							t.Errorf("want one pre-stream ErrInvalidInput naming the collision, got %v %+v", got, events)
						}
					} else if got != nil || len(events) < 2 || events[0].Type != agui.EventRunStarted || events[len(events)-1].Type != agui.EventRunFinished {
						t.Errorf("valid stream failed: %v %+v", got, events)
					}
				}
				if calls != 0 || (collision && requests != 0) || (!collision && requests != 1) {
					t.Errorf("unexpected execution: model=%d server tool=%d", requests, calls)
				}
			})
		}
	}
}
