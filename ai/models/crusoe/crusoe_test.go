package crusoe_test

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/crusoe"
	"github.com/Kludex/pydantic-ai-go/ai/models/openai"
)

func TestModels(t *testing.T) {
	requests := 0
	server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
		requests++
		if request.Header.Get("Authorization") != "Bearer key" || request.URL.Path != "/chat/completions" {
			t.Errorf("unexpected request: %s %#v", request.URL, request.Header)
		}
		var body map[string]any
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		if body["response_format"] == nil {
			t.Errorf("native output schema was omitted: %#v", body)
		}
		if request.Header.Get("Accept") == "text/event-stream" {
			response.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(response, "data: "+`{"model":"model","choices":[{"delta":{"reasoning":"stream reason","content":"ok"},"finish_reason":"stop"}]}`+"\n\n"+
				"data: [DONE]\n\n")
			return
		}
		if body["model"] == "deepseek-ai/DeepSeek-V3-0324" {
			_, _ = io.WriteString(response, `{"model":"model","choices":[{"message":{"reasoning_content":"deep reason","content":"ok"},"finish_reason":"stop"}]}`)
			return
		}
		_, _ = io.WriteString(response, `{"model":"model","choices":[{"message":{"reasoning":"reason","content":"ok"},"finish_reason":"stop"}]}`)
	}))
	defer server.Close()
	params := ai.ModelRequestParams{OutputMode: ai.OutputModeNative, OutputSchema: map[string]any{"type": "object"}}
	model := crusoe.NewModel(
		"openai/gpt-oss-120b",
		crusoe.WithBaseURL(server.URL),
		crusoe.WithAPIKey("key"),
		crusoe.WithHTTPClient(server.Client()),
		crusoe.WithDefaultSettings(ai.ModelSettings{MaxTokens: 20}),
	)
	result, err := model.Request(t.Context(), nil, params)
	if err != nil || result.ProviderName != "crusoe" || result.Parts[0].(ai.ThinkingPart).Content != "reason" {
		t.Fatalf("unexpected result: %#v %v", result, err)
	}
	stream, err := model.StreamRequest(t.Context(), nil, params)
	if err != nil {
		t.Fatal(err)
	}
	var thinking string
	for event, eventErr := range stream {
		if eventErr != nil {
			t.Fatal(eventErr)
		}
		if event, ok := event.(ai.ThinkingDeltaEvent); ok {
			thinking += event.Delta
		}
	}
	if thinking != "stream reason" {
		t.Fatalf("unexpected stream reasoning: %q", thinking)
	}
	deepseek := crusoe.NewModel("deepseek-ai/DeepSeek-V3-0324", crusoe.WithProvider(openai.ProviderConfig{
		Name: "crusoe-gateway", BaseURL: server.URL, APIKey: "key", HTTPClient: server.Client(),
	}))
	result, err = deepseek.Request(t.Context(), nil, params)
	if err != nil || result.ProviderName != "crusoe-gateway" || result.Parts[0].(ai.ThinkingPart).Content != "deep reason" {
		t.Fatalf("unexpected DeepSeek result: %#v %v", result, err)
	}
	if requests != 3 {
		t.Fatalf("unexpected requests: %d", requests)
	}
}

func TestProviderConfiguration(t *testing.T) {
	t.Setenv("CRUSOE_API_KEY", "environment-key")
	provider := crusoe.NewProviderConfig()
	if provider.Name != "crusoe" || provider.BaseURL != "https://api.inference.crusoecloud.com/v1" ||
		provider.APIKey != "environment-key" {
		t.Fatalf("unexpected provider: %#v", provider)
	}
}

func TestQwenGetsOneLeadingSystemMessage(t *testing.T) {
	var messages []map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
		var body struct {
			Messages []map[string]any `json:"messages"`
		}
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		messages = body.Messages
		_, _ = io.WriteString(response, `{"model":"model","choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`)
	}))
	defer server.Close()
	history := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
		ai.SystemPromptPart{Content: "Reply in English."}, ai.UserPromptPart{Content: "Hi"},
	}}}
	params := ai.ModelRequestParams{Instructions: "You are a travel assistant. Answer briefly.", AllowText: true}
	for name, want := range map[string]int{
		"Qwen/Qwen3.8-27B":             1,
		"openai/gpt-oss-120b":          1,
		"deepseek-ai/DeepSeek-V3-0324": 2,
	} {
		model := crusoe.NewModel(name, crusoe.WithBaseURL(server.URL), crusoe.WithHTTPClient(server.Client()))
		if _, err := model.Request(t.Context(), history, params); err != nil {
			t.Fatal(err)
		}
		systems := 0
		for _, message := range messages {
			if message["role"] == "system" {
				systems++
			}
		}
		if systems != want || messages[len(messages)-1]["role"] != "user" {
			t.Fatalf("%s: unexpected messages: %#v", name, messages)
		}
		if want == 1 && messages[0]["content"] != "You are a travel assistant. Answer briefly.\n\nReply in English." {
			t.Fatalf("unexpected merged system message: %#v", messages[0])
		}
	}
}

func TestQwenGetsNoMidConversationSystemMessage(t *testing.T) {
	var messages []map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
		var body struct {
			Messages []map[string]any `json:"messages"`
		}
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		messages = body.Messages
		_, _ = io.WriteString(response, `{"model":"model","choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`)
	}))
	defer server.Close()
	history := []ai.ModelMessage{
		ai.ModelRequest{Parts: []ai.RequestPart{ai.SystemPromptPart{Content: "Reply in English."}, ai.UserPromptPart{Content: "Hi"}}},
		ai.ModelResponse{Parts: []ai.ResponsePart{ai.TextPart{Content: "Hello"}}},
		ai.ModelRequest{Parts: []ai.RequestPart{ai.SystemPromptPart{Content: "Be brief."}, ai.UserPromptPart{Content: "Bye"}}},
	}
	for _, name := range []string{"Qwen/Qwen3.8-27B", "openai/gpt-oss-120b", "deepseek-ai/DeepSeek-V3-0324"} {
		model := crusoe.NewModel(name, crusoe.WithBaseURL(server.URL), crusoe.WithHTTPClient(server.Client()))
		if _, err := model.Request(t.Context(), history, ai.ModelRequestParams{AllowText: true}); err != nil {
			t.Fatal(err)
		}
		systems := 0
		for _, message := range messages {
			if message["role"] == "system" {
				systems++
			}
		}
		if systems != 1 || messages[0]["role"] != "system" {
			t.Fatalf("%s: unexpected messages: %#v", name, messages)
		}
		if messages[3]["role"] != "user" || messages[3]["content"] != "<system>Be brief.</system>" {
			t.Fatalf("%s: mid-conversation system prompt was not inlined: %#v", name, messages)
		}
	}
}
