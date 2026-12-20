package anthropic_test

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/anthropic"
	"gopkg.in/dnaeon/go-vcr.v4/pkg/cassette"
	"gopkg.in/dnaeon/go-vcr.v4/pkg/recorder"
)

type unsupportedNativeTool struct{ optional bool }

func (tool unsupportedNativeTool) Kind() string                   { return "unsupported" }
func (tool unsupportedNativeTool) UniqueID() string               { return "unsupported" }
func (tool unsupportedNativeTool) IsOptional() bool               { return tool.optional }
func (tool unsupportedNativeTool) CloneNativeTool() ai.NativeTool { return tool }

func newServer(t *testing.T, handler http.HandlerFunc) *anthropic.Model {
	t.Helper()
	return newServerWithOptions(t, handler)
}

func newNamedServer(t *testing.T, name string, handler http.HandlerFunc) *anthropic.Model {
	t.Helper()
	server := httptest.NewServer(handler)
	t.Cleanup(server.Close)
	return anthropic.NewModel(
		name, anthropic.WithAPIKey("test-key"), anthropic.WithBaseURL(server.URL),
		anthropic.WithHTTPClient(server.Client()),
	)
}

func newServerWithOptions(
	t *testing.T, handler http.HandlerFunc, opts ...anthropic.Option,
) *anthropic.Model {
	t.Helper()
	server := httptest.NewServer(handler)
	t.Cleanup(server.Close)
	options := []anthropic.Option{
		anthropic.WithAPIKey("test-key"),
		anthropic.WithBaseURL(server.URL),
		anthropic.WithHTTPClient(server.Client()),
	}
	return anthropic.NewModel("claude-sonnet-4-5", append(options, opts...)...)
}

func TestContextWindow(t *testing.T) {
	if got := anthropic.NewModel("claude-sonnet-4-5").ContextWindow(); got != 200_000 {
		t.Fatalf("unexpected context window %d", got)
	}
}

func TestAnthropicCountTokens(t *testing.T) {
	var body map[string]any
	model := newServer(t, func(response http.ResponseWriter, request *http.Request) {
		if request.URL.Path != "/messages/count_tokens" || request.URL.Query().Get("beta") != "true" ||
			request.Header.Get("X-Test") != "value" || request.Header.Get("x-api-key") != "test-key" {
			t.Errorf("unexpected token count request: %s headers=%v", request.URL.Path, request.Header)
		}
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		_, _ = response.Write([]byte(`{"input_tokens":19}`))
	})
	parallel := false
	temperature := 0.5
	usage, err := model.CountTokens(t.Context(), []ai.ModelMessage{ai.ModelRequest{
		Parts: []ai.RequestPart{ai.UserPromptPart{Content: "hello"}},
	}}, ai.ModelRequestParams{
		Instructions: "Be brief.",
		Tools:        []ai.ToolDefinition{{Name: "lookup", Schema: map[string]any{"type": "object"}}},
		NativeTools: []ai.NativeTool{ai.WebSearchTool{}, ai.CodeExecutionTool{
			Files: []ai.UploadedFile{{FileID: "file-1", ProviderName: "anthropic"}},
		}},
		Settings: ai.ModelSettings{
			MaxTokens: 100, Temperature: &temperature, ParallelToolCalls: &parallel,
			ExtraHeaders: map[string]string{"X-Test": "value"}, ExtraBody: map[string]any{"custom": true},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if usage.InputTokens != 19 || usage.Requests != 0 {
		t.Fatalf("unexpected token usage: %+v", usage)
	}
	if body["model"] != "claude-sonnet-4-5" || body["system"] != "Be brief." || body["custom"] != true ||
		body["max_tokens"] != nil || body["temperature"] != nil {
		t.Fatalf("unexpected token count body: %v", body)
	}
	tools := body["tools"].([]any)
	if len(tools) != 1 || tools[0].(map[string]any)["name"] != "lookup" ||
		tools[0].(map[string]any)["type"] != nil {
		t.Fatalf("token count did not isolate function tools: %#v", tools)
	}
	content := body["messages"].([]any)[0].(map[string]any)["content"].([]any)
	if len(content) != 1 || content[0].(map[string]any)["type"] != "text" {
		t.Fatalf("token count sent container uploads: %#v", content)
	}
}

type anthropicRoundTripFunc func(*http.Request) (*http.Response, error)

func (function anthropicRoundTripFunc) RoundTrip(request *http.Request) (*http.Response, error) {
	return function(request)
}

type anthropicErrorBody struct{}

func (anthropicErrorBody) Read([]byte) (int, error) { return 0, errors.New("read failed") }
func (anthropicErrorBody) Close() error             { return nil }

func TestAnthropicCountTokensErrors(t *testing.T) {
	messages := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "hello"}}}}
	t.Run("payload", func(t *testing.T) {
		model := anthropic.NewModel("claude")
		_, err := model.CountTokens(t.Context(), messages, ai.ModelRequestParams{Settings: ai.ModelSettings{
			Thinking: &ai.ThinkingSettings{Level: "extreme"},
		}})
		if err == nil || !strings.Contains(err.Error(), "invalid thinking level") {
			t.Fatalf("unexpected payload error: %v", err)
		}
	})
	t.Run("marshal", func(t *testing.T) {
		model := anthropic.NewModel("claude")
		_, err := model.CountTokens(t.Context(), messages, ai.ModelRequestParams{Settings: ai.ModelSettings{
			ExtraBody: map[string]any{"bad": make(chan struct{})},
		}})
		if err == nil || !strings.Contains(err.Error(), "marshal token count request") {
			t.Fatalf("unexpected marshal error: %v", err)
		}
	})
	t.Run("request", func(t *testing.T) {
		model := anthropic.NewModel("claude", anthropic.WithBaseURL(":"))
		if _, err := model.CountTokens(t.Context(), messages, ai.ModelRequestParams{}); err == nil {
			t.Fatal("expected request construction error")
		}
	})
	for _, test := range []struct {
		name       string
		response   *http.Response
		requestErr error
		contains   string
	}{
		{name: "request failure", requestErr: errors.New("request failed"), contains: "token count request"},
		{name: "read failure", response: &http.Response{
			StatusCode: http.StatusOK, Body: anthropicErrorBody{}, Header: make(http.Header),
		}, contains: "read token count response"},
		{name: "status", response: &http.Response{
			StatusCode: http.StatusBadRequest, Body: io.NopCloser(strings.NewReader("bad")), Header: make(http.Header),
		}, contains: "status 400"},
		{name: "decode", response: &http.Response{
			StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader("{")), Header: make(http.Header),
		}, contains: "decode token count response"},
		{name: "missing", response: &http.Response{
			StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader("{}")), Header: make(http.Header),
		}, contains: "omitted input_tokens"},
	} {
		t.Run(test.name, func(t *testing.T) {
			client := &http.Client{Transport: anthropicRoundTripFunc(func(*http.Request) (*http.Response, error) {
				return test.response, test.requestErr
			})}
			model := anthropic.NewModel(
				"claude", anthropic.WithBaseURL("http://example.test"), anthropic.WithHTTPClient(client),
			)
			if _, err := model.CountTokens(
				t.Context(), messages, ai.ModelRequestParams{},
			); err == nil || !strings.Contains(err.Error(), test.contains) {
				t.Fatalf("unexpected token count error: %v", err)
			}
		})
	}
}

func TestDefaultSettingsAreDetached(t *testing.T) {
	stop := []string{"stop"}
	model := anthropic.NewModel("claude-test", anthropic.WithDefaultSettings(ai.ModelSettings{
		MaxTokens: 42, StopSequences: stop,
	}))
	stop[0] = "changed"
	defaults := model.DefaultModelSettings()
	if defaults.MaxTokens != 42 || defaults.StopSequences[0] != "stop" {
		t.Fatalf("unexpected defaults: %+v", defaults)
	}
	defaults.StopSequences[0] = "mutated"
	if model.DefaultModelSettings().StopSequences[0] != "stop" {
		t.Fatal("model defaults were mutable")
	}
}

func TestThinkingSettings(t *testing.T) {
	for name, test := range map[string]struct {
		level  ai.ThinkingLevel
		budget *int
		want   int
	}{
		"enabled": {level: ai.ThinkingLevelEnabled, want: 10000},
		"minimal": {level: ai.ThinkingLevelMinimal, want: 1024},
		"low":     {level: ai.ThinkingLevelLow, want: 2048},
		"medium":  {level: ai.ThinkingLevelMedium, want: 10000},
		"high":    {level: ai.ThinkingLevelHigh, want: 16384},
		"xhigh":   {level: ai.ThinkingLevelXHigh, want: 32768},
		"budget":  {budget: func() *int { value := 777; return &value }(), want: 777},
	} {
		t.Run(name, func(t *testing.T) {
			var body map[string]any
			model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Error(err)
				}
				_, _ = w.Write([]byte(`{"model":"claude","stop_reason":"end_turn","content":[{"type":"text","text":"done"}],"usage":{}}`))
			})
			_, err := model.Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{
				Thinking: &ai.ThinkingSettings{Level: test.level, TokenBudget: test.budget},
			}})
			thinking := body["thinking"].(map[string]any)
			if err != nil || thinking["type"] != "enabled" || int(thinking["budget_tokens"].(float64)) != test.want {
				t.Fatalf("unexpected thinking payload body=%v err=%v", body, err)
			}
		})
	}

	t.Run("disabled and empty", func(t *testing.T) {
		requests := 0
		model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
			requests++
			var body map[string]any
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				t.Error(err)
			}
			if body["thinking"] != nil {
				t.Fatalf("disabled thinking was sent: %v", body)
			}
			_, _ = w.Write([]byte(`{"model":"claude","content":[],"usage":{}}`))
		})
		include := false
		for _, thinking := range []*ai.ThinkingSettings{
			{Level: ai.ThinkingLevelDisabled}, {IncludeThoughts: &include},
		} {
			if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{
				Settings: ai.ModelSettings{Thinking: thinking},
			}); err != nil {
				t.Fatal(err)
			}
		}
		if requests != 2 {
			t.Fatalf("unexpected request count: %d", requests)
		}
	})

	for name, thinking := range map[string]*ai.ThinkingSettings{
		"invalid level": {Level: "extreme"},
		"zero budget":   {TokenBudget: func() *int { value := 0; return &value }()},
	} {
		t.Run(name, func(t *testing.T) {
			model := anthropic.NewModel("claude")
			if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{
				Settings: ai.ModelSettings{Thinking: thinking},
			}); err == nil {
				t.Fatal("expected thinking error")
			}
		})
	}
}

func TestServiceTierMapping(t *testing.T) {
	for name, test := range map[string]struct {
		tier ai.ServiceTier
		want any
	}{
		"auto":         {tier: ai.ServiceTierAuto, want: "auto"},
		"flex omitted": {tier: ai.ServiceTierFlex},
	} {
		t.Run(name, func(t *testing.T) {
			var body map[string]any
			model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Error(err)
				}
				_, _ = w.Write([]byte(`{"model":"claude","content":[],"usage":{}}`))
			})
			if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{
				ServiceTier: test.tier,
			}}); err != nil {
				t.Fatal(err)
			}
			if body["service_tier"] != test.want {
				t.Fatalf("unexpected service tier payload: %v", body)
			}
		})
	}

	_, err := anthropic.NewModel("claude").Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{
		ServiceTier: "expedited",
	}})
	if err == nil || err.Error() != `anthropic: invalid service tier "expedited"` {
		t.Fatalf("unexpected service tier error: %v", err)
	}
}

func TestDefaultMaxTokens(t *testing.T) {
	for _, test := range []struct {
		model    string
		settings ai.ModelSettings
		want     float64
	}{
		{model: "claude-sonnet-4-20250514", want: 4096},
		{model: "claude-sonnet-4", want: 4096},
		{model: "claude-opus-4", want: 4096},
		{model: "claude-sonnet-4-20250514", settings: ai.ModelSettings{
			Thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelHigh},
		}, want: 20480},
		{model: "claude-unknown", want: 16384},
		{model: "claude-sonnet-4-5", want: 64000},
		{model: "claude-opus-5", want: 128000},
		{model: "claude-opus-5", settings: ai.ModelSettings{MaxTokens: 200_000}, want: 128000},
		{model: "claude-sonnet-4-5", settings: ai.ModelSettings{MaxTokens: 100_000}, want: 64000},
		{model: "claude-sonnet-4-5", settings: ai.ModelSettings{MaxTokens: 1_000}, want: 1000},
		{model: "claude-unknown", settings: ai.ModelSettings{MaxTokens: 200_000}, want: 200000},
		{model: "claude-opus-5", settings: ai.ModelSettings{
			MaxTokens: 300_000, ExtraHeaders: map[string]string{"Anthropic-Beta": "files-api-2025-04-14, output-300k-2026-03-24"},
		}, want: 300000},
	} {
		t.Run(test.model, func(t *testing.T) {
			var body map[string]any
			server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
				if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
					t.Error(err)
				}
				_, _ = response.Write([]byte(`{"content":[{"type":"text","text":"done"}]}`))
			}))
			defer server.Close()
			model := anthropic.NewModel(
				test.model, anthropic.WithBaseURL(server.URL), anthropic.WithHTTPClient(server.Client()),
			)
			if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{
				AllowText: true, Settings: test.settings,
			}); err != nil {
				t.Fatal(err)
			}
			if body["max_tokens"] != test.want {
				t.Fatalf("max_tokens = %v, want %v", body["max_tokens"], test.want)
			}
		})
	}
}

func TestExtraBodyRejectsConflictsAndInvalidValues(t *testing.T) {
	model := anthropic.NewModel("claude")
	for name, body := range map[string]map[string]any{
		"typed field conflict": {"model": "other"},
		"invalid value":        {"custom": func() {}},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := model.Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{
				ExtraBody: body,
			}})
			if err == nil || !strings.Contains(err.Error(), "anthropic: marshal request") {
				t.Fatalf("unexpected extra body error: %v", err)
			}
		})
	}
}

func TestRequestTextResponse(t *testing.T) {
	var gotBody map[string]any
	var gotKey, gotVersion, gotCustom string
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		gotKey = r.Header.Get("x-api-key")
		gotVersion = r.Header.Get("anthropic-version")
		gotCustom = r.Header.Get("x-custom")
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{
			"id": "message-1", "model": "claude-sonnet-4-5", "stop_reason": "end_turn",
			"service_tier": "standard",
			"content": [{"type": "text", "text": "Hello!", "citations": [{
				"type": "char_location", "cited_text": "Hello", "start_char_index": 0, "end_char_index": 5
			}]}],
			"usage": {
				"input_tokens": 12, "output_tokens": 3,
				"cache_creation_input_tokens": 3, "cache_read_input_tokens": 4,
				"server_tool_use": {"web_search_requests": 2}
			}
		}`))
	})
	msgs := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "hi"}}}}
	resp, err := model.Request(t.Context(), msgs, ai.ModelRequestParams{
		Instructions: "be brief",
		AllowText:    true,
		Settings: ai.ModelSettings{
			ServiceTier:  ai.ServiceTierDefault,
			ExtraHeaders: map[string]string{"x-custom": "value"},
			ExtraBody:    map[string]any{"container": "test-container"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if gotKey != "test-key" || gotVersion != "2023-06-01" || gotCustom != "value" {
		t.Fatalf("unexpected headers key=%q version=%q custom=%q", gotKey, gotVersion, gotCustom)
	}
	if gotBody["system"] != "be brief" {
		t.Fatalf("system prompt not sent: %v", gotBody)
	}
	if gotBody["max_tokens"].(float64) != 64000 || gotBody["service_tier"] != "standard_only" ||
		gotBody["container"] != "test-container" {
		t.Fatalf("default settings not applied: %v", gotBody)
	}
	if resp.Text() != "Hello!" {
		t.Fatalf("unexpected text %q", resp.Text())
	}
	text := resp.Parts[0].(ai.TextPart)
	citations := text.ProviderDetails["citations"].([]map[string]any)
	if len(citations) != 1 || citations[0]["type"] != "char_location" || citations[0]["cited_text"] != "Hello" {
		t.Fatalf("unexpected citations: %#v", citations)
	}
	cloned := ai.ModelRequestContext{Messages: []ai.ModelMessage{*resp}}.Clone().Messages[0].(ai.ModelResponse)
	citations[0]["type"] = "mutated"
	if cloned.Parts[0].(ai.TextPart).ProviderDetails["citations"].([]map[string]any)[0]["type"] != "char_location" {
		t.Fatal("response cloning shared citation metadata")
	}
	if resp.ProviderName != "anthropic" || resp.ProviderURL == "" || resp.ProviderResponseID != "message-1" ||
		resp.FinishReason != ai.FinishReasonStop || resp.ProviderDetails["finish_reason"] != "end_turn" ||
		resp.ProviderDetails["service_tier"] != "standard" || resp.State != ai.ModelResponseStateComplete {
		t.Fatalf("unexpected response metadata %+v", resp)
	}
	if resp.Usage.InputTokens != 19 || resp.Usage.OutputTokens != 3 ||
		resp.Usage.CacheWriteTokens != 3 || resp.Usage.CacheReadTokens != 4 ||
		resp.Usage.Details["input_tokens"] != 12 || resp.Usage.Details["output_tokens"] != 3 ||
		resp.Usage.Details["cache_creation_input_tokens"] != 3 ||
		resp.Usage.Details["cache_read_input_tokens"] != 4 || resp.Usage.Details["web_search_requests"] != 2 {
		t.Fatalf("unexpected usage %+v", resp.Usage)
	}
}

func TestThinkingTokensAreReasoningUsage(t *testing.T) {
	model := newServer(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{
			"model": "claude", "stop_reason": "end_turn", "content": [{"type": "text", "text": "ok"}],
			"usage": {"input_tokens": 3, "output_tokens": 100, "output_tokens_details": {"thinking_tokens": 40}}
		}`))
	})
	resp, err := model.Request(t.Context(), nil, ai.ModelRequestParams{})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Usage.ReasoningTokens != 40 || resp.Usage.Details["thinking_tokens"] != 40 || resp.Usage.OutputTokens != 100 {
		t.Fatalf("unexpected thinking usage %+v", resp.Usage)
	}
	streamed := newServer(t, anthropicSSE(t, []string{
		`{"type":"message_start","message":{"model":"claude","usage":{"input_tokens":2,"output_tokens":0}}}`,
		`{"type":"message_delta","usage":{"output_tokens":9}}`,
		`{"type":"message_delta","usage":{"output_tokens":10,"output_tokens_details":{"thinking_tokens":7}}}`,
		`{"type":"message_stop"}`,
	}))
	stream := ai.StreamModel(t.Context(), streamed, nil, ai.ModelRequestParams{})
	for _, err := range stream.Events() {
		if err != nil {
			t.Fatal(err)
		}
	}
	usage := stream.Response().Usage
	if usage.ReasoningTokens != 7 || usage.Details["thinking_tokens"] != 7 || usage.OutputTokens != 10 {
		t.Fatalf("unexpected streamed thinking usage %+v", usage)
	}
	withoutStart := newServer(t, anthropicSSE(t, []string{
		`{"type":"message_delta","usage":{"output_tokens":3,"output_tokens_details":{"thinking_tokens":2}}}`,
		`{"type":"message_stop"}`,
	}))
	stream = ai.StreamModel(t.Context(), withoutStart, nil, ai.ModelRequestParams{})
	for _, err := range stream.Events() {
		if err != nil {
			t.Fatal(err)
		}
	}
	if usage := stream.Response().Usage; usage.Details["thinking_tokens"] != 2 {
		t.Fatalf("unexpected thinking usage without message_start %+v", usage)
	}
}

func TestPauseTurnResponseIsSuspended(t *testing.T) {
	model := newServer(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{
			"id":"paused","model":"claude","stop_reason":"pause_turn","content":[],
			"usage":{"input_tokens":1,"output_tokens":1}
		}`))
	})
	response, err := model.Request(t.Context(), nil, ai.ModelRequestParams{})
	if err != nil {
		t.Fatal(err)
	}
	if response.State != ai.ModelResponseStateSuspended || response.FinishReason != "" ||
		response.ProviderDetails["finish_reason"] != "pause_turn" {
		t.Fatalf("unexpected paused response: %+v", response)
	}
}

func TestAgentAutomaticallyContinuesPauseTurn(t *testing.T) {
	var bodies []map[string]any
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		bodies = append(bodies, body)
		if len(bodies) == 1 {
			_, _ = w.Write([]byte(`{
				"id":"paused","model":"claude-sonnet-4-5","stop_reason":"pause_turn",
				"content":[{"type":"text","text":"partial "}],
				"usage":{"input_tokens":2,"output_tokens":1}
			}`))
			return
		}
		_, _ = w.Write([]byte(`{
			"id":"complete","model":"claude-sonnet-4-5","stop_reason":"end_turn",
			"content":[{"type":"text","text":"done"}],
			"usage":{"input_tokens":3,"output_tokens":1}
		}`))
	})
	result, err := ai.NewAgent[struct{}, string](model).Run(t.Context(), "go", struct{}{})
	if err != nil || result.Output != "partial done" || result.Usage().Requests != 2 {
		t.Fatalf("unexpected pause continuation result=%+v err=%v", result, err)
	}
	if len(bodies) != 2 {
		t.Fatalf("expected two Anthropic requests, got %d", len(bodies))
	}
	messages := bodies[1]["messages"].([]any)
	if len(messages) != 2 || messages[1].(map[string]any)["role"] != "assistant" {
		t.Fatalf("paused response was not echoed to Anthropic: %+v", messages)
	}
	content := messages[1].(map[string]any)["content"].([]any)
	if content[0].(map[string]any)["text"] != "partial " {
		t.Fatalf("paused content was not preserved: %+v", content)
	}
}

func TestRequestToolUseRoundTrip(t *testing.T) {
	var gotBody map[string]any
	first := true
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		if first {
			first = false
			_, _ = w.Write([]byte(`{
				"model": "claude-sonnet-4-5",
				"content": [
					{"type": "thinking", "thinking": "checking", "signature": "signature"},
					{"type": "tool_use", "id": "tu1", "name": "get_weather", "input": {"city": "SF"}}
				],
				"usage": {"input_tokens": 20, "output_tokens": 8}
			}`))
			return
		}
		_, _ = w.Write([]byte(`{
			"model": "claude-sonnet-4-5",
			"content": [{"type": "text", "text": "Sunny."}],
			"usage": {"input_tokens": 30, "output_tokens": 4}
		}`))
	})

	params := ai.ModelRequestParams{
		Tools:     []ai.ToolDefinition{{Name: "get_weather", Description: "d", Schema: map[string]any{"type": "object"}}},
		AllowText: true,
	}
	msgs := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "weather?"}}}}
	resp, err := model.Request(t.Context(), msgs, params)
	if err != nil {
		t.Fatal(err)
	}
	calls := resp.ToolCalls()
	if len(calls) != 1 || calls[0].ToolName != "get_weather" || calls[0].ToolCallID != "tu1" {
		t.Fatalf("unexpected calls %+v", calls)
	}
	thinking, ok := resp.Parts[0].(ai.ThinkingPart)
	if !ok || thinking.Signature != "signature" || thinking.ProviderName != "anthropic" {
		t.Fatalf("thinking metadata lost: %+v", resp.Parts)
	}

	msgs = append(msgs, *resp, ai.ModelRequest{Parts: []ai.RequestPart{
		ai.ToolReturnPart{ToolName: "get_weather", Content: "sunny", ToolCallID: "tu1"},
		ai.ToolAvailabilityDeltaPart{ToolsAdded: []string{"archive"}, ToolCallID: "tu1"},
	}})
	if _, err := model.Request(t.Context(), msgs, params); err != nil {
		t.Fatal(err)
	}
	sent := gotBody["messages"].([]any)
	assistant := sent[1].(map[string]any)
	if assistant["role"] != "assistant" {
		t.Fatalf("unexpected roles %v", sent)
	}
	thinkingBlock := assistant["content"].([]any)[0].(map[string]any)
	if thinkingBlock["type"] != "thinking" || thinkingBlock["signature"] != "signature" {
		t.Fatalf("thinking signature was not round-tripped: %v", thinkingBlock)
	}
	toolResult := sent[2].(map[string]any)["content"].([]any)[0].(map[string]any)
	if toolResult["type"] != "tool_result" || toolResult["tool_use_id"] != "tu1" || toolResult["content"] != "sunny" {
		t.Fatalf("unexpected tool result %v", toolResult)
	}
	if len(gotBody["tools"].([]any)) != 1 {
		t.Fatalf("tools not sent: %v", gotBody["tools"])
	}
}

func TestNativeDeferredToolRendering(t *testing.T) {
	var gotBody map[string]any
	var gotBeta string
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		gotBeta = r.Header.Get("anthropic-beta")
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{
			"model":"claude-sonnet-4-5","stop_reason":"end_turn",
			"content":[{"type":"text","text":"done"}],"usage":{}
		}`))
	})
	schema := map[string]any{"type": "object", "properties": map[string]any{}}
	search := ai.ToolDefinition{
		Name: ai.ToolSearchName, Schema: schema, ToolKind: ai.ToolPartKindToolSearch,
		ToolSearchStrategy: ai.ToolSearchStrategyCustom,
	}
	first := ai.ToolDefinition{Name: "first", Schema: schema, DeferLoading: true}
	second := ai.ToolDefinition{Name: "second", Schema: schema, DeferLoading: true}
	messages := []ai.ModelMessage{
		ai.ModelResponse{Parts: []ai.ResponsePart{
			ai.CompactionPart{Content: "Summary.", ProviderName: "anthropic"},
			ai.ToolCallPart{
				ToolName: ai.ToolSearchName, ToolCallID: "search", ToolKind: ai.ToolPartKindToolSearch,
				Args: []byte(`{"queries":["first"]}`),
			},
		}},
		ai.ModelRequest{Parts: []ai.RequestPart{
			ai.ToolReturnPart{
				ToolName: ai.ToolSearchName, ToolCallID: "search", ToolKind: ai.ToolPartKindToolSearch,
				Content: ai.ToolSearchResult{DiscoveredTools: []ai.ToolSearchMatch{{Name: "first"}}},
			},
			ai.ToolAvailabilityDeltaPart{ToolsAdded: []string{"first"}, ToolCallID: "search"},
		}},
		ai.ModelResponse{Parts: []ai.ResponsePart{ai.ToolCallPart{
			ToolName: "loader", ToolCallID: "loader", Args: []byte(`{}`),
		}}},
		ai.ModelRequest{Parts: []ai.RequestPart{
			ai.ToolReturnPart{ToolName: "loader", ToolCallID: "loader", Content: "loaded"},
			ai.ToolAvailabilityDeltaPart{ToolsAdded: []string{"unknown", "second"}, ToolCallID: "loader"},
		}},
	}
	_, err := model.Request(t.Context(), messages, ai.ModelRequestParams{
		Tools: []ai.ToolDefinition{search, first}, DeferredTools: []ai.ToolDefinition{first, second}, AllowText: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	wireTools := gotBody["tools"].([]any)
	if gotBeta != "mid-conversation-tool-changes-2026-07-01,compact-2026-01-12" {
		t.Fatalf("tool-addition and compaction beta headers missing: %q", gotBeta)
	}
	if len(wireTools) != 3 || wireTools[0].(map[string]any)["name"] != ai.ToolSearchName ||
		wireTools[0].(map[string]any)["defer_loading"] != nil ||
		wireTools[1].(map[string]any)["defer_loading"] != true ||
		wireTools[2].(map[string]any)["defer_loading"] != true {
		t.Fatalf("unexpected deferred tool definitions: %+v", wireTools)
	}
	wireMessages := gotBody["messages"].([]any)
	searchResult := wireMessages[1].(map[string]any)["content"].([]any)
	if len(searchResult) != 1 {
		t.Fatalf("search availability delta was rendered twice: %+v", searchResult)
	}
	reference := searchResult[0].(map[string]any)["content"].([]any)[0].(map[string]any)
	if reference["type"] != "tool_reference" || reference["tool_name"] != "first" {
		t.Fatalf("unexpected search tool reference: %+v", reference)
	}
	loaderResult := wireMessages[3].(map[string]any)["content"].([]any)
	addition := loaderResult[1].(map[string]any)
	toolReference := addition["tool"].(map[string]any)
	if addition["type"] != "tool_addition" || toolReference["type"] != "tool_reference" ||
		toolReference["name"] != "second" {
		t.Fatalf("unexpected tool addition: %+v", addition)
	}
}

func TestNativeDeferredToolRenderingEdgeCases(t *testing.T) {
	var gotBody map[string]any
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{
			"model":"claude-sonnet-4-5","stop_reason":"end_turn",
			"content":[{"type":"text","text":"done"}],"usage":{}
		}`))
	})
	schema := map[string]any{"type": "object", "properties": map[string]any{}}
	deferred := ai.ToolDefinition{Name: "hidden", Schema: schema, DeferLoading: true}
	output := ai.ToolDefinition{Name: "final_result", Schema: schema}
	if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{
		OutputTool: &output, DeferredTools: []ai.ToolDefinition{deferred},
	}); err != nil {
		t.Fatal(err)
	}
	if tools := gotBody["tools"].([]any); len(tools) != 2 ||
		tools[0].(map[string]any)["name"] != "hidden" || tools[0].(map[string]any)["defer_loading"] != true {
		t.Fatalf("output tool did not stabilize deferred definitions: %+v", tools)
	}

	if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{
		Tools: []ai.ToolDefinition{deferred}, DeferredTools: []ai.ToolDefinition{deferred},
	}); err != nil {
		t.Fatal(err)
	}
	if tool := gotBody["tools"].([]any)[0].(map[string]any); tool["defer_loading"] != nil {
		t.Fatalf("all-deferred request was not downgraded safely: %+v", tool)
	}

	search := ai.ToolDefinition{Name: ai.ToolSearchName, Schema: schema}
	searchCall := ai.ModelResponse{Parts: []ai.ResponsePart{ai.ToolCallPart{
		ToolName: ai.ToolSearchName, ToolCallID: "search", ToolKind: ai.ToolPartKindToolSearch,
	}}}
	for name, content := range map[string]any{
		"empty": ai.ToolSearchResult{Message: "nothing"},
		"filtered": ai.ToolSearchResult{DiscoveredTools: []ai.ToolSearchMatch{
			{Name: "unknown"}, {Name: "hidden"}, {Name: "hidden"},
		}},
	} {
		t.Run(name, func(t *testing.T) {
			messages := []ai.ModelMessage{searchCall, ai.ModelRequest{Parts: []ai.RequestPart{ai.ToolReturnPart{
				ToolName: ai.ToolSearchName, ToolCallID: "search", ToolKind: ai.ToolPartKindToolSearch,
				Content: content,
			}}}}
			if _, err := model.Request(t.Context(), messages, ai.ModelRequestParams{
				Tools: []ai.ToolDefinition{search}, DeferredTools: []ai.ToolDefinition{deferred},
			}); err != nil {
				t.Fatal(err)
			}
		})
	}

	for name, content := range map[string]any{"marshal": make(chan int), "parse": "bad"} {
		t.Run(name, func(t *testing.T) {
			messages := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{ai.ToolReturnPart{
				ToolName: ai.ToolSearchName, ToolCallID: "search", ToolKind: ai.ToolPartKindToolSearch,
				Content: content,
			}}}}
			if _, err := model.Request(t.Context(), messages, ai.ModelRequestParams{
				Tools: []ai.ToolDefinition{search}, DeferredTools: []ai.ToolDefinition{deferred},
			}); err == nil {
				t.Fatal("expected invalid tool-search history error")
			}
		})
	}

	var disabledBody map[string]any
	disabled := newServerWithOptions(t, func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&disabledBody); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{"model":"m","content":[{"type":"text","text":"done"}],"usage":{}}`))
	}, anthropic.WithDeferredToolSupport(false))
	if _, err := disabled.Request(t.Context(), nil, ai.ModelRequestParams{
		Tools: []ai.ToolDefinition{search}, DeferredTools: []ai.ToolDefinition{deferred},
	}); err != nil {
		t.Fatal(err)
	}
	if tools := disabledBody["tools"].([]any); len(tools) != 1 ||
		tools[0].(map[string]any)["name"] != ai.ToolSearchName {
		t.Fatalf("deferred support override was ignored: %+v", tools)
	}

	strict := true
	invalid := deferred
	invalid.Strict = &strict
	invalid.Schema = map[string]any{"$defs": map[string]any{"bad": "not a schema"}}
	if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{
		Tools: []ai.ToolDefinition{search}, DeferredTools: []ai.ToolDefinition{invalid},
	}); err == nil {
		t.Fatal("expected invalid deferred schema error")
	}
}

func TestOutputToolChoice(t *testing.T) {
	for _, test := range []struct {
		name     string
		model    string
		thinking *ai.ThinkingSettings
		want     string
	}{
		{name: "forced", model: "claude", want: "any"},
		{name: "extended thinking", model: "claude", thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelEnabled}, want: "auto"},
		{name: "Fable 5.1", model: "claude-fable-5-1", thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelEnabled}, want: "auto"},
		{name: "Opus 5.5", model: "claude-opus-5-5", want: "auto"},
		{name: "Fable 5.2", model: "claude-fable-5-2", want: "auto"},
		{name: "Mythos 5.2", model: "claude-mythos-5-2", want: "auto"},
	} {
		t.Run(test.name, func(t *testing.T) {
			var body map[string]any
			model := newNamedServer(t, test.model, func(response http.ResponseWriter, request *http.Request) {
				if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
					t.Error(err)
				}
				_, _ = response.Write([]byte(`{"model":"m","content":[{"type":"tool_use","id":"tu1","name":"final_result","input":{}}],"usage":{}}`))
			})
			params := ai.ModelRequestParams{
				Settings:   ai.ModelSettings{Thinking: test.thinking},
				OutputTool: &ai.ToolDefinition{Name: "final_result", Schema: map[string]any{"type": "object"}},
			}
			if _, err := model.Request(t.Context(), nil, params); err != nil {
				t.Fatal(err)
			}
			if body["tool_choice"].(map[string]any)["type"] != test.want {
				t.Fatalf("unexpected tool choice: %#v", body["tool_choice"])
			}
		})
	}
}

func TestRetryAndSystemParts(t *testing.T) {
	var gotBody map[string]any
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{"model":"m","content":[{"type":"text","text":"ok"}],"usage":{}}`))
	})
	msgs := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
		ai.SystemPromptPart{Content: "sys"},
		ai.RetryPromptPart{Content: "bad args", ToolCallID: "tu1"},
		ai.RetryPromptPart{Content: "plain retry"},
		ai.ToolReturnPart{ToolName: "t", Content: map[string]any{"x": 1}, ToolCallID: "tu2"},
		ai.ToolReturnPart{ToolName: "t", Content: "failed", ToolCallID: "tu3", Outcome: ai.ToolReturnOutcomeFailed},
		ai.ToolReturnPart{
			ToolName: "t", Content: "interrupted", ToolCallID: "tu4", Outcome: ai.ToolReturnOutcomeInterrupted,
		},
	}}}
	if _, err := model.Request(t.Context(), msgs, ai.ModelRequestParams{AllowText: true}); err != nil {
		t.Fatal(err)
	}
	blocks := gotBody["messages"].([]any)[0].(map[string]any)["content"].([]any)
	if blocks[1].(map[string]any)["is_error"] != true {
		t.Fatalf("tool retry should be an error tool result: %v", blocks[1])
	}
	if blocks[2].(map[string]any)["type"] != "text" {
		t.Fatalf("plain retry should be text: %v", blocks[2])
	}
	if blocks[3].(map[string]any)["is_error"] != nil || blocks[4].(map[string]any)["is_error"] != true ||
		blocks[5].(map[string]any)["is_error"] != true {
		t.Fatalf("tool outcomes were not mapped to Anthropic errors: %v", blocks)
	}
	if blocks[3].(map[string]any)["content"] != `{"x":1}` {
		t.Fatalf("structured tool return not serialized: %v", blocks[3])
	}
}

func TestErrors(t *testing.T) {
	t.Run("native tools", func(t *testing.T) {
		var body map[string]any
		model := newServer(t, func(w http.ResponseWriter, request *http.Request) {
			if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
				t.Error(err)
			}
			_, _ = w.Write([]byte(`{"content":[{"type":"text","text":"done"}]}`))
		})
		messages := []ai.ModelMessage{
			ai.ModelResponse{Parts: []ai.ResponsePart{ai.TextPart{Content: "earlier"}}},
			ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "use the files"}}},
		}
		if _, err := model.Request(t.Context(), messages, ai.ModelRequestParams{
			NativeTools: []ai.NativeTool{ai.WebSearchTool{
				UserLocation: &ai.WebSearchUserLocation{
					City: "Paris", Country: "FR", Region: "IDF", Timezone: "Europe/Paris",
				},
				AllowedDomains: []string{"go.dev"}, BlockedDomains: []string{"example.com"}, MaxUses: 3,
			}, ai.WebFetchTool{
				AllowedDomains: []string{"go.dev"}, BlockedDomains: []string{"example.com"}, MaxUses: 2,
				EnableCitations: true, MaxContentTokens: 4096,
			}, ai.CodeExecutionTool{Files: []ai.UploadedFile{
				{FileID: "file-anthropic", ProviderName: "anthropic"},
				{FileID: "file-openai", ProviderName: "openai"},
			}}},
		}); err != nil {
			t.Fatal(err)
		}
		tool := body["tools"].([]any)[0].(map[string]any)
		location := tool["user_location"].(map[string]any)
		if tool["type"] != "web_search_20250305" || tool["name"] != "web_search" ||
			tool["max_uses"] != float64(3) || tool["allowed_domains"].([]any)[0] != "go.dev" ||
			tool["blocked_domains"].([]any)[0] != "example.com" || location["type"] != "approximate" ||
			location["city"] != "Paris" {
			t.Fatalf("unexpected Anthropic web-search tool: %#v", tool)
		}
		fetch := body["tools"].([]any)[1].(map[string]any)
		if fetch["type"] != "web_fetch_20250910" || fetch["name"] != "web_fetch" ||
			fetch["max_uses"] != float64(2) || fetch["max_content_tokens"] != float64(4096) ||
			fetch["citations"].(map[string]any)["enabled"] != true {
			t.Fatalf("unexpected Anthropic web-fetch tool: %#v", fetch)
		}
		code := body["tools"].([]any)[2].(map[string]any)
		var userContent []any
		for _, rawMessage := range body["messages"].([]any) {
			message := rawMessage.(map[string]any)
			if message["role"] == "user" {
				userContent = message["content"].([]any)
				break
			}
		}
		upload := userContent[len(userContent)-1].(map[string]any)
		if code["type"] != "code_execution_20260120" || code["name"] != "code_execution" ||
			upload["type"] != "container_upload" || upload["file_id"] != "file-anthropic" {
			t.Fatalf("unexpected Anthropic code execution request: code=%#v content=%#v", code, userContent)
		}
		if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{
			NativeTools: []ai.NativeTool{unsupportedNativeTool{}},
		}); err == nil || !strings.Contains(err.Error(), `native tool "unsupported" is not implemented`) {
			t.Fatalf("unexpected native-tool error: %v", err)
		}
		if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{
			NativeTools: []ai.NativeTool{unsupportedNativeTool{optional: true}},
		}); err != nil {
			t.Fatalf("optional native tool should be omitted: %v", err)
		}
		var nilTool *ai.WebSearchTool
		if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{
			NativeTools: []ai.NativeTool{nilTool},
		}); err == nil || !strings.Contains(err.Error(), "native tool must not be nil") {
			t.Fatalf("unexpected nil native-tool error: %v", err)
		}
	})
	t.Run("api error", func(t *testing.T) {
		model := newServer(t, func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte("rate limited"))
		})
		var apiErr *anthropic.APIError
		_, err := model.Request(t.Context(), nil, ai.ModelRequestParams{AllowText: true})
		if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusTooManyRequests || !apiErr.IsModelAPIError() {
			t.Fatalf("expected fallback-eligible APIError 429, got %v", err)
		}
		if apiErr.Error() != "anthropic: API returned status 429: rate limited" {
			t.Fatalf("unexpected message %q", apiErr.Error())
		}
	})
	t.Run("invalid json", func(t *testing.T) {
		model := newServer(t, func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write([]byte("not json"))
		})
		if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{AllowText: true}); !errors.As(err, new(ai.ModelAPIError)) {
			t.Fatalf("expected model API error, got %v", err)
		}
	})
	t.Run("unknown content block", func(t *testing.T) {
		var logged bytes.Buffer
		previous := slog.Default()
		slog.SetDefault(slog.New(slog.NewTextHandler(&logged, nil)))
		defer slog.SetDefault(previous)
		model := newServer(t, func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write([]byte(`{"model":"m","content":[{"type":"mystery"},{"type":"text","text":"hi"}],"usage":{}}`))
		})
		response, err := model.Request(t.Context(), nil, ai.ModelRequestParams{AllowText: true})
		if err != nil || len(response.Parts) != 1 || !strings.Contains(logged.String(), `\"mystery\"`) {
			t.Fatalf("unknown block was not skipped: %+v err=%v logs=%s", response, err, logged.String())
		}
	})
	t.Run("unknown message type", func(t *testing.T) {
		model := newServer(t, func(w http.ResponseWriter, _ *http.Request) { _, _ = w.Write([]byte(`{}`)) })
		if _, err := model.Request(t.Context(), []ai.ModelMessage{nil}, ai.ModelRequestParams{}); err == nil {
			t.Fatal("expected error")
		}
	})
	t.Run("unknown request part", func(t *testing.T) {
		model := newServer(t, func(w http.ResponseWriter, _ *http.Request) { _, _ = w.Write([]byte(`{}`)) })
		msgs := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{nil}}}
		if _, err := model.Request(t.Context(), msgs, ai.ModelRequestParams{}); err == nil {
			t.Fatal("expected error")
		}
	})
	t.Run("unserializable tool return", func(t *testing.T) {
		model := newServer(t, func(w http.ResponseWriter, _ *http.Request) { _, _ = w.Write([]byte(`{}`)) })
		msgs := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
			ai.ToolReturnPart{ToolName: "t", Content: make(chan int)},
		}}}
		if _, err := model.Request(t.Context(), msgs, ai.ModelRequestParams{}); err == nil {
			t.Fatal("expected error")
		}
	})
	t.Run("unserializable tool schema", func(t *testing.T) {
		model := newServer(t, func(w http.ResponseWriter, _ *http.Request) { _, _ = w.Write([]byte(`{}`)) })
		params := ai.ModelRequestParams{Tools: []ai.ToolDefinition{{Name: "t", Schema: map[string]any{"bad": make(chan int)}}}}
		if _, err := model.Request(t.Context(), nil, params); err == nil {
			t.Fatal("expected error")
		}
	})
	t.Run("transport error", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
		server.Close()
		model := anthropic.NewModel("m", anthropic.WithBaseURL(server.URL))
		_, err := model.Request(t.Context(), nil, ai.ModelRequestParams{})
		var transportError *ai.ModelTransportError
		if !errors.As(err, &transportError) || transportError.ModelName != "m" ||
			transportError.ProviderName != "anthropic" || transportError.Operation != "request" {
			t.Fatalf("unexpected transport error: %v", err)
		}
	})
	t.Run("invalid URL", func(t *testing.T) {
		model := anthropic.NewModel("m", anthropic.WithBaseURL("http://[::1"))
		if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{}); err == nil {
			t.Fatal("expected URL error")
		}
	})
	t.Run("truncated body", func(t *testing.T) {
		model := newServer(t, func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Length", "1000")
			_, _ = w.Write([]byte(`{"model"`))
		})
		if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{}); err == nil {
			t.Fatal("expected read error")
		}
	})
}

func TestModelName(t *testing.T) {
	model := anthropic.NewModel("claude-sonnet-4-5")
	if model.Name() != "claude-sonnet-4-5" || model.ProviderName() != "anthropic" ||
		model.ProviderURL() != "https://api.anthropic.com/v1" {
		t.Fatalf("unexpected model identity: %q %q %q", model.Name(), model.ProviderName(), model.ProviderURL())
	}
}

func vcrModel(t *testing.T, name string) *anthropic.Model {
	t.Helper()
	mode := recorder.ModeReplayOnly
	if _, err := os.Stat("testdata/" + name + ".yaml"); os.IsNotExist(err) && os.Getenv("ANTHROPIC_API_KEY") != "" {
		mode = recorder.ModeRecordOnce
	}
	r, err := recorder.New("testdata/"+name,
		recorder.WithMode(mode),
		recorder.WithHook(func(i *cassette.Interaction) error {
			delete(i.Request.Headers, "X-Api-Key")
			return nil
		}, recorder.AfterCaptureHook),
		recorder.WithMatcher(cassette.MatcherFunc(func(r *http.Request, i cassette.Request) bool {
			return r.Method == i.Method && r.URL.String() == i.URL
		})),
	)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := r.Stop(); err != nil {
			t.Error(err)
		}
	})
	return anthropic.NewModel("claude-haiku-4-5", anthropic.WithHTTPClient(r.GetDefaultClient()))
}

func TestRecordedSimpleRun(t *testing.T) {
	agent := ai.NewAgent[struct{}, string](vcrModel(t, "simple_run"),
		ai.WithInstructions("Answer with a single word."),
	)
	result, err := agent.Run(t.Context(), "What is the capital of France?", struct{}{})
	if err != nil {
		t.Fatal(err)
	}
	if result.Output == "" || result.Usage().TotalTokens() == 0 {
		t.Fatalf("unexpected result %+v", result)
	}
}

func TestRecordedToolRun(t *testing.T) {
	agent := ai.NewAgent[struct{}, string](vcrModel(t, "tool_run"),
		ai.WithInstructions("Use the get_weather tool, then answer briefly."),
	)
	called := false
	ai.AddSimpleTool(agent, "get_weather", func(_ context.Context, args struct {
		City string `json:"city" jsonschema:"description=City name"`
	}) (string, error) {
		called = true
		return "sunny, 21C in " + args.City, nil
	}, ai.WithDescription("Get current weather for a city"))

	result, err := agent.Run(t.Context(), "What is the weather in Berlin?", struct{}{})
	if err != nil {
		t.Fatal(err)
	}
	if !called || result.Output == "" {
		t.Fatalf("called=%v output=%q", called, result.Output)
	}
}

func TestAssistantHistoryWithMixedParts(t *testing.T) {
	var gotBody map[string]any
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{"model":"m","content":[{"type":"text","text":"ok"}],"usage":{}}`))
	})
	msgs := []ai.ModelMessage{ai.ModelResponse{Parts: []ai.ResponsePart{
		ai.TextPart{Content: "let me check"},
		ai.ThinkingPart{Content: "hidden"},
		ai.ToolCallPart{ToolName: "t", Args: json.RawMessage(`{}`), ToolCallID: "tu1"},
	}}}
	if _, err := model.Request(t.Context(), msgs, ai.ModelRequestParams{AllowText: true}); err != nil {
		t.Fatal(err)
	}
	messages := gotBody["messages"].([]any)
	carried := messages[0].(map[string]any)
	if carried["role"] != "user" || carried["content"].([]any)[0].(map[string]any)["text"] !=
		"<assistant_thinking>\nhidden\n</assistant_thinking>" {
		t.Fatalf("expected thinking carried in a user turn, got %v", carried)
	}
	blocks := messages[1].(map[string]any)["content"].([]any)
	if len(blocks) != 2 {
		t.Fatalf("expected text + tool_use, got %v", blocks)
	}
	if blocks[1].(map[string]any)["type"] != "tool_use" {
		t.Fatalf("unexpected blocks %v", blocks)
	}
}

func TestNonNativeThinkingIsCarriedWithAttribution(t *testing.T) {
	var gotBody struct {
		Messages []struct {
			Role    string `json:"role"`
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		} `json:"messages"`
	}
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{"model":"m","content":[{"type":"text","text":"ok"}],"usage":{}}`))
	})
	if !model.ModelProfile().MimicsAssistantMessageFormatting {
		t.Fatal("Claude profile should mimic assistant formatting")
	}
	msgs := []ai.ModelMessage{
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "hi"}}},
		ai.ModelResponse{ModelName: `gpt"5`, ProviderName: "openai", Parts: []ai.ResponsePart{
			ai.ThinkingPart{Content: "about </assistant_thinking> and < / ASSISTANT_THINKING>", ProviderName: "openai"},
			ai.ThinkingPart{Content: "", Signature: "redacted", ProviderName: "openai"},
		}},
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "again"}}},
	}
	if _, err := model.Request(t.Context(), msgs, ai.ModelRequestParams{AllowText: true}); err != nil {
		t.Fatal(err)
	}
	if len(gotBody.Messages) != 3 {
		t.Fatalf("expected the empty assistant turn to be dropped, got %+v", gotBody.Messages)
	}
	carried := gotBody.Messages[1]
	want := "<assistant_thinking model=\"gpt&quot;5\" provider=\"openai\">\n" +
		"about &lt;/assistant_thinking> and &lt; / ASSISTANT_THINKING>\n</assistant_thinking>"
	if carried.Role != "user" || len(carried.Content) != 1 || carried.Content[0].Text != want {
		t.Fatalf("carried = %+v", carried)
	}
}

func TestNonNativeThinkingStaysInAssistantTurnWhenMimicryDisabled(t *testing.T) {
	var gotBody map[string]any
	model := newServerWithOptions(t, func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{"model":"m","content":[{"type":"text","text":"ok"}],"usage":{}}`))
	}, anthropic.WithMimicsAssistantMessageFormatting(false))
	msgs := []ai.ModelMessage{ai.ModelResponse{Parts: []ai.ResponsePart{ai.ThinkingPart{Content: "hidden"}}}}
	if _, err := model.Request(t.Context(), msgs, ai.ModelRequestParams{AllowText: true}); err != nil {
		t.Fatal(err)
	}
	messages := gotBody["messages"].([]any)
	assistant := messages[0].(map[string]any)
	block := assistant["content"].([]any)[0].(map[string]any)
	if len(messages) != 1 || assistant["role"] != "assistant" || block["text"] != "<thinking>\nhidden\n</thinking>" {
		t.Fatalf("messages = %v", messages)
	}
}

func TestReplayedThinkingBlockWithEmptyContentKeepsThinkingField(t *testing.T) {
	var gotBody map[string]any
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{"model":"m","content":[{"type":"text","text":"ok"}],"usage":{}}`))
	})
	msgs := []ai.ModelMessage{ai.ModelResponse{Parts: []ai.ResponsePart{
		ai.ThinkingPart{Content: "", Signature: "sig"},
		ai.ToolCallPart{ToolName: "t", Args: json.RawMessage(`{}`), ToolCallID: "tu1"},
	}}}
	if _, err := model.Request(t.Context(), msgs, ai.ModelRequestParams{AllowText: true}); err != nil {
		t.Fatal(err)
	}
	blocks := gotBody["messages"].([]any)[0].(map[string]any)["content"].([]any)
	block := blocks[0].(map[string]any)
	if block["type"] != "thinking" {
		t.Fatalf("expected a thinking block first, got %v", blocks)
	}
	if thinking, ok := block["thinking"]; !ok || thinking != "" {
		t.Fatalf(`expected "thinking":"" to be present (not omitted), got %v`, block)
	}
}

func TestMultimodalUserPrompt(t *testing.T) {
	var gotBody map[string]any
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{"model":"m","content":[{"type":"text","text":"a cat"}],"usage":{}}`))
	})
	msgs := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Contents: []ai.UserContent{
		ai.TextContent{Text: "what is this?"},
		ai.BinaryContent{Data: []byte("hi"), MediaType: "image/png"},
		ai.BinaryContent{Data: []byte("pdf"), MediaType: "application/pdf"},
		ai.BinaryContent{Data: []byte("text"), MediaType: "text/plain"},
		ai.ImageURL{URL: "https://example.com/cat.png"},
		ai.DocumentURL{URL: "https://example.com/report.pdf"},
		ai.UploadedFile{FileID: "file-image", ProviderName: "anthropic", MediaType: "image/png"},
		ai.UploadedFile{FileID: "file-document", ProviderName: "anthropic", MediaType: "application/pdf"},
	}}}}}
	if _, err := model.Request(t.Context(), msgs, ai.ModelRequestParams{AllowText: true}); err != nil {
		t.Fatal(err)
	}
	blocks := gotBody["messages"].([]any)[0].(map[string]any)["content"].([]any)
	if len(blocks) != 8 {
		t.Fatalf("unexpected blocks %v", blocks)
	}
	source := blocks[1].(map[string]any)["source"].(map[string]any)
	if source["type"] != "base64" || source["data"] != "aGk=" || source["media_type"] != "image/png" {
		t.Fatalf("unexpected image source %v", source)
	}
	pdfSource := blocks[2].(map[string]any)["source"].(map[string]any)
	textSource := blocks[3].(map[string]any)["source"].(map[string]any)
	if blocks[2].(map[string]any)["type"] != "document" || pdfSource["type"] != "base64" ||
		pdfSource["data"] != "cGRm" || blocks[3].(map[string]any)["type"] != "document" ||
		textSource["type"] != "text" || textSource["data"] != "text" {
		t.Fatalf("unexpected inline documents: pdf=%#v text=%#v", blocks[2], blocks[3])
	}
	urlSource := blocks[4].(map[string]any)["source"].(map[string]any)
	if urlSource["type"] != "url" || urlSource["url"] != "https://example.com/cat.png" {
		t.Fatalf("unexpected url source %v", urlSource)
	}
	documentURL := blocks[5].(map[string]any)
	if documentURL["type"] != "document" ||
		documentURL["source"].(map[string]any)["url"] != "https://example.com/report.pdf" {
		t.Fatalf("unexpected document URL: %#v", documentURL)
	}
	imageFile := blocks[6].(map[string]any)
	documentFile := blocks[7].(map[string]any)
	if imageFile["type"] != "image" || imageFile["source"].(map[string]any)["file_id"] != "file-image" ||
		documentFile["type"] != "document" ||
		documentFile["source"].(map[string]any)["file_id"] != "file-document" {
		t.Fatalf("unexpected uploaded files: image=%#v document=%#v", imageFile, documentFile)
	}
}

func TestDownloadedFileContent(t *testing.T) {
	fileServer := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
		response.Header().Set("Content-Type", "application/octet-stream")
		_, _ = response.Write([]byte(strings.TrimPrefix(request.URL.Path, "/")))
	}))
	defer fileServer.Close()
	var body map[string]any
	model := newServer(t, func(response http.ResponseWriter, request *http.Request) {
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		_, _ = response.Write([]byte(`{"model":"m","content":[{"type":"text","text":"done"}],"usage":{}}`))
	})
	messages := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Contents: []ai.UserContent{
		ai.ImageURL{URL: fileServer.URL + "/image.png", ForceDownload: ai.FileDownloadAllowLocal},
		ai.DocumentURL{URL: fileServer.URL + "/document.pdf", ForceDownload: ai.FileDownloadAllowLocal},
		ai.DocumentURL{URL: fileServer.URL + "/text.txt", ForceDownload: ai.FileDownloadAllowLocal},
	}}}}}
	if _, err := model.Request(t.Context(), messages, ai.ModelRequestParams{}); err != nil {
		t.Fatal(err)
	}
	blocks := body["messages"].([]any)[0].(map[string]any)["content"].([]any)
	if blocks[0].(map[string]any)["source"].(map[string]any)["data"] != "aW1hZ2UucG5n" ||
		blocks[1].(map[string]any)["source"].(map[string]any)["data"] != "ZG9jdW1lbnQucGRm" ||
		blocks[2].(map[string]any)["source"].(map[string]any)["data"] != "text.txt" {
		t.Fatalf("unexpected downloaded files: %#v", blocks)
	}

	for name, content := range map[string]ai.UserContent{
		"audio URL": ai.AudioURL{URL: "https://example.com/audio.mp3"},
		"video URL": ai.VideoURL{URL: "https://example.com/video.mp4"},
		"binary audio": ai.BinaryContent{
			Data: []byte("audio"), MediaType: "audio/mpeg",
		},
		"document media": ai.DocumentURL{URL: "https://example.com/document.docx"},
		"image mode": ai.ImageURL{
			URL: "https://example.com/image.png", ForceDownload: "invalid",
		},
		"image media": ai.ImageURL{
			URL: fileServer.URL + "/image", ForceDownload: ai.FileDownloadAllowLocal,
		},
		"image download": ai.ImageURL{
			URL: fileServer.URL + "/image.png", ForceDownload: ai.FileDownloadSafe,
		},
		"image content type": ai.ImageURL{
			URL: fileServer.URL + "/image.unknown", MediaType: "application/unknown",
			ForceDownload: ai.FileDownloadAllowLocal,
		},
		"document mode": ai.DocumentURL{
			URL: "https://example.com/report.pdf", ForceDownload: "invalid",
		},
		"document inference": ai.DocumentURL{URL: "https://example.com/report"},
		"blocked local":      ai.DocumentURL{URL: fileServer.URL + "/text.txt"},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := model.Request(t.Context(), []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
				ai.UserPromptPart{Contents: []ai.UserContent{content}},
			}}}, ai.ModelRequestParams{})
			if err == nil {
				t.Fatal("unsupported Anthropic content succeeded")
			}
		})
	}
}

func TestImageURLForceDownloadMediaType(t *testing.T) {
	pngBytes := []byte("\x89PNG\r\n\x1a\n")
	jpegBytes := []byte("\xff\xd8\xff\xe0")
	webpBytes := []byte("RIFF\x00\x00\x00\x00WEBP")
	gif89aBytes := []byte("GIF89a")
	gif87aBytes := []byte("GIF87a")
	opaqueBytes := []byte("opaque")

	for _, test := range []struct {
		name        string
		path        string
		explicit    string
		contentType string
		content     []byte
		wantType    string
	}{
		{
			name: "png behind jpg url", path: "/photo.jpg",
			contentType: "image/png", content: pngBytes, wantType: "image/png",
		},
		{
			name: "webp bytes", path: "/photo.jpg",
			contentType: "image/webp; charset=binary", content: webpBytes, wantType: "image/webp",
		},
		{
			name: "no extension", path: "/render?id=42",
			contentType: "image/png", content: pngBytes, wantType: "image/png",
		},
		{
			name: "server type contradicts bytes", path: "/logo.png",
			contentType: "image/webp", content: pngBytes, wantType: "image/png",
		},
		{
			name: "bytes contradict url and server", path: "/logo.png",
			contentType: "image/png", content: jpegBytes, wantType: "image/jpeg",
		},
		{
			name: "generic server type falls back to url", path: "/photo.jpg",
			contentType: "application/octet-stream", content: opaqueBytes, wantType: "image/jpeg",
		},
		{
			name: "non-image server type falls back to url", path: "/photo.jpg",
			contentType: "text/html", content: opaqueBytes, wantType: "image/jpeg",
		},
		{
			name: "gif89a behind gif url", path: "/anim.gif",
			contentType: "image/jpeg", content: gif89aBytes, wantType: "image/gif",
		},
		{
			name: "gif89a behind jpg url", path: "/photo.jpg",
			contentType: "image/gif", content: gif89aBytes, wantType: "image/gif",
		},
		{
			name: "gif87a behind jpg url", path: "/photo.jpg",
			contentType: "image/jpeg", content: gif87aBytes, wantType: "image/gif",
		},
		{
			name: "explicit differs from url", path: "/logo.png", explicit: "image/jpeg",
			contentType: "image/png", content: pngBytes, wantType: "image/jpeg",
		},
		{
			name: "explicit without extension", path: "/render?id=42", explicit: "image/jpeg",
			contentType: "image/png", content: pngBytes, wantType: "image/jpeg",
		},
		{
			name: "explicit equals url lets bytes win", path: "/photo.jpg", explicit: "image/jpeg",
			contentType: "image/png", content: pngBytes, wantType: "image/png",
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			fileServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", test.contentType)
				_, _ = w.Write(test.content)
			}))
			defer fileServer.Close()

			var body map[string]any
			model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Error(err)
				}
				_, _ = w.Write([]byte(`{"model":"m","content":[{"type":"text","text":"ok"}],"usage":{}}`))
			})

			messages := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{
				Contents: []ai.UserContent{ai.ImageURL{
					URL:           fileServer.URL + test.path,
					MediaType:     test.explicit,
					ForceDownload: ai.FileDownloadAllowLocal,
				}},
			}}}}
			if _, err := model.Request(t.Context(), messages, ai.ModelRequestParams{}); err != nil {
				t.Fatal(err)
			}
			source := body["messages"].([]any)[0].(map[string]any)["content"].([]any)[0].(map[string]any)["source"].(map[string]any)
			if source["media_type"] != test.wantType || source["data"] != base64.StdEncoding.EncodeToString(test.content) {
				t.Fatalf("unexpected image source: %#v, want media_type=%q", source, test.wantType)
			}
		})
	}

	t.Run("unrecognized bytes without url extension fails before request", func(t *testing.T) {
		fileServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "image/png")
			_, _ = w.Write(opaqueBytes)
		}))
		defer fileServer.Close()

		called := false
		model := newServer(t, func(w http.ResponseWriter, _ *http.Request) {
			called = true
			_, _ = w.Write([]byte(`{"model":"m","content":[{"type":"text","text":"ok"}],"usage":{}}`))
		})
		messages := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{
			Contents: []ai.UserContent{ai.ImageURL{
				URL:           fileServer.URL + "/render?id=42",
				ForceDownload: ai.FileDownloadAllowLocal,
			}},
		}}}}
		if _, err := model.Request(t.Context(), messages, ai.ModelRequestParams{}); err == nil ||
			!strings.Contains(err.Error(), "cannot infer media type") {
			t.Fatalf("unexpected error: %v", err)
		}
		if called {
			t.Fatal("model request should not have been sent")
		}
	})
}

func TestAnthropicCachePoints(t *testing.T) {
	var body map[string]any
	model := newServer(t, func(response http.ResponseWriter, request *http.Request) {
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		_, _ = response.Write([]byte(`{"model":"m","content":[{"type":"text","text":"ok"}],"usage":{}}`))
	})
	messages := []ai.ModelMessage{
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Contents: []ai.UserContent{
			ai.TextContent{Text: "old"}, ai.CachePoint{TTL: ai.CachePointTTL1Hour},
			ai.TextContent{Text: "middle"}, ai.CachePoint{},
		}}}},
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Contents: []ai.UserContent{
			ai.TextContent{Text: "new one"}, ai.CachePoint{},
			ai.TextContent{Text: "new two"}, ai.CachePoint{},
			ai.TextContent{Text: "new three"}, ai.CachePoint{TTL: ai.CachePointTTL1Hour},
		}}}},
	}
	if _, err := model.Request(t.Context(), messages, ai.ModelRequestParams{}); err != nil {
		t.Fatal(err)
	}
	wireMessages := body["messages"].([]any)
	old := wireMessages[0].(map[string]any)["content"].([]any)
	newer := wireMessages[1].(map[string]any)["content"].([]any)
	if old[0].(map[string]any)["cache_control"] != nil ||
		old[1].(map[string]any)["cache_control"].(map[string]any)["ttl"] != "1h" {
		t.Fatalf("old Anthropic cache points were not limited: %#v", old)
	}
	for index, block := range newer {
		cache := block.(map[string]any)["cache_control"].(map[string]any)
		if cache["type"] != "ephemeral" || cache["ttl"] != "1h" {
			t.Fatalf("unexpected Anthropic cache point %d: %#v", index, block)
		}
	}

	messages = []ai.ModelMessage{
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "prior"}}},
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Contents: []ai.UserContent{
			ai.CachePoint{TTL: ai.CachePointTTL1Hour},
		}}}},
	}
	if _, err := model.Request(t.Context(), messages, ai.ModelRequestParams{}); err != nil {
		t.Fatal(err)
	}
	wireMessages = body["messages"].([]any)
	if len(wireMessages) != 1 ||
		wireMessages[0].(map[string]any)["content"].([]any)[0].(map[string]any)["cache_control"].(map[string]any)["ttl"] != "1h" {
		t.Fatalf("leading cache point did not attach to prior content: %#v", wireMessages)
	}
}

func TestAnthropicCachePointAfterReplayedMCPToolResult(t *testing.T) {
	var body map[string]any
	model := newServer(t, func(response http.ResponseWriter, request *http.Request) {
		body = nil
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		_, _ = response.Write([]byte(`{"model":"m","content":[{"type":"text","text":"ok"}],"usage":{}}`))
	})
	history := []ai.ModelMessage{
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "What is the repository?"}}},
		ai.ModelResponse{ProviderName: "anthropic", Parts: []ai.ResponsePart{
			ai.NativeToolCallPart{
				ToolName: "mcp_server:deepwiki", ToolCallID: "call", ToolKind: ai.ToolPartKindMCPServer,
				Args:         json.RawMessage(`{"action":"call_tool","tool_name":"ask_question","tool_args":{}}`),
				ProviderName: "anthropic",
			},
			ai.NativeToolReturnPart{
				ToolName: "mcp_server:deepwiki", ToolCallID: "call", ToolKind: ai.ToolPartKindMCPServer,
				Content: map[string]any{
					"content": []any{map[string]any{"type": "text", "text": "An agent framework."}}, "is_error": false,
				},
				ProviderName: "anthropic",
			},
		}},
	}
	messageSettings, err := (anthropic.Settings{CacheMessages: anthropic.CacheTTL5Minutes}).Build()
	if err != nil {
		t.Fatal(err)
	}
	for name, test := range map[string]struct {
		messages []ai.ModelMessage
		settings ai.ModelSettings
	}{
		"explicit": {messages: append(slices.Clone(history), ai.ModelRequest{Parts: []ai.RequestPart{
			ai.UserPromptPart{Contents: []ai.UserContent{ai.CachePoint{}, ai.TextContent{Text: "Summarize that."}}},
		}})},
		"messages": {messages: history, settings: messageSettings},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := model.Request(t.Context(), test.messages, ai.ModelRequestParams{Settings: test.settings})
			if err != nil {
				t.Fatal(err)
			}
			result := body["messages"].([]any)[1].(map[string]any)["content"].([]any)[1].(map[string]any)
			if result["type"] != "mcp_tool_result" ||
				!reflect.DeepEqual(result["cache_control"], map[string]any{"type": "ephemeral", "ttl": "5m"}) {
				t.Fatalf("cache point did not land on the replayed MCP result: %#v", body["messages"])
			}
		})
	}
}

func TestAnthropicPromptCacheSettings(t *testing.T) {
	var bodies []map[string]any
	model := newServer(t, func(response http.ResponseWriter, request *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		bodies = append(bodies, body)
		if strings.HasSuffix(request.URL.Path, "/count_tokens") {
			_, _ = response.Write([]byte(`{"input_tokens":42}`))
			return
		}
		_, _ = response.Write([]byte(`{"model":"m","content":[{"type":"text","text":"ok"}],"usage":{}}`))
	})
	settings, err := (anthropic.Settings{
		Common:               ai.ModelSettings{ExtraBody: map[string]any{"custom": true}},
		Cache:                anthropic.CacheTTL1Hour,
		CacheInstructions:    anthropic.CacheTTL5Minutes,
		CacheToolDefinitions: anthropic.CacheTTL1Hour,
	}).Build()
	if err != nil {
		t.Fatal(err)
	}
	messages := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{
		Contents: []ai.UserContent{
			ai.TextContent{Text: "one"}, ai.CachePoint{},
			ai.TextContent{Text: "two"}, ai.CachePoint{},
			ai.TextContent{Text: "three"}, ai.CachePoint{},
			ai.TextContent{Text: "four"}, ai.CachePoint{TTL: ai.CachePointTTL1Hour},
		},
	}}}}
	params := ai.ModelRequestParams{
		Instructions: "static\n\ndynamic",
		InstructionParts: []ai.InstructionPart{
			{Content: "static"}, {Content: "dynamic", Dynamic: true},
		},
		Tools:    []ai.ToolDefinition{{Name: "lookup", Schema: map[string]any{"type": "object"}}},
		Settings: settings,
	}
	if _, err := model.Request(t.Context(), messages, params); err != nil {
		t.Fatal(err)
	}
	counted, err := model.CountTokens(t.Context(), messages, params)
	if err != nil {
		t.Fatal(err)
	}
	if counted.InputTokens != 42 || len(bodies) != 2 {
		t.Fatalf("unexpected count result: %+v bodies=%d", counted, len(bodies))
	}
	for _, body := range bodies {
		automatic := body["cache_control"]
		system := body["system"].([]any)
		tools := body["tools"].([]any)
		blocks := body["messages"].([]any)[0].(map[string]any)["content"].([]any)
		if automatic != nil || body["custom"] != true ||
			system[0].(map[string]any)["cache_control"].(map[string]any)["ttl"] != "1h" ||
			system[1].(map[string]any)["cache_control"] != nil ||
			tools[0].(map[string]any)["cache_control"].(map[string]any)["ttl"] != "1h" {
			t.Fatalf("unexpected Anthropic cache settings: %#v", body)
		}
		for index, block := range blocks {
			cache := block.(map[string]any)["cache_control"]
			if (index >= len(blocks)-2) != (cache != nil) {
				t.Fatalf("explicit cache budget kept wrong message point: %#v", blocks)
			}
		}
	}
	if duration, ok := ai.ResolveCacheRetention(model, &settings); !ok || duration != time.Hour {
		t.Fatalf("unexpected Anthropic cache retention: %s %v", duration, ok)
	}
	if duration, ok := model.PromptCacheRetention(ai.ModelSettings{}); ok || duration != 0 {
		t.Fatalf("unexpected empty Anthropic cache retention: %s %v", duration, ok)
	}

	messageSettings, err := (anthropic.Settings{CacheMessages: anthropic.CacheTTL5Minutes}).Build()
	if err != nil {
		t.Fatal(err)
	}
	params = ai.ModelRequestParams{Settings: messageSettings}
	messages = []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{
		Contents: []ai.UserContent{ai.TextContent{Text: "stable"}, ai.CachePoint{TTL: ai.CachePointTTL1Hour}},
	}}}}
	if _, err := model.Request(t.Context(), messages, params); err != nil {
		t.Fatal(err)
	}
	blocks := bodies[2]["messages"].([]any)[0].(map[string]any)["content"].([]any)
	if blocks[0].(map[string]any)["cache_control"].(map[string]any)["ttl"] != "1h" {
		t.Fatalf("message caching replaced an explicit marker: %#v", blocks)
	}
	if duration, ok := ai.ResolveCacheRetention(model, &messageSettings); !ok || duration != 5*time.Minute {
		t.Fatalf("unexpected message-cache retention: %s %v", duration, ok)
	}
}

func TestAnthropicCachePointErrors(t *testing.T) {
	model := newServer(t, func(http.ResponseWriter, *http.Request) {
		t.Fatal("invalid cache point reached transport")
	})
	for name, contents := range map[string][]ai.UserContent{
		"first":   {ai.CachePoint{}, ai.TextContent{Text: "later"}},
		"invalid": {ai.TextContent{Text: "first"}, ai.CachePoint{TTL: "1d"}},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := model.Request(t.Context(), []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
				ai.UserPromptPart{Contents: contents},
			}}}, ai.ModelRequestParams{})
			if err == nil || !strings.Contains(err.Error(), "cache point") {
				t.Fatalf("unexpected cache-point error: %v", err)
			}
		})
	}
	_, err := model.Request(t.Context(), []ai.ModelMessage{
		ai.ModelResponse{Parts: []ai.ResponsePart{ai.ThinkingPart{
			Content: "thought", Signature: "signed", ProviderName: "anthropic",
		}}},
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Contents: []ai.UserContent{ai.CachePoint{}}}}},
	}, ai.ModelRequestParams{})
	if err == nil || !strings.Contains(err.Error(), `cache control not supported for content type "thinking"`) {
		t.Fatalf("unexpected unsupported cache target error: %v", err)
	}
}

func TestMultimodalUnknownContent(t *testing.T) {
	model := newServer(t, func(w http.ResponseWriter, _ *http.Request) { _, _ = w.Write([]byte(`{}`)) })
	for _, test := range []struct {
		name    string
		content ai.UserContent
		want    string
	}{
		{name: "unknown", content: nil, want: "unsupported user content"},
		{name: "foreign file", content: ai.UploadedFile{
			FileID: "file", ProviderName: "openai", MediaType: "image/png",
		}, want: "belongs to provider"},
		{name: "unsupported file", content: ai.UploadedFile{
			FileID: "file", ProviderName: "anthropic", MediaType: "audio/wav",
		}, want: "unsupported uploaded file media type"},
	} {
		t.Run(test.name, func(t *testing.T) {
			msgs := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
				ai.UserPromptPart{Contents: []ai.UserContent{test.content}},
			}}}
			if _, err := model.Request(t.Context(), msgs, ai.ModelRequestParams{}); err == nil ||
				!strings.Contains(err.Error(), test.want) {
				t.Fatalf("unexpected user content error: %v", err)
			}
		})
	}
}

func TestNativeJSONOutputMode(t *testing.T) {
	var body map[string]any
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{"model":"m","content":[{"type":"text","text":"{\"value\":1}"}],"usage":{}}`))
	})
	params := ai.ModelRequestParams{
		OutputSchema: map[string]any{
			"type": "object", "properties": map[string]any{"value": map[string]any{"type": "integer"}},
		},
		OutputMode: ai.OutputModeNative,
	}
	if _, err := model.Request(t.Context(), nil, params); err != nil {
		t.Fatal(err)
	}
	format := body["output_config"].(map[string]any)["format"].(map[string]any)
	if format["type"] != "json_schema" || format["schema"].(map[string]any)["type"] != "object" {
		t.Fatalf("unexpected output config: %#v", body)
	}

	unsupported := newNamedServer(t, "claude-3-haiku", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{}`))
	})
	if _, err := unsupported.Request(t.Context(), nil, params); err == nil || !strings.Contains(err.Error(), "not support") {
		t.Fatalf("expected unsupported error, got %v", err)
	}
	params.OutputMode = ai.OutputModePrompted
	if _, err := unsupported.Request(t.Context(), nil, params); err != nil {
		t.Fatalf("prompted output should not request native mode: %v", err)
	}
}

func TestStrictToolDefinition(t *testing.T) {
	var gotBody map[string]any
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{"model":"m","content":[{"type":"text","text":"ok"}],"usage":{}}`))
	})
	strict := true
	params := ai.ModelRequestParams{AllowText: true, Tools: []ai.ToolDefinition{{
		Name: "search", Schema: map[string]any{"type": "object"}, Strict: &strict,
	}}}
	if _, err := model.Request(t.Context(), nil, params); err != nil {
		t.Fatal(err)
	}
	tool := gotBody["tools"].([]any)[0].(map[string]any)
	if tool["strict"] != true {
		t.Fatalf("strict flag not sent: %v", tool)
	}
}

func TestParallelToolCallsSetting(t *testing.T) {
	for _, test := range []struct {
		name        string
		parallel    bool
		outputTool  bool
		wantType    string
		wantDisable bool
	}{
		{name: "disable automatic tools", parallel: false, wantType: "auto", wantDisable: true},
		{name: "enable required output", parallel: true, outputTool: true, wantType: "any", wantDisable: false},
	} {
		t.Run(test.name, func(t *testing.T) {
			var gotBody map[string]any
			model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
				if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
					t.Error(err)
				}
				_, _ = w.Write([]byte(`{"model":"m","content":[{"type":"text","text":"ok"}],"usage":{}}`))
			})
			params := ai.ModelRequestParams{
				AllowText: true,
				Tools:     []ai.ToolDefinition{{Name: "work", Schema: map[string]any{"type": "object"}}},
				Settings:  ai.ModelSettings{ParallelToolCalls: &test.parallel},
			}
			if test.outputTool {
				params.AllowText = false
				params.OutputTool = &ai.ToolDefinition{Name: "final_result", Schema: map[string]any{"type": "object"}}
			}
			if _, err := model.Request(t.Context(), nil, params); err != nil {
				t.Fatal(err)
			}
			choice := gotBody["tool_choice"].(map[string]any)
			if choice["type"] != test.wantType || choice["disable_parallel_tool_use"] != test.wantDisable {
				t.Fatalf("unexpected tool choice %v", choice)
			}
		})
	}
}

func TestAnthropicCompactionRoundTripTrimsHistory(t *testing.T) {
	var body map[string]any
	var beta string
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		beta = r.Header.Get("anthropic-beta")
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Fatal(err)
		}
		_, _ = w.Write([]byte(`{
			"id":"response", "model":"claude", "stop_reason":"end_turn",
			"content":[
				{"type":"compaction","content":"New summary.","encrypted_content":"new-encrypted"},
				{"type":"text","text":"done"}
			],
			"usage":{"input_tokens":1,"output_tokens":1}
		}`))
	})
	messages := []ai.ModelMessage{
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "drop"}}},
		ai.ModelResponse{Parts: []ai.ResponsePart{
			ai.TextPart{Content: "drop before boundary"},
			ai.CompactionPart{
				Content: "Old summary.", ProviderName: "anthropic",
				ProviderDetails: map[string]any{"encrypted_content": "old-encrypted"},
			},
			ai.TextPart{Content: "keep after boundary"},
		}},
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "keep tail"}}},
	}
	response, err := model.Request(t.Context(), messages, ai.ModelRequestParams{
		AllowText: true, Instructions: "standing",
	})
	if err != nil {
		t.Fatal(err)
	}
	wireMessages := body["messages"].([]any)
	contextManagement := body["context_management"].(map[string]any)
	edits := contextManagement["edits"].([]any)
	tail := wireMessages[1].(map[string]any)["content"].([]any)
	if len(tail) != 2 || tail[0].(map[string]any)["text"] != "keep tail" || tail[1].(map[string]any)["text"] != "standing" {
		t.Fatalf("instructions were not restated after the compaction: %+v", tail)
	}
	if len(wireMessages) != 2 || body["system"] != "standing" || len(edits) != 1 ||
		edits[0].(map[string]any)["type"] != "compact_20260112" ||
		!strings.Contains(beta, "compact-2026-01-12") {
		t.Fatalf("unexpected compacted Anthropic request messages=%+v beta=%q", wireMessages, beta)
	}
	assistant := wireMessages[0].(map[string]any)["content"].([]any)
	if len(assistant) != 2 || assistant[0].(map[string]any)["type"] != "compaction" ||
		assistant[0].(map[string]any)["content"] != "Old summary." ||
		assistant[0].(map[string]any)["encrypted_content"] != "old-encrypted" ||
		assistant[1].(map[string]any)["text"] != "keep after boundary" {
		t.Fatalf("unexpected Anthropic compaction blocks: %+v", assistant)
	}
	compaction, ok := response.Parts[0].(ai.CompactionPart)
	if !ok || compaction.Content != "New summary." || compaction.ProviderName != "anthropic" ||
		compaction.EncryptedContent != "new-encrypted" || compaction.ProviderDetails != nil || response.Text() != "done" {
		t.Fatalf("unexpected Anthropic compaction response: %+v", response.Parts)
	}
}

func TestAnthropicIgnoresInvalidCompactionBoundaries(t *testing.T) {
	for name, compaction := range map[string]ai.CompactionPart{
		"foreign": {Content: "Summary.", ProviderName: "openai"},
		"contentless": {
			ProviderName: "anthropic", ProviderDetails: map[string]any{"encrypted_content": "opaque"},
		},
	} {
		t.Run(name, func(t *testing.T) {
			var body map[string]any
			var beta string
			model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
				beta = r.Header.Get("anthropic-beta")
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Fatal(err)
				}
				_, _ = w.Write([]byte(`{
					"id":"response", "model":"claude", "stop_reason":"end_turn",
					"content":[{"type":"text","text":"done"}], "usage":{}
				}`))
			})
			messages := []ai.ModelMessage{
				ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "keep"}}},
				ai.ModelResponse{Parts: []ai.ResponsePart{compaction, ai.TextPart{Content: "assistant"}}},
			}
			if _, err := model.Request(t.Context(), messages, ai.ModelRequestParams{AllowText: true}); err != nil {
				t.Fatal(err)
			}
			if len(body["messages"].([]any)) != 2 || strings.Contains(beta, "compact-2026-01-12") {
				t.Fatalf("invalid compaction changed Anthropic input=%+v beta=%q", body["messages"], beta)
			}
		})
	}
}

func TestAnthropicCompactionContextManagementOverride(t *testing.T) {
	var body map[string]any
	var beta string
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		beta = r.Header.Get("anthropic-beta")
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Fatal(err)
		}
		_, _ = w.Write([]byte(`{
			"id":"response", "model":"claude", "stop_reason":"end_turn",
			"content":[{"type":"text","text":"done"}], "usage":{}
		}`))
	})
	messages := []ai.ModelMessage{ai.ModelResponse{Parts: []ai.ResponsePart{ai.CompactionPart{
		Content: "Summary.", ProviderName: "anthropic",
	}}}}
	settings := ai.ModelSettings{
		ExtraHeaders: map[string]string{"anthropic-beta": "custom-beta, compact-2026-01-12"},
		ExtraBody: map[string]any{"context_management": map[string]any{
			"edits": []any{map[string]any{"type": "custom"}},
		}},
	}
	if _, err := model.Request(t.Context(), messages, ai.ModelRequestParams{
		AllowText: true, Settings: settings,
	}); err != nil {
		t.Fatal(err)
	}
	edits := body["context_management"].(map[string]any)["edits"].([]any)
	if len(edits) != 1 || edits[0].(map[string]any)["type"] != "custom" ||
		beta != "custom-beta,compact-2026-01-12" {
		t.Fatalf("compaction overrides were replaced: body=%+v beta=%q", body, beta)
	}
}

func TestAnthropicDynamicWebSearchVersion(t *testing.T) {
	var body map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		_, _ = response.Write([]byte(`{"content":[{"type":"text","text":"done"}]}`))
	}))
	defer server.Close()
	model := anthropic.NewModel(
		"claude-sonnet-4-6", anthropic.WithAPIKey("key"), anthropic.WithBaseURL(server.URL),
		anthropic.WithHTTPClient(server.Client()),
	)
	if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{
		NativeTools: []ai.NativeTool{&ai.WebSearchTool{}, &ai.WebFetchTool{}, &ai.CodeExecutionTool{}},
	}); err != nil {
		t.Fatal(err)
	}
	tools := body["tools"].([]any)
	if tool := tools[0].(map[string]any); tool["type"] != "web_search_20260209" ||
		tool["max_uses"] != nil || tool["user_location"] != nil {
		t.Fatalf("unexpected dynamic web search tool: %#v", tool)
	}
	if tool := tools[1].(map[string]any); tool["type"] != "web_fetch_20260209" || tool["citations"] != nil {
		t.Fatalf("unexpected dynamic web fetch tool: %#v", tool)
	}
	if tool := tools[2].(map[string]any); tool["type"] != "code_execution_20260120" {
		t.Fatalf("unexpected latest code execution tool: %#v", tool)
	}
}

func TestAnthropicWebSearchResponseAndReplay(t *testing.T) {
	var body map[string]any
	model := newServer(t, func(response http.ResponseWriter, request *http.Request) {
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		_, _ = response.Write([]byte(`{
			"id":"response","model":"claude-sonnet-4-5","content":[
				{"type":"server_tool_use","id":"web-1","name":"web_search","input":{"query":"Go news"},"caller":{"type":"code_execution_20250825"}},
				{"type":"web_search_tool_result","tool_use_id":"web-1","content":[{"type":"web_search_result","url":"https://go.dev","title":"Go"}],"caller":{"type":"code_execution_20250825"}},
				{"type":"text","text":"done"}
			]
		}`))
	})
	response, err := model.Request(t.Context(), nil, ai.ModelRequestParams{NativeTools: []ai.NativeTool{ai.WebSearchTool{}}})
	if err != nil {
		t.Fatal(err)
	}
	if len(response.Parts) != 3 {
		t.Fatalf("unexpected web search response: %#v", response.Parts)
	}
	call := response.Parts[0].(ai.NativeToolCallPart)
	returned := response.Parts[1].(ai.NativeToolReturnPart)
	results := returned.Content.([]any)
	if call.ToolKind != ai.ToolPartKindWebSearch || call.ToolCallID != "web-1" ||
		string(call.Args) != `{"query":"Go news"}` || call.ProviderDetails["anthropic_caller"] == nil ||
		returned.ToolKind != ai.ToolPartKindWebSearch || returned.ToolCallID != "web-1" || len(results) != 1 ||
		returned.ProviderDetails["anthropic_caller"] == nil {
		t.Fatalf("unexpected normalized web search: call=%+v return=%+v", call, returned)
	}
	if _, err := model.Request(t.Context(), []ai.ModelMessage{*response}, ai.ModelRequestParams{}); err != nil {
		t.Fatal(err)
	}
	content := body["messages"].([]any)[0].(map[string]any)["content"].([]any)
	if len(content) != 3 || content[0].(map[string]any)["type"] != "server_tool_use" ||
		content[0].(map[string]any)["name"] != "web_search" || content[0].(map[string]any)["caller"] == nil ||
		content[1].(map[string]any)["type"] != "web_search_tool_result" ||
		content[1].(map[string]any)["caller"] == nil {
		t.Fatalf("unexpected web search replay: %#v", content)
	}

	history := ai.ModelResponse{Parts: []ai.ResponsePart{
		ai.NativeToolCallPart{ToolName: "web_search", ToolCallID: "empty", ToolKind: ai.ToolPartKindWebSearch,
			ProviderName: "anthropic"},
		ai.NativeToolReturnPart{ToolName: "web_search", ToolCallID: "empty", ToolKind: ai.ToolPartKindWebSearch,
			ProviderName: "anthropic", Content: nil},
		ai.NativeToolCallPart{ToolName: "web_search", ToolKind: ai.ToolPartKindWebSearch, ProviderName: "other"},
		ai.NativeToolReturnPart{ToolName: "web_search", ToolKind: ai.ToolPartKindWebSearch, ProviderName: "other"},
	}}
	if _, err := model.Request(t.Context(), []ai.ModelMessage{history}, ai.ModelRequestParams{}); err != nil {
		t.Fatal(err)
	}
	content = body["messages"].([]any)[0].(map[string]any)["content"].([]any)
	if len(content) != 2 || content[0].(map[string]any)["input"].(map[string]any) == nil {
		t.Fatalf("unexpected empty or foreign web search replay: %#v", content)
	}
}

func TestAnthropicContainerAndCodeExecutionSettings(t *testing.T) {
	var body map[string]any
	model := newServer(t, func(response http.ResponseWriter, request *http.Request) {
		body = nil
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		_, _ = response.Write([]byte(`{"content":[{"type":"text","text":"done"}]}`))
	})
	history := []ai.ModelMessage{ai.ModelResponse{
		ProviderName: "anthropic", ProviderDetails: map[string]any{"container_id": "container-history"},
	}}

	container := &anthropic.Container{Skills: []anthropic.ContainerSkill{{
		Type: "anthropic", SkillID: "xlsx", Version: "latest",
	}}}
	settings, err := (anthropic.Settings{
		Container: container, CodeExecutionToolVersion: anthropic.CodeExecutionToolVersion20250825,
	}).Build()
	if err != nil {
		t.Fatal(err)
	}
	container.Skills[0].SkillID = "changed"
	if _, err := model.Request(t.Context(), history, ai.ModelRequestParams{
		Settings: settings, NativeTools: []ai.NativeTool{ai.CodeExecutionTool{}},
	}); err != nil {
		t.Fatal(err)
	}
	wireContainer := body["container"].(map[string]any)
	skill := wireContainer["skills"].([]any)[0].(map[string]any)
	tool := body["tools"].([]any)[0].(map[string]any)
	if wireContainer["id"] != nil || skill["skill_id"] != "xlsx" || tool["type"] != "code_execution_20250825" {
		t.Fatalf("unexpected provider settings request: %#v", body)
	}

	settings, err = (anthropic.Settings{Container: &anthropic.Container{ID: "container-explicit"}}).Build()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := model.Request(t.Context(), history, ai.ModelRequestParams{Settings: settings}); err != nil {
		t.Fatal(err)
	}
	if body["container"] != "container-explicit" {
		t.Fatalf("ID-only container was not unwrapped: %#v", body["container"])
	}

	settings, err = (anthropic.Settings{FreshContainer: true}).Build()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := model.Request(t.Context(), history, ai.ModelRequestParams{Settings: settings}); err != nil {
		t.Fatal(err)
	}
	if _, exists := body["container"]; exists {
		t.Fatalf("fresh request reused a container: %#v", body)
	}

	if _, err := model.Request(t.Context(), history, ai.ModelRequestParams{}); err != nil {
		t.Fatal(err)
	}
	if _, exists := body["container"]; exists {
		t.Fatalf("a request without the code execution tool reused a container: %#v", body)
	}

	legacy := newNamedServer(t, "claude-haiku-4-5", func(http.ResponseWriter, *http.Request) {})
	latest, err := (anthropic.Settings{
		CodeExecutionToolVersion: anthropic.CodeExecutionToolVersion20260120,
	}).Build()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := legacy.Request(t.Context(), nil, ai.ModelRequestParams{
		Settings: latest, NativeTools: []ai.NativeTool{ai.CodeExecutionTool{}},
	}); err == nil || !strings.Contains(err.Error(), "not supported") {
		t.Fatalf("unexpected unsupported code execution version error: %v", err)
	}

	invalid := []anthropic.Settings{
		{Container: &anthropic.Container{}, FreshContainer: true},
		{Container: &anthropic.Container{}},
		{Container: &anthropic.Container{Skills: []anthropic.ContainerSkill{{Type: "custom"}}}},
		{CodeExecutionToolVersion: "future"},
	}
	for index, value := range invalid {
		if _, err := value.Build(); err == nil {
			t.Fatalf("invalid typed settings %d were accepted", index)
		}
	}
	for name, value := range map[string]any{
		"true container":  true,
		"empty ID":        "",
		"nil container":   (*anthropic.Container)(nil),
		"wrong container": 1,
	} {
		if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{
			ExtraBody: map[string]any{"anthropic_container": value},
		}}); err == nil {
			t.Fatalf("invalid %s was accepted", name)
		}
	}
	for name, value := range map[string]any{
		"empty value":   anthropic.Container{},
		"string ID":     "container-string",
		"value ID":      anthropic.Container{ID: "container-value"},
		"value skills":  anthropic.Container{Skills: []anthropic.ContainerSkill{{Type: "anthropic", SkillID: "xlsx", Version: "latest"}}},
		"empty pointer": &anthropic.Container{},
		"pointer ID":    &anthropic.Container{ID: "container-pointer"},
		"pointer skills": &anthropic.Container{Skills: []anthropic.ContainerSkill{{
			Type: "anthropic", SkillID: "xlsx", Version: "latest",
		}}},
	} {
		_, err := model.Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{
			ExtraBody: map[string]any{"anthropic_container": value},
		}})
		wantError := strings.HasPrefix(name, "empty")
		if (err != nil) != wantError {
			t.Fatalf("unexpected direct %s container result: %v", name, err)
		}
	}
	for name, value := range map[string]any{
		"untyped": "20250825",
		"invalid": anthropic.CodeExecutionToolVersion("future"),
	} {
		if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{
			ExtraBody: map[string]any{"anthropic_code_execution_tool_version": value},
		}}); err == nil {
			t.Fatalf("%s code execution version was accepted", name)
		}
	}
	if _, err := (anthropic.Settings{
		Common:         ai.ModelSettings{ExtraBody: map[string]any{"anthropic_container": false}},
		FreshContainer: true,
	}).Build(); err == nil {
		t.Fatal("conflicting container setting was accepted")
	}
	if _, err := (anthropic.Settings{
		Common:                   ai.ModelSettings{ExtraBody: map[string]any{"anthropic_code_execution_tool_version": "auto"}},
		CodeExecutionToolVersion: anthropic.CodeExecutionToolVersionAuto,
	}).Build(); err == nil {
		t.Fatal("conflicting code execution version was accepted")
	}
}

func TestAnthropicAdaptiveThinkingProfiles(t *testing.T) {
	tests := []struct {
		name        string
		model       string
		level       ai.ThinkingLevel
		thinking    string
		budget      float64
		effort      string
		temperature bool
	}{
		{name: "classic", model: "claude-haiku-4-5", level: ai.ThinkingLevelMedium, thinking: "enabled", budget: 10000},
		{name: "adaptive minimal", model: "claude-sonnet-4-6", level: ai.ThinkingLevelMinimal, thinking: "adaptive", effort: "low"},
		{name: "adaptive medium", model: "claude-sonnet-4-6", level: ai.ThinkingLevelMedium, thinking: "adaptive", effort: "medium"},
		{name: "adaptive", model: "claude-sonnet-4-6", level: ai.ThinkingLevelHigh, thinking: "adaptive", effort: "high"},
		{name: "maximum fallback", model: "claude-opus-4-6", level: ai.ThinkingLevelXHigh, thinking: "adaptive", effort: "max"},
		{name: "extended high", model: "claude-opus-4-7", level: ai.ThinkingLevelXHigh, thinking: "adaptive", effort: "xhigh", temperature: true},
		{name: "unqualified adaptive", model: "claude-fable-5", level: ai.ThinkingLevelEnabled, thinking: "adaptive", temperature: true},
		{name: "Opus 5.5", model: "claude-opus-5-5", level: ai.ThinkingLevelXHigh, thinking: "adaptive", effort: "xhigh", temperature: true},
		{name: "Haiku 5.5", model: "claude-haiku-5-5", level: ai.ThinkingLevelXHigh, thinking: "adaptive", effort: "xhigh", temperature: true},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			var body map[string]any
			model := newNamedServer(t, test.model, func(response http.ResponseWriter, request *http.Request) {
				if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
					t.Error(err)
				}
				_, _ = response.Write([]byte(`{"content":[{"type":"text","text":"done"}]}`))
			})
			temperature := 0.3
			if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{
				Thinking: &ai.ThinkingSettings{Level: test.level}, Temperature: &temperature,
			}}); err != nil {
				t.Fatal(err)
			}
			thinking := body["thinking"].(map[string]any)
			actualBudget, _ := thinking["budget_tokens"].(float64)
			if thinking["type"] != test.thinking || actualBudget != test.budget {
				t.Fatalf("unexpected thinking config: %#v", body)
			}
			output, _ := body["output_config"].(map[string]any)
			actualEffort, _ := output["effort"].(string)
			if actualEffort != test.effort {
				t.Fatalf("unexpected effort config: %#v", body)
			}
			_, hasTemperature := body["temperature"]
			if hasTemperature != !test.temperature {
				t.Fatalf("unexpected sampling config: %#v", body)
			}
		})
	}

	t.Run("Opus 5.5 disabled thinking", func(t *testing.T) {
		var body map[string]any
		model := newNamedServer(t, "claude-opus-5-5", func(response http.ResponseWriter, request *http.Request) {
			if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
				t.Error(err)
			}
			_, _ = response.Write([]byte(`{"content":[{"type":"text","text":"done"}]}`))
		})
		settings := mustAnthropicSettings(t, anthropic.Settings{
			Common: ai.ModelSettings{Thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelDisabled}},
			Effort: anthropic.EffortXHigh,
		})
		if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{Settings: settings}); err != nil {
			t.Fatal(err)
		}
		if body["thinking"] != nil || body["output_config"].(map[string]any)["effort"] != "xhigh" {
			t.Fatalf("unexpected Opus 5.5 disabled-thinking request: %#v", body)
		}
	})

	var body map[string]any
	adaptive := newNamedServer(t, "claude-sonnet-4-6", func(response http.ResponseWriter, request *http.Request) {
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		_, _ = response.Write([]byte(`{"content":[{"type":"text","text":"done"}]}`))
	})
	settings, err := (anthropic.Settings{
		Common: ai.ModelSettings{Thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelDisabled}},
		Effort: anthropic.EffortLow,
	}).Build()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := adaptive.Request(t.Context(), nil, ai.ModelRequestParams{
		Settings: settings, OutputMode: ai.OutputModeNative, OutputSchema: map[string]any{"type": "object"},
	}); err != nil {
		t.Fatal(err)
	}
	output := body["output_config"].(map[string]any)
	if output["effort"] != "low" || output["format"].(map[string]any)["type"] != "json_schema" {
		t.Fatalf("native output replaced effort: %#v", body)
	}

	budget := 2048
	if _, err := adaptive.Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{
		Thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelHigh, TokenBudget: &budget},
	}}); err != nil {
		t.Fatal(err)
	}
	if thinking := body["thinking"].(map[string]any); thinking["type"] != "enabled" || thinking["budget_tokens"] != float64(2048) {
		t.Fatalf("explicit budget did not retain extended thinking: %#v", body)
	}

	fitted := newNamedServer(t, "claude-haiku-4-5", func(response http.ResponseWriter, request *http.Request) {
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		_, _ = response.Write([]byte(`{"content":[{"type":"text","text":"done"}]}`))
	})
	for _, test := range []struct {
		name      string
		maxTokens int
		budget    *int
		headers   map[string]string
		want      float64
	}{
		{name: "lowered", maxTokens: 8000, want: 3904},
		{name: "at the minimum", maxTokens: 2000, want: 1024},
		{name: "below the minimum", maxTokens: 1024, want: 10000},
		{name: "already fits", maxTokens: 12000, want: 10000},
		{name: "explicit budget", maxTokens: 8000, budget: &budget, want: 2048},
		{
			name: "interleaved thinking", maxTokens: 8000, want: 10000,
			headers: map[string]string{"anthropic-beta": "interleaved-thinking-2025-05-14"},
		},
	} {
		t.Run("budget fits max tokens/"+test.name, func(t *testing.T) {
			maxTokens := test.maxTokens
			if _, err := fitted.Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{
				MaxTokens: maxTokens, ExtraHeaders: test.headers,
				Thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelMedium, TokenBudget: test.budget},
			}}); err != nil {
				t.Fatal(err)
			}
			if got := body["thinking"].(map[string]any)["budget_tokens"]; got != test.want || body["max_tokens"] != float64(maxTokens) {
				t.Fatalf("budget_tokens = %v, want %v: %#v", got, test.want, body)
			}
		})
	}

	outputTool := &ai.ToolDefinition{Name: "final", Schema: map[string]any{"type": "object"}}
	if _, err := adaptive.Request(t.Context(), nil, ai.ModelRequestParams{
		Settings:   ai.ModelSettings{Thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelHigh}},
		OutputTool: outputTool,
	}); err != nil {
		t.Fatal(err)
	}
	if body["tool_choice"].(map[string]any)["type"] != "any" {
		t.Fatalf("adaptive thinking did not permit forced output: %#v", body)
	}

	for name, modelSettings := range map[string]struct {
		model    string
		settings ai.ModelSettings
	}{
		"budget": {model: "claude-opus-5", settings: ai.ModelSettings{Thinking: &ai.ThinkingSettings{
			Level: ai.ThinkingLevelEnabled, TokenBudget: &budget,
		}}},
		"disabled maximum": {model: "claude-opus-5", settings: mustAnthropicSettings(t, anthropic.Settings{
			Common: ai.ModelSettings{Thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelDisabled}}, Effort: anthropic.EffortMax,
		})},
		"Haiku disabled xhigh": {model: "claude-haiku-5-5", settings: mustAnthropicSettings(t, anthropic.Settings{
			Common: ai.ModelSettings{Thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelDisabled}}, Effort: anthropic.EffortXHigh,
		})},
	} {
		t.Run(name, func(t *testing.T) {
			model := newNamedServer(t, modelSettings.model, func(http.ResponseWriter, *http.Request) {})
			if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{Settings: modelSettings.settings}); err == nil {
				t.Fatal("unsupported thinking profile was accepted")
			}
		})
	}

	if _, err := (anthropic.Settings{Effort: "future"}).Build(); err == nil {
		t.Fatal("invalid typed effort was accepted")
	}
	if _, err := (anthropic.Settings{
		Common: ai.ModelSettings{ExtraBody: map[string]any{"anthropic_effort": anthropic.EffortLow}},
		Effort: anthropic.EffortHigh,
	}).Build(); err == nil {
		t.Fatal("conflicting effort was accepted")
	}
	for name, effort := range map[string]any{"untyped": "low", "invalid": anthropic.Effort("future")} {
		if _, err := adaptive.Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{
			ExtraBody: map[string]any{"anthropic_effort": effort},
		}}); err == nil {
			t.Fatalf("%s direct effort was accepted", name)
		}
	}
}

func TestAnthropicContainerUploadsAndRecovery(t *testing.T) {
	for name, failure := range map[string]struct {
		status int
		body   string
		calls  int
	}{
		"server error": {
			status: http.StatusInternalServerError, calls: 2,
			body: `{"type":"error","error":{"type":"api_error","message":"Internal server error"}}`,
		},
		"container not found": {
			status: http.StatusNotFound, calls: 2,
			body: `{"type":"error","error":{"type":"not_found_error","message":"Container not found: expired"}}`,
		},
		"Bedrock container not found": {
			status: http.StatusNotFound, calls: 2, body: `{"message":"Container not found: expired"}`,
		},
		"other not found": {
			status: http.StatusNotFound, calls: 1,
			body: `{"type":"error","error":{"type":"not_found_error","message":"model: claude-sonnet-4-6"}}`,
		},
	} {
		t.Run(name, func(t *testing.T) {
			var bodies []map[string]any
			server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
				var body map[string]any
				if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
					t.Fatal(err)
				}
				bodies = append(bodies, body)
				if len(bodies) == 1 {
					response.WriteHeader(failure.status)
					_, _ = response.Write([]byte(failure.body))
					return
				}
				_, _ = response.Write([]byte(`{"id":"response","model":"claude-sonnet-4-6","content":[{"type":"text","text":"done"}],"usage":{}}`))
			}))
			defer server.Close()
			model := anthropic.NewModel("claude-sonnet-4-6", anthropic.WithBaseURL(server.URL),
				anthropic.WithHTTPClient(server.Client()))
			history := []ai.ModelMessage{
				ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "first"}}},
				ai.ModelResponse{ProviderName: "anthropic", ProviderDetails: map[string]any{"container_id": "expired"}},
				ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "second"}}},
			}
			_, err := model.Request(t.Context(), history, ai.ModelRequestParams{NativeTools: []ai.NativeTool{
				ai.CodeExecutionTool{Files: []ai.UploadedFile{{FileID: "file-1", ProviderName: "anthropic"}}},
			}})
			if (err != nil) != (failure.calls == 1) || len(bodies) != failure.calls || bodies[0]["container"] != "expired" ||
				failure.calls == 2 && bodies[1]["container"] != nil {
				t.Fatalf("unexpected container retry: err=%v bodies=%#v", err, bodies)
			}
			for _, raw := range bodies[0]["messages"].([]any) {
				message := raw.(map[string]any)
				if message["role"] != "user" {
					continue
				}
				content := message["content"].([]any)
				if content[len(content)-1].(map[string]any)["type"] != "container_upload" {
					t.Fatalf("container upload missing from user turn: %#v", message)
				}
			}
		})
	}
}

func TestAnthropicStaleThinkingRecoveryPersists(t *testing.T) {
	for _, modelName := range []string{"claude-fable-5-1", "claude-fable-5-2", "claude-mythos-5-2", "claude-opus-5-5"} {
		t.Run(modelName, func(t *testing.T) {
			calls := 0
			var bodies []map[string]any
			var betas []string
			server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
				calls++
				var body map[string]any
				if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
					t.Fatal(err)
				}
				bodies = append(bodies, body)
				betas = append(betas, request.Header.Get("anthropic-beta"))
				if calls == 1 {
					response.WriteHeader(http.StatusBadRequest)
					_, _ = response.Write([]byte(`{"error":{"message":"The block is bound to a different conversation"}}`))
					return
				}
				_, _ = fmt.Fprintf(response, `{"id":"response","model":%q,"content":[{"type":"text","text":"done"}],"input_transformations":[{"type":"thinking_dropped","reason":"prefix_binding_mismatch"}],"usage":{}}`, modelName)
			}))
			defer server.Close()
			model := anthropic.NewModel(modelName, anthropic.WithBaseURL(server.URL),
				anthropic.WithHTTPClient(server.Client()))
			response, err := model.Request(t.Context(), []ai.ModelMessage{ai.ModelResponse{ProviderName: "anthropic", Parts: []ai.ResponsePart{
				ai.ThinkingPart{Content: "old", Signature: "signature", ProviderName: "anthropic"},
			}}}, ai.ModelRequestParams{})
			if err != nil {
				t.Fatal(err)
			}
			if calls != 2 || bodies[0]["thinking"] != nil ||
				bodies[1]["thinking"].(map[string]any)["block_binding"].(map[string]any)["prefix_mismatch_behavior"] != "drop_block" ||
				!strings.Contains(betas[1], "thinking-binding-controls-2026-08-01") {
				t.Fatalf("unexpected recovery requests: bodies=%#v betas=%#v", bodies, betas)
			}
			_, err = model.Request(t.Context(), []ai.ModelMessage{*response, ai.ModelRequest{Parts: []ai.RequestPart{
				ai.UserPromptPart{Content: "continue"},
			}}}, ai.ModelRequestParams{})
			if err != nil {
				t.Fatal(err)
			}
			if calls != 3 || bodies[2]["thinking"].(map[string]any)["block_binding"] == nil {
				t.Fatalf("recovery was not preserved: %#v", bodies[2])
			}
		})
	}
}

func TestAnthropicStaleThinkingRecoveryEdges(t *testing.T) {
	t.Run("serialized history and raw thinking", func(t *testing.T) {
		var body map[string]any
		var beta string
		model := newNamedServer(t, "claude-fable-5-1", func(response http.ResponseWriter, request *http.Request) {
			beta = request.Header.Get("anthropic-beta")
			_ = json.NewDecoder(request.Body).Decode(&body)
			_, _ = response.Write([]byte(`{"content":[{"type":"text","text":"done"}]}`))
		})
		history := []ai.ModelMessage{
			ai.ModelResponse{Parts: []ai.ResponsePart{ai.CompactionPart{Content: "old"}}, ProviderDetails: map[string]any{
				"input_transformations": []any{map[string]any{"type": "thinking_dropped", "reason": "prefix_binding_mismatch"}},
			}},
			ai.ModelResponse{ProviderDetails: map[string]any{
				"input_transformations": []any{map[string]any{"type": "thinking_dropped", "reason": "prefix_binding_mismatch"}},
			}},
		}
		_, err := model.Request(t.Context(), history, ai.ModelRequestParams{Settings: ai.ModelSettings{ExtraBody: map[string]any{
			"thinking": map[string]any{"type": "adaptive"},
		}}})
		if err != nil {
			t.Fatal(err)
		}
		thinking := body["thinking"].(map[string]any)
		if thinking["type"] != "adaptive" || thinking["block_binding"] == nil ||
			!strings.Contains(beta, "thinking-binding-controls-2026-08-01") {
			t.Fatalf("unexpected persisted raw thinking: body=%#v beta=%q", body, beta)
		}
	})

	t.Run("raw thinking retry", func(t *testing.T) {
		calls := 0
		var second map[string]any
		model := newNamedServer(t, "claude-fable-5-1", func(response http.ResponseWriter, request *http.Request) {
			calls++
			var body map[string]any
			_ = json.NewDecoder(request.Body).Decode(&body)
			if calls == 1 {
				response.WriteHeader(http.StatusBadRequest)
				_, _ = response.Write([]byte(`{"error":{"message":"The block is bound to a different conversation"}}`))
				return
			}
			second = body
			_, _ = response.Write([]byte(`{"content":[{"type":"text","text":"done"}]}`))
		})
		_, err := model.Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{ExtraBody: map[string]any{
			"thinking": map[string]any{"type": "adaptive"},
		}}})
		if err != nil {
			t.Fatal(err)
		}
		if calls != 2 || second["thinking"].(map[string]any)["block_binding"] == nil {
			t.Fatalf("raw thinking was not recovered: %#v", second)
		}
	})

	t.Run("compaction resets recovery", func(t *testing.T) {
		var body map[string]any
		model := newNamedServer(t, "claude-fable-5-1", func(response http.ResponseWriter, request *http.Request) {
			_ = json.NewDecoder(request.Body).Decode(&body)
			_, _ = response.Write([]byte(`{"content":[{"type":"text","text":"done"}]}`))
		})
		history := []ai.ModelMessage{ai.ModelResponse{
			ProviderDetails: map[string]any{"input_transformations": []map[string]any{{
				"type": "thinking_dropped", "reason": "prefix_binding_mismatch",
			}}},
			Parts: []ai.ResponsePart{ai.CompactionPart{Content: "summary", ProviderName: "anthropic",
				ProviderDetails: map[string]any{"encrypted_content": "opaque"}}},
		}}
		if _, err := model.Request(t.Context(), history, ai.ModelRequestParams{}); err != nil {
			t.Fatal(err)
		}
		if body["thinking"] != nil {
			t.Fatalf("compaction boundary retained stale recovery: %#v", body)
		}
	})

	for name, modelName := range map[string]string{
		"wrong model": "claude-sonnet-5", "explicit Fable binding": "claude-fable-5-1",
		"explicit Opus binding": "claude-opus-5-5",
	} {
		t.Run(name, func(t *testing.T) {
			calls := 0
			model := newNamedServer(t, modelName, func(response http.ResponseWriter, _ *http.Request) {
				calls++
				response.WriteHeader(http.StatusBadRequest)
				_, _ = response.Write([]byte(`{"error":{"message":"The block is bound to a different conversation"}}`))
			})
			settings := ai.ModelSettings{}
			if name != "wrong model" {
				settings.ExtraBody = map[string]any{"thinking": map[string]any{
					"block_binding": map[string]any{"prefix_mismatch_behavior": "error"},
				}}
			}
			if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{Settings: settings}); err == nil || calls != 1 {
				t.Fatalf("unexpected stale-thinking result: calls=%d err=%v", calls, err)
			}
		})
	}

	t.Run("tool-result-only turn", func(t *testing.T) {
		var body map[string]any
		model := newServer(t, func(response http.ResponseWriter, request *http.Request) {
			_ = json.NewDecoder(request.Body).Decode(&body)
			_, _ = response.Write([]byte(`{"content":[{"type":"text","text":"done"}]}`))
		})
		history := []ai.ModelMessage{
			ai.ModelResponse{ProviderName: "anthropic", Parts: []ai.ResponsePart{
				ai.ToolCallPart{ToolName: "tool", ToolCallID: "call", Args: json.RawMessage(`{}`)},
			}},
			ai.ModelRequest{Parts: []ai.RequestPart{
				ai.ToolReturnPart{ToolName: "tool", ToolCallID: "call", Content: "done"},
			}},
		}
		_, err := model.Request(t.Context(), history, ai.ModelRequestParams{NativeTools: []ai.NativeTool{
			ai.CodeExecutionTool{Files: []ai.UploadedFile{{FileID: "file-1", ProviderName: "anthropic"}}},
		}})
		if err != nil {
			t.Fatal(err)
		}
		messages := body["messages"].([]any)
		content := messages[len(messages)-1].(map[string]any)["content"].([]any)
		for _, item := range content {
			if item.(map[string]any)["type"] == "container_upload" {
				t.Fatalf("upload was attached to a tool-result-only turn: %#v", content)
			}
		}
	})

	t.Run("server error without upload", func(t *testing.T) {
		calls := 0
		model := newServer(t, func(response http.ResponseWriter, _ *http.Request) {
			calls++
			response.WriteHeader(http.StatusInternalServerError)
		})
		history := []ai.ModelMessage{ai.ModelResponse{ProviderName: "anthropic", ProviderDetails: map[string]any{
			"container_id": "container",
		}}}
		if _, err := model.Request(t.Context(), history, ai.ModelRequestParams{
			NativeTools: []ai.NativeTool{ai.CodeExecutionTool{}},
		}); err == nil || calls != 1 {
			t.Fatalf("unexpected container retry: calls=%d err=%v", calls, err)
		}
	})
}

func TestAnthropicCountTokensStaleThinkingRecovery(t *testing.T) {
	calls := 0
	server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
		calls++
		if calls == 1 {
			response.WriteHeader(http.StatusBadRequest)
			_, _ = response.Write([]byte(`{"error":{"message":"The block is bound to a different conversation"}}`))
			return
		}
		if !strings.Contains(request.Header.Get("anthropic-beta"), "thinking-binding-controls-2026-08-01") {
			t.Error("thinking binding beta missing from token-count retry")
		}
		_, _ = response.Write([]byte(`{"input_tokens":7}`))
	}))
	defer server.Close()
	model := anthropic.NewModel("claude-fable-5-1", anthropic.WithBaseURL(server.URL),
		anthropic.WithHTTPClient(server.Client()))
	usage, err := model.CountTokens(t.Context(), []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
		ai.UserPromptPart{Content: "hello"},
	}}}, ai.ModelRequestParams{})
	if err != nil || usage.InputTokens != 7 || calls != 2 {
		t.Fatalf("unexpected count recovery: usage=%+v calls=%d err=%v", usage, calls, err)
	}
}

func TestAnthropicRecoveryTransportErrors(t *testing.T) {
	for name, setup := range map[string]struct {
		model   string
		status  int
		body    string
		history []ai.ModelMessage
		params  ai.ModelRequestParams
	}{
		"container": {
			model: "claude-sonnet-4-6", status: http.StatusInternalServerError, body: "error",
			history: []ai.ModelMessage{
				ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "use file"}}},
				ai.ModelResponse{ProviderName: "anthropic", ProviderDetails: map[string]any{
					"container_id": "expired",
				}},
			},
			params: ai.ModelRequestParams{NativeTools: []ai.NativeTool{ai.CodeExecutionTool{Files: []ai.UploadedFile{{
				FileID: "file", ProviderName: "anthropic",
			}}}}},
		},
		"thinking": {
			model: "claude-fable-5-1", status: http.StatusBadRequest,
			body: `{"error":{"message":"The block is bound to a different conversation"}}`,
		},
	} {
		t.Run(name, func(t *testing.T) {
			calls := 0
			client := &http.Client{Transport: anthropicRoundTripFunc(func(*http.Request) (*http.Response, error) {
				calls++
				if calls == 1 {
					return &http.Response{StatusCode: setup.status, Body: io.NopCloser(strings.NewReader(setup.body))}, nil
				}
				return nil, errors.New("offline")
			})}
			model := anthropic.NewModel(setup.model, anthropic.WithBaseURL("https://anthropic.example"),
				anthropic.WithHTTPClient(client))
			if _, err := model.Request(t.Context(), setup.history, setup.params); err == nil || calls != 2 {
				t.Fatalf("unexpected retry result: calls=%d err=%v", calls, err)
			}
		})
	}
	t.Run("token count", func(t *testing.T) {
		calls := 0
		client := &http.Client{Transport: anthropicRoundTripFunc(func(*http.Request) (*http.Response, error) {
			calls++
			if calls == 1 {
				return &http.Response{StatusCode: http.StatusBadRequest, Body: io.NopCloser(strings.NewReader(
					`{"error":{"message":"The block is bound to a different conversation"}}`,
				))}, nil
			}
			return nil, errors.New("offline")
		})}
		model := anthropic.NewModel("claude-fable-5-1", anthropic.WithBaseURL("https://anthropic.example"),
			anthropic.WithHTTPClient(client))
		_, err := model.CountTokens(t.Context(), []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
			ai.UserPromptPart{Content: "hello"},
		}}}, ai.ModelRequestParams{})
		if err == nil || calls != 2 {
			t.Fatalf("unexpected retry result: calls=%d err=%v", calls, err)
		}
	})
}

func TestAnthropicStreamStaleThinkingRecovery(t *testing.T) {
	calls := 0
	server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, _ *http.Request) {
		calls++
		if calls == 1 {
			response.WriteHeader(http.StatusBadRequest)
			_, _ = response.Write([]byte(`{"error":{"message":"The block is bound to a different conversation"}}`))
			return
		}
		response.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(response, "data: {\"type\":\"message_start\",\"message\":{\"id\":\"id\",\"model\":\"claude-fable-5-1\",\"input_transformations\":[{\"type\":\"thinking_dropped\",\"reason\":\"prefix_binding_mismatch\"}]}}\n\n"+
			"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"input_transformations\":[{\"type\":\"thinking_dropped\",\"reason\":\"prefix_binding_mismatch\"}]}\n\n"+
			"data: {\"type\":\"message_stop\"}\n\n")
	}))
	defer server.Close()
	model := anthropic.NewModel("claude-fable-5-1", anthropic.WithBaseURL(server.URL),
		anthropic.WithHTTPClient(server.Client()))
	stream, err := model.StreamRequest(t.Context(), nil, ai.ModelRequestParams{})
	if err != nil {
		t.Fatal(err)
	}
	var finish ai.FinishEvent
	for event, streamErr := range stream {
		if streamErr != nil {
			t.Fatal(streamErr)
		}
		if value, ok := event.(ai.FinishEvent); ok {
			finish = value
		}
	}
	if calls != 2 || len(finish.ProviderDetails["input_transformations"].([]map[string]any)) != 1 {
		t.Fatalf("unexpected stream recovery: calls=%d finish=%+v", calls, finish)
	}
}

func mustAnthropicSettings(t *testing.T, settings anthropic.Settings) ai.ModelSettings {
	t.Helper()
	built, err := settings.Build()
	if err != nil {
		t.Fatal(err)
	}
	return built
}

func TestAnthropicLegacyCodeExecutionRequest(t *testing.T) {
	var body map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		_, _ = response.Write([]byte(`{"content":[{"type":"text","text":"done"}]}`))
	}))
	t.Cleanup(server.Close)
	model := anthropic.NewModel(
		"claude-haiku-4-5-20251001", anthropic.WithAPIKey("test"), anthropic.WithBaseURL(server.URL),
		anthropic.WithHTTPClient(server.Client()),
	)
	history := []ai.ModelMessage{
		ai.ModelResponse{ProviderName: "anthropic", Parts: []ai.ResponsePart{ai.NativeToolCallPart{
			ToolName: "code_execution", ToolCallID: "code", ToolKind: ai.ToolPartKindCodeExecution,
			ProviderName: "anthropic",
		}}},
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "continue"}}},
	}
	tool := &ai.CodeExecutionTool{Files: []ai.UploadedFile{{FileID: "file-1", ProviderName: "anthropic"}}}
	if _, err := model.Request(t.Context(), history, ai.ModelRequestParams{NativeTools: []ai.NativeTool{tool}}); err != nil {
		t.Fatal(err)
	}
	if got := body["tools"].([]any)[0].(map[string]any)["type"]; got != "code_execution_20250825" {
		t.Fatalf("unexpected legacy code tool version: %v", got)
	}
	messages := body["messages"].([]any)
	call := messages[0].(map[string]any)["content"].([]any)[0].(map[string]any)
	upload := messages[1].(map[string]any)["content"].([]any)[1].(map[string]any)
	if input := call["input"].(map[string]any); len(input) != 0 || upload["file_id"] != "file-1" {
		t.Fatalf("unexpected legacy code replay or upload: call=%#v upload=%#v", call, upload)
	}
}

func TestAnthropicCodeExecutionResponseAndReplay(t *testing.T) {
	var body map[string]any
	model := newServer(t, func(response http.ResponseWriter, request *http.Request) {
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		_, _ = response.Write([]byte(`{"id":"response","container":{"id":"container-1"},"content":[
			{"type":"server_tool_use","id":"bash-1","name":"bash_code_execution","input":{"command":"python x.py"},"caller":{"type":"code_execution_20260120","tool_id":"parent"}},
			{"type":"bash_code_execution_tool_result","tool_use_id":"bash-1","content":{"type":"bash_code_execution_result","stdout":"ok"}},
			{"type":"server_tool_use","id":"python-1","name":"code_execution","input":null,"caller":{"type":"code_execution_20250825","tool_id":"parent"}},
			{"type":"code_execution_tool_result","tool_use_id":"python-1","content":{"type":"code_execution_result","stdout":"1"}},
			{"type":"server_tool_use","id":"edit-1","name":"text_editor_code_execution","input":{"command":"view","path":"/tmp/x"}},
			{"type":"text_editor_code_execution_tool_result","tool_use_id":"edit-1","content":{"type":"text_editor_code_execution_result","content":"file"}}
		]}`))
	})
	response, err := model.Request(t.Context(), nil, ai.ModelRequestParams{
		NativeTools: []ai.NativeTool{ai.CodeExecutionTool{}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if response.ProviderDetails["container_id"] != "container-1" || len(response.Parts) != 6 {
		t.Fatalf("unexpected code execution response: %+v", response)
	}
	bashCall := response.Parts[0].(ai.NativeToolCallPart)
	bashReturn := response.Parts[1].(ai.NativeToolReturnPart)
	pythonCall := response.Parts[2].(ai.NativeToolCallPart)
	editReturn := response.Parts[5].(ai.NativeToolReturnPart)
	if bashCall.ToolKind != ai.ToolPartKindCodeExecution || bashCall.ToolName != "code_execution" ||
		bashCall.ProviderDetails["anthropic_tool_name"] != "bash_code_execution" ||
		bashCall.ProviderDetails["anthropic_caller"] == nil ||
		bashReturn.ProviderDetails["anthropic_tool_name"] != "bash_code_execution" ||
		string(pythonCall.Args) != `{}` || pythonCall.ProviderDetails["anthropic_tool_name"] != nil ||
		pythonCall.ProviderDetails["anthropic_caller"] == nil || editReturn.ProviderDetails["anthropic_tool_name"] !=
		"text_editor_code_execution" {
		t.Fatalf("unexpected normalized code execution parts: %#v", response.Parts)
	}
	if _, err := model.Request(t.Context(), []ai.ModelMessage{*response}, ai.ModelRequestParams{
		NativeTools: []ai.NativeTool{ai.CodeExecutionTool{}},
	}); err != nil {
		t.Fatal(err)
	}
	if body["container"] != "container-1" {
		t.Fatalf("container was not reused: %#v", body["container"])
	}
	content := body["messages"].([]any)[0].(map[string]any)["content"].([]any)
	wantTypes := []string{
		"server_tool_use", "bash_code_execution_tool_result", "server_tool_use",
		"code_execution_tool_result", "server_tool_use", "text_editor_code_execution_tool_result",
	}
	for index, want := range wantTypes {
		if content[index].(map[string]any)["type"] != want {
			t.Fatalf("unexpected replay block %d: %#v", index, content[index])
		}
	}
	if content[0].(map[string]any)["name"] != "bash_code_execution" ||
		content[2].(map[string]any)["name"] != "code_execution" ||
		content[4].(map[string]any)["name"] != "text_editor_code_execution" {
		t.Fatalf("unexpected replay tool names: %#v", content)
	}
}

func TestAnthropicWebFetchResponseAndReplay(t *testing.T) {
	var body map[string]any
	model := newServer(t, func(response http.ResponseWriter, request *http.Request) {
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		_, _ = response.Write([]byte(`{"content":[
			{"type":"server_tool_use","id":"fetch-1","name":"web_fetch","input":{"url":"https://go.dev"}},
			{"type":"web_fetch_tool_result","tool_use_id":"fetch-1","content":{"type":"web_fetch_result","url":"https://go.dev","content":"Go"}},
			{"type":"text","text":"done"}
		]}`))
	})
	response, err := model.Request(t.Context(), nil, ai.ModelRequestParams{
		NativeTools: []ai.NativeTool{ai.WebFetchTool{}},
	})
	if err != nil {
		t.Fatal(err)
	}
	call := response.Parts[0].(ai.NativeToolCallPart)
	returned := response.Parts[1].(ai.NativeToolReturnPart)
	if call.ToolName != "web_fetch" || call.ToolKind != ai.ToolPartKindWebFetch ||
		string(call.Args) != `{"url":"https://go.dev"}` || returned.ToolKind != ai.ToolPartKindWebFetch ||
		returned.Content.(map[string]any)["content"] != "Go" {
		t.Fatalf("unexpected web fetch parts: call=%+v return=%+v", call, returned)
	}
	if _, err := model.Request(t.Context(), []ai.ModelMessage{*response}, ai.ModelRequestParams{}); err != nil {
		t.Fatal(err)
	}
	content := body["messages"].([]any)[0].(map[string]any)["content"].([]any)
	if content[0].(map[string]any)["name"] != "web_fetch" ||
		content[1].(map[string]any)["type"] != "web_fetch_tool_result" {
		t.Fatalf("unexpected web fetch replay: %#v", content)
	}
}

func TestAnthropicWebSearchEmptyPayloads(t *testing.T) {
	model := newServer(t, func(response http.ResponseWriter, _ *http.Request) {
		_, _ = response.Write([]byte(`{"content":[
			{"type":"server_tool_use","id":"web","name":"web_search","input":null,"caller":{"type":"direct"}},
			{"type":"web_search_tool_result","tool_use_id":"web","caller":{"type":"direct"}}
		]}`))
	})
	response, err := model.Request(t.Context(), nil, ai.ModelRequestParams{})
	if err != nil {
		t.Fatal(err)
	}
	call := response.Parts[0].(ai.NativeToolCallPart)
	returned := response.Parts[1].(ai.NativeToolReturnPart)
	if string(call.Args) != `{}` || call.ProviderDetails != nil || returned.Content != nil ||
		returned.ProviderDetails != nil {
		t.Fatalf("unexpected empty web-search parts: call=%+v return=%+v", call, returned)
	}
}

func TestAnthropicServerManagedToolSearch(t *testing.T) {
	request := 0
	var bodies []map[string]any
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		request++
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		bodies = append(bodies, body)
		if request == 1 {
			_, _ = w.Write([]byte(`{
				"id":"message-search","model":"claude-sonnet-4-6","stop_reason":"tool_use","content":[
					{"type":"server_tool_use","id":"search-1","name":"tool_search_tool_bm25","input":{"query":"weather","limit":3},"caller":{"type":"code_execution_20250825"}},
					{"type":"tool_search_tool_result","tool_use_id":"search-1","content":{"type":"tool_search_tool_search_result","tool_references":[{"type":"tool_reference","tool_name":"weather"}]}},
					{"type":"tool_use","id":"weather-1","name":"weather","input":{"city":"Paris"}}
				],"usage":{}
			}`))
			return
		}
		_, _ = w.Write([]byte(`{
			"id":"message-final","model":"claude-sonnet-4-6","stop_reason":"end_turn",
			"content":[{"type":"text","text":"sunny"}],"usage":{}
		}`))
	})
	weather := ai.NewTool[struct{}, struct {
		City string `json:"city"`
	}, string]("weather", func(_ context.Context, _ *ai.RunContext[struct{}], args struct {
		City string `json:"city"`
	}) (string, error) {
		return args.City + ": sunny", nil
	}, ai.WithDeferredLoading())
	agent := ai.NewAgent[struct{}, string](model)
	agent.AddToolset(ai.WithToolSearch(ai.NewFunctionToolset(weather), ai.ToolSearchConfig[struct{}]{}))
	result, err := agent.Run(t.Context(), "weather", struct{}{})
	if err != nil {
		t.Fatal(err)
	}
	if result.Output != "sunny" || request != 2 {
		t.Fatalf("unexpected native Anthropic run: output=%q requests=%d", result.Output, request)
	}
	messages := result.Messages()
	response := messages[1].(ai.ModelResponse)
	call := response.Parts[0].(ai.NativeToolCallPart)
	returned := response.Parts[1].(ai.NativeToolReturnPart)
	if call.ToolCallID != "search-1" || string(call.Args) != `{"queries":["weather"]}` ||
		call.ProviderDetails["strategy"] != "bm25" || call.ProviderDetails["anthropic_caller"] == nil ||
		call.ProviderDetails["extra_input"].(map[string]any)["limit"] != float64(3) ||
		returned.ToolCallID != "search-1" ||
		returned.Content.(ai.ToolSearchResult).DiscoveredTools[0].Name != "weather" {
		t.Fatalf("unexpected normalized Anthropic search: %+v", response.Parts)
	}
	tools := bodies[0]["tools"].([]any)
	if len(tools) != 2 || tools[0].(map[string]any)["name"] != "weather" ||
		tools[0].(map[string]any)["defer_loading"] != true ||
		tools[1].(map[string]any)["name"] != "tool_search_tool_bm25" ||
		tools[1].(map[string]any)["type"] != "tool_search_tool_bm25_20251119" ||
		tools[1].(map[string]any)["input_schema"] != nil {
		t.Fatalf("unexpected Anthropic native tools: %+v", tools)
	}
	wireHistory := bodies[1]["messages"].([]any)
	assistant := wireHistory[1].(map[string]any)["content"].([]any)
	searchCall := assistant[0].(map[string]any)
	searchResult := assistant[1].(map[string]any)
	if searchCall["name"] != "tool_search_tool_bm25" ||
		searchCall["input"].(map[string]any)["query"] != "weather" ||
		searchCall["input"].(map[string]any)["limit"] != float64(3) || searchCall["caller"] == nil ||
		searchResult["type"] != "tool_search_tool_result" ||
		searchResult["content"].(map[string]any)["type"] != "tool_search_tool_search_result" {
		t.Fatalf("unexpected Anthropic native replay: %+v", assistant)
	}
}

func TestAnthropicAdvisorTool(t *testing.T) {
	var bodies []map[string]any
	var betas []string
	model := newNamedServer(t, "claude-opus-4-8", func(response http.ResponseWriter, request *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		bodies = append(bodies, body)
		betas = append(betas, request.Header.Get("anthropic-beta"))
		_, _ = response.Write([]byte(`{
			"id":"message","model":"claude-opus-4-8","stop_reason":"end_turn","content":[
				{"type":"server_tool_use","id":"advisor-1","name":"advisor","input":{},"caller":{"type":"code_execution_20260120"}},
				{"type":"advisor_tool_result","tool_use_id":"advisor-1","content":{"type":"advisor_result","text":"Use four.","stop_reason":"max_tokens"}},
				{"type":"advisor_tool_result","tool_use_id":"advisor-2","content":{"type":"advisor_redacted_result","encrypted_content":"secret","stop_reason":"end_turn"}},
				{"type":"advisor_tool_result","tool_use_id":"advisor-3","content":{"type":"advisor_tool_result_error","error_code":"max_uses_exceeded"}}
			],"usage":{"input_tokens":100,"output_tokens":50,"cache_creation_input_tokens":3,
				"cache_creation":{"ephemeral_1h_input_tokens":2},"iterations":[
				{"type":"message","input_tokens":100,"output_tokens":50},
				{"type":"advisor_message","input_tokens":500,"output_tokens":200,"cache_creation_input_tokens":10},
				{"type":"compaction","input_tokens":20,"output_tokens":5,"cache_creation_input_tokens":7,
					"cache_creation":{"ephemeral_1h_input_tokens":5}}
			]}
		}`))
	})
	maxUses := 2
	maxTokens := 2048
	advisor := &ai.AdvisorTool{
		Model: "claude-opus-4-8", MaxUses: &maxUses, MaxTokens: &maxTokens, Caching: ai.AdvisorCaching1Hour,
	}
	response, err := model.Request(t.Context(), nil, ai.ModelRequestParams{NativeTools: []ai.NativeTool{advisor}})
	if err != nil {
		t.Fatal(err)
	}
	tool := bodies[0]["tools"].([]any)[0].(map[string]any)
	if tool["type"] != "advisor_20260301" || tool["name"] != "advisor" ||
		tool["model"] != "claude-opus-4-8" || tool["max_uses"] != float64(2) ||
		tool["max_tokens"] != float64(2048) || tool["caching"].(map[string]any)["type"] != "ephemeral" ||
		tool["caching"].(map[string]any)["ttl"] != "1h" ||
		!strings.Contains(betas[0], "advisor-tool-2026-03-01") {
		t.Fatalf("unexpected advisor request: tool=%#v beta=%q", tool, betas[0])
	}
	call := response.Parts[0].(ai.NativeToolCallPart)
	result := response.Parts[1].(ai.NativeToolReturnPart)
	redacted := response.Parts[2].(ai.NativeToolReturnPart)
	failed := response.Parts[3].(ai.NativeToolReturnPart)
	if call.ToolName != "advisor" || call.ToolKind != ai.ToolPartKindAdvisor || len(call.Args) != 0 ||
		call.ProviderDetails["anthropic_caller"] == nil ||
		result.Content.(map[string]any)["text"] != "Use four." ||
		redacted.Content.(map[string]any)["encrypted_content"] != "secret" ||
		failed.Content.(map[string]any)["error_code"] != "max_uses_exceeded" {
		t.Fatalf("unexpected advisor parts: %#v", response.Parts)
	}
	usage := response.Usage
	if usage.InputTokens != 130 || usage.CacheWriteTokens != 10 || usage.CacheWrite1HTokens != 7 ||
		usage.OutputTokens != 55 || usage.Details["ephemeral_1h_input_tokens"] != 2 ||
		usage.Details["compaction_ephemeral_1h_input_tokens"] != 5 || usage.Details["message_iterations"] != 1 ||
		usage.Details["advisor_iterations"] != 1 || usage.Details["advisor_input_tokens"] != 500 ||
		usage.Details["advisor_output_tokens"] != 200 || usage.Details["advisor_cache_creation_input_tokens"] != 10 ||
		usage.Details["compaction_iterations"] != 1 || usage.Details["compaction_input_tokens"] != 20 {
		t.Fatalf("unexpected advisor usage: %+v", usage)
	}
	response.Parts = append(response.Parts, ai.NativeToolReturnPart{
		ToolName: "advisor", ToolCallID: "invalid", ToolKind: ai.ToolPartKindAdvisor,
		Content: "invalid", ProviderName: "anthropic",
	})
	if _, err := model.Request(t.Context(), []ai.ModelMessage{*response}, ai.ModelRequestParams{
		NativeTools: []ai.NativeTool{ai.AdvisorTool{Model: "claude-opus-4-8"}},
	}); err != nil {
		t.Fatal(err)
	}
	replayed := bodies[1]["messages"].([]any)[0].(map[string]any)["content"].([]any)
	if replayed[0].(map[string]any)["name"] != "advisor" ||
		replayed[0].(map[string]any)["caller"].(map[string]any)["type"] != "code_execution_20260120" ||
		replayed[1].(map[string]any)["type"] != "advisor_tool_result" ||
		replayed[1].(map[string]any)["content"].(map[string]any)["text"] != "Use four." {
		t.Fatalf("unexpected advisor replay: %#v", replayed)
	}
	if _, err := model.Request(t.Context(), []ai.ModelMessage{*response}, ai.ModelRequestParams{}); err != nil {
		t.Fatal(err)
	}
	inactiveBlocks, _ := bodies[2]["messages"].([]any)[0].(map[string]any)["content"].([]any)
	for _, block := range inactiveBlocks {
		block := block.(map[string]any)
		if block["name"] == "advisor" || block["type"] == "advisor_tool_result" {
			t.Fatalf("inactive advisor history was replayed: %#v", block)
		}
	}

	thinking := func(content string) ai.ThinkingPart {
		return ai.ThinkingPart{Content: content, Signature: "sig-" + content, ProviderName: "anthropic"}
	}
	advisorCall := ai.NativeToolCallPart{
		ToolName: "advisor", ToolCallID: "a", ToolKind: ai.ToolPartKindAdvisor, ProviderName: "anthropic",
	}
	advisorResult := ai.NativeToolReturnPart{
		ToolName: "advisor", ToolCallID: "a", ToolKind: ai.ToolPartKindAdvisor, ProviderName: "anthropic",
		Content: map[string]any{"type": "advisor_result", "text": "Use four."},
	}
	joined := ai.ModelResponse{Parts: []ai.ResponsePart{
		thinking("one"), thinking("two"), advisorCall, advisorResult, thinking("three"), thinking("four"),
		ai.TextPart{Content: "done"}, advisorCall, thinking("five"),
	}}
	if _, err := model.Request(t.Context(), []ai.ModelMessage{joined}, ai.ModelRequestParams{}); err != nil {
		t.Fatal(err)
	}
	var sent []string
	for _, block := range bodies[3]["messages"].([]any)[0].(map[string]any)["content"].([]any) {
		block := block.(map[string]any)
		sent = append(sent, fmt.Sprint(block["type"], ":", block["thinking"], block["text"]))
	}
	if want := []string{"thinking:one<nil>", "thinking:two<nil>", "text:<nil>done", "thinking:five<nil>"}; !slices.Equal(sent, want) {
		t.Fatalf("replayed blocks = %q, want %q", sent, want)
	}
}

func TestAnthropicAdvisorToolSupportAndCounting(t *testing.T) {
	model := newServer(t, func(http.ResponseWriter, *http.Request) {
		t.Fatal("unsupported advisor reached transport")
	})
	for _, advisor := range []ai.NativeTool{
		ai.AdvisorTool{Model: "claude-opus-4-8"},
		&ai.AdvisorTool{Model: "claude-opus-4-8"},
	} {
		_, err := model.Request(t.Context(), nil, ai.ModelRequestParams{NativeTools: []ai.NativeTool{advisor}})
		if err == nil || !strings.Contains(err.Error(), "does not support the advisor tool") {
			t.Fatalf("unexpected advisor support error: %v", err)
		}
	}

	var body map[string]any
	var beta string
	model = newServer(t, func(response http.ResponseWriter, request *http.Request) {
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		beta = request.Header.Get("anthropic-beta")
		_, _ = response.Write([]byte(`{"model":"claude","content":[],"usage":{}}`))
	})
	if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{NativeTools: []ai.NativeTool{
		&ai.AdvisorTool{Model: "claude-opus-4-8", Optional: true},
	}}); err != nil {
		t.Fatal(err)
	}
	if body["tools"] != nil || strings.Contains(beta, "advisor-tool-2026-03-01") {
		t.Fatalf("optional advisor was not omitted: body=%#v beta=%q", body, beta)
	}

	var countBody map[string]any
	model = newNamedServer(t, "claude-opus-4-8", func(response http.ResponseWriter, request *http.Request) {
		if err := json.NewDecoder(request.Body).Decode(&countBody); err != nil {
			t.Error(err)
		}
		beta = request.Header.Get("anthropic-beta")
		_, _ = response.Write([]byte(`{"input_tokens":7}`))
	})
	history := []ai.ModelMessage{ai.ModelResponse{ProviderName: "anthropic", Parts: []ai.ResponsePart{
		ai.NativeToolCallPart{ToolName: "advisor", ToolCallID: "advisor", ToolKind: ai.ToolPartKindAdvisor, ProviderName: "anthropic"},
		ai.NativeToolReturnPart{
			ToolName: "advisor", ToolCallID: "advisor", ToolKind: ai.ToolPartKindAdvisor,
			Content: map[string]any{"type": "advisor_result", "text": "four"}, ProviderName: "anthropic",
		},
	}}}
	if _, err := model.CountTokens(t.Context(), history, ai.ModelRequestParams{NativeTools: []ai.NativeTool{
		ai.AdvisorTool{Model: "claude-opus-4-8"},
	}}); err != nil {
		t.Fatal(err)
	}
	if countBody["tools"] != nil || strings.Contains(beta, "advisor-tool-2026-03-01") {
		t.Fatalf("advisor leaked into token count: body=%#v beta=%q", countBody, beta)
	}
	for _, block := range countBody["messages"].([]any)[0].(map[string]any)["content"].([]any) {
		block := block.(map[string]any)
		if block["name"] == "advisor" || block["type"] == "advisor_tool_result" {
			t.Fatalf("advisor history leaked into token count: %#v", block)
		}
	}
}

func TestAnthropicMCPServerTool(t *testing.T) {
	var bodies []map[string]any
	var betas []string
	model := newServer(t, func(response http.ResponseWriter, request *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		bodies = append(bodies, body)
		betas = append(betas, request.Header.Get("anthropic-beta"))
		_, _ = response.Write([]byte(`{
			"id":"message","model":"claude-sonnet-4-6","stop_reason":"end_turn","content":[
				{"type":"mcp_tool_use","id":"call","server_name":"docs","name":"search","input":{"query":"Go"}},
				{"type":"mcp_tool_result","tool_use_id":"call","content":[{"type":"text","text":"result"}],"is_error":false},
				{"type":"mcp_tool_result","tool_use_id":"orphan","content":"missing call","is_error":true}
			],"usage":{}
		}`))
	})
	params := ai.ModelRequestParams{NativeTools: []ai.NativeTool{
		&ai.MCPServerTool{
			ID: "docs", URL: "https://example.com/mcp", AuthorizationToken: "secret",
			Description: "ignored", AllowedTools: []string{}, Headers: map[string]string{"ignored": "value"},
		},
		ai.MCPServerTool{ID: "calendar", URL: "https://calendar.example.com/mcp", AllowedTools: []string{"events"}},
	}}
	response, err := model.Request(t.Context(), nil, params)
	if err != nil {
		t.Fatal(err)
	}
	servers := bodies[0]["mcp_servers"].([]any)
	first := servers[0].(map[string]any)
	firstConfig := first["tool_configuration"].(map[string]any)
	secondConfig := servers[1].(map[string]any)["tool_configuration"].(map[string]any)
	if len(servers) != 2 || first["type"] != "url" || first["name"] != "docs" ||
		first["url"] != "https://example.com/mcp" || first["authorization_token"] != "secret" ||
		first["description"] != nil || first["headers"] != nil || firstConfig["enabled"] != false ||
		len(firstConfig["allowed_tools"].([]any)) != 0 || secondConfig["enabled"] != true ||
		secondConfig["allowed_tools"].([]any)[0] != "events" ||
		!strings.Contains(betas[0], "mcp-client-2025-04-04") {
		t.Fatalf("unexpected Anthropic MCP request: servers=%#v beta=%q", servers, betas[0])
	}
	call := response.Parts[0].(ai.NativeToolCallPart)
	returned := response.Parts[1].(ai.NativeToolReturnPart)
	orphan := response.Parts[2].(ai.NativeToolReturnPart)
	content := returned.Content.(map[string]any)
	if call.ToolName != "mcp_server:docs" || call.ToolCallID != "call" ||
		call.ToolKind != ai.ToolPartKindMCPServer ||
		string(call.Args) != `{"action":"call_tool","tool_args":{"query":"Go"},"tool_name":"search"}` ||
		returned.ToolName != "mcp_server:docs" || content["is_error"] != false ||
		content["content"].([]any)[0].(map[string]any)["text"] != "result" ||
		orphan.ToolName != "mcp_server" || orphan.Content.(map[string]any)["is_error"] != true {
		t.Fatalf("unexpected Anthropic MCP parts: %#v", response.Parts)
	}
	if _, err := model.Request(t.Context(), []ai.ModelMessage{*response}, ai.ModelRequestParams{}); err != nil {
		t.Fatal(err)
	}
	replayed := bodies[1]["messages"].([]any)[0].(map[string]any)["content"].([]any)
	use := replayed[0].(map[string]any)
	result := replayed[1].(map[string]any)
	if use["type"] != "mcp_tool_use" || use["server_name"] != "docs" || use["name"] != "search" ||
		use["input"].(map[string]any)["query"] != "Go" || result["type"] != "mcp_tool_result" ||
		result["tool_use_id"] != "call" || result["content"].([]any)[0].(map[string]any)["text"] != "result" {
		t.Fatalf("unexpected Anthropic MCP replay: %#v", replayed)
	}
}

func TestAnthropicMCPServerCountTokensOmission(t *testing.T) {
	var body map[string]any
	var beta string
	model := newServer(t, func(response http.ResponseWriter, request *http.Request) {
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		beta = request.Header.Get("anthropic-beta")
		_, _ = response.Write([]byte(`{"input_tokens":12}`))
	})
	usage, err := model.CountTokens(t.Context(), []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
		ai.UserPromptPart{Content: "hello"},
	}}}, ai.ModelRequestParams{
		Tools: []ai.ToolDefinition{{Name: "memory", Schema: map[string]any{"type": "object"}}},
		NativeTools: []ai.NativeTool{
			ai.MCPServerTool{ID: "docs", URL: "https://example.com/mcp"}, ai.MemoryTool{},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	tools := body["tools"].([]any)
	if usage.InputTokens != 12 || body["mcp_servers"] != nil || len(tools) != 1 ||
		tools[0].(map[string]any)["type"] != "memory_20250818" ||
		strings.Contains(beta, "mcp-client-2025-04-04") ||
		!strings.Contains(beta, "context-management-2025-06-27") {
		t.Fatalf("token count native isolation failed: usage=%+v body=%#v beta=%q", usage, body, beta)
	}
}

func TestAnthropicMCPServerErrors(t *testing.T) {
	model := newServer(t, func(http.ResponseWriter, *http.Request) {
		t.Fatal("unsupported MCP connector reached transport")
	})
	_, err := model.Request(t.Context(), nil, ai.ModelRequestParams{NativeTools: []ai.NativeTool{
		ai.MCPServerTool{ID: "calendar", URL: "x-openai-connector:calendar"},
	}})
	if err == nil || !strings.Contains(err.Error(), "OpenAI MCP connector URLs are not supported") {
		t.Fatalf("unexpected connector error: %v", err)
	}
	var optionalBody map[string]any
	var optionalBeta string
	model = newServer(t, func(response http.ResponseWriter, request *http.Request) {
		if err := json.NewDecoder(request.Body).Decode(&optionalBody); err != nil {
			t.Error(err)
		}
		optionalBeta = request.Header.Get("anthropic-beta")
		_, _ = response.Write([]byte(`{"model":"claude","content":[{"type":"text","text":"ok"}],"usage":{}}`))
	})
	if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{NativeTools: []ai.NativeTool{
		ai.MCPServerTool{ID: "calendar", URL: "x-openai-connector:calendar", Optional: true},
	}}); err != nil {
		t.Fatal(err)
	}
	if optionalBody["mcp_servers"] != nil || strings.Contains(optionalBeta, "mcp-client-2025-04-04") {
		t.Fatalf("optional connector was not omitted: body=%#v beta=%q", optionalBody, optionalBeta)
	}

	tests := []struct {
		name string
		part ai.ResponsePart
		want string
	}{
		{name: "server name", part: ai.NativeToolCallPart{
			ToolName: "mcp_server", ToolCallID: "call", ToolKind: ai.ToolPartKindMCPServer,
			Args: json.RawMessage(`{"action":"call_tool","tool_name":"search","tool_args":{}}`), ProviderName: "anthropic",
		}, want: "invalid MCP server tool name"},
		{name: "arguments", part: ai.NativeToolCallPart{
			ToolName: "mcp_server:docs", ToolCallID: "call", ToolKind: ai.ToolPartKindMCPServer,
			Args: json.RawMessage(`{`), ProviderName: "anthropic",
		}, want: "parse MCP server arguments"},
		{name: "action", part: ai.NativeToolCallPart{
			ToolName: "mcp_server:docs", ToolCallID: "call", ToolKind: ai.ToolPartKindMCPServer,
			Args: json.RawMessage(`{"action":"list_tools"}`), ProviderName: "anthropic",
		}, want: "invalid MCP server action"},
		{name: "tool name", part: ai.NativeToolCallPart{
			ToolName: "mcp_server:docs", ToolCallID: "call", ToolKind: ai.ToolPartKindMCPServer,
			Args: json.RawMessage(`{"action":"call_tool"}`), ProviderName: "anthropic",
		}, want: "call tool name must not be empty"},
		{name: "result marshal", part: ai.NativeToolReturnPart{
			ToolName: "mcp_server:docs", ToolCallID: "call", ToolKind: ai.ToolPartKindMCPServer,
			Content: make(chan int), ProviderName: "anthropic",
		}, want: "marshal MCP server result"},
		{name: "result shape", part: ai.NativeToolReturnPart{
			ToolName: "mcp_server:docs", ToolCallID: "call", ToolKind: ai.ToolPartKindMCPServer,
			Content: "invalid", ProviderName: "anthropic",
		}, want: "parse MCP server result"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			model := newServer(t, func(http.ResponseWriter, *http.Request) {
				t.Fatal("invalid MCP history reached transport")
			})
			_, err := model.Request(t.Context(), []ai.ModelMessage{ai.ModelResponse{
				ProviderName: "anthropic", Parts: []ai.ResponsePart{test.part},
			}}, ai.ModelRequestParams{})
			if err == nil || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("unexpected MCP history error: %v", err)
			}
		})
	}

	model = newServer(t, func(response http.ResponseWriter, _ *http.Request) {
		_, _ = response.Write([]byte(`{"model":"claude","content":[{
			"type":"mcp_tool_use","id":"call","server_name":"docs","name":"search","input":
		}]}`))
	})
	_, err = model.Request(t.Context(), nil, ai.ModelRequestParams{})
	if err == nil || !strings.Contains(err.Error(), "parse response") {
		t.Fatalf("unexpected malformed MCP response error: %v", err)
	}

	var body map[string]any
	model = newServer(t, func(response http.ResponseWriter, request *http.Request) {
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		_, _ = response.Write([]byte(`{"model":"claude","content":[],"usage":{}}`))
	})
	_, err = model.Request(t.Context(), []ai.ModelMessage{ai.ModelResponse{
		ProviderName: "anthropic", Parts: []ai.ResponsePart{
			ai.NativeToolCallPart{
				ToolName: "mcp_server:docs", ToolCallID: "call", ToolKind: ai.ToolPartKindMCPServer,
				Args: json.RawMessage(`{"action":"call_tool","tool_name":"search"}`), ProviderName: "anthropic",
			},
			ai.NativeToolReturnPart{
				ToolName: "mcp_server:docs", ToolCallID: "call", ToolKind: ai.ToolPartKindMCPServer,
				Content: map[string]any{"is_error": false}, ProviderName: "anthropic",
			},
		},
	}}, ai.ModelRequestParams{})
	if err != nil {
		t.Fatal(err)
	}
	blocks := body["messages"].([]any)[0].(map[string]any)["content"].([]any)
	input := blocks[0].(map[string]any)["input"]
	resultContent, hasContent := blocks[1].(map[string]any)["content"]
	if len(input.(map[string]any)) != 0 || !hasContent || resultContent != nil {
		t.Fatalf("empty MCP values were not replayed: %#v", body)
	}
}

func TestAnthropicMemoryTool(t *testing.T) {
	requestCount := 0
	var bodies []map[string]any
	var betas []string
	model := newServer(t, func(response http.ResponseWriter, request *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		bodies = append(bodies, body)
		betas = append(betas, request.Header.Get("anthropic-beta"))
		requestCount++
		if requestCount == 1 {
			_, _ = response.Write([]byte(`{
				"id":"message-memory","model":"claude-sonnet-4-6","stop_reason":"tool_use",
				"content":[{"type":"tool_use","id":"memory-1","name":"memory","input":{"command":"view","path":"/memories"}}],
				"usage":{}
			}`))
			return
		}
		_, _ = response.Write([]byte(`{
			"id":"message-final","model":"claude-sonnet-4-6","stop_reason":"end_turn",
			"content":[{"type":"text","text":"Mexico City"}],"usage":{}
		}`))
	})
	type memoryCommand struct {
		Command string `json:"command"`
		Path    string `json:"path"`
	}
	called := false
	agent := ai.NewAgent[struct{}, string](model, ai.WithNativeTools(ai.MemoryTool{}))
	ai.AddSimpleTool(agent, "memory", func(_ context.Context, command memoryCommand) (string, error) {
		called = true
		if command.Command != "view" || command.Path != "/memories" {
			t.Fatalf("unexpected memory command: %+v", command)
		}
		return "The user lives in Mexico City.", nil
	})
	result, err := agent.Run(t.Context(), "Where do I live?", struct{}{})
	if err != nil {
		t.Fatal(err)
	}
	if !called || result.Output != "Mexico City" || requestCount != 2 {
		t.Fatalf("unexpected memory run: called=%v output=%q requests=%d", called, result.Output, requestCount)
	}
	for index, body := range bodies {
		tools := body["tools"].([]any)
		if len(tools) != 1 || tools[0].(map[string]any)["type"] != "memory_20250818" ||
			tools[0].(map[string]any)["name"] != "memory" || tools[0].(map[string]any)["input_schema"] != nil ||
			!strings.Contains(betas[index], "context-management-2025-06-27") {
			t.Fatalf("unexpected native memory definition: tools=%#v beta=%q", tools, betas[index])
		}
	}
	secondMessages := bodies[1]["messages"].([]any)
	toolResult := secondMessages[len(secondMessages)-1].(map[string]any)["content"].([]any)[0].(map[string]any)
	if toolResult["type"] != "tool_result" || toolResult["tool_use_id"] != "memory-1" {
		t.Fatalf("unexpected memory result: %#v", toolResult)
	}
}

func TestAnthropicNativeToolBetaHeaders(t *testing.T) {
	var beta string
	model := newServer(t, func(response http.ResponseWriter, request *http.Request) {
		beta = request.Header.Get("anthropic-beta")
		_, _ = response.Write([]byte(`{"model":"claude-sonnet-4-5","content":[{"type":"text","text":"ok"}],"usage":{}}`))
	})
	_, err := model.Request(t.Context(), nil, ai.ModelRequestParams{NativeTools: []ai.NativeTool{
		ai.WebFetchTool{},
		ai.CodeExecutionTool{Files: []ai.UploadedFile{{
			ProviderName: "anthropic", FileID: "file-1",
		}}},
	}})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(beta, "web-fetch-2025-09-10") ||
		!strings.Contains(beta, "files-api-2025-04-14") {
		t.Fatalf("missing native tool beta headers: %q", beta)
	}
}

func TestAnthropicMemoryToolRequiresFunction(t *testing.T) {
	model := newServer(t, func(http.ResponseWriter, *http.Request) {
		t.Fatal("memory request was sent without a function implementation")
	})
	for _, native := range []ai.NativeTool{ai.MemoryTool{}, &ai.MemoryTool{}} {
		_, err := model.Request(t.Context(), nil, ai.ModelRequestParams{NativeTools: []ai.NativeTool{native}})
		if err == nil || !strings.Contains(err.Error(), `requires a function tool named "memory"`) {
			t.Fatalf("unexpected memory validation error: %v", err)
		}
	}
}

func TestAnthropicNativeToolSearchStrategies(t *testing.T) {
	var body map[string]any
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{"model":"claude-sonnet-4-6","stop_reason":"end_turn","content":[],"usage":{}}`))
	})
	if !model.SupportsToolSearchStrategy(ai.ToolSearchStrategyBM25) ||
		!model.SupportsToolSearchStrategy(ai.ToolSearchStrategyRegex) ||
		model.SupportsToolSearchStrategy(ai.ToolSearchStrategyKeywords) {
		t.Fatal("unexpected Anthropic tool-search strategy support")
	}
	schema := map[string]any{"type": "object", "properties": map[string]any{}}
	if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{
		Tools: []ai.ToolDefinition{{
			Name: ai.ToolSearchName, Schema: schema, ToolKind: ai.ToolPartKindToolSearch,
			ToolSearchStrategy: ai.ToolSearchStrategyRegex,
		}},
		DeferredTools: []ai.ToolDefinition{{Name: "hidden", Schema: schema, DeferLoading: true}},
	}); err != nil {
		t.Fatal(err)
	}
	tools := body["tools"].([]any)
	if len(tools) != 2 || tools[1].(map[string]any)["type"] != "tool_search_tool_regex_20251119" {
		t.Fatalf("regex search was not selected: %+v", tools)
	}

	disabled := newServerWithOptions(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"model":"m","content":[],"usage":{}}`))
	}, anthropic.WithDeferredToolSupport(false))
	if disabled.SupportsToolSearchStrategy(ai.ToolSearchStrategyBM25) {
		t.Fatal("disabled model advertised native search")
	}
	_, err := disabled.Request(t.Context(), nil, ai.ModelRequestParams{
		Tools: []ai.ToolDefinition{{
			Name: ai.ToolSearchName, Schema: schema, ToolKind: ai.ToolPartKindToolSearch,
			ToolSearchStrategy: ai.ToolSearchStrategyBM25,
		}},
		DeferredTools: []ai.ToolDefinition{{Name: "hidden", Schema: schema, DeferLoading: true}},
	})
	if err == nil || !strings.Contains(err.Error(), `tool search strategy "bm25" requires deferred-tool support`) {
		t.Fatalf("unexpected disabled native search error: %v", err)
	}
}

func TestAnthropicNativeToolSearchErrorReplay(t *testing.T) {
	request := 0
	var replay map[string]any
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		request++
		if request == 1 {
			_, _ = w.Write([]byte(`{
				"model":"claude-sonnet-4-6","stop_reason":"end_turn","content":[
					{"type":"server_tool_use","id":"search-1","name":"tool_search_tool_regex","input":{"pattern":"weather"}},
					{"type":"tool_search_tool_result","tool_use_id":"search-1","content":{"type":"tool_search_tool_result_error","error_code":"unavailable","error_message":"temporary"}}
				],"usage":{}
			}`))
			return
		}
		if err := json.NewDecoder(r.Body).Decode(&replay); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{"model":"claude-sonnet-4-6","stop_reason":"end_turn","content":[],"usage":{}}`))
	})
	schema := map[string]any{"type": "object", "properties": map[string]any{}}
	params := ai.ModelRequestParams{
		Tools:         []ai.ToolDefinition{{Name: ai.ToolSearchName, Schema: schema, ToolKind: ai.ToolPartKindToolSearch}},
		DeferredTools: []ai.ToolDefinition{{Name: "weather", Schema: schema, DeferLoading: true}},
	}
	response, err := model.Request(t.Context(), nil, params)
	if err != nil {
		t.Fatal(err)
	}
	returned := response.Parts[1].(ai.NativeToolReturnPart)
	if returned.ProviderDetails["error_code"] != "unavailable" ||
		returned.ProviderDetails["error_message"] != "temporary" {
		t.Fatalf("native search error details were lost: %+v", returned)
	}
	if _, err := model.Request(t.Context(), []ai.ModelMessage{*response}, params); err != nil {
		t.Fatal(err)
	}
	content := replay["messages"].([]any)[0].(map[string]any)["content"].([]any)
	errorContent := content[1].(map[string]any)["content"].(map[string]any)
	if errorContent["error_code"] != "unavailable" || errorContent["error_message"] != nil {
		t.Fatalf("unexpected native search error replay: %+v", errorContent)
	}
}

func TestAnthropicNativeToolSearchReplayEdges(t *testing.T) {
	schema := map[string]any{"type": "object", "properties": map[string]any{}}
	params := ai.ModelRequestParams{
		Tools:         []ai.ToolDefinition{{Name: ai.ToolSearchName, Schema: schema, ToolKind: ai.ToolPartKindToolSearch}},
		DeferredTools: []ai.ToolDefinition{{Name: "hidden", Schema: schema, DeferLoading: true}},
	}
	model := newServer(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"model":"claude-sonnet-4-6","stop_reason":"end_turn","content":[],"usage":{}}`))
	})
	for name, part := range map[string]ai.ResponsePart{
		"malformed call": ai.NativeToolCallPart{
			ToolName: ai.ToolSearchName, ToolKind: ai.ToolPartKindToolSearch,
			ProviderName: "anthropic", Args: []byte(`{`),
		},
		"unencodable return": ai.NativeToolReturnPart{
			ToolName: ai.ToolSearchName, ToolKind: ai.ToolPartKindToolSearch,
			ProviderName: "anthropic", Content: make(chan int),
		},
		"invalid return shape": ai.NativeToolReturnPart{
			ToolName: ai.ToolSearchName, ToolKind: ai.ToolPartKindToolSearch,
			ProviderName: "anthropic", Content: "bad",
		},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := model.Request(t.Context(), []ai.ModelMessage{ai.ModelResponse{Parts: []ai.ResponsePart{part}}}, params)
			if err == nil {
				t.Fatal("expected native Anthropic replay error")
			}
		})
	}

	var body map[string]any
	model = newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{"model":"claude-sonnet-4-6","stop_reason":"end_turn","content":[],"usage":{}}`))
	})
	history := []ai.ModelMessage{ai.ModelResponse{Parts: []ai.ResponsePart{
		ai.NativeToolCallPart{
			ToolName: ai.ToolSearchName, ToolCallID: "empty", ToolKind: ai.ToolPartKindToolSearch,
			ProviderName: "anthropic",
		},
		ai.NativeToolCallPart{
			ToolName: ai.ToolSearchName, ToolCallID: "raw", ToolKind: ai.ToolPartKindToolSearch,
			ProviderName: "anthropic", Args: []byte(`{"pattern":"already"}`),
			ProviderDetails: map[string]any{"strategy": "regex"},
		},
		ai.NativeToolCallPart{
			ToolName: ai.ToolSearchName, ToolKind: ai.ToolPartKindToolSearch, ProviderName: "openai",
		},
		ai.NativeToolReturnPart{
			ToolName: "capability", ToolKind: ai.ToolPartKindCapabilityLoad, ProviderName: "anthropic",
		},
	}}}
	if _, err := model.Request(t.Context(), history, params); err != nil {
		t.Fatal(err)
	}
	blocks := body["messages"].([]any)[0].(map[string]any)["content"].([]any)
	if len(blocks) != 2 || blocks[0].(map[string]any)["input"] == nil ||
		blocks[1].(map[string]any)["name"] != "tool_search_tool_regex" ||
		blocks[1].(map[string]any)["input"].(map[string]any)["pattern"] != "already" {
		t.Fatalf("unexpected replay edge blocks: %+v", blocks)
	}

	if _, err := model.Request(t.Context(), history, ai.ModelRequestParams{}); err != nil {
		t.Fatal(err)
	}
}

func TestAnthropicNativeToolSearchResponseErrors(t *testing.T) {
	for name, block := range map[string]string{
		"unsupported server tool": `{"type":"server_tool_use","id":"call","name":"future_tool","input":{}}`,
		"malformed server input":  `{"type":"server_tool_use","id":"call","name":"tool_search_tool_bm25","input":"bad"}`,
		"malformed result":        `{"type":"tool_search_tool_result","tool_use_id":"call","content":"bad"}`,
		"unknown result":          `{"type":"tool_search_tool_result","tool_use_id":"call","content":{"type":"future"}}`,
	} {
		t.Run(name, func(t *testing.T) {
			model := newServer(t, func(w http.ResponseWriter, _ *http.Request) {
				_, _ = fmt.Fprintf(w, `{"model":"claude-sonnet-4-6","content":[%s],"usage":{}}`, block)
			})
			if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{}); err == nil {
				t.Fatal("expected native Anthropic response error")
			}
		})
	}

	model := newServer(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{
			"model":"claude-sonnet-4-6","content":[
				{"type":"server_tool_use","id":"empty","name":"tool_search_tool_bm25","input":null,"caller":{"type":"direct"}}
			],"usage":{}
		}`))
	})
	response, err := model.Request(t.Context(), nil, ai.ModelRequestParams{})
	if err != nil {
		t.Fatal(err)
	}
	call := response.Parts[0].(ai.NativeToolCallPart)
	if string(call.Args) != `{"queries":[]}` || call.ProviderDetails["anthropic_caller"] != nil {
		t.Fatalf("unexpected empty native search call: %+v", call)
	}
}

func TestAnthropicReplaysForeignNativeSearchLocally(t *testing.T) {
	var body map[string]any
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{
			"model":"claude-sonnet-4-6","stop_reason":"end_turn",
			"content":[{"type":"text","text":"done"}],"usage":{}
		}`))
	})
	hidden := ai.NewSimpleTool[struct{}](
		"hidden", func(context.Context, struct{}) (string, error) { return "hidden", nil },
		ai.WithDeferredLoading(),
	)
	agent := ai.NewAgent[struct{}, string](model)
	agent.AddToolset(ai.WithToolSearch(ai.NewFunctionToolset(hidden), ai.ToolSearchConfig[struct{}]{}))
	history := []ai.ModelMessage{ai.ModelResponse{Parts: []ai.ResponsePart{
		ai.NativeToolCallPart{
			ToolName: ai.ToolSearchName, ToolCallID: "search", ToolKind: ai.ToolPartKindToolSearch,
			ProviderName: "openai", Args: []byte(`{"queries":["hidden"]}`),
		},
		ai.NativeToolReturnPart{
			ToolName: ai.ToolSearchName, ToolCallID: "search", ToolKind: ai.ToolPartKindToolSearch,
			ProviderName: "openai",
			Content:      ai.ToolSearchResult{DiscoveredTools: []ai.ToolSearchMatch{{Name: "hidden"}}},
		},
	}}}
	if _, err := agent.Run(t.Context(), "continue", struct{}{}, ai.WithMessageHistory(history)); err != nil {
		t.Fatal(err)
	}
	messages := body["messages"].([]any)
	call := messages[0].(map[string]any)["content"].([]any)[0].(map[string]any)
	result := messages[1].(map[string]any)["content"].([]any)[0].(map[string]any)
	if call["type"] != "tool_use" || call["name"] != ai.ToolSearchName ||
		result["type"] != "tool_result" ||
		result["content"].([]any)[0].(map[string]any)["tool_name"] != "hidden" {
		t.Fatalf("unexpected foreign search replay: call=%+v result=%+v", call, result)
	}
	tools := body["tools"].([]any)
	if tools[len(tools)-1].(map[string]any)["name"] != "tool_search_tool_bm25" {
		t.Fatalf("current search did not remain hosted: %+v", tools)
	}
}

func TestAnthropicRequestScopedSystemPrompts(t *testing.T) {
	var body map[string]any
	var beta string
	handler := func(response http.ResponseWriter, request *http.Request) {
		beta = request.Header.Get("anthropic-beta")
		body = nil
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		_, _ = response.Write([]byte(`{"model":"m","content":[{"type":"text","text":"ok"}],"usage":{}}`))
	}
	reminder := func(content string) ai.SystemPromptPart {
		return ai.SystemPromptPart{Content: content, Scope: ai.SystemPromptScopeRequest}
	}
	settings, err := (anthropic.Settings{CacheMessages: anthropic.CacheTTL5Minutes}).Build()
	if err != nil {
		t.Fatal(err)
	}
	native := newNamedServer(t, "claude-opus-5", handler)
	if !native.ModelProfile().SupportsRequestScopedSystemPrompts {
		t.Fatal("claude-opus-5 should clear request-scoped prompts natively")
	}
	messages := []ai.ModelMessage{
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "first"}, reminder("old")}},
		ai.ModelResponse{Parts: []ai.ResponsePart{ai.TextPart{Content: "done"}}},
		ai.ModelRequest{Parts: []ai.RequestPart{reminder("alone")}},
		ai.ModelResponse{Parts: []ai.ResponsePart{ai.TextPart{Content: "again"}}},
		ai.ModelRequest{Parts: []ai.RequestPart{reminder("now")}},
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "go"}}},
	}
	if _, err := native.Request(t.Context(), messages, ai.ModelRequestParams{Settings: settings}); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(beta, "mid-conversation-system-clear-at-2026-08-21") {
		t.Fatalf("missing clear_at beta: %q", beta)
	}
	got, err := json.Marshal(body["messages"])
	if err != nil {
		t.Fatal(err)
	}
	want := `[{"content":[{"text":"first","type":"text"}],"role":"user"},` +
		`{"clear_at":"next_user_message","content":[{"text":"old","type":"text"}],"role":"system"},` +
		`{"content":[{"text":"done","type":"text"}],"role":"assistant"},` +
		`{"content":[{"text":".","type":"text"}],"role":"user"},` +
		`{"clear_at":"next_user_message","content":[{"text":"alone","type":"text"}],"role":"system"},` +
		`{"content":[{"text":"again","type":"text"}],"role":"assistant"},` +
		`{"content":[{"cache_control":{"ttl":"5m","type":"ephemeral"},"text":"go","type":"text"}],"role":"user"},` +
		`{"clear_at":"next_user_message","content":[{"text":"now","type":"text"}],"role":"system"}]`
	if string(got) != want {
		t.Fatalf("unexpected request-scoped messages:\n got %s\nwant %s", got, want)
	}

	optedOut := anthropic.NewModel("claude-opus-5", anthropic.WithRequestScopedSystemPrompts(false))
	if optedOut.ModelProfile().SupportsRequestScopedSystemPrompts {
		t.Fatal("opt-out did not disable native request-scoped prompts")
	}

	automatic, err := (anthropic.Settings{Cache: anthropic.CacheTTL5Minutes}).Build()
	if err != nil {
		t.Fatal(err)
	}
	fallback := newServer(t, handler)
	messages = []ai.ModelMessage{
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "go"}, reminder("remind")}},
	}
	if _, err := fallback.Request(t.Context(), messages, ai.ModelRequestParams{Settings: automatic}); err != nil {
		t.Fatal(err)
	}
	blocks := body["messages"].([]any)[0].(map[string]any)["content"].([]any)
	if strings.Contains(beta, "clear-at") || body["cache_control"] == nil ||
		blocks[0].(map[string]any)["cache_control"] == nil || blocks[1].(map[string]any)["cache_control"] != nil {
		t.Fatalf("cache breakpoint was not placed before the request-scoped prompt: %q %#v", beta, body)
	}

	messages = append(messages, ai.ModelResponse{Parts: []ai.ResponsePart{ai.TextPart{Content: "partial"}}})
	if _, err := fallback.Request(t.Context(), messages, ai.ModelRequestParams{Settings: automatic}); err != nil {
		t.Fatal(err)
	}
	wire := body["messages"].([]any)
	resumed := wire[len(wire)-1].(map[string]any)["content"].([]any)
	if resumed[0].(map[string]any)["cache_control"] == nil {
		t.Fatalf("a resumed response lost its cache breakpoint: %#v", wire)
	}
}

func TestAnthropicForeignToolCallIDsAreHashed(t *testing.T) {
	if !anthropic.NewModel("claude-sonnet-4-5").ModelProfile().RestrictsToolCallIDCharacters {
		t.Fatal("direct Anthropic model should restrict tool call ID characters by default")
	}
	if anthropic.NewModel("claude-sonnet-4-5", anthropic.WithRestrictsToolCallIDCharacters(false)).
		ModelProfile().RestrictsToolCallIDCharacters {
		t.Fatal("WithRestrictsToolCallIDCharacters(false) did not opt out")
	}
	legacy := anthropic.NewLegacyBedrockModel("anthropic.claude-sonnet-4-5", anthropic.LegacyBedrockConfig{
		Client: valueLegacyBedrockClient{},
	})
	if legacy.ModelProfile().RestrictsToolCallIDCharacters {
		t.Fatal("legacy Bedrock model should not restrict tool call ID characters by default")
	}

	var captured map[string]any
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &captured)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"msg_1","type":"message","role":"assistant","model":"claude-sonnet-4-5","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`))
	})

	geminiID := "call_5076186143709904954__thought__Eo0BCooB+fx/gA=="
	history := []ai.ModelMessage{
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "weather"}}},
		ai.ModelResponse{Parts: []ai.ResponsePart{
			ai.ToolCallPart{ToolName: "weather", ToolCallID: geminiID, Args: json.RawMessage(`{"city":"Paris"}`)},
			ai.ToolCallPart{ToolName: "weather", ToolCallID: "toolu_01A-9q", Args: json.RawMessage(`{"city":"Rome"}`)},
			ai.ToolCallPart{ToolName: "retry_tool", ToolCallID: "functions.retry:0", Args: json.RawMessage(`{}`)},
		}},
		ai.ModelRequest{Parts: []ai.RequestPart{
			ai.ToolReturnPart{ToolName: "weather", ToolCallID: geminiID, Content: "21C"},
			ai.ToolReturnPart{ToolName: "weather", ToolCallID: "toolu_01A-9q", Content: "25C"},
			ai.RetryPromptPart{ToolName: "retry_tool", ToolCallID: "functions.retry:0", Content: "bad args"},
		}},
	}
	if _, err := model.Request(t.Context(), history, ai.ModelRequestParams{}); err != nil {
		t.Fatal(err)
	}
	wireMessages := captured["messages"].([]any)
	assistantBlocks := wireMessages[1].(map[string]any)["content"].([]any)
	resultBlocks := wireMessages[2].(map[string]any)["content"].([]any)
	gotGeminiID := assistantBlocks[0].(map[string]any)["id"].(string)
	gotValidID := assistantBlocks[1].(map[string]any)["id"].(string)
	gotRetryID := assistantBlocks[2].(map[string]any)["id"].(string)
	if gotGeminiID == geminiID || len(gotGeminiID) != 24 ||
		gotValidID != "toolu_01A-9q" ||
		gotRetryID == "functions.retry:0" || len(gotRetryID) != 24 ||
		resultBlocks[0].(map[string]any)["tool_use_id"] != gotGeminiID ||
		resultBlocks[1].(map[string]any)["tool_use_id"] != "toolu_01A-9q" ||
		resultBlocks[2].(map[string]any)["tool_use_id"] != gotRetryID {
		t.Fatalf("unexpected Anthropic wire IDs: assistant=%#v results=%#v", assistantBlocks, resultBlocks)
	}
	if history[1].(ai.ModelResponse).Parts[0].(ai.ToolCallPart).ToolCallID != geminiID {
		t.Fatal("direct Request mutated caller history")
	}
}
