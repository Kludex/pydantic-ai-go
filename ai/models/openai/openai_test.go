package openai_test

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/openai"
)

func newServer(t *testing.T, handler http.HandlerFunc) *openai.Model {
	t.Helper()
	server := httptest.NewServer(handler)
	t.Cleanup(server.Close)
	return openai.NewModel("gpt-5",
		openai.WithAPIKey("test-key"),
		openai.WithBaseURL(server.URL),
		openai.WithHTTPClient(server.Client()),
	)
}

func TestContextWindows(t *testing.T) {
	for _, test := range []struct {
		model ai.ModelContextWindow
		want  int
	}{
		{model: openai.NewModel("gpt-5"), want: 400_000},
		{model: openai.NewModel("gpt-audio-mini"), want: 128_000},
		{model: openai.NewResponsesModel("gpt-5.4"), want: 1_050_000},
		{model: openai.NewResponsesModel("gpt-6-sol"), want: 1_050_000},
	} {
		if got := test.model.ContextWindow(); got != test.want {
			t.Fatalf("unexpected context window: got %d want %d", got, test.want)
		}
	}
}

func TestDefaultSettingsAreDetached(t *testing.T) {
	stop := []string{"stop"}
	settings := ai.ModelSettings{MaxTokens: 42, StopSequences: stop}
	models := []ai.Model{
		openai.NewModel("gpt-test", openai.WithDefaultSettings(settings)),
		openai.NewResponsesModel("gpt-test", openai.WithDefaultSettings(settings)),
	}
	stop[0] = "changed"
	for _, model := range models {
		defaults := model.(ai.ModelDefaultSettings).DefaultModelSettings()
		if defaults.MaxTokens != 42 || defaults.StopSequences[0] != "stop" {
			t.Fatalf("unexpected defaults for %T: %+v", model, defaults)
		}
		defaults.StopSequences[0] = "mutated"
		if model.(ai.ModelDefaultSettings).DefaultModelSettings().StopSequences[0] != "stop" {
			t.Fatalf("defaults were mutable for %T", model)
		}
	}
}

func TestChatThinkingSettings(t *testing.T) {
	for name, test := range map[string]struct {
		level ai.ThinkingLevel
		want  string
	}{
		"disabled": {level: ai.ThinkingLevelDisabled, want: "none"},
		"enabled":  {level: ai.ThinkingLevelEnabled, want: "medium"},
		"effort":   {level: ai.ThinkingLevelHigh, want: "high"},
	} {
		t.Run(name, func(t *testing.T) {
			var body map[string]any
			model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Error(err)
				}
				_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"done"}}],"usage":{}}`))
			})
			temperature := 0.5
			_, err := model.Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{
				Thinking: &ai.ThinkingSettings{Level: test.level}, Temperature: &temperature,
			}})
			if err != nil || body["reasoning_effort"] != test.want {
				t.Fatalf("unexpected thinking payload body=%v err=%v", body, err)
			}
			if test.level == ai.ThinkingLevelDisabled && body["temperature"] != temperature {
				t.Fatalf("disabled reasoning removed sampling settings: %v", body)
			}
			if test.level != ai.ThinkingLevelDisabled && body["temperature"] != nil {
				t.Fatalf("active reasoning retained incompatible sampling settings: %v", body)
			}
		})
	}

	t.Run("GPT-6 Astra", func(t *testing.T) {
		var body map[string]any
		server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
			body = nil
			_ = json.NewDecoder(request.Body).Decode(&body)
			if request.URL.Path == "/responses" {
				_, _ = response.Write([]byte(`{"id":"response","model":"gpt-6-astra","status":"completed","output":[],"usage":{}}`))
				return
			}
			_, _ = response.Write([]byte(`{"choices":[{"message":{"content":"done"}}],"usage":{}}`))
		}))
		defer server.Close()
		model := openai.NewModel("gpt-6-astra", openai.WithBaseURL(server.URL), openai.WithHTTPClient(server.Client()))
		temperature := 0.5
		_, err := model.Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{
			Thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelMinimal}, Temperature: &temperature,
		}})
		if err != nil || body["reasoning_effort"] != "low" || body["temperature"] != nil {
			t.Fatalf("unexpected GPT-6 request: body=%#v err=%v", body, err)
		}
		_, err = model.Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{Temperature: &temperature}})
		if err != nil || body["temperature"] != nil {
			t.Fatalf("GPT-6 default reasoning retained temperature: body=%#v err=%v", body, err)
		}
		_, err = model.Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{
			Thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelDisabled}, Temperature: &temperature,
		}})
		if err != nil || body["reasoning_effort"] != nil || body["temperature"] != nil {
			t.Fatalf("GPT-6 sent unsupported disabled thinking: body=%#v err=%v", body, err)
		}
		responses := openai.NewResponsesModel(
			"gpt-6-astra", openai.WithBaseURL(server.URL), openai.WithHTTPClient(server.Client()),
		)
		_, err = responses.Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{
			Thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelDisabled}, Temperature: &temperature,
		}})
		if err != nil || body["reasoning"] != nil || body["temperature"] != nil {
			t.Fatalf("GPT-6 Responses sent unsupported disabled thinking: body=%#v err=%v", body, err)
		}
	})

	for _, name := range []string{"gpt-6-sol", "gpt-6-luna"} {
		t.Run(name, func(t *testing.T) {
			var body map[string]any
			server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
				body = nil
				_ = json.NewDecoder(request.Body).Decode(&body)
				_, _ = response.Write([]byte(`{"choices":[{"message":{"content":"done"}}],"usage":{}}`))
			}))
			defer server.Close()
			model := openai.NewModel(name, openai.WithBaseURL(server.URL), openai.WithHTTPClient(server.Client()))
			temperature := 0.5
			_, err := model.Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{
				Thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelMinimal}, Temperature: &temperature,
			}})
			if err != nil || body["reasoning_effort"] != "low" || body["temperature"] != nil {
				t.Fatalf("unexpected GPT-6 request: body=%#v err=%v", body, err)
			}
			_, err = model.Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{Temperature: &temperature}})
			if err != nil || body["reasoning_effort"] != nil || body["temperature"] != nil {
				t.Fatalf("GPT-6 default reasoning retained temperature: body=%#v err=%v", body, err)
			}
			_, err = model.Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{
				Thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelDisabled}, Temperature: &temperature,
			}})
			if err != nil || body["reasoning_effort"] != "none" || body["temperature"] != temperature {
				t.Fatalf("GPT-6 disabled reasoning changed sampling: body=%#v err=%v", body, err)
			}
		})
	}

	model := openai.NewModel("gpt-5")
	_, err := model.Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{
		Thinking: &ai.ThinkingSettings{Level: "extreme"},
	}})
	if err == nil || err.Error() != `openai: invalid thinking level "extreme"` {
		t.Fatalf("unexpected invalid thinking error: %v", err)
	}
	_, err = model.Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{
		ServiceTier: "expedited",
	}})
	if err == nil || err.Error() != `openai: invalid service tier "expedited"` {
		t.Fatalf("unexpected invalid service tier error: %v", err)
	}
}

func TestGPT6AlwaysOnThinkingProfile(t *testing.T) {
	var body map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
		body = nil
		_ = json.NewDecoder(request.Body).Decode(&body)
		_, _ = response.Write([]byte(`{"choices":[{"message":{"content":"done"}}],"usage":{}}`))
	}))
	defer server.Close()
	temperature := 0.5
	for _, name := range []string{"gpt-6.1-sol", "gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.3-astra"} {
		model := openai.NewModel(name, openai.WithBaseURL(server.URL), openai.WithHTTPClient(server.Client()))
		for _, test := range []struct {
			settings ai.ModelSettings
			effort   any
		}{
			{settings: ai.ModelSettings{Thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelMinimal}}, effort: "low"},
			{settings: ai.ModelSettings{Thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelDisabled}}},
			{settings: ai.ModelSettings{}},
		} {
			test.settings.Temperature = &temperature
			if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{Settings: test.settings}); err != nil {
				t.Fatal(err)
			}
			if body["reasoning_effort"] != test.effort || body["temperature"] != nil {
				t.Fatalf("unexpected %s request: %#v", name, body)
			}
		}
	}
}

func TestOpenAIProviderReasoningEffortRestrictions(t *testing.T) {
	var body map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
		body = nil
		_ = json.NewDecoder(request.Body).Decode(&body)
		if request.URL.Path == "/responses" {
			_, _ = response.Write([]byte(`{"id":"r","model":"m","status":"completed","output":[],"usage":{}}`))
			return
		}
		_, _ = response.Write([]byte(`{"choices":[{"message":{"content":"done"}}],"usage":{}}`))
	}))
	defer server.Close()
	temperature := 0.5
	minimal := ai.ModelSettings{Thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelMinimal}, Temperature: &temperature}
	compatible := openai.WithProvider(openai.ProviderConfig{
		Name: "compatible", BaseURL: server.URL, HTTPClient: server.Client(),
	})
	for _, test := range []struct {
		model  string
		option openai.Option
		effort any
	}{
		{model: "gpt-5.1", effort: "low"},
		{model: "gpt-5.5-2026-04-23", effort: "low"},
		{model: "gpt-5", effort: "minimal"},
		{model: "gpt-5.4", option: compatible, effort: "minimal"},
		{model: "gpt-5-search-api"},
		{model: "gpt-5-search-api", option: compatible, effort: "minimal"},
	} {
		options := []openai.Option{openai.WithBaseURL(server.URL), openai.WithHTTPClient(server.Client())}
		if test.option != nil {
			options = append(options, test.option)
		}
		if _, err := openai.NewModel(test.model, options...).Request(
			t.Context(), nil, ai.ModelRequestParams{Settings: minimal},
		); err != nil {
			t.Fatal(err)
		}
		if body["reasoning_effort"] != test.effort || body["temperature"] != nil {
			t.Fatalf("unexpected %s Chat request: %#v", test.model, body)
		}
		if _, err := openai.NewResponsesModel(test.model, options...).Request(
			t.Context(), nil, ai.ModelRequestParams{Settings: minimal},
		); err != nil {
			t.Fatal(err)
		}
		reasoning, _ := body["reasoning"].(map[string]any)
		if test.effort == nil && reasoning != nil || test.effort != nil && reasoning["effort"] != test.effort {
			t.Fatalf("unexpected %s Responses request: %#v", test.model, body)
		}
	}
	if _, err := openai.NewModel("gpt-5-search-api", openai.WithBaseURL(server.URL), openai.WithHTTPClient(server.Client())).Request(
		t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{Temperature: &temperature}},
	); err != nil || body["temperature"] != nil {
		t.Fatalf("gpt-5-search-api sent temperature: body=%#v err=%v", body, err)
	}
}

func TestGPT6ChatRejectsToolsWhileReasoning(t *testing.T) {
	requests := 0
	server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, _ *http.Request) {
		requests++
		_, _ = response.Write([]byte(`{"choices":[{"message":{"content":"done"}}],"usage":{}}`))
	}))
	defer server.Close()
	tools := []ai.ToolDefinition{{Name: "search", Schema: map[string]any{"type": "object"}}}
	output := &ai.ToolDefinition{Name: "final_result", Schema: map[string]any{"type": "object"}}
	disabled := ai.ModelSettings{Thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelDisabled}}
	for _, test := range []struct {
		name     string
		model    string
		provider string
		params   ai.ModelRequestParams
		remedy   bool
		rejected bool
	}{
		{name: "tools", model: "gpt-6-luna", params: ai.ModelRequestParams{Tools: tools}, remedy: true, rejected: true},
		{name: "output tool", model: "gpt-6.1-terra", params: ai.ModelRequestParams{OutputTool: output}, remedy: true,
			rejected: true},
		{name: "reasoning cannot be disabled", model: "gpt-6-astra",
			params: ai.ModelRequestParams{Tools: tools, Settings: disabled}, rejected: true},
		{name: "GPT-6.2 reasoning cannot be disabled", model: "gpt-6.2-astra",
			params: ai.ModelRequestParams{Tools: tools, Settings: disabled}, rejected: true},
		{name: "GPT-6.3 reasoning cannot be disabled", model: "gpt-6.3-astra",
			params: ai.ModelRequestParams{Tools: tools, Settings: disabled}, rejected: true},
		{name: "reasoning disabled", model: "gpt-6-sol", params: ai.ModelRequestParams{Tools: tools, Settings: disabled}},
		{name: "no tools", model: "gpt-6-luna"},
		{name: "GPT-5.6", model: "gpt-5.6-sol", params: ai.ModelRequestParams{Tools: tools}, remedy: true,
			rejected: true},
		{name: "GPT-5.4 with reasoning", model: "gpt-5.4-mini",
			params: ai.ModelRequestParams{Tools: tools, Settings: ai.ModelSettings{
				Thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelHigh},
			}}, remedy: true, rejected: true},
		{name: "GPT-5.4 default", model: "gpt-5.4", params: ai.ModelRequestParams{Tools: tools}},
		{name: "GPT-5.4 Pro", model: "gpt-5.4-pro", params: ai.ModelRequestParams{Tools: tools, Settings: ai.ModelSettings{
			Thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelHigh},
		}}},
		{name: "other model", model: "gpt-5.5", params: ai.ModelRequestParams{Tools: tools}},
		{name: "compatible provider", model: "gpt-6-luna", provider: "compatible",
			params: ai.ModelRequestParams{Tools: tools}},
	} {
		t.Run(test.name, func(t *testing.T) {
			requests = 0
			options := []openai.Option{openai.WithBaseURL(server.URL), openai.WithHTTPClient(server.Client())}
			if test.provider != "" {
				options = append(options, openai.WithProviderName(test.provider))
			}
			_, err := openai.NewModel(test.model, options...).Request(t.Context(), nil, test.params)
			var rejected *openai.RequestRejectedError
			if !test.rejected {
				if err != nil || requests != 1 {
					t.Fatalf("request was not sent: requests=%d err=%v", requests, err)
				}
				return
			}
			var apiErr ai.ModelAPIError
			if !errors.As(err, &rejected) || !errors.As(err, &apiErr) || !apiErr.IsModelAPIError() || requests != 0 ||
				rejected.ModelName != test.model {
				t.Fatalf("expected a fallback-eligible rejection before sending: requests=%d err=%v", requests, err)
			}
			if strings.Contains(err.Error(), "ThinkingLevelDisabled") != test.remedy {
				t.Fatalf("unexpected remedy: %v", err)
			}
		})
	}
}

func TestChatInlineSchemaDefinitions(t *testing.T) {
	var body map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
		_ = json.NewDecoder(request.Body).Decode(&body)
		_, _ = response.Write([]byte(`{"choices":[{"message":{"content":"done"}}],"usage":{}}`))
	}))
	defer server.Close()
	model := openai.NewModel("model", openai.WithBaseURL(server.URL), openai.WithHTTPClient(server.Client()),
		openai.WithChatCompatibility(openai.ChatCompatibility{InlineSchemaDefinitions: true}))
	schema := map[string]any{
		"type": "object", "properties": map[string]any{"item": map[string]any{"$ref": "#/$defs/Item"}},
		"$defs": map[string]any{"Item": map[string]any{"type": "string"}},
	}
	_, err := model.Request(t.Context(), nil, ai.ModelRequestParams{
		Tools: []ai.ToolDefinition{{Name: "save", Schema: schema}},
	})
	if err != nil {
		t.Fatal(err)
	}
	parameters, _ := json.Marshal(body["tools"].([]any)[0].(map[string]any)["function"].(map[string]any)["parameters"])
	if strings.Contains(string(parameters), "$defs") || strings.Contains(string(parameters), "$ref") {
		t.Fatalf("definitions were not inlined: %s", parameters)
	}
}

func TestChatSingleSystemMessage(t *testing.T) {
	var body struct {
		Messages []map[string]any `json:"messages"`
	}
	server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
		_ = json.NewDecoder(request.Body).Decode(&body)
		_, _ = response.Write([]byte(`{"choices":[{"message":{"content":"done"}}],"usage":{}}`))
	}))
	defer server.Close()
	model := openai.NewModel("model", openai.WithBaseURL(server.URL), openai.WithHTTPClient(server.Client()),
		openai.WithChatCompatibility(openai.ChatCompatibility{SingleSystemMessage: true}))
	history := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
		ai.SystemPromptPart{Content: "second"}, ai.UserPromptPart{Content: "hi"},
	}}}
	params := ai.ModelRequestParams{Instructions: "first", AllowText: true}
	tests := []struct {
		name    string
		ctx     context.Context
		history []ai.ModelMessage
		roles   []string
	}{
		{name: "merged", ctx: t.Context(), history: history, roles: []string{"system", "user"}},
		{name: "single", ctx: t.Context(), roles: []string{"system"}},
		{
			name:    "cached instructions stay separate",
			ctx:     openai.WithChatPromptCache(t.Context(), openai.ChatPromptCache{InstructionsTTL: "5m"}),
			history: history, roles: []string{"system", "system", "user"},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if _, err := model.Request(test.ctx, test.history, params); err != nil {
				t.Fatal(err)
			}
			var roles []string
			for _, message := range body.Messages {
				roles = append(roles, message["role"].(string))
			}
			if !slices.Equal(roles, test.roles) {
				t.Fatalf("unexpected roles: %v", roles)
			}
			if test.name == "merged" && body.Messages[0]["content"] != "first\n\nsecond" {
				t.Fatalf("unexpected merged content: %#v", body.Messages[0])
			}
		})
	}
}

func TestExtraBodyRejectsConflictsAndInvalidValues(t *testing.T) {
	model := openai.NewModel("gpt-5")
	for name, body := range map[string]map[string]any{
		"typed field conflict": {"model": "other"},
		"invalid value":        {"custom": func() {}},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := model.Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{
				ExtraBody: body,
			}})
			if err == nil || !strings.Contains(err.Error(), "openai: marshal request") {
				t.Fatalf("unexpected extra body error: %v", err)
			}
		})
	}
}

func TestChatRefusalResponse(t *testing.T) {
	model := newServer(t, func(response http.ResponseWriter, _ *http.Request) {
		_, _ = response.Write([]byte(`{
			"id":"response","model":"gpt-5","created":1735689600,
			"choices":[{"message":{"refusal":"I cannot help with that."},"finish_reason":"stop"}]
		}`))
	})
	_, err := ai.NewAgent[struct{}, string](model).Run(t.Context(), "blocked", struct{}{})
	var filtered *ai.ContentFilterError
	if !errors.As(err, &filtered) || filtered.Response().FinishReason != ai.FinishReasonContentFilter ||
		filtered.Response().ProviderDetails["refusal"] != "I cannot help with that." ||
		filtered.Response().ProviderDetails["finish_reason"] != nil {
		t.Fatalf("unexpected refusal error: %v response=%+v", err, filtered)
	}
}

func TestRequestTextResponse(t *testing.T) {
	var gotBody map[string]any
	var gotAuth, gotCustom string
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		gotCustom = r.Header.Get("x-custom")
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{
			"id": "chat-1", "model": "gpt-5", "created": 1735689600,
			"service_tier": "default", "system_fingerprint": "fp-1",
			"choices": [{
				"message": {"role": "assistant", "content": "Hello!"}, "finish_reason": "stop",
				"logprobs": {"content": [{"token": "Hello", "logprob": -0.1, "top_logprobs": []}]}
			}],
			"usage": {
				"prompt_tokens": 12, "completion_tokens": 9,
				"prompt_tokens_details": {"cached_tokens": 4, "audio_tokens": 2},
				"completion_tokens_details": {
					"reasoning_tokens": 3, "audio_tokens": 1,
					"accepted_prediction_tokens": 2, "rejected_prediction_tokens": 1
				}
			}
		}`))
	})

	msgs := []ai.ModelMessage{
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "hi"}}},
	}
	temp := 0.5
	presencePenalty := 0.2
	frequencyPenalty := 0.3
	logprobs := true
	topLogprobs := 3
	resp, err := model.Request(t.Context(), msgs, ai.ModelRequestParams{
		Instructions: "be brief",
		AllowText:    true,
		Settings: ai.ModelSettings{
			MaxTokens: 100, Temperature: &temp,
			PresencePenalty: &presencePenalty, FrequencyPenalty: &frequencyPenalty,
			LogitBias: map[string]int{"42": 10}, Logprobs: &logprobs, TopLogprobs: &topLogprobs,
			ServiceTier:  ai.ServiceTierPriority,
			ExtraHeaders: map[string]string{"x-custom": "value"},
			ExtraBody:    map[string]any{"store": true},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if gotAuth != "Bearer test-key" || gotCustom != "value" {
		t.Fatalf("unexpected headers auth=%q custom=%q", gotAuth, gotCustom)
	}
	messages := gotBody["messages"].([]any)
	if len(messages) != 2 {
		t.Fatalf("expected system + user messages, got %v", messages)
	}
	if gotBody["max_completion_tokens"].(float64) != 100 || gotBody["temperature"].(float64) != 0.5 ||
		gotBody["presence_penalty"].(float64) != presencePenalty ||
		gotBody["frequency_penalty"].(float64) != frequencyPenalty ||
		gotBody["logit_bias"].(map[string]any)["42"].(float64) != 10 || gotBody["logprobs"] != true ||
		gotBody["top_logprobs"].(float64) != float64(topLogprobs) || gotBody["service_tier"] != "priority" ||
		gotBody["store"] != true {
		t.Fatalf("settings not sent: %v", gotBody)
	}
	if resp.Text() != "Hello!" {
		t.Fatalf("unexpected text %q", resp.Text())
	}
	if resp.Usage.InputTokens != 12 || resp.Usage.OutputTokens != 9 || resp.Usage.Requests != 1 ||
		resp.Usage.CacheReadTokens != 4 || resp.Usage.InputAudioTokens != 2 ||
		resp.Usage.OutputAudioTokens != 1 || resp.Usage.ReasoningTokens != 3 ||
		resp.Usage.AcceptedPredictionTokens != 2 || resp.Usage.RejectedPredictionTokens != 1 ||
		resp.Usage.Details["reasoning_tokens"] != 3 || resp.Usage.Details["audio_tokens"] != 1 ||
		resp.Usage.Details["accepted_prediction_tokens"] != 2 ||
		resp.Usage.Details["rejected_prediction_tokens"] != 1 {
		t.Fatalf("unexpected usage %+v", resp.Usage)
	}
	if resp.ModelName != "gpt-5" || resp.ProviderName != "openai" ||
		resp.ProviderURL == "" || resp.ProviderResponseID != "chat-1" ||
		resp.FinishReason != ai.FinishReasonStop || resp.ProviderDetails["finish_reason"] != "stop" ||
		resp.ProviderDetails["service_tier"] != "default" || resp.ProviderDetails["system_fingerprint"] != "fp-1" ||
		len(resp.ProviderDetails["logprobs"].([]map[string]any)) != 1 {
		t.Fatalf("unexpected response metadata %+v", resp)
	}
}

func TestChatNativeToolCompatibility(t *testing.T) {
	model := newServer(t, openAIRequestRecorder(t, nil))
	if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{
		NativeTools: []ai.NativeTool{ai.WebSearchTool{}},
	}); err == nil || !strings.Contains(err.Error(), `Chat Completions does not support native tool "web_search"`) {
		t.Fatalf("unexpected required native-tool error: %v", err)
	}
	if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{
		NativeTools: []ai.NativeTool{ai.WebSearchTool{Optional: true}},
	}); err != nil {
		t.Fatalf("optional native tool should be omitted: %v", err)
	}
	for _, nativeTool := range []ai.NativeTool{nil, (*ai.WebSearchTool)(nil)} {
		if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{
			NativeTools: []ai.NativeTool{nativeTool},
		}); err == nil || !strings.Contains(err.Error(), "native tool must not be nil") {
			t.Fatalf("unexpected nil native-tool error: %v", err)
		}
	}
	if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{
		NativeTools: []ai.NativeTool{ai.WebSearchTool{Optional: true}, ai.WebSearchTool{Optional: true}},
	}); err == nil || !strings.Contains(err.Error(), "duplicate native tool ID") {
		t.Fatalf("unexpected duplicate native-tool error: %v", err)
	}
	if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{
		NativeTools: []ai.NativeTool{ai.CodeExecutionTool{}},
	}); err == nil || !strings.Contains(err.Error(), `does not support native tool "code_execution"`) {
		t.Fatalf("unexpected unsupported native-tool error: %v", err)
	}
}

func TestRequestToolCallRoundTrip(t *testing.T) {
	var gotBody map[string]any
	first := true
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		if first {
			first = false
			_, _ = w.Write([]byte(`{
				"model": "gpt-5", "created": 1735689600,
				"choices": [{"message": {"role": "assistant", "tool_calls": [
					{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"SF\"}"}}
				]}}],
				"usage": {"prompt_tokens": 20, "completion_tokens": 8}
			}`))
			return
		}
		_, _ = w.Write([]byte(`{
			"model": "gpt-5", "created": 1735689600,
			"choices": [{"message": {"role": "assistant", "content": "Sunny."}}],
			"usage": {"prompt_tokens": 30, "completion_tokens": 4}
		}`))
	})

	tools := []ai.ToolDefinition{{Name: "get_weather", Description: "d", Schema: map[string]any{"type": "object"}}}
	params := ai.ModelRequestParams{Tools: tools, AllowText: true}
	msgs := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "weather?"}}}}

	resp, err := model.Request(t.Context(), msgs, params)
	if err != nil {
		t.Fatal(err)
	}
	calls := resp.ToolCalls()
	if len(calls) != 1 || calls[0].ToolName != "get_weather" || calls[0].ToolCallID != "c1" {
		t.Fatalf("unexpected calls %+v", calls)
	}

	msgs = append(msgs, *resp, ai.ModelRequest{Parts: []ai.RequestPart{
		ai.ToolReturnPart{ToolName: "get_weather", Content: "sunny", ToolCallID: "c1"},
		ai.ToolAvailabilityDeltaPart{ToolsAdded: []string{"archive"}, ToolCallID: "c1"},
	}})
	resp, err = model.Request(t.Context(), msgs, params)
	if err != nil {
		t.Fatal(err)
	}
	sent := gotBody["messages"].([]any)
	assistant := sent[1].(map[string]any)
	if assistant["tool_calls"] == nil {
		t.Fatalf("assistant tool calls not echoed back: %v", assistant)
	}
	toolMsg := sent[2].(map[string]any)
	if toolMsg["role"] != "tool" || toolMsg["tool_call_id"] != "c1" || toolMsg["content"] != "sunny" {
		t.Fatalf("unexpected tool message %v", toolMsg)
	}
	if resp.Text() != "Sunny." {
		t.Fatalf("unexpected text %q", resp.Text())
	}
}

func TestOutputToolDowngradesUnsupportedRequiredChoice(t *testing.T) {
	var bodies []map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Fatal(err)
		}
		bodies = append(bodies, body)
		if request.URL.Path == "/responses" {
			_, _ = response.Write([]byte(`{"id":"response","model":"model","status":"completed","output":[],"usage":{}}`))
			return
		}
		_, _ = response.Write([]byte(`{"choices":[{"message":{"content":"done"}}],"usage":{}}`))
	}))
	defer server.Close()
	options := []openai.Option{
		openai.WithBaseURL(server.URL), openai.WithHTTPClient(server.Client()),
		openai.WithChatCompatibility(openai.ChatCompatibility{DisableRequiredToolChoice: true}),
	}
	models := []ai.Model{openai.NewModel("model", options...), openai.NewResponsesModel("model", options...)}
	for _, model := range models {
		_, err := model.Request(t.Context(), nil, ai.ModelRequestParams{
			OutputTool: &ai.ToolDefinition{Name: "final", Schema: map[string]any{"type": "object"}},
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	if len(bodies) != 2 || bodies[0]["tool_choice"] != "auto" || bodies[1]["tool_choice"] != "auto" {
		t.Fatalf("unsupported required choices were not downgraded: %#v", bodies)
	}
}

func TestMuseOnOpenAIProviderDoesNotForceToolChoice(t *testing.T) {
	var choices []any
	server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Fatal(err)
		}
		choices = append(choices, body["tool_choice"])
		if request.URL.Path == "/responses" {
			_, _ = response.Write([]byte(`{"id":"response","model":"model","status":"completed","output":[],"usage":{}}`))
			return
		}
		_, _ = response.Write([]byte(`{"choices":[{"message":{"content":"done"}}],"usage":{}}`))
	}))
	defer server.Close()
	options := []openai.Option{openai.WithBaseURL(server.URL), openai.WithHTTPClient(server.Client())}
	models := []ai.Model{
		openai.NewModel("meta/muse-spark-1.3", options...),
		openai.NewResponsesModel("muse-ember-1", options...),
		openai.NewModel("muse-spark-1.3", append(options, openai.WithProviderName("doubleword"))...),
		openai.NewModel("gpt-5", options...),
	}
	for _, model := range models {
		_, err := model.Request(t.Context(), nil, ai.ModelRequestParams{
			OutputTool: &ai.ToolDefinition{Name: "final", Schema: map[string]any{"type": "object"}},
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	if want := []any{"auto", "auto", "required", "required"}; !slices.Equal(choices, want) {
		t.Fatalf("tool choices = %#v, want %#v", choices, want)
	}
}

func TestOutputToolForcesToolChoice(t *testing.T) {
	var gotBody map[string]any
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{
			"model": "gpt-5", "created": 0,
			"choices": [{"message": {"role": "assistant", "tool_calls": [
				{"id": "c1", "type": "function", "function": {"name": "final_result", "arguments": "{}"}}
			]}}],
			"usage": {"prompt_tokens": 1, "completion_tokens": 1}
		}`))
	})
	params := ai.ModelRequestParams{
		OutputTool: &ai.ToolDefinition{Name: "final_result", Schema: map[string]any{"type": "object"}},
	}
	if _, err := model.Request(t.Context(), nil, params); err != nil {
		t.Fatal(err)
	}
	if gotBody["tool_choice"] != "required" {
		t.Fatalf("expected required tool choice, got %v", gotBody["tool_choice"])
	}
	if len(gotBody["tools"].([]any)) != 1 {
		t.Fatalf("output tool not sent: %v", gotBody["tools"])
	}
}

func TestRetryPromptMessages(t *testing.T) {
	var gotBody map[string]any
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{"model":"gpt-5","created":0,"choices":[{"message":{"role":"assistant","content":"ok"}}],"usage":{}}`))
	})
	msgs := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
		ai.SystemPromptPart{Content: "sys"},
		ai.RetryPromptPart{Content: "bad args", ToolName: "t", ToolCallID: "c1"},
		ai.RetryPromptPart{Content: "plain retry"},
	}}}
	if _, err := model.Request(t.Context(), msgs, ai.ModelRequestParams{AllowText: true}); err != nil {
		t.Fatal(err)
	}
	sent := gotBody["messages"].([]any)
	if sent[1].(map[string]any)["role"] != "tool" {
		t.Fatalf("tool retry should be a tool message: %v", sent[1])
	}
	if sent[2].(map[string]any)["role"] != "user" {
		t.Fatalf("plain retry should be a user message: %v", sent[2])
	}
}

func TestAPIError(t *testing.T) {
	model := newServer(t, func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(`{"error": {"message": "rate limited"}}`))
	})
	_, err := model.Request(t.Context(), nil, ai.ModelRequestParams{AllowText: true})
	var apiErr *openai.APIError
	if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusTooManyRequests || !apiErr.IsModelAPIError() {
		t.Fatalf("expected fallback-eligible APIError 429, got %v", err)
	}
}

func TestEndToEndAgentRun(t *testing.T) {
	first := true
	model := newServer(t, func(w http.ResponseWriter, _ *http.Request) {
		if first {
			first = false
			_, _ = w.Write([]byte(`{
				"model": "gpt-5", "created": 0,
				"choices": [{"message": {"role": "assistant", "tool_calls": [
					{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"SF\"}"}}
				]}}],
				"usage": {"prompt_tokens": 10, "completion_tokens": 5}
			}`))
			return
		}
		_, _ = w.Write([]byte(`{
			"model": "gpt-5", "created": 0,
			"choices": [{"message": {"role": "assistant", "content": "It is sunny in SF."}}],
			"usage": {"prompt_tokens": 20, "completion_tokens": 6}
		}`))
	})

	agent := ai.NewAgent[struct{}, string](model, ai.WithInstructions("be helpful"))
	ai.AddSimpleTool(agent, "get_weather", func(_ context.Context, args struct {
		City string `json:"city"`
	}) (string, error) {
		return "sunny in " + args.City, nil
	})

	result, err := agent.Run(t.Context(), "weather in SF?", struct{}{})
	if err != nil {
		t.Fatal(err)
	}
	if result.Output != "It is sunny in SF." {
		t.Fatalf("unexpected output %q", result.Output)
	}
	if result.Usage().Requests != 2 || result.Usage().TotalTokens() != 41 {
		t.Fatalf("unexpected usage %+v", result.Usage())
	}
}

func TestAPIErrorMessage(t *testing.T) {
	err := &openai.APIError{StatusCode: 500, Body: "oops"}
	if err.Error() != "openai: API returned status 500: oops" {
		t.Fatalf("unexpected message %q", err.Error())
	}
}

func TestStructuredToolReturnContent(t *testing.T) {
	var gotBody map[string]any
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{"model":"gpt-5","created":0,"choices":[{"message":{"role":"assistant","content":"ok"}}],"usage":{}}`))
	})
	msgs := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
		ai.ToolReturnPart{ToolName: "t", Content: map[string]any{"temp": 20}, ToolCallID: "c1"},
	}}}
	if _, err := model.Request(t.Context(), msgs, ai.ModelRequestParams{AllowText: true}); err != nil {
		t.Fatal(err)
	}
	content := gotBody["messages"].([]any)[0].(map[string]any)["content"]
	if content != `{"temp":20}` {
		t.Fatalf("unexpected content %v", content)
	}
}

func TestUnserializableToolReturn(t *testing.T) {
	model := newServer(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{}`))
	})
	msgs := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
		ai.ToolReturnPart{ToolName: "t", Content: make(chan int)},
	}}}
	if _, err := model.Request(t.Context(), msgs, ai.ModelRequestParams{AllowText: true}); err == nil {
		t.Fatal("expected error")
	}
}

func TestParseErrors(t *testing.T) {
	for name, body := range map[string]string{
		"invalid json": `not json`,
		"no choices":   `{"model":"gpt-5","choices":[],"usage":{}}`,
	} {
		model := newServer(t, func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write([]byte(body))
		})
		_, err := model.Request(t.Context(), nil, ai.ModelRequestParams{AllowText: true})
		if err == nil || name == "invalid json" && !errors.As(err, new(ai.ModelAPIError)) {
			t.Fatalf("%s: unexpected error %v", name, err)
		}
	}
}

func TestRequestTransportError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	server.Close()
	model := openai.NewModel("gpt-5", openai.WithAPIKey("k"), openai.WithBaseURL(server.URL))
	_, err := model.Request(t.Context(), nil, ai.ModelRequestParams{AllowText: true})
	var transportError *ai.ModelTransportError
	if !errors.As(err, &transportError) || transportError.ModelName != "gpt-5" ||
		transportError.ProviderName != "openai" || transportError.Operation != "request" {
		t.Fatalf("unexpected transport error: %v", err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	_, err = model.Request(ctx, nil, ai.ModelRequestParams{AllowText: true})
	var apiError ai.ModelAPIError
	if !errors.Is(err, context.Canceled) || errors.As(err, &apiError) {
		t.Fatalf("caller cancellation was misclassified: %v", err)
	}
}

func TestModelName(t *testing.T) {
	model := openai.NewModel("gpt-5")
	if model.Name() != "gpt-5" || model.ProviderName() != "openai" ||
		model.ProviderURL() != "https://api.openai.com/v1" {
		t.Fatalf("unexpected model identity: %q %q %q", model.Name(), model.ProviderName(), model.ProviderURL())
	}
}

func TestUnserializableToolSchema(t *testing.T) {
	model := newServer(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{}`))
	})
	params := ai.ModelRequestParams{
		Tools: []ai.ToolDefinition{{Name: "t", Schema: map[string]any{
			"type": "object", "properties": map[string]any{}, "required": []string{}, "bad": make(chan int),
		}}},
	}
	if _, err := model.Request(t.Context(), nil, params); err == nil {
		t.Fatal("expected marshal error")
	}
}

func TestTruncatedResponseBody(t *testing.T) {
	model := newServer(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Length", "1000")
		_, _ = w.Write([]byte(`{"model"`))
	})
	_, err := model.Request(t.Context(), nil, ai.ModelRequestParams{AllowText: true})
	var transportError *ai.ModelTransportError
	if !errors.As(err, &transportError) || transportError.Operation != "read response" {
		t.Fatalf("unexpected read error: %v", err)
	}
}

func TestConvertUnknownMessageAndPartTypes(t *testing.T) {
	model := newServer(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{}`))
	})
	if _, err := model.Request(t.Context(), []ai.ModelMessage{nil}, ai.ModelRequestParams{AllowText: true}); err == nil {
		t.Fatal("expected error for unknown message type")
	}
	msgs := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{nil}}}
	if _, err := model.Request(t.Context(), msgs, ai.ModelRequestParams{AllowText: true}); err == nil {
		t.Fatal("expected error for unknown part type")
	}
}

func TestAssistantMessageWithTextAndToolCalls(t *testing.T) {
	var gotBody map[string]any
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{"model":"gpt-5","created":0,"choices":[{"message":{"role":"assistant","content":"ok"}}],"usage":{}}`))
	})
	msgs := []ai.ModelMessage{ai.ModelResponse{Parts: []ai.ResponsePart{
		ai.TextPart{Content: "let me check"},
		ai.ThinkingPart{Content: "hidden"},
		ai.ToolCallPart{ToolName: "t", Args: json.RawMessage(`{}`), ToolCallID: "c1"},
	}}}
	if _, err := model.Request(t.Context(), msgs, ai.ModelRequestParams{AllowText: true}); err != nil {
		t.Fatal(err)
	}
	assistant := gotBody["messages"].([]any)[0].(map[string]any)
	if assistant["content"] != "let me check" || assistant["tool_calls"] == nil {
		t.Fatalf("unexpected assistant message %v", assistant)
	}
}

func TestSystemPromptPartInHistory(t *testing.T) {
	var gotBody map[string]any
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{"model":"gpt-5","created":0,"choices":[{"message":{"role":"assistant","content":"ok"}}],"usage":{}}`))
	})
	msgs := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{ai.SystemPromptPart{Content: "sys"}}}}
	if _, err := model.Request(t.Context(), msgs, ai.ModelRequestParams{AllowText: true}); err != nil {
		t.Fatal(err)
	}
	if gotBody["messages"].([]any)[0].(map[string]any)["role"] != "system" {
		t.Fatalf("unexpected messages %v", gotBody["messages"])
	}

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{"model":"o1-mini","choices":[{"message":{"content":"ok"}}]}`))
	}))
	defer server.Close()
	o1 := openai.NewModel("o1-mini", openai.WithBaseURL(server.URL), openai.WithHTTPClient(server.Client()))
	if _, err := o1.Request(t.Context(), msgs, ai.ModelRequestParams{Instructions: "instructions"}); err != nil {
		t.Fatal(err)
	}
	messages := gotBody["messages"].([]any)
	if messages[0].(map[string]any)["role"] != "user" || messages[1].(map[string]any)["role"] != "user" {
		t.Fatalf("unexpected o1-mini instruction roles: %#v", messages)
	}
}

func TestInvalidBaseURL(t *testing.T) {
	model := openai.NewModel("gpt-5", openai.WithBaseURL("http://[::1"))
	if _, err := model.Request(t.Context(), nil, ai.ModelRequestParams{AllowText: true}); err == nil {
		t.Fatal("expected URL error")
	}
}

func TestMultimodalUserPrompt(t *testing.T) {
	var gotBody map[string]any
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{"model":"gpt-5","created":0,"choices":[{"message":{"role":"assistant","content":"a cat"}}],"usage":{}}`))
	})
	msgs := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Contents: []ai.UserContent{
		ai.TextContent{Text: "what is this?"},
		ai.ImageURL{URL: "https://example.com/cat.png", VendorMetadata: map[string]any{"detail": "low"}},
		ai.BinaryContent{
			Data: []byte("hi"), MediaType: "image/png", VendorMetadata: map[string]any{"detail": "high"},
		},
	}}}}}
	if _, err := model.Request(t.Context(), msgs, ai.ModelRequestParams{AllowText: true}); err != nil {
		t.Fatal(err)
	}
	parts := gotBody["messages"].([]any)[0].(map[string]any)["content"].([]any)
	if len(parts) != 3 {
		t.Fatalf("unexpected parts %v", parts)
	}
	if parts[0].(map[string]any)["type"] != "text" {
		t.Fatalf("unexpected first part %v", parts[0])
	}
	if parts[1].(map[string]any)["image_url"].(map[string]any)["url"] != "https://example.com/cat.png" ||
		parts[1].(map[string]any)["image_url"].(map[string]any)["detail"] != "low" {
		t.Fatalf("unexpected image part %v", parts[1])
	}
	dataURL := parts[2].(map[string]any)["image_url"].(map[string]any)["url"].(string)
	if dataURL != "data:image/png;base64,aGk=" ||
		parts[2].(map[string]any)["image_url"].(map[string]any)["detail"] != "high" {
		t.Fatalf("unexpected data URL %q", dataURL)
	}
}

func TestChatFileContent(t *testing.T) {
	fileServer := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
		switch request.URL.Path {
		case "/audio":
			response.Header().Set("Content-Type", "audio/mpeg")
		case "/document.pdf":
			response.Header().Set("Content-Type", "application/pdf")
		case "/text.txt":
			response.Header().Set("Content-Type", "text/plain")
		case "/image":
			response.Header().Set("Content-Type", "image/png")
		default:
			response.Header().Set("Content-Type", "application/octet-stream")
		}
		_, _ = response.Write([]byte("file"))
	}))
	defer fileServer.Close()
	var body map[string]any
	model := newServer(t, func(response http.ResponseWriter, request *http.Request) {
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		_, _ = response.Write([]byte(`{"choices":[{"message":{"content":"done"}}]}`))
	})
	textURL := fileServer.URL + "/text.txt"
	textIdentifier := (ai.DocumentURL{URL: textURL}).ResolvedIdentifier()
	messages := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Contents: []ai.UserContent{
		ai.AudioURL{URL: fileServer.URL + "/audio", ForceDownload: ai.FileDownloadAllowLocal},
		ai.DocumentURL{URL: fileServer.URL + "/document.pdf", ForceDownload: ai.FileDownloadAllowLocal},
		ai.DocumentURL{URL: textURL, ForceDownload: ai.FileDownloadAllowLocal},
		ai.ImageURL{URL: fileServer.URL + "/image", ForceDownload: ai.FileDownloadAllowLocal},
		ai.BinaryContent{Data: []byte("audio"), MediaType: "audio/wav"},
		ai.BinaryContent{Data: []byte("document"), MediaType: "application/pdf"},
		ai.BinaryContent{Data: []byte("config"), MediaType: "text/plain", Identifier: "config"},
		ai.BinaryContent{Data: []byte("name = \"demo\""), MediaType: "application/toml", Identifier: "project"},
		ai.UploadedFile{FileID: "file-report", ProviderName: "openai", MediaType: "application/pdf"},
		ai.BinaryContent{Data: []byte("x"), MediaType: "application/json; charset=utf-8", Identifier: "j"},
		ai.BinaryContent{Data: []byte("a: 1"), MediaType: "application/openapi+yaml; version=3.1", Identifier: "y"},
	}}}}}
	if _, err := model.Request(t.Context(), messages, ai.ModelRequestParams{}); err != nil {
		t.Fatal(err)
	}
	parts := body["messages"].([]any)[0].(map[string]any)["content"].([]any)
	if parts[10].(map[string]any)["text"] !=
		"-----BEGIN FILE id=\"y\" type=\"application/openapi+yaml; version=3.1\"-----\na: 1\n-----END FILE id=\"y\"-----" {
		t.Fatalf("+yaml media type was not inlined as text: %#v", parts[10])
	}
	if parts[9].(map[string]any)["type"] != "text" || parts[9].(map[string]any)["text"] !=
		"-----BEGIN FILE id=\"j\" type=\"application/json; charset=utf-8\"-----\nx\n-----END FILE id=\"j\"-----" {
		t.Fatalf("parameterized JSON media type was not inlined as text: %#v", parts[9])
	}
	if parts[0].(map[string]any)["input_audio"].(map[string]any)["data"] != "ZmlsZQ==" ||
		parts[0].(map[string]any)["input_audio"].(map[string]any)["format"] != "mp3" ||
		parts[1].(map[string]any)["file"].(map[string]any)["file_data"] !=
			"data:application/pdf;base64,ZmlsZQ==" ||
		parts[1].(map[string]any)["file"].(map[string]any)["filename"] != "filename.pdf" ||
		parts[2].(map[string]any)["text"] !=
			"-----BEGIN FILE id=\""+textIdentifier+"\" type=\"text/plain\"-----\nfile\n-----END FILE id=\""+
				textIdentifier+"\"-----" ||
		parts[3].(map[string]any)["image_url"].(map[string]any)["url"] != "data:image/png;base64,ZmlsZQ==" ||
		parts[4].(map[string]any)["input_audio"].(map[string]any)["format"] != "wav" ||
		parts[5].(map[string]any)["file"].(map[string]any)["filename"] != "filename.pdf" ||
		parts[6].(map[string]any)["text"] !=
			"-----BEGIN FILE id=\"config\" type=\"text/plain\"-----\nconfig\n-----END FILE id=\"config\"-----" ||
		parts[7].(map[string]any)["text"] !=
			"-----BEGIN FILE id=\"project\" type=\"application/toml\"-----\nname = \"demo\"\n"+
				"-----END FILE id=\"project\"-----" ||
		parts[8].(map[string]any)["file"].(map[string]any)["file_id"] != "file-report" {
		t.Fatalf("unexpected Chat file content: %#v", parts)
	}
}

func TestChatFileContentCompatibility(t *testing.T) {
	contentServer := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
		switch request.URL.Path {
		case "/audio.ogg":
			response.Header().Set("Content-Type", "audio/ogg")
		case "/unknown.bin":
			response.Header().Set("Content-Type", "application/unknown")
		default:
			response.Header().Set("Content-Type", "application/octet-stream")
		}
		_, _ = response.Write([]byte("content"))
	}))
	defer contentServer.Close()
	var bodies []map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		bodies = append(bodies, body)
		_, _ = response.Write([]byte(`{"choices":[{"message":{"content":"done"}}]}`))
	}))
	defer server.Close()
	model := openai.NewModel(
		"compatible",
		openai.WithBaseURL(server.URL),
		openai.WithHTTPClient(server.Client()),
		openai.WithChatCompatibility(openai.ChatCompatibility{
			FileURLInput: true, AudioInputDataURI: true,
		}),
	)
	messages := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Contents: []ai.UserContent{
		ai.DocumentURL{URL: "https://example.com/report.pdf"},
		ai.BinaryContent{Data: []byte("audio"), MediaType: "audio/mpeg"},
	}}}}}
	if _, err := model.Request(t.Context(), messages, ai.ModelRequestParams{}); err != nil {
		t.Fatal(err)
	}
	parts := bodies[0]["messages"].([]any)[0].(map[string]any)["content"].([]any)
	if parts[0].(map[string]any)["file"].(map[string]any)["file_data"] != "https://example.com/report.pdf" ||
		parts[1].(map[string]any)["input_audio"].(map[string]any)["data"] !=
			"data:audio/mpeg;base64,YXVkaW8=" {
		t.Fatalf("unexpected compatible file content: %#v", parts)
	}

	disabled := openai.NewModel(
		"compatible", openai.WithBaseURL(server.URL), openai.WithHTTPClient(server.Client()),
		openai.WithChatDocumentInput(false),
	)
	enabled := openai.NewModel(
		"compatible", openai.WithBaseURL(server.URL), openai.WithHTTPClient(server.Client()),
	)
	for _, test := range []struct {
		name    string
		model   *openai.Model
		content ai.UserContent
	}{
		{name: "document disabled", model: disabled, content: ai.BinaryContent{
			Data: []byte("pdf"), MediaType: "application/pdf",
		}},
		{name: "unsupported audio", model: enabled, content: ai.BinaryContent{
			Data: []byte("audio"), MediaType: "audio/ogg",
		}},
		{name: "unsupported file", model: enabled, content: ai.BinaryContent{
			Data: []byte("data"), MediaType: "application/unknown",
		}},
		{name: "foreign uploaded file", model: enabled, content: ai.UploadedFile{
			FileID: "file", ProviderName: "anthropic", MediaType: "application/pdf",
		}},
		{name: "uploaded image", model: enabled, content: ai.UploadedFile{
			FileID: "file", ProviderName: "openai", MediaType: "image/png",
		}},
		{name: "invalid image mode", model: enabled, content: ai.ImageURL{
			URL: "https://example.com/image.png", ForceDownload: "invalid",
		}},
		{name: "blocked image", model: enabled, content: ai.ImageURL{
			URL: "http://127.0.0.1/image.png", ForceDownload: ai.FileDownloadSafe,
		}},
		{name: "blocked audio", model: enabled, content: ai.AudioURL{
			URL: "http://127.0.0.1/audio.mp3",
		}},
		{name: "invalid audio mode", model: enabled, content: ai.AudioURL{
			URL: "https://example.com/audio.mp3", ForceDownload: "invalid",
		}},
		{name: "unsupported downloaded audio", model: enabled, content: ai.AudioURL{
			URL: contentServer.URL + "/audio.ogg", ForceDownload: ai.FileDownloadAllowLocal,
		}},
		{name: "unknown document media", model: enabled, content: ai.DocumentURL{
			URL: "https://example.com/report",
		}},
		{name: "invalid document mode", model: enabled, content: ai.DocumentURL{
			URL: "https://example.com/report.pdf", ForceDownload: "invalid",
		}},
		{name: "blocked document", model: enabled, content: ai.DocumentURL{
			URL: "http://127.0.0.1/report.pdf", ForceDownload: ai.FileDownloadSafe,
		}},
		{name: "unsupported downloaded document", model: enabled, content: ai.DocumentURL{
			URL: contentServer.URL + "/unknown.bin", MediaType: "application/pdf",
			ForceDownload: ai.FileDownloadAllowLocal,
		}},
		{name: "unsupported direct document", model: model, content: ai.DocumentURL{
			URL: "https://example.com/report.json",
		}},
	} {
		t.Run(test.name, func(t *testing.T) {
			_, err := test.model.Request(t.Context(), []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
				ai.UserPromptPart{Contents: []ai.UserContent{test.content}},
			}}}, ai.ModelRequestParams{})
			if err == nil {
				t.Fatal("unsupported Chat file content succeeded")
			}
		})
	}
}

func TestMultimodalUnknownContent(t *testing.T) {
	model := newServer(t, func(w http.ResponseWriter, _ *http.Request) { _, _ = w.Write([]byte(`{}`)) })
	msgs := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Contents: []ai.UserContent{nil}}}}}
	if _, err := model.Request(t.Context(), msgs, ai.ModelRequestParams{}); err == nil {
		t.Fatal("expected error for unknown content type")
	}
}

func TestNativeJSONOutputMode(t *testing.T) {
	var gotBody map[string]any
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{"model":"gpt-5","created":0,"choices":[{"message":{"role":"assistant","content":"{}"}}],"usage":{}}`))
	})
	params := ai.ModelRequestParams{
		AllowText:    true,
		OutputSchema: map[string]any{"type": "object"},
	}
	if _, err := model.Request(t.Context(), nil, params); err != nil {
		t.Fatal(err)
	}
	format := gotBody["response_format"].(map[string]any)
	if format["type"] != "json_schema" {
		t.Fatalf("unexpected response format %v", format)
	}
	js := format["json_schema"].(map[string]any)
	if js["name"] != "final_result" || js["strict"] != true {
		t.Fatalf("unexpected json_schema %v", js)
	}
	params.OutputMode = ai.OutputModePrompted
	gotBody = nil
	if _, err := model.Request(t.Context(), nil, params); err != nil {
		t.Fatal(err)
	}
	if gotBody["response_format"] != nil {
		t.Fatalf("prompted output enabled native response format: %+v", gotBody)
	}
}

func TestStrictToolDefinition(t *testing.T) {
	var gotBody map[string]any
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Error(err)
		}
		_, _ = w.Write([]byte(`{"model":"gpt-5","created":0,"choices":[{"message":{"role":"assistant","content":"ok"}}],"usage":{}}`))
	})
	strict := true
	params := ai.ModelRequestParams{AllowText: true, Tools: []ai.ToolDefinition{{
		Name: "search", Schema: map[string]any{"type": "object"}, Strict: &strict,
	}}}
	if _, err := model.Request(t.Context(), nil, params); err != nil {
		t.Fatal(err)
	}
	function := gotBody["tools"].([]any)[0].(map[string]any)["function"].(map[string]any)
	if function["strict"] != true {
		t.Fatalf("strict flag not sent: %v", function)
	}
}

func TestParallelToolCallsSetting(t *testing.T) {
	var bodies []map[string]any
	model := newServer(t, func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		bodies = append(bodies, body)
		_, _ = w.Write([]byte(`{"model":"gpt-5","choices":[{"message":{"role":"assistant","content":"ok"}}],"usage":{}}`))
	})
	disabled := false
	params := ai.ModelRequestParams{
		AllowText: true,
		Tools:     []ai.ToolDefinition{{Name: "work", Schema: map[string]any{"type": "object"}}},
		Settings:  ai.ModelSettings{ParallelToolCalls: &disabled},
	}
	if _, err := model.Request(t.Context(), nil, params); err != nil {
		t.Fatal(err)
	}
	enabled := true
	params.Tools = nil
	params.Settings.ParallelToolCalls = &enabled
	if _, err := model.Request(t.Context(), nil, params); err != nil {
		t.Fatal(err)
	}
	if bodies[0]["parallel_tool_calls"] != false {
		t.Fatalf("parallel setting not forwarded: %v", bodies[0])
	}
	if _, exists := bodies[1]["parallel_tool_calls"]; exists {
		t.Fatalf("parallel setting sent without tools: %v", bodies[1])
	}
}

func TestTextVerbosity(t *testing.T) {
	var bodies []map[string]any
	record := func(response http.ResponseWriter, request *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		bodies = append(bodies, body)
		if strings.HasSuffix(request.URL.Path, "/responses") {
			_, _ = response.Write([]byte(`{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"{}"}]}]}`))
			return
		}
		_, _ = response.Write([]byte(`{"model":"gpt-5","choices":[{"message":{"content":"4"}}]}`))
	}
	chat := newServer(t, record)
	responses := newResponsesServer(t, record)
	low, err := (openai.Settings{TextVerbosity: openai.TextVerbosityLow}).Build()
	if err != nil {
		t.Fatal(err)
	}
	native := ai.ModelRequestParams{
		Settings: low, OutputSchema: map[string]any{"type": "object"}, OutputMode: ai.OutputModeNative,
	}
	for _, request := range []func() error{
		func() error {
			_, err := chat.Request(t.Context(), nil, ai.ModelRequestParams{Settings: low})
			return err
		},
		func() error { _, err := chat.Request(t.Context(), nil, ai.ModelRequestParams{}); return err },
		func() error {
			_, err := responses.Request(t.Context(), nil, ai.ModelRequestParams{Settings: low})
			return err
		},
		func() error { _, err := responses.Request(t.Context(), nil, native); return err },
	} {
		if err := request(); err != nil {
			t.Fatal(err)
		}
	}
	if bodies[0]["verbosity"] != "low" || bodies[1]["verbosity"] != nil || bodies[0]["openai_text_verbosity"] != nil {
		t.Fatalf("unexpected Chat verbosity: %#v %#v", bodies[0], bodies[1])
	}
	if text := bodies[2]["text"].(map[string]any); text["verbosity"] != "low" || text["format"] != nil {
		t.Fatalf("unexpected Responses text: %#v", text)
	}
	if text := bodies[3]["text"].(map[string]any); text["verbosity"] != "low" || text["format"] == nil {
		t.Fatalf("unexpected Responses output text: %#v", text)
	}

	if _, err := (openai.Settings{TextVerbosity: "loud"}).Build(); err == nil ||
		!strings.Contains(err.Error(), `invalid text verbosity "loud"`) {
		t.Fatalf("unexpected invalid verbosity error: %v", err)
	}
	reserved := openai.Settings{Common: ai.ModelSettings{ExtraBody: map[string]any{"openai_text_verbosity": "low"}}}
	if _, err := reserved.Build(); err == nil || !strings.Contains(err.Error(), "reserved") {
		t.Fatalf("unexpected reserved verbosity error: %v", err)
	}
	for _, value := range []any{"low", openai.TextVerbosity("loud")} {
		params := ai.ModelRequestParams{Settings: ai.ModelSettings{
			ExtraBody: map[string]any{"openai_text_verbosity": value},
		}}
		if _, err := chat.Request(t.Context(), nil, params); err == nil || !strings.Contains(err.Error(), "verbosity") {
			t.Fatalf("unexpected Chat verbosity error for %v: %v", value, err)
		}
		if _, err := responses.Request(t.Context(), nil, params); err == nil ||
			!strings.Contains(err.Error(), "verbosity") {
			t.Fatalf("unexpected Responses verbosity error for %v: %v", value, err)
		}
	}
}

func TestChatToolCallExtraContent(t *testing.T) {
	signature := map[string]any{"google": map[string]any{"thought_signature": "c2lnbmF0dXJl"}}
	calls := `[{"extra_content":{"google":{"thought_signature":"c2lnbmF0dXJl"}},` +
		`"function":{"arguments":"{\"city\":\"Taipei\"}","name":"get_weather"},"id":"call_1","type":"function"},` +
		`{"extra_content":{},"function":{"arguments":"{\"city\":\"Kaohsiung\"}","name":"get_weather"},` +
		`"id":"call_2","type":"function"}]`
	var bodies []map[string]any
	model := newServer(t, func(w http.ResponseWriter, request *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		bodies = append(bodies, body)
		if body["stream"] != true {
			_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","tool_calls":` + calls + `},"finish_reason":"tool_calls"}]}`))
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		var parsed []map[string]any
		if err := json.Unmarshal([]byte(calls), &parsed); err != nil {
			t.Error(err)
		}
		parsed[1]["function"].(map[string]any)["arguments"] = `{"city":`
		for _, call := range parsed {
			chunk, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{
				"delta": map[string]any{"role": "assistant", "tool_calls": []any{call}},
			}}})
			_, _ = w.Write([]byte("data: " + string(chunk) + "\n\n"))
		}
		_, _ = w.Write([]byte(`data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"\"Kaohsiung\"}"}}]},` +
			`"finish_reason":"tool_calls"}]}` + "\n\n" + "data: [DONE]\n\n"))
	})
	prompt := ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "Weather in Taipei and Kaohsiung?"}}}
	static, err := model.Request(t.Context(), []ai.ModelMessage{prompt}, ai.ModelRequestParams{})
	if err != nil {
		t.Fatal(err)
	}
	events, err := model.StreamRequest(t.Context(), []ai.ModelMessage{prompt}, ai.ModelRequestParams{})
	if err != nil {
		t.Fatal(err)
	}
	streamed, err := ai.CollectModelStream(events, ai.ModelRequestParams{})
	if err != nil {
		t.Fatal(err)
	}
	for _, response := range []*ai.ModelResponse{static, streamed} {
		calls := response.ToolCalls()
		if len(calls) != 2 || calls[1].ToolCallID != "call_2" || string(calls[1].Args) != `{"city":"Kaohsiung"}` ||
			calls[1].ProviderDetails != nil {
			t.Fatalf("unexpected tool calls: %#v", calls)
		}
		if got, _ := json.Marshal(calls[0].ProviderDetails); string(got) != `{"extra_content":{"google":{"thought_signature":"c2lnbmF0dXJl"}}}` {
			t.Fatalf("unexpected tool call provider details: %s", got)
		}
		if _, err := model.Request(t.Context(), []ai.ModelMessage{prompt, *response}, ai.ModelRequestParams{}); err != nil {
			t.Fatal(err)
		}
		replayed := bodies[len(bodies)-1]["messages"].([]any)[1].(map[string]any)["tool_calls"].([]any)
		if got, _ := json.Marshal(replayed[0].(map[string]any)["extra_content"]); string(got) != `{"google":{"thought_signature":"c2lnbmF0dXJl"}}` {
			t.Fatalf("thought signature was not replayed: %#v", replayed)
		}
		if _, exists := replayed[1].(map[string]any)["extra_content"]; exists {
			t.Fatalf("unsigned call gained extra content: %#v", replayed)
		}
	}

	other := ai.ModelResponse{ProviderName: "litellm", Parts: []ai.ResponsePart{ai.ToolCallPart{
		ToolName: "get_weather", Args: json.RawMessage(`{"city":"Taipei"}`), ToolCallID: "call_1",
		ProviderName: "litellm", ProviderDetails: map[string]any{"extra_content": signature},
	}}}
	if _, err := model.Request(t.Context(), []ai.ModelMessage{prompt, other}, ai.ModelRequestParams{}); err != nil {
		t.Fatal(err)
	}
	replayed := bodies[len(bodies)-1]["messages"].([]any)[1].(map[string]any)["tool_calls"].([]any)
	if _, exists := replayed[0].(map[string]any)["extra_content"]; exists {
		t.Fatalf("another provider's extra content was sent: %#v", replayed)
	}
}

func TestChatBackfillsThinkingFieldOnCurrentTurnToolCalls(t *testing.T) {
	var body map[string]any
	model := openai.NewModel("deepseek-v4-flash",
		openai.WithBaseURL(newHTTPServer(t, openAIRequestRecorder(t, &body)).URL),
		openai.WithChatCompatibility(openai.ChatCompatibility{ReasoningFallback: true}),
	)
	call := func(id, city string) ai.ToolCallPart {
		return ai.ToolCallPart{ToolName: "get_weather", Args: json.RawMessage(`{"city":"` + city + `"}`), ToolCallID: id}
	}
	weather := []ai.ModelMessage{
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "Weather in Paris and then London?"}}},
		ai.ModelResponse{ProviderName: "openai", Parts: []ai.ResponsePart{
			ai.ThinkingPart{Content: "Check Paris first.", ID: "reasoning_content", ProviderName: "openai"},
			call("call_1", "Paris"),
		}},
		ai.ModelRequest{Parts: []ai.RequestPart{ai.ToolReturnPart{ToolName: "get_weather", Content: "sunny", ToolCallID: "call_1"}}},
		ai.ModelResponse{ProviderName: "other", Parts: []ai.ResponsePart{call("call_2", "London")}},
		ai.ModelRequest{Parts: []ai.RequestPart{ai.ToolReturnPart{ToolName: "get_weather", Content: "rainy", ToolCallID: "call_2"}}},
	}
	for _, test := range []struct {
		name    string
		history []ai.ModelMessage
		want    string
	}{
		{name: "current turn", history: weather, want: `["Check Paris first.",""]`},
		{name: "earlier turn", history: append(slices.Clone(weather),
			ai.ModelResponse{ProviderName: "openai", Parts: []ai.ResponsePart{
				ai.ThinkingPart{Content: "Both done.", ID: "reasoning_content", ProviderName: "openai"},
				ai.TextPart{Content: "Paris is sunny and London is rainy."},
			}},
			ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "Which city should I visit?"}}},
		), want: `["Check Paris first.",null,"Both done."]`},
		{name: "two fields", history: append(slices.Clone(weather[:4]), ai.ModelResponse{
			ProviderName: "openai", Parts: []ai.ResponsePart{
				ai.ThinkingPart{Content: "Check Rome.", ID: "reasoning", ProviderName: "openai"}, call("call_3", "Rome"),
			},
		}), want: `["Check Paris first.",null,null]`},
	} {
		t.Run(test.name, func(t *testing.T) {
			if _, err := model.Request(t.Context(), test.history, ai.ModelRequestParams{}); err != nil {
				t.Fatal(err)
			}
			var sent []any
			for _, message := range body["messages"].([]any) {
				if message := message.(map[string]any); message["role"] == "assistant" {
					sent = append(sent, message["reasoning_content"])
				}
			}
			if got, _ := json.Marshal(sent); string(got) != test.want {
				t.Fatalf("unexpected reasoning_content: got %s want %s", got, test.want)
			}
		})
	}
}

func TestChatAcceptsListContent(t *testing.T) {
	model := newOpenAIServer(t, func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		if body["stream"] == true {
			_, _ = w.Write([]byte(`data: {"choices":[{"delta":{"content":[{"type":"text","text":"Hel"}]}}]}` + "\n\n" +
				`data: {"choices":[{"delta":{"content":null},"finish_reason":"stop"}]}` + "\n\n" +
				`data: {"choices":[{"delta":{"content":["lo"]}}]}` + "\n\ndata: [DONE]\n\n"))
			return
		}
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":[{"type":"text","text":"Paris "},` +
			`{"type":"reference","reference_ids":[1]},"is sunny"]},"finish_reason":"stop"}],"usage":{}}`))
	})
	response, err := model.Request(t.Context(), nil, ai.ModelRequestParams{})
	if err != nil {
		t.Fatal(err)
	}
	if text := response.Parts[0].(ai.TextPart).Content; text != "Paris is sunny" {
		t.Fatalf("unexpected text: %q", text)
	}
	stream, err := model.StreamRequest(t.Context(), nil, ai.ModelRequestParams{})
	if err != nil {
		t.Fatal(err)
	}
	streamed, err := ai.CollectModelStream(stream, ai.ModelRequestParams{})
	if err != nil {
		t.Fatal(err)
	}
	if text := streamed.Parts[0].(ai.TextPart).Content; text != "Hello" {
		t.Fatalf("unexpected streamed text: %q", text)
	}
	stream, err = newOpenAIServer(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`data: {"choices":[{"delta":{"content":7}}]}` + "\n\ndata: [DONE]\n\n"))
	}).StreamRequest(t.Context(), nil, ai.ModelRequestParams{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ai.CollectModelStream(stream, ai.ModelRequestParams{}); err == nil {
		t.Fatal("expected a decode error for non-text content")
	}
}

func TestChatSendsReasoningContentOnToolCallsWhenRequestReasons(t *testing.T) {
	var body map[string]any
	history := []ai.ModelMessage{
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "Weather?"}}},
		ai.ModelResponse{Parts: []ai.ResponsePart{ai.ToolCallPart{ToolName: "weather", Args: json.RawMessage(`{}`), ToolCallID: "a"}}},
		ai.ModelRequest{Parts: []ai.RequestPart{ai.ToolReturnPart{ToolName: "weather", Content: "sunny", ToolCallID: "a"}}},
	}
	for name, test := range map[string]struct {
		compatibility openai.ChatCompatibility
		thinking      *ai.ThinkingSettings
		want          any
	}{
		"explicit effort":      {compatibility: openai.ChatCompatibility{ReasoningContentOnToolCalls: true}, thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelHigh}, want: ""},
		"reasons by default":   {compatibility: openai.ChatCompatibility{ReasoningContentOnToolCalls: true, ReasoningEnabledByDefault: true}, want: ""},
		"no reasoning":         {compatibility: openai.ChatCompatibility{ReasoningContentOnToolCalls: true}},
		"disabled reasoning":   {compatibility: openai.ChatCompatibility{ReasoningContentOnToolCalls: true, ReasoningEnabledByDefault: true}, thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelDisabled}},
		"compatibility not on": {thinking: &ai.ThinkingSettings{Level: ai.ThinkingLevelHigh}},
	} {
		t.Run(name, func(t *testing.T) {
			model := newOpenAIServer(t, openAIRequestRecorder(t, &body), openai.WithChatCompatibility(test.compatibility))
			if _, err := model.Request(t.Context(), history, ai.ModelRequestParams{Settings: ai.ModelSettings{Thinking: test.thinking}}); err != nil {
				t.Fatal(err)
			}
			if got := body["messages"].([]any)[1].(map[string]any)["reasoning_content"]; got != test.want {
				t.Fatalf("reasoning_content = %#v, want %#v", got, test.want)
			}
		})
	}
}

func TestResponsesDeveloperSystemPrompts(t *testing.T) {
	var body map[string]any
	model := newResponsesServerWithOptions(t, func(response http.ResponseWriter, request *http.Request) {
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		_, _ = response.Write([]byte(`{"id":"response","status":"completed","output":[]}`))
	}, openai.WithChatCompatibility(openai.ChatCompatibility{DeveloperSystemPrompts: true}))
	_, err := model.Request(t.Context(), []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
		ai.SystemPromptPart{Content: "Be brief."}, ai.UserPromptPart{Content: "Hi"},
	}}}, ai.ModelRequestParams{})
	if err != nil {
		t.Fatal(err)
	}
	if role := body["input"].([]any)[0].(map[string]any)["role"]; role != "developer" {
		t.Fatalf("system prompt role = %v", role)
	}
}

func TestMidConversationSystemPromptDefaults(t *testing.T) {
	var body map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
		body = nil
		if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		if request.URL.Path == "/responses" {
			_, _ = response.Write([]byte(`{"id":"response","status":"completed","output":[]}`))
			return
		}
		_, _ = response.Write([]byte(`{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`))
	}))
	defer server.Close()
	history := []ai.ModelMessage{
		ai.ModelRequest{Parts: []ai.RequestPart{ai.SystemPromptPart{Content: "standing"}, ai.UserPromptPart{Content: "hi"}}},
		ai.ModelResponse{Parts: []ai.ResponsePart{ai.TextPart{Content: "hello"}}},
		ai.ModelRequest{Parts: []ai.RequestPart{ai.SystemPromptPart{Content: "later"}}},
	}
	compatible := openai.WithProvider(openai.ProviderConfig{
		Name: "nim", BaseURL: server.URL, APIKey: "k", HTTPClient: server.Client(),
	})
	official := []openai.Option{openai.WithAPIKey("k"), openai.WithBaseURL(server.URL), openai.WithHTTPClient(server.Client())}

	tests := []struct {
		name        string
		model       ai.Model
		key         string
		wantRole    string
		wantContent string
		wantLeading int
	}{
		{
			name:        "openai chat keeps native system role",
			model:       openai.NewModel("gpt-4.1-mini", official...),
			key:         "messages",
			wantRole:    "system",
			wantContent: "later",
			wantLeading: 2,
		},
		{
			name:        "openai responses keeps native system role",
			model:       openai.NewResponsesModel("gpt-6.1-terra", official...),
			key:         "input",
			wantRole:    "system",
			wantContent: "later",
		},
		{
			name:        "compatible chat renders system block by default",
			model:       openai.NewModel("mistralai/mistral-large-4", compatible),
			key:         "messages",
			wantRole:    "user",
			wantContent: "<system>later</system>",
			wantLeading: 2,
		},
		{
			name:        "compatible responses renders system block by default",
			model:       openai.NewResponsesModel("mistralai/mistral-large-4", compatible),
			key:         "input",
			wantRole:    "user",
			wantContent: "<system>later</system>",
		},
		{
			name:        "compatible chat opts into native system role",
			model:       openai.NewModel("mistralai/mistral-large-4", compatible, openai.WithInlineSystemPrompts(true)),
			key:         "messages",
			wantRole:    "system",
			wantContent: "later",
			wantLeading: 2,
		},
		{
			name:        "openai gpt-oss merges leading and renders system block",
			model:       openai.NewModel("gpt-oss-120b", official...),
			key:         "messages",
			wantRole:    "user",
			wantContent: "<system>later</system>",
			wantLeading: 1,
		},
		{
			name:        "compatible gpt-oss merges leading and renders system block",
			model:       openai.NewModel("openai/gpt-oss-120b", compatible),
			key:         "messages",
			wantRole:    "user",
			wantContent: "<system>later</system>",
			wantLeading: 1,
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if _, err := test.model.Request(t.Context(), history, ai.ModelRequestParams{Instructions: "inst"}); err != nil {
				t.Fatal(err)
			}
			items := body[test.key].([]any)
			last := items[len(items)-1].(map[string]any)
			if last["role"] != test.wantRole || last["content"] != test.wantContent {
				t.Fatalf("last item = %#v, want role=%q content=%q", last, test.wantRole, test.wantContent)
			}
			if test.wantLeading > 0 {
				leading := 0
				for _, item := range items {
					if item.(map[string]any)["role"] != "system" {
						break
					}
					leading++
				}
				if leading != test.wantLeading {
					t.Fatalf("leading system messages = %d, want %d (%#v)", leading, test.wantLeading, items)
				}
			}
		})
	}
}
