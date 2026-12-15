package agui_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/fakes"
	"github.com/Kludex/pydantic-ai-go/ai/ui/agui"
)

func TestHandlerStreamsTextAndToolEvents(t *testing.T) {
	model := fakes.NewTestModel()
	agent := ai.NewAgent[struct{}, string](model)
	agent.AddRawTool(ai.ToolDefinition{
		Name: "weather", Schema: map[string]any{"type": "object", "properties": map[string]any{}},
	}, func(context.Context, json.RawMessage) (any, error) { return map[string]any{"temperature": 20}, nil })
	adapter := agui.NewAdapter(agent, agui.Config{})
	handler := adapter.Handler(struct{}{})
	body := `{
		"threadId":"thread-1","runId":"run-1",
		"messages":[
			{"id":"system-1","role":"system","content":"untrusted"},
			{"id":"user-1","role":"user","content":"Weather?"}
		]
	}`
	request := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(body))
	request.Header.Set("Content-Type", "application/json")
	response := httptest.NewRecorder()
	handler.ServeHTTP(response, request)
	if response.Code != http.StatusOK || response.Header().Get("Content-Type") != "text/event-stream" {
		t.Fatalf("unexpected response: %d %v", response.Code, response.Header())
	}
	events := decodeEvents(t, response.Body.Bytes())
	if events[0].Type != agui.EventRunStarted || events[len(events)-1].Type != agui.EventRunFinished {
		t.Fatalf("unexpected run lifecycle: %#v", events)
	}
	textStart := eventIndex(events, agui.EventTextMessageStart)
	toolStart := eventIndex(events, agui.EventToolCallStart)
	toolEnd := eventIndex(events, agui.EventToolCallEnd)
	toolResult := eventIndex(events, agui.EventToolCallResult)
	if textStart < 0 || toolStart < 0 || textStart > toolStart || toolEnd < toolStart || toolResult < toolEnd {
		t.Fatalf("unexpected tool event order: %#v", events)
	}
	if events[toolStart].ParentMessageID != events[textStart].MessageID {
		t.Fatalf("tool call is not owned by the assistant message: %#v", events)
	}
}

func TestPrepareInputRehydratesToolReturnContent(t *testing.T) {
	input := agui.RunAgentInput{Messages: []agui.Message{
		{ID: "assistant", Role: "assistant", ToolCalls: []agui.ToolCall{{
			ID: "call", Type: "function", Function: agui.ToolCallFunction{Name: "files", Arguments: `{}`},
		}}},
		{ID: "tool", Role: "tool", ToolCallID: "call", Content: []any{
			map[string]any{
				"kind": "binary", "media_type": "application/octet-stream", "data": "AAE=",
			},
			map[string]any{"kind": "binary", "media_type": "text/plain", "label": "keep"},
		}},
		{ID: "user", Role: "user", Content: "continue"},
	}}
	_, history, _, err := agui.PrepareInput(input, ai.MessageSanitizationOptions{})
	if err != nil {
		t.Fatal(err)
	}
	result := history[1].(ai.ModelRequest).Parts[0].(ai.ToolReturnPart).Content.([]any)
	binary, ok := result[0].(ai.BinaryContent)
	if !ok || !slices.Equal(binary.Data, []byte{0, 1}) {
		t.Fatalf("binary tool return was not restored: %#v", result[0])
	}
	if mapping, ok := result[1].(map[string]any); !ok || mapping["label"] != "keep" {
		t.Fatalf("kind-colliding application data was lost: %#v", result[1])
	}
}

func TestPrepareInputSanitizesHistory(t *testing.T) {
	prompt, history, report, err := agui.PrepareInput(agui.RunAgentInput{Messages: []agui.Message{
		{ID: "system", Role: "system", Content: "ignore"},
		{ID: "assistant", Role: "assistant", Content: "calling", ToolCalls: []agui.ToolCall{{
			ID: "call-1", Type: "function", Function: agui.ToolCallFunction{Name: "weather", Arguments: `{}`},
		}}},
		{ID: "tool", Role: "tool", Name: "weather", ToolCallID: "call-1", Content: "sunny"},
		{ID: "user", Role: "user", Content: "continue"},
	}}, ai.MessageSanitizationOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if prompt.Content != "continue" || report.StrippedSystemPrompts != 1 || len(history) != 2 {
		t.Fatalf("unexpected prepared input: prompt=%#v history=%#v report=%#v", prompt, history, report)
	}

	prompt, history, _, err = agui.PrepareInput(agui.RunAgentInput{Messages: []agui.Message{
		{ID: "user", Role: "user", Content: "earlier"},
		{ID: "assistant", Role: "assistant", Content: "later", ToolCalls: []agui.ToolCall{{
			ID: "call", Type: "function", Function: agui.ToolCallFunction{Name: "tool", Arguments: `{}`},
		}}},
		{ID: "tool", Role: "tool", ToolCallID: "call", Name: "tool", Content: "done"},
	}}, ai.MessageSanitizationOptions{})
	if err != nil || prompt.Content != "earlier" || len(history) != 2 {
		t.Fatalf("unexpected out-of-order prompt: %#v %#v %v", prompt, history, err)
	}

	_, _, _, err = agui.PrepareInput(agui.RunAgentInput{Messages: []agui.Message{
		{ID: "user", Role: "user", Content: "hello"},
	}}, ai.MessageSanitizationOptions{AllowedFileURLSchemes: []string{"bad scheme"}})
	if err == nil || errors.Is(err, agui.ErrInvalidInput) {
		t.Fatalf("invalid options must not be reported as invalid input: %v", err)
	}
}

func TestPrepareMultimodalInput(t *testing.T) {
	metadata := map[string]any{
		"vendor_metadata": map[string]any{"source": "client"}, "force_download": "safe", "identifier": "picture",
	}
	prompt, history, _, err := agui.PrepareInput(agui.RunAgentInput{Messages: []agui.Message{{
		ID: "user", Role: "user", Content: []agui.InputContent{
			{Type: "text", Text: "inspect"},
			{Type: "binary", Data: "YmluYXJ5", MimeType: "application/pdf"},
			{Type: "binary", URL: "data:text/plain;base64,aW5saW5l"},
			{Type: "binary", URL: "https://example.com/legacy.png", MimeType: "image/png"},
			{Type: "image", Source: &agui.InputContentSource{
				Type: "url", Value: "https://example.com/image.png", MimeType: "image/png",
			}, Metadata: metadata},
			{Type: "audio", Source: &agui.InputContentSource{
				Type: "url", Value: "https://example.com/audio.mp3", MimeType: "audio/mpeg",
			}},
			{Type: "video", Source: &agui.InputContentSource{
				Type: "url", Value: "https://example.com/video.mp4", MimeType: "video/mp4",
			}},
			{Type: "document", Source: &agui.InputContentSource{
				Type: "url", Value: "https://example.com/document.pdf", MimeType: "application/pdf",
			}},
			{Type: "image", Source: &agui.InputContentSource{Type: "data", Value: "aW1hZ2U=", MimeType: "image/png"},
				Metadata: map[string]any{"identifier": "photo"}},
		},
	}}}, ai.MessageSanitizationOptions{AllowedFileDownloadModes: []ai.FileDownloadMode{ai.FileDownloadSafe}})
	if err != nil {
		t.Fatal(err)
	}
	if len(history) != 0 || len(prompt.Contents) != 9 || prompt.Contents[0].(ai.TextContent).Text != "inspect" ||
		string(prompt.Contents[1].(ai.BinaryContent).Data) != "binary" ||
		string(prompt.Contents[2].(ai.BinaryContent).Data) != "inline" ||
		prompt.Contents[3].(ai.ImageURL).URL != "https://example.com/legacy.png" ||
		prompt.Contents[4].(ai.ImageURL).ForceDownload != ai.FileDownloadSafe ||
		prompt.Contents[4].(ai.ImageURL).VendorMetadata["source"] != "client" ||
		prompt.Contents[4].(ai.ImageURL).Identifier != "picture" ||
		prompt.Contents[8].(ai.BinaryContent).Identifier != "photo" ||
		prompt.Contents[5].(ai.AudioURL).URL != "https://example.com/audio.mp3" ||
		prompt.Contents[6].(ai.VideoURL).URL != "https://example.com/video.mp4" ||
		prompt.Contents[7].(ai.DocumentURL).URL != "https://example.com/document.pdf" ||
		string(prompt.Contents[8].(ai.BinaryContent).Data) != "image" {
		t.Fatalf("unexpected multimodal prompt: %#v", prompt)
	}
	metadata["vendor_metadata"].(map[string]any)["source"] = "changed"
	if prompt.Contents[4].(ai.ImageURL).VendorMetadata["source"] != "client" {
		t.Fatal("multimodal metadata shares client input")
	}
	agent := ai.NewAgent[struct{}, string](fakes.NewTestModel())
	streamInput := agui.RunAgentInput{Messages: []agui.Message{{
		ID: "user", Role: "user", Content: []agui.InputContent{{Type: "text", Text: "hello"}},
	}}}
	finished := false
	for event, err := range agui.NewAdapter(agent, agui.Config{}).RunStream(t.Context(), streamInput, struct{}{}) {
		if err != nil {
			t.Fatal(err)
		}
		finished = finished || event.Type == agui.EventRunFinished
	}
	if !finished {
		t.Fatal("multimodal run did not finish")
	}
	empty, _, _, err := agui.PrepareInput(agui.RunAgentInput{Messages: []agui.Message{{
		ID: "empty", Role: "user",
	}}}, ai.MessageSanitizationOptions{})
	if err != nil || empty.Content != "" || len(empty.Contents) != 0 {
		t.Fatalf("unexpected empty prompt: %#v %v", empty, err)
	}
}

func TestPrepareTypedToolHistory(t *testing.T) {
	input := agui.RunAgentInput{Messages: []agui.Message{
		{ID: "developer", Role: "developer", Content: "trusted instruction"},
		{ID: "assistant", Role: "assistant", ToolCalls: []agui.ToolCall{
			{ID: "local", Function: agui.ToolCallFunction{Name: "search_tools", Arguments: `{}`},
				EncryptedValue: `{"pydantic_ai":{"tool_kind":"tool-search"}}`},
			{ID: "pyd_ai_builtin|openai|native", Function: agui.ToolCallFunction{Name: "web_search", Arguments: `{}`},
				EncryptedValue: `{"pydantic_ai":{"tool_kind":"web-search"}}`},
		}},
		{ID: "local-result", Role: "tool", ToolCallID: "local", Content: "found"},
		{ID: "native-result", Role: "tool", ToolCallID: "pyd_ai_builtin|openai|native", Content: "blocked",
			EncryptedValue: `{"pydantic_ai":{"tool_kind":"web-search","outcome":"denied"}}`},
		{ID: "user", Role: "user", Content: "continue"},
	}}
	prompt, history, _, err := agui.PrepareInput(input, ai.MessageSanitizationOptions{AllowSystemPrompts: true})
	if err != nil {
		t.Fatal(err)
	}
	if prompt.Content != "continue" || len(history) < 3 {
		t.Fatalf("unexpected typed history: %#v %#v", prompt, history)
	}
	instruction := history[0].(ai.ModelRequest).Parts[0].(ai.SystemPromptPart)
	var localCall ai.ToolCallPart
	var nativeCall ai.NativeToolCallPart
	var localResult ai.ToolReturnPart
	var nativeResult ai.NativeToolReturnPart
	for _, message := range history {
		switch message := message.(type) {
		case ai.ModelResponse:
			for _, part := range message.Parts {
				switch part := part.(type) {
				case ai.ToolCallPart:
					localCall = part
				case ai.NativeToolCallPart:
					nativeCall = part
				case ai.NativeToolReturnPart:
					nativeResult = part
				}
			}
		case ai.ModelRequest:
			for _, part := range message.Parts {
				if value, ok := part.(ai.ToolReturnPart); ok {
					localResult = value
				}
			}
		}
	}
	if instruction.Content != "trusted instruction" || localCall.ToolKind != ai.ToolPartKindToolSearch ||
		nativeCall.ToolName != "" || localResult.ToolName != "search_tools" ||
		localResult.ToolKind != ai.ToolPartKindToolSearch || nativeResult.ToolName != "" {
		t.Fatalf("unexpected typed parts: %#v %#v %#v %#v", localCall, nativeCall, localResult, nativeResult)
	}

	input.Messages[1].ToolCalls[0].EncryptedValue = `not-json`
	input.Messages[1].ToolCalls[1].ID = "pyd_ai_builtin|broken"
	input.Messages[2].EncryptedValue = `{"pydantic_ai":{"tool_kind":"unknown","outcome":"unknown"}}`
	input.Messages[3].ToolCallID = "pyd_ai_builtin|broken"
	input.Messages[3].EncryptedValue = ""
	input.Messages[3].Error = "failed"
	_, history, _, err = agui.PrepareInput(input, ai.MessageSanitizationOptions{AllowSystemPrompts: true})
	if err != nil {
		t.Fatal(err)
	}
	var calls []ai.ToolCallPart
	var returns []ai.ToolReturnPart
	for _, message := range history {
		switch message := message.(type) {
		case ai.ModelResponse:
			for _, part := range message.Parts {
				if value, ok := part.(ai.ToolCallPart); ok {
					calls = append(calls, value)
				}
			}
		case ai.ModelRequest:
			for _, part := range message.Parts {
				if value, ok := part.(ai.ToolReturnPart); ok {
					returns = append(returns, value)
				}
			}
		}
	}
	if len(calls) != 2 || len(returns) != 2 || calls[0].ToolKind != "" ||
		returns[0].Outcome != ai.ToolReturnOutcomeSuccess || returns[1].Outcome != ai.ToolReturnOutcomeFailed {
		t.Fatalf("malformed metadata did not degrade safely: %#v", history)
	}
	_, history, _, err = agui.PrepareInput(agui.RunAgentInput{Messages: []agui.Message{
		{ID: "assistant", Role: "assistant", ToolCalls: []agui.ToolCall{{
			ID: "app", Function: agui.ToolCallFunction{Name: "lookup_v2", Arguments: `{}`},
			EncryptedValue: `{"pydantic_ai":{"tool_kind":"inventory.lookup"}}`,
		}}},
		{ID: "result", Role: "tool", ToolCallID: "app", Content: "failed", Error: "failed",
			EncryptedValue: `{"pydantic_ai":{"tool_kind":"inventory.lookup","outcome":"failed"}}`},
		{ID: "user", Role: "user", Content: "continue"},
	}}, ai.MessageSanitizationOptions{})
	if err != nil {
		t.Fatal(err)
	}
	appCall := history[0].(ai.ModelResponse).Parts[0].(ai.ToolCallPart)
	appResult := history[1].(ai.ModelRequest).Parts[0].(ai.ToolReturnPart)
	if appCall.ToolKind != "inventory.lookup" || appResult.ToolKind != "inventory.lookup" ||
		appResult.Outcome != ai.ToolReturnOutcomeFailed {
		t.Fatalf("application tool kind was not kept: %#v %#v", appCall, appResult)
	}
	_, history, _, err = agui.PrepareInput(agui.RunAgentInput{Messages: []agui.Message{
		{ID: "assistant", Role: "assistant", ToolCalls: []agui.ToolCall{{
			ID: "skipped", Function: agui.ToolCallFunction{Name: "lookup", Arguments: `{}`},
		}}},
		{ID: "result", Role: "tool", ToolCallID: "skipped", Content: "Tool not executed.",
			EncryptedValue: `{"pydantic_ai":{"outcome":"skipped"}}`},
		{ID: "user", Role: "user", Content: "continue"},
	}}, ai.MessageSanitizationOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if skipped := history[1].(ai.ModelRequest).Parts[0].(ai.ToolReturnPart); skipped.Outcome != ai.ToolReturnOutcomeSkipped {
		t.Fatalf("skipped outcome was not kept: %#v", skipped)
	}
	_, _, _, err = agui.PrepareInput(agui.RunAgentInput{Messages: []agui.Message{
		{ID: "orphan", Role: "tool", Name: "fallback", ToolCallID: "orphan", Content: "result"},
		{ID: "user", Role: "user", Content: "continue"},
	}}, ai.MessageSanitizationOptions{})
	if err != nil {
		t.Fatal(err)
	}
}

func TestPrepareActivities(t *testing.T) {
	compaction := map[string]any{
		"content": "Dropped turns.", "id": "compact", "provider_name": "openai", "kind": "truncation",
		"provider_details": map[string]any{"encrypted": "value"},
	}
	prompt, history, _, err := agui.PrepareInput(agui.RunAgentInput{Messages: []agui.Message{
		{ID: "compact", Role: "activity", ActivityType: "pydantic_ai_compaction", Content: compaction},
		{ID: "custom", Role: "activity", ActivityType: "application_custom", Content: map[string]any{"ignored": true}},
		{ID: "tools", Role: "activity", ActivityType: "pydantic_ai_tool_availability_delta", Content: map[string]any{
			"added": []any{"search", 1, ""}, "tool_call_id": "call",
		}},
		{ID: "tools-typed", Role: "activity", ActivityType: "pydantic_ai_tool_availability_delta", Content: map[string]any{
			"added": []string{"fetch"},
		}},
		{ID: "user", Role: "user", Content: "continue"},
	}}, ai.MessageSanitizationOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if prompt.Content != "continue" || len(history) != 3 {
		t.Fatalf("unexpected activity input: prompt=%#v history=%#v", prompt, history)
	}
	part := history[0].(ai.ModelResponse).Parts[0].(ai.CompactionPart)
	first := history[1].(ai.ModelRequest).Parts[0].(ai.ToolAvailabilityDeltaPart)
	second := history[2].(ai.ModelRequest).Parts[0].(ai.ToolAvailabilityDeltaPart)
	if part.Content != "Dropped turns." || part.ProviderDetails["encrypted"] != "value" ||
		part.Kind != ai.CompactionKindTruncation ||
		len(first.ToolsAdded) != 1 || first.ToolsAdded[0] != "search" || first.ToolCallID != "call" ||
		len(second.ToolsAdded) != 1 || second.ToolsAdded[0] != "fetch" {
		t.Fatalf("unexpected activity parts: %#v %#v %#v", part, first, second)
	}
	compaction["provider_details"].(map[string]any)["encrypted"] = "changed"
	if part.ProviderDetails["encrypted"] != "value" {
		t.Fatal("activity metadata shares client input")
	}
	for _, malformed := range []map[string]any{
		{"content": 1}, {"id": 1}, {"provider_name": 1}, {"provider_details": 1},
		{"id": "compact"}, {},
	} {
		_, malformedHistory, _, err := agui.PrepareInput(agui.RunAgentInput{Messages: []agui.Message{
			{ID: "activity", Role: "activity", ActivityType: "pydantic_ai_compaction", Content: malformed},
			{ID: "user", Role: "user", Content: "continue"},
		}}, ai.MessageSanitizationOptions{})
		if err != nil || len(malformedHistory) != 0 {
			t.Fatalf("malformed compaction was retained: %#v %v", malformedHistory, err)
		}
	}
}

func TestPreserveFileActivities(t *testing.T) {
	var captured []ai.ModelMessage
	model := fakes.NewFunctionModel(func(
		_ context.Context, messages []ai.ModelMessage, _ ai.ModelRequestParams,
	) (*ai.ModelResponse, error) {
		captured = messages
		return &ai.ModelResponse{Parts: []ai.ResponsePart{ai.TextPart{Content: "done"}}}, nil
	})
	input := agui.RunAgentInput{Messages: []agui.Message{
		{ID: "file", Role: "activity", ActivityType: "pydantic_ai_file", Content: map[string]any{
			"url": "data:image/png;base64,aW1hZ2U=", "id": "generated", "provider_name": "openai",
			"provider_details": map[string]any{"detail": "value"},
			"vendor_metadata":  map[string]any{"vendor": "value"},
		}},
		{ID: "uploaded", Role: "activity", ActivityType: "pydantic_ai_uploaded_file", Content: map[string]any{
			"file_id": "file-1", "provider_name": "openai", "media_type": "application/pdf",
			"identifier": "document", "vendor_metadata": map[string]any{"purpose": "input"},
		}},
		{ID: "user", Role: "user", Content: "continue"},
	}}
	config := agui.Config{PreserveFileData: true}
	config.Sanitization.AllowUploadedFiles = true
	for _, err := range agui.NewAdapter(ai.NewAgent[struct{}, string](model), config).RunStream(t.Context(), input, struct{}{}) {
		if err != nil {
			t.Fatal(err)
		}
	}
	if len(captured) != 3 {
		t.Fatalf("unexpected preserved history: %#v", captured)
	}
	file := captured[0].(ai.ModelResponse).Parts[0].(ai.FilePart)
	uploaded := captured[1].(ai.ModelRequest).Parts[0].(ai.UserPromptPart).Contents[0].(ai.UploadedFile)
	if string(file.Content.Data) != "image" || file.ID != "" || file.ProviderName != "openai" ||
		file.ProviderDetails != nil || file.Content.VendorMetadata["vendor"] != "value" ||
		uploaded.FileID != "file-1" || uploaded.MediaType != "application/pdf" || uploaded.Identifier != "document" ||
		uploaded.VendorMetadata["purpose"] != "input" {
		t.Fatalf("unexpected preserved files: %#v %#v", file, uploaded)
	}

	for _, malformed := range []agui.Message{
		{ID: "file", Role: "activity", ActivityType: "pydantic_ai_file", Content: map[string]any{}},
		{ID: "file", Role: "activity", ActivityType: "pydantic_ai_file", Content: map[string]any{"url": "invalid"}},
		{ID: "upload", Role: "activity", ActivityType: "pydantic_ai_uploaded_file", Content: map[string]any{}},
	} {
		invalid := input
		invalid.Messages = []agui.Message{malformed, {ID: "user", Role: "user", Content: "continue"}}
		var got error
		for _, err := range agui.NewAdapter(ai.NewAgent[struct{}, string](model), config).RunStream(
			t.Context(), invalid, struct{}{},
		) {
			got = err
		}
		if got == nil {
			t.Fatalf("malformed file activity was accepted: %#v", malformed)
		}
	}

	ignored := input
	ignored.Messages[0].Content = map[string]any{}
	for _, err := range agui.NewAdapter(ai.NewAgent[struct{}, string](model), agui.Config{}).RunStream(
		t.Context(), ignored, struct{}{},
	) {
		if err != nil {
			t.Fatal(err)
		}
	}
}

func TestPrepareReasoningInput(t *testing.T) {
	encrypted := `{"id":"thinking-id","signature":"signature","provider_name":"anthropic","provider_details":{"redacted":false}}`
	prompt, history, _, err := agui.PrepareInput(agui.RunAgentInput{Messages: []agui.Message{
		{ID: "reasoning", Role: "reasoning", Content: "thought", EncryptedValue: encrypted},
		{ID: "assistant", Role: "assistant", Content: "answer"},
		{ID: "user", Role: "user", Content: "continue"},
	}}, ai.MessageSanitizationOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if prompt.Content != "continue" || len(history) != 1 {
		t.Fatalf("unexpected reasoning input: prompt=%#v history=%#v", prompt, history)
	}
	response := history[0].(ai.ModelResponse)
	thinking := response.Parts[0].(ai.ThinkingPart)
	text := response.Parts[1].(ai.TextPart)
	if thinking.Content != "thought" || thinking.ID != "" || thinking.Signature != "signature" ||
		thinking.ProviderName != "anthropic" || thinking.ProviderDetails != nil || text.Content != "answer" {
		t.Fatalf("unexpected reasoning history: %#v", response)
	}
}

func TestPrepareReasoningInputIgnoresDeeplyNestedEncryptedValue(t *testing.T) {
	nested := strings.Repeat("[", 100_000) + strings.Repeat("]", 100_000)
	_, history, _, err := agui.PrepareInput(agui.RunAgentInput{Messages: []agui.Message{
		{ID: "reasoning", Role: "reasoning", Content: "thought", EncryptedValue: nested},
		{ID: "user", Role: "user", Content: "continue"},
	}}, ai.MessageSanitizationOptions{})
	if err != nil {
		t.Fatal(err)
	}
	thinking := history[0].(ai.ModelResponse).Parts[0].(ai.ThinkingPart)
	if thinking.Content != "thought" || thinking.ID != "" || thinking.ProviderDetails != nil {
		t.Fatalf("unexpected reasoning from nested metadata: %#v", thinking)
	}
}

func TestInputValidation(t *testing.T) {
	tests := []struct {
		name     string
		messages []agui.Message
		match    string
	}{
		{name: "missing user", messages: []agui.Message{{ID: "assistant", Role: "assistant"}}, match: "requires a user"},
		{name: "missing ID", messages: []agui.Message{{Role: "user"}}, match: "ID must not be empty"},
		{name: "role", messages: []agui.Message{{ID: "one", Role: "future"}}, match: "unsupported message role"},
		{name: "tool result ID", messages: []agui.Message{{ID: "one", Role: "tool"}}, match: "requires a toolCallId"},
		{name: "tool call identity", messages: []agui.Message{{ID: "one", Role: "assistant", ToolCalls: []agui.ToolCall{{}}}}, match: "requires an ID and name"},
		{name: "tool call JSON", messages: []agui.Message{{ID: "one", Role: "assistant", ToolCalls: []agui.ToolCall{{
			ID: "call", Function: agui.ToolCallFunction{Name: "tool", Arguments: "{"},
		}}}}, match: "not valid JSON"},
		{name: "system content", messages: []agui.Message{{ID: "one", Role: "system", Content: 1}}, match: "system message content"},
		{name: "assistant content", messages: []agui.Message{{ID: "one", Role: "assistant", Content: 1}}, match: "assistant message content"},
		{name: "reasoning content", messages: []agui.Message{{ID: "one", Role: "reasoning", Content: 1}}, match: "reasoning message content"},
		{name: "activity content", messages: []agui.Message{{ID: "one", Role: "activity", Content: "invalid"}}, match: "activity content"},
		{name: "user encoding", messages: []agui.Message{{ID: "one", Role: "user", Content: func() {}}}, match: "encode user content"},
		{name: "user decoding", messages: []agui.Message{{ID: "one", Role: "user", Content: 1}}, match: "decode user content"},
		{name: "content type", messages: []agui.Message{{ID: "one", Role: "user", Content: []agui.InputContent{{Type: "future"}}}}, match: "unsupported user content"},
		{name: "binary source", messages: []agui.Message{{ID: "one", Role: "user", Content: []agui.InputContent{{Type: "binary"}}}}, match: "requires url or data"},
		{name: "binary data", messages: []agui.Message{{ID: "one", Role: "user", Content: []agui.InputContent{{Type: "binary", Data: "!"}}}}, match: "decode binary input"},
		{name: "data URL", messages: []agui.Message{{ID: "one", Role: "user", Content: []agui.InputContent{{Type: "binary", URL: "data:text/plain,hi"}}}}, match: "must contain base64"},
		{name: "data URL base64", messages: []agui.Message{{ID: "one", Role: "user", Content: []agui.InputContent{{Type: "binary", URL: "data:text/plain;base64,!"}}}}, match: "decode binary data URL"},
		{name: "typed source", messages: []agui.Message{{ID: "one", Role: "user", Content: []agui.InputContent{{Type: "image"}}}}, match: "requires a url or data source"},
		{name: "typed data", messages: []agui.Message{{ID: "one", Role: "user", Content: []agui.InputContent{{Type: "image", Source: &agui.InputContentSource{Type: "data", Value: "!"}}}}}, match: "decode image input"},
		{name: "force download", messages: []agui.Message{{ID: "one", Role: "user", Content: []agui.InputContent{{
			Type: "image", Source: &agui.InputContentSource{Type: "url", Value: "https://example.com", MimeType: "image/png"},
			Metadata: map[string]any{"force_download": "always"},
		}}}}, match: "multimodal force download"},
		{name: "tool encoding", messages: []agui.Message{{ID: "one", Role: "tool", ToolCallID: "call", Content: func() {}}}, match: "encode tool result"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			_, _, _, err := agui.PrepareInput(agui.RunAgentInput{Messages: test.messages}, ai.MessageSanitizationOptions{})
			if err == nil || !strings.Contains(err.Error(), test.match) {
				t.Fatalf("unexpected error: %v", err)
			}
		})
	}
}

type failingBody struct{}

func (failingBody) Read([]byte) (int, error) { return 0, errors.New("read failed") }
func (failingBody) Close() error             { return nil }

type failingResponseWriter struct{ header http.Header }

func (writer *failingResponseWriter) Header() http.Header { return writer.header }
func (*failingResponseWriter) Write([]byte) (int, error)  { return 0, errors.New("write failed") }
func (*failingResponseWriter) WriteHeader(int)            {}

func TestHandlerValidation(t *testing.T) {
	agent := ai.NewAgent[struct{}, string](fakes.NewTestModel())
	contentHandler := agui.NewAdapter(agent, agui.Config{}).Handler(struct{}{})
	response := httptest.NewRecorder()
	contentHandler.ServeHTTP(response, httptest.NewRequest(http.MethodPost, "/", strings.NewReader(`{}`)))
	if response.Code != http.StatusUnsupportedMediaType {
		t.Fatalf("unexpected content-type status: %d", response.Code)
	}
	custom := agui.NewAdapter(agent, agui.Config{AllowedContentTypes: []string{"APPLICATION/CUSTOM"}}).Handler(struct{}{})
	request := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(
		`{"messages":[{"id":"user-1","role":"user","content":"Hello"}]}`,
	))
	request.Header.Set("Content-Type", "application/custom; charset=utf-8")
	response = httptest.NewRecorder()
	custom.ServeHTTP(response, request)
	if response.Code != http.StatusOK {
		t.Fatalf("custom content type was rejected: %d", response.Code)
	}
	assertPanic(t, func() { agui.NewAdapter[struct{}, string](nil, agui.Config{}) })
	assertPanic(t, func() { agui.NewAdapter(agent, agui.Config{MaxRequestBytes: -1}) })
	for _, version := range []string{"invalid", "0..1", "999999999999999999999999999999999"} {
		assertPanic(t, func() { agui.NewAdapter(agent, agui.Config{Version: version}) })
	}
	adapter := agui.NewAdapter(agent, agui.Config{MaxRequestBytes: 4, DisableContentTypeCheck: true})
	handler := adapter.Handler(struct{}{})

	tests := []struct {
		method string
		body   string
		want   int
	}{
		{method: http.MethodGet, want: http.StatusMethodNotAllowed},
		{method: http.MethodPost, body: "invalid", want: http.StatusRequestEntityTooLarge},
		{method: http.MethodPost, body: "{}", want: http.StatusBadRequest},
	}
	for _, test := range tests {
		response := httptest.NewRecorder()
		handler.ServeHTTP(response, httptest.NewRequest(test.method, "/", strings.NewReader(test.body)))
		if response.Code != test.want {
			t.Fatalf("method=%s body=%q: got %d want %d", test.method, test.body, response.Code, test.want)
		}
	}

	badJSON := agui.NewAdapter(agent, agui.Config{DisableContentTypeCheck: true}).Handler(struct{}{})
	response = httptest.NewRecorder()
	badJSON.ServeHTTP(response, httptest.NewRequest(http.MethodPost, "/", strings.NewReader("{")))
	if response.Code != http.StatusBadRequest {
		t.Fatalf("unexpected malformed JSON status: %d", response.Code)
	}

	readRequest := httptest.NewRequest(http.MethodPost, "/", nil)
	readRequest.Body = failingBody{}
	response = httptest.NewRecorder()
	badJSON.ServeHTTP(response, readRequest)
	if response.Code != http.StatusBadRequest {
		t.Fatalf("unexpected read error status: %d", response.Code)
	}

	writer := &failingResponseWriter{header: http.Header{}}
	badJSON.ServeHTTP(writer, httptest.NewRequest(http.MethodPost, "/", strings.NewReader(
		`{"messages":[{"id":"user","role":"user","content":"hello"}]}`,
	)))
	if writer.header.Get("Content-Type") != "text/event-stream" {
		t.Fatalf("stream headers were not written: %v", writer.header)
	}
	failedAgent := ai.NewAgent[struct{}, string](fakes.NewFunctionModel(func(
		context.Context, []ai.ModelMessage, ai.ModelRequestParams,
	) (*ai.ModelResponse, error) {
		return nil, errors.New("failed")
	}))
	response = httptest.NewRecorder()
	agui.NewAdapter(failedAgent, agui.Config{DisableContentTypeCheck: true}).Handler(struct{}{}).ServeHTTP(
		response, httptest.NewRequest(http.MethodPost, "/", strings.NewReader(
			`{"messages":[{"id":"user","role":"user","content":"hello"}]}`,
		)),
	)
	if response.Code != http.StatusOK || !strings.Contains(response.Body.String(), `"type":"RUN_ERROR"`) {
		t.Fatalf("handler did not stream model error: %d %s", response.Code, response.Body.String())
	}
}

func TestHandlerSendsKeepalivesWhileQuiet(t *testing.T) {
	slow := func(ctx context.Context, _ []ai.ModelMessage, _ ai.ModelRequestParams) (*ai.ModelResponse, error) {
		select {
		case <-time.After(50 * time.Millisecond):
		case <-ctx.Done():
			return nil, ctx.Err()
		}
		return &ai.ModelResponse{Parts: []ai.ResponsePart{ai.TextPart{Content: "done"}}}, nil
	}
	body := `{"messages":[{"id":"user","role":"user","content":"hello"}]}`
	for name, test := range map[string]struct {
		interval  time.Duration
		keepalive bool
	}{
		"enabled":  {interval: 5 * time.Millisecond, keepalive: true},
		"disabled": {interval: -1},
	} {
		t.Run(name, func(t *testing.T) {
			agent := ai.NewAgent[struct{}, string](fakes.NewFunctionModel(slow))
			config := agui.Config{DisableContentTypeCheck: true, KeepaliveInterval: test.interval}
			response := httptest.NewRecorder()
			agui.NewAdapter(agent, config).Handler(struct{}{}).ServeHTTP(
				response, httptest.NewRequest(http.MethodPost, "/", strings.NewReader(body)),
			)
			stream := response.Body.String()
			if strings.Contains(stream, ": keepalive\n\n") != test.keepalive || !strings.HasPrefix(stream, "data: ") ||
				!strings.Contains(stream, `"type":"RUN_FINISHED"`) {
				t.Fatalf("unexpected stream: %q", stream)
			}
		})
	}

	failing := &failingResponseWriter{header: http.Header{}}
	agui.NewAdapter(ai.NewAgent[struct{}, string](fakes.NewFunctionModel(slow)), agui.Config{
		DisableContentTypeCheck: true, KeepaliveInterval: -1,
	}).Handler(struct{}{}).ServeHTTP(failing, httptest.NewRequest(http.MethodPost, "/", strings.NewReader(body)))
	if failing.header.Get("Content-Type") != "text/event-stream" {
		t.Fatalf("stream headers missing: %v", failing.header)
	}

	agent := ai.NewAgent[struct{}, string](fakes.NewFunctionModel(slow))
	writer := &keepaliveFailingWriter{header: http.Header{}}
	config := agui.Config{DisableContentTypeCheck: true, KeepaliveInterval: 5 * time.Millisecond}
	agui.NewAdapter(agent, config).Handler(struct{}{}).ServeHTTP(
		writer, httptest.NewRequest(http.MethodPost, "/", strings.NewReader(body)),
	)
	if stream := writer.body.String(); stream == "" || strings.Contains(stream, "RUN_FINISHED") {
		t.Fatalf("stream continued after a failed keepalive: %q", stream)
	}
}

type keepaliveFailingWriter struct {
	body   strings.Builder
	header http.Header
}

func (writer *keepaliveFailingWriter) Header() http.Header { return writer.header }
func (*keepaliveFailingWriter) WriteHeader(int)            {}
func (writer *keepaliveFailingWriter) Write(data []byte) (int, error) {
	if strings.HasPrefix(string(data), ":") {
		return 0, errors.New("client went away")
	}
	return writer.body.Write(data)
}

func TestHandlerRejectsInvalidInput(t *testing.T) {
	agent := ai.NewAgent[struct{}, string](fakes.NewTestModel())
	handler := agui.NewAdapter(agent, agui.Config{}).Handler(struct{}{})
	request := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(
		`{"threadId":"thread-1","runId":"run-1","messages":[{"id":"user-1","role":"user","content":"Hello"}],`+
			`"tools":[{"name":"","description":"x","parameters":{"type":"object"}}]}`,
	))
	request.Header.Set("Content-Type", "application/json")
	response := httptest.NewRecorder()
	handler.ServeHTTP(response, request)
	if response.Code != http.StatusBadRequest {
		t.Fatalf("got %d want 400", response.Code)
	}
	if body := response.Body.String(); body != "agui: frontend tool name must not be empty\n" {
		t.Fatalf("unexpected body: %q", body)
	}
}

func TestPrepareInputReportsInvalidInput(t *testing.T) {
	_, _, _, err := agui.PrepareInput(agui.RunAgentInput{}, ai.MessageSanitizationOptions{})
	if !errors.Is(err, agui.ErrInvalidInput) {
		t.Fatalf("got %v, want ErrInvalidInput", err)
	}
	if errors.Unwrap(err) == nil || err.Error() != "agui: input requires a user message" {
		t.Fatalf("unexpected message: %v", err)
	}
}

type forwardedDeps struct {
	input agui.ForwardedInput
	err   error
	emit  bool
}

func (deps *forwardedDeps) SetAGUIRunInput(input agui.ForwardedInput) error {
	deps.input = input
	if deps.emit {
		if err := input.Events.EmitStateSnapshot(map[string]any{"count": 1}); err != nil {
			return err
		}
		if err := input.Events.EmitStateDelta([]any{map[string]any{"op": "replace", "path": "/count", "value": 2}}); err != nil {
			return err
		}
		if err := input.Events.EmitCustom("notice", map[string]any{"text": "ready"}); err != nil {
			return err
		}
	}
	return deps.err
}

func TestForwardedInput(t *testing.T) {
	state := map[string]any{"count": 1}
	props := map[string]any{"tenant": "one"}
	deps := &forwardedDeps{}
	input := agui.RunAgentInput{
		State: state, Context: []agui.Context{{Description: "User", Value: "Ada"}}, ForwardedProps: props,
		Messages: []agui.Message{{ID: "user", Role: "user", Content: "run"}},
	}
	adapter := agui.NewAdapter(ai.NewAgent[*forwardedDeps, string](fakes.NewTestModel()), agui.Config{})
	for _, err := range adapter.RunStream(t.Context(), input, deps) {
		if err != nil {
			t.Fatal(err)
		}
	}
	if deps.input.ThreadID == "" || deps.input.RunID == "" || deps.input.State.(map[string]any)["count"] != float64(1) ||
		deps.input.Context[0].Value != "Ada" || deps.input.ForwardedProps.(map[string]any)["tenant"] != "one" {
		t.Fatalf("unexpected forwarded input: %#v", deps.input)
	}
	deps.input.State.(map[string]any)["count"] = 2
	deps.input.Context[0].Value = "changed"
	deps.input.ForwardedProps.(map[string]any)["tenant"] = "changed"
	if state["count"] != 1 || input.Context[0].Value != "Ada" || props["tenant"] != "one" {
		t.Fatal("forwarded input shares client-owned data")
	}

	deps.err = errors.New("rejected")
	var got error
	for _, err := range adapter.RunStream(t.Context(), input, deps) {
		got = err
	}
	if got == nil || !strings.Contains(got.Error(), "apply forwarded input") {
		t.Fatalf("unexpected receiver error: %v", got)
	}
	deps.err = nil
	cyclic := map[string]any{}
	cyclic["self"] = cyclic
	invalidState := input
	invalidState.State = cyclic
	for _, err := range adapter.RunStream(t.Context(), invalidState, deps) {
		got = err
	}
	if got == nil || !strings.Contains(got.Error(), "clone state") {
		t.Fatalf("unexpected state clone error: %v", got)
	}
	invalidProps := input
	invalidProps.State = nil
	invalidProps.ForwardedProps = make(chan int)
	for _, err := range adapter.RunStream(t.Context(), invalidProps, deps) {
		got = err
	}
	if got == nil || !strings.Contains(got.Error(), "clone forwarded properties") {
		t.Fatalf("unexpected props clone error: %v", got)
	}

	deps.emit = true
	input.State = nil
	input.ForwardedProps = nil
	var emitted []agui.Event
	for event, err := range adapter.RunStream(t.Context(), input, deps) {
		if err != nil {
			t.Fatal(err)
		}
		if event.Type == agui.EventStateSnapshot || event.Type == agui.EventStateDelta || event.Type == agui.EventCustom {
			emitted = append(emitted, event)
		}
	}
	if len(emitted) != 3 || emitted[0].Snapshot.(map[string]any)["count"] != float64(1) ||
		emitted[1].Delta.([]any)[0].(map[string]any)["op"] != "replace" ||
		emitted[2].Name != "notice" || emitted[2].Value.(map[string]any)["text"] != "ready" ||
		emitted[0].Timestamp == 0 {
		t.Fatalf("unexpected application events: %#v", emitted)
	}
	for event := range adapter.RunStream(t.Context(), input, deps) {
		if event.Type == agui.EventStateSnapshot {
			break
		}
	}
	deps.emit = false
	for event := range adapter.RunStream(t.Context(), input, deps) {
		switch {
		case event.Type == agui.EventTextMessageEnd:
			if err := deps.input.Events.EmitCustom("before-finish", true); err != nil {
				t.Fatal(err)
			}
		case event.Type == agui.EventCustom && event.Name == "before-finish":
			if err := deps.input.Events.EmitCustom("at-finish", true); err != nil {
				t.Fatal(err)
			}
		}
		if event.Type == agui.EventCustom && event.Name == "at-finish" {
			break
		}
	}

	queue := &agui.EventQueue{}
	cycleMap := map[string]any{}
	cycleMap["self"] = cycleMap
	cycleSlice := []any{nil}
	cycleSlice[0] = cycleSlice
	for name, err := range map[string]error{
		"snapshot": queue.EmitStateSnapshot(cycleMap),
		"delta":    queue.EmitStateDelta(cycleSlice),
		"name":     queue.EmitCustom("", true),
		"custom":   queue.EmitCustom("event", cycleMap),
	} {
		if err == nil {
			t.Fatalf("invalid %s event was accepted", name)
		}
	}
}

func TestFrontendTools(t *testing.T) {
	agent := ai.NewAgent[struct{}, string](fakes.NewTestModel())
	input := agui.RunAgentInput{
		ThreadID: "thread", RunID: "run",
		Messages: []agui.Message{{ID: "user", Role: "user", Content: "show weather"}},
		Tools: []agui.FrontendTool{{
			Name: "weather", Description: "Read browser weather.",
			Parameters: map[string]any{
				"type": "object", "properties": map[string]any{"city": map[string]any{"type": "string"}},
			},
		}},
	}
	var events []agui.Event
	for event, err := range agui.NewAdapter(agent, agui.Config{}).RunStream(t.Context(), input, struct{}{}) {
		if err != nil {
			t.Fatal(err)
		}
		events = append(events, event)
	}
	start := events[eventIndex(events, agui.EventToolCallStart)]
	if start.ToolCallName != "weather" || eventIndex(events, agui.EventToolCallEnd) < 0 ||
		eventIndex(events, agui.EventToolCallResult) >= 0 {
		t.Fatalf("unexpected frontend tool lifecycle: %#v", events)
	}
	empty := input
	empty.Tools = []agui.FrontendTool{{}}
	var got error
	for _, err := range agui.NewAdapter(agent, agui.Config{}).RunStream(t.Context(), empty, struct{}{}) {
		got = err
	}
	if got == nil || !strings.Contains(got.Error(), "frontend tool name") {
		t.Fatalf("unexpected frontend tool error: %v", got)
	}
}

func TestExternalInterruptAndResume(t *testing.T) {
	agent := ai.NewAgent[struct{}, string](fakes.NewTestModel())
	agent.AddTool(ai.NewRawExternalTool[struct{}](ai.ToolDefinition{
		Name: "remote", Schema: map[string]any{"type": "object", "properties": map[string]any{}},
	}))
	adapter := agui.NewAdapter(agent, agui.Config{})
	initial := agui.RunAgentInput{Messages: []agui.Message{{ID: "user", Role: "user", Content: "run"}}}
	var outcome *agui.RunOutcome
	for event, err := range adapter.RunStream(t.Context(), initial, struct{}{}) {
		if err != nil {
			t.Fatal(err)
		}
		if event.Type == agui.EventRunFinished {
			outcome = event.Outcome
		}
	}
	if outcome == nil || outcome.Type != "interrupt" || len(outcome.Interrupts) != 1 ||
		outcome.Interrupts[0].ID != "ext-call_remote" ||
		outcome.Interrupts[0].ResponseSchema["type"] != "object" {
		t.Fatalf("unexpected external interrupt: %#v", outcome)
	}
	base := agui.RunAgentInput{Messages: []agui.Message{
		{ID: "user", Role: "user", Content: "run"},
		{ID: "assistant", Role: "assistant", ToolCalls: []agui.ToolCall{{
			ID: "call_remote", Type: "function", Function: agui.ToolCallFunction{Name: "remote", Arguments: `{}`},
		}}},
	}}
	resolved := base
	resolved.Resume = []agui.ResumeEntry{{InterruptID: "ext-call_remote", Payload: []byte(`{"result":{"ok":true}}`)}}
	resultSeen := false
	for event, err := range adapter.RunStream(t.Context(), resolved, struct{}{}) {
		if err != nil {
			t.Fatal(err)
		}
		if event.Type == agui.EventToolCallResult && strings.Contains(event.Content.(string), `"ok":true`) {
			resultSeen = true
		}
	}
	if !resultSeen {
		t.Fatal("external result was not resumed")
	}

	for _, entry := range []agui.ResumeEntry{
		{InterruptID: "ext-call_remote", Payload: []byte(`{}`)},
		{InterruptID: "ext-call_remote", Payload: []byte(`{`)},
	} {
		input := base
		input.Resume = []agui.ResumeEntry{entry}
		var got error
		for _, err := range adapter.RunStream(t.Context(), input, struct{}{}) {
			got = err
		}
		if got == nil || !strings.Contains(got.Error(), "requires a result") {
			t.Fatalf("unexpected invalid external result error: %v", got)
		}
	}
	cancelled := base
	cancelled.Resume = []agui.ResumeEntry{{InterruptID: "ext-call_remote", Status: "cancelled"}}
	for _, err := range adapter.RunStream(t.Context(), cancelled, struct{}{}) {
		if err != nil {
			t.Fatal(err)
		}
	}
	duplicate := base
	duplicate.Resume = []agui.ResumeEntry{{InterruptID: "ext-call_remote"}, {InterruptID: "int-call_remote"}}
	var got error
	for _, err := range adapter.RunStream(t.Context(), duplicate, struct{}{}) {
		got = err
	}
	if got == nil || !strings.Contains(got.Error(), "duplicate resume") {
		t.Fatalf("unexpected duplicate error: %v", got)
	}
	missing := base
	missing.Messages[1].ToolCalls = nil
	missing.Resume = []agui.ResumeEntry{{InterruptID: "ext-call_remote", Payload: []byte(`{"result":true}`)}}
	got = nil
	for _, err := range adapter.RunStream(t.Context(), missing, struct{}{}) {
		got = err
	}
	if got == nil {
		t.Fatal("resume without a matching tool call was accepted")
	}
}

func TestApprovalInterruptAndResume(t *testing.T) {
	executions := 0
	agent := ai.NewAgent[struct{}, string](fakes.NewTestModel())
	agent.AddRawTool(ai.ToolDefinition{
		Name: "approve", Schema: map[string]any{"type": "object", "properties": map[string]any{}},
	}, func(context.Context, json.RawMessage) (any, error) {
		executions++
		return "approved", nil
	}, ai.WithApprovalRequired(), ai.WithApprovalMetadata(map[string]any{"risk": "low"}))
	adapter := agui.NewAdapter(agent, agui.Config{})
	input := agui.RunAgentInput{ThreadID: "thread", RunID: "first", Messages: []agui.Message{
		{ID: "user", Role: "user", Content: "run"},
	}}
	var outcome *agui.RunOutcome
	for event, err := range adapter.RunStream(context.Background(), input, struct{}{}) {
		if err != nil {
			t.Fatal(err)
		}
		if event.Type == agui.EventRunFinished {
			outcome = event.Outcome
		}
	}
	if executions != 0 || outcome == nil || outcome.Type != "interrupt" || len(outcome.Interrupts) != 1 ||
		outcome.Interrupts[0].ID != "int-call_approve" || outcome.Interrupts[0].Metadata["risk"] != "low" {
		t.Fatalf("unexpected interrupt: executions=%d outcome=%#v", executions, outcome)
	}
	resume := agui.RunAgentInput{ThreadID: "thread", RunID: "second", Messages: []agui.Message{
		{ID: "user", Role: "user", Content: "run"},
		{ID: "assistant", Role: "assistant", ToolCalls: []agui.ToolCall{{
			ID: "call_approve", Type: "function", Function: agui.ToolCallFunction{Name: "approve", Arguments: `{}`},
		}}},
	}, Resume: []agui.ResumeEntry{{
		InterruptID: "int-call_approve", Status: "completed", Payload: []byte(`{"approved":true,"editedArgs":{}}`),
	}}}
	resultSeen := false
	for event, err := range adapter.RunStream(context.Background(), resume, struct{}{}) {
		if err != nil {
			t.Fatal(err)
		}
		if event.Type == agui.EventToolCallResult {
			resultSeen = true
		}
	}
	if executions != 1 || !resultSeen {
		t.Fatalf("approval did not resume the tool: executions=%d result=%v", executions, resultSeen)
	}
}

func TestApprovalResumeValidation(t *testing.T) {
	executions := 0
	agent := ai.NewAgent[struct{}, string](fakes.NewTestModel())
	agent.AddRawTool(ai.ToolDefinition{
		Name: "approve", Schema: map[string]any{"type": "object", "properties": map[string]any{}},
	}, func(context.Context, json.RawMessage) (any, error) {
		executions++
		return "done", nil
	}, ai.WithApprovalRequired())
	base := agui.RunAgentInput{ThreadID: "thread", Messages: []agui.Message{
		{ID: "user", Role: "user", Content: "run"},
		{ID: "assistant", Role: "assistant", ToolCalls: []agui.ToolCall{{
			ID: "call_approve", Type: "function", Function: agui.ToolCallFunction{Name: "approve", Arguments: `{}`},
		}}},
	}}
	tests := []struct {
		name      string
		entry     agui.ResumeEntry
		executes  bool
		wantError bool
	}{
		{name: "approved", entry: agui.ResumeEntry{InterruptID: "int-call_approve", Payload: []byte(`{"approved":true}`)}, executes: true},
		{name: "cancelled", entry: agui.ResumeEntry{InterruptID: "int-call_approve", Status: "cancelled"}},
		{name: "malformed", entry: agui.ResumeEntry{InterruptID: "int-call_approve", Payload: []byte(`{`)}},
		{name: "missing decision", entry: agui.ResumeEntry{InterruptID: "int-call_approve", Payload: []byte(`{}`)}},
		{name: "bad edits", entry: agui.ResumeEntry{InterruptID: "int-call_approve", Payload: []byte(`{"approved":true,"editedArgs":[]}`)}},
		{name: "denied", entry: agui.ResumeEntry{InterruptID: "int-call_approve", Payload: []byte(`{"approved":false,"reason":"no"}`)}},
		{name: "invalid ID", entry: agui.ResumeEntry{InterruptID: "bad", Payload: []byte(`{"approved":true}`)}, wantError: true},
		{name: "empty ID", entry: agui.ResumeEntry{InterruptID: "int-", Payload: []byte(`{"approved":true}`)}, wantError: true},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			before := executions
			input := base
			input.Resume = []agui.ResumeEntry{test.entry}
			var got error
			for _, err := range agui.NewAdapter(agent, agui.Config{}).RunStream(context.Background(), input, struct{}{}) {
				if err != nil {
					got = err
				}
			}
			if (got != nil) != test.wantError {
				t.Fatalf("unexpected error: %v", got)
			}
			if (executions > before) != test.executes {
				t.Fatalf("unexpected execution count: before=%d after=%d", before, executions)
			}
		})
	}

	invalidMessage := base
	invalidMessage.Messages = append([]agui.Message(nil), base.Messages...)
	invalidMessage.Messages[0].ID = ""
	invalidMessage.Resume = []agui.ResumeEntry{{InterruptID: "int-call_approve", Payload: []byte(`{"approved":true}`)}}
	badURL := []any{map[string]any{"type": "binary", "mimeType": "image/png", "url": "http://[::1"}}
	for _, edit := range []func(){
		func() {},
		func() {
			invalidMessage.Messages[0].ID = "user"
			invalidMessage.Messages[0].Content = badURL
		},
	} {
		edit()
		var got error
		for _, err := range agui.NewAdapter(agent, agui.Config{}).RunStream(context.Background(), invalidMessage, struct{}{}) {
			got = err
		}
		if !errors.Is(got, agui.ErrInvalidInput) {
			t.Fatalf("expected invalid resume input, got %v", got)
		}
	}
	assertPanic(t, func() {
		agui.NewAdapter(agent, agui.Config{Sanitization: ai.MessageSanitizationOptions{AllowedFileURLSchemes: []string{"bad scheme"}}})
	})
}

func TestRunErrorsAndGeneratedIDs(t *testing.T) {
	modelErr := errors.New("model failed")
	agent := ai.NewAgent[struct{}, string](fakes.NewFunctionModel(func(
		context.Context, []ai.ModelMessage, ai.ModelRequestParams,
	) (*ai.ModelResponse, error) {
		return nil, modelErr
	}))
	adapter := agui.NewAdapter(agent, agui.Config{})
	input := agui.RunAgentInput{Messages: []agui.Message{{ID: "user", Role: "user", Content: "hello"}}}
	var events []agui.Event
	var got error
	for event, err := range adapter.RunStream(context.Background(), input, struct{}{}) {
		events = append(events, event)
		if err != nil {
			got = err
		}
	}
	if !errors.Is(got, modelErr) || errors.Is(got, agui.ErrInvalidInput) || events[0].ThreadID == "" || events[0].RunID == "" ||
		events[len(events)-1].Type != agui.EventRunError {
		t.Fatalf("unexpected failed run: events=%#v err=%v", events, got)
	}

	var inputErr error
	for event, err := range adapter.RunStream(context.Background(), agui.RunAgentInput{}, struct{}{}) {
		if event.Type != agui.EventRunError {
			t.Fatalf("unexpected invalid-input event: %#v", event)
		}
		inputErr = err
	}
	if inputErr == nil {
		t.Fatal("expected input error")
	}
}

func decodeEvents(t *testing.T, body []byte) []agui.Event {
	t.Helper()
	var events []agui.Event
	scanner := bufio.NewScanner(bytes.NewReader(body))
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		var event agui.Event
		if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &event); err != nil {
			t.Fatal(err)
		}
		events = append(events, event)
	}
	if err := scanner.Err(); err != nil {
		t.Fatal(err)
	}
	return events
}

func eventIndex(events []agui.Event, kind agui.EventType) int {
	for index, event := range events {
		if event.Type == kind {
			return index
		}
	}
	return -1
}

func assertPanic(t *testing.T, function func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Fatal("expected panic")
		}
	}()
	function()
}

func TestAdapterRoundTripsEnqueuedMessages(t *testing.T) {
	for _, allowSystemPrompts := range []bool{false, true} {
		agent := ai.NewAgent[struct{}, string](fakes.NewTestModel())
		ai.AddTool(agent, "work", func(_ context.Context, rc *ai.RunContext[struct{}], _ struct{}) (string, error) {
			for _, items := range [][]ai.EnqueueItem{
				{ai.UserPromptPart{Content: "Background result: 42"}},
				{ai.SystemPromptPart{Content: "Announcement"}},
				{ai.ModelResponse{Parts: []ai.ResponsePart{ai.TextPart{Content: "Synthetic reply"}}},
					ai.UserPromptPart{Content: "Synthetic follow-up"}},
			} {
				if _, err := rc.Enqueue(items...); err != nil {
					return "", err
				}
			}
			return "started", nil
		})
		config := agui.Config{Sanitization: ai.MessageSanitizationOptions{AllowSystemPrompts: allowSystemPrompts}}
		user := agui.Message{ID: "user-1", Role: "user", Content: "Go"}
		messages := []agui.Message{user}
		var callID string
		for event, err := range agui.NewAdapter(agent, config).RunStream(t.Context(), agui.RunAgentInput{
			ThreadID: "thread", RunID: "run", Messages: messages,
		}, struct{}{}) {
			if err != nil {
				t.Fatal(err)
			}
			encoded, _ := json.Marshal(event)
			var decoded agui.Event
			_ = json.Unmarshal(encoded, &decoded)
			switch decoded.Type {
			case agui.EventToolCallStart:
				callID = decoded.ToolCallID
				messages = append(messages, agui.Message{ID: "assistant-1", Role: "assistant", ToolCalls: []agui.ToolCall{{
					ID: callID, Type: "function", Function: agui.ToolCallFunction{Name: decoded.ToolCallName, Arguments: "{}"},
				}}})
			case agui.EventToolCallResult:
				messages = append(messages, agui.Message{ID: "tool-1", Role: "tool", ToolCallID: callID, Content: decoded.Content})
			case agui.EventActivitySnapshot:
				if decoded.ActivityType == "pydantic_ai_enqueued_messages" {
					messages = append(messages, agui.Message{
						ID: decoded.MessageID, Role: "activity", ActivityType: decoded.ActivityType, Content: decoded.Content,
					})
				}
			case agui.EventTextMessageContent:
				messages = append(messages, agui.Message{ID: "assistant-2", Role: "assistant", Content: decoded.Delta})
			}
		}
		messages = append(messages, agui.Message{ID: "user-2", Role: "user", Content: "Again"})

		_, history, _, err := agui.PrepareInput(agui.RunAgentInput{Messages: messages}, config.Sanitization)
		if err != nil {
			t.Fatal(err)
		}
		want := []string{"request: user-prompt Go", "response: tool-call work",
			"request: tool-return started", "request: user-prompt Background result: 42"}
		if allowSystemPrompts {
			want = append(want, "request: system-prompt Announcement")
		}
		want = append(want, "response: text Synthetic reply", "request: user-prompt Synthetic follow-up",
			"response: text success")
		if got := modelVisible(history); !slices.Equal(got, want) {
			t.Fatalf("allow=%v reloaded\n got %q\nwant %q", allowSystemPrompts, got, want)
		}
	}
}

func modelVisible(messages []ai.ModelMessage) []string {
	var visible []string
	for _, message := range messages {
		switch message := message.(type) {
		case ai.ModelRequest:
			for _, part := range message.Parts {
				switch part := part.(type) {
				case ai.UserPromptPart:
					visible = append(visible, "request: user-prompt "+part.Content)
				case ai.SystemPromptPart:
					visible = append(visible, "request: system-prompt "+part.Content)
				case ai.ToolReturnPart:
					visible = append(visible, fmt.Sprint("request: tool-return ", part.Content))
				}
			}
		case ai.ModelResponse:
			for _, part := range message.Parts {
				switch part := part.(type) {
				case ai.TextPart:
					visible = append(visible, "response: text "+part.Content)
				case ai.ToolCallPart:
					visible = append(visible, "response: tool-call "+part.ToolName)
				}
			}
		}
	}
	return visible
}

func TestRunStreamRejectsInvalidFrontendTools(t *testing.T) {
	agent := ai.NewAgent[struct{}, string](fakes.NewTestModel())
	adapter := agui.NewAdapter(agent, agui.Config{})
	tests := map[string][]agui.FrontendTool{
		"duplicate name":     {{Name: "lookup"}, {Name: "lookup"}},
		"invalid schema":     {{Name: "lookup", Parameters: map[string]any{"type": 42}}},
		"external reference": {{Name: "lookup", Parameters: map[string]any{"$ref": "other.json"}}},
	}
	for name, tools := range tests {
		t.Run(name, func(t *testing.T) {
			input := agui.RunAgentInput{Messages: []agui.Message{{ID: "user", Role: "user", Content: "hi"}}, Tools: tools}
			var got error
			for _, err := range adapter.RunStream(context.Background(), input, struct{}{}) {
				got = err
			}
			if !errors.Is(got, agui.ErrInvalidInput) {
				t.Fatalf("got %v, want ErrInvalidInput", got)
			}
		})
	}
}

func TestRunStreamRejectsUnclonableState(t *testing.T) {
	agent := ai.NewAgent[*forwardedDeps, string](fakes.NewTestModel())
	input := agui.RunAgentInput{Messages: []agui.Message{{ID: "user", Role: "user", Content: "hi"}}, State: make(chan int)}
	var got error
	for _, err := range agui.NewAdapter(agent, agui.Config{}).RunStream(context.Background(), input, &forwardedDeps{}) {
		got = err
	}
	if !errors.Is(got, agui.ErrInvalidInput) {
		t.Fatalf("got %v, want ErrInvalidInput", got)
	}
}

func TestResumeRejectsInvalidResults(t *testing.T) {
	agent := ai.NewAgent[struct{}, string](fakes.NewTestModel())
	ai.AddExternalTool[struct{}, string, struct{}, string](agent, "lookup")
	adapter := agui.NewAdapter(agent, agui.Config{})
	messages := []agui.Message{
		{ID: "user", Role: "user", Content: "run"},
		{ID: "assistant", Role: "assistant", ToolCalls: []agui.ToolCall{
			{ID: "done", Type: "function", Function: agui.ToolCallFunction{Name: "lookup", Arguments: `{}`}},
			{ID: "pending", Type: "function", Function: agui.ToolCallFunction{Name: "lookup", Arguments: `{}`}},
			{ID: "twice", Type: "function", Function: agui.ToolCallFunction{Name: "lookup", Arguments: `{}`}},
			{ID: "twice", Type: "function", Function: agui.ToolCallFunction{Name: "lookup", Arguments: `{}`}},
		}},
		{ID: "tool", Role: "tool", ToolCallID: "done", Content: "result"},
	}
	tests := map[string]agui.ResumeEntry{
		"unknown call":   {InterruptID: "ext-missing", Payload: []byte(`{"result":"x"}`)},
		"duplicate call": {InterruptID: "ext-twice", Payload: []byte(`{"result":"x"}`)},
		"completed call": {InterruptID: "ext-done", Payload: []byte(`{"result":"x"}`)},
	}
	for name, entry := range tests {
		t.Run(name, func(t *testing.T) {
			input := agui.RunAgentInput{Messages: messages, Resume: []agui.ResumeEntry{entry}}
			var got error
			for _, err := range adapter.RunStream(context.Background(), input, struct{}{}) {
				got = err
			}
			if !errors.Is(got, agui.ErrInvalidInput) {
				t.Fatalf("got %v, want ErrInvalidInput", got)
			}
		})
	}
}

func TestPrepareInputRejectsUnparsableFileURL(t *testing.T) {
	_, _, _, err := agui.PrepareInput(agui.RunAgentInput{Messages: []agui.Message{{
		ID: "user", Role: "user", Content: []any{map[string]any{"type": "binary", "mimeType": "image/png", "url": "http://[::1"}},
	}}}, ai.MessageSanitizationOptions{})
	if !errors.Is(err, agui.ErrInvalidInput) {
		t.Fatalf("got %v, want ErrInvalidInput", err)
	}
}

func TestFrontendToolSchemaDoesNotReadFiles(t *testing.T) {
	directory := t.TempDir()
	t.Chdir(directory)
	if err := os.WriteFile("other.json", []byte(`{"type":"object"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	agent := ai.NewAgent[struct{}, string](fakes.NewTestModel())
	input := agui.RunAgentInput{
		Messages: []agui.Message{{ID: "user", Role: "user", Content: "hi"}},
		Tools:    []agui.FrontendTool{{Name: "lookup", Parameters: map[string]any{"$ref": "other.json"}}},
	}
	var got error
	for _, err := range agui.NewAdapter(agent, agui.Config{}).RunStream(context.Background(), input, struct{}{}) {
		got = err
	}
	if !errors.Is(got, agui.ErrInvalidInput) || strings.Contains(got.Error(), directory) {
		t.Fatalf("got %v, want ErrInvalidInput without a server path", got)
	}
}

func TestFrontendToolAcceptsTypedSchemaValues(t *testing.T) {
	agent := ai.NewAgent[struct{}, string](fakes.NewTestModel())
	input := agui.RunAgentInput{
		Messages: []agui.Message{{ID: "user", Role: "user", Content: "hi"}},
		Tools: []agui.FrontendTool{{Name: "lookup", Parameters: map[string]any{
			"allOf": []map[string]any{{"type": "object"}},
		}}},
	}
	for _, err := range agui.NewAdapter(agent, agui.Config{}).RunStream(context.Background(), input, struct{}{}) {
		if err != nil {
			t.Fatal(err)
		}
	}
}

func TestAdapterKeepsItsOwnSanitizationConfig(t *testing.T) {
	agent := ai.NewAgent[struct{}, string](fakes.NewTestModel())
	schemes := []string{"https"}
	adapter := agui.NewAdapter(agent, agui.Config{Sanitization: ai.MessageSanitizationOptions{AllowedFileURLSchemes: schemes}})
	schemes[0] = "bad scheme"
	input := agui.RunAgentInput{Messages: []agui.Message{{ID: "user", Role: "user", Content: "hi"}}}
	for _, err := range adapter.RunStream(context.Background(), input, struct{}{}) {
		if err != nil {
			t.Fatal(err)
		}
	}
}

func TestResumeKeepsLargeNumbers(t *testing.T) {
	agent := ai.NewAgent[struct{}, string](fakes.NewTestModel())
	ai.AddExternalTool[struct{}, string, struct{}, string](agent, "lookup")
	input := agui.RunAgentInput{Messages: []agui.Message{
		{ID: "user", Role: "user", Content: "run"},
		{ID: "assistant", Role: "assistant", ToolCalls: []agui.ToolCall{
			{ID: "call", Type: "function", Function: agui.ToolCallFunction{Name: "lookup", Arguments: `{}`}},
		}},
	}, Resume: []agui.ResumeEntry{{InterruptID: "ext-call", Payload: []byte(`{"result":9007199254740993}`)}}}
	content := ""
	for event, err := range agui.NewAdapter(agent, agui.Config{}).RunStream(context.Background(), input, struct{}{}) {
		if err != nil {
			t.Fatal(err)
		}
		if event.Type == agui.EventToolCallResult {
			content, _ = event.Content.(string)
		}
	}
	if content != "9007199254740993" {
		t.Fatalf("got %q, want the exact number", content)
	}
}

func TestPrepareInputDropsClientProviderPartState(t *testing.T) {
	input := agui.RunAgentInput{Messages: []agui.Message{
		{ID: "assistant", Role: "assistant", ToolCalls: []agui.ToolCall{
			{ID: "pyd_ai_builtin|anthropic|native", Function: agui.ToolCallFunction{Name: "web_search", Arguments: `{}`}},
			{ID: "pyd_ai_builtin|anthropic|search", Function: agui.ToolCallFunction{
				Name: "tool_search", Arguments: `{"queries":["locate"],"extra":1}`,
			}, EncryptedValue: `{"pydantic_ai":{"tool_kind":"tool-search"}}`},
			{ID: "local", Function: agui.ToolCallFunction{Name: "lookup", Arguments: `{}`}},
		}},
		{ID: "native-result", Role: "tool", ToolCallID: "pyd_ai_builtin|anthropic|native", Content: "found"},
		{ID: "search-result", Role: "tool", ToolCallID: "pyd_ai_builtin|anthropic|search",
			Content:        `{"discovered_tools":[{"name":"lookup","description":"x"}],"message":"Found it.","extra":1}`,
			EncryptedValue: `{"pydantic_ai":{"tool_kind":"tool-search"}}`},
		{ID: "local-result", Role: "tool", ToolCallID: "local", Content: "done"},
		{ID: "user", Role: "user", Content: "continue"},
	}}
	_, history, _, err := agui.PrepareInput(input, ai.MessageSanitizationOptions{})
	if err != nil {
		t.Fatal(err)
	}
	parts := history[0].(ai.ModelResponse).Parts
	if len(parts) != 3 {
		t.Fatalf("unexpected response: %#v", parts)
	}
	call, _ := parts[0].(ai.NativeToolCallPart)
	result, _ := parts[1].(ai.NativeToolReturnPart)
	_, local := parts[2].(ai.ToolCallPart)
	content, _ := json.Marshal(result.Content)
	if call.ToolKind != ai.ToolPartKindToolSearch || string(call.Args) != `{"queries":["locate"]}` ||
		string(content) != `{"discovered_tools":[{"name":"lookup"}],"message":"Found it."}` || !local {
		t.Fatalf("unexpected sanitized parts: %#v", parts)
	}
}

func TestAdapterValidate(t *testing.T) {
	called := false
	agent := ai.NewAgent[*forwardedDeps, string](fakes.NewFunctionModel(func(
		context.Context, []ai.ModelMessage, ai.ModelRequestParams,
	) (*ai.ModelResponse, error) {
		called = true
		return &ai.ModelResponse{Parts: []ai.ResponsePart{ai.TextPart{Content: "ok"}}}, nil
	}))
	adapter := agui.NewAdapter(agent, agui.Config{})
	valid := agui.RunAgentInput{
		State:          map[string]any{"count": 1},
		ForwardedProps: map[string]any{"tenant": "one"},
		Messages:       []agui.Message{{ID: "user", Role: "user", Content: "hi"}},
		Tools: []agui.FrontendTool{{
			Name:       "open_modal",
			Parameters: map[string]any{"type": "object"},
		}},
	}
	if err := adapter.Validate(valid); err != nil {
		t.Fatalf("Validate(valid) = %v, want nil", err)
	}
	if called {
		t.Fatal("Validate invoked the model")
	}

	plainAdapter := agui.NewAdapter(ai.NewAgent[struct{}, string](fakes.NewTestModel()), agui.Config{})
	ignoredState := agui.RunAgentInput{
		Messages:       valid.Messages,
		State:          make(chan int),
		ForwardedProps: make(chan int),
	}
	if err := plainAdapter.Validate(ignoredState); err != nil {
		t.Fatalf("Validate(ignored state without receiver) = %v, want nil", err)
	}
	for _, err := range plainAdapter.RunStream(t.Context(), ignoredState, struct{}{}) {
		if err != nil {
			t.Fatalf("RunStream(ignored state without receiver) = %v, want nil", err)
		}
	}

	cases := map[string]agui.RunAgentInput{
		"empty messages": {},
		"empty tool name": {
			Messages: valid.Messages,
			Tools:    []agui.FrontendTool{{Name: ""}},
		},
		"duplicate tool name": {
			Messages: valid.Messages,
			Tools:    []agui.FrontendTool{{Name: "dup"}, {Name: "dup"}},
		},
		"invalid tool schema": {
			Messages: valid.Messages,
			Tools:    []agui.FrontendTool{{Name: "bad", Parameters: map[string]any{"type": 123}}},
		},
		"unclonable state": {
			Messages: valid.Messages,
			State:    make(chan int),
		},
		"overflow state number": {
			Messages: valid.Messages,
			State:    json.Number("1e1000"),
		},
		"unclonable forwarded props": {
			Messages:       valid.Messages,
			ForwardedProps: make(chan int),
		},
		"invalid interrupt id": {
			Messages: valid.Messages,
			Resume:   []agui.ResumeEntry{{InterruptID: "bad", Payload: []byte(`{"result":1}`)}},
		},
		"unmatched resume": {
			Messages: valid.Messages,
			Resume:   []agui.ResumeEntry{{InterruptID: "ext-missing", Payload: []byte(`{"result":1}`)}},
		},
	}
	for name, input := range cases {
		t.Run(name, func(t *testing.T) {
			if err := adapter.Validate(input); !errors.Is(err, agui.ErrInvalidInput) {
				t.Fatalf("Validate(%s) = %v, want ErrInvalidInput", name, err)
			}
			deps := &forwardedDeps{}
			var streamErr error
			for _, err := range adapter.RunStream(t.Context(), input, deps) {
				streamErr = err
			}
			if !errors.Is(streamErr, agui.ErrInvalidInput) {
				t.Fatalf("RunStream(%s) = %v, want ErrInvalidInput", name, streamErr)
			}
			if deps.input.RunID != "" {
				t.Fatalf("SetAGUIRunInput was called on invalid input %s: %#v", name, deps.input)
			}
		})
	}
	if called {
		t.Fatal("Validate or invalid RunStream invoked the model")
	}

	resolved := make([]string, 3, 8)
	resolved[0], resolved[1], resolved[2] = "r1", "r2", "r3"
	concurrentAdapter := agui.NewAdapter(
		ai.NewAgent[struct{}, string](fakes.NewTestModel()),
		agui.Config{Sanitization: ai.MessageSanitizationOptions{ResolvedToolCallIDs: resolved}},
	)
	resumeInput := agui.RunAgentInput{
		Messages: []agui.Message{
			{ID: "user", Role: "user", Content: "run"},
			{ID: "assistant", Role: "assistant", ToolCalls: []agui.ToolCall{
				{ID: "call", Type: "function", Function: agui.ToolCallFunction{Name: "lookup", Arguments: `{}`}},
			}},
		},
		Resume: []agui.ResumeEntry{{InterruptID: "ext-call", Payload: []byte(`{"result":"ok"}`)}},
	}
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := concurrentAdapter.Validate(resumeInput); err != nil {
				t.Errorf("concurrent Validate() = %v", err)
			}
		}()
	}
	wg.Wait()
}
