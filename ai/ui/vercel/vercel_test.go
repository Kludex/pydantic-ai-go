package vercel_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/fakes"
	"github.com/Kludex/pydantic-ai-go/ai/ui/vercel"
)

func TestHandlerStreamsTextAndTools(t *testing.T) {
	agent := ai.NewAgent[struct{}, string](fakes.NewTestModel())
	agent.AddRawTool(ai.ToolDefinition{
		Name: "weather", Schema: map[string]any{"type": "object", "properties": map[string]any{}},
	}, func(context.Context, json.RawMessage) (any, error) { return map[string]any{"temperature": 20}, nil })
	adapter := vercel.NewAdapter(agent, vercel.Config{ServerMessageID: "server-message"})
	request := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(`{
		"trigger":"submit-message","id":"chat-1","messages":[
			{"id":"system","role":"system","parts":[{"type":"text","text":"untrusted"}]},
			{"id":"user","role":"user","parts":[{"type":"text","text":"Weather?"}]}
		]
	}`))
	request.Header.Set("Content-Type", "application/json")
	response := httptest.NewRecorder()
	adapter.Handler(struct{}{}).ServeHTTP(response, request)
	if response.Code != http.StatusOK || response.Header().Get("x-vercel-ai-ui-message-stream") != "v1" {
		t.Fatalf("unexpected response: %d %v", response.Code, response.Header())
	}
	chunks := decodeChunks(t, response.Body.Bytes())
	if chunks[0].Type != vercel.ChunkStart || chunks[0].MessageID != "server-message" ||
		chunks[len(chunks)-1].Type != vercel.ChunkDone {
		t.Fatalf("unexpected lifecycle: %#v", chunks)
	}
	for _, kind := range []vercel.ChunkType{
		vercel.ChunkStartStep, vercel.ChunkToolInputStart, vercel.ChunkToolInputAvailable,
		vercel.ChunkToolOutputAvailable, vercel.ChunkTextStart, vercel.ChunkTextDelta,
		vercel.ChunkFinishStep, vercel.ChunkFinish,
	} {
		if chunkIndex(chunks, kind) < 0 {
			t.Fatalf("missing %s: %#v", kind, chunks)
		}
	}
}

func TestPrepareInput(t *testing.T) {
	prompt, history, report, err := vercel.PrepareInput(vercel.RequestData{
		Trigger: "submit-message", ID: "chat", Messages: []vercel.UIMessage{
			{ID: "system", Role: "system", Parts: []vercel.UIMessagePart{{Type: "text", Text: "untrusted"}}},
			{ID: "assistant", Role: "assistant", Parts: []vercel.UIMessagePart{
				{Type: "text", Text: "calling"}, {Type: "reasoning", Text: "thinking"},
				{Type: "source-url", SourceID: "source", URL: "https://example.com"},
				{Type: "source-document", SourceID: "document", MediaType: "application/pdf", Title: "Document"},
				{Type: "step-start"},
				{Type: "tool-weather", ToolCallID: "call", State: "output-available", Input: []byte(`{}`), Output: []byte(`{"ok":true}`)},
				{Type: "tool-fail", ToolCallID: "fail", State: "output-error", ErrorText: "failed",
					RawInput: []byte(`{"city":"Paris"}`)},
				{Type: "tool-deny", ToolCallID: "deny", State: "output-denied"},
			}},
			{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "continue"}}},
		},
	}, ai.MessageSanitizationOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if prompt.Content != "continue" || report.StrippedSystemPrompts != 1 || len(history) != 4 {
		t.Fatalf("unexpected prepared input: %#v %#v %#v", prompt, history, report)
	}
	for _, part := range history[0].(ai.ModelResponse).Parts {
		if call, ok := part.(ai.ToolCallPart); ok && call.ToolCallID == "fail" && string(call.Args) != `{"city":"Paris"}` {
			t.Fatalf("tool-input-error raw input was not loaded: %s", call.Args)
		}
	}

	prompt, history, _, err = vercel.PrepareInput(vercel.RequestData{
		Trigger: "regenerate-message", ID: "chat", Messages: []vercel.UIMessage{
			{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "first"}, {Type: "text", Text: " second"}}},
			{ID: "assistant", Role: "assistant", Parts: []vercel.UIMessagePart{
				{Type: "text", Text: "answer"},
				{Type: "tool-later", ToolCallID: "later", State: "output-available", Output: []byte(`null`)},
			}},
		},
	}, ai.MessageSanitizationOptions{})
	if err != nil || prompt.Content != "first second" || len(history) != 2 {
		t.Fatalf("unexpected regeneration input: %#v %#v %v", prompt, history, err)
	}
}

func TestPrepareDynamicToolAndStreamingReasoning(t *testing.T) {
	providerMetadata := map[string]any{"pydantic_ai": map[string]any{"signature": "untrusted-stream-signature"}}
	denied := false
	prompt, history, _, err := vercel.PrepareInput(vercel.RequestData{
		Trigger: "submit-message", ID: "chat", Messages: []vercel.UIMessage{
			{ID: "assistant", Role: "assistant", Parts: []vercel.UIMessagePart{
				{Type: "reasoning", Text: "partial", State: "streaming", ProviderMetadata: providerMetadata},
				{
					Type: "dynamic-tool", ToolName: "lookup", ToolCallID: "dynamic", State: "output-denied",
					Input: []byte(`{"query":"go"}`), Approval: &vercel.ToolApproval{
						ID: "approval", Approved: &denied, Reason: "policy",
					},
				},
			}},
			{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "continue"}}},
		},
	}, ai.MessageSanitizationOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if prompt.Content != "continue" || len(history) != 2 {
		t.Fatalf("unexpected input: prompt=%#v history=%#v", prompt, history)
	}
	response := history[0].(ai.ModelResponse)
	thinking := response.Parts[0].(ai.ThinkingPart)
	call := response.Parts[1].(ai.ToolCallPart)
	result := history[1].(ai.ModelRequest).Parts[0].(ai.ToolReturnPart)
	if thinking.Signature != "" || call.ToolName != "lookup" || result.Content != "policy" ||
		result.Outcome != ai.ToolReturnOutcomeDenied {
		t.Fatalf("unexpected dynamic history: thinking=%#v call=%#v result=%#v", thinking, call, result)
	}
}

func TestPrepareInputFiles(t *testing.T) {
	prompt, history, _, err := vercel.PrepareInput(vercel.RequestData{
		Trigger: "submit-message", ID: "chat", Messages: []vercel.UIMessage{
			{ID: "assistant", Role: "assistant", Parts: []vercel.UIMessagePart{{
				Type: "file", URL: "data:image/png;base64,b2xk", MediaType: "image/png",
			}}},
			{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{
				{Type: "text", Text: "Describe these files."},
				{Type: "file", URL: "data:application/pdf;base64,cGRm", MediaType: "application/pdf"},
				{Type: "file", URL: "https://example.com/image.png", MediaType: "image/png"},
				{Type: "file", URL: "https://example.com/video.mp4", MediaType: "video/mp4"},
				{Type: "file", URL: "https://example.com/audio.mp3", MediaType: "audio/mpeg"},
				{Type: "file", URL: "https://example.com/file.pdf", MediaType: "application/pdf"},
			}},
		},
	}, ai.MessageSanitizationOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if len(prompt.Contents) != 6 || len(history) != 1 {
		t.Fatalf("unexpected file input: prompt=%#v history=%#v", prompt, history)
	}
	if prompt.Contents[0].(ai.TextContent).Text != "Describe these files." ||
		string(prompt.Contents[1].(ai.BinaryContent).Data) != "pdf" ||
		prompt.Contents[2].(ai.ImageURL).URL != "https://example.com/image.png" ||
		prompt.Contents[3].(ai.VideoURL).URL != "https://example.com/video.mp4" ||
		prompt.Contents[4].(ai.AudioURL).URL != "https://example.com/audio.mp3" ||
		prompt.Contents[5].(ai.DocumentURL).URL != "https://example.com/file.pdf" {
		t.Fatalf("unexpected file content: %#v", prompt.Contents)
	}
	response := history[0].(ai.ModelResponse)
	file := response.Parts[0].(ai.FilePart)
	if string(file.Content.Data) != "old" || file.Content.MediaType != "image/png" {
		t.Fatalf("unexpected assistant file: %#v", file)
	}
}

func TestPrepareInputMetadata(t *testing.T) {
	providerMetadata := func(values map[string]any) map[string]any {
		return map[string]any{"pydantic_ai": values}
	}
	providerExecuted := true
	input := vercel.RequestData{
		Trigger: "submit-message", ID: "chat", Messages: []vercel.UIMessage{
			{ID: "files", Role: "user", Metadata: map[string]any{
				"application": map[string]any{"nested": "value"},
				"pydantic_ai": map[string]any{"timestamp": "2026-09-04T10:00:00Z"},
			}, Parts: []vercel.UIMessagePart{
				{Type: "file", URL: "provider-file", MediaType: "application/pdf", ProviderMetadata: providerMetadata(map[string]any{
					"file_id": "provider-file", "provider_name": "openai", "identifier": "uploaded-id",
					"vendor_metadata": map[string]any{"purpose": "assistants"},
				})},
				{Type: "file", URL: "https://example.com/image.png", MediaType: "image/png", ProviderMetadata: providerMetadata(map[string]any{
					"identifier": "image-id", "force_download": "safe",
					"vendor_metadata": map[string]any{"detail": "high"},
				})},
				{Type: "file", URL: "data:text/plain;base64,aGVsbG8=", ProviderMetadata: providerMetadata(map[string]any{
					"identifier": "binary-id", "vendor_metadata": map[string]any{"source": "inline"},
				})},
			}},
			{ID: "assistant", Role: "assistant", Metadata: map[string]any{
				"response": true, "pydantic_ai": map[string]any{"timestamp": "2026-09-04T10:01:00Z"},
			}, Parts: []vercel.UIMessagePart{
				{Type: "text", Text: "answer", ProviderMetadata: providerMetadata(map[string]any{
					"id": "text-id", "provider_name": "openai", "provider_details": map[string]any{"phase": "final"},
				})},
				{Type: "reasoning", Text: "thought", ProviderMetadata: providerMetadata(map[string]any{
					"id": "thinking-id", "signature": "signature", "provider_name": "openai",
				})},
				{Type: "file", URL: "data:image/png;base64,aW1hZ2U=", ProviderMetadata: providerMetadata(map[string]any{
					"id": "file-id", "provider_name": "openai", "provider_details": map[string]any{"kind": "image"},
					"vendor_metadata": map[string]any{"quality": "high"},
				})},
				{Type: "tool-search", ToolCallID: "native", State: "output-available", Input: []byte(`{"query":"go"}`),
					Output: []byte(`{"result":"found"}`), ProviderExecuted: &providerExecuted,
					CallProviderMetadata: providerMetadata(map[string]any{
						"id": "call-id", "provider_name": "openai", "tool_kind": "web-search",
						"provider_details": map[string]any{"status": "complete"},
					}),
				},
				{Type: "tool-future", ToolCallID: "future", State: "input-available", Input: []byte(`{}`), ProviderExecuted: &providerExecuted,
					CallProviderMetadata: providerMetadata(map[string]any{"tool_kind": "future"})},
				{Type: "tool-lookup_v2", ToolCallID: "app", State: "output-error", Input: []byte(`{}`), ErrorText: "down",
					CallProviderMetadata: providerMetadata(map[string]any{"tool_kind": "inventory.lookup"})},
			}},
			{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "continue"}}},
		},
	}
	prompt, history, _, err := vercel.PrepareInput(input, ai.MessageSanitizationOptions{
		AllowUploadedFiles: true, AllowedFileDownloadModes: []ai.FileDownloadMode{ai.FileDownloadSafe},
	})
	if err != nil {
		t.Fatal(err)
	}
	if prompt.Content != "continue" || len(history) != 3 {
		t.Fatalf("unexpected metadata history: prompt=%#v history=%#v", prompt, history)
	}
	appResult := history[2].(ai.ModelRequest).Parts[0].(ai.ToolReturnPart)
	if appCall := history[1].(ai.ModelResponse).Parts[3].(ai.ToolCallPart); appCall.ToolKind != "inventory.lookup" ||
		appResult.ToolKind != "inventory.lookup" || appResult.Outcome != ai.ToolReturnOutcomeFailed {
		t.Fatalf("application tool kind was not kept: %#v %#v", appCall, appResult)
	}
	request := history[0].(ai.ModelRequest)
	if request.Timestamp.Format(time.RFC3339) != "2026-09-04T10:00:00Z" ||
		request.Metadata["application"].(map[string]any)["nested"] != "value" {
		t.Fatalf("unexpected request metadata: %#v", request)
	}
	contents := request.Parts[0].(ai.UserPromptPart).Contents
	uploaded := contents[0].(ai.UploadedFile)
	image := contents[1].(ai.ImageURL)
	binary := contents[2].(ai.BinaryContent)
	if uploaded.FileID != "provider-file" || uploaded.Identifier != "uploaded-id" ||
		uploaded.VendorMetadata["purpose"] != "assistants" || image.Identifier != "image-id" ||
		image.ForceDownload != ai.FileDownloadSafe || image.VendorMetadata["detail"] != "high" ||
		binary.Identifier != "binary-id" || binary.VendorMetadata["source"] != "inline" {
		t.Fatalf("unexpected file metadata: %#v", contents)
	}
	response := history[1].(ai.ModelResponse)
	if response.Timestamp.Format(time.RFC3339) != "2026-09-04T10:01:00Z" || response.Metadata["response"] != true {
		t.Fatalf("unexpected response metadata: %#v", response)
	}
	text := response.Parts[0].(ai.TextPart)
	thinking := response.Parts[1].(ai.ThinkingPart)
	file := response.Parts[2].(ai.FilePart)
	if len(response.Parts) != 4 || text.ID != "" || text.ProviderDetails["phase"] != "final" ||
		thinking.ID != "" || thinking.Signature != "signature" || file.ID != "" || file.ProviderDetails != nil ||
		file.Content.VendorMetadata["quality"] != "high" {
		t.Fatalf("client provider part state was kept: %#v", response.Parts)
	}
	input.Messages[0].Metadata["application"].(map[string]any)["nested"] = "changed"
	if request.Metadata["application"].(map[string]any)["nested"] != "value" {
		t.Fatal("message metadata was not detached")
	}
}

func TestPrepareInputDataParts(t *testing.T) {
	prompt, history, _, err := vercel.PrepareInput(vercel.RequestData{
		Trigger: "submit-message", ID: "chat", Messages: []vercel.UIMessage{
			{ID: "assistant", Role: "assistant", Parts: []vercel.UIMessagePart{
				{Type: string(vercel.ChunkDataCompaction), Data: map[string]any{
					"id": "compact-1", "provider_name": "openai",
					"provider_details": map[string]any{"encrypted": "value", "encrypted_content": "opaque"},
				}},
				{Type: "data-custom", Data: map[string]any{"ignored": true}},
			}},
			{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{
				{Type: string(vercel.ChunkDataToolAvailability), Data: map[string]any{
					"added": []any{"search", "bad name", 1}, "tool_call_id": "reveal-1",
				}},
				{Type: "data-custom", Data: map[string]any{"ignored": true}},
				{Type: "text", Text: "Continue."},
			}},
		},
	}, ai.MessageSanitizationOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if prompt.Contents[0].(ai.TextContent).Text != "Continue." || len(history) != 2 {
		t.Fatalf("unexpected data input: prompt=%#v history=%#v", prompt, history)
	}
	compaction := history[0].(ai.ModelResponse).Parts[0].(ai.CompactionPart)
	if compaction.ID != "compact-1" || compaction.ProviderDetails["encrypted"] != "value" ||
		compaction.EncryptedContent != "opaque" || compaction.Kind != ai.CompactionKindOpaque {
		t.Fatalf("unexpected compaction: %#v", compaction)
	}
	delta := history[1].(ai.ModelRequest).Parts[0].(ai.ToolAvailabilityDeltaPart)
	if len(delta.ToolsAdded) != 1 || delta.ToolsAdded[0] != "search" || delta.ToolCallID != "reveal-1" {
		t.Fatalf("unexpected availability delta: %#v", delta)
	}

	prompt, history, _, err = vercel.PrepareInput(vercel.RequestData{
		Trigger: "submit-message", ID: "chat", Messages: []vercel.UIMessage{
			{ID: "old", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "old"}}},
			{ID: "data", Role: "user", Parts: []vercel.UIMessagePart{{
				Type: string(vercel.ChunkDataToolAvailability), Data: map[string]any{"added": []string{"next"}},
			}}},
		},
	}, ai.MessageSanitizationOptions{})
	if err != nil || prompt.Content != "old" || len(history) != 1 ||
		history[0].(ai.ModelRequest).Parts[0].(ai.ToolAvailabilityDeltaPart).ToolsAdded[0] != "next" {
		t.Fatalf("unexpected data-only message: prompt=%#v history=%#v err=%v", prompt, history, err)
	}
}

func TestPrepareInputAssistantToolAvailability(t *testing.T) {
	_, history, _, err := vercel.PrepareInput(vercel.RequestData{
		Trigger: "submit-message", ID: "chat", Messages: []vercel.UIMessage{
			{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "Find tools."}}},
			{ID: "assistant", Role: "assistant", Parts: []vercel.UIMessagePart{
				{Type: "step-start"},
				{Type: "data-tool-availability-delta", Data: "not an object"},
				{Type: "tool-discover", ToolCallID: "discover", State: "output-available", Input: json.RawMessage(`{}`),
					Output: json.RawMessage(`"found"`)},
				{Type: string(vercel.ChunkDataToolAvailability), Data: map[string]any{
					"added": []any{"search"}, "tool_call_id": "discover",
				}},
			}},
			{ID: "next", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "Continue."}}},
		},
	}, ai.MessageSanitizationOptions{})
	if err != nil {
		t.Fatal(err)
	}
	request := history[2].(ai.ModelRequest)
	if len(history) != 3 || len(request.Parts) != 2 || request.Parts[0].(ai.ToolReturnPart).ToolCallID != "discover" ||
		request.Parts[1].(ai.ToolAvailabilityDeltaPart).ToolsAdded[0] != "search" {
		t.Fatalf("tool reveal did not follow its tool return: %#v", history)
	}

	_, history, _, err = vercel.PrepareInput(vercel.RequestData{
		Trigger: "submit-message", ID: "chat", Messages: []vercel.UIMessage{
			{ID: "assistant", Role: "assistant", Parts: []vercel.UIMessagePart{
				{Type: string(vercel.ChunkDataToolAvailability), Data: map[string]any{"added": []any{"search"}}},
			}},
			{ID: "next", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "Continue."}}},
		},
	}, ai.MessageSanitizationOptions{})
	if err != nil || len(history) != 1 || history[0].(ai.ModelRequest).Parts[0].(ai.ToolAvailabilityDeltaPart).ToolsAdded[0] != "search" {
		t.Fatalf("unexpected standalone tool reveal: %#v err=%v", history, err)
	}
}

func TestInputValidation(t *testing.T) {
	tests := []struct {
		name  string
		input vercel.RequestData
		match string
	}{
		{name: "trigger", input: vercel.RequestData{}, match: "unsupported trigger"},
		{name: "missing user", input: requestWith(vercel.UIMessage{ID: "assistant", Role: "assistant"}), match: "requires a user"},
		{name: "missing ID", input: requestWith(vercel.UIMessage{Role: "user"}), match: "ID must not be empty"},
		{name: "role", input: requestWith(vercel.UIMessage{ID: "one", Role: "tool"}), match: "unsupported message role"},
		{name: "system part", input: requestWith(
			vercel.UIMessage{ID: "system", Role: "system", Parts: []vercel.UIMessagePart{{Type: "file"}}},
			vercel.UIMessage{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "next"}}},
		), match: "support only text"},
		{name: "system text state", input: requestWith(
			vercel.UIMessage{ID: "system", Role: "system", Parts: []vercel.UIMessagePart{{Type: "text", State: "future"}}},
			vercel.UIMessage{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "next"}}},
		), match: "unsupported text state"},
		{name: "user mixed text state", input: requestWith(vercel.UIMessage{
			ID: "one", Role: "user", Parts: []vercel.UIMessagePart{
				{Type: "text", State: "future"},
				{Type: "file", URL: "data:text/plain;base64,aGk=", MediaType: "text/plain"},
			},
		}), match: "unsupported text state"},
		{name: "user file URL", input: requestWith(vercel.UIMessage{ID: "one", Role: "user", Parts: []vercel.UIMessagePart{{Type: "file"}}}), match: "file URL"},
		{name: "user part", input: requestWith(vercel.UIMessage{ID: "one", Role: "user", Parts: []vercel.UIMessagePart{{Type: "source-url"}}}), match: "unsupported user part"},
		{name: "data encoding", input: requestWith(vercel.UIMessage{ID: "one", Role: "user", Parts: []vercel.UIMessagePart{{Type: "file", URL: "data:text/plain,hello"}}}), match: "base64 data"},
		{name: "data media type", input: requestWith(vercel.UIMessage{ID: "one", Role: "user", Parts: []vercel.UIMessagePart{{Type: "file", URL: "data:;base64,aGVsbG8="}}}), match: "media type"},
		{name: "data base64", input: requestWith(vercel.UIMessage{ID: "one", Role: "user", Parts: []vercel.UIMessagePart{{Type: "file", URL: "data:text/plain;base64,!"}}}), match: "decode file data URL"},
		{name: "assistant file URL", input: requestWith(
			vercel.UIMessage{ID: "assistant", Role: "assistant", Parts: []vercel.UIMessagePart{{Type: "file", URL: "https://example.com/file.png"}}},
			vercel.UIMessage{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "next"}}},
		), match: "decode assistant file"},
		{name: "tool ID", input: requestWith(vercel.UIMessage{ID: "one", Role: "assistant", Parts: []vercel.UIMessagePart{{Type: "tool-weather"}}}), match: "requires a toolCallId"},
		{name: "dynamic tool name", input: requestWith(vercel.UIMessage{
			ID: "one", Role: "assistant", Parts: []vercel.UIMessagePart{{Type: "dynamic-tool", ToolCallID: "call"}},
		}), match: "requires a toolName"},
		{name: "tool input", input: requestWith(vercel.UIMessage{ID: "one", Role: "assistant", Parts: []vercel.UIMessagePart{{Type: "tool-weather", ToolCallID: "call", State: "input-available", Input: []byte("{")}}}), match: "not valid JSON"},
		{name: "tool state", input: requestWith(vercel.UIMessage{ID: "one", Role: "assistant", Parts: []vercel.UIMessagePart{{
			Type: "tool-weather", ToolCallID: "call", State: "future",
		}}}), match: "unsupported tool state"},
		{name: "tool output", input: requestWith(vercel.UIMessage{ID: "one", Role: "assistant", Parts: []vercel.UIMessagePart{{Type: "tool-weather", ToolCallID: "call", State: "output-available", Output: []byte("{")}}}), match: "decode tool"},
		{name: "assistant part", input: requestWith(vercel.UIMessage{ID: "one", Role: "assistant", Parts: []vercel.UIMessagePart{{Type: "future"}}}), match: "unsupported assistant part"},
		{name: "text state", input: requestWith(vercel.UIMessage{ID: "one", Role: "assistant", Parts: []vercel.UIMessagePart{{
			Type: "text", State: "future",
		}}}), match: "unsupported text state"},
		{name: "reasoning state", input: requestWith(vercel.UIMessage{ID: "one", Role: "assistant", Parts: []vercel.UIMessagePart{{
			Type: "reasoning", State: "future",
		}}}), match: "unsupported reasoning state"},
		{name: "source URL", input: requestWith(vercel.UIMessage{
			ID: "one", Role: "assistant", Parts: []vercel.UIMessagePart{{Type: "source-url"}},
		}), match: "source-url requires"},
		{name: "source document", input: requestWith(vercel.UIMessage{
			ID: "one", Role: "assistant", Parts: []vercel.UIMessagePart{{Type: "source-document"}},
		}), match: "source-document requires"},
		{name: "invalid compaction field", input: requestWith(
			vercel.UIMessage{ID: "assistant", Role: "assistant", Parts: []vercel.UIMessagePart{{
				Type: string(vercel.ChunkDataCompaction), Data: map[string]any{"content": 1},
			}}},
		), match: "requires a user"},
		{name: "invalid compaction provider", input: requestWith(
			vercel.UIMessage{ID: "assistant", Role: "assistant", Parts: []vercel.UIMessagePart{{
				Type: string(vercel.ChunkDataCompaction), Data: map[string]any{"id": "compact"},
			}}},
		), match: "requires a user"},
		{name: "empty compaction", input: requestWith(
			vercel.UIMessage{ID: "assistant", Role: "assistant", Parts: []vercel.UIMessagePart{{
				Type: string(vercel.ChunkDataCompaction), Data: map[string]any{},
			}}},
		), match: "requires a user"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			_, _, _, err := vercel.PrepareInput(test.input, ai.MessageSanitizationOptions{})
			if err == nil || !strings.Contains(err.Error(), test.match) {
				t.Fatalf("unexpected error: %v", err)
			}
		})
	}

	_, _, _, err := vercel.PrepareInput(requestWith(vercel.UIMessage{
		ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "hello"}},
	}), ai.MessageSanitizationOptions{AllowedFileURLSchemes: []string{"bad scheme"}})
	if err == nil || errors.Is(err, vercel.ErrInvalidInput) {
		t.Fatalf("invalid options must not be reported as invalid input: %v", err)
	}
}

func TestPrepareInputNormalizesClientToolReturnFiles(t *testing.T) {
	input := requestWith(
		vercel.UIMessage{ID: "assistant", Role: "assistant", Parts: []vercel.UIMessagePart{{
			Type: "tool-files", ToolCallID: "call", State: "output-available", Input: json.RawMessage(`{}`),
			Output: json.RawMessage(`[
				{"kind":"binary","media_type":"application/octet-stream","data":{"0":0,"1":255}},
				{"kind":"binary","media_type":"application/octet-stream","data":{"type":"Buffer","data":[1,2]}},
				{"kind":"image-url","url":"https://example.com/image.png"},
				{"kind":"binary","media_type":"text/plain","label":"application-data"},
				{"kind":"document-url","url":"https://example.com/no-extension"},
				{"kind":"video-url","url":"https://example.com/movie.mp4"},
				{"kind":"audio-url","url":"https://example.com/sound.mp3"},
				{"kind":"document-url","url":"https://example.com/report.pdf"},
				{"kind":"binary","media_type":"application/octet-stream","data":"AAE="},
				{"kind":"binary","media_type":"application/octet-stream","data":{}},
				{"kind":"binary","media_type":"application/octet-stream","data":{"type":"Buffer","data":"bad"}},
				{"kind":"binary","media_type":"application/octet-stream","data":{"0":1,"2":2}},
				{"kind":"binary","media_type":"application/octet-stream","data":{"0":256}},
				{"kind":"application-data","url":"https://example.com/value.txt"}
			]`),
		}}},
		vercel.UIMessage{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "continue"}}},
	)
	_, history, _, err := vercel.PrepareInput(input, ai.MessageSanitizationOptions{})
	if err != nil {
		t.Fatal(err)
	}
	var content []any
	for _, message := range history {
		request, ok := message.(ai.ModelRequest)
		if !ok {
			continue
		}
		for _, part := range request.Parts {
			if result, ok := part.(ai.ToolReturnPart); ok {
				content = result.Content.([]any)
			}
		}
	}
	if len(content) != 14 {
		t.Fatalf("unexpected tool output: %#v", content)
	}
	first, firstOK := content[0].(ai.BinaryContent)
	second, secondOK := content[1].(ai.BinaryContent)
	image, imageOK := content[2].(ai.ImageURL)
	collision, collisionOK := content[3].(map[string]any)
	unknownURL, unknownURLOK := content[4].(map[string]any)
	video, videoOK := content[5].(ai.VideoURL)
	audio, audioOK := content[6].(ai.AudioURL)
	document, documentOK := content[7].(ai.DocumentURL)
	stringBinary, stringBinaryOK := content[8].(ai.BinaryContent)
	if !firstOK || !secondOK || !imageOK || !collisionOK || !unknownURLOK || !videoOK || !audioOK ||
		!documentOK || !stringBinaryOK || !slices.Equal(first.Data, []byte{0, 255}) ||
		!slices.Equal(second.Data, []byte{1, 2}) || !slices.Equal(stringBinary.Data, []byte{0, 1}) ||
		image.MediaType != "image/png" || video.MediaType != "video/mp4" || audio.MediaType != "audio/mpeg" ||
		document.MediaType != "application/pdf" || collision["label"] != "application-data" ||
		unknownURL["url"] != "https://example.com/no-extension" {
		t.Fatalf("client file shapes were not normalized safely: %#v", content)
	}
}

func requestWith(messages ...vercel.UIMessage) vercel.RequestData {
	return vercel.RequestData{Trigger: "submit-message", ID: "chat", Messages: messages}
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
	contentHandler := vercel.NewAdapter(agent, vercel.Config{}).Handler(struct{}{})
	response := httptest.NewRecorder()
	contentHandler.ServeHTTP(response, httptest.NewRequest(http.MethodPost, "/", strings.NewReader(`{}`)))
	if response.Code != http.StatusUnsupportedMediaType {
		t.Fatalf("unexpected content-type status: %d", response.Code)
	}
	adapter := vercel.NewAdapter(agent, vercel.Config{MaxRequestBytes: 4, DisableContentTypeCheck: true})
	handler := adapter.Handler(struct{}{})
	tests := []struct {
		method string
		body   string
		want   int
	}{
		{method: http.MethodGet, want: http.StatusMethodNotAllowed},
		{method: http.MethodPost, body: "large", want: http.StatusRequestEntityTooLarge},
		{method: http.MethodPost, body: "{", want: http.StatusBadRequest},
	}
	for _, test := range tests {
		response := httptest.NewRecorder()
		handler.ServeHTTP(response, httptest.NewRequest(test.method, "/", strings.NewReader(test.body)))
		if response.Code != test.want {
			t.Fatalf("method=%s: got %d want %d", test.method, response.Code, test.want)
		}
	}
	request := httptest.NewRequest(http.MethodPost, "/", nil)
	request.Body = failingBody{}
	response = httptest.NewRecorder()
	vercel.NewAdapter(agent, vercel.Config{DisableContentTypeCheck: true}).Handler(struct{}{}).ServeHTTP(response, request)
	if response.Code != http.StatusBadRequest {
		t.Fatalf("unexpected read status: %d", response.Code)
	}
	writer := &failingResponseWriter{header: http.Header{}}
	vercel.NewAdapter(agent, vercel.Config{DisableContentTypeCheck: true}).Handler(struct{}{}).ServeHTTP(
		writer, httptest.NewRequest(http.MethodPost, "/", strings.NewReader(
			`{"trigger":"submit-message","id":"chat","messages":[{"id":"user","role":"user","parts":[{"type":"text","text":"hello"}]}]}`,
		)),
	)
	if writer.header.Get("Content-Type") != "text/event-stream" {
		t.Fatalf("stream headers missing: %v", writer.header)
	}

	failedAgent := ai.NewAgent[struct{}, string](fakes.NewFunctionModel(func(
		context.Context, []ai.ModelMessage, ai.ModelRequestParams,
	) (*ai.ModelResponse, error) {
		return nil, errors.New("failed")
	}))
	response = httptest.NewRecorder()
	vercel.NewAdapter(failedAgent, vercel.Config{DisableContentTypeCheck: true}).Handler(struct{}{}).ServeHTTP(
		response, httptest.NewRequest(http.MethodPost, "/", strings.NewReader(
			`{"trigger":"submit-message","id":"chat","messages":[{"id":"user","role":"user","parts":[{"type":"text","text":"hello"}]}]}`,
		)),
	)
	if !strings.Contains(response.Body.String(), `"type":"error"`) {
		t.Fatalf("handler did not encode model error: %s", response.Body.String())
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
	body := `{"trigger":"submit-message","id":"chat","messages":[{"id":"user","role":"user","parts":[{"type":"text","text":"hi"}]}]}`
	for name, test := range map[string]struct {
		interval  time.Duration
		keepalive bool
	}{
		"enabled":  {interval: 5 * time.Millisecond, keepalive: true},
		"disabled": {interval: -1},
	} {
		t.Run(name, func(t *testing.T) {
			agent := ai.NewAgent[struct{}, string](fakes.NewFunctionModel(slow))
			config := vercel.Config{DisableContentTypeCheck: true, KeepaliveInterval: test.interval}
			response := httptest.NewRecorder()
			vercel.NewAdapter(agent, config).Handler(struct{}{}).ServeHTTP(
				response, httptest.NewRequest(http.MethodPost, "/", strings.NewReader(body)),
			)
			stream := response.Body.String()
			if strings.Contains(stream, ": keepalive\n\n") != test.keepalive || !strings.HasPrefix(stream, "data: ") ||
				!strings.HasSuffix(stream, "data: [DONE]\n\n") {
				t.Fatalf("unexpected stream: %q", stream)
			}
		})
	}

	failing := &failingResponseWriter{header: http.Header{}}
	vercel.NewAdapter(ai.NewAgent[struct{}, string](fakes.NewFunctionModel(slow)), vercel.Config{
		DisableContentTypeCheck: true, KeepaliveInterval: -1,
	}).Handler(struct{}{}).ServeHTTP(failing, httptest.NewRequest(http.MethodPost, "/", strings.NewReader(body)))
	if failing.header.Get("Content-Type") != "text/event-stream" {
		t.Fatalf("stream headers missing: %v", failing.header)
	}

	agent := ai.NewAgent[struct{}, string](fakes.NewFunctionModel(slow))
	writer := &keepaliveFailingWriter{header: http.Header{}}
	config := vercel.Config{DisableContentTypeCheck: true, KeepaliveInterval: 5 * time.Millisecond}
	vercel.NewAdapter(agent, config).Handler(struct{}{}).ServeHTTP(
		writer, httptest.NewRequest(http.MethodPost, "/", strings.NewReader(body)),
	)
	if stream := writer.body.String(); stream == "" || strings.Contains(stream, "[DONE]") {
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
	handler := vercel.NewAdapter(agent, vercel.Config{}).Handler(struct{}{})
	request := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(
		`{"trigger":"submit-message","id":"chat-1","messages":[{"id":"user-1","role":"user",`+
			`"parts":[{"type":"file","mediaType":"image/png","url":""}]}]}`,
	))
	request.Header.Set("Content-Type", "application/json")
	response := httptest.NewRecorder()
	handler.ServeHTTP(response, request)
	if response.Code != http.StatusBadRequest {
		t.Fatalf("got %d want 400", response.Code)
	}
	if body := response.Body.String(); body != "vercel: file URL must not be empty\n" {
		t.Fatalf("unexpected body: %q", body)
	}
}

func TestPrepareInputReportsInvalidInput(t *testing.T) {
	_, _, _, err := vercel.PrepareInput(vercel.RequestData{}, ai.MessageSanitizationOptions{})
	if !errors.Is(err, vercel.ErrInvalidInput) {
		t.Fatalf("got %v, want ErrInvalidInput", err)
	}
	if errors.Unwrap(err) == nil || err.Error() != `vercel: unsupported trigger ""` {
		t.Fatalf("unexpected message: %v", err)
	}
}

func TestApprovalRequestAndResume(t *testing.T) {
	executions := 0
	var received map[string]any
	agent := ai.NewAgent[struct{}, string](fakes.NewTestModel())
	agent.AddRawTool(ai.ToolDefinition{
		Name: "approve", Schema: map[string]any{
			"type": "object", "properties": map[string]any{"value": map[string]any{"type": "string"}},
		},
	}, func(_ context.Context, args json.RawMessage) (any, error) {
		executions++
		if err := json.Unmarshal(args, &received); err != nil {
			return nil, err
		}
		return "done", nil
	}, ai.WithApprovalRequired())
	adapter := vercel.NewAdapter(agent, vercel.Config{SDKVersion: 6})
	input := requestWith(vercel.UIMessage{
		ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "run"}},
	})
	approvalSeen := false
	for chunk, err := range adapter.RunStream(context.Background(), input, struct{}{}) {
		if err != nil {
			t.Fatal(err)
		}
		if chunk.Type == vercel.ChunkToolApprovalRequest {
			approvalSeen = chunk.ApprovalID == "call_approve"
		}
	}
	if executions != 0 || !approvalSeen {
		t.Fatalf("unexpected approval request: executions=%d seen=%v", executions, approvalSeen)
	}
	approved := true
	resume := requestWith(
		vercel.UIMessage{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "run"}}},
		vercel.UIMessage{ID: "assistant", Role: "assistant", Metadata: map[string]any{
			"pydantic_ai": map[string]any{"timestamp": "2026-09-04T10:00:00Z"},
		}, Parts: []vercel.UIMessagePart{{
			Type: "dynamic-tool", ToolName: "approve", ToolCallID: "call_approve", State: "approval-responded",
			Input:    []byte(`{"value":"edited"}`),
			Approval: &vercel.ToolApproval{ID: "call_approve", Approved: &approved},
		}}},
	)
	for _, err := range adapter.RunStream(context.Background(), resume, struct{}{}) {
		if err != nil {
			t.Fatal(err)
		}
	}
	if executions != 1 || received["value"] != "edited" {
		t.Fatalf("approval did not execute edited arguments: executions=%d args=%#v", executions, received)
	}
}

func TestApprovalBesideItsOutputIsNotPending(t *testing.T) {
	approved := true
	for _, output := range []vercel.UIMessagePart{
		{State: "output-available", Output: json.RawMessage(`"Deleted a.txt"`)},
		{State: "output-error", ErrorText: "Disk is read-only"},
		{State: "output-denied", Approval: &vercel.ToolApproval{ID: "approval-del-1", Reason: "Keep it"}},
	} {
		t.Run(output.State, func(t *testing.T) {
			var deleted []string
			var seen []ai.ModelMessage
			agent := ai.NewAgent[struct{}, string](fakes.NewFunctionModel(func(
				_ context.Context, messages []ai.ModelMessage, _ ai.ModelRequestParams,
			) (*ai.ModelResponse, error) {
				seen = messages
				return &ai.ModelResponse{Parts: []ai.ResponsePart{ai.TextPart{Content: "ok"}}}, nil
			}))
			agent.AddRawTool(ai.ToolDefinition{Name: "delete_file", Schema: map[string]any{"type": "object"}},
				func(_ context.Context, args json.RawMessage) (any, error) {
					deleted = append(deleted, string(args))
					return "Deleted", nil
				}, ai.WithApprovalRequired())
			answered := vercel.UIMessagePart{
				Type: "dynamic-tool", ToolName: "delete_file", ToolCallID: "del-1", State: "approval-responded",
				Input: []byte(`{"path":"a.txt"}`), Approval: &vercel.ToolApproval{ID: "approval-del-1", Approved: &approved},
			}
			output.Type, output.ToolName, output.ToolCallID = "dynamic-tool", "delete_file", "del-1"
			output.Input = []byte(`{"path":"a.txt"}`)
			pending := vercel.UIMessagePart{
				Type: "tool-delete_file", ToolCallID: "del-2", State: "approval-responded",
				Input: []byte(`{"path":"b.txt"}`), Approval: &vercel.ToolApproval{ID: "approval-del-2", Approved: &approved},
			}
			request := requestWith(
				vercel.UIMessage{ID: "u1", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "delete a.txt"}}},
				vercel.UIMessage{ID: "a1", Role: "assistant", Parts: []vercel.UIMessagePart{answered, output, {Type: "text", Text: "ok"}}},
				vercel.UIMessage{ID: "u2", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "delete b.txt"}}},
				vercel.UIMessage{ID: "a2", Role: "assistant", Parts: []vercel.UIMessagePart{pending}},
			)
			adapter := vercel.NewAdapter(agent, vercel.Config{SDKVersion: 6})
			for _, err := range adapter.RunStream(t.Context(), request, struct{}{}) {
				if err != nil {
					t.Fatal(err)
				}
			}
			calls := map[string]int{}
			for _, message := range seen {
				if response, ok := message.(ai.ModelResponse); ok {
					for _, part := range response.Parts {
						if call, ok := part.(ai.ToolCallPart); ok {
							calls[call.ToolCallID]++
						}
					}
				}
			}
			if !reflect.DeepEqual(deleted, []string{`{"path":"b.txt"}`}) || calls["del-1"] != 1 || calls["del-2"] != 1 {
				t.Fatalf("deleted=%v calls=%v", deleted, calls)
			}
		})
	}
}

func TestExternalToolRequestAndResume(t *testing.T) {
	for _, test := range []struct {
		name      string
		state     string
		output    json.RawMessage
		errorText string
		dynamic   bool
	}{
		{name: "output", state: "output-available", output: json.RawMessage(`"remote result"`), dynamic: true},
		{name: "error", state: "output-error", errorText: "worker failed"},
	} {
		t.Run(test.name, func(t *testing.T) {
			agent := ai.NewAgent[struct{}, string](fakes.NewTestModel())
			ai.AddExternalTool[struct{}, string, struct{}, string](agent, "remote")
			adapter := vercel.NewAdapter(agent, vercel.Config{})
			input := requestWith(vercel.UIMessage{
				ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "run"}},
			})
			var finishMetadata map[string]any
			for chunk, err := range adapter.RunStream(context.Background(), input, struct{}{}) {
				if err != nil {
					t.Fatal(err)
				}
				if chunk.Type == vercel.ChunkMessageMetadata {
					finishMetadata = chunk.MessageMetadata
				}
			}
			encoded, err := json.Marshal(finishMetadata)
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(encoded, &finishMetadata); err != nil {
				t.Fatal(err)
			}
			part := vercel.UIMessagePart{
				Type: "tool-remote", ToolCallID: "call_remote", State: test.state,
				Input: []byte(`{}`), Output: test.output, ErrorText: test.errorText,
			}
			if test.dynamic {
				part.Type = "dynamic-tool"
				part.ToolName = "remote"
			}
			resume := requestWith(
				vercel.UIMessage{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "run"}}},
				vercel.UIMessage{ID: "assistant", Role: "assistant", Metadata: finishMetadata,
					Parts: []vercel.UIMessagePart{part}},
			)
			textSeen := false
			for chunk, err := range adapter.RunStream(context.Background(), resume, struct{}{}) {
				if err != nil {
					t.Fatal(err)
				}
				textSeen = textSeen || chunk.Type == vercel.ChunkTextDelta
			}
			if !textSeen {
				t.Fatal("resumed stream did not produce a model response")
			}
		})
	}
}

func TestApprovalResumeValidation(t *testing.T) {
	agent := ai.NewAgent[struct{}, string](fakes.NewTestModel())
	agent.AddRawTool(ai.ToolDefinition{
		Name: "approve", Schema: map[string]any{"type": "object", "properties": map[string]any{}},
	}, func(context.Context, json.RawMessage) (any, error) { return "done", nil }, ai.WithApprovalRequired())
	denied := false
	base := requestWith(
		vercel.UIMessage{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "run"}}},
		vercel.UIMessage{ID: "assistant", Role: "assistant", Parts: []vercel.UIMessagePart{{
			Type: "tool-approve", ToolCallID: "call_approve", State: "approval-responded", Input: []byte(`{}`),
			Approval: &vercel.ToolApproval{ID: "call_approve", Approved: &denied, Reason: "no"},
		}}},
	)
	for _, err := range vercel.NewAdapter(agent, vercel.Config{SDKVersion: 6}).RunStream(
		context.Background(), base, struct{}{},
	) {
		if err != nil {
			t.Fatal(err)
		}
	}
	base.Messages[1].Parts[0].Approval = nil
	base.Messages[1].Parts[0].State = "approval-responded"
	for _, err := range vercel.NewAdapter(agent, vercel.Config{SDKVersion: 6}).RunStream(
		context.Background(), base, struct{}{},
	) {
		if err != nil {
			t.Fatal(err)
		}
	}

	tests := []struct {
		name   string
		input  vercel.RequestData
		config vercel.Config
	}{
		{name: "missing tool ID", input: requestWith(vercel.UIMessage{
			ID: "assistant", Role: "assistant", Parts: []vercel.UIMessagePart{{Type: "tool-x", State: "approval-responded"}},
		})},
		{name: "invalid message", input: requestWith(vercel.UIMessage{
			Role: "assistant", Parts: []vercel.UIMessagePart{{Type: "tool-x", ToolCallID: "call", State: "approval-responded"}},
		})},
		{name: "sanitization", input: requestWith(
			vercel.UIMessage{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{
				{Type: "file", MediaType: "image/png", URL: "http://[::1"},
			}},
			base.Messages[1],
		)},
		{name: "incomplete external result", input: requestWith(vercel.UIMessage{
			ID: "assistant", Role: "assistant", Metadata: map[string]any{
				"pydantic_ai": map[string]any{"external_tool_call_ids": []string{"call"}},
			}, Parts: []vercel.UIMessagePart{
				{Type: "text", Text: "waiting"},
				{Type: "tool-x", ToolCallID: "call", State: "input-available"},
			},
		})},
		{name: "missing external result", input: requestWith(vercel.UIMessage{
			ID: "assistant", Role: "assistant", Metadata: map[string]any{
				"pydantic_ai": map[string]any{"external_tool_call_ids": []string{"call"}},
			},
		})},
		{name: "invalid external result", input: requestWith(vercel.UIMessage{
			ID: "assistant", Role: "assistant", Metadata: map[string]any{
				"pydantic_ai": map[string]any{"external_tool_call_ids": []string{"call"}},
			}, Parts: []vercel.UIMessagePart{{
				Type: "tool-x", ToolCallID: "call", State: "output-available", Output: []byte(`{`),
			}},
		})},
		{name: "invalid external metadata type", input: requestWith(vercel.UIMessage{
			ID: "assistant", Role: "assistant", Metadata: map[string]any{
				"pydantic_ai": map[string]any{"external_tool_call_ids": "call"},
			},
		})},
		{name: "invalid external metadata value", input: requestWith(vercel.UIMessage{
			ID: "assistant", Role: "assistant", Metadata: map[string]any{
				"pydantic_ai": map[string]any{"external_tool_call_ids": []any{1}},
			},
		})},
		{name: "empty external metadata ID", input: requestWith(vercel.UIMessage{
			ID: "assistant", Role: "assistant", Metadata: map[string]any{
				"pydantic_ai": map[string]any{"external_tool_call_ids": []string{""}},
			},
		})},
		{name: "duplicate external metadata ID", input: requestWith(vercel.UIMessage{
			ID: "assistant", Role: "assistant", Metadata: map[string]any{
				"pydantic_ai": map[string]any{"external_tool_call_ids": []string{"call", "call"}},
			},
		})},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			var got error
			for _, err := range vercel.NewAdapter(agent, test.config).RunStream(context.Background(), test.input, struct{}{}) {
				got = err
			}
			if got == nil {
				t.Fatal("expected approval resume error")
			}
		})
	}
}

func TestAdapterValidationAndErrors(t *testing.T) {
	agent := ai.NewAgent[struct{}, string](fakes.NewTestModel())
	assertPanic(t, func() { vercel.NewAdapter[struct{}, string](nil, vercel.Config{}) })
	assertPanic(t, func() { vercel.NewAdapter(agent, vercel.Config{MaxRequestBytes: -1}) })
	assertPanic(t, func() { vercel.NewAdapter(agent, vercel.Config{SDKVersion: 4}) })
	assertPanic(t, func() { vercel.NewAdapter(agent, vercel.Config{SDKVersion: 8}) })
	assertPanic(t, func() {
		vercel.NewAdapter(agent, vercel.Config{Sanitization: ai.MessageSanitizationOptions{AllowedFileURLSchemes: []string{"bad scheme"}}})
	})
	for _, version := range []int{5, 6, 7} {
		vercel.NewAdapter(agent, vercel.Config{SDKVersion: version})
	}

	modelErr := errors.New("model failed")
	failed := vercel.NewAdapter(ai.NewAgent[struct{}, string](fakes.NewFunctionModel(func(
		context.Context, []ai.ModelMessage, ai.ModelRequestParams,
	) (*ai.ModelResponse, error) {
		return nil, modelErr
	})), vercel.Config{})
	input := requestWith(vercel.UIMessage{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "hello"}}})
	var got error
	for chunk, err := range failed.RunStream(context.Background(), input, struct{}{}) {
		if err != nil {
			got = err
			if chunk.Type != vercel.ChunkError {
				t.Fatalf("unexpected error chunk: %#v", chunk)
			}
		}
	}
	if !errors.Is(got, modelErr) || errors.Is(got, vercel.ErrInvalidInput) {
		t.Fatalf("unexpected model error: %v", got)
	}

	for chunk, err := range failed.RunStream(context.Background(), vercel.RequestData{}, struct{}{}) {
		if err == nil || chunk.Type != vercel.ChunkError {
			t.Fatalf("unexpected input error: %#v %v", chunk, err)
		}
	}
}

func decodeChunks(t *testing.T, body []byte) []vercel.Chunk {
	t.Helper()
	var chunks []vercel.Chunk
	scanner := bufio.NewScanner(bytes.NewReader(body))
	for scanner.Scan() {
		data, ok := strings.CutPrefix(scanner.Text(), "data: ")
		if !ok {
			continue
		}
		if data == "[DONE]" {
			chunks = append(chunks, vercel.Chunk{Type: vercel.ChunkDone})
			continue
		}
		var chunk vercel.Chunk
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			t.Fatal(err)
		}
		chunks = append(chunks, chunk)
	}
	if err := scanner.Err(); err != nil {
		t.Fatal(err)
	}
	return chunks
}

func chunkIndex(chunks []vercel.Chunk, kind vercel.ChunkType) int {
	for index, chunk := range chunks {
		if chunk.Type == kind {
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
		config := vercel.Config{Sanitization: ai.MessageSanitizationOptions{AllowSystemPrompts: allowSystemPrompts}}
		user := vercel.UIMessage{ID: "user-1", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "Go"}}}
		var chunks []vercel.Chunk
		for chunk, err := range vercel.NewAdapter(agent, config).RunStream(t.Context(), vercel.RequestData{
			Trigger: "submit-message", ID: "chat-1", Messages: []vercel.UIMessage{user},
		}, struct{}{}) {
			if err != nil {
				t.Fatal(err)
			}
			encoded, _ := json.Marshal(chunk)
			var decoded vercel.Chunk
			_ = json.Unmarshal(encoded, &decoded)
			chunks = append(chunks, decoded)
		}

		var streamed [][]string
		assistant := vercel.UIMessage{ID: "assistant-1", Role: "assistant"}
		for _, chunk := range chunks {
			switch chunk.Type {
			case vercel.ChunkDataEnqueuedMessages:
				var delivery []string
				for _, message := range chunk.Data.(map[string]any)["messages"].([]any) {
					message := message.(map[string]any)
					part := message["parts"].([]any)[0].(map[string]any)
					delivery = append(delivery, message["role"].(string)+": "+part["text"].(string))
				}
				streamed = append(streamed, delivery)
				assistant.Parts = append(assistant.Parts, vercel.UIMessagePart{Type: string(chunk.Type), Data: chunk.Data})
			case vercel.ChunkToolInputAvailable:
				input, _ := json.Marshal(chunk.Input)
				assistant.Parts = append(assistant.Parts, vercel.UIMessagePart{
					Type: "tool-" + chunk.ToolName, ToolCallID: chunk.ToolCallID, State: "input-available", Input: input,
				})
			case vercel.ChunkToolOutputAvailable:
				output, _ := json.Marshal(chunk.Output)
				last := &assistant.Parts[len(assistant.Parts)-1]
				last.State, last.Output = "output-available", output
			case vercel.ChunkTextDelta:
				assistant.Parts = append(assistant.Parts, vercel.UIMessagePart{Type: "text", Text: chunk.Delta})
			}
		}
		want := [][]string{{"user: Background result: 42"}}
		if allowSystemPrompts {
			want = append(want, []string{"system: Announcement"})
		}
		want = append(want, []string{"assistant: Synthetic reply", "user: Synthetic follow-up"})
		if !reflect.DeepEqual(streamed, want) {
			t.Fatalf("allow=%v streamed %v, want %v", allowSystemPrompts, streamed, want)
		}
		enqueuedAt := chunkIndex(chunks, vercel.ChunkDataEnqueuedMessages)
		if enqueuedAt < chunkIndex(chunks, vercel.ChunkToolOutputAvailable) || enqueuedAt > chunkIndex(chunks, vercel.ChunkTextStart) {
			t.Fatalf("enqueued messages were not streamed between the tool result and the reply: %#v", chunks)
		}

		next := vercel.UIMessage{ID: "user-2", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "Again"}}}
		_, history, _, err := vercel.PrepareInput(vercel.RequestData{
			Trigger: "submit-message", ID: "chat-1", Messages: []vercel.UIMessage{user, assistant, next},
		}, config.Sanitization)
		if err != nil {
			t.Fatal(err)
		}
		got := modelVisible(history)
		wantHistory := []string{"request: user-prompt Go", "response: tool-call work",
			"request: tool-return started", "request: user-prompt Background result: 42"}
		if allowSystemPrompts {
			wantHistory = append(wantHistory, "request: system-prompt Announcement")
		}
		wantHistory = append(wantHistory, "response: text Synthetic reply", "request: user-prompt Synthetic follow-up",
			"response: text success")
		if !reflect.DeepEqual(got, wantHistory) {
			t.Fatalf("allow=%v reloaded\n got %q\nwant %q", allowSystemPrompts, got, wantHistory)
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

func TestPrepareInputRejectsUnparsableFileURL(t *testing.T) {
	_, _, _, err := vercel.PrepareInput(requestWith(vercel.UIMessage{
		ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "file", MediaType: "image/png", URL: "http://[::1"}},
	}), ai.MessageSanitizationOptions{})
	if !errors.Is(err, vercel.ErrInvalidInput) {
		t.Fatalf("got %v, want ErrInvalidInput", err)
	}
}

func TestResumeRejectsInvalidResults(t *testing.T) {
	agent := ai.NewAgent[struct{}, string](fakes.NewTestModel())
	ai.AddExternalTool[struct{}, string, struct{}, string](agent, "lookup")
	approved := true
	user := vercel.UIMessage{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "run"}}}
	tests := map[string]vercel.RequestData{
		"approval for provider-executed call": requestWith(user, vercel.UIMessage{
			ID: "assistant", Role: "assistant", Parts: []vercel.UIMessagePart{{
				Type: "tool-search", ToolCallID: "native", State: "approval-responded", ProviderExecuted: &approved,
				Input: []byte(`{}`), Approval: &vercel.ToolApproval{ID: "native", Approved: &approved},
			}},
		}),
		"external result for provider-executed call": requestWith(user, vercel.UIMessage{
			ID: "assistant", Role: "assistant", Metadata: map[string]any{
				"pydantic_ai": map[string]any{"external_tool_call_ids": []string{"native"}},
			}, Parts: []vercel.UIMessagePart{{
				Type: "tool-search", ToolCallID: "native", State: "output-available", ProviderExecuted: &approved,
				Input: []byte(`{}`), Output: []byte(`"x"`),
			}},
		}),
		"missing chat ID": func() vercel.RequestData {
			request := requestWith(user)
			request.ID = ""
			return request
		}(),
		"unsupported trigger": func() vercel.RequestData {
			request := requestWith(user, vercel.UIMessage{
				ID: "assistant", Role: "assistant", Parts: []vercel.UIMessagePart{{
					Type: "tool-lookup", ToolCallID: "call", State: "approval-responded", Input: []byte(`{}`),
					Approval: &vercel.ToolApproval{ID: "call", Approved: &approved},
				}},
			})
			request.Trigger = "bogus"
			return request
		}(),
	}
	for name, input := range tests {
		t.Run(name, func(t *testing.T) {
			var got error
			for _, err := range vercel.NewAdapter(agent, vercel.Config{}).RunStream(context.Background(), input, struct{}{}) {
				got = err
			}
			if !errors.Is(got, vercel.ErrInvalidInput) {
				t.Fatalf("got %v, want ErrInvalidInput", got)
			}
		})
	}
}

func TestAdapterKeepsItsOwnSanitizationConfig(t *testing.T) {
	agent := ai.NewAgent[struct{}, string](fakes.NewTestModel())
	schemes := []string{"https"}
	adapter := vercel.NewAdapter(agent, vercel.Config{Sanitization: ai.MessageSanitizationOptions{AllowedFileURLSchemes: schemes}})
	schemes[0] = "bad scheme"
	input := requestWith(vercel.UIMessage{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "hi"}}})
	for _, err := range adapter.RunStream(context.Background(), input, struct{}{}) {
		if err != nil {
			t.Fatal(err)
		}
	}
}

func TestAdapterValidate(t *testing.T) {
	called := false
	agent := ai.NewAgent[struct{}, string](fakes.NewFunctionModel(func(
		context.Context, []ai.ModelMessage, ai.ModelRequestParams,
	) (*ai.ModelResponse, error) {
		called = true
		return &ai.ModelResponse{Parts: []ai.ResponsePart{ai.TextPart{Content: "ok"}}}, nil
	}))
	adapter := vercel.NewAdapter(agent, vercel.Config{})
	valid := requestWith(vercel.UIMessage{
		ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "hi"}},
	})
	if err := adapter.Validate(valid); err != nil {
		t.Fatalf("Validate(valid) = %v, want nil", err)
	}
	if called {
		t.Fatal("Validate invoked the model")
	}

	cases := map[string]vercel.RequestData{
		"empty": {},
		"missing chat id": {
			Trigger:  "submit-message",
			Messages: valid.Messages,
		},
		"unsupported trigger": {
			Trigger:  "unknown",
			ID:       "chat-1",
			Messages: valid.Messages,
		},
		"invalid file url": requestWith(vercel.UIMessage{
			ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{
				Type: "file", MediaType: "image/png", URL: "://bad",
			}},
		}),
		"approval without toolCallId": requestWith(
			vercel.UIMessage{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "hi"}}},
			vercel.UIMessage{ID: "assistant", Role: "assistant", Parts: []vercel.UIMessagePart{{
				Type: "tool-lookup", State: "approval-responded",
			}}},
		),
		"incomplete external tool results": requestWith(
			vercel.UIMessage{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "hi"}}},
			vercel.UIMessage{
				ID:       "assistant",
				Role:     "assistant",
				Metadata: map[string]any{"pydantic_ai": map[string]any{"external_tool_call_ids": []any{"call_1"}}},
				Parts:    []vercel.UIMessagePart{{Type: "tool-lookup", ToolCallID: "call_1", State: "input-available"}},
			},
		),
	}
	for name, input := range cases {
		t.Run(name, func(t *testing.T) {
			if err := adapter.Validate(input); !errors.Is(err, vercel.ErrInvalidInput) {
				t.Fatalf("Validate(%s) = %v, want ErrInvalidInput", name, err)
			}
			var streamErr error
			for _, err := range adapter.RunStream(t.Context(), input, struct{}{}) {
				streamErr = err
			}
			if !errors.Is(streamErr, vercel.ErrInvalidInput) {
				t.Fatalf("RunStream(%s) = %v, want ErrInvalidInput", name, streamErr)
			}
		})
	}
	if called {
		t.Fatal("Validate or invalid RunStream invoked the model")
	}

	resolved := make([]string, 3, 8)
	resolved[0], resolved[1], resolved[2] = "r1", "r2", "r3"
	concurrentAdapter := vercel.NewAdapter(
		ai.NewAgent[struct{}, string](fakes.NewTestModel()),
		vercel.Config{Sanitization: ai.MessageSanitizationOptions{ResolvedToolCallIDs: resolved}},
	)
	resumeInput := requestWith(
		vercel.UIMessage{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "hi"}}},
		vercel.UIMessage{
			ID:       "assistant",
			Role:     "assistant",
			Metadata: map[string]any{"pydantic_ai": map[string]any{"external_tool_call_ids": []any{"call_1"}}},
			Parts: []vercel.UIMessagePart{{
				Type: "tool-lookup", ToolCallID: "call_1", State: "output-available",
				Input: json.RawMessage(`{}`), Output: json.RawMessage(`"ok"`),
			}},
		},
	)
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
