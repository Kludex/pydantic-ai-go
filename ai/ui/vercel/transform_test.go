package vercel_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"testing"
	"time"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/ui/vercel"
)

func TestTransformStreamVariants(t *testing.T) {
	valid := true
	stream := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
		events := []ai.StreamEvent{
			ai.PartStartEvent{PartID: "text", Part: ai.TextPart{
				Content: "a", ID: "text-id", ProviderName: "openai", ProviderDetails: map[string]any{"phase": "final"},
			}},
			ai.PartDeltaEvent{PartID: "text", Delta: ai.TextPartDelta{
				ContentDelta: "b", ProviderName: "openai", ProviderDetails: map[string]any{"index": 1},
			}},
			ai.PartEndEvent{PartID: "text", Part: ai.TextPart{ID: "text-id", ProviderName: "openai"}},
			ai.PartStartEvent{PartID: "thinking", Part: ai.ThinkingPart{
				Content: "c", ID: "thinking-id", Signature: "signature", ProviderName: "anthropic",
			}},
			ai.PartDeltaEvent{PartID: "thinking", Delta: ai.ThinkingPartDelta{
				ContentDelta: "d", SignatureDelta: "next-signature", ProviderName: "anthropic",
				ProviderDetails: map[string]any{"redacted": false},
			}},
			ai.PartEndEvent{PartID: "thinking", Part: ai.ThinkingPart{
				ID: "thinking-id", Signature: "signature", ProviderName: "anthropic",
			}},
			ai.PartStartEvent{PartID: "call", Part: ai.ToolCallPart{
				ToolName: "tool", ToolCallID: "call-1", Args: []byte(`{"x":`), ID: "call-id",
				ProviderName: "openai", ToolKind: ai.ToolPartKindWebSearch,
			}},
			ai.PartDeltaEvent{PartID: "call", Delta: ai.ToolCallPartDelta{ArgsDelta: "1}"}},
			ai.PartDeltaEvent{PartID: "call", Delta: ai.ToolCallPartDelta{ToolCallID: "call-1"}},
			ai.FunctionToolCallEvent{
				Part:      ai.ToolCallPart{ToolName: "tool", ToolCallID: "call-1", Args: []byte(`{"x":1}`)},
				ArgsValid: &valid,
			},
			ai.FunctionToolResultEvent{Part: ai.ToolReturnPart{ToolCallID: "call-1", Content: map[string]any{"ok": true}}},
			ai.OutputToolCallEvent{Part: ai.ToolCallPart{ToolName: "final", ToolCallID: "call-2"}},
			ai.OutputToolResultEvent{Part: ai.RetryPromptPart{ToolCallID: "call-2", Content: "retry"}},
			ai.PartStartEvent{PartID: "native", Part: ai.NativeToolCallPart{ToolName: "search", ToolCallID: "native-1"}},
			ai.PartDeltaEvent{PartID: "native", Delta: ai.NativeToolCallPartDelta(ai.ToolCallPartDelta{ArgsDelta: `{}`})},
			ai.PartEndEvent{PartID: "native", Part: ai.NativeToolCallPart{
				ToolName: "search", ToolCallID: "native-1", Args: []byte(`{}`),
			}},
			ai.PartStartEvent{PartID: "native-return", Part: ai.NativeToolReturnPart{
				ToolCallID: "native-1", Content: "found", ProviderName: "openai",
				ProviderDetails: map[string]any{"status": "complete"}, ToolKind: ai.ToolPartKindWebSearch,
			}},
			ai.PartStartEvent{PartID: "file", Part: ai.FilePart{
				Content: ai.BinaryContent{
					Data: []byte("first"), MediaType: "image/png", VendorMetadata: map[string]any{"quality": "high"},
				},
				ID: "file-id", ProviderName: "openai", ProviderDetails: map[string]any{"kind": "image"},
			}},
			ai.PartDeltaEvent{PartID: "file", Delta: ai.FilePartDelta{Part: ai.FilePart{Content: ai.BinaryContent{
				Data: []byte("second"), MediaType: "image/png",
			}}}},
			ai.PartEndEvent{PartID: "file", Part: ai.FilePart{}},
			ai.PartStartEvent{PartID: "compaction", Part: ai.CompactionPart{
				Content: "summary", ID: "compact-1", EncryptedContent: "opaque", ProviderName: "openai",
				ProviderDetails: map[string]any{"encrypted": "value"},
			}},
			ai.ToolAvailabilityDeltaEvent{Part: ai.ToolAvailabilityDeltaPart{
				ToolsAdded: []string{"search"}, ToolCallID: "reveal-1",
			}},
			ai.FinishEvent{
				FinishReason: ai.FinishReasonToolCall, Timestamp: time.Date(2026, 9, 4, 10, 0, 0, 0, time.UTC),
				Metadata: map[string]any{"request": "metadata"},
			},
		}
		for _, event := range events {
			if !yield(event, nil) {
				return
			}
		}
	})
	var chunks []vercel.Chunk
	for chunk, err := range vercel.TransformStream(stream, "") {
		if err != nil {
			t.Fatal(err)
		}
		chunks = append(chunks, chunk)
	}
	if chunks[0].Type != vercel.ChunkStart || chunks[0].MessageID == "" ||
		chunks[len(chunks)-1].Type != vercel.ChunkDone {
		t.Fatalf("unexpected lifecycle: %#v", chunks)
	}
	for _, kind := range []vercel.ChunkType{
		vercel.ChunkTextStart, vercel.ChunkTextDelta, vercel.ChunkTextEnd,
		vercel.ChunkReasoningStart, vercel.ChunkReasoningDelta, vercel.ChunkReasoningEnd,
		vercel.ChunkToolInputStart, vercel.ChunkToolInputDelta, vercel.ChunkToolInputAvailable,
		vercel.ChunkToolOutputAvailable, vercel.ChunkToolOutputError, vercel.ChunkFile,
		vercel.ChunkDataCompaction, vercel.ChunkDataToolAvailability,
	} {
		if chunkIndex(chunks, kind) < 0 {
			t.Fatalf("missing %s: %#v", kind, chunks)
		}
	}
	finish := chunks[chunkIndex(chunks, vercel.ChunkFinish)]
	if finish.FinishReason != "tool-calls" {
		t.Fatalf("unexpected finish: %#v", finish)
	}
	var files []vercel.Chunk
	for _, chunk := range chunks {
		if chunk.Type == vercel.ChunkFile {
			files = append(files, chunk)
		}
	}
	if len(files) != 2 || files[0].URL != "data:image/png;base64,Zmlyc3Q=" ||
		files[1].URL != "data:image/png;base64,c2Vjb25k" || files[1].MediaType != "image/png" {
		t.Fatalf("unexpected files: %#v", files)
	}
	compaction := chunks[chunkIndex(chunks, vercel.ChunkDataCompaction)].Data.(map[string]any)
	if compaction["content"] != "summary" || compaction["id"] != "compact-1" ||
		compaction["provider_name"] != "openai" ||
		compaction["provider_details"].(map[string]any)["encrypted"] != "value" ||
		compaction["provider_details"].(map[string]any)["encrypted_content"] != "opaque" ||
		compaction["kind"] != "summary" {
		t.Fatalf("unexpected compaction data: %#v", compaction)
	}
	availability := chunks[chunkIndex(chunks, vercel.ChunkDataToolAvailability)].Data.(map[string]any)
	if availability["tool_call_id"] != "reveal-1" || availability["added"].([]string)[0] != "search" {
		t.Fatalf("unexpected tool availability data: %#v", availability)
	}
	textMetadata := chunks[chunkIndex(chunks, vercel.ChunkTextStart)].ProviderMetadata["pydantic_ai"].(map[string]any)
	if textMetadata["id"] != "text-id" || textMetadata["provider_name"] != "openai" ||
		textMetadata["provider_details"].(map[string]any)["phase"] != "final" {
		t.Fatalf("unexpected text metadata: %#v", textMetadata)
	}
	finishMetadata := chunks[chunkIndex(chunks, vercel.ChunkMessageMetadata)].MessageMetadata
	if finishMetadata["request"] != "metadata" ||
		finishMetadata["pydantic_ai"].(map[string]any)["timestamp"] != "2026-09-04T10:00:00Z" {
		t.Fatalf("unexpected message metadata: %#v", finishMetadata)
	}
}

func TestTransformToolResultChunks(t *testing.T) {
	data := map[string]any{"nested": map[string]any{"value": "original"}}
	metadata, err := vercel.ToolResultMetadata(
		vercel.Chunk{Type: "data-custom", ID: "data-1", Data: data},
		vercel.Chunk{Type: "data-null", Transient: true},
		vercel.Chunk{
			Type: vercel.ChunkSourceURL, SourceID: "source-1", URL: "https://example.com", Title: "Example",
			ProviderMetadata: map[string]any{"provider": map[string]any{"id": "citation"}},
		},
		vercel.Chunk{
			Type: vercel.ChunkSourceDocument, SourceID: "source-2", MediaType: "application/pdf",
			Title: "Document", Filename: "document.pdf",
		},
		vercel.Chunk{Type: vercel.ChunkFile, URL: "data:text/plain;base64,aGk=", MediaType: "text/plain"},
	)
	if err != nil {
		t.Fatal(err)
	}
	data["nested"].(map[string]any)["value"] = "changed"
	stream := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
		yield(ai.FunctionToolResultEvent{Part: ai.ToolReturnPart{
			ToolCallID: "call", Content: "done", Metadata: metadata,
		}}, nil)
	})
	var chunks []vercel.Chunk
	for chunk, err := range vercel.TransformStream(stream, "") {
		if err != nil {
			t.Fatal(err)
		}
		chunks = append(chunks, chunk)
	}
	custom := chunks[chunkIndex(chunks, "data-custom")]
	if custom.ID != "data-1" || custom.Data.(map[string]any)["nested"].(map[string]any)["value"] != "original" {
		t.Fatalf("unexpected custom data chunk: %#v", custom)
	}
	nullChunk := chunks[chunkIndex(chunks, "data-null")]
	encoded, err := json.Marshal(nullChunk)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(encoded), `"data":null`) || !strings.Contains(string(encoded), `"transient":true`) {
		t.Fatalf("unexpected null data chunk: %s", encoded)
	}
	source := chunks[chunkIndex(chunks, vercel.ChunkSourceURL)]
	document := chunks[chunkIndex(chunks, vercel.ChunkSourceDocument)]
	file := chunks[chunkIndex(chunks, vercel.ChunkFile)]
	if source.SourceID != "source-1" || source.Title != "Example" ||
		source.ProviderMetadata["provider"].(map[string]any)["id"] != "citation" ||
		document.SourceID != "source-2" || document.Filename != "document.pdf" ||
		file.MediaType != "text/plain" {
		t.Fatalf("unexpected data-carrying chunks: source=%#v document=%#v file=%#v", source, document, file)
	}
	custom.Data.(map[string]any)["nested"].(map[string]any)["value"] = "client"
	stored := metadata["pydantic_ai_go_vercel_chunks"].([]any)[0].(map[string]any)
	if stored["data"].(map[string]any)["nested"].(map[string]any)["value"] != "original" {
		t.Fatal("emitted custom data shares tool metadata")
	}
}

func TestTransformMCPApps(t *testing.T) {
	record := map[string]any{
		"resource_uri": "ui://weather", "tool_input": map[string]any{"city": "Paris"},
		"result": map[string]any{"isError": false}, "toolset_id": "weather",
	}
	extra, err := vercel.ToolResultMetadata(vercel.Chunk{Type: "data-custom", Data: "ignored"})
	if err != nil {
		t.Fatal(err)
	}
	extra[ai.MCPAppMetadataKey] = record
	stream := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
		yield(ai.FunctionToolResultEvent{Part: ai.ToolReturnPart{ToolCallID: "app", Content: "Sunny", Metadata: extra}}, nil)
		yield(ai.FunctionToolResultEvent{Part: ai.ToolReturnPart{ToolCallID: "anonymous", Content: "Sunny",
			Metadata: map[string]any{ai.MCPAppMetadataKey: map[string]any{
				"resource_uri": "ui://weather", "tool_input": map[string]any{}, "result": map[string]any{},
			}},
		}}, nil)
	})
	var apps []vercel.Chunk
	for chunk, err := range vercel.TransformStream(stream, "") {
		if err != nil {
			t.Fatal(err)
		}
		if chunk.Type == "data-custom" {
			t.Fatal("MCP Apps record did not replace other tool result chunks")
		}
		if chunk.Type == "data-mcp-apps" {
			apps = append(apps, chunk)
		}
	}
	want := []vercel.Chunk{
		{Type: "data-mcp-apps", ID: "app", Data: map[string]any{
			"resourceUri": "ui://weather", "toolInput": map[string]any{"city": "Paris"},
			"result": map[string]any{"isError": false}, "serverId": "weather", "serverHash": "weather",
		}},
		{Type: "data-mcp-apps", ID: "anonymous", Data: map[string]any{
			"resourceUri": "ui://weather", "toolInput": map[string]any{}, "result": map[string]any{},
		}},
	}
	if !reflect.DeepEqual(apps, want) {
		t.Fatalf("unexpected MCP Apps chunks:\n got %#v\nwant %#v", apps, want)
	}
}

func TestTransformCustomEvents(t *testing.T) {
	hidden := false
	stream := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
		yield(ai.NewCustomEvent("progress", map[string]int{"done": 2}).ProjectForUI(func(data map[string]int) any {
			return data["done"]
		}), nil)
		event := ai.NewCustomEvent("internal", "secret").SetUIVisible(hidden)
		yield(event, nil)
		yield(ai.NewCustomEvent("passthrough", "ignored").ProjectForUI(func(string) any {
			return vercel.Chunk{Type: "data-status", ID: "status-1", Data: map[string]any{"ready": true}}
		}), nil)
		yield(ai.NewCustomEvent("pointer", "ignored").ProjectForUI(func(string) any {
			return &vercel.Chunk{Type: "data-pointer", Data: true}
		}), nil)
		yield(ai.NewCustomEvent("nil-pointer", "ignored").ProjectForUI(func(string) any {
			return (*vercel.Chunk)(nil)
		}), nil)
		yield(ai.NewCustomEvent("invalid", "ignored").ProjectForUI(func(string) any {
			return vercel.Chunk{Type: vercel.ChunkStart}
		}), nil)
		yield(ai.NewCapabilityEvent("index", "status", 1), nil)
	})
	var custom []vercel.Chunk
	for chunk, err := range vercel.TransformStream(stream, "") {
		if err != nil {
			t.Fatal(err)
		}
		if strings.HasPrefix(string(chunk.Type), "data-") {
			custom = append(custom, chunk)
		}
	}
	if len(custom) != 5 || custom[0].Type != "data-progress" || custom[0].Data != 2 ||
		custom[1].Type != "data-status" || custom[1].ID != "status-1" || custom[2].Type != "data-pointer" ||
		custom[3].Type != "data-nil-pointer" || custom[4].Type != "data-invalid" {
		t.Fatalf("unexpected custom chunks: %#v", custom)
	}
}

func TestToolResultMetadataValidation(t *testing.T) {
	tests := []vercel.Chunk{
		{Type: vercel.ChunkStart},
		{Type: vercel.ChunkSourceURL},
		{Type: vercel.ChunkSourceDocument},
		{Type: vercel.ChunkFile},
		{Type: "data-bad", Data: func() {}},
	}
	for _, chunk := range tests {
		if _, err := vercel.ToolResultMetadata(chunk); err == nil {
			t.Fatalf("expected validation error for %#v", chunk)
		}
	}
	for _, value := range []any{
		"invalid",
		[]any{func() {}},
		[]any{map[string]any{"type": 1}},
		[]any{map[string]any{"type": "start"}},
	} {
		stream := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
			yield(ai.OutputToolResultEvent{Part: ai.ToolReturnPart{Metadata: map[string]any{
				"pydantic_ai_go_vercel_chunks": value,
			}}}, nil)
		})
		var got error
		for _, err := range vercel.TransformStream(stream, "") {
			got = err
		}
		if got == nil {
			t.Fatalf("expected malformed tool result metadata error for %#v", value)
		}
	}
}

func TestTransformToolResultConsumerStops(t *testing.T) {
	metadata, err := vercel.ToolResultMetadata(vercel.Chunk{Type: "data-custom", Data: "value"})
	if err != nil {
		t.Fatal(err)
	}
	for _, event := range []ai.StreamEvent{
		ai.FunctionToolResultEvent{Part: ai.ToolReturnPart{ToolCallID: "call", Content: "done", Metadata: metadata}},
		ai.OutputToolResultEvent{Part: ai.ToolReturnPart{ToolCallID: "call", Content: "done", Metadata: metadata}},
	} {
		stream := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) { yield(event, nil) })
		vercel.TransformStream(stream, "")(func(chunk vercel.Chunk, _ error) bool {
			return chunk.Type != vercel.ChunkToolOutputAvailable
		})
	}
	stream := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
		yield(ai.FunctionToolResultEvent{Part: ai.ToolReturnPart{
			ToolCallID: "call", Content: "done", Metadata: metadata,
		}}, nil)
	})
	vercel.TransformStream(stream, "")(func(chunk vercel.Chunk, _ error) bool {
		return chunk.Type != "data-custom"
	})
}

func TestTransformExternalToolMetadata(t *testing.T) {
	calls := []ai.ToolCallPart{{ToolCallID: "first"}, {ToolCallID: "second"}}
	metadata := map[string]any{"nested": map[string]any{"value": "original"}}
	stream := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
		yield(ai.DeferredToolRequestsEvent{Requests: ai.DeferredToolRequests{Calls: calls}}, nil)
		yield(ai.DeferredToolRequestsEvent{Requests: ai.DeferredToolRequests{Calls: calls[:1]}}, nil)
		yield(ai.DeferredToolResultsEvent{Results: ai.DeferredToolResults{Calls: map[string]any{
			"first": "resolved",
		}}}, nil)
		yield(ai.FinishEvent{FinishReason: ai.FinishReasonToolCall, Metadata: metadata}, nil)
	})
	var finish map[string]any
	for chunk, err := range vercel.TransformStream(stream, "") {
		if err != nil {
			t.Fatal(err)
		}
		if chunk.Type == vercel.ChunkMessageMetadata {
			finish = chunk.MessageMetadata
		}
	}
	calls[0].ToolCallID = "changed"
	metadata["nested"].(map[string]any)["value"] = "changed"
	wrapped := finish["pydantic_ai"].(map[string]any)
	ids := wrapped["external_tool_call_ids"].([]string)
	if len(ids) != 1 || ids[0] != "second" || finish["nested"].(map[string]any)["value"] != "original" {
		t.Fatalf("unexpected external metadata: %#v", finish)
	}
	finish["nested"].(map[string]any)["value"] = "client"
	if metadata["nested"].(map[string]any)["value"] != "changed" {
		t.Fatal("finish metadata shares application metadata")
	}
}

func TestTransformApprovalVersions(t *testing.T) {
	stream := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
		yield(ai.DeferredToolRequestsEvent{Requests: ai.DeferredToolRequests{Approvals: []ai.ToolCallPart{{
			ToolCallID: "call",
		}}}}, nil)
	})
	for _, version := range []int{5, 6, 7} {
		seen := false
		for chunk, err := range vercel.TransformStreamWithConfig(stream, vercel.StreamConfig{SDKVersion: version}) {
			if err != nil {
				t.Fatal(err)
			}
			if chunk.Type == vercel.ChunkToolApprovalRequest {
				seen = true
			}
		}
		if seen != (version >= 6) {
			t.Fatalf("version=%d approval=%v", version, seen)
		}
	}
	vercel.TransformStreamWithConfig(stream, vercel.StreamConfig{SDKVersion: 6, ServerMessageID: "message"})(
		func(chunk vercel.Chunk, _ error) bool { return chunk.Type != vercel.ChunkToolApprovalRequest },
	)
	for _, version := range []int{4, 8} {
		var got error
		for _, err := range vercel.TransformStreamWithConfig(nil, vercel.StreamConfig{SDKVersion: version}) {
			got = err
		}
		if got == nil {
			t.Fatalf("version=%d: expected error", version)
		}
	}
	empty := ai.EventStream(func(func(ai.StreamEvent, error) bool) {})
	for _, err := range vercel.TransformStreamWithConfig(empty, vercel.StreamConfig{}) {
		if err != nil {
			t.Fatal(err)
		}
	}
}

func TestTransformToolValidationVersions(t *testing.T) {
	invalid := false
	for _, version := range []int{5, 6} {
		stream := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
			call := ai.ToolCallPart{
				ToolName: "weather", ToolCallID: "call", Args: []byte(`{"city":1}`), ID: "provider-call",
				ProviderName: "openai",
			}
			yield(ai.PartStartEvent{PartID: "part", Part: call}, nil)
			yield(ai.FunctionToolCallEvent{Part: call, ArgsValid: &invalid}, nil)
			yield(ai.FunctionToolResultEvent{Part: ai.RetryPromptPart{
				ToolName: "weather", ToolCallID: "call", Content: "city must be a string",
			}}, nil)
		})
		var chunks []vercel.Chunk
		for chunk, err := range vercel.TransformStreamWithConfig(stream, vercel.StreamConfig{SDKVersion: version}) {
			if err != nil {
				t.Fatal(err)
			}
			chunks = append(chunks, chunk)
		}
		start := chunks[chunkIndex(chunks, vercel.ChunkToolInputStart)]
		if (start.ProviderMetadata != nil) != (version >= 6) {
			t.Fatalf("version=%d start metadata=%#v", version, start.ProviderMetadata)
		}
		if version == 5 {
			if chunkIndex(chunks, vercel.ChunkToolInputAvailable) < 0 ||
				chunkIndex(chunks, vercel.ChunkToolOutputError) < 0 {
				t.Fatalf("v5 validation lifecycle: %#v", chunks)
			}
		} else {
			index := chunkIndex(chunks, vercel.ChunkToolInputError)
			if index < 0 || chunks[index].ToolName != "weather" || chunks[index].ErrorText == "" ||
				chunkIndex(chunks, vercel.ChunkToolInputAvailable) >= 0 ||
				chunkIndex(chunks, vercel.ChunkToolOutputError) >= 0 {
				t.Fatalf("v6 validation lifecycle: %#v", chunks)
			}
		}
	}
}

func TestTransformInvalidToolResultEdges(t *testing.T) {
	invalid := false
	for _, test := range []struct {
		args   string
		result ai.RequestPart
	}{
		{args: `{`, result: ai.RetryPromptPart{ToolCallID: "call", Content: "invalid"}},
		{args: `{}`, result: ai.ToolReturnPart{ToolCallID: "call", Content: "invalid"}},
	} {
		stream := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
			call := ai.ToolCallPart{ToolName: "tool", ToolCallID: "call", Args: []byte(test.args)}
			yield(ai.PartStartEvent{PartID: "call", Part: call}, nil)
			yield(ai.FunctionToolCallEvent{Part: call, ArgsValid: &invalid}, nil)
			yield(ai.FunctionToolResultEvent{Part: test.result}, nil)
		})
		var inputError vercel.Chunk
		for chunk, err := range vercel.TransformStreamWithConfig(stream, vercel.StreamConfig{SDKVersion: 6}) {
			if err != nil {
				t.Fatal(err)
			}
			if chunk.Type == vercel.ChunkToolInputError {
				inputError = chunk
			}
		}
		if !strings.Contains(inputError.ErrorText, "invalid") {
			t.Fatalf("unexpected input error: %#v", inputError)
		}
		if test.args == `{` && inputError.Input.(map[string]any)["INVALID_JSON"] != `{` {
			t.Fatalf("malformed input was not preserved: %#v", inputError.Input)
		}
	}
}

func TestTransformToolLifecycleEdges(t *testing.T) {
	stream := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
		pending := ai.ToolCallPart{ToolName: "pending", ToolCallID: "pending", Args: []byte(`{}`)}
		yield(ai.PartStartEvent{PartID: "pending", Part: pending}, nil)
		yield(ai.FunctionToolCallEvent{Part: pending}, nil)
		backfill := ai.ToolCallPart{ToolName: "backfill", ToolCallID: "backfill", Args: []byte(`{"x":`)}
		yield(ai.PartStartEvent{PartID: "backfill", Part: backfill}, nil)
		backfill.Args = []byte(`{"x":1}`)
		yield(ai.PartEndEvent{PartID: "backfill", Part: backfill}, nil)
		yield(ai.FunctionToolResultEvent{Part: ai.ToolReturnPart{
			ToolName: "backfill", ToolCallID: "backfill", Content: "done",
		}}, nil)
		yield(ai.FunctionToolResultEvent{Part: ai.ToolReturnPart{
			ToolName: "denied", ToolCallID: "denied", Content: "not allowed", Outcome: ai.ToolReturnOutcomeDenied,
		}}, nil)
		yield(ai.FunctionToolResultEvent{Part: ai.ToolReturnPart{
			ToolName: "interrupted", ToolCallID: "interrupted", Content: "stopped",
			Outcome: ai.ToolReturnOutcomeInterrupted,
		}}, nil)
		yield(ai.PartStartEvent{PartID: "native", Part: ai.NativeToolReturnPart{
			ToolName: "native", ToolCallID: "native", Content: "denied", Outcome: ai.ToolReturnOutcomeDenied,
		}}, nil)
	})
	var chunks []vercel.Chunk
	for chunk, err := range vercel.TransformStreamWithConfig(stream, vercel.StreamConfig{SDKVersion: 6}) {
		if err != nil {
			t.Fatal(err)
		}
		chunks = append(chunks, chunk)
	}
	available := 0
	denied := 0
	for _, chunk := range chunks {
		switch chunk.Type {
		case vercel.ChunkToolInputAvailable:
			available++
		case vercel.ChunkToolOutputDenied:
			denied++
		}
	}
	if available != 1 || denied != 2 {
		t.Fatalf("unexpected edge lifecycle: %#v", chunks)
	}
	interrupted := false
	discarded := false
	for _, chunk := range chunks {
		if chunk.Type == vercel.ChunkToolOutputAvailable && chunk.ToolCallID == "interrupted" {
			interrupted = true
		}
		if chunk.Type == vercel.ChunkToolInputError && chunk.ToolCallID == "backfill" &&
			chunk.Input.(map[string]any)["x"] == float64(1) && chunk.ErrorText == "done" {
			discarded = true
		}
	}
	if !interrupted || !discarded {
		t.Fatalf("tool lifecycle was not preserved: %#v", chunks)
	}
	backfilled := false
	for chunk, err := range vercel.TransformStreamWithConfig(stream, vercel.StreamConfig{SDKVersion: 5}) {
		if err != nil {
			t.Fatal(err)
		}
		backfilled = backfilled || chunk.Type == vercel.ChunkToolInputAvailable && chunk.ToolCallID == "backfill"
	}
	if !backfilled {
		t.Fatal("v5 discarded call was not backfilled")
	}
	v5 := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
		yield(ai.FunctionToolResultEvent{Part: ai.ToolReturnPart{
			ToolCallID: "denied", Content: "not allowed", Outcome: ai.ToolReturnOutcomeDenied,
		}}, nil)
	})
	for chunk, err := range vercel.TransformStreamWithConfig(v5, vercel.StreamConfig{SDKVersion: 5}) {
		if err != nil {
			t.Fatal(err)
		}
		if chunk.ToolCallID == "denied" && chunk.Type != vercel.ChunkToolOutputAvailable {
			t.Fatalf("v5 denied result was not neutral: %#v", chunk)
		}
	}
}

func TestTransformFinishReasons(t *testing.T) {
	tests := []struct {
		reason ai.FinishReason
		want   string
	}{
		{ai.FinishReasonStop, "stop"},
		{ai.FinishReasonLength, "length"},
		{ai.FinishReasonContentFilter, "content-filter"},
		{ai.FinishReasonToolCall, "tool-calls"},
		{ai.FinishReasonError, "error"},
		{"future", "other"},
	}
	for _, test := range tests {
		stream := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
			yield(ai.FinishEvent{FinishReason: test.reason}, nil)
		})
		var finish vercel.Chunk
		for chunk, err := range vercel.TransformStream(stream, "message") {
			if err != nil {
				t.Fatal(err)
			}
			if chunk.Type == vercel.ChunkFinish {
				finish = chunk
			}
		}
		if finish.FinishReason != test.want {
			t.Fatalf("reason=%q: got %q", test.reason, finish.FinishReason)
		}
	}
}

func TestTransformErrors(t *testing.T) {
	tests := []struct {
		name   string
		events []ai.StreamEvent
		err    error
		match  string
	}{
		{name: "stream", events: []ai.StreamEvent{ai.PartStartEvent{Part: ai.TextPart{}}}, err: errors.New("stream failed"), match: "stream failed"},
		{name: "result", events: []ai.StreamEvent{ai.FunctionToolResultEvent{Part: ai.UserPromptPart{}}}, match: "unsupported tool result"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			stream := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
				for _, event := range test.events {
					yield(event, nil)
				}
				if test.err != nil {
					yield(nil, test.err)
				}
			})
			var got error
			for chunk, err := range vercel.TransformStream(stream, "message") {
				if err != nil {
					got = err
					if chunk.Type != vercel.ChunkError {
						t.Fatalf("unexpected error chunk: %#v", chunk)
					}
				}
			}
			if got == nil || !strings.Contains(got.Error(), test.match) {
				t.Fatalf("unexpected error: %v", got)
			}
		})
	}

	openTools := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
		ordinary := ai.ToolCallPart{ToolName: "ordinary", ToolCallID: "ordinary", Args: []byte(`{}`)}
		yield(ai.PartStartEvent{PartID: "ordinary", Part: ordinary}, nil)
		yield(ai.FunctionToolCallEvent{Part: ordinary}, nil)
		yield(ai.PartStartEvent{PartID: "native", Part: ai.NativeToolCallPart{
			ToolName: "native", ToolCallID: "native", Args: []byte(`{}`),
		}}, nil)
		yield(nil, errors.New("stream failed"))
	})
	flushedNative := false
	for chunk := range vercel.TransformStream(openTools, "message") {
		if chunk.Type == vercel.ChunkToolInputAvailable && chunk.ToolCallID == "native" &&
			chunk.ProviderExecuted != nil && *chunk.ProviderExecuted {
			flushedNative = true
		}
	}
	if !flushedNative {
		t.Fatal("open native tool input was not flushed")
	}
	streamedOnly := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
		call := ai.ToolCallPart{ToolName: "streamed", ToolCallID: "streamed", Args: []byte(`{}`)}
		yield(ai.PartStartEvent{PartID: "streamed", Part: call}, nil)
		yield(ai.PartEndEvent{PartID: "streamed", Part: call}, nil)
		yield(ai.PartStartEvent{PartID: "native", Part: ai.NativeToolCallPart{
			ToolName: "native", ToolCallID: "native", Args: []byte(`{}`),
		}}, nil)
		yield(nil, errors.New("stream failed"))
	})
	var closed []vercel.Chunk
	for chunk, err := range vercel.TransformStreamWithConfig(streamedOnly, vercel.StreamConfig{SDKVersion: 6}) {
		if err != nil {
			break
		}
		if chunk.ToolCallID != "" && (chunk.Type == vercel.ChunkToolInputError ||
			chunk.Type == vercel.ChunkToolInputAvailable) {
			closed = append(closed, chunk)
		}
	}
	for chunk, err := range vercel.TransformStreamWithConfig(streamedOnly, vercel.StreamConfig{SDKVersion: 6}) {
		if err != nil || chunk.Type == vercel.ChunkToolInputError {
			break
		}
	}
	if len(closed) != 2 || closed[0].Type != vercel.ChunkToolInputError || closed[0].ToolCallID != "streamed" ||
		closed[0].ErrorText != "Tool execution was interrupted by an error." ||
		closed[1].Type != vercel.ChunkToolInputAvailable || closed[1].ToolCallID != "native" {
		t.Fatalf("v6 interrupted calls were not closed: %#v", closed)
	}

	cancelled := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
		yield(ai.PartStartEvent{Part: ai.TextPart{}}, nil)
		yield(nil, fmt.Errorf("cancelled: %w", ai.ErrRunCancelled))
	})
	var chunks []vercel.Chunk
	for chunk, err := range vercel.TransformStream(cancelled, "message") {
		if err != nil {
			t.Fatal(err)
		}
		chunks = append(chunks, chunk)
	}
	if chunks[len(chunks)-2].Type != vercel.ChunkAbort ||
		chunks[len(chunks)-2].Reason != "The agent run was cancelled." || chunks[len(chunks)-1].Type != vercel.ChunkDone {
		t.Fatalf("unexpected cancellation chunks: %#v", chunks)
	}

	timedOut := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
		yield(nil, fmt.Errorf("%w: %w", ai.ErrRunCancelled, context.DeadlineExceeded))
	})
	chunks = nil
	for chunk := range vercel.TransformStream(timedOut, "message") {
		chunks = append(chunks, chunk)
	}
	if chunks[len(chunks)-2].Reason != "The agent run timed out." {
		t.Fatalf("unexpected timeout chunks: %#v", chunks)
	}

	filtered := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
		yield(ai.PartStartEvent{PartID: "t", Part: ai.ThinkingPart{Content: "refuse"}}, nil)
		yield(ai.PartEndEvent{PartID: "t", Part: ai.ThinkingPart{Content: "refuse"}}, nil)
		yield(nil, ai.NewContentFilterError("blocked", ai.ModelResponse{FinishReason: ai.FinishReasonContentFilter}))
	})
	chunks = nil
	for chunk, err := range vercel.TransformStreamWithConfig(filtered, vercel.StreamConfig{SDKVersion: 6}) {
		if err != nil {
			t.Fatalf("content filter error should not emit error: %v", err)
		}
		chunks = append(chunks, chunk)
	}
	if len(chunks) < 2 || chunks[len(chunks)-2].Type != vercel.ChunkFinish ||
		chunks[len(chunks)-2].FinishReason != "content-filter" || chunks[len(chunks)-1].Type != vercel.ChunkDone {
		t.Fatalf("unexpected content filter chunks: %#v", chunks)
	}
	for _, chunk := range chunks {
		if chunk.Type == vercel.ChunkError {
			t.Fatalf("unexpected error chunk for ContentFilterError: %#v", chunks)
		}
	}
	vercel.TransformStreamWithConfig(filtered, vercel.StreamConfig{SDKVersion: 6})(func(chunk vercel.Chunk, _ error) bool {
		return chunk.Type != vercel.ChunkFinish
	})
}

func TestTransformConsumerStops(t *testing.T) {
	streams := []ai.EventStream{
		func(yield func(ai.StreamEvent, error) bool) { yield(ai.PartStartEvent{Part: ai.TextPart{}}, nil) },
		func(yield func(ai.StreamEvent, error) bool) { yield(ai.PartStartEvent{Part: ai.ThinkingPart{}}, nil) },
		func(yield func(ai.StreamEvent, error) bool) {
			yield(ai.PartStartEvent{Part: ai.ToolCallPart{Args: []byte(`{}`)}}, nil)
		},
		func(yield func(ai.StreamEvent, error) bool) { yield(ai.FinishEvent{}, nil) },
	}
	for _, stream := range streams {
		calls := 0
		vercel.TransformStream(stream, "message")(func(vercel.Chunk, error) bool {
			calls++
			return calls < 2
		})
		if calls != 2 {
			t.Fatalf("unexpected callback count: %d", calls)
		}
	}

	stopCases := []struct {
		events []ai.StreamEvent
		stopAt vercel.ChunkType
	}{
		{events: []ai.StreamEvent{ai.PartStartEvent{Part: ai.TextPart{}}}, stopAt: vercel.ChunkTextStart},
		{events: []ai.StreamEvent{ai.PartStartEvent{Part: ai.TextPart{Content: "x"}}}, stopAt: vercel.ChunkTextDelta},
		{events: []ai.StreamEvent{ai.PartStartEvent{Part: ai.ThinkingPart{}}}, stopAt: vercel.ChunkReasoningStart},
		{events: []ai.StreamEvent{ai.PartStartEvent{Part: ai.ThinkingPart{Content: "x"}}}, stopAt: vercel.ChunkReasoningDelta},
		{events: []ai.StreamEvent{ai.PartStartEvent{Part: ai.ToolCallPart{}}}, stopAt: vercel.ChunkToolInputStart},
		{events: []ai.StreamEvent{ai.PartStartEvent{Part: ai.NativeToolCallPart{}}}, stopAt: vercel.ChunkToolInputStart},
		{events: []ai.StreamEvent{ai.PartStartEvent{Part: ai.ToolCallPart{Args: []byte(`{}`)}}}, stopAt: vercel.ChunkToolInputDelta},
		{events: []ai.StreamEvent{
			ai.PartStartEvent{Part: ai.ToolCallPart{ToolCallID: "call", Args: []byte(`{}`)}},
			ai.FunctionToolResultEvent{Part: ai.ToolReturnPart{ToolCallID: "call"}},
		}, stopAt: vercel.ChunkToolInputAvailable},
	}
	for _, test := range stopCases {
		stream := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
			for _, event := range test.events {
				yield(event, nil)
			}
		})
		vercel.TransformStream(stream, "message")(func(chunk vercel.Chunk, _ error) bool {
			return chunk.Type != test.stopAt
		})
	}

	empty := ai.EventStream(func(func(ai.StreamEvent, error) bool) {})
	vercel.TransformStream(empty, "message")(func(chunk vercel.Chunk, _ error) bool {
		return chunk.Type != vercel.ChunkFinish
	})
	vercel.TransformStream(empty, "message")(func(vercel.Chunk, error) bool { return false })

	open := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
		yield(ai.PartStartEvent{Part: ai.TextPart{}}, nil)
	})
	vercel.TransformStream(open, "message")(func(chunk vercel.Chunk, _ error) bool {
		return chunk.Type != vercel.ChunkFinishStep
	})
	failed := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
		yield(ai.PartStartEvent{Part: ai.TextPart{}}, nil)
		yield(nil, errors.New("failed"))
	})
	vercel.TransformStream(failed, "message")(func(chunk vercel.Chunk, _ error) bool {
		return chunk.Type != vercel.ChunkFinishStep
	})
	failedTool := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
		yield(ai.PartStartEvent{Part: ai.ToolCallPart{ToolCallID: "call", Args: []byte(`{}`)}}, nil)
		yield(nil, errors.New("failed"))
	})
	vercel.TransformStream(failedTool, "message")(func(chunk vercel.Chunk, _ error) bool {
		return chunk.Type != vercel.ChunkToolInputAvailable
	})
	metadata := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
		yield(ai.FinishEvent{Metadata: map[string]any{"key": "value"}}, nil)
	})
	vercel.TransformStream(metadata, "message")(func(chunk vercel.Chunk, _ error) bool {
		return chunk.Type != vercel.ChunkMessageMetadata
	})
}

func TestTransformEnqueuedMessages(t *testing.T) {
	timestamp := time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)
	stream := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
		_ = yield(ai.EnqueuedMessagesEvent{EnqueueID: "hidden", Messages: []ai.ModelMessage{
			ai.ModelRequest{Parts: []ai.RequestPart{ai.SystemPromptPart{Content: "secret"}}},
		}}, nil) && yield(ai.EnqueuedMessagesEvent{EnqueueID: "e", Messages: []ai.ModelMessage{
			ai.ModelResponse{Parts: []ai.ResponsePart{
				ai.TextPart{Content: "reply"}, ai.ThinkingPart{Content: "thought"},
				ai.FilePart{Content: ai.BinaryContent{Data: []byte("png"), MediaType: "image/png"}},
				ai.ToolCallPart{ToolName: "skipped", ToolCallID: "call"},
			}},
			ai.ModelRequest{Timestamp: timestamp, Metadata: map[string]any{"app": "x"}, Parts: []ai.RequestPart{
				ai.SystemPromptPart{Content: "secret"},
				ai.UserPromptPart{Contents: []ai.UserContent{
					ai.TextContent{Text: "look"},
					ai.BinaryContent{Data: []byte("pdf"), MediaType: "application/pdf", Identifier: "report"},
					ai.ImageURL{URL: "https://example.com/a.png", MediaType: "image/png", Identifier: "photo"},
					ai.AudioURL{URL: "https://example.com/a.mp3", MediaType: "audio/mpeg"},
					ai.VideoURL{URL: "https://example.com/a.mp4", MediaType: "video/mp4"},
					ai.DocumentURL{URL: "https://example.com/a.txt", MediaType: "text/plain",
						VendorMetadata: map[string]any{"detail": "high"}},
				}},
			}},
		}}, nil)
	})
	var enqueued []vercel.Chunk
	for chunk, err := range vercel.TransformStream(stream, "") {
		if err != nil {
			t.Fatal(err)
		}
		if chunk.Type == vercel.ChunkDataEnqueuedMessages {
			enqueued = append(enqueued, chunk)
		}
	}
	if len(enqueued) != 1 || enqueued[0].ID != "e" {
		t.Fatalf("a server-owned system prompt was streamed or the delivery is missing: %#v", enqueued)
	}
	encoded, _ := json.Marshal(enqueued[0])
	want := `{"type":"data-enqueued-messages","id":"e","data":{"messages":[` +
		`{"id":"e-assistant-0","role":"assistant","parts":[{"type":"text","text":"reply","state":"done"},` +
		`{"type":"reasoning","text":"thought","state":"done"},` +
		`{"type":"file","url":"data:image/png;base64,cG5n","mediaType":"image/png"}]},` +
		`{"id":"e-user-1","role":"user","parts":[{"type":"text","text":"look","state":"done"},` +
		`{"type":"file","url":"data:application/pdf;base64,cGRm","mediaType":"application/pdf",` +
		`"providerMetadata":{"pydantic_ai":{"identifier":"report"}}},` +
		`{"type":"file","url":"https://example.com/a.png","mediaType":"image/png",` +
		`"providerMetadata":{"pydantic_ai":{"identifier":"photo"}}},` +
		`{"type":"file","url":"https://example.com/a.mp3","mediaType":"audio/mpeg"},` +
		`{"type":"file","url":"https://example.com/a.mp4","mediaType":"video/mp4"},` +
		`{"type":"file","url":"https://example.com/a.txt","mediaType":"text/plain",` +
		`"providerMetadata":{"pydantic_ai":{"vendor_metadata":{"detail":"high"}}}}],` +
		`"metadata":{"app":"x","pydantic_ai":{"timestamp":"2026-01-02T03:04:05Z"}}}]}}`
	if string(encoded) != want {
		t.Fatalf("unexpected enqueued chunk:\n got %s\nwant %s", encoded, want)
	}

	var data any
	_ = json.Unmarshal(encoded, &struct {
		Data *any `json:"data"`
	}{&data})
	_, history, _, err := vercel.PrepareInput(vercel.RequestData{Trigger: "submit-message", ID: "chat", Messages: []vercel.UIMessage{
		{ID: "assistant", Role: "assistant", Parts: []vercel.UIMessagePart{
			{Type: string(vercel.ChunkDataEnqueuedMessages), Data: "malformed"},
			{Type: string(vercel.ChunkDataEnqueuedMessages), Data: data},
			{Type: "text", Text: "own"},
		}},
		{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "next"}}},
	}}, ai.MessageSanitizationOptions{})
	if err != nil || len(history) != 3 {
		t.Fatalf("unexpected history: %#v err=%v", history, err)
	}
	reply, request, own := history[0].(ai.ModelResponse), history[1].(ai.ModelRequest), history[2].(ai.ModelResponse)
	contents := request.Parts[0].(ai.UserPromptPart).Contents
	if len(reply.Parts) != 3 || len(contents) != 6 || contents[1].(ai.BinaryContent).Identifier != "report" ||
		contents[2].(ai.ImageURL).Identifier != "photo" ||
		!request.Timestamp.Equal(timestamp) || request.Metadata["app"] != "x" ||
		own.Parts[0].(ai.TextPart).Content != "own" {
		t.Fatalf("enqueued messages did not load in place: %#v", history)
	}

	_, history, _, err = vercel.PrepareInput(vercel.RequestData{Trigger: "submit-message", ID: "chat", Messages: []vercel.UIMessage{
		{ID: "assistant", Role: "assistant", Parts: []vercel.UIMessagePart{
			{Type: "text", Text: "own"},
			{Type: string(vercel.ChunkDataEnqueuedMessages), Data: map[string]any{"messages": []any{
				map[string]any{"id": "inner", "role": "user", "parts": []any{
					map[string]any{"type": "text", "text": "kept"},
					map[string]any{"type": string(vercel.ChunkDataEnqueuedMessages), "data": map[string]any{
						"messages": []any{map[string]any{"id": "x", "role": "user", "parts": []any{
							map[string]any{"type": "text", "text": "dropped"},
						}}},
					}},
				}},
			}}},
		}},
		{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "next"}}},
	}}, ai.MessageSanitizationOptions{})
	if err != nil || len(history) != 2 || history[1].(ai.ModelRequest).Parts[0].(ai.UserPromptPart).Content != "kept" {
		t.Fatalf("nested enqueued messages were not dropped: %#v err=%v", history, err)
	}

	_, _, _, err = vercel.PrepareInput(vercel.RequestData{Trigger: "submit-message", ID: "chat", Messages: []vercel.UIMessage{
		{ID: "assistant", Role: "assistant", Parts: []vercel.UIMessagePart{
			{Type: string(vercel.ChunkDataEnqueuedMessages), Data: map[string]any{"messages": []any{
				map[string]any{"id": "", "role": "user", "parts": []any{}},
			}}},
		}},
		{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "next"}}},
	}}, ai.MessageSanitizationOptions{})
	if err == nil {
		t.Fatal("expected invalid enqueued message error")
	}
}

func TestTransformEnqueuedMessagesKeepSeparateUserPrompts(t *testing.T) {
	stream := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
		yield(ai.EnqueuedMessagesEvent{EnqueueID: "e", Messages: []ai.ModelMessage{
			ai.ModelRequest{Parts: []ai.RequestPart{
				ai.UserPromptPart{Content: "first"},
				ai.UserPromptPart{Contents: []ai.UserContent{
					ai.ImageURL{URL: "https://example.com/a.png", MediaType: "image/png",
						VendorMetadata: map[string]any{"detail": "high"}},
					ai.TextContent{Text: "caption"},
				}},
				ai.UserPromptPart{Content: "third"},
			}},
		}}, nil)
	})
	var data any
	for chunk, err := range vercel.TransformStream(stream, "") {
		if err != nil {
			t.Fatal(err)
		}
		if chunk.Type == vercel.ChunkDataEnqueuedMessages {
			encoded, _ := json.Marshal(chunk.Data)
			_ = json.Unmarshal(encoded, &data)
		}
	}
	_, history, _, err := vercel.PrepareInput(vercel.RequestData{Trigger: "submit-message", ID: "chat", Messages: []vercel.UIMessage{
		{ID: "assistant", Role: "assistant", Parts: []vercel.UIMessagePart{
			{Type: string(vercel.ChunkDataEnqueuedMessages), Data: data},
		}},
		{ID: "user", Role: "user", Parts: []vercel.UIMessagePart{{Type: "text", Text: "next"}}},
	}}, ai.MessageSanitizationOptions{})
	if err != nil {
		t.Fatal(err)
	}
	parts := history[0].(ai.ModelRequest).Parts
	if len(parts) != 3 || parts[0].(ai.UserPromptPart).Content != "first" ||
		parts[2].(ai.UserPromptPart).Content != "third" {
		t.Fatalf("separate prompts were merged: %#v", parts)
	}
	contents := parts[1].(ai.UserPromptPart).Contents
	image, ok := contents[0].(ai.ImageURL)
	if len(contents) != 2 || !ok || image.VendorMetadata["detail"] != "high" ||
		contents[1].(ai.TextContent).Text != "caption" {
		t.Fatalf("the second prompt lost its content: %#v", contents)
	}
}
