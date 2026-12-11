package openaiprotocol_test

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/realtime"
	openairt "github.com/Kludex/pydantic-ai-go/ai/realtime/openai"
	"github.com/coder/websocket"
)

func TestParallelToolResultsAskForOneAnswer(t *testing.T) {
	for _, early := range []bool{false, true} {
		connection, socket, frames, events := protocolWire(t)
		_ = writeFrame(t.Context(), socket, map[string]any{"type": "response.created", "response": map[string]any{"id": "tools"}})
		for _, id := range []string{"a", "b"} {
			_ = writeFrame(t.Context(), socket, map[string]any{"type": "response.function_call_arguments.done", "response_id": "tools", "call_id": id, "name": "lookup", "arguments": "{}"})
		}
		for range 3 {
			<-events
		}
		if !early {
			_ = writeFrame(t.Context(), socket, map[string]any{"type": "response.done", "response": map[string]any{"id": "tools", "status": "completed"}})
			<-events
		}
		for _, id := range []string{"a", "b"} {
			if err := connection.Send(t.Context(), realtime.ToolResult{ToolCallID: id, Output: "result"}); err != nil {
				t.Fatal(err)
			}
			if frame := protocolFrame(t, frames); frame["type"] != "conversation.item.create" {
				t.Fatalf("result: %+v", frame)
			}
		}
		if early {
			select {
			case frame := <-frames:
				t.Fatalf("early tool answer: %+v", frame)
			case <-time.After(10 * time.Millisecond):
			}
			_ = writeFrame(t.Context(), socket, map[string]any{"type": "response.done", "response": map[string]any{"id": "tools", "status": "completed"}})
			<-events
		}
		if frame := protocolFrame(t, frames); frame["type"] != "response.create" {
			t.Fatalf("answer: %+v", frame)
		}
		select {
		case frame := <-frames:
			t.Fatalf("second tool answer: %+v", frame)
		case <-time.After(10 * time.Millisecond):
		}
		if batched, ok := connection.(realtime.ToolBatchConnection); !ok || !batched.AnswersToolCallsPerResponse() {
			t.Fatal("missing batch accounting")
		}
	}
}

func TestDeferredRequestsReportMergedReservations(t *testing.T) {
	connection, socket, frames, events := protocolWire(t)
	for _, text := range []string{"one", "two", "three"} {
		if err := connection.Send(t.Context(), realtime.TextInput{Text: text}); err != nil {
			t.Fatal(err)
		}
	}
	for range 4 {
		_ = protocolFrame(t, frames)
	}
	_ = writeFrame(t.Context(), socket, map[string]any{"type": "response.created", "response": map[string]any{"id": "first"}})
	<-events
	_ = writeFrame(t.Context(), socket, map[string]any{"type": "response.done", "response": map[string]any{"id": "first", "status": "completed"}})
	<-events
	_ = protocolFrame(t, frames)
	_ = writeFrame(t.Context(), socket, map[string]any{"type": "response.created", "response": map[string]any{"id": "second"}})
	select {
	case event := <-events:
		if merged, ok := event.(realtime.ResponseRequestsMerged); !ok || merged.Count != 1 {
			t.Fatalf("merged: %+v", event)
		}
	case <-time.After(time.Second):
		t.Fatal("missing merged requests")
	}
}

func TestToolBatchSendFailureReachesEvents(t *testing.T) {
	frames := make(chan map[string]any, 8)
	server := handshakeServer(t, func(_ map[string]any, socket *websocket.Conn, ctx context.Context) {
		_ = writeFrame(ctx, socket, map[string]any{"type": "session.updated"})
		_ = writeFrame(ctx, socket, map[string]any{"type": "response.function_call_arguments.done", "response_id": "tools", "call_id": "c", "name": "lookup", "arguments": "{}"})
		_, data, _ := socket.Read(ctx)
		var frame map[string]any
		_ = json.Unmarshal(data, &frame)
		frames <- frame
		_ = writeFrame(ctx, socket, map[string]any{"type": "response.done", "response": map[string]any{"id": "tools", "status": "completed", "usage": map[string]any{"input_tokens": 1}}})
		_, _, _ = socket.Read(ctx)
	})
	defer server.Close()
	connection, err := openairt.NewModel("gpt-realtime", openairt.WithAPIKey("key"), openairt.WithBaseURL(wsBase(server.URL))).Connect(t.Context(), realtime.ConnectParams{})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = connection.Close(t.Context()) }()
	failed := false
	for event, eventErr := range connection.Events(t.Context()) {
		if eventErr != nil {
			failed = true
			break
		}
		switch event.(type) {
		case realtime.ToolCall:
			if err := connection.Send(t.Context(), realtime.ToolResult{ToolCallID: "c", Output: "result"}); err != nil {
				t.Fatal(err)
			}
			_ = protocolFrame(t, frames)
		case realtime.SessionUsage:
			_ = connection.Close(t.Context())
		}
	}
	if !failed {
		t.Fatal("tool batch response write failure was lost")
	}
}

func TestTruncateOutputTargetsItemByID(t *testing.T) {
	connection, socket, frames, events := protocolWire(t)
	delta := func(index int) {
		t.Helper()
		_ = writeFrame(t.Context(), socket, map[string]any{
			"type": "response.output_audio.delta", "item_id": fmt.Sprintf("item-%d", index), "content_index": index % 2,
			"delta": base64.StdEncoding.EncodeToString(make([]byte, 48*(index+1))),
		})
		if audio, ok := (<-events).(realtime.AudioDelta); !ok || audio.ItemID != fmt.Sprintf("item-%d", index) {
			t.Fatalf("audio: %+v", audio)
		}
	}
	truncate := func(itemID string, wantMilliseconds, wantContentIndex float64) {
		t.Helper()
		if err := connection.Send(t.Context(), realtime.TruncateOutput{ItemID: itemID, AudioEndMilliseconds: 100}); err != nil {
			t.Fatal(err)
		}
		frame := protocolFrame(t, frames)
		if frame["type"] != "conversation.item.truncate" || frame["item_id"] != itemID ||
			frame["audio_end_ms"] != wantMilliseconds || frame["content_index"] != wantContentIndex {
			t.Fatalf("truncate %s: %+v", itemID, frame)
		}
	}
	for index := range 32 {
		delta(index)
	}
	truncate("item-0", 1, 0)
	delta(32)
	for _, itemID := range []string{"item-0", "missing"} {
		if err := connection.Send(t.Context(), realtime.TruncateOutput{ItemID: itemID, AudioEndMilliseconds: 100}); err != nil {
			t.Fatal(err)
		}
	}
	truncate("item-1", 2, 1)
	truncate("item-32", 33, 0)
}

func TestSeedlessSpeechRemainsInReplay(t *testing.T) {
	items := openairt.SeedItems([]ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{ai.SpeechPart{Speaker: ai.SpeechSpeakerUser}}}}, realtime.DefaultProfile())
	if len(items) != 0 {
		t.Fatal("content-less seed should be skipped")
	}
}

func protocolWire(t *testing.T) (realtime.Connection, *websocket.Conn, <-chan map[string]any, <-chan realtime.CodecEvent) {
	t.Helper()
	frames := make(chan map[string]any, 32)
	ready := make(chan *websocket.Conn, 1)
	server := handshakeServer(t, func(_ map[string]any, socket *websocket.Conn, ctx context.Context) {
		_ = writeFrame(ctx, socket, map[string]any{"type": "session.updated"})
		ready <- socket
		for {
			_, data, err := socket.Read(ctx)
			if err != nil {
				return
			}
			var frame map[string]any
			_ = json.Unmarshal(data, &frame)
			frames <- frame
		}
	})
	connection, err := openairt.NewModel("gpt-realtime", openairt.WithAPIKey("key"), openairt.WithBaseURL(wsBase(server.URL))).Connect(t.Context(), realtime.ConnectParams{})
	if err != nil {
		server.Close()
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	events := make(chan realtime.CodecEvent, 32)
	go func() {
		defer close(events)
		for event, err := range connection.Events(ctx) {
			if err != nil {
				return
			}
			events <- event
		}
	}()
	t.Cleanup(func() { cancel(); _ = connection.Close(context.Background()); server.Close() })
	return connection, <-ready, frames, events
}
func handshakeServer(t *testing.T, afterUpdate func(map[string]any, *websocket.Conn, context.Context)) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		socket, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = socket.CloseNow() }()
		_ = writeFrame(r.Context(), socket, map[string]any{"type": "session.created", "session": map[string]any{"model": "served"}})
		_, data, err := socket.Read(r.Context())
		if err != nil {
			return
		}
		var frame map[string]any
		_ = json.Unmarshal(data, &frame)
		afterUpdate(frame, socket, r.Context())
	}))
}

func wsBase(serverURL string) string { return "ws" + strings.TrimPrefix(serverURL, "http") + "/v1" }

func writeFrame(ctx context.Context, socket *websocket.Conn, value any) error {
	data, err := json.Marshal(value)
	if err != nil {
		return err
	}
	return socket.Write(ctx, websocket.MessageText, data)
}

func protocolFrame(t *testing.T, frames <-chan map[string]any) map[string]any {
	t.Helper()
	select {
	case frame := <-frames:
		return frame
	case <-time.After(time.Second):
		t.Fatal("frame did not arrive")
		return nil
	}
}

func TestMalformedResponseDoneEndsResponseCreatedWithoutID(t *testing.T) {
	connection, socket, frames, events := protocolWire(t)
	if err := connection.Send(t.Context(), realtime.TextInput{Text: "one"}); err != nil {
		t.Fatal(err)
	}
	_, _ = protocolFrame(t, frames), protocolFrame(t, frames)
	_ = writeFrame(t.Context(), socket, map[string]any{"type": "response.created", "response": map[string]any{}})
	_ = writeFrame(t.Context(), socket, map[string]any{"type": "response.done", "response": "garbled"})
	if started, ok := (<-events).(realtime.ResponseStarted); !ok || started.ResponseID != "" {
		t.Fatalf("started: %+v", started)
	}
	if _, ok := (<-events).(realtime.ResponseDone); !ok {
		t.Fatal("malformed response.done did not end the response")
	}
	if err := connection.Send(t.Context(), realtime.TextInput{Text: "two"}); err != nil {
		t.Fatal(err)
	}
	_ = protocolFrame(t, frames)
	if frame := protocolFrame(t, frames); frame["type"] != "response.create" {
		t.Fatalf("next reply was deferred: %+v", frame)
	}
}

func TestToolFollowUpWithNothingNewIsSkipped(t *testing.T) {
	cases := []struct {
		name   string
		status string
		input  func(t *testing.T, connection realtime.Connection, socket *websocket.Conn)
		sent   bool
	}{
		{name: "nothing new", status: "completed"},
		{name: "incomplete", status: "incomplete", sent: true},
		{name: "failed", status: "failed", sent: true},
		{name: "spoken turn", status: "completed", sent: true, input: func(t *testing.T, _ realtime.Connection, socket *websocket.Conn) {
			_ = writeFrame(t.Context(), socket, map[string]any{"type": "input_audio_buffer.committed", "item_id": "u1"})
		}},
		{name: "committed turn", status: "completed", sent: true, input: func(t *testing.T, connection realtime.Connection, _ *websocket.Conn) {
			if err := connection.Send(t.Context(), realtime.CommitAudio{}); err != nil {
				t.Fatal(err)
			}
		}},
		{name: "text context", status: "completed", sent: true, input: func(t *testing.T, connection realtime.Connection, _ *websocket.Conn) {
			if err := connection.Send(t.Context(), realtime.TextContext{Text: "The user is at the store."}); err != nil {
				t.Fatal(err)
			}
		}},
		{name: "create response", status: "completed", sent: true, input: func(t *testing.T, connection realtime.Connection, _ *websocket.Conn) {
			if err := connection.Send(t.Context(), realtime.CreateResponse{}); err != nil {
				t.Fatal(err)
			}
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			connection, socket, frames, events := protocolWire(t)
			for _, text := range []string{"Add milk", "Add eggs"} {
				if err := connection.Send(t.Context(), realtime.TextInput{Text: text}); err != nil {
					t.Fatal(err)
				}
			}
			nextCreate(t, frames)
			for _, response := range []string{"resp-1", "resp-2"} {
				call := "call-" + response
				_ = writeFrame(t.Context(), socket, map[string]any{"type": "response.created", "response": map[string]any{"id": response}})
				_ = writeFrame(t.Context(), socket, map[string]any{"type": "response.function_call_arguments.done", "response_id": response, "call_id": call, "name": "add", "arguments": "{}"})
				waitEvent(t, events, func(event realtime.CodecEvent) bool { _, ok := event.(realtime.ToolCall); return ok })
				if err := connection.Send(t.Context(), realtime.ToolResult{ToolCallID: call, Output: "added"}); err != nil {
					t.Fatal(err)
				}
				_ = writeFrame(t.Context(), socket, map[string]any{"type": "response.done", "response": map[string]any{"id": response, "status": "completed"}})
				nextCreate(t, frames)
			}
			_ = writeFrame(t.Context(), socket, map[string]any{"type": "response.created", "response": map[string]any{"id": "resp-3"}})
			waitEvent(t, events, func(event realtime.CodecEvent) bool { _, ok := event.(realtime.ResponseStarted); return ok })
			if tc.input != nil {
				tc.input(t, connection, socket)
			}
			_ = writeFrame(t.Context(), socket, map[string]any{"type": "response.done", "response": map[string]any{"id": "resp-3", "status": tc.status}})
			if tc.sent {
				nextCreate(t, frames)
				return
			}
			merged := waitEvent(t, events, func(event realtime.CodecEvent) bool {
				_, ok := event.(realtime.ResponseRequestsMerged)
				return ok
			})
			if merged.(realtime.ResponseRequestsMerged).Count != 1 {
				t.Fatalf("merged: %+v", merged)
			}
			waitEvent(t, events, func(event realtime.CodecEvent) bool { _, ok := event.(realtime.ResponseDone); return ok })
			select {
			case frame := <-frames:
				t.Fatalf("stale follow-up: %+v", frame)
			case <-time.After(20 * time.Millisecond):
			}
		})
	}
}

func TestDeferredExplicitResponseIsSentWithNothingNew(t *testing.T) {
	connection, socket, frames, events := protocolWire(t)
	if err := connection.Send(t.Context(), realtime.CreateResponse{}); err != nil {
		t.Fatal(err)
	}
	nextCreate(t, frames)
	_ = writeFrame(t.Context(), socket, map[string]any{"type": "response.created", "response": map[string]any{"id": "resp-1"}})
	waitEvent(t, events, func(event realtime.CodecEvent) bool { _, ok := event.(realtime.ResponseStarted); return ok })
	if err := connection.Send(t.Context(), realtime.CreateResponse{}); err != nil {
		t.Fatal(err)
	}
	_ = writeFrame(t.Context(), socket, map[string]any{"type": "response.done", "response": map[string]any{"id": "resp-1", "status": "completed"}})
	nextCreate(t, frames)
}

func nextCreate(t *testing.T, frames <-chan map[string]any) {
	t.Helper()
	for protocolFrame(t, frames)["type"] != "response.create" {
	}
}

func waitEvent(t *testing.T, events <-chan realtime.CodecEvent, match func(realtime.CodecEvent) bool) realtime.CodecEvent {
	t.Helper()
	for {
		select {
		case event := <-events:
			if match(event) {
				return event
			}
		case <-time.After(time.Second):
			t.Fatal("event did not arrive")
			return nil
		}
	}
}

func TestSkippedToolFollowUpStopsWhenConsumerStops(t *testing.T) {
	frames := make(chan map[string]any, 32)
	server := handshakeServer(t, func(_ map[string]any, socket *websocket.Conn, ctx context.Context) {
		_ = writeFrame(ctx, socket, map[string]any{"type": "session.updated"})
		read := func() {
			_, data, _ := socket.Read(ctx)
			var frame map[string]any
			_ = json.Unmarshal(data, &frame)
			frames <- frame
		}
		read()
		read()
		read()
		_ = writeFrame(ctx, socket, map[string]any{"type": "response.created", "response": map[string]any{"id": "r1"}})
		_ = writeFrame(ctx, socket, map[string]any{"type": "response.function_call_arguments.done", "response_id": "r1", "call_id": "c1", "name": "add", "arguments": "{}"})
		read()
		_ = writeFrame(ctx, socket, map[string]any{"type": "response.done", "response": map[string]any{"id": "r1", "status": "completed"}})
		read()
		_ = writeFrame(ctx, socket, map[string]any{"type": "response.created", "response": map[string]any{"id": "r2"}})
		_ = writeFrame(ctx, socket, map[string]any{"type": "response.function_call_arguments.done", "response_id": "r2", "call_id": "c2", "name": "add", "arguments": "{}"})
		read()
		_ = writeFrame(ctx, socket, map[string]any{"type": "response.done", "response": map[string]any{"id": "r2", "status": "completed"}})
		read()
		_ = writeFrame(ctx, socket, map[string]any{"type": "response.created", "response": map[string]any{"id": "r3"}})
		_ = writeFrame(ctx, socket, map[string]any{"type": "response.done", "response": map[string]any{"id": "r3", "status": "completed"}})
		_, _, _ = socket.Read(ctx)
	})
	defer server.Close()
	connection, err := openairt.NewModel("gpt-realtime", openairt.WithAPIKey("key"), openairt.WithBaseURL(wsBase(server.URL))).Connect(t.Context(), realtime.ConnectParams{})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = connection.Close(t.Context()) }()
	for _, text := range []string{"Add milk", "Add eggs"} {
		if err := connection.Send(t.Context(), realtime.TextInput{Text: text}); err != nil {
			t.Fatal(err)
		}
	}
	stopped := false
	for event, eventErr := range connection.Events(t.Context()) {
		if eventErr != nil {
			t.Fatal(eventErr)
		}
		if call, ok := event.(realtime.ToolCall); ok {
			if err := connection.Send(t.Context(), realtime.ToolResult{ToolCallID: call.ToolCallID, Output: "added"}); err != nil {
				t.Fatal(err)
			}
		}
		if _, ok := event.(realtime.ResponseRequestsMerged); ok {
			stopped = true
			break
		}
	}
	if !stopped {
		t.Fatal("consumer never saw the skipped follow-up")
	}
}
