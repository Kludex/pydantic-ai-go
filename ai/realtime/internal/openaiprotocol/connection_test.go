package openaiprotocol_test

import (
	"context"
	"errors"
	"iter"
	"net/http"
	"net/http/httptest"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/realtime"
	"github.com/Kludex/pydantic-ai-go/ai/realtime/internal/openaiprotocol"
	"github.com/coder/websocket"
)

type unsupportedInput struct{}

func (unsupportedInput) RealtimeInputKind() string { return "unsupported" }

func TestConnectionSendAndEvents(t *testing.T) {
	frames := make(chan struct {
		kind websocket.MessageType
		data string
	}, 16)
	var receivedMu sync.Mutex
	var received [][]byte
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		socket, err := websocket.Accept(writer, request, nil)
		if err != nil {
			t.Error(err)
			return
		}
		defer func() { _ = socket.CloseNow() }()
		readDone := make(chan struct{})
		go func() {
			defer close(readDone)
			for {
				_, data, err := socket.Read(request.Context())
				if err != nil {
					return
				}
				receivedMu.Lock()
				received = append(received, slices.Clone(data))
				receivedMu.Unlock()
			}
		}()
		for frame := range frames {
			if err := socket.Write(request.Context(), frame.kind, []byte(frame.data)); err != nil {
				break
			}
		}
		<-readDone
	}))
	defer server.Close()

	socket, _, err := openaiprotocol.DialSocket(t.Context(), websocketEndpoint(server.URL), http.Header{}, server.Client())
	if err != nil {
		t.Fatal(err)
	}
	mapper := func(data []byte) ([]realtime.CodecEvent, error) {
		switch string(data) {
		case "created":
			return []realtime.CodecEvent{realtime.ResponseStarted{ResponseID: "response"}}, nil
		case "audio":
			return []realtime.CodecEvent{realtime.AudioDelta{Data: []byte{1, 0}, ItemID: "item"}}, nil
		case "done":
			return []realtime.CodecEvent{realtime.ResponseDone{}}, nil
		case "rejected":
			return []realtime.CodecEvent{realtime.InputRejected{InputIndex: 1, Response: true}}, nil
		case "duplicate":
			return []realtime.CodecEvent{
				realtime.ToolCall{ToolCallID: "same", ToolName: "tool"},
				realtime.ToolCall{ToolCallID: "same", ToolName: "tool"},
			}, nil
		case "bad":
			return nil, errors.New("bad frame")
		default:
			return nil, nil
		}
	}
	connection, err := openaiprotocol.New(openaiprotocol.Config{
		Provider: "test", Model: "model", Socket: socket, ServerModel: "served", Mapper: mapper,
		InputTranscriptionEnabled: true, RestoresInFlightState: true, SupportsImages: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if connection.ModelName() != "served" || !connection.InputTranscriptionEnabled() ||
		!connection.ReconnectRestoresInFlightState() || connection.InterruptsResponseOnSpeech() {
		t.Fatal("connection info mismatch")
	}
	connection.SetMessageHistory(func() []ai.ModelMessage { return []ai.ModelMessage{ai.ModelRequest{}} })

	for _, input := range []realtime.Input{
		realtime.AudioInput{Data: []byte{1, 0}},
		realtime.TextInput{Text: "hello"},
		realtime.TextContext{Text: "context"},
		realtime.ImageInput{Content: ai.BinaryContent{Data: []byte("image"), MediaType: "image/png"}, Respond: true},
		realtime.ToolResult{ToolCallID: "call", Output: "result", Content: []ai.UserContent{
			ai.TextContent{Text: "detail"}, ai.BinaryContent{Data: []byte("image"), MediaType: "image/png"},
			ai.CachePoint{}, nil,
		}},
		realtime.ToolResult{ToolCallID: "plain", Output: "result"},
		realtime.CommitAudio{}, realtime.ClearAudio{}, realtime.CreateResponse{}, realtime.CancelResponse{},
	} {
		if err := connection.Send(t.Context(), input); err != nil {
			t.Fatalf("send %T: %v", input, err)
		}
	}
	if err := connection.Send(t.Context(), realtime.AudioInput{Data: []byte{1}}); err == nil {
		t.Fatal("expected odd audio error")
	}
	if err := connection.Send(t.Context(), unsupportedInput{}); err == nil {
		t.Fatal("expected unsupported input error")
	}
	for _, content := range [][]ai.UserContent{
		{ai.AudioURL{URL: "https://example.com/audio.mp3"}},
		{ai.BinaryContent{Data: []byte("audio"), MediaType: "audio/wav"}},
	} {
		if err := connection.Send(t.Context(), realtime.ToolResult{Content: content}); err == nil {
			t.Fatalf("expected tool content error for %+v", content)
		}
	}

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	eventDone := make(chan []realtime.CodecEvent, 1)
	go func() {
		var events []realtime.CodecEvent
		for event, err := range connection.Events(ctx) {
			if err == nil {
				events = append(events, event)
			}
			if len(events) == 6 {
				break
			}
		}
		eventDone <- events
	}()
	frames <- struct {
		kind websocket.MessageType
		data string
	}{websocket.MessageBinary, "ignored"}
	for _, frame := range []string{"created", "audio", "bad", "duplicate", "rejected", "done"} {
		frames <- struct {
			kind websocket.MessageType
			data string
		}{websocket.MessageText, frame}
	}
	events := <-eventDone
	if len(events) != 6 {
		t.Fatalf("unexpected mapped events: %+v", events)
	}
	if err := connection.Send(t.Context(), realtime.TruncateOutput{AudioEndMilliseconds: 100}); err != nil {
		t.Fatal(err)
	}
	cancelled, cancel := context.WithCancel(t.Context())
	cancel()
	for _, input := range []realtime.Input{
		realtime.TextInput{Text: "cancelled"}, realtime.ToolResult{ToolCallID: "cancelled"}, realtime.CreateResponse{},
	} {
		if err := connection.Send(cancelled, input); err == nil {
			t.Fatalf("expected cancelled send error for %T", input)
		}
	}
	if err := connection.Close(t.Context()); err != nil {
		t.Fatal(err)
	}
	if err := connection.Close(t.Context()); err != nil {
		t.Fatal(err)
	}
	for _, input := range []realtime.Input{
		realtime.CommitAudio{}, realtime.TextInput{Text: "closed"}, realtime.CreateResponse{},
		realtime.ImageInput{Content: ai.BinaryContent{MediaType: "image/png"}, Respond: true},
		realtime.ToolResult{ToolCallID: "closed", Output: "closed"},
	} {
		if err := connection.Send(t.Context(), input); err == nil {
			t.Fatalf("expected closed write error for %T", input)
		}
	}
	failedWrite, err := openaiprotocol.New(openaiprotocol.Config{
		Provider: "test", Model: "model", Socket: socket, Mapper: mapper,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := failedWrite.Send(t.Context(), realtime.CreateResponse{}); err == nil {
		t.Fatal("expected response creation write error")
	}
	close(frames)
	receivedMu.Lock()
	if len(received) < 8 {
		t.Fatalf("too few client frames: %d", len(received))
	}
	receivedMu.Unlock()

	if _, err := openaiprotocol.New(openaiprotocol.Config{}); err == nil {
		t.Fatal("expected invalid connection error")
	}
	headers := http.Header{"X-Test": []string{"one"}}
	cloned := openaiprotocol.CloneHeader(headers)
	cloned["X-Test"][0] = "two"
	if headers.Get("X-Test") != "one" {
		t.Fatal("headers were not detached")
	}
}

func TestDeferredResponseWriteFailures(t *testing.T) {
	for _, kind := range []string{"rejected", "done"} {
		t.Run(kind, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
				socket, err := websocket.Accept(writer, request, nil)
				if err != nil {
					return
				}
				defer func() { _ = socket.CloseNow() }()
				if _, _, err := socket.Read(request.Context()); err != nil {
					return
				}
				_ = socket.Write(request.Context(), websocket.MessageText, []byte(kind))
				<-request.Context().Done()
			}))
			defer server.Close()
			socket, _, err := openaiprotocol.DialSocket(
				t.Context(), websocketEndpoint(server.URL), http.Header{}, server.Client(),
			)
			if err != nil {
				t.Fatal(err)
			}
			var connection *openaiprotocol.Connection
			mapper := func(data []byte) ([]realtime.CodecEvent, error) {
				_ = connection.Close(t.Context())
				if string(data) == "rejected" {
					return []realtime.CodecEvent{realtime.InputRejected{InputIndex: 0, Response: true}}, nil
				}
				return []realtime.CodecEvent{realtime.ResponseDone{}}, nil
			}
			connection, err = openaiprotocol.New(openaiprotocol.Config{Socket: socket, Mapper: mapper})
			if err != nil {
				t.Fatal(err)
			}
			if err := connection.Send(t.Context(), realtime.CreateResponse{}); err != nil {
				t.Fatal(err)
			}
			if err := connection.Send(t.Context(), realtime.CreateResponse{}); err != nil {
				t.Fatal(err)
			}
			var eventErr error
			for _, err := range connection.Events(t.Context()) {
				eventErr = err
				break
			}
			if eventErr == nil {
				t.Fatal("expected deferred response write error")
			}
		})
	}
}

func TestInterruptsResponseOnSpeech(t *testing.T) {
	for _, test := range []struct {
		name     string
		config   map[string]any
		fallback bool
		want     bool
	}{
		{name: "fallback", config: map[string]any{}, fallback: true, want: true},
		{name: "disabled", config: map[string]any{"turn_detection": nil}, fallback: true},
		{name: "provider default", config: map[string]any{"turn_detection": map[string]any{}}, fallback: true, want: true},
		{name: "top level", config: map[string]any{"turn_detection": map[string]any{"interrupt_response": false}}, fallback: true},
		{
			name: "nested",
			config: map[string]any{
				"audio": map[string]any{
					"input": map[string]any{"turn_detection": map[string]any{"interrupt_response": true}},
				},
			},
			want: true,
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			if got := openaiprotocol.InterruptsResponseOnSpeech(test.config, test.fallback); got != test.want {
				t.Fatalf("got %v, want %v", got, test.want)
			}
		})
	}
}

func TestConnectionWithoutImagesAndInactiveControls(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		socket, err := websocket.Accept(writer, request, nil)
		if err != nil {
			return
		}
		defer func() { _ = socket.CloseNow() }()
		<-request.Context().Done()
	}))
	defer server.Close()
	socket, _, err := openaiprotocol.DialSocket(t.Context(), websocketEndpoint(server.URL), nil, server.Client())
	if err != nil {
		t.Fatal(err)
	}
	connection, err := openaiprotocol.New(openaiprotocol.Config{Socket: socket, Mapper: func([]byte) ([]realtime.CodecEvent, error) {
		return nil, nil
	}})
	if err != nil {
		t.Fatal(err)
	}
	if err := connection.Send(t.Context(), realtime.ImageInput{}); err == nil {
		t.Fatal("expected image error")
	}
	if err := connection.Send(t.Context(), realtime.CancelResponse{}); err != nil {
		t.Fatal(err)
	}
	if err := connection.Send(t.Context(), realtime.TruncateOutput{AudioEndMilliseconds: 1}); err != nil {
		t.Fatal(err)
	}
	_ = connection.Close(t.Context())
}

func TestConnectionReconnect(t *testing.T) {
	var connections atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		socket, err := websocket.Accept(writer, request, nil)
		if err != nil {
			return
		}
		if connections.Add(1) == 1 {
			_ = socket.Close(websocket.StatusInternalError, "drop")
			return
		}
		_ = socket.Write(request.Context(), websocket.MessageText, []byte("done"))
		<-request.Context().Done()
	}))
	defer server.Close()
	dial := func(ctx context.Context, _ []ai.ModelMessage) (*websocket.Conn, string, error) {
		socket, _, err := openaiprotocol.DialSocket(ctx, websocketEndpoint(server.URL), nil, server.Client())
		return socket, "reconnected", err
	}
	socket, _, err := openaiprotocol.DialSocket(t.Context(), websocketEndpoint(server.URL), nil, server.Client())
	if err != nil {
		t.Fatal(err)
	}
	connection, err := openaiprotocol.New(openaiprotocol.Config{
		Socket: socket, Dial: dial, Mapper: func(data []byte) ([]realtime.CodecEvent, error) {
			if string(data) == "done" {
				return []realtime.CodecEvent{realtime.ResponseDone{}}, nil
			}
			return nil, nil
		},
		Reconnect: &realtime.ReconnectPolicy{
			MaxAttempts: 2, MaxReconnects: 2, BaseDelay: time.Millisecond, MaxDelay: time.Millisecond, Jitter: true,
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	var events []realtime.CodecEvent
	for event, err := range connection.Events(t.Context()) {
		if err != nil {
			t.Fatal(err)
		}
		events = append(events, event)
		break
	}
	if len(events) != 1 || connection.ModelName() != "reconnected" {
		t.Fatalf("reconnect events mismatch: %+v model=%q", events, connection.ModelName())
	}
	_ = connection.Close(t.Context())
}

func TestProviderSessionEndReconnectsWhileReconnectsRemain(t *testing.T) {
	var connections atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		socket, err := websocket.Accept(writer, request, nil)
		if err != nil {
			return
		}
		defer func() { _ = socket.CloseNow() }()
		connections.Add(1)
		_ = socket.Write(request.Context(), websocket.MessageText, []byte("ended"))
		_, _, _ = socket.Read(request.Context())
	}))
	defer server.Close()
	dial := func(ctx context.Context, _ []ai.ModelMessage) (*websocket.Conn, string, error) {
		socket, _, err := openaiprotocol.DialSocket(ctx, websocketEndpoint(server.URL), nil, server.Client())
		return socket, "model", err
	}
	socket, _, err := dial(t.Context(), nil)
	if err != nil {
		t.Fatal(err)
	}
	ended := errors.New("max_duration reached")
	connection, _ := openaiprotocol.New(openaiprotocol.Config{
		Socket: socket, Dial: dial,
		Mapper: func([]byte) ([]realtime.CodecEvent, error) {
			return []realtime.CodecEvent{realtime.SessionError{Err: ended}}, nil
		},
		Reconnect: &realtime.ReconnectPolicy{MaxAttempts: 1, MaxReconnects: 1},
	})
	defer func() { _ = connection.Close(t.Context()) }()
	var events []realtime.CodecEvent
	for event, err := range connection.Events(t.Context()) {
		if err != nil {
			t.Fatal(err)
		}
		events = append(events, event)
	}
	want := []realtime.CodecEvent{
		realtime.SessionError{Err: ended, Recoverable: true}, realtime.SessionReconnected{}, realtime.SessionError{Err: ended},
	}
	if !slices.Equal(events, want) || connections.Load() != 2 {
		t.Fatalf("events %+v after %d connections", events, connections.Load())
	}
}

func TestConnectionCancelledRead(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		socket, err := websocket.Accept(writer, request, nil)
		if err == nil {
			defer func() { _ = socket.CloseNow() }()
			<-request.Context().Done()
		}
	}))
	defer server.Close()
	socket, _, err := openaiprotocol.DialSocket(t.Context(), websocketEndpoint(server.URL), nil, server.Client())
	if err != nil {
		t.Fatal(err)
	}
	connection, _ := openaiprotocol.New(openaiprotocol.Config{Socket: socket, Mapper: func([]byte) ([]realtime.CodecEvent, error) {
		return nil, nil
	}})
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	for range connection.Events(ctx) {
		t.Fatal("cancelled read emitted an event")
	}
	_ = connection.Close(t.Context())
}

func TestConnectionReconnectContinues(t *testing.T) {
	var count atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		socket, err := websocket.Accept(writer, request, nil)
		if err != nil {
			return
		}
		if count.Add(1) == 1 {
			_ = socket.Close(websocket.StatusInternalError, "drop")
			return
		}
		defer func() { _ = socket.CloseNow() }()
		_ = socket.Write(request.Context(), websocket.MessageText, []byte("done"))
		<-request.Context().Done()
	}))
	defer server.Close()
	dial := func(ctx context.Context, _ []ai.ModelMessage) (*websocket.Conn, string, error) {
		socket, _, err := openaiprotocol.DialSocket(ctx, websocketEndpoint(server.URL), nil, server.Client())
		return socket, "model", err
	}
	socket, _, err := openaiprotocol.DialSocket(t.Context(), websocketEndpoint(server.URL), nil, server.Client())
	if err != nil {
		t.Fatal(err)
	}
	connection, _ := openaiprotocol.New(openaiprotocol.Config{
		Socket: socket, Dial: dial,
		Mapper: func([]byte) ([]realtime.CodecEvent, error) {
			return []realtime.CodecEvent{realtime.ResponseDone{}}, nil
		},
		Reconnect: &realtime.ReconnectPolicy{MaxAttempts: 1, MaxReconnects: 1},
	})
	countEvents := 0
	for event, err := range connection.Events(t.Context()) {
		if err != nil {
			t.Fatal(err)
		}
		countEvents++
		if _, ok := event.(realtime.ResponseDone); ok {
			break
		}
	}
	if countEvents != 2 {
		t.Fatalf("unexpected reconnect event count: %d", countEvents)
	}
	_ = connection.Close(t.Context())
}

func TestConnectionNoReconnect(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		socket, err := websocket.Accept(writer, request, nil)
		if err == nil {
			_ = socket.Close(websocket.StatusInternalError, "drop")
		}
	}))
	defer server.Close()
	socket, _, err := openaiprotocol.DialSocket(t.Context(), websocketEndpoint(server.URL), nil, server.Client())
	if err != nil {
		t.Fatal(err)
	}
	connection, _ := openaiprotocol.New(openaiprotocol.Config{Socket: socket, Mapper: func([]byte) ([]realtime.CodecEvent, error) {
		return nil, nil
	}})
	for event, err := range connection.Events(t.Context()) {
		if err != nil {
			t.Fatal(err)
		}
		if failure, ok := event.(realtime.SessionError); !ok || failure.Recoverable {
			t.Fatalf("unexpected close event: %+v", event)
		}
	}
	_ = connection.Close(t.Context())
}

func TestConnectionReconnectFailuresAndConsumerStops(t *testing.T) {
	newDropped := func(t *testing.T) (*websocket.Conn, func()) {
		t.Helper()
		server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
			socket, err := websocket.Accept(writer, request, nil)
			if err == nil {
				_ = socket.Close(websocket.StatusInternalError, "drop")
			}
		}))
		socket, _, err := openaiprotocol.DialSocket(t.Context(), websocketEndpoint(server.URL), nil, server.Client())
		if err != nil {
			server.Close()
			t.Fatal(err)
		}
		return socket, server.Close
	}

	for name, config := range map[string]openaiprotocol.Config{
		"limit": {
			Reconnect: &realtime.ReconnectPolicy{MaxAttempts: 1, MaxReconnects: 0},
			Dial: func(context.Context, []ai.ModelMessage) (*websocket.Conn, string, error) {
				return nil, "", errors.New("unused")
			},
		},
		"failed": {
			Reconnect: &realtime.ReconnectPolicy{
				MaxAttempts: 2, MaxReconnects: 1, BaseDelay: time.Millisecond, MaxDelay: time.Millisecond,
			},
			Dial: func(context.Context, []ai.ModelMessage) (*websocket.Conn, string, error) {
				return nil, "", errors.New("dial failed")
			},
		},
		"nil socket": {
			Reconnect: &realtime.ReconnectPolicy{MaxAttempts: 1, MaxReconnects: 1},
			Dial: func(context.Context, []ai.ModelMessage) (*websocket.Conn, string, error) {
				return nil, "", nil
			},
		},
	} {
		t.Run(name, func(t *testing.T) {
			socket, cleanup := newDropped(t)
			defer cleanup()
			config.Socket = socket
			config.Mapper = func([]byte) ([]realtime.CodecEvent, error) { return nil, nil }
			connection, err := openaiprotocol.New(config)
			if err != nil {
				t.Fatal(err)
			}
			connection.SetMessageHistory(func() []ai.ModelMessage { return []ai.ModelMessage{ai.ModelRequest{}} })
			found := false
			for _, err := range connection.Events(t.Context()) {
				found = err != nil
			}
			if !found {
				t.Fatal("expected reconnect failure")
			}
			_ = connection.Close(t.Context())
		})
	}

	socket, cleanup := newDropped(t)
	defer cleanup()
	connection, _ := openaiprotocol.New(openaiprotocol.Config{
		Socket: socket, Mapper: func([]byte) ([]realtime.CodecEvent, error) { return nil, nil },
		Reconnect: &realtime.ReconnectPolicy{
			MaxAttempts: 2, MaxReconnects: 1, BaseDelay: time.Second, MaxDelay: time.Millisecond,
		},
		Dial: func(context.Context, []ai.ModelMessage) (*websocket.Conn, string, error) {
			return nil, "", errors.New("dial")
		},
	})
	ctx, cancel := context.WithTimeout(t.Context(), time.Millisecond)
	defer cancel()
	for range connection.Events(ctx) {
	}
	_ = connection.Close(t.Context())

	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		socket, err := websocket.Accept(writer, request, nil)
		if err != nil {
			return
		}
		defer func() { _ = socket.CloseNow() }()
		_ = socket.Write(request.Context(), websocket.MessageText, []byte("bad"))
		_ = socket.Write(request.Context(), websocket.MessageText, []byte("event"))
		<-request.Context().Done()
	}))
	defer server.Close()
	for _, stopOn := range []string{"bad", "event"} {
		socket, _, err := openaiprotocol.DialSocket(t.Context(), websocketEndpoint(server.URL), nil, server.Client())
		if err != nil {
			t.Fatal(err)
		}
		connection, _ := openaiprotocol.New(openaiprotocol.Config{
			Socket: socket, Mapper: func(data []byte) ([]realtime.CodecEvent, error) {
				if string(data) == "bad" {
					if stopOn == "bad" {
						return nil, errors.New("bad")
					}
					return nil, nil
				}
				return []realtime.CodecEvent{realtime.ResponseDone{}}, nil
			},
		})
		for range connection.Events(t.Context()) {
			break
		}
		_ = connection.Close(t.Context())
	}
}

func websocketEndpoint(serverURL string) string {
	return "ws" + strings.TrimPrefix(serverURL, "http")
}

var _ iter.Seq2[realtime.CodecEvent, error]

func TestToolItemPruning(t *testing.T) {
	type peer struct {
		socket *websocket.Conn
		frames chan string
	}
	peers := make(chan peer, 4)
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		socket, err := websocket.Accept(writer, request, nil)
		if err != nil {
			return
		}
		frames := make(chan string, 64)
		peers <- peer{socket: socket, frames: frames}
		for {
			_, data, err := socket.Read(request.Context())
			if err != nil {
				return
			}
			frames <- string(data)
		}
	}))
	defer server.Close()
	var replays [][]ai.ModelMessage
	dial := func(ctx context.Context, history []ai.ModelMessage) (*websocket.Conn, string, error) {
		replays = append(replays, history)
		socket, _, err := openaiprotocol.DialSocket(ctx, websocketEndpoint(server.URL), nil, server.Client())
		return socket, "", err
	}
	socket, _, _ := dial(t.Context(), nil)
	mapper := func(data []byte) ([]realtime.CodecEvent, error) {
		if strings.Contains(string(data), `"response.done"`) {
			return []realtime.CodecEvent{realtime.ResponseDone{}}, nil
		}
		return nil, nil
	}
	connection, err := openaiprotocol.New(openaiprotocol.Config{
		Socket: socket, Dial: dial, Mapper: mapper, ToolItemPruning: openaiprotocol.ToolItemPruning{Enabled: true},
		Reconnect: &realtime.ReconnectPolicy{MaxAttempts: 1, MaxReconnects: 3},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = connection.Close(t.Context()) }()
	history := []ai.ModelMessage{ai.ModelResponse{Parts: []ai.ResponsePart{ai.ToolCallPart{ToolCallID: "call"}}}}
	connection.SetMessageHistory(func() []ai.ModelMessage { return history })
	current := <-peers
	responses := make(chan struct{}, 16)
	reconnected := make(chan struct{}, 4)
	go func() {
		for event, err := range connection.Events(t.Context()) {
			if err != nil {
				return
			}
			switch event.(type) {
			case realtime.ResponseDone:
				responses <- struct{}{}
			case realtime.SessionReconnected:
				reconnected <- struct{}{}
			}
		}
	}()
	round := func(socket *websocket.Conn) {
		for _, frame := range []string{
			`not json`,
			`{"type":"conversation.item.added","item":{"type":"function_call","id":"fc","call_id":"call","name":"tool"}}`,
			`{"type":"conversation.item.added","item":{"type":"function_call_output","id":"out","call_id":"call"}}`,
			`{"type":"response.created","response":{"id":"r"}}`,
			`{"type":"response.done","response":{"id":"r","status":"completed","output":[{"type":"message"}]}}`,
		} {
			_ = socket.Write(t.Context(), websocket.MessageText, []byte(frame))
		}
		<-responses
	}
	round(current.socket)
	if frame := <-current.frames; !strings.Contains(frame, `"item_id":"fc"`) {
		t.Fatalf("unexpected delete %s", frame)
	}
	<-current.frames
	_ = current.socket.CloseNow()
	<-reconnected
	if len(replays) != 2 || len(replays[1]) != 0 {
		t.Fatalf("a pruned call was replayed: %+v", replays)
	}
	<-peers

	socket, _, _ = dial(t.Context(), nil)
	closing, err := openaiprotocol.New(openaiprotocol.Config{
		Socket: socket, Mapper: mapper, ToolItemPruning: openaiprotocol.ToolItemPruning{Enabled: true},
	})
	if err != nil {
		t.Fatal(err)
	}
	current = <-peers
	go func() {
		for event := range closing.Events(t.Context()) {
			if _, done := event.(realtime.ResponseDone); done {
				// Closed before the frame is handled, so its deletes cannot be written.
				_ = closing.Close(t.Context())
				responses <- struct{}{}
			}
		}
	}()
	round(current.socket)
	select {
	case frame := <-current.frames:
		t.Fatalf("a delete was written after close: %s", frame)
	case <-time.After(50 * time.Millisecond):
	}
}

func TestDialSocketRedirectPolicy(t *testing.T) {
	var target string
	landed := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/landed") {
			landed++
			socket, err := websocket.Accept(w, r, nil)
			if err != nil {
				return
			}
			_ = socket.Close(websocket.StatusNormalClosure, "")
			return
		}
		if r.URL.Path == "/loop" {
			http.Redirect(w, r, "/loop", http.StatusTemporaryRedirect)
			return
		}
		http.Redirect(w, r, target, http.StatusTemporaryRedirect)
	}))
	defer server.Close()
	parsed, err := url.Parse(server.URL)
	if err != nil {
		t.Fatal(err)
	}
	port, err := strconv.Atoi(parsed.Port())
	if err != nil {
		t.Fatal(err)
	}

	t.Run("same origin succeeds", func(t *testing.T) {
		landed = 0
		target = "ws://127.0.0.1:" + parsed.Port() + "/landed"
		socket, _, err := openaiprotocol.DialSocket(t.Context(), websocketEndpoint(server.URL)+"/start", nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		_ = socket.CloseNow()
		if landed != 1 {
			t.Fatalf("landed = %d, want 1", landed)
		}
	})

	for name, location := range map[string]string{
		"another host":   "ws://localhost:" + parsed.Port() + "/landed",
		"another port":   "ws://127.0.0.1:" + strconv.Itoa(port+1) + "/landed",
		"another scheme": "wss://127.0.0.1:" + parsed.Port() + "/landed",
		"default port":   "ws://127.0.0.1/landed",
		"default wss":    "wss://127.0.0.1/landed",
	} {
		t.Run(name, func(t *testing.T) {
			landed = 0
			target = location
			_, _, err := openaiprotocol.DialSocket(t.Context(), websocketEndpoint(server.URL)+"/start", nil, server.Client())
			if err == nil || !strings.Contains(err.Error(), "redirects to another scheme, host or port") {
				t.Fatalf("err = %v, want redirect rejection", err)
			}
			if landed != 0 {
				t.Fatalf("landed = %d, want 0", landed)
			}
		})
	}

	t.Run("redirect loop stops after 10", func(t *testing.T) {
		_, _, err := openaiprotocol.DialSocket(t.Context(), websocketEndpoint(server.URL)+"/loop", nil, server.Client())
		if err == nil || !strings.Contains(err.Error(), "stopped after 10 redirects") {
			t.Fatalf("err = %v, want redirect limit error", err)
		}
	})

	t.Run("default wss port rejected from tls server", func(t *testing.T) {
		tlsServer := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Redirect(w, r, "wss://127.0.0.1/landed", http.StatusTemporaryRedirect)
		}))
		defer tlsServer.Close()
		_, _, err := openaiprotocol.DialSocket(
			t.Context(), "wss"+strings.TrimPrefix(tlsServer.URL, "https")+"/start", nil, tlsServer.Client(),
		)
		if err == nil || !strings.Contains(err.Error(), "redirects to another scheme, host or port") {
			t.Fatalf("err = %v, want redirect rejection", err)
		}
	})

	t.Run("preserves custom CheckRedirect", func(t *testing.T) {
		target = "ws://127.0.0.1:" + parsed.Port() + "/landed"
		client := *server.Client()
		sentinel := errors.New("custom check")
		client.CheckRedirect = func(*http.Request, []*http.Request) error { return sentinel }
		_, _, err := openaiprotocol.DialSocket(t.Context(), websocketEndpoint(server.URL)+"/start", nil, &client)
		if !errors.Is(err, sentinel) {
			t.Fatalf("err = %v, want %v", err, sentinel)
		}
	})
}
