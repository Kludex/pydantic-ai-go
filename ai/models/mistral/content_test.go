package mistral_test

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/mistral"
)

func TestDownloadedAndDirectContent(t *testing.T) {
	var payload map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
		switch request.URL.Path {
		case "/image":
			response.Header().Set("Content-Type", "image/png")
			_, _ = io.WriteString(response, "image")
		case "/text":
			response.Header().Set("Content-Type", "text/plain")
			_, _ = io.WriteString(response, "downloaded text")
		case "/pdf":
			response.Header().Set("Content-Type", "application/pdf")
			_, _ = io.WriteString(response, "pdf")
		case "/octet.png", "/octet-text", "/octet-pdf", "/octet":
			response.Header().Set("Content-Type", "application/octet-stream")
			_, _ = io.WriteString(response, "octets")
		case "/fail":
			http.Error(response, "no", http.StatusBadGateway)
		case "/chat/completions":
			if err := json.NewDecoder(request.Body).Decode(&payload); err != nil {
				t.Error(err)
			}
			_, _ = io.WriteString(response, `{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`)
		}
	}))
	defer server.Close()
	model := mistral.NewModel("model", mistral.WithBaseURL(server.URL), mistral.WithHTTPClient(server.Client()))
	_, err := model.Request(t.Context(), []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
		ai.UserPromptPart{Content: "plain"},
		ai.UserPromptPart{Contents: []ai.UserContent{
			ai.ImageURL{URL: server.URL + "/image", ForceDownload: ai.FileDownloadAllowLocal},
			ai.ImageURL{URL: "https://example.com/direct.png", VendorMetadata: map[string]any{"detail": ""}},
			ai.DocumentURL{
				URL: server.URL + "/text", MediaType: "text/plain", ForceDownload: ai.FileDownloadAllowLocal,
			},
			ai.DocumentURL{
				URL: server.URL + "/pdf", MediaType: "application/pdf", ForceDownload: ai.FileDownloadAllowLocal,
			},
			ai.DocumentURL{URL: "https://example.com/direct.pdf", MediaType: "application/pdf"},
			ai.ImageURL{
				URL: server.URL + "/octet.png", ForceDownload: ai.FileDownloadAllowLocal,
			},
			ai.DocumentURL{
				URL: server.URL + "/octet-text", MediaType: "text/plain", ForceDownload: ai.FileDownloadAllowLocal,
			},
			ai.DocumentURL{
				URL: server.URL + "/octet-pdf", MediaType: "application/pdf", ForceDownload: ai.FileDownloadAllowLocal,
			},
			ai.BinaryContent{Data: []byte("name = \"demo\""), MediaType: "application/toml", Identifier: "project"},
			ai.BinaryContent{Data: []byte("plain"), MediaType: "text/plain;charset=utf-8", Identifier: "t"},
			ai.BinaryContent{Data: []byte("{}"), MediaType: "application/json; charset=utf-8", Identifier: "j"},
			ai.BinaryContent{Data: []byte("a: 1"), MediaType: "application/openapi+yaml;version=3.1", Identifier: "y"},
		}},
	}}}, ai.ModelRequestParams{AllowText: true})
	if err != nil {
		t.Fatal(err)
	}
	messages := payload["messages"].([]any)
	if messages[0].(map[string]any)["content"] != "plain" {
		t.Fatalf("plain content was not preserved: %#v", messages)
	}
	content := messages[1].(map[string]any)["content"].([]any)
	if len(content) != 12 || !strings.Contains(content[11].(map[string]any)["text"].(string), "a: 1") ||
		!strings.HasPrefix(content[0].(map[string]any)["image_url"].(map[string]any)["url"].(string), "data:image/png;base64,") ||
		content[1].(map[string]any)["image_url"].(map[string]any)["detail"] != "auto" ||
		!strings.Contains(content[2].(map[string]any)["text"].(string), "downloaded text") ||
		!strings.HasPrefix(content[3].(map[string]any)["document_url"].(string), "data:application/pdf;base64,") ||
		content[4].(map[string]any)["document_url"] != "https://example.com/direct.pdf" ||
		!strings.HasPrefix(content[5].(map[string]any)["image_url"].(map[string]any)["url"].(string), "data:image/png;base64,") ||
		!strings.Contains(content[6].(map[string]any)["text"].(string), "octets") ||
		!strings.HasPrefix(content[7].(map[string]any)["document_url"].(string), "data:application/pdf;base64,") ||
		!strings.Contains(content[8].(map[string]any)["text"].(string), `name = "demo"`) ||
		content[9].(map[string]any)["text"] !=
			"-----BEGIN FILE id=\"t\" type=\"text/plain;charset=utf-8\"-----\nplain\n-----END FILE id=\"t\"-----" ||
		content[10].(map[string]any)["type"] != "text" ||
		!strings.Contains(content[10].(map[string]any)["text"].(string), "{}") {
		t.Fatalf("unexpected downloaded content: %#v", content)
	}
	for _, item := range []ai.UserContent{
		ai.DocumentURL{URL: server.URL + "/text", MediaType: "text/plain"},
		ai.ImageURL{URL: server.URL + "/octet", ForceDownload: ai.FileDownloadAllowLocal},
		ai.ImageURL{URL: server.URL + "/fail", MediaType: "image/png", ForceDownload: ai.FileDownloadAllowLocal},
		ai.DocumentURL{
			URL: server.URL + "/fail", MediaType: "text/plain", ForceDownload: ai.FileDownloadAllowLocal,
		},
		ai.DocumentURL{
			URL: server.URL + "/fail", MediaType: "application/pdf", ForceDownload: ai.FileDownloadAllowLocal,
		},
	} {
		_, err := model.Request(t.Context(), []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
			ai.UserPromptPart{Contents: []ai.UserContent{item}},
		}}}, ai.ModelRequestParams{})
		if err == nil {
			t.Fatalf("expected download error for %T", item)
		}
	}
}

func TestUnsupportedContent(t *testing.T) {
	model, requests := noRequestModel(t)
	tests := []struct {
		name    string
		content ai.UserContent
	}{
		{name: "audio", content: ai.AudioURL{URL: "https://example.com/a.mp3"}},
		{name: "video", content: ai.VideoURL{URL: "https://example.com/v.mp4"}},
		{name: "uploaded", content: ai.UploadedFile{FileID: "file"}},
		{name: "binary", content: ai.BinaryContent{MediaType: "audio/mpeg"}},
		{name: "document", content: ai.DocumentURL{URL: "https://example.com/file.doc", MediaType: "application/msword"}},
		{name: "unknown document", content: ai.DocumentURL{URL: "https://example.com/file"}},
		{name: "download mode", content: ai.ImageURL{
			URL: "https://example.com/image.png", ForceDownload: ai.FileDownloadMode("invalid"),
		}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			_, err := model.Request(t.Context(), []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
				ai.UserPromptPart{Contents: []ai.UserContent{test.content}},
			}}}, ai.ModelRequestParams{AllowText: true})
			if err == nil {
				t.Fatal("expected error")
			}
		})
	}
	for _, content := range []ai.UserContent{
		ai.AudioURL{URL: "https://example.com/a.mp3"},
		ai.VideoURL{URL: "https://example.com/v.mp4"},
		ai.UploadedFile{FileID: "file", Identifier: "uploaded"},
	} {
		_, err := model.Request(t.Context(), []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
			ai.ToolReturnPart{ToolName: "tool", ToolCallID: "call", Content: ai.ToolReturn{
				ReturnValue: "file", Content: []ai.UserContent{content},
			}},
		}}}, ai.ModelRequestParams{})
		if err == nil {
			t.Fatalf("expected rich content error for %T", content)
		}
	}
	if *requests != 0 {
		t.Fatalf("unexpected transport calls: %d", *requests)
	}
}

func TestRichToolContentIdentifiers(t *testing.T) {
	var payload map[string]any
	server := responseServer(t, `{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`, &payload)
	defer server.Close()
	model := mistral.NewModel("model", mistral.WithBaseURL(server.URL), mistral.WithHTTPClient(server.Client()))
	rich := &ai.ToolReturn{ReturnValue: "files", Content: []ai.UserContent{
		ai.ImageURL{URL: "https://example.com/i.png"},
		ai.DocumentURL{URL: "https://example.com/d.pdf", MediaType: "application/pdf"},
		ai.TextContent{Text: "extra"},
	}}
	_, err := model.Request(t.Context(), []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
		ai.ToolReturnPart{ToolName: "tool", ToolCallID: "call", Content: rich},
		ai.ToolReturnPart{ToolName: "tool", ToolCallID: "call-2", Content: (*ai.ToolReturn)(nil)},
	}}}, ai.ModelRequestParams{AllowText: true})
	if err != nil {
		t.Fatal(err)
	}
	messages := payload["messages"].([]any)
	if len(messages) != 4 || messages[0].(map[string]any)["role"] != "tool" ||
		messages[1].(map[string]any)["role"] != "tool" || messages[2].(map[string]any)["role"] != "assistant" ||
		messages[3].(map[string]any)["role"] != "user" {
		t.Fatalf("unexpected rich tool messages: %#v", messages)
	}
}

func TestUserMessageAfterToolMessage(t *testing.T) {
	adjacent := []string{"user", "assistant", "tool", "tool", "user"}
	separated := []string{"user", "assistant", "tool", "tool", "assistant", "user"}
	tests := []struct {
		name    string
		baseURL string
		options []mistral.Option
		roles   []string
	}{
		{name: "mistral-api", baseURL: "https://api.mistral.ai/v1", roles: adjacent},
		{name: "custom-base-url", baseURL: "https://mistral.example.com/v1", roles: separated},
		{
			name: "mistral-api-off", baseURL: "https://api.mistral.ai/v1", roles: separated,
			options: []mistral.Option{mistral.WithUserMessageAfterToolMessage(false)},
		},
		{
			name: "custom-base-url-on", baseURL: "https://mistral.example.com/v1", roles: adjacent,
			options: []mistral.Option{mistral.WithUserMessageAfterToolMessage(true)},
		},
	}
	history := []ai.ModelMessage{
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "Weather in Paris and London?"}}},
		ai.ModelResponse{Parts: []ai.ResponsePart{
			ai.ToolCallPart{ToolName: "get_weather", Args: json.RawMessage(`{"city":"Paris"}`), ToolCallID: "aB3dE5gH9"},
			ai.ToolCallPart{ToolName: "get_weather", Args: json.RawMessage(`{"city":"London"}`), ToolCallID: "kL7mN2pQ4"},
		}},
		ai.ModelRequest{Parts: []ai.RequestPart{
			ai.ToolReturnPart{ToolName: "get_weather", Content: "Sunny, 21C", ToolCallID: "aB3dE5gH9"},
			ai.ToolReturnPart{ToolName: "get_weather", Content: "Rainy, 12C", ToolCallID: "kL7mN2pQ4"},
			ai.UserPromptPart{Content: "Should I bring a jacket?"},
		}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			var payload map[string]any
			server := responseServer(t, `{"choices":[{"message":{"content":"Yes."},"finish_reason":"stop"}]}`, &payload)
			defer server.Close()
			client := server.Client()
			transport := client.Transport
			client.Transport = roundTripFunc(func(request *http.Request) (*http.Response, error) {
				request.URL.Scheme, request.URL.Host = "http", server.Listener.Addr().String()
				return transport.RoundTrip(request)
			})
			options := append([]mistral.Option{
				mistral.WithBaseURL(test.baseURL), mistral.WithHTTPClient(client),
			}, test.options...)
			model := mistral.NewModel("mistral-small-latest", options...)
			if _, err := model.Request(t.Context(), history, ai.ModelRequestParams{AllowText: true}); err != nil {
				t.Fatal(err)
			}
			var roles []string
			for _, message := range payload["messages"].([]any) {
				roles = append(roles, message.(map[string]any)["role"].(string))
			}
			if !slices.Equal(roles, test.roles) {
				t.Fatalf("unexpected roles: %v", roles)
			}
		})
	}
}
