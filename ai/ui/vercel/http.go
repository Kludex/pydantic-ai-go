package vercel

import (
	"encoding/json"
	"errors"
	"io"
	"mime"
	"net/http"
	"slices"
	"strings"
	"time"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/internal/sse"
)

// Handler returns an HTTP handler for Vercel AI UI message stream requests.
// Deps and options must be safe to reuse across requests.
func (adapter *Adapter[Deps, Output]) Handler(deps Deps, options ...ai.RunOption) http.Handler {
	options = append([]ai.RunOption(nil), options...)
	return http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
		if request.Method != http.MethodPost {
			response.Header().Set("Allow", http.MethodPost)
			http.Error(response, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		if !adapter.config.DisableContentTypeCheck {
			allowed := adapter.config.AllowedContentTypes
			if allowed == nil {
				allowed = []string{"application/json"}
			}
			mediaType, _, err := mime.ParseMediaType(request.Header.Get("Content-Type"))
			mediaType = strings.ToLower(mediaType)
			if err != nil || !slices.ContainsFunc(allowed, func(value string) bool {
				return strings.EqualFold(strings.TrimSpace(value), mediaType)
			}) {
				http.Error(response, "unsupported content type", http.StatusUnsupportedMediaType)
				return
			}
		}
		maximum := adapter.config.MaxRequestBytes
		if maximum == 0 {
			maximum = 10 << 20
		}
		body, err := io.ReadAll(io.LimitReader(request.Body, maximum+1))
		if err != nil {
			http.Error(response, "read request body", http.StatusBadRequest)
			return
		}
		if int64(len(body)) > maximum {
			http.Error(response, "request body too large", http.StatusRequestEntityTooLarge)
			return
		}
		var input RequestData
		if err := json.Unmarshal(body, &input); err != nil {
			http.Error(response, "invalid Vercel AI request", http.StatusBadRequest)
			return
		}
		flusher, _ := response.(http.Flusher)
		started := false
		events := adapter.RunStream(request.Context(), input, deps, options...)
		sse.Pump(events, adapter.keepalive(), func(chunk Chunk, chunkErr error) bool {
			if !started {
				if errors.Is(chunkErr, ErrInvalidInput) {
					http.Error(response, chunkErr.Error(), http.StatusBadRequest)
					return false
				}
				response.Header().Set("Content-Type", "text/event-stream")
				response.Header().Set("Cache-Control", "no-cache")
				response.Header().Set("X-Accel-Buffering", "no")
				response.Header().Set("x-vercel-ai-ui-message-stream", "v1")
				started = true
			}
			encoded := []byte("[DONE]")
			if chunk.Type != ChunkDone {
				encoded, _ = json.Marshal(chunk)
			}
			return write(response, flusher, "data: "+string(encoded)+"\n\n") && chunkErr == nil
		}, func() bool { return !started || write(response, flusher, sse.Keepalive) })
	})
}

func write(response http.ResponseWriter, flusher http.Flusher, text string) bool {
	if _, err := io.WriteString(response, text); err != nil {
		return false
	}
	if flusher != nil {
		flusher.Flush()
	}
	return true
}

func (adapter *Adapter[Deps, Output]) keepalive() time.Duration {
	if adapter.config.KeepaliveInterval == 0 {
		return sse.DefaultKeepalive
	}
	return adapter.config.KeepaliveInterval
}
