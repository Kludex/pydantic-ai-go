# Multimodal input

## Send an image URL

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/openai"
)

func main() {
	agent := ai.NewAgent[struct{}, string](openai.NewModel("gpt-5"))
	result, err := agent.RunParts(
		context.Background(),
		[]ai.UserContent{
			ai.TextContent{
				Text:     "Describe this image in one sentence.",
				Metadata: map[string]any{"source": "diagram-review"},
			},
			ai.ImageURL{URL: "https://example.com/diagram.png"},
		},
		struct{}{},
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

`RunParts` preserves content order.
Put the instruction before or after the image according to the prompt you want the provider to receive.
`TextContent.Metadata` remains in message history for your application but is not sent to the model.

OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, and Google models accept `ImageURL`. OpenAI and Anthropic can fetch the URL directly. Google downloads ordinary Gemini API URLs with SSRF protection, but sends Gemini Files API and Vertex AI URLs directly.

Set `VendorMetadata: map[string]any{"detail": "high"}` for OpenAI image detail. Set `ForceDownload` when you do not want a provider to fetch the URL directly.

OpenAI Responses renders ordered `input_text` and `input_image` items. Its `/responses/input_tokens` count includes the same multimodal request.

## Send a document and audio

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/openai"
)

func main() {
	agent := ai.NewAgent[struct{}, string](openai.NewResponsesModel("gpt-5.4"))
	result, err := agent.RunParts(
		context.Background(),
		[]ai.UserContent{
			ai.TextContent{Text: "Compare the report with the meeting recording."},
			ai.DocumentURL{URL: "https://example.com/report.pdf"},
			ai.AudioURL{URL: "https://example.com/meeting.mp3"},
		},
		struct{}{},
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

`DocumentURL` and `AudioURL` infer their media types from common file extensions. Set `MediaType` when a provider needs one and the URL has no extension. Persisted history writes `media_type: null` for an extensionless URL, so you can save and reload a request even when its provider consumes the URL directly. Each type provides `ResolvedIdentifier()` for a stable six-character file identifier.

Use `BinaryContentFromDataURI` to decode a base64 data URI. It preserves media type parameters such as `charset=utf-8` and accepts percent-encoded base64 payloads.

OpenAI Responses sends document and audio URLs as `input_file`. Forced downloads become base64 file data. On `gpt-6.3-astra`, the only model that reads audio there, audio goes as `input_audio` instead: WAV, MP3, MP4, WebM, or Ogg, always downloaded because `input_audio` takes only data URLs. OpenAI Chat Completions downloads audio and accepts MP3 or WAV data. It downloads documents, sends supported binary documents as files, and wraps text-like documents in stable file delimiters.

Anthropic accepts PDF URLs directly. It downloads forced PDFs and all plain-text documents. Anthropic does not accept audio input. Google models accept image, audio, document, and video URLs. Gemini API downloads ordinary URLs, while Vertex AI and Gemini Files API references remain remote file data.

OpenRouter sends document URLs directly through its Chat Completions file extension. Audio URLs are downloaded before they are sent.

## Send a video

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/openrouter"
)

func main() {
	agent := ai.NewAgent[struct{}, string](
		openrouter.NewModel("google/gemini-3-pro-preview"),
	)
	result, err := agent.RunParts(
		context.Background(),
		[]ai.UserContent{
			ai.TextContent{Text: "Describe this video in one sentence."},
			ai.VideoURL{URL: "https://example.com/demo.mp4"},
		},
		struct{}{},
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

OpenRouter sends `VideoURL` as its `video_url` extension. It also sends `BinaryContent` with a `video/*` media type as an inline video data URL.

`VideoURL` infers common video media types from the URL extension. Set `MediaType` when the URL has no recognizable extension. `ResolvedIdentifier()` returns a stable six-character identifier unless you provide `Identifier`.

Google sends YouTube URLs, Gemini Files API URLs, and Vertex `gs://` URLs directly. It downloads other Gemini API video URLs and sends the bytes inline.

### Agentic video processing

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/google"
)

func main() {
	agent := ai.NewAgent[struct{}, string](google.NewModel("gemini-3.7-flash"))
	result, err := agent.RunParts(
		context.Background(),
		[]ai.UserContent{
			ai.TextContent{Text: "Summarize the important moments with timestamps."},
			ai.VideoURL{
				URL:            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
				VendorMetadata: map[string]any{"media_processing": "AGENTIC"},
			},
		},
		struct{}{},
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

Agentic video processing lets Gemini inspect relevant video segments on demand. Without `media_processing`, Gemini uses its default static processing. [Google recommends](https://ai.google.dev/gemini-api/docs/generate-content/video-understanding#choose_a_processing_mode) static processing for short clips, whole-video summaries, latency-sensitive queries, or frame-level precision. Agentic processing suits long videos and retrieving specific moments or topics.

Google forwards `VendorMetadata["media_processing"]` as the per-part `mediaProcessing` field on `VideoURL`, `BinaryContent`, and `UploadedFile`. It composes with `media_resolution`. The video source and the processing mode are independent: a YouTube URL is still sent directly, without a download.

On the Gemini API, each processing step appears in the response as a `NativeToolCallPart` and `NativeToolReturnPart` named `media_processing`. Vertex AI returns signature-only parts for these steps, so they do not appear in the message history.

!!! note "Follow-up requests process the video again"
    Google omits media-processing steps from later requests because Gemini rejects them. The final text and its thought signature stay in history. When that history still includes the original video, a follow-up request processes it again and can incur more video-processing tokens.

## Control URL downloads

The zero-value `FileDownloadNever` mode lets a provider fetch a URL directly when its API supports that behavior. An adapter still downloads the file when its API requires inline data.

Set `ForceDownload: ai.FileDownloadSafe` to always download an image, document, audio file, or video. The downloader limits each response to 50 MiB and the files one model request downloads to 500 MiB in total, so a request carrying many URLs can't download the per-file limit once per URL. It also pins validated DNS addresses to prevent rebinding, and blocks private networks and cloud metadata endpoints. YouTube and Vertex `gs://` video references remain provider-hosted because they cannot be downloaded safely as ordinary HTTP files.

Set `ForceDownload: ai.FileDownloadAllowLocal` only when you intentionally need a private host. Cloud metadata endpoints remain blocked.

> [!WARNING]
> `FileDownloadAllowLocal` permits requests to loopback and private network addresses. Use it only with trusted URLs. The URL and every redirect remain restricted to HTTP or HTTPS.

## Send inline file bytes

```go
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/google"
)

func main() {
	image, err := os.ReadFile("diagram.png")
	if err != nil {
		log.Fatal(err)
	}

	agent := ai.NewAgent[struct{}, string](google.NewModel("gemini-2.5-flash"))
	result, err := agent.RunParts(
		context.Background(),
		[]ai.UserContent{
			ai.TextContent{Text: "List the components shown in this diagram."},
			ai.BinaryContent{Data: image, MediaType: "image/png"},
		},
		struct{}{},
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

`BinaryContent` copies the byte slice and vendor metadata before they reach reusable agent state or provider callbacks. Set `MediaType` to the real IANA media type, such as `image/png`, `audio/wav`, or `application/pdf`. `ResolvedIdentifier()` uses a stable digest unless you set `Identifier`.

Provider support depends on the media type. OpenAI Chat Completions accepts images, MP3 or WAV audio, and supported documents. OpenAI Responses accepts images and supported documents, and audio on `gpt-6.3-astra`. Anthropic accepts images, PDFs, and plain text. Google accepts each supported media category.

Inline content increases request size. Prefer a URL when the provider can fetch a stable private or public URL securely.

> [!WARNING]
> A URL can expose its host, path, query values, and access token to the model provider. Use short-lived signed URLs. Do not place long-lived credentials in the URL.

## Mark a prompt-cache boundary

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/anthropic"
)

func main() {
	agent := ai.NewAgent[struct{}, string](anthropic.NewModel("claude-sonnet-4-6"))
	result, err := agent.RunParts(
		context.Background(),
		[]ai.UserContent{
			ai.TextContent{Text: "A long, stable reference document..."},
			ai.CachePoint{TTL: ai.CachePointTTL1Hour},
			ai.TextContent{Text: "Summarize the reference document."},
		},
		struct{}{},
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

`CachePoint` marks the preceding content item. It cannot be the first item. The zero value uses five minutes. Anthropic accepts five-minute and one-hour boundaries and keeps the newest four. OpenAI GPT-5.6 Chat Completions and Responses use explicit cache breakpoints and ignore the per-marker TTL.

OpenRouter maps cache points for Anthropic and Gemini routes. It includes TTL only for Anthropic, enforces Anthropic's four-point limit, and sends OpenAI GPT-5.6 and GPT-6 routes `cache_control` without a TTL, which OpenRouter turns into OpenAI breakpoints, keeping at most four. Unsupported providers validate and omit the marker.

On OpenRouter Anthropic and Gemini routes, a `CachePoint` that opens a user message marks the end of the previous user message instead, keeping a one-hour TTL already there. A tool result in between does not carry it, because OpenRouter does not document `cache_control` on tool results. With no earlier user message the marker is dropped. A marker with only instructions or nothing before it, or with nothing after it in its message, returns an error.

## Reference an uploaded file

```go
package main

import (
	"context"
	"fmt"
	"log"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/openai"
)

func main() {
	agent := ai.NewAgent[struct{}, string](openai.NewResponsesModel("gpt-5.4"))
	result, err := agent.RunParts(
		context.Background(),
		[]ai.UserContent{
			ai.TextContent{Text: "Summarize the uploaded report."},
			ai.UploadedFile{
				FileID:       "file_abc123",
				ProviderName: "openai",
				MediaType:    "application/pdf",
			},
		},
		struct{}{},
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.Output)
}
```

`UploadedFile` references bytes already stored by a provider. File IDs are not portable. `ProviderName` must match the selected provider or the request fails before transport.

OpenAI Responses sends images as `input_image`, audio as `input_audio` on `gpt-6.3-astra`, and other files as `input_file`. Anthropic sends uploaded images and documents through file sources. Gemini accepts HTTPS references from the Google Files API. Vertex AI accepts `gs://` Google Cloud Storage references. OpenAI Chat Completions, Bedrock, xAI, and provider-specific file metadata remain parity work.

## Read generated files

`FilePart` represents binary output from a model or provider-native tool. OpenAI code interpreter and image generation use this part. Google image models return inline generated images as `FilePart` values and replay them as inline data in later Google requests. `FilePart.Content.Data`, provider details, histories, and stream events are detached before they reach consumers.

## Reuse multimodal history

`Result.Messages()` contains the original `UserPromptPart.Contents`. You can pass those messages to `WithMessageHistory` on another run.

The returned history is detached. Mutating file bytes, URL metadata, uploaded-file metadata, generated-file metadata, or replacing a content item does not change the completed run.
