package ai

import (
	"fmt"
	"net/url"
	"strings"
)

// MessageSanitizationOptions controls which values from untrusted message history are retained.
// The zero value strips system prompts, allows public HTTP and HTTPS URLs, resets forced downloads,
// rejects uploaded-file, provider file URL, and workspace references, and strips unresolved trailing tool calls.
type MessageSanitizationOptions struct {
	// AllowSystemPrompts trusts the client to own the model's highest-priority instructions.
	AllowSystemPrompts bool
	// StripCompactionParts prevents client boundaries from hiding a trusted history prefix.
	StripCompactionParts bool
	// AllowedFileURLSchemes defaults to HTTP and HTTPS when nil.
	// A non-nil empty slice rejects all explicit schemes.
	AllowedFileURLSchemes []string
	// AllowedFileDownloadModes permits selected non-default modes. FileDownloadNever is always permitted.
	AllowedFileDownloadModes []FileDownloadMode
	// AllowUploadedFiles trusts provider-hosted references supplied by the client: uploaded files, and file URLs
	// a provider resolves with the application's credentials, such as Gemini Files API and Cloud Storage URLs
	// or URLs without a scheme.
	AllowUploadedFiles bool
	// AllowWorkspaceRefs trusts client-supplied environment identities. Defaults to false.
	AllowWorkspaceRefs bool
	// StripProviderPartState drops the provider state a response's parts carry, which a model sends back
	// to the provider that produced them. Native tool calls and returns are dropped, except a paired
	// native tool search, which keeps only its queries, the names of the tools it found, its message, and
	// Anthropic's strategy. Text, thinking, file, speech, and tool call parts lose their ID, except a thinking
	// ID that names a kind of thinking, and every ProviderDetails key but phase, tool_plan, type, format,
	// index, thought_signature, and an extra_content holding only Gemini's thought signature. Thinking
	// signatures and compaction parts are kept. The AG-UI and Vercel AI adapters always set it, so a later
	// request does not continue provider state, such as a code execution container, from a client's copy.
	StripProviderPartState bool
	// ResolvedToolCallIDs retains trailing local calls that the server is resuming in this request.
	ResolvedToolCallIDs []string
}

// MessageSanitizationToolCall identifies a local tool call removed from untrusted history.
type MessageSanitizationToolCall struct {
	// Name is the stripped model-facing function name.
	Name string
	// ID is the stripped provider call identity.
	ID string
}

// MessageSanitizationReport describes security-sensitive values removed or reset by SanitizeMessages.
type MessageSanitizationReport struct {
	// StrippedSystemPrompts counts removed untrusted system parts.
	StrippedSystemPrompts int
	// StrippedWorkspaceRefs counts discarded environment identities.
	StrippedWorkspaceRefs int
	// StrippedCompactionParts counts removed durable provider boundaries.
	StrippedCompactionParts int
	// DroppedFileURLSchemes lists rejected URL schemes in encounter order.
	DroppedFileURLSchemes []string
	// ResetFileDownloadModes lists untrusted local download modes that were cleared.
	ResetFileDownloadModes []FileDownloadMode
	// DroppedUploadedFileProviders lists rejected provider-hosted references.
	DroppedUploadedFileProviders []string
	// DroppedProviderFileURLs counts rejected file URLs that a provider resolves with the application's credentials.
	DroppedProviderFileURLs int
	// StrippedToolCalls lists unresolved trailing local calls removed from history.
	StrippedToolCalls []MessageSanitizationToolCall
	// StrippedReservedMetadata counts requests and responses whose framework-reserved __pydantic_ai__ metadata was removed.
	StrippedReservedMetadata int
}

// Changed reports whether sanitization changed the supplied history.
func (report MessageSanitizationReport) Changed() bool {
	return report.StrippedSystemPrompts > 0 || report.StrippedWorkspaceRefs > 0 || report.StrippedCompactionParts > 0 ||
		len(report.DroppedFileURLSchemes) > 0 || len(report.ResetFileDownloadModes) > 0 ||
		len(report.DroppedUploadedFileProviders) > 0 || report.DroppedProviderFileURLs > 0 ||
		len(report.StrippedToolCalls) > 0 || report.StrippedReservedMetadata > 0
}

// SanitizeMessages removes values that are unsafe to honor from untrusted message history.
// It returns detached messages and a report suitable for application logging or audit records.
func SanitizeMessages(
	messages []ModelMessage, options MessageSanitizationOptions,
) ([]ModelMessage, MessageSanitizationReport, error) {
	state, err := newMessageSanitizer(options)
	if err != nil {
		return nil, MessageSanitizationReport{}, err
	}
	sanitized := make([]ModelMessage, 0, len(messages))
	for _, message := range messages {
		switch message := message.(type) {
		case ModelRequest:
			request, keep, sanitizeErr := state.request(message)
			if sanitizeErr != nil {
				return nil, MessageSanitizationReport{}, sanitizeErr
			}
			if keep {
				sanitized = append(sanitized, request)
			}
		case ModelResponse:
			response, keep, sanitizeErr := state.response(message)
			if sanitizeErr != nil {
				return nil, MessageSanitizationReport{}, sanitizeErr
			}
			if keep {
				sanitized = append(sanitized, response)
			}
		default:
			return nil, MessageSanitizationReport{}, fmt.Errorf("ai: sanitize unsupported message type %T", message)
		}
	}
	state.stripTrailingToolCalls(&sanitized)
	return sanitized, state.report(), nil
}

type messageSanitizer struct {
	allowSystemPrompts       bool
	stripCompactionParts     bool
	allowUploadedFiles       bool
	allowWorkspaceRefs       bool
	stripProviderPartState   bool
	strippedWorkspaceRefs    int
	allowedSchemes           map[string]struct{}
	allowedModes             map[FileDownloadMode]struct{}
	resolvedToolCallIDs      map[string]struct{}
	strippedSystems          int
	strippedCompactions      int
	droppedSchemes           map[string]struct{}
	resetModes               map[FileDownloadMode]struct{}
	droppedProviders         map[string]struct{}
	droppedProviderFileURLs  int
	strippedToolCalls        []MessageSanitizationToolCall
	strippedReservedMetadata int
}

func newMessageSanitizer(options MessageSanitizationOptions) (*messageSanitizer, error) {
	schemes := options.AllowedFileURLSchemes
	if schemes == nil {
		schemes = []string{"http", "https"}
	}
	state := &messageSanitizer{
		allowSystemPrompts: options.AllowSystemPrompts, stripCompactionParts: options.StripCompactionParts,
		allowWorkspaceRefs: options.AllowWorkspaceRefs, stripProviderPartState: options.StripProviderPartState,
		allowUploadedFiles: options.AllowUploadedFiles, allowedSchemes: make(map[string]struct{}, len(schemes)),
		allowedModes:        make(map[FileDownloadMode]struct{}, len(options.AllowedFileDownloadModes)),
		resolvedToolCallIDs: make(map[string]struct{}, len(options.ResolvedToolCallIDs)),
		droppedSchemes:      make(map[string]struct{}), resetModes: make(map[FileDownloadMode]struct{}),
		droppedProviders: make(map[string]struct{}),
	}
	for _, scheme := range schemes {
		normalized := strings.ToLower(strings.TrimSpace(scheme))
		parsed, err := url.Parse(normalized + ":")
		if normalized == "" || err != nil || parsed.Scheme != normalized {
			return nil, fmt.Errorf("ai: invalid allowed file URL scheme %q", scheme)
		}
		state.allowedSchemes[normalized] = struct{}{}
	}
	for _, mode := range options.AllowedFileDownloadModes {
		if mode == FileDownloadNever {
			continue
		}
		if err := mode.Validate(); err != nil {
			return nil, err
		}
		state.allowedModes[mode] = struct{}{}
	}
	for _, id := range options.ResolvedToolCallIDs {
		state.resolvedToolCallIDs[id] = struct{}{}
	}
	return state, nil
}
