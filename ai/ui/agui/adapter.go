package agui

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"slices"
	"strconv"
	"sync/atomic"
	"time"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/internal/schema"
)

var generatedID atomic.Uint64

// Adapter converts between AG-UI requests and one typed agent.
type Adapter[Deps, Output any] struct {
	agent  *ai.Agent[Deps, Output]
	config Config
}

// NewAdapter creates an AG-UI adapter. Client message history is sanitized on every run.
func NewAdapter[Deps, Output any](agent *ai.Agent[Deps, Output], config Config) *Adapter[Deps, Output] {
	if agent == nil {
		panic("agui: agent must not be nil")
	}
	if config.MaxRequestBytes < 0 {
		panic("agui: maximum request bytes must not be negative")
	}
	if _, err := parseVersion(config.Version); err != nil {
		panic(err.Error())
	}
	config.Sanitization.AllowedFileURLSchemes = slices.Clone(config.Sanitization.AllowedFileURLSchemes)
	config.Sanitization.AllowedFileDownloadModes = slices.Clone(config.Sanitization.AllowedFileDownloadModes)
	config.Sanitization.ResolvedToolCallIDs = slices.Clone(config.Sanitization.ResolvedToolCallIDs)
	if _, _, err := ai.SanitizeMessages(nil, config.Sanitization); err != nil {
		panic(err.Error())
	}
	return &Adapter[Deps, Output]{agent: agent, config: config}
}

type preparedRun struct {
	prompt    ai.UserPromptPart
	history   []ai.ModelMessage
	deferred  *ai.DeferredToolResults
	forwarded ForwardedInput
}

// Validate checks whether input satisfies the adapter's request contract without
// invoking the model or a RunInputReceiver. Every returned error matches ErrInvalidInput.
func (adapter *Adapter[Deps, Output]) Validate(input RunAgentInput) error {
	_, err := adapter.prepareRun(input, "", "")
	return err
}

func (adapter *Adapter[Deps, Output]) prepareRun(
	input RunAgentInput, threadID string, runID string,
) (preparedRun, error) {
	prompt, history, deferred, err := prepareRunInput(
		input, adapter.config.Sanitization, adapter.config.PreserveFileData,
	)
	if err != nil {
		return preparedRun{}, inputError{err}
	}
	if err := validateTools(input.Tools); err != nil {
		return preparedRun{}, inputError{err}
	}
	forwarded, err := detachedForwardedInput(input, threadID, runID)
	if err != nil {
		return preparedRun{}, inputError{err}
	}
	return preparedRun{prompt: prompt, history: history, deferred: deferred, forwarded: forwarded}, nil
}

// RunStream runs one AG-UI input and emits protocol events.
func (adapter *Adapter[Deps, Output]) RunStream(
	ctx context.Context, input RunAgentInput, deps Deps, options ...ai.RunOption,
) iter.Seq2[Event, error] {
	threadID := input.ThreadID
	if threadID == "" {
		threadID = nextID("thread")
	}
	runID := input.RunID
	if runID == "" {
		runID = nextID("run")
	}
	return func(yield func(Event, error) bool) {
		prepared, err := adapter.prepareRun(input, threadID, runID)
		if err != nil {
			yield(Event{Type: EventRunError, Message: err.Error()}, err)
			return
		}
		var applicationEvents *EventQueue
		if receiver, ok := any(deps).(RunInputReceiver); ok {
			applicationEvents = prepared.forwarded.Events
			if err := receiver.SetAGUIRunInput(prepared.forwarded); err != nil {
				err = fmt.Errorf("agui: apply forwarded input: %w", err)
				yield(Event{Type: EventRunError, Message: err.Error()}, err)
				return
			}
		}
		runOptions := append([]ai.RunOption(nil), options...)
		runOptions = append(runOptions, ai.WithMessageHistory(prepared.history), ai.WithConversationID(threadID))
		if len(input.Tools) > 0 {
			tools := make([]ai.Tool[Deps], len(input.Tools))
			for index, tool := range input.Tools {
				tools[index] = ai.NewRawExternalTool[Deps](ai.ToolDefinition{
					Name: tool.Name, Description: tool.Description, Schema: cloneMap(tool.Parameters),
				})
			}
			runOptions = append(runOptions, ai.WithRunTools(tools...))
		}
		if prepared.deferred != nil {
			runOptions = append(runOptions, ai.WithDeferredToolResults(*prepared.deferred))
		}
		var stream *ai.StreamedRun[Output]
		if len(prepared.prompt.Contents) > 0 {
			stream = adapter.agent.RunStreamParts(ctx, prepared.prompt.Contents, deps, runOptions...)
		} else {
			stream = adapter.agent.RunStream(ctx, prepared.prompt.Content, deps, runOptions...)
		}
		for event, eventErr := range TransformStreamWithConfig(stream.Events(), StreamConfig{
			Version: adapter.config.Version, ThreadID: threadID, RunID: runID,
			PreserveFileData:   adapter.config.PreserveFileData,
			AllowSystemPrompts: adapter.config.Sanitization.AllowSystemPrompts,
		}) {
			terminal := event.Type == EventRunFinished || event.Type == EventRunError
			if terminal && !yieldQueuedEvents(yield, applicationEvents) {
				return
			}
			if !yield(event, eventErr) || eventErr != nil {
				return
			}
			if !terminal && !yieldQueuedEvents(yield, applicationEvents) {
				return
			}
		}
	}
}

// TransformStream converts an existing agent event stream to AG-UI events.
func TransformStream(stream ai.EventStream, threadID string, runID string) iter.Seq2[Event, error] {
	return TransformStreamWithConfig(stream, StreamConfig{ThreadID: threadID, RunID: runID})
}

// TransformStreamWithConfig converts an existing agent event stream with version-specific behavior.
func TransformStreamWithConfig(stream ai.EventStream, config StreamConfig) iter.Seq2[Event, error] {
	threadID := config.ThreadID
	if threadID == "" {
		threadID = nextID("thread")
	}
	runID := config.RunID
	if runID == "" {
		runID = nextID("run")
	}
	version, versionErr := parseVersion(config.Version)
	return func(yield func(Event, error) bool) {
		downstream := yield
		yield = func(event Event, err error) bool {
			if event.Timestamp == 0 {
				event.Timestamp = time.Now().UnixMilli()
			}
			return downstream(event, err)
		}
		if versionErr != nil {
			yield(Event{Type: EventRunError, Message: versionErr.Error()}, versionErr)
			return
		}
		if !yield(Event{Type: EventRunStarted, ThreadID: threadID, RunID: runID}, nil) {
			return
		}
		transformer := eventTransformer{
			runID: runID, version: version, preserveFileData: config.PreserveFileData,
			allowSystemPrompts: config.AllowSystemPrompts,
			calls:              map[string]bool{}, partCalls: map[string]string{}, nativeCalls: map[string]string{},
			partActivities: map[string]string{},
			outcome:        RunOutcome{Type: "success"},
		}
		for event, eventErr := range stream {
			if eventErr != nil {
				if !transformer.closeMessage(yield) {
					return
				}
				if errors.Is(eventErr, ai.ErrRunCancelled) {
					yield(Event{Type: EventRunFinished, ThreadID: threadID, RunID: runID}, nil)
					return
				}
				yield(Event{Type: EventRunError, Message: eventErr.Error()}, eventErr)
				return
			}
			if err := transformer.emit(yield, event); err != nil {
				if errors.Is(err, errConsumerStopped) {
					return
				}
				yield(Event{Type: EventRunError, Message: err.Error()}, err)
				return
			}
		}
		if !transformer.closeMessage(yield) {
			return
		}
		yield(Event{Type: EventRunFinished, ThreadID: threadID, RunID: runID, Outcome: &transformer.outcome}, nil)
	}
}

func yieldQueuedEvents(yield func(Event, error) bool, queue *EventQueue) bool {
	if queue == nil {
		return true
	}
	for _, event := range queue.drain() {
		if !yield(event, nil) {
			return false
		}
	}
	return true
}

func validateTools(tools []FrontendTool) error {
	names := make(map[string]struct{}, len(tools))
	for _, tool := range tools {
		if tool.Name == "" {
			return errors.New("agui: frontend tool name must not be empty")
		}
		if _, duplicate := names[tool.Name]; duplicate {
			return fmt.Errorf("agui: duplicate frontend tool name %q", tool.Name)
		}
		names[tool.Name] = struct{}{}
		if tool.Parameters == nil {
			continue
		}
		if _, err := schema.Compile(cloneMap(tool.Parameters)); err != nil {
			return fmt.Errorf("agui: frontend tool %q parameters: %w", tool.Name, err)
		}
	}
	return nil
}

func detachedForwardedInput(input RunAgentInput, threadID string, runID string) (ForwardedInput, error) {
	state, err := detachedJSONValue(input.State)
	if err != nil {
		return ForwardedInput{}, fmt.Errorf("agui: clone state: %w", err)
	}
	props, err := detachedJSONValue(input.ForwardedProps)
	if err != nil {
		return ForwardedInput{}, fmt.Errorf("agui: clone forwarded properties: %w", err)
	}
	return ForwardedInput{
		ThreadID: threadID, RunID: runID, State: state,
		Context: append([]Context(nil), input.Context...), ForwardedProps: props, Events: &EventQueue{},
	}, nil
}

func detachedJSONValue(value any) (any, error) {
	if value == nil {
		return nil, nil
	}
	encoded, err := json.Marshal(value)
	if err != nil {
		return nil, err
	}
	var detached any
	_ = json.Unmarshal(encoded, &detached)
	return detached, nil
}

func nextID(kind string) string {
	return "agui-" + kind + "-" + strconv.FormatUint(generatedID.Add(1), 10)
}

func resultContent(part ai.RequestPart) (string, string, error) {
	switch value := part.(type) {
	case ai.ToolReturnPart:
		if text, ok := value.Content.(string); ok {
			return value.ToolCallID, text, nil
		}
		encoded, err := json.Marshal(value.Content)
		if err != nil {
			return "", "", fmt.Errorf("agui: encode tool result: %w", err)
		}
		return value.ToolCallID, string(encoded), nil
	case ai.RetryPromptPart:
		return value.ToolCallID, value.ModelResponse(), nil
	default:
		return "", "", fmt.Errorf("agui: unsupported tool result part %T", part)
	}
}
