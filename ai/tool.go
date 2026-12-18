package ai

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/Kludex/pydantic-ai-go/ai/internal/schema"
)

// RunContext carries run-scoped data into tools and dynamic hooks. The
// context.Context argument remains the cancellation signal carrier.
type RunContext[Deps any] struct {
	// Deps is the run's typed dependency value.
	Deps Deps
	// AgentName is the configured application agent identity.
	AgentName string
	// AgentDescription is the description resolved for this run.
	AgentDescription string
	// Prompt is the detached user input that started this run.
	Prompt UserPromptPart
	// Metadata is detached application metadata for this run.
	Metadata map[string]any
	// Retry is the zero-based retry count for the current tool or output.
	Retry int
	// MaxRetries is the applicable retry budget.
	MaxRetries int
	// RunID identifies this run.
	RunID string
	// ConversationID identifies related runs in one conversation.
	ConversationID string
	// ToolName is the current tool name and is empty outside tool processing.
	ToolName string
	// ToolCallID is the current model-assigned call ID.
	ToolCallID string
	// ToolCallApproved reports whether the current call resumed with approval.
	ToolCallApproved bool
	// ToolCallMetadata carries detached approval or external-execution metadata.
	ToolCallMetadata map[string]any
	// PartialOutput reports whether output validation is processing a stream snapshot.
	PartialOutput bool
	// Model is the concrete model selected for the current request.
	Model Model
	// ModelID is the application model ID selected for the current request.
	ModelID string
	// RunStep is the one-based logical model request number.
	RunStep int
	// ModelSettings contains detached settings prepared for the current request.
	ModelSettings ModelSettings
	// UsageLimits contains detached limits applied to this run.
	UsageLimits UsageLimits
	// Workspace provides this run's files and commands, or an unattached placeholder.
	Workspace *Workspace

	usage              *Usage
	usageMu            *sync.Mutex
	toolCalls          *atomic.Int64
	messages           *[]ModelMessage
	revealedTools      *map[string]struct{}
	pendingMessages    *pendingMessageQueue
	cancellation       *runCancellation
	emitEvent          func(StreamEvent, string, string, string) error
	capabilityID       string
	info               *RunInfo
	resolvedNativeTool map[string]NativeTool
	toolRetries        func(name string) int
	// toolNamePath holds the renames of the prefixed and renamed toolsets being listed, outermost first.
	toolNamePath []func(name string) string
}

// Usage returns the usage accumulated so far in this run.
func (rc *RunContext[Deps]) Usage() Usage {
	if rc.usageMu != nil {
		rc.usageMu.Lock()
		defer rc.usageMu.Unlock()
	}
	usage := rc.usage.Clone()
	usage.ToolCalls += int(rc.toolCalls.Load())
	return usage
}

// Messages returns the conversation so far in this run.
func (rc *RunContext[Deps]) Messages() []ModelMessage {
	if rc.messages == nil {
		return nil
	}
	return cloneModelMessages(*rc.messages)
}

// ContextWindowUsed returns the fraction of the active model's context window
// occupied by the latest model response: its input plus output tokens, with the
// input read from MarkInitialInputTokens when the provider merged several requests.
// The boolean is false before a response or when its usage or the model's context
// window is unknown.
func (rc *RunContext[Deps]) ContextWindowUsed() (float64, bool) {
	var messages []ModelMessage
	if rc.messages != nil {
		messages = *rc.messages
	}
	return contextWindowUsed(rc.Model, messages)
}

func contextWindowUsed(model Model, messages []ModelMessage) (float64, bool) {
	window := modelContextWindow(model)
	if window <= 0 {
		return 0, false
	}
	for index := len(messages) - 1; index >= 0; index-- {
		response, ok := messages[index].(ModelResponse)
		if !ok {
			continue
		}
		tokens := contextInputTokens(response) + response.Usage.OutputTokens
		if tokens <= 0 {
			return 0, false
		}
		return float64(tokens) / float64(window), true
	}
	return 0, false
}

func (rc *RunContext[Deps]) clone() *RunContext[Deps] {
	cloned := *rc
	cloned.Prompt = cloneUserPromptPart(rc.Prompt)
	cloned.Metadata = cloneSchemaMap(rc.Metadata)
	cloned.ToolCallMetadata = cloneSchemaMap(rc.ToolCallMetadata)
	cloned.ModelSettings = rc.ModelSettings.Clone()
	cloned.UsageLimits.ToolCallLimit = clonePointer(rc.UsageLimits.ToolCallLimit)
	cloned.UsageLimits.CostLimitUSD = clonePointer(rc.UsageLimits.CostLimitUSD)
	if rc.resolvedNativeTool != nil {
		cloned.resolvedNativeTool = make(map[string]NativeTool, len(rc.resolvedNativeTool))
		for id, tool := range rc.resolvedNativeTool {
			cloned.resolvedNativeTool[id] = cloneNativeTool(tool)
		}
	}
	return &cloned
}

// forTool is the context a tool's prepare function runs with: the tool's
// original name and the retry count kept under the name the model calls it by.
func (rc *RunContext[Deps]) forTool(name string) *RunContext[Deps] {
	exposed := name
	for _, rename := range slices.Backward(rc.toolNamePath) {
		exposed = rename(exposed)
	}
	prepared := rc.withToolNamePath(nil)
	prepared.ToolName = name
	if rc.toolRetries != nil {
		prepared.Retry = rc.toolRetries(exposed)
	}
	return prepared
}

func (rc *RunContext[Deps]) withToolNamePath(path []func(string) string) *RunContext[Deps] {
	cloned := *rc
	cloned.toolNamePath = path
	return &cloned
}

func (rc *RunContext[Deps]) withToolNameLayer(rename func(string) string) *RunContext[Deps] {
	return rc.withToolNamePath(append(slices.Clip(rc.toolNamePath), rename))
}

// RevealedTools returns model-facing deferred tool names revealed in this run
// or its resumed history, sorted for deterministic inspection.
func (rc *RunContext[Deps]) RevealedTools() []string {
	if rc.revealedTools == nil {
		return nil
	}
	names := make([]string, 0, len(*rc.revealedTools))
	for name := range *rc.revealedTools {
		names = append(names, name)
	}
	slices.Sort(names)
	return names
}

// Emit adds an application event, or a capability event from a capability-owned tool.
// Tool attribution is filled when the event does not already provide it.
func (rc *RunContext[Deps]) capabilityInfo() *RunInfo {
	info := *rc.info
	info.capabilityID = rc.capabilityID
	info.toolName = rc.ToolName
	info.toolCallID = rc.ToolCallID
	return &info
}

func (rc *RunContext[Deps]) Emit(event StreamEvent) error {
	if rc.emitEvent == nil {
		return fmt.Errorf("ai: event emission is only available during an agent run")
	}
	return rc.emitEvent(event, rc.capabilityID, rc.ToolName, rc.ToolCallID)
}

// Cancel requests cancellation of this run. In-flight model and tool calls
// receive cancellation through their context.Context. Concurrent tool calls
// are drained before the run returns a RunCancelledError. Cancel is
// idempotent and becomes a no-op after the run ends.
func (rc *RunContext[Deps]) Cancel() {
	if rc.cancellation != nil {
		rc.cancellation.cancelRun()
	}
}

var errStreamDetached = errors.New("ai: stream consumer detached")

func (r *run[Deps, Output]) cancelled() bool {
	return errors.Is(context.Cause(r.ctx), ErrRunCancelled) || errors.Is(r.ctx.Err(), context.DeadlineExceeded)
}

type runCancellation struct {
	mutex  sync.Mutex
	cancel context.CancelCauseFunc
	active bool
}

func (c *runCancellation) cancelRun() {
	c.mutex.Lock()
	defer c.mutex.Unlock()
	if c.active {
		c.cancel(ErrRunCancelled)
	}
}

func (c *runCancellation) stopStream() {
	c.mutex.Lock()
	defer c.mutex.Unlock()
	if c.active {
		c.cancel(errStreamDetached)
	}
}

func (c *runCancellation) finish() {
	c.mutex.Lock()
	defer c.mutex.Unlock()
	c.active = false
	c.cancel(nil)
}

func (c *runCancellation) isActive() bool {
	c.mutex.Lock()
	defer c.mutex.Unlock()
	return c.active
}

// ToolPrepareFunc customizes one tool definition before each model request.
// Return nil to omit the tool for that step. RunContext.ToolName is the tool's
// own name and RunContext.Retry its own retry count, also when PrefixToolset
// or RenameToolset exposes it under another name. A name the prepare function
// or another wrapper gives the tool is not followed.
type ToolPrepareFunc[Deps any] func(
	ctx context.Context, rc *RunContext[Deps], tool ToolDefinition,
) (*ToolDefinition, error)

// ArgsValidator validates typed tool arguments before the tool runs. Return
// an error from Retryf to ask the model for corrected arguments.
type ArgsValidator[Deps, Args any] func(
	ctx context.Context, rc *RunContext[Deps], args Args,
) error

// Tool is a reusable typed function tool. Create one with NewTool and add it
// to an agent or one run. Tool values are safe to reuse concurrently when
// their callbacks are safe to invoke concurrently.
type Tool[Deps any] struct {
	entry toolEntry[Deps]
}

// Definition returns a detached copy of the definition shown to models.
func (t Tool[Deps]) Definition() ToolDefinition { return cloneToolDefinition(t.entry.def) }

// NewTool creates a reusable function tool. The argument schema is reflected
// from Args and validated before fn runs.
func NewTool[Deps, Args, Result any](
	name string,
	fn func(ctx context.Context, rc *RunContext[Deps], args Args) (Result, error),
	opts ...ToolOption,
) Tool[Deps] {
	return newReflectedTool(name, fn, nil, nil, opts)
}

// NewToolWithArgsValidator creates a reusable function tool with a typed
// semantic validator that runs after decoding and before execution.
func NewToolWithArgsValidator[Deps, Args, Result any](
	name string,
	fn func(ctx context.Context, rc *RunContext[Deps], args Args) (Result, error),
	validate ArgsValidator[Deps, Args],
	opts ...ToolOption,
) Tool[Deps] {
	return newReflectedTool(name, fn, validate, nil, opts)
}

// NewPreparedTool creates a reusable function tool with per-step preparation.
func NewPreparedTool[Deps, Args, Result any](
	name string,
	fn func(ctx context.Context, rc *RunContext[Deps], args Args) (Result, error),
	prepare ToolPrepareFunc[Deps],
	opts ...ToolOption,
) Tool[Deps] {
	return newReflectedTool(name, fn, nil, prepare, opts)
}

// NewPreparedToolWithArgsValidator combines typed argument validation with
// per-step preparation on a reusable tool.
func NewPreparedToolWithArgsValidator[Deps, Args, Result any](
	name string,
	fn func(ctx context.Context, rc *RunContext[Deps], args Args) (Result, error),
	validate ArgsValidator[Deps, Args],
	prepare ToolPrepareFunc[Deps],
	opts ...ToolOption,
) Tool[Deps] {
	return newReflectedTool(name, fn, validate, prepare, opts)
}

// NewExternalTool creates a typed tool whose calls are returned to the caller
// instead of executed in the agent process.
func NewExternalTool[Deps, Args, Result any](name string, opts ...ToolOption) Tool[Deps] {
	def := toolDefinition[Args](name, opts)
	if def.ReturnSchema == nil {
		def.ReturnSchema = reflectedToolReturnSchema(reflect.TypeFor[Result]())
	}
	def.ExternalExecution = true
	return Tool[Deps]{entry: toolEntry[Deps]{
		def: cloneToolDefinition(def), validate: reflectedArgsValidator[Deps, Args](name, nil),
	}}
}

// NewSimpleTool creates a reusable tool that needs no run context or dependencies.
func NewSimpleTool[Deps, Args, Result any](
	name string,
	fn func(ctx context.Context, args Args) (Result, error),
	opts ...ToolOption,
) Tool[Deps] {
	return NewTool(name, func(ctx context.Context, _ *RunContext[Deps], args Args) (Result, error) {
		return fn(ctx, args)
	}, opts...)
}

// NewSimpleToolWithArgsValidator creates a reusable context-free tool with
// a typed validator that can inspect the run context.
func NewSimpleToolWithArgsValidator[Deps, Args, Result any](
	name string,
	fn func(ctx context.Context, args Args) (Result, error),
	validate ArgsValidator[Deps, Args],
	opts ...ToolOption,
) Tool[Deps] {
	return NewToolWithArgsValidator(name, func(
		ctx context.Context, _ *RunContext[Deps], args Args,
	) (Result, error) {
		return fn(ctx, args)
	}, validate, opts...)
}

// AddTool registers a tool on the agent. Registration panics after the
// agent's first run. Invalid arguments and Retryf errors become retry prompts.
func AddTool[Deps, Output, Args, Result any](
	a *Agent[Deps, Output],
	name string,
	fn func(ctx context.Context, rc *RunContext[Deps], args Args) (Result, error),
	opts ...ToolOption,
) {
	a.AddTool(NewTool(name, fn, opts...))
}

// AddToolWithArgsValidator registers a tool with a typed semantic validator.
// JSON decoding succeeds before validate runs. The tool function runs only
// after validate returns nil.
func AddToolWithArgsValidator[Deps, Output, Args, Result any](
	a *Agent[Deps, Output],
	name string,
	fn func(ctx context.Context, rc *RunContext[Deps], args Args) (Result, error),
	validate ArgsValidator[Deps, Args],
	opts ...ToolOption,
) {
	a.AddTool(NewToolWithArgsValidator(name, fn, validate, opts...))
}

// AddPreparedTool registers a tool with a per-step preparation callback.
// Preparation receives a fresh definition and runs before agent-wide tool
// preparation. Returning nil omits this tool for the current model request.
func AddPreparedTool[Deps, Output, Args, Result any](
	a *Agent[Deps, Output],
	name string,
	fn func(ctx context.Context, rc *RunContext[Deps], args Args) (Result, error),
	prepare ToolPrepareFunc[Deps],
	opts ...ToolOption,
) {
	a.AddTool(NewPreparedTool(name, fn, prepare, opts...))
}

// AddPreparedToolWithArgsValidator combines typed argument validation with
// per-step tool-definition preparation.
func AddPreparedToolWithArgsValidator[Deps, Output, Args, Result any](
	a *Agent[Deps, Output],
	name string,
	fn func(ctx context.Context, rc *RunContext[Deps], args Args) (Result, error),
	validate ArgsValidator[Deps, Args],
	prepare ToolPrepareFunc[Deps],
	opts ...ToolOption,
) {
	a.AddTool(NewPreparedToolWithArgsValidator(name, fn, validate, prepare, opts...))
}

func newReflectedTool[Deps, Args, Result any](
	name string,
	fn func(ctx context.Context, rc *RunContext[Deps], args Args) (Result, error),
	validate ArgsValidator[Deps, Args],
	prepare ToolPrepareFunc[Deps],
	opts []ToolOption,
) Tool[Deps] {
	def := toolDefinition[Args](name, opts)
	if def.ReturnSchema == nil {
		def.ReturnSchema = reflectedToolReturnSchema(reflect.TypeFor[Result]())
	}
	execute := func(ctx context.Context, rc *RunContext[Deps], validated any) (any, error) {
		args, ok := validated.(Args)
		if !ok {
			return nil, fmt.Errorf("validated arguments for tool %q have type %T, expected %T", name, validated, args)
		}
		return fn(ctx, rc, args)
	}
	return Tool[Deps]{entry: toolEntry[Deps]{
		def: cloneToolDefinition(def), validate: reflectedArgsValidator(name, validate), execute: execute, prepare: prepare,
	}}
}

func reflectedArgsValidator[Deps, Args any](name string, validate ArgsValidator[Deps, Args]) toolValidateFunc[Deps] {
	return func(ctx context.Context, rc *RunContext[Deps], rawArgs json.RawMessage) (any, error) {
		var args Args
		if err := json.Unmarshal(rawArgs, &args); err != nil {
			return nil, Retryf("invalid arguments for tool %q: %v", name, err)
		}
		// Model-chosen tool arguments must never honor force_download.
		resetFileURLForceDownload(reflect.ValueOf(&args).Elem())
		if validate != nil {
			if err := validate(ctx, rc, args); err != nil {
				return nil, err
			}
		}
		return args, nil
	}
}

func resetFileURLForceDownload(value reflect.Value) {
	switch value.Type() {
	case reflect.TypeFor[ImageURL](), reflect.TypeFor[VideoURL](),
		reflect.TypeFor[AudioURL](), reflect.TypeFor[DocumentURL]():
		value.FieldByName("ForceDownload").SetString(string(FileDownloadNever))
		return
	}
	switch value.Kind() {
	case reflect.Pointer:
		if !value.IsNil() {
			resetFileURLForceDownload(value.Elem())
		}
	case reflect.Interface:
		if !value.IsNil() {
			elem := value.Elem()
			copyVal := reflect.New(elem.Type()).Elem()
			copyVal.Set(elem)
			resetFileURLForceDownload(copyVal)
			value.Set(copyVal)
		}
	case reflect.Struct:
		for index := range value.NumField() {
			field := value.Field(index)
			if field.CanSet() {
				resetFileURLForceDownload(field)
			}
		}
	case reflect.Slice, reflect.Array:
		for index := range value.Len() {
			resetFileURLForceDownload(value.Index(index))
		}
	case reflect.Map:
		iter := value.MapRange()
		for iter.Next() {
			entry := iter.Value()
			copyVal := reflect.New(entry.Type()).Elem()
			copyVal.Set(entry)
			resetFileURLForceDownload(copyVal)
			value.SetMapIndex(iter.Key(), copyVal)
		}
	}
}

// AddExternalTool registers a typed externally executed tool.
func AddExternalTool[Deps, Output, Args, Result any](
	a *Agent[Deps, Output], name string, opts ...ToolOption,
) {
	a.AddTool(NewExternalTool[Deps, Args, Result](name, opts...))
}

// AddSimpleTool registers a tool that needs no run context or deps.
func AddSimpleTool[Deps, Output, Args, Result any](
	a *Agent[Deps, Output],
	name string,
	fn func(ctx context.Context, args Args) (Result, error),
	opts ...ToolOption,
) {
	a.AddTool(NewSimpleTool[Deps](name, fn, opts...))
}

// AddSimpleToolWithArgsValidator registers a context-free tool with a typed
// argument validator that can inspect the run context.
func AddSimpleToolWithArgsValidator[Deps, Output, Args, Result any](
	a *Agent[Deps, Output],
	name string,
	fn func(ctx context.Context, args Args) (Result, error),
	validate ArgsValidator[Deps, Args],
	opts ...ToolOption,
) {
	a.AddTool(NewSimpleToolWithArgsValidator[Deps](name, fn, validate, opts...))
}

// NewRawTool creates a reusable tool from an explicit definition, skipping
// schema reflection. It is the escape hatch for dynamic tools.
func NewRawTool[Deps any](
	def ToolDefinition,
	fn func(ctx context.Context, rawArgs json.RawMessage) (any, error),
	opts ...ToolOption,
) Tool[Deps] {
	return NewRawToolWithArgsValidator[Deps](def, fn, nil, opts...)
}

// NewRawToolWithArgsValidator creates a reusable raw-schema tool with a
// validator that can inspect the run context and unmodified JSON arguments.
func NewRawToolWithArgsValidator[Deps any](
	def ToolDefinition,
	fn func(ctx context.Context, rawArgs json.RawMessage) (any, error),
	validate ArgsValidator[Deps, json.RawMessage],
	opts ...ToolOption,
) Tool[Deps] {
	for _, opt := range opts {
		opt(&def)
	}
	validateArgs := func(ctx context.Context, rc *RunContext[Deps], rawArgs json.RawMessage) (any, error) {
		if validate != nil {
			if err := validate(ctx, rc, rawArgs); err != nil {
				return nil, err
			}
		}
		return slices.Clone(rawArgs), nil
	}
	execute := func(ctx context.Context, _ *RunContext[Deps], validated any) (any, error) {
		rawArgs, ok := validated.(json.RawMessage)
		if !ok {
			return nil, fmt.Errorf("validated arguments for tool %q have type %T, expected json.RawMessage", def.Name, validated)
		}
		return fn(ctx, rawArgs)
	}
	return Tool[Deps]{entry: toolEntry[Deps]{def: cloneToolDefinition(def), validate: validateArgs, execute: execute}}
}

// NewRawExternalTool creates an externally executed tool from an explicit definition.
func NewRawExternalTool[Deps any](def ToolDefinition, opts ...ToolOption) Tool[Deps] {
	for _, opt := range opts {
		opt(&def)
	}
	def.ExternalExecution = true
	return Tool[Deps]{entry: toolEntry[Deps]{
		def: cloneToolDefinition(def),
		validate: func(_ context.Context, _ *RunContext[Deps], rawArgs json.RawMessage) (any, error) {
			return slices.Clone(rawArgs), nil
		},
	}}
}

// AddRawTool registers a tool from an explicit definition, skipping schema reflection.
func (a *Agent[Deps, Output]) AddRawTool(
	def ToolDefinition,
	fn func(ctx context.Context, rawArgs json.RawMessage) (any, error),
	opts ...ToolOption,
) {
	a.AddTool(NewRawTool[Deps](def, fn, opts...))
}

// AddRawToolWithArgsValidator registers a raw-schema tool with validation
// that can inspect the run context and unmodified JSON arguments.
func (a *Agent[Deps, Output]) AddRawToolWithArgsValidator(
	def ToolDefinition,
	fn func(ctx context.Context, rawArgs json.RawMessage) (any, error),
	validate ArgsValidator[Deps, json.RawMessage],
	opts ...ToolOption,
) {
	a.AddTool(NewRawToolWithArgsValidator[Deps](def, fn, validate, opts...))
}

// ToolOption configures a tool at registration.
type ToolOption func(*ToolDefinition)

// WithDescription sets the tool description shown to the model.
func WithDescription(description string) ToolOption {
	return func(d *ToolDefinition) { d.Description = description }
}

// WithToolMetadata attaches local metadata for preparation and filtering
// hooks. Providers do not receive it.
func WithToolMetadata(metadata map[string]any) ToolOption {
	return func(d *ToolDefinition) { d.Metadata = cloneSchemaMap(metadata) }
}

// WithReturnSchema overrides the reflected local schema for a tool's return
// value. Use it for rich ToolReturn values whose inner type is not reflected.
func WithReturnSchema(returnSchema map[string]any) ToolOption {
	return func(d *ToolDefinition) { d.ReturnSchema = cloneSchemaMap(returnSchema) }
}

// WithReturnSchemaIncluded explicitly includes or omits the tool's return
// schema in provider definitions. The default is omitted.
func WithReturnSchemaIncluded(included bool) ToolOption {
	return func(definition *ToolDefinition) { definition.IncludeReturnSchema = &included }
}

// WithSequential makes a tool an execution barrier. Independent tools run
// concurrently by default. Calls before this tool finish first, this tool
// runs alone, and later calls start afterward.
func WithSequential() ToolOption {
	return func(d *ToolDefinition) { d.Sequential = true }
}

// WithStrict forces provider-native schema enforcement for tool arguments.
func WithStrict() ToolOption {
	strict := true
	return func(d *ToolDefinition) { d.Strict = &strict }
}

// WithoutStrict disables provider-native schema enforcement for this tool.
func WithoutStrict() ToolOption {
	strict := false
	return func(d *ToolDefinition) { d.Strict = &strict }
}

// WithDeferredLoading hides a tool until another tool reveals its name through
// ToolReturn.Tools. Hidden calls are rejected as unavailable.
func WithDeferredLoading() ToolOption {
	return func(d *ToolDefinition) { d.DeferLoading = true }
}

// WithNativeFallback keeps this function tool only when native is unsupported.
// Register native separately with WithNativeTools, WithRunNativeTools, or AddNativeTool.
func WithNativeFallback(native NativeTool) ToolOption {
	uniqueID := nativeToolPreferenceID(native)
	return func(definition *ToolDefinition) { definition.NativeFallbackFor = uniqueID }
}

// WithNativeCompanion marks this function tool as managed by native while it is supported.
// Providers can use the marker to render a native corpus or another paired representation.
func WithNativeCompanion(native NativeTool) ToolOption {
	uniqueID := nativeToolPreferenceID(native)
	return func(definition *ToolDefinition) { definition.NativeCompanionFor = uniqueID }
}

// WithApprovalRequired pauses before local execution until a caller approves.
func WithApprovalRequired() ToolOption {
	return func(d *ToolDefinition) { d.RequiresApproval = true }
}

// WithApprovalMetadata adds detached context to pending approval requests.
// It is local and is not included in provider tool definitions.
func WithApprovalMetadata(metadata map[string]any) ToolOption {
	return func(d *ToolDefinition) { d.ApprovalMetadata = cloneSchemaMap(metadata) }
}

// WithDynamicApproval allows a function to return RequestToolApproval based
// on its validated arguments or run context.
func WithDynamicApproval() ToolOption {
	return func(d *ToolDefinition) { d.DynamicApproval = true }
}

// WithExternalExecution returns calls for execution outside the agent process.
// Prefer NewExternalTool or NewRawExternalTool when no local function exists.
func WithExternalExecution() ToolOption {
	return func(d *ToolDefinition) { d.ExternalExecution = true }
}

// WithDynamicExternalExecution allows a function to return
// RequestExternalToolExecution for selected calls.
func WithDynamicExternalExecution() ToolOption {
	return func(d *ToolDefinition) { d.DynamicExternalExecution = true }
}

// WithToolKind declares what a tool is, independent of its name. Its calls and
// returns carry kind as ToolKind, so a hook or history processor can recognize
// the tool even after it is renamed or prefixed. Use a namespaced
// "namespace.name" kind such as "inventory.lookup", since every stored history
// records it.
func WithToolKind(kind ToolPartKind) ToolOption {
	segments := strings.Split(string(kind), ".")
	if len(segments) < 2 || slices.Contains(segments, "") {
		panic(fmt.Sprintf("ai: tool kind must be namespace.name, got %q", kind))
	}
	return func(d *ToolDefinition) { d.ToolKind = kind }
}

// WithToolMaxRetries overrides the function-tool retry budget for this tool.
func WithToolMaxRetries(n int) ToolOption {
	if n < 0 {
		panic(fmt.Sprintf("ai: tool max retries must be non-negative, got %d", n))
	}
	return func(d *ToolDefinition) { d.maxRetries = &n }
}

// WithToolTimeout sets the maximum duration of one tool call. The tool must
// honor context cancellation. A timeout becomes a retry prompt and consumes
// this tool's retry budget.
func WithToolTimeout(timeout time.Duration) ToolOption {
	if timeout <= 0 {
		panic(fmt.Sprintf("ai: tool timeout must be positive, got %s", timeout))
	}
	return func(d *ToolDefinition) { d.timeout = timeout }
}

func reflectedToolReturnSchema(resultType reflect.Type) map[string]any {
	for resultType.Kind() == reflect.Pointer {
		resultType = resultType.Elem()
	}
	if resultType == reflect.TypeFor[ToolReturn]() || resultType.Kind() == reflect.Interface {
		return nil
	}
	resultSchema, err := schema.ForType(resultType)
	if err != nil {
		return nil
	}
	return resultSchema
}

func containsNestedToolReturn(value any) bool {
	valueType := reflect.TypeOf(value)
	if valueType == nil || valueType.Kind() != reflect.Array && valueType.Kind() != reflect.Slice {
		return false
	}
	items := reflect.ValueOf(value)
	for index := range items.Len() {
		item := items.Index(index)
		if item.Kind() == reflect.Interface {
			item = item.Elem()
		}
		if item.IsValid() && (item.Type() == reflect.TypeFor[ToolReturn]() ||
			item.Type() == reflect.TypeFor[*ToolReturn]()) {
			return true
		}
	}
	return false
}

func toolDefinition[Args any](name string, opts []ToolOption) ToolDefinition {
	s, err := schema.For(reflect.TypeFor[Args]())
	if err != nil {
		panic(fmt.Sprintf("ai: tool %q: %v", name, err))
	}
	def := ToolDefinition{Name: name, Schema: s}
	for _, opt := range opts {
		opt(&def)
	}
	return def
}
