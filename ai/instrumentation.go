package ai

import (
	"context"
	"fmt"
	"iter"
	"slices"
	"sync"
	"time"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/metric"
	"go.opentelemetry.io/otel/trace"
)

// InstrumentationOption configures model request telemetry.
type InstrumentationOption func(*instrumentationConfig)

type instrumentationConfig struct {
	tracerProvider                   trace.TracerProvider
	meterProvider                    metric.MeterProvider
	includeContent                   bool
	includeBinaryContent             bool
	includeModelRequestParameters    bool
	excludeMessageHistory            bool
	useAggregatedUsageAttributeNames bool
	version                          int
	agentName                        string
	agentNameSet                     bool
	spanMetadataKeys                 []string
}

type instrumentationNames struct {
	runSpan            func(string) string
	toolSpan           func(string) string
	outputFunctionSpan func(string) string
	toolArguments      string
	toolResult         string
}

func namesForInstrumentationVersion(version int) instrumentationNames {
	if version == 2 {
		return instrumentationNames{
			runSpan:            func(string) string { return "agent run" },
			toolSpan:           func(string) string { return "running tool" },
			outputFunctionSpan: func(string) string { return "running output function" },
			toolArguments:      "tool_arguments", toolResult: "tool_response",
		}
	}
	return instrumentationNames{
		runSpan:            func(name string) string { return "invoke_agent " + name },
		toolSpan:           func(name string) string { return "execute_tool " + name },
		outputFunctionSpan: func(name string) string { return "execute_tool " + name },
		toolArguments:      "gen_ai.tool.call.arguments", toolResult: "gen_ai.tool.call.result",
	}
}

// WithInstrumentationTracerProvider selects a tracer provider instead of the global provider.
func WithInstrumentationTracerProvider(provider trace.TracerProvider) InstrumentationOption {
	return func(config *instrumentationConfig) { config.tracerProvider = provider }
}

// WithInstrumentationMeterProvider selects a meter provider instead of the global provider.
func WithInstrumentationMeterProvider(provider metric.MeterProvider) InstrumentationOption {
	return func(config *instrumentationConfig) { config.meterProvider = provider }
}

// WithInstrumentationContent controls prompt, completion, and tool content attributes.
func WithInstrumentationContent(include bool) InstrumentationOption {
	return func(config *instrumentationConfig) { config.includeContent = include }
}

// WithInstrumentationBinaryContent controls inline binary payloads when content is enabled.
func WithInstrumentationBinaryContent(include bool) InstrumentationOption {
	return func(config *instrumentationConfig) { config.includeBinaryContent = include }
}

// WithInstrumentationModelRequestParameters controls the full request-parameter attribute.
// OpenTelemetry tool definitions are emitted independently of this setting.
func WithInstrumentationModelRequestParameters(include bool) InstrumentationOption {
	return func(config *instrumentationConfig) { config.includeModelRequestParameters = include }
}

// WithInstrumentationMessageHistory controls whether each model request span's gen_ai.input.messages
// holds the whole message history. It is enabled by default. Disable it to record only the current
// request, the messages sent since the previous response, so long conversations don't repeat their
// history on every span. The run span's pydantic_ai.all_messages still holds the stored history.
func WithInstrumentationMessageHistory(include bool) InstrumentationOption {
	return func(config *instrumentationConfig) { config.excludeMessageHistory = !include }
}

// WithInstrumentationAgentName sets the agent name used by Instrumentation.
func WithInstrumentationAgentName(name string) InstrumentationOption {
	return func(config *instrumentationConfig) {
		config.agentName = name
		config.agentNameSet = true
	}
}

// WithInstrumentationVersion selects an upstream-compatible telemetry format version.
// Versions 2 through 6 are supported. Version 5 is the default.
func WithInstrumentationVersion(version int) InstrumentationOption {
	if version < 2 || version > 6 {
		panic("ai: instrumentation version must be between 2 and 6")
	}
	return func(config *instrumentationConfig) { config.version = version }
}

// WithInstrumentationAggregatedUsageAttributeNames controls whether run-level token attributes
// use gen_ai.aggregated_usage instead of gen_ai.usage. It is enabled by default.
func WithInstrumentationAggregatedUsageAttributeNames(enabled bool) InstrumentationOption {
	return func(config *instrumentationConfig) { config.useAggregatedUsageAttributeNames = enabled }
}

// WithInstrumentationSpanMetadataKeys records these top-level keys of the run's metadata on the run span and each
// of its model request, tool execution, and output function spans, as pydantic_ai.run.metadata.<key> attributes.
// This lets you filter or group model and tool calls by, for example, a tenant ID without joining on the run span.
// A key the metadata does not have, or has as nil, is left out. Strings, booleans, and numbers are recorded as
// they are, other values as JSON. You choose which keys are safe to record: they are recorded even when
// content is excluded. Spans outside an agent run have no run metadata, so a bare InstrumentedModel ignores this.
func WithInstrumentationSpanMetadataKeys(keys ...string) InstrumentationOption {
	return func(config *instrumentationConfig) { config.spanMetadataKeys = slices.Clone(keys) }
}

// InstrumentedModel emits OpenTelemetry spans and metrics around direct model requests.
type InstrumentedModel struct {
	*ModelWrapper
	tracer                        trace.Tracer
	tokenHistogram                metric.Int64Histogram
	costHistogram                 metric.Float64Histogram
	firstChunkHistogram           metric.Float64Histogram
	includeContent                bool
	includeBinaryContent          bool
	includeModelRequestParameters bool
	excludeMessageHistory         bool
	useAggregatedUsage            bool
	version                       int
	spanMetadataKeys              []string
}

// NewInstrumentedModel creates a transparent model decorator. Content is included by default.
func NewInstrumentedModel(model Model, options ...InstrumentationOption) *InstrumentedModel {
	instrumented, _, _ := newInstrumentationRuntime(options)
	instrumented.ModelWrapper = WrapModel(model)
	return instrumented
}

func newInstrumentationRuntime(options []InstrumentationOption) (*InstrumentedModel, string, bool) {
	config := instrumentationConfig{
		tracerProvider: otel.GetTracerProvider(), meterProvider: otel.GetMeterProvider(),
		includeContent: true, includeBinaryContent: true, includeModelRequestParameters: true,
		useAggregatedUsageAttributeNames: true, version: 5, agentName: "agent",
	}
	for _, option := range options {
		option(&config)
	}
	if config.tracerProvider == nil {
		config.tracerProvider = otel.GetTracerProvider()
	}
	if config.meterProvider == nil {
		config.meterProvider = otel.GetMeterProvider()
	}
	meter := config.meterProvider.Meter(otelScope)
	tokens, _ := meter.Int64Histogram(
		"gen_ai.client.token.usage", metric.WithUnit("{token}"),
		metric.WithDescription("Measures number of input and output tokens used"),
	)
	cost, _ := meter.Float64Histogram(
		"operation.cost", metric.WithUnit("{USD}"), metric.WithDescription("Monetary cost"),
	)
	firstChunk, _ := meter.Float64Histogram(
		"gen_ai.client.operation.time_to_first_chunk", metric.WithUnit("s"),
		metric.WithDescription("Time from issuing a streaming request to the first chunk"),
	)
	return &InstrumentedModel{
		tracer:         config.tracerProvider.Tracer(otelScope),
		tokenHistogram: tokens, costHistogram: cost, firstChunkHistogram: firstChunk,
		includeContent: config.includeContent, includeBinaryContent: config.includeBinaryContent,
		includeModelRequestParameters: config.includeModelRequestParameters,
		excludeMessageHistory:         config.excludeMessageHistory,
		useAggregatedUsage:            config.useAggregatedUsageAttributeNames, version: config.version,
		spanMetadataKeys: config.spanMetadataKeys,
	}, config.agentName, config.agentNameSet
}

func (model *InstrumentedModel) runMetadataAttributes(info *RunInfo) []attribute.KeyValue {
	if len(model.spanMetadataKeys) == 0 {
		return nil
	}
	metadata := info.Metadata()
	attributes := make([]attribute.KeyValue, 0, len(model.spanMetadataKeys))
	for _, key := range model.spanMetadataKeys {
		name := "pydantic_ai.run.metadata." + key
		switch value := metadata[key].(type) {
		case nil:
		case string:
			attributes = append(attributes, attribute.String(name, value))
		case bool:
			attributes = append(attributes, attribute.Bool(name, value))
		case int:
			attributes = append(attributes, attribute.Int(name, value))
		case int64:
			attributes = append(attributes, attribute.Int64(name, value))
		case float64:
			attributes = append(attributes, attribute.Float64(name, value))
		default:
			attributes = append(attributes, attribute.String(
				name, telemetryJSON(telemetryOutputValue(value, model.includeBinaryContent)),
			))
		}
	}
	return attributes
}

// currentRequestStart returns the index of the trailing requests no response has answered yet,
// together with any responses after them that continue a suspended response.
func currentRequestStart(messages []ModelMessage) int {
	index := len(messages)
	for index > 0 {
		if _, ok := messages[index-1].(ModelResponse); !ok {
			break
		}
		index--
	}
	for index > 0 {
		if _, ok := messages[index-1].(ModelRequest); !ok {
			break
		}
		index--
	}
	return index
}

// InstrumentModel wraps model unless it is already instrumented.
func InstrumentModel(model Model, options ...InstrumentationOption) Model {
	if _, ok := model.(*InstrumentedModel); ok {
		return model
	}
	return NewInstrumentedModel(model, options...)
}

// Request instruments a non-streaming request.
func (model *InstrumentedModel) Request(
	ctx context.Context, messages []ModelMessage, params ModelRequestParams,
) (*ModelResponse, error) {
	if modelRequestSpanActive(ctx) {
		return model.UnwrapModel().Request(ctx, messages, params)
	}
	spanCtx, request := model.startRequest(ctx, messages, params)
	response, err := model.UnwrapModel().Request(spanCtx, messages, params)
	request.finish(spanCtx, response, err, 0)
	return response, err
}

// CompactMessages instruments explicit provider compaction.
func (model *InstrumentedModel) CompactMessages(
	ctx context.Context, messages []ModelMessage, params ModelRequestParams,
) (*ModelResponse, error) {
	if compactionSpanActive(ctx) {
		return model.ModelWrapper.CompactMessages(ctx, messages, params)
	}
	request := ModelRequestContext{Messages: messages, Params: params}.Clone()
	if err := validateModelSettings(request.Params.Settings); err != nil {
		return nil, err
	}
	if request.Params.Settings.RequestTimeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, request.Params.Settings.RequestTimeout)
		defer cancel()
	}
	return model.compactMessages(ctx, model.ModelWrapper, request.Messages, request.Params)
}

func (model *InstrumentedModel) compactMessages(
	ctx context.Context, compactor ModelCompactor, messages []ModelMessage, params ModelRequestParams,
) (*ModelResponse, error) {
	spanCtx, request := model.startOperation(ctx, "compact", messages, params)
	response, err := compactor.CompactMessages(spanCtx, messages, params)
	request.finish(spanCtx, response, err, 0)
	return response, err
}

// StreamRequest instruments stream opening and keeps the span open through consumption.
func (model *InstrumentedModel) StreamRequest(
	ctx context.Context, messages []ModelMessage, params ModelRequestParams,
) (iter.Seq2[ModelStreamEvent, error], error) {
	if modelRequestSpanActive(ctx) {
		return model.ModelWrapper.StreamRequest(ctx, messages, params)
	}
	spanCtx, request := model.startRequest(ctx, messages, params)
	started := time.Now()
	events, err := model.ModelWrapper.StreamRequest(spanCtx, messages, params)
	if err != nil {
		request.finish(spanCtx, nil, err, 0)
		return nil, err
	}
	if events == nil {
		err := &UnexpectedModelBehaviorError{Message: "model returned no stream"}
		request.finish(spanCtx, nil, err, 0)
		return nil, err
	}
	return func(yield func(ModelStreamEvent, error) bool) {
		accumulator := newTelemetryStreamAccumulator()
		var streamErr error
		var firstChunk time.Duration
		for event, err := range events {
			if firstChunk == 0 {
				firstChunk = time.Since(started)
			}
			if err != nil {
				streamErr = err
				yield(nil, err)
				break
			}
			accumulator.observe(event)
			if !yield(event, nil) {
				break
			}
		}
		request.finish(spanCtx, accumulator.snapshot(), streamErr, firstChunk)
	}, nil
}

type instrumentedRequest struct {
	model     *InstrumentedModel
	operation string
	span      trace.Span
	messages  []ModelMessage
	params    ModelRequestParams
	observed  *modelRequestObservation
	once      sync.Once
}

func (model *InstrumentedModel) startRequest(
	ctx context.Context, messages []ModelMessage, params ModelRequestParams, extra ...attribute.KeyValue,
) (context.Context, *instrumentedRequest) {
	return model.startOperation(ctx, "chat", messages, params, extra...)
}

func (model *InstrumentedModel) startOperation(
	ctx context.Context, operation string, messages []ModelMessage, params ModelRequestParams,
	extra ...attribute.KeyValue,
) (context.Context, *instrumentedRequest) {
	attributes := []attribute.KeyValue{
		attribute.String("gen_ai.operation.name", operation),
		attribute.String("gen_ai.request.model", model.Name()),
		attribute.String("logfire.msg", operation+" "+model.Name()),
	}
	attributes = append(attributes, instrumentationBaggageAttributes(ctx)...)
	attributes = append(attributes, extra...)
	attributes = append(attributes, modelSettingAttributes(params.Settings)...)
	if definitions := telemetryToolDefinitions(params); definitions != "" {
		attributes = append(attributes, attribute.String("gen_ai.tool.definitions", definitions))
	}
	properties := map[string]any{}
	if model.includeModelRequestParameters {
		attributes = append(attributes, attribute.String(
			"model_request_parameters", telemetryRequestParameters(params, model.includeContent),
		))
		properties["model_request_parameters"] = map[string]any{"type": "object"}
	}
	attributes = append(attributes, attribute.String(
		"logfire.json_schema", telemetryJSON(map[string]any{"type": "object", "properties": properties}),
	))
	spanCtx, span := model.tracer.Start(
		ctx, operation+" "+model.Name(), trace.WithSpanKind(trace.SpanKindClient), trace.WithAttributes(attributes...),
	)
	if operation == "chat" {
		spanCtx = context.WithValue(spanCtx, modelRequestAttemptRecorderKey{}, &modelRequestAttemptRecorder{
			tracer: model.tracer, parent: span, includeContent: model.includeContent,
		})
	}
	if operation == "compact" {
		spanCtx = context.WithValue(spanCtx, compactionSpanContextKey{}, true)
	} else {
		spanCtx = context.WithValue(spanCtx, modelRequestSpanContextKey{}, true)
	}
	var observed *modelRequestObservation
	if operation == "chat" {
		observed, _ = ctx.Value(modelRequestObservationKey{}).(*modelRequestObservation)
	}
	if observed == nil {
		observed = &modelRequestObservation{}
		if operation == "chat" {
			observed.marks = bindCacheMarks(latestConversationID(messages))
		}
	}
	observed.started = time.Now()
	return spanCtx, &instrumentedRequest{
		model: model, operation: operation, span: span, messages: cloneModelMessages(messages), observed: observed,
		params: ModelRequestContext{Params: params}.Clone().Params,
	}
}

func (request *instrumentedRequest) finish(
	ctx context.Context, response *ModelResponse, requestErr error, firstChunk time.Duration,
) {
	request.once.Do(func() {
		if requestErr != nil {
			recordSpanError(request.span, requestErr, request.model.includeContent)
		}
		served := request.observed.response
		if response == nil {
			response = served
		}
		if response == nil {
			request.span.End()
			return
		}
		response = billedBeyond(response, request.observed.resumed)
		if request.operation == "chat" {
			if served != nil {
				recordCacheHealth(request.span, request.observed.marks, request.observed.model,
					request.observed.messages, request.observed.params, served, request.observed.finalSegment)
			} else {
				recordCacheHealth(request.span, request.observed.marks, request.model,
					request.messages, request.params, response, response)
			}
		}
		if firstChunk == 0 {
			firstChunk = request.observed.firstChunk
		}
		response = cloneModelResponse(response)
		attributes := responseTelemetryAttributes(response)
		inputMessages := request.messages
		if request.model.excludeMessageHistory {
			inputMessages = inputMessages[currentRequestStart(inputMessages):]
		}
		attributes = append(attributes,
			attribute.String("gen_ai.input.messages", telemetryMessagesJSON(
				inputMessages, request.model.includeContent, request.model.includeBinaryContent, request.model.version,
			)),
			attribute.String("gen_ai.output.messages", telemetryMessagesJSON(
				[]ModelMessage{*response}, request.model.includeContent, request.model.includeBinaryContent,
				request.model.version,
			)),
		)
		properties := map[string]any{
			"gen_ai.input.messages":  map[string]any{"type": "array"},
			"gen_ai.output.messages": map[string]any{"type": "array"},
		}
		if request.model.includeModelRequestParameters {
			properties["model_request_parameters"] = map[string]any{"type": "object"}
		}
		if request.model.includeContent && request.params.Instructions != "" {
			attributes = append(attributes, attribute.String(
				"gen_ai.system_instructions", telemetryJSON([]map[string]any{{
					"type": "text", "content": request.params.Instructions,
				}}),
			))
			properties["gen_ai.system_instructions"] = map[string]any{"type": "array"}
		}
		attributes = append(attributes, attribute.String(
			"logfire.json_schema", telemetryJSON(map[string]any{"type": "object", "properties": properties}),
		))
		if firstChunk > 0 {
			attributes = append(attributes, attribute.Float64(
				"gen_ai.client.operation.time_to_first_chunk", firstChunk.Seconds(),
			))
		}
		request.span.SetAttributes(attributes...)
		request.span.End()
		request.model.recordMetrics(ctx, response, firstChunk, request.operation)
	})
}

func recordSpanError(span trace.Span, err error, includeContent bool) {
	if includeContent {
		span.SetStatus(codes.Error, err.Error())
		span.RecordError(err)
		return
	}
	span.SetStatus(codes.Error, "")
	span.AddEvent("exception", trace.WithAttributes(
		attribute.String("exception.type", fmt.Sprintf("%T", err)),
		attribute.Bool("exception.escaped", true),
	))
}

func hasInstrumentedModel(model Model) bool { return findInstrumentedModel(model) != nil }

func findInstrumentedModel(model Model) *InstrumentedModel {
	seen := make([]Model, 0, 4)
	for !modelIsNil(model) {
		if instrumented, ok := model.(*InstrumentedModel); ok {
			return instrumented
		}
		for _, previous := range seen {
			if sameModelInstance(previous, model) {
				return nil
			}
		}
		seen = append(seen, model)
		wrapper, ok := model.(ModelUnwrapper)
		if !ok {
			return nil
		}
		model = wrapper.UnwrapModel()
	}
	return nil
}

func (model *InstrumentedModel) recordMetrics(
	ctx context.Context, response *ModelResponse, firstChunk time.Duration, operation string,
) {
	attributes := []attribute.KeyValue{attribute.String("gen_ai.operation.name", operation)}
	if response.ProviderName != "" {
		attributes = append(attributes,
			attribute.String("gen_ai.provider.name", response.ProviderName),
			attribute.String("gen_ai.system", response.ProviderName),
		)
	}
	attributes = append(attributes, attribute.String("gen_ai.request.model", model.Name()))
	if response.ModelName != "" {
		attributes = append(attributes, attribute.String("gen_ai.response.model", response.ModelName))
	}
	if response.Usage.InputTokens != 0 {
		model.tokenHistogram.Record(ctx, int64(response.Usage.InputTokens),
			metric.WithAttributes(append(attributes, attribute.String("gen_ai.token.type", "input"))...))
	}
	if response.Usage.OutputTokens != 0 {
		model.tokenHistogram.Record(ctx, int64(response.Usage.OutputTokens),
			metric.WithAttributes(append(attributes, attribute.String("gen_ai.token.type", "output"))...))
	}
	if response.Usage.CostUSD != nil {
		model.costHistogram.Record(ctx, *response.Usage.CostUSD, metric.WithAttributes(attributes...))
	} else if calculation, err := response.Price(); err == nil {
		model.costHistogram.Record(ctx, calculation.TotalPrice, metric.WithAttributes(attributes...))
	}
	if firstChunk > 0 {
		model.firstChunkHistogram.Record(ctx, firstChunk.Seconds(), metric.WithAttributes(attributes...))
	}
}
