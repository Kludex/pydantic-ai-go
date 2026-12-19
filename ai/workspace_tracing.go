package ai

import (
	"context"
	"errors"
	"fmt"
	"io/fs"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"
)

func (w *Workspace) startSpan(
	ctx context.Context, operation, filePath string, contentAttrs ...attribute.KeyValue,
) (context.Context, trace.Span, func(error)) {
	runtime, _ := ctx.Value(instrumentationRuntimeContextKey{}).(*InstrumentedModel)
	if runtime == nil || !w.Attached() {
		return ctx, nil, func(error) {}
	}
	if active, _ := ctx.Value(workspaceSpanActiveContextKey{}).(bool); active {
		return ctx, nil, func(error) {}
	}
	var attributes []attribute.KeyValue
	if runtime.includeContent {
		if filePath != "" {
			attributes = append(attributes, attribute.String("file.path", filePath))
		}
		attributes = append(attributes, contentAttrs...)
	}
	spanCtx, span := runtime.tracer.Start(ctx, "workspace "+operation, trace.WithAttributes(attributes...))
	spanCtx = context.WithValue(spanCtx, workspaceSpanActiveContextKey{}, true)
	finish := func(err error) {
		if err != nil {
			if errors.Is(err, fs.ErrNotExist) {
				// A missing file is an answer, often to a probe, not a failure.
				span.SetAttributes(attribute.String("error.type", "FileNotFoundError"))
			} else {
				span.SetAttributes(attribute.String("error.type", fmt.Sprintf("%T", err)))
				span.SetStatus(codes.Error, "")
				span.AddEvent("exception", trace.WithAttributes(
					attribute.String("exception.type", fmt.Sprintf("%T", err)),
					attribute.Bool("exception.escaped", true),
				))
			}
		}
		if ref := w.Ref(); ref != nil {
			span.SetAttributes(
				attribute.String("pydantic_ai.workspace.provider", ref.Provider),
				attribute.String("pydantic_ai.workspace.id", ref.ID),
			)
		}
		span.End()
	}
	return spanCtx, span, finish
}
