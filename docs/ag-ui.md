# AG-UI

## Serve an agent

```go
package main

import (
    "net/http"

    ai "github.com/Kludex/pydantic-ai-go/ai"
    "github.com/Kludex/pydantic-ai-go/ai/models/openai"
    "github.com/Kludex/pydantic-ai-go/ai/ui/agui"
)

func main() {
    agent := ai.NewAgent[struct{}, string](openai.NewModel("gpt-5-mini"))
    adapter := agui.NewAdapter(agent, agui.Config{})

    server := &http.Server{Addr: ":8080", Handler: adapter.Handler(struct{}{})}
    if err := server.ListenAndServe(); err != nil {
        panic(err)
    }
}
```

Set `OPENAI_API_KEY`, then run the server:

```console
$ go run ./examples/agui
```

Send AG-UI `RunAgentInput` JSON to `POST /`. The response uses `text/event-stream` and emits AG-UI JSON in SSE `data` records.

While a run is quiet, as when the model thinks or a tool runs for a while, `Handler` sends a `: keepalive` SSE comment every 15 seconds. Proxies and load balancers would otherwise close the idle connection. Clients ignore comments. Set `KeepaliveInterval` in the config to change the interval, or to a negative value to send none.

## Trust client history

`RunAgentInput.messages` is untrusted. The adapter converts it to model messages and always calls `SanitizeMessages` before the run. The secure default removes client-authored system prompts, uploaded-file references, unsafe file settings, unresolved trailing tool calls, and the provider state on response parts (`StripProviderPartState`), such as native tool parts and provider item IDs.

Pass `Config.Sanitization` only when your authenticated application deliberately grants more authority. The adapter is not an authentication boundary.

The input's `threadId` becomes the agent conversation ID. Its `runId` remains the AG-UI protocol identity and is not forced onto the agent's run ID.

## Reject invalid requests

`Validate`, `RunStream`, and `PrepareInput` wrap every error caused by the client's request in `agui.ErrInvalidInput`. `Handler` answers those with `400 Bad Request` and the error text, before it starts the stream.

Call `Validate` when your HTTP framework decides the status code before handing the response to a streaming writer. It runs the same request checks as `RunStream` without starting the stream, calling the model, or calling `RunInputReceiver.SetAGUIRunInput`. Calling `RunStream` afterward still prepares the input for the run.

```go
if err := adapter.Validate(input); err != nil {
    http.Error(response, err.Error(), http.StatusBadRequest)
    return
}
response.Header().Set("Content-Type", "text/event-stream")
for event, err := range adapter.RunStream(ctx, input, deps) {
    if err != nil {
        log.Printf("agui stream failed: %v", err)
        return
    }
    encoded, _ := json.Marshal(event)
    _, _ = fmt.Fprintf(response, "data: %s\n\n", encoded)
}
```

The error text names what the client sent wrong, so it is safe to return. Other errors, from a provider or a tool, can name a host or part of a credential. Keep them out of client responses and count them as server failures.

!!! warning "`Handler` streams every other error verbatim"
    Once the stream starts, `Handler` sends the text of provider and tool errors to the client. If you must redact them, serve `RunStream` from your own handler and replace the message of any error that does not match `ErrInvalidInput`.

`NewAdapter` panics when `Config.Sanitization` is invalid, so a server misconfiguration never surfaces as a client error.

## Send multimodal input

```json
{
  "threadId": "thread-1",
  "runId": "run-1",
  "messages": [
    {
      "id": "user-1",
      "role": "user",
      "content": [
        {"type": "text", "text": "Describe this image."},
        {
          "type": "image",
          "source": {
            "type": "url",
            "value": "https://example.com/image.png",
            "mimeType": "image/png"
          }
        }
      ]
    }
  ]
}
```

User content accepts AG-UI text, legacy binary, image, audio, video, and document parts. A source can contain a URL or base64 data. Inline binary data is decoded before the model request.

Set `metadata.vendor_metadata` to preserve provider-specific file data. Set `metadata.force_download` to `safe` or `allow-local` only when the matching mode is allowed by `Config.Sanitization`. The secure default removes download authority from client-held history.

## Transform an existing event stream

```go
package main

import (
    "encoding/json"
    "fmt"

    ai "github.com/Kludex/pydantic-ai-go/ai"
    "github.com/Kludex/pydantic-ai-go/ai/ui/agui"
)

func main() {
    stream := ai.EventStream(func(yield func(ai.StreamEvent, error) bool) {
        yield(ai.PartStartEvent{
            Index:  0,
            PartID: "text",
            Part:   ai.TextPart{Content: "hello"},
        }, nil)
        yield(ai.FinishEvent{}, nil)
    })

    for event, err := range agui.TransformStream(stream, "thread-1", "run-1") {
        if err != nil {
            panic(err)
        }
        encoded, err := json.Marshal(event)
        if err != nil {
            panic(err)
        }
        fmt.Println(string(encoded))
    }
}
```

`TransformStream` is useful when agent events arrive through a queue or durable workflow instead of an HTTP request.

Application `CustomEvent` values become AG-UI `CUSTOM` events. The event name maps to `name`, and `Payload()` maps to `value`. Capability events are internal and are not forwarded. Use `SetUIVisible(false)` to keep a custom event server-side, or `ProjectForUI` to expose only a safe payload.

Cancel the context passed to `RunStream` to stop the agent run. The HTTP handler uses the request context, so a disconnected client cancels generation without a separate adapter token.

## Receive state and context

Implement `RunInputReceiver` on your dependency value to receive frontend state, context, and forwarded properties before each run. The adapter supplies generated or client-provided thread and run IDs with the values.

The receiver gets a detached JSON snapshot. Changes cannot mutate the request. Return an error to reject the run before the model is called. Dependencies that do not implement the interface ignore these optional application values.

`ForwardedInput.Events` is a run-scoped, concurrency-safe queue. Tools and application code can call `EmitStateSnapshot`, `EmitStateDelta`, or `EmitCustom`. The adapter detaches each JSON value and emits queued events before the terminal run event. State deltas use RFC 6902 JSON Patch arrays.

## Run frontend tools

Include AG-UI `tools` in the run input to expose functions implemented by the frontend. The adapter registers them as run-scoped external tools. It never executes them on the server.

A frontend tool emits the normal `TOOL_CALL_START`, `TOOL_CALL_ARGS`, and `TOOL_CALL_END` events without a server result. Keep the assistant tool call and the frontend's matching tool message in the next request history. This lets the model continue without registering the client tool on the reusable agent.

## Resume externally executed tools

Tools registered for external execution finish with an interrupt outcome. Each interrupt keeps the original tool-call ID and uses an `ext-` interrupt ID. Its response schema requires a `result` value.

Send the original assistant tool call back with a matching resume entry:

```json
{
  "interruptId": "ext-call_remote",
  "status": "resolved",
  "payload": {"result": {"temperature": 21}}
}
```

Use `status: "cancelled"` to return a failed tool result to the model. The adapter rejects duplicate, malformed, and unmatched resumes. It restores the external pending kind on sanitized client history before continuing the agent loop.

## Approve deferred tools

Tools registered with `WithApprovalRequired` finish the AG-UI run with an interrupt outcome. Each interrupt ID uses `int-<toolCallId>` and advertises the resume payload schema.

Resume the same client-held history with a `resume` entry:

```json
{
  "interruptId": "int-call_approve",
  "status": "completed",
  "payload": {
    "approved": true,
    "editedArgs": {"city": "London"}
  }
}
```

`approved` must be a JSON boolean. Missing or malformed decisions deny by default. `editedArgs` must be an object and fully replaces the original tool arguments. A cancelled entry denies with a cancellation message.

## Select a protocol version

Set `Config.Version` to the AG-UI version used by your frontend. The zero value targets `0.1.19`.

Versions before `0.1.11` receive the legacy `THINKING_*` lifecycle. Version `0.1.11` and later receive `REASONING_*` events. The adapter carries reasoning signatures and provider metadata through `REASONING_ENCRYPTED_VALUE`. Version `0.1.14` and later use the `reasoning` message role.

Every event includes a Unix-millisecond `timestamp`. A canceled agent run closes any open text message and emits `RUN_FINISHED` without a success or interrupt outcome because AG-UI has no cancellation outcome.

## Preserve generated and uploaded files

Set `Config.PreserveFileData` to emit generated `FilePart` values as `pydantic_ai_file` activity snapshots. File replacement deltas reuse the same activity message ID. The activity carries a data URL plus detached provider metadata.

The same setting reconstructs `pydantic_ai_file` and `pydantic_ai_uploaded_file` activities the frontend sends back. `@ag-ui/client` does not send activities back; see [Send activity records back](#send-activity-records-back). Uploaded provider references still require `Config.Sanitization.AllowUploadedFiles`. This second trust gate prevents file preservation from granting access to client-supplied provider files by itself.

File activities require AG-UI `0.1.19` or later. The default remains disabled because data URLs duplicate binary output in client-held history.

## Preserve durable activities

AG-UI `0.1.19` and later receives `ACTIVITY_SNAPSHOT` events for provider-neutral compaction boundaries and tools revealed during a run. The reserved activity types are `pydantic_ai_compaction` and `pydantic_ai_tool_availability_delta`.

Keep those activity messages in client-held history. The adapter reconstructs `CompactionPart` and `ToolAvailabilityDeltaPart` values on the next request. Unknown application activity types remain UI-only and are not sent to the model. Older protocol versions omit activity events.

## Send activity records back

The adapter restores reserved `pydantic_ai_*` activities only when the frontend sends them back. The JavaScript client `@ag-ui/client`, whose `HttpAgent` most AG-UI frontends use, does not. It keeps activity messages in `agent.messages` for rendering and leaves them out of every request. AG-UI treats activities as client-side state, and has since it added them in `0.0.42`.

Without them, the next run loads a different history:

- Tools a `ToolAvailabilityDeltaPart` revealed are hidden from the model again.
- The model sees everything before a compaction again, without the compaction boundary.
- Enqueued messages, such as a background task's result, are missing.
- Files kept with `Config.PreserveFileData` are dropped.

The request no longer starts with the same bytes either, so the prompt cache misses.

Keep history on the server when you can. Store the run's messages under the thread ID, pass them with `ai.WithMessageHistory`, and let the client supply only the latest turn. The records then never depend on the client.

If the frontend must hold the history, add this middleware. It puts the reserved activities from `agent.messages` back into each request, in their original positions:

```ts
import { HttpAgent } from '@ag-ui/client';

const agent = new HttpAgent({ url: '/agent' });
agent.use((input, next) => {
  const sent = new Map(input.messages.map((message) => [message.id, message]));
  const messages = agent.messages.flatMap((message) =>
    sent.has(message.id)
      ? [sent.get(message.id)!]
      : message.role === 'activity' && message.activityType.startsWith('pydantic_ai_')
        ? [message]
        : [],
  );
  return next.run({ ...input, messages });
});
```

!!! warning "Returned records are client-controlled"
    Activities the client sends back are untrusted like the rest of client-held history. The adapter applies the same sanitization to them.

## Keep enqueued messages

Messages you deliver with `RunContext.Enqueue` reach AG-UI `0.1.19` and later as an `ACTIVITY_SNAPSHOT` with `activityType` `pydantic_ai_enqueued_messages`. Its `messageId` is the enqueue ID, and `content.messages` holds the delivered messages as AG-UI messages. A UI renders only activity types it registered a renderer for, so these stay out of the chat but stay in client-held history. If the frontend sends the activity back on the next request, the adapter restores them at their position, as their own messages. `@ag-ui/client` does not send activities back; see [Send activity records back](#send-activity-records-back).

Enqueued system prompts are sent only when `Sanitization.AllowSystemPrompts` is `true` (`StreamConfig.AllowSystemPrompts` for `TransformStreamWithConfig`). When the server owns the system prompt, the client's copy would be stripped on the way back in, so sending it would only disclose it.

!!! note "Enqueued responses keep text and reasoning"
    Tool calls and files inside an enqueued `ModelResponse` are not streamed.

## Render MCP Apps

After the result of an [MCP Apps](mcp.md#render-mcp-apps) tool call, AG-UI `0.1.19` and later receives an `ACTIVITY_SNAPSHOT` with `activityType` `mcp-apps`. Its `content` holds `resourceUri`, `toolInput`, `result` (the full MCP `CallToolResult`), and `serverId` and `serverHash` (both the toolset ID, when set). This is the shape the AG-UI MCP Apps middleware emits, so renderers built for it work unchanged. The adapter ignores these activities when the client sends the history back.

## Preserve typed tools

AG-UI `0.1.11` and later receives namespaced `REASONING_ENCRYPTED_VALUE` events for typed tool calls and non-successful results. Echo those encrypted values on `ToolCall.encryptedValue` and tool-message `encryptedValue` fields. The adapter accepts only known tool kinds and failed, denied, interrupted, or skipped outcomes. Invalid client claims degrade to ordinary tool history.

Provider-native calls use `pyd_ai_builtin|<provider>|<call-id>` protocol IDs. The adapter restores the original provider and call ID when history returns.

System and developer messages both become system prompt parts. Secure sanitization still removes them unless you explicitly set `AllowSystemPrompts`.

## Event ordering

Each model response owns one assistant message. The adapter emits `TEXT_MESSAGE_START` before text or tool-call events from that response. A tool call uses that message ID as `parentMessageId`, including responses that start with a tool and contain no text.

Function and output tools emit start, argument, end, and result events. Provider-native tool calls use the same AG-UI lifecycle. Stopping the AG-UI consumer stops the underlying agent event iteration.

## Current scope

The adapter supports text and multimodal user messages, assistant reasoning, function calls, structured tool results, secure client-held history, versioned thinking and reasoning streams, normalized text and tool streaming, event timestamps, cancellation, standalone event transformation, generated protocol IDs, and SSE HTTP responses.

The adapter covers the audited AG-UI message, interrupt, and event surface.
