package openai

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"iter"
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"time"

	ai "github.com/Kludex/pydantic-ai-go/ai"
)

// StreamRequest implements ai.StreamingModel using the Responses SSE API.
func (m *ResponsesModel) StreamRequest(
	ctx context.Context, msgs []ai.ModelMessage, params ai.ModelRequestParams,
) (iter.Seq2[ai.ModelStreamEvent, error], error) {
	if responseID, ok := suspendedResponsesID(msgs, m.providerName); ok {
		_, responseSettings, err := extractResponsesSettings(params.Settings)
		if err != nil {
			return nil, err
		}
		sequence, hasSequence := suspendedResponsesSequence(msgs)
		if !hasSequence {
			response, err := m.retrieveResponse(
				ctx, responseID, params.Settings.ExtraHeaders, responseSettings.IncludeRawAnnotations,
			)
			if err != nil {
				return nil, err
			}
			return staticResponsesEventStream(response), nil
		}
		return m.retrieveResponseStream(
			ctx, responseID, sequence, params.Settings.ExtraHeaders, responseSettings.IncludeRawAnnotations,
		)
	}
	ai.WarnUnsupportedSettings(ctx, m, params, ai.SettingStopSequences)
	payload, err := m.buildResponsesPayload(ctx, msgs, params, true)
	if err != nil {
		return nil, err
	}
	payload.Stream = true
	body, err := marshalRequest(payload, payload.ExtraBody)
	if err != nil {
		return nil, fmt.Errorf("openai: marshal request: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, m.baseURL+"/responses", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	if err := m.configureRequest(req, params.Settings.ExtraHeaders); err != nil {
		return nil, err
	}

	resp, err := m.httpClient.Do(req)
	if err != nil {
		return nil, ai.NewModelTransportError(ctx, m, "request", err)
	}
	if resp.StatusCode != http.StatusOK {
		data, err := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if err != nil {
			return nil, ai.NewModelTransportError(ctx, m, "read error response", err)
		}
		return nil, &APIError{StatusCode: resp.StatusCode, Body: string(data), ProviderName: m.providerName}
	}
	return m.responsesEventStream(ctx, resp.Body, nil, payload.IncludeRawAnnotations), nil
}

func (m *ResponsesModel) retrieveResponseStream(
	ctx context.Context, responseID string, sequence int, headers map[string]string, includeRawAnnotations bool,
) (iter.Seq2[ai.ModelStreamEvent, error], error) {
	query := url.Values{"stream": {"true"}, "starting_after": {strconv.Itoa(sequence)}}
	req, err := http.NewRequestWithContext(
		ctx, http.MethodGet,
		m.baseURL+"/responses/"+url.PathEscape(responseID)+"?"+query.Encode(), nil,
	)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept", "text/event-stream")
	if err := m.configureRequest(req, headers); err != nil {
		return nil, err
	}
	resp, err := m.httpClient.Do(req)
	if err != nil {
		return nil, ai.NewModelTransportError(ctx, m, "retrieve background response stream", err)
	}
	if resp.StatusCode != http.StatusOK {
		data, err := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if err != nil {
			return nil, ai.NewModelTransportError(ctx, m, "read error response", err)
		}
		return nil, &APIError{StatusCode: resp.StatusCode, Body: string(data), ProviderName: m.providerName}
	}
	return m.responsesEventStream(ctx, resp.Body, &ai.ResponseMetadataEvent{
		ModelName: m.name, ProviderName: m.providerName, ProviderURL: m.baseURL,
		ProviderResponseID: responseID,
		ProviderDetails:    map[string]any{"background": true, "sequence_number": sequence},
		State:              ai.ModelResponseStateSuspended,
	}, includeRawAnnotations), nil
}

func suspendedResponsesSequence(messages []ai.ModelMessage) (int, bool) {
	response := messages[len(messages)-1].(ai.ModelResponse)
	switch sequence := response.ProviderDetails["sequence_number"].(type) {
	case int:
		return sequence, true
	case float64:
		return int(sequence), true
	default:
		return 0, false
	}
}

type responsesStreamEvent struct {
	Type              string              `json:"type"`
	SequenceNumber    *int                `json:"sequence_number"`
	Delta             string              `json:"delta"`
	Arguments         json.RawMessage     `json:"arguments"`
	Refusal           string              `json:"refusal"`
	Logprobs          []map[string]any    `json:"logprobs"`
	Annotation        map[string]any      `json:"annotation"`
	ItemID            string              `json:"item_id"`
	OutputIndex       int                 `json:"output_index"`
	ContentIndex      int                 `json:"content_index"`
	SummaryIndex      int                 `json:"summary_index"`
	PartialImageB64   string              `json:"partial_image_b64"`
	PartialImageIndex int                 `json:"partial_image_index"`
	OutputFormat      string              `json:"output_format"`
	Item              responsesOutputItem `json:"item"`
	Part              struct {
		Text string `json:"text"`
	} `json:"part"`
	Response responsesResponse `json:"response"`
	Error    struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
}

func (m *ResponsesModel) responsesEventStream(
	ctx context.Context, body io.ReadCloser, seed *ai.ResponseMetadataEvent, includeRawAnnotations bool,
) iter.Seq2[ai.ModelStreamEvent, error] {
	return func(yield func(ai.ModelStreamEvent, error) bool) {
		defer func() { _ = body.Close() }()
		scanner := bufio.NewScanner(body)
		scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
		var latest *responsesStreamEvent
		var lastSequence *int
		emittedParts := false
		refusal := ""
		hasRefusal := false
		var responseTimestamp time.Time
		pendingServerSearchCallIDs := make([]string, 0)
		textPhases := make(map[string]string)
		textAnnotations := make(map[string][]map[string]any)
		textStarted := make(map[string]bool)
		imageFiles := make(map[string]bool)
		mcpListReturns := make(map[string]struct{})
		functionCallArgs := make(map[string]string)
		finalizedFunctionCalls := make(map[string]bool)
		if seed != nil {
			if sequence, ok := seed.ProviderDetails["sequence_number"].(int); ok {
				lastSequence = &sequence
			}
			latest = &responsesStreamEvent{Response: responsesResponse{
				ID: seed.ProviderResponseID, Model: seed.ModelName, Status: "in_progress",
				Background: providerBool(seed.ProviderDetails, "background"),
			}}
			if !yield(*seed, nil) {
				return
			}
		}
		for scanner.Scan() {
			data, ok := strings.CutPrefix(scanner.Text(), "data:")
			if !ok {
				continue
			}
			data = strings.TrimSpace(data)
			if data == "[DONE]" {
				continue
			}
			var event responsesStreamEvent
			if err := json.Unmarshal([]byte(data), &event); err != nil {
				yield(nil, ai.NewModelTransportError(ctx, m, "parse Responses stream event", err))
				return
			}
			if event.SequenceNumber != nil {
				sequence := *event.SequenceNumber
				lastSequence = &sequence
			}
			if event.Response.ID != "" {
				snapshot := event
				latest = &snapshot
			}
			var metadataResponse *responsesResponse
			if event.Response.ID != "" {
				metadataResponse = &event.Response
			} else if event.SequenceNumber != nil && latest != nil {
				metadataResponse = &latest.Response
			}
			if metadataResponse != nil && event.Type != "response.completed" &&
				event.Type != "response.failed" && event.Type != "response.incomplete" {
				rawFinishReason, providerDetails, timestamp, state := metadataResponse.metadata()
				if lastSequence != nil {
					if providerDetails == nil {
						providerDetails = map[string]any{}
					}
					providerDetails["sequence_number"] = *lastSequence
				}
				modelName := metadataResponse.Model
				if modelName == "" {
					modelName = m.name
				}
				responseTimestamp = timestamp
				if !yield(ai.ResponseMetadataEvent{
					Usage: metadataResponse.usage(), ModelName: modelName, Timestamp: timestamp,
					ProviderName: m.providerName, ProviderURL: m.baseURL, ProviderDetails: providerDetails,
					ProviderResponseID: metadataResponse.ID,
					FinishReason:       openAIResponsesFinishReason(rawFinishReason), State: state,
				}, nil) {
					return
				}
			}
			switch event.Type {
			case "response.refusal.delta":
				hasRefusal = true
				refusal += event.Delta
			case "response.refusal.done":
				hasRefusal = true
				if event.Refusal != "" {
					refusal = event.Refusal
				}
			case "response.output_text.delta":
				if event.Delta == "" {
					continue
				}
				emittedParts = true
				partID := fmt.Sprintf("output:%d:content:%d:text", event.OutputIndex, event.ContentIndex)
				textStarted[partID] = true
				providerName := ""
				if event.ItemID != "" {
					providerName = m.providerName
				}
				var providerDetails map[string]any
				if phase := textPhases[event.ItemID]; phase != "" {
					providerDetails = map[string]any{"phase": phase}
					delete(textPhases, event.ItemID)
				}
				if !yield(ai.TextDeltaEvent{
					PartID: partID, Delta: event.Delta, ID: event.ItemID, ProviderName: providerName,
					ProviderDetails: providerDetails,
				}, nil) {
					return
				}
			case "response.output_text.annotation.added":
				if includeRawAnnotations {
					textAnnotations[event.ItemID] = append(textAnnotations[event.ItemID], event.Annotation)
				}
			case "response.output_text.done":
				partID := fmt.Sprintf("output:%d:content:%d:text", event.OutputIndex, event.ContentIndex)
				if !textStarted[partID] {
					continue
				}
				delete(textStarted, partID)
				providerDetails := map[string]any{}
				if annotations := textAnnotations[event.ItemID]; len(annotations) > 0 {
					providerDetails["annotations"] = annotations
				}
				if len(event.Logprobs) > 0 {
					providerDetails["logprobs"] = event.Logprobs
				}
				if phase := textPhases[event.ItemID]; phase != "" {
					providerDetails["phase"] = phase
					delete(textPhases, event.ItemID)
				}
				if len(providerDetails) > 0 {
					emittedParts = true
					if !yield(ai.TextDeltaEvent{
						PartID: partID, ID: event.ItemID, ProviderName: m.providerName,
						ProviderDetails: providerDetails,
					}, nil) {
						return
					}
				}
			case "response.reasoning_summary_text.delta", "response.reasoning_text.delta":
				emittedParts = true
				partID := responsesThinkingPartID(event)
				if !yield(ai.ThinkingDeltaEvent{
					PartID: partID, Delta: event.Delta, ID: event.ItemID, ProviderName: m.providerName,
				}, nil) {
					return
				}
			case "response.reasoning_summary_part.added":
				partID := responsesThinkingPartID(event)
				if event.Part.Text != "" {
					emittedParts = true
				}
				if event.Part.Text != "" && !yield(ai.ThinkingDeltaEvent{
					PartID: partID, Delta: event.Part.Text, ID: event.ItemID, ProviderName: m.providerName,
				}, nil) {
					return
				}
			case "response.output_item.added":
				switch event.Item.Type {
				case "compaction":
					if event.Item.EncryptedContent != "" {
						emittedParts = true
						if !yield(ai.CompactionEvent{
							PartID: "item:" + event.Item.ID, ID: event.Item.ID, ProviderName: m.providerName,
							EncryptedContent: event.Item.EncryptedContent,
						}, nil) {
							return
						}
					}
				case "function_call":
					emittedParts = true
					partID := responsesToolPartID(event)
					var providerDetails map[string]any
					if event.Item.Namespace != "" {
						providerDetails = map[string]any{"namespace": event.Item.Namespace}
					}
					if !yield(ai.ToolCallStartEvent{
						PartID: partID, ToolName: event.Item.Name, ToolCallID: responsesCallID(event.Item.CallID),
						ID: event.Item.ID, ProviderName: m.providerName, ProviderDetails: providerDetails,
					}, nil) {
						return
					}
					functionCallArgs[partID] = ""
					if len(event.Item.Arguments) > 0 && string(event.Item.Arguments) != `""` {
						arguments, err := normalizeResponsesArguments(event.Item.Arguments)
						if err != nil {
							yield(nil, err)
							return
						}
						functionCallArgs[partID] = string(arguments)
						if !yield(ai.ToolCallDeltaEvent{PartID: partID, ArgsDelta: string(arguments)}, nil) {
							return
						}
					}
				case "code_interpreter_call":
					emittedParts = true
					partID := responsesToolPartID(event)
					if !yield(ai.ToolCallStartEvent{
						PartID: partID, ToolName: "code_execution", ToolCallID: event.Item.ID,
						ToolKind: ai.ToolPartKindCodeExecution, ID: event.Item.ID,
						ProviderName: m.providerName, Native: true,
					}, nil) || !yield(ai.ToolCallDeltaEvent{
						PartID: partID, ArgsDelta: responsesCodeArgumentPrefix(event.Item),
					}, nil) {
						return
					}
				case "file_search_call", "collections_search_call":
					emittedParts = true
					if !yield(ai.ToolCallStartEvent{
						PartID: responsesToolPartID(event), ToolName: "file_search", ToolCallID: event.Item.ID,
						ToolKind: ai.ToolPartKindFileSearch, ID: event.Item.ID,
						ProviderName: m.providerName, Native: true,
					}, nil) {
						return
					}
				case "x_search_call", "attachment_search_call":
					emittedParts = true
					toolName := "x_search"
					toolKind := ai.ToolPartKindXSearch
					if event.Item.Type == "attachment_search_call" {
						toolName = "attachment_search"
						toolKind = ai.ToolPartKindFileSearch
					}
					if !yield(ai.ToolCallStartEvent{
						PartID: responsesToolPartID(event), ToolName: toolName, ToolCallID: event.Item.ID,
						ToolKind: toolKind, ID: event.Item.ID, ProviderName: m.providerName, Native: true,
					}, nil) {
						return
					}
				case "mcp_approval_request":
					yield(nil, fmt.Errorf("openai: MCP approval requests are not supported"))
					return
				case "mcp_list_tools", "mcp_call":
					emittedParts = true
					partID := responsesToolPartID(event)
					if !yield(ai.ToolCallStartEvent{
						PartID: partID, ToolName: "mcp_server:" + event.Item.ServerLabel,
						ToolCallID: event.Item.ID, ToolKind: ai.ToolPartKindMCPServer, ID: event.Item.ID,
						ProviderName: m.providerName, Native: true,
					}, nil) {
						return
					}
					arguments := `{"action":"list_tools"}`
					if event.Item.Type == "mcp_call" {
						arguments = responsesMCPCallArgumentPrefix(event.Item)
					}
					if !yield(ai.ToolCallDeltaEvent{PartID: partID, ArgsDelta: arguments}, nil) {
						return
					}
				case "image_generation_call":
					emittedParts = true
					if !yield(ai.ToolCallStartEvent{
						PartID: responsesToolPartID(event), ToolName: "image_generation", ToolCallID: event.Item.ID,
						ToolKind: ai.ToolPartKindImageGeneration, ID: event.Item.ID,
						ProviderName: m.providerName, Native: true,
					}, nil) {
						return
					}
				case "web_search_call":
					emittedParts = true
					if !yield(ai.ToolCallStartEvent{
						PartID: responsesToolPartID(event), ToolName: "web_search", ToolCallID: event.Item.ID,
						ToolKind: ai.ToolPartKindWebSearch, ID: event.Item.ID, ProviderName: m.providerName, Native: true,
						ProviderDetails: map[string]any{"status": event.Item.Status},
					}, nil) {
						return
					}
				case "tool_search_call":
					emittedParts = true
					switch event.Item.Execution {
					case "client":
						if !yield(ai.ToolCallStartEvent{
							PartID: responsesToolPartID(event), ToolName: ai.ToolSearchName,
							ToolKind: ai.ToolPartKindToolSearch, ID: event.Item.ID,
							ProviderName: m.providerName, ProviderDetails: map[string]any{"execution": "client"},
						}, nil) {
							return
						}
					case "server":
						callID := responsesEffectiveCallID(event.Item)
						if event.Item.CallID == nil {
							pendingServerSearchCallIDs = append(pendingServerSearchCallIDs, callID)
						}
						if !yield(ai.ToolCallStartEvent{
							PartID: responsesToolPartID(event), ToolName: ai.ToolSearchName, ToolCallID: callID,
							ToolKind: ai.ToolPartKindToolSearch, ID: event.Item.ID, ProviderName: m.providerName, Native: true,
							ProviderDetails: map[string]any{
								"call_id":   responsesNullableCallID(event.Item.CallID),
								"execution": "server", "status": event.Item.Status,
							},
						}, nil) {
							return
						}
					}
				case "reasoning_deadline", "current_time_reminder", "clock_call", "clock_call_output":
				case "message":
					if event.Item.Phase != "" {
						textPhases[event.Item.ID] = event.Item.Phase
					}
				case "reasoning":
					if event.Item.EncryptedContent != "" {
						emittedParts = true
					}
					if event.Item.EncryptedContent != "" && !yield(ai.ThinkingDeltaEvent{
						PartID: responsesThinkingPartID(event), ID: event.Item.ID,
						SignatureDelta: event.Item.EncryptedContent, ProviderName: m.providerName,
					}, nil) {
						return
					}
				}
			case "response.function_call_arguments.delta":
				partID := responsesToolPartID(event)
				arguments, started := functionCallArgs[partID]
				if !started || finalizedFunctionCalls[partID] {
					continue
				}
				functionCallArgs[partID] = arguments + event.Delta
				if !yield(ai.ToolCallDeltaEvent{PartID: partID, ArgsDelta: event.Delta}, nil) {
					return
				}
			case "response.function_call_arguments.done":
				partID := responsesToolPartID(event)
				received, started := functionCallArgs[partID]
				if !started || finalizedFunctionCalls[partID] {
					continue
				}
				finalArguments, err := responsesDoneArguments(event.Arguments)
				if err != nil {
					yield(nil, err)
					return
				}
				if finalArguments == "" {
					continue
				}
				finalizedFunctionCalls[partID] = true
				if finalArguments == received {
					continue
				}
				if strings.HasPrefix(finalArguments, received) {
					functionCallArgs[partID] = finalArguments
					if !yield(ai.ToolCallDeltaEvent{PartID: partID, ArgsDelta: strings.TrimPrefix(finalArguments, received)}, nil) {
						return
					}
				}
			case "response.mcp_call_arguments.delta":
				if !yield(ai.ToolCallDeltaEvent{PartID: responsesToolPartID(event), ArgsDelta: event.Delta}, nil) {
					return
				}
			case "response.mcp_call_arguments.done":
				if !yield(ai.ToolCallDeltaEvent{PartID: responsesToolPartID(event), ArgsDelta: `}`}, nil) {
					return
				}
			case "response.code_interpreter_call_code.delta":
				encoded, _ := json.Marshal(event.Delta)
				if !yield(ai.ToolCallDeltaEvent{
					PartID: responsesToolPartID(event), ArgsDelta: string(encoded[1 : len(encoded)-1]),
				}, nil) {
					return
				}
			case "response.code_interpreter_call_code.done":
				if !yield(ai.ToolCallDeltaEvent{PartID: responsesToolPartID(event), ArgsDelta: `"}`}, nil) {
					return
				}
			case "response.image_generation_call.partial_image":
				emittedParts = true
				file, err := responsesGeneratedImage(event.ItemID, event.PartialImageB64, event.OutputFormat)
				if err != nil {
					yield(nil, err)
					return
				}
				replace := imageFiles[event.ItemID]
				imageFiles[event.ItemID] = true
				if !yield(ai.FileEvent{
					PartID: "item:" + event.ItemID + ":file", Part: file, Replace: replace,
				}, nil) {
					return
				}
			case "response.output_item.done":
				if timing, ok := persistentTimingPart(event.Item.raw, m.providerName, responseTimestamp); ok {
					emittedParts = true
					partID := "item:" + event.Item.ID
					switch part := timing.(type) {
					case ai.ThinkingPart:
						if !yield(ai.ThinkingDeltaEvent{
							PartID: partID, ID: part.ID, ProviderName: part.ProviderName,
							ProviderDetails: part.ProviderDetails,
						}, nil) {
							return
						}
					case ai.NativeToolCallPart:
						if !yield(ai.ToolCallStartEvent{
							PartID: partID, ToolName: part.ToolName, ToolCallID: part.ToolCallID,
							ID: part.ID, ProviderName: part.ProviderName,
							ProviderDetails: part.ProviderDetails, Native: true,
						}, nil) || !yield(ai.ToolCallDeltaEvent{PartID: partID, ArgsDelta: string(part.Args)}, nil) {
							return
						}
					case ai.NativeToolReturnPart:
						if !yield(ai.NativeToolReturnEvent{PartID: partID, Part: part}, nil) {
							return
						}
					}
					continue
				}
				if event.Item.Type == "function_call" {
					partID := responsesToolPartID(event)
					finalArguments, err := responsesDoneArguments(event.Item.Arguments)
					if err != nil {
						yield(nil, err)
						return
					}
					received, started := functionCallArgs[partID]
					if !started {
						emittedParts = true
						var providerDetails map[string]any
						if event.Item.Namespace != "" {
							providerDetails = map[string]any{"namespace": event.Item.Namespace}
						}
						if !yield(ai.ToolCallStartEvent{
							PartID: partID, ToolName: event.Item.Name, ToolCallID: responsesCallID(event.Item.CallID),
							ID: event.Item.ID, ProviderName: m.providerName, ProviderDetails: providerDetails,
						}, nil) {
							return
						}
						functionCallArgs[partID] = finalArguments
						finalizedFunctionCalls[partID] = true
						if finalArguments != "" && !yield(ai.ToolCallDeltaEvent{PartID: partID, ArgsDelta: finalArguments}, nil) {
							return
						}
					} else if !finalizedFunctionCalls[partID] && finalArguments != "" {
						finalizedFunctionCalls[partID] = true
						if strings.HasPrefix(finalArguments, received) && finalArguments != received {
							functionCallArgs[partID] = finalArguments
							if !yield(ai.ToolCallDeltaEvent{
								PartID: partID, ArgsDelta: strings.TrimPrefix(finalArguments, received),
							}, nil) {
								return
							}
						}
					}
					continue
				}
				if event.Item.Type == "code_interpreter_call" {
					_, files, returned, err := responsesCodeExecutionParts(event.Item, responseTimestamp)
					if err != nil {
						yield(nil, err)
						return
					}
					returned.ProviderName = m.providerName
					for index, file := range files {
						file.ProviderName = m.providerName
						if !yield(ai.FileEvent{
							PartID: fmt.Sprintf("item:%s:file:%d", event.Item.ID, index), Part: file,
						}, nil) {
							return
						}
					}
					if !yield(ai.NativeToolReturnEvent{
						PartID: "return:" + event.Item.ID, Part: returned,
					}, nil) {
						return
					}
					continue
				}
				if event.Item.Type == "file_search_call" || event.Item.Type == "collections_search_call" {
					call, returned := responsesFileSearchParts(event.Item, responseTimestamp)
					returned.ProviderName = m.providerName
					if !yield(ai.ToolCallDeltaEvent{
						PartID: responsesToolPartID(event), ToolCallID: call.ToolCallID, ArgsDelta: string(call.Args),
					}, nil) || !yield(ai.NativeToolReturnEvent{
						PartID: "return:" + event.Item.ID, Part: returned,
					}, nil) {
						return
					}
					continue
				}
				if event.Item.Type == "x_search_call" || event.Item.Type == "attachment_search_call" {
					toolName := "x_search"
					toolKind := ai.ToolPartKindXSearch
					if event.Item.Type == "attachment_search_call" {
						toolName = "attachment_search"
						toolKind = ai.ToolPartKindFileSearch
					}
					call, returned := responsesSearchParts(event.Item, responseTimestamp, toolName, toolKind)
					returned.ProviderName = m.providerName
					if !yield(ai.ToolCallDeltaEvent{
						PartID: responsesToolPartID(event), ToolCallID: call.ToolCallID, ArgsDelta: string(call.Args),
					}, nil) || !yield(ai.NativeToolReturnEvent{
						PartID: "return:" + event.Item.ID, Part: returned,
					}, nil) {
						return
					}
					continue
				}
				if event.Item.Type == "mcp_approval_request" {
					yield(nil, fmt.Errorf("openai: MCP approval requests are not supported"))
					return
				}
				if event.Item.Type == "mcp_list_tools" || event.Item.Type == "mcp_call" {
					_, returned, err := responsesMCPParts(event.Item, responseTimestamp)
					if err != nil {
						yield(nil, err)
						return
					}
					returned.ProviderName = m.providerName
					if !yield(ai.NativeToolReturnEvent{
						PartID: "return:" + event.Item.ID, Part: returned,
					}, nil) {
						return
					}
					if event.Item.Type == "mcp_list_tools" {
						mcpListReturns[event.Item.ID] = struct{}{}
					}
					continue
				}
				if event.Item.Type == "image_generation_call" {
					_, file, returned, err := responsesImageGenerationParts(event.Item, responseTimestamp)
					if err != nil {
						yield(nil, err)
						return
					}
					if file != nil && !yield(ai.FileEvent{
						PartID: "item:" + event.Item.ID + ":file", Part: *file, Replace: imageFiles[event.Item.ID],
					}, nil) {
						return
					}
					if !yield(ai.NativeToolReturnEvent{
						PartID: "return:" + event.Item.ID, Part: returned,
					}, nil) {
						return
					}
					continue
				}
				switch {
				case event.Item.Type == "web_search_call":
					arguments := slices.Clone(event.Item.Action)
					if len(arguments) == 0 || string(arguments) == "null" {
						arguments = json.RawMessage(`{}`)
					}
					if !yield(ai.ToolCallDeltaEvent{
						PartID: responsesToolPartID(event), ToolCallID: event.Item.ID, ArgsDelta: string(arguments),
					}, nil) {
						return
					}
					emittedParts = true
					if !yield(ai.NativeToolReturnEvent{
						PartID: "return:" + event.Item.ID,
						Part: ai.NativeToolReturnPart{
							ToolName: "web_search", ToolCallID: event.Item.ID, ToolKind: ai.ToolPartKindWebSearch,
							Content: map[string]any{"status": event.Item.Status}, Timestamp: responseTimestamp,
							ProviderName: m.providerName,
						},
					}, nil) {
						return
					}
				case event.Item.Type == "tool_search_call" &&
					(event.Item.Execution == "client" || event.Item.Execution == "server"):
					arguments, err := normalizeResponsesToolSearchArguments(event.Item.Arguments, event.Item.Execution)
					if err != nil {
						yield(nil, err)
						return
					}
					if !yield(ai.ToolCallDeltaEvent{
						PartID: responsesToolPartID(event), ToolCallID: responsesEffectiveCallID(event.Item),
						ArgsDelta: string(arguments),
					}, nil) {
						return
					}
				case event.Item.Type == "tool_search_output" && event.Item.Execution == "server":
					emittedParts = true
					callID, pending := matchResponsesToolSearchCallID(
						responsesCallID(event.Item.CallID), pendingServerSearchCallIDs,
					)
					pendingServerSearchCallIDs = pending
					if callID == "" {
						callID = event.Item.ID
					}
					if !yield(ai.NativeToolReturnEvent{
						PartID: "item:" + event.Item.ID,
						Part:   responsesToolSearchReturn(event.Item, callID, responseTimestamp, m.providerName),
					}, nil) {
						return
					}
				}
			case "response.completed":
				mcpTimestamp := responseTimestamp
				if mcpTimestamp.IsZero() {
					_, _, mcpTimestamp, _ = event.Response.metadata()
				}
				for _, item := range event.Response.Output {
					if item.Type != "mcp_list_tools" {
						continue
					}
					if _, emitted := mcpListReturns[item.ID]; emitted {
						continue
					}
					_, returned, _ := responsesMCPParts(item, mcpTimestamp)
					returned.ProviderName = m.providerName
					if !yield(ai.NativeToolReturnEvent{PartID: "return:" + item.ID, Part: returned}, nil) {
						return
					}
				}
				var snapshotParts []ai.ResponsePart
				compacted := false
				if len(event.Response.Output) > 0 {
					response, err := modelResponseFromResponses(event.Response, includeRawAnnotations)
					if err != nil {
						yield(nil, err)
						return
					}
					setResponsesProvider(response, m.providerName, m.baseURL)
					snapshotParts = response.Parts
					if value, ok := response.ProviderDetails["refusal"].(string); ok {
						hasRefusal = true
						refusal = value
					}
					compacted = providerBool(response.ProviderDetails, "compaction")
					if !emittedParts && !yieldStaticResponsesParts(response, yield) {
						return
					}
				}
				modelName := event.Response.Model
				if modelName == "" {
					modelName = m.name
				}
				rawFinishReason, providerDetails, timestamp, state := event.Response.metadata()
				if hasRefusal {
					if providerDetails == nil {
						providerDetails = map[string]any{}
					}
					delete(providerDetails, "finish_reason")
					providerDetails["refusal"] = refusal
					rawFinishReason = "content_filter"
					snapshotParts = nil
				}
				if lastSequence != nil || compacted {
					if providerDetails == nil {
						providerDetails = map[string]any{}
					}
					if lastSequence != nil {
						providerDetails["sequence_number"] = *lastSequence
					}
					if compacted {
						providerDetails["compaction"] = true
					}
				}
				yield(ai.FinishEvent{
					Parts: snapshotParts, Usage: event.Response.usage(), ModelName: modelName, Timestamp: timestamp,
					ProviderName: m.providerName, ProviderURL: m.baseURL, ProviderDetails: providerDetails,
					ProviderResponseID: event.Response.ID,
					FinishReason:       openAIResponsesFinishReason(rawFinishReason), State: state,
				}, nil)
				return
			case "response.failed", "response.incomplete":
				if event.Type == "response.failed" {
					body := "Responses API reported a failed response"
					if event.Response.Error != nil {
						body = event.Response.Error.Message
						if event.Response.Error.Code != "" {
							body = event.Response.Error.Code + ": " + body
						}
					}
					yield(nil, &APIError{Body: body, ProviderName: m.providerName})
					return
				}
				var snapshotParts []ai.ResponsePart
				if len(event.Response.Output) > 0 {
					response, err := modelResponseFromResponses(event.Response, includeRawAnnotations)
					if err != nil {
						yield(nil, err)
						return
					}
					setResponsesProvider(response, m.providerName, m.baseURL)
					snapshotParts = response.Parts
					if value, ok := response.ProviderDetails["refusal"].(string); ok {
						hasRefusal = true
						refusal = value
					}
					if !emittedParts && !yieldStaticResponsesParts(response, yield) {
						return
					}
				}
				modelName := event.Response.Model
				if modelName == "" {
					modelName = m.name
				}
				rawFinishReason, providerDetails, timestamp, state := event.Response.metadata()
				if hasRefusal {
					if providerDetails == nil {
						providerDetails = map[string]any{}
					}
					delete(providerDetails, "finish_reason")
					providerDetails["refusal"] = refusal
					rawFinishReason = "content_filter"
					snapshotParts = nil
				}
				yield(ai.FinishEvent{
					Parts: snapshotParts, Usage: event.Response.usage(), ModelName: modelName, Timestamp: timestamp,
					ProviderName: m.providerName, ProviderURL: m.baseURL, ProviderDetails: providerDetails,
					ProviderResponseID: event.Response.ID,
					FinishReason:       openAIResponsesFinishReason(rawFinishReason), State: state,
				}, nil)
				return
			case "error":
				body := event.Error.Message
				if event.Error.Code != "" {
					body = event.Error.Code + ": " + body
				}
				yield(nil, &APIError{Body: body, ProviderName: m.providerName})
				return
			case "response.created", "response.in_progress", "response.queued",
				"response.content_part.added", "response.content_part.done",
				"response.code_interpreter_call.in_progress", "response.code_interpreter_call.interpreting",
				"response.code_interpreter_call.completed",
				"response.image_generation_call.generating", "response.image_generation_call.in_progress",
				"response.image_generation_call.completed",
				"response.file_search_call.in_progress", "response.file_search_call.searching",
				"response.file_search_call.completed",
				"response.web_search_call.in_progress", "response.web_search_call.searching",
				"response.web_search_call.completed",
				"response.mcp_list_tools.in_progress", "response.mcp_list_tools.completed",
				"response.mcp_list_tools.failed", "response.mcp_call.in_progress",
				"response.mcp_call.completed", "response.mcp_call.failed",
				"response.reasoning_summary_part.done", "response.reasoning_summary_text.done",
				"response.reasoning_text.done":
			default:
				yield(nil, fmt.Errorf("openai: unknown Responses stream event type %q", event.Type))
				return
			}
		}
		if err := scanner.Err(); err != nil {
			yield(nil, ai.NewModelTransportError(ctx, m, "read Responses stream", err))
			return
		}
		if latest != nil {
			var snapshotParts []ai.ResponsePart
			if len(latest.Response.Output) > 0 {
				response, err := modelResponseFromResponses(latest.Response, includeRawAnnotations)
				if err != nil {
					yield(nil, err)
					return
				}
				setResponsesProvider(response, m.providerName, m.baseURL)
				snapshotParts = response.Parts
				if !emittedParts && !yieldStaticResponsesParts(response, yield) {
					return
				}
			}
			rawFinishReason, providerDetails, timestamp, state := latest.Response.metadata()
			if state == ai.ModelResponseStateSuspended {
				if lastSequence != nil {
					providerDetails["sequence_number"] = *lastSequence
				}
				modelName := latest.Response.Model
				if modelName == "" {
					modelName = m.name
				}
				yield(ai.FinishEvent{
					Parts: snapshotParts, Usage: latest.Response.usage(), ModelName: modelName, Timestamp: timestamp,
					ProviderName: m.providerName, ProviderURL: m.baseURL, ProviderDetails: providerDetails,
					ProviderResponseID: latest.Response.ID,
					FinishReason:       openAIResponsesFinishReason(rawFinishReason), State: state,
				}, nil)
				return
			}
		}
		yield(nil, fmt.Errorf("openai: Responses stream ended without response.completed"))
	}
}

func staticResponsesEventStream(response *ai.ModelResponse) iter.Seq2[ai.ModelStreamEvent, error] {
	return func(yield func(ai.ModelStreamEvent, error) bool) {
		if !yieldStaticResponsesParts(response, yield) {
			return
		}
		yield(ai.FinishEvent{
			Usage: response.Usage, ModelName: response.ModelName, Timestamp: response.Timestamp,
			ProviderName: response.ProviderName, ProviderURL: response.ProviderURL,
			ProviderDetails: response.ProviderDetails, ProviderResponseID: response.ProviderResponseID,
			FinishReason: response.FinishReason, State: response.State,
		}, nil)
	}
}

func yieldStaticResponsesParts(
	response *ai.ModelResponse, yield func(ai.ModelStreamEvent, error) bool,
) bool {
	for index, part := range response.Parts {
		partID := "static:" + strconv.Itoa(index)
		switch part := part.(type) {
		case ai.TextPart:
			if !yield(ai.TextDeltaEvent{
				PartID: partID, Delta: part.Content, ID: part.ID,
				ProviderName: part.ProviderName, ProviderDetails: part.ProviderDetails,
			}, nil) {
				return false
			}
		case ai.FilePart:
			if !yield(ai.FileEvent{PartID: partID, Part: part}, nil) {
				return false
			}
		case ai.CompactionPart:
			if !yield(ai.CompactionEvent{
				PartID: partID, Content: part.Content, ID: part.ID,
				ProviderName: part.ProviderName, ProviderDetails: part.ProviderDetails,
			}, nil) {
				return false
			}
		case ai.ThinkingPart:
			if !yield(ai.ThinkingDeltaEvent{
				PartID: partID, Delta: part.Content, ID: part.ID, SignatureDelta: part.Signature,
				ProviderName: part.ProviderName, ProviderDetails: part.ProviderDetails,
			}, nil) {
				return false
			}
		case ai.ToolCallPart:
			if !yield(ai.ToolCallStartEvent{
				PartID: partID, ToolName: part.ToolName, ToolCallID: part.ToolCallID,
				ToolKind: part.ToolKind, ID: part.ID,
				ProviderName: part.ProviderName, ProviderDetails: part.ProviderDetails,
			}, nil) {
				return false
			}
			if !yield(ai.ToolCallDeltaEvent{PartID: partID, ArgsDelta: string(part.Args)}, nil) {
				return false
			}
		case ai.NativeToolCallPart:
			if !yield(ai.ToolCallStartEvent{
				PartID: partID, ToolName: part.ToolName, ToolCallID: part.ToolCallID,
				ToolKind: part.ToolKind, ID: part.ID, ProviderName: part.ProviderName,
				ProviderDetails: part.ProviderDetails, Native: true,
			}, nil) {
				return false
			}
			if !yield(ai.ToolCallDeltaEvent{PartID: partID, ArgsDelta: string(part.Args)}, nil) {
				return false
			}
		case ai.NativeToolReturnPart:
			if !yield(ai.NativeToolReturnEvent{PartID: partID, Part: part}, nil) {
				return false
			}
		}
	}
	return true
}

func responsesMCPCallArgumentPrefix(item responsesOutputItem) string {
	name, _ := json.Marshal(item.Name)
	return `{"action":"call_tool","tool_name":` + string(name) + `,"tool_args":`
}

func responsesCodeArgumentPrefix(item responsesOutputItem) string {
	container, _ := json.Marshal(item.ContainerID)
	code, _ := json.Marshal(item.Code)
	return `{"container_id":` + string(container) + `,"code":` + string(code[:len(code)-1])
}

func responsesDoneArguments(raw json.RawMessage) (string, error) {
	if len(raw) == 0 || string(raw) == "null" || string(raw) == `""` {
		return "", nil
	}
	arguments, err := normalizeResponsesArguments(raw)
	if err != nil {
		return "", err
	}
	return string(arguments), nil
}

func responsesToolPartID(event responsesStreamEvent) string {
	if event.ItemID != "" {
		return "item:" + event.ItemID
	}
	if event.Item.ID != "" {
		return "item:" + event.Item.ID
	}
	return fmt.Sprintf("output:%d:tool", event.OutputIndex)
}

func responsesThinkingPartID(event responsesStreamEvent) string {
	if event.ItemID != "" {
		return fmt.Sprintf("item:%s:thinking:%d", event.ItemID, event.SummaryIndex)
	}
	return fmt.Sprintf("output:%d:thinking:%d", event.OutputIndex, event.SummaryIndex)
}

var _ ai.StreamingModel = (*ResponsesModel)(nil)
