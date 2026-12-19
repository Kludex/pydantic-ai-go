package ai

import "slices"

func stripReservedMetadata(metadata map[string]any) (map[string]any, bool) {
	if _, ok := metadata["__pydantic_ai__"]; !ok {
		return cloneSchemaMap(metadata), false
	}
	cloned := cloneSchemaMap(metadata)
	delete(cloned, "__pydantic_ai__")
	if len(cloned) == 0 {
		return nil, true
	}
	return cloned, true
}

func (state *messageSanitizer) request(message ModelRequest) (ModelRequest, bool, error) {
	parts := make([]RequestPart, 0, len(message.Parts))
	strippedReserved := false
	for _, requestPart := range message.Parts {
		switch part := requestPart.(type) {
		case SpeechPart:
			parts = append(parts, cloneSpeechPart(part))
		case SystemPromptPart:
			if !state.allowSystemPrompts {
				state.strippedSystems++
				continue
			}
			part.Metadata = cloneSchemaMap(part.Metadata)
			parts = append(parts, part)
		case UserPromptPart:
			contents, err := state.userContents(part.Contents)
			if err != nil {
				return ModelRequest{}, false, err
			}
			part.Contents = contents
			parts = append(parts, part)
		case ToolReturnPart:
			var removed bool
			part.Metadata, removed = stripReservedMetadata(part.Metadata)
			strippedReserved = strippedReserved || removed
			content, keep, err := state.toolReturnContent(part.Content)
			if err != nil {
				return ModelRequest{}, false, err
			}
			if keep {
				part.Content = content
			} else {
				part.Content = nil
			}
			parts = append(parts, part)
		case ToolAvailabilityDeltaPart:
			part.ToolsAdded = slices.Clone(part.ToolsAdded)
			parts = append(parts, part)
		case RetryPromptPart:
			part.Errors = cloneDeferredValidationErrors(part.Errors)
			parts = append(parts, part)
		default:
			parts = append(parts, requestPart)
		}
	}
	if len(parts) == 0 {
		return ModelRequest{}, false, nil
	}
	message.Parts = parts
	var removed bool
	message.Metadata, removed = stripReservedMetadata(message.Metadata)
	if strippedReserved || removed {
		state.strippedReservedMetadata++
	}
	return message, true, nil
}

func (state *messageSanitizer) response(message ModelResponse) (ModelResponse, bool, error) {
	cloned := cloneModelResponse(&message)
	if metadata, removed := stripReservedMetadata(cloned.Metadata); removed {
		cloned.Metadata = metadata
		state.strippedReservedMetadata++
	}
	if cloned.WorkspaceRef != nil && !state.allowWorkspaceRefs {
		cloned.WorkspaceRef = nil
		state.strippedWorkspaceRefs++
	}
	if state.stripProviderPartState {
		cloned.Parts = withoutProviderPartState(cloned.Parts)
	}
	parts := make([]ResponsePart, 0, len(cloned.Parts))
	for _, responsePart := range cloned.Parts {
		switch part := responsePart.(type) {
		case CompactionPart:
			if state.stripCompactionParts {
				state.strippedCompactions++
				continue
			}
			delete(part.ProviderDetails, StandingPromptPlantedKey)
			parts = append(parts, part)
		case NativeToolReturnPart:
			content, keep, err := state.toolReturnContent(part.Content)
			if err != nil {
				return ModelResponse{}, false, err
			}
			if keep {
				part.Content = content
			} else {
				part.Content = nil
			}
			parts = append(parts, part)
		default:
			parts = append(parts, responsePart)
		}
	}
	if len(parts) == 0 {
		return ModelResponse{}, false, nil
	}
	cloned.Parts = parts
	return *cloned, true, nil
}

func (state *messageSanitizer) stripTrailingToolCalls(messages *[]ModelMessage) {
	for len(*messages) > 0 {
		response, ok := (*messages)[len(*messages)-1].(ModelResponse)
		if !ok {
			return
		}
		parts := make([]ResponsePart, 0, len(response.Parts))
		for _, responsePart := range response.Parts {
			call, local := responsePart.(ToolCallPart)
			if !local {
				parts = append(parts, responsePart)
				continue
			}
			if _, resolved := state.resolvedToolCallIDs[call.ToolCallID]; resolved {
				parts = append(parts, call)
				continue
			}
			state.strippedToolCalls = append(state.strippedToolCalls, MessageSanitizationToolCall{
				Name: call.ToolName, ID: call.ToolCallID,
			})
		}
		if len(parts) == len(response.Parts) {
			return
		}
		if len(parts) > 0 {
			response.Parts = parts
			(*messages)[len(*messages)-1] = response
			return
		}
		*messages = (*messages)[:len(*messages)-1]
	}
}
