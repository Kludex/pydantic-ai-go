package google

import (
	"strings"

	ai "github.com/Kludex/pydantic-ai-go/ai"
)

func (response generateResponse) usage(modelName string) ai.Usage {
	usage, grounded := response.groundingUsage(modelName)
	if !grounded && !searchBilledPerPrompt(response.modelName(modelName)) {
		queries := map[string]bool{}
		response.addToolCallSearchQueries(queries)
		setWebSearchUsage(&usage, queries, false, false)
	}
	return usage
}

func (response generateResponse) modelName(fallback string) string {
	if response.ModelVersion != "" {
		return response.ModelVersion
	}
	return fallback
}

func (response generateResponse) groundingUsage(modelName string) (ai.Usage, bool) {
	usage := response.UsageMetadata.usage()
	queries := make(map[string]bool)
	returnedSource := false
	grounded := false
	for _, candidate := range response.Candidates {
		grounded = grounded || candidate.GroundingMetadata != nil
		values, _ := candidate.GroundingMetadata["webSearchQueries"].([]any)
		addSearchQueries(queries, values)
		for _, source := range googleWebSearchSources(candidate.GroundingMetadata) {
			if uri, _ := source["uri"].(string); uri != "" {
				returnedSource = true
			}
		}
	}
	setWebSearchUsage(&usage, queries, returnedSource, searchBilledPerPrompt(response.modelName(modelName)))
	return usage, grounded
}

// A Gemini 3 response that searches and then calls a function carries web_search tool calls but no grounding.
func (response generateResponse) addToolCallSearchQueries(queries map[string]bool) {
	for _, candidate := range response.Candidates {
		for _, part := range candidate.Content.Parts {
			if part.ToolCall != nil && part.ToolCall.ToolType == "GOOGLE_SEARCH_WEB" {
				values, _ := part.ToolCall.Args["queries"].([]any)
				addSearchQueries(queries, values)
			}
		}
	}
}

func addSearchQueries(queries map[string]bool, values []any) {
	for _, value := range values {
		if query, ok := value.(string); ok && strings.TrimSpace(query) != "" {
			queries[query] = true
		}
	}
}

func searchBilledPerPrompt(modelName string) bool {
	return strings.HasPrefix(modelName, "gemini-1") || strings.HasPrefix(modelName, "gemini-2")
}

func setWebSearchUsage(usage *ai.Usage, queries map[string]bool, returnedSource, billedPerPrompt bool) {
	if len(queries) == 0 {
		return
	}
	if usage.Details == nil {
		usage.Details = map[string]int{}
	}
	usage.Details["web_search_requests"] = len(queries)
	searches := len(queries)
	if billedPerPrompt {
		searches = 0
		if returnedSource {
			searches = 1
		}
	}
	usage.Details["web_searches"] = searches
}

func googleWebSearchSources(metadata map[string]any) []map[string]any {
	var sources []map[string]any
	chunks, _ := metadata["groundingChunks"].([]any)
	for _, value := range chunks {
		chunk, _ := value.(map[string]any)
		if web, ok := chunk["web"].(map[string]any); ok {
			sources = append(sources, cloneGoogleMap(web))
		}
	}
	return sources
}
