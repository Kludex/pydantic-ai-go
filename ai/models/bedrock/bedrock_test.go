package bedrock_test

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	awsmiddleware "github.com/aws/aws-sdk-go-v2/aws/middleware"
	awsconfig "github.com/aws/aws-sdk-go-v2/config"
	"github.com/aws/aws-sdk-go-v2/credentials"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/document"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
	"github.com/aws/smithy-go/middleware"
	smithyhttp "github.com/aws/smithy-go/transport/http"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/bedrock"
)

type converseOnlyClient struct{}

func (converseOnlyClient) Converse(
	context.Context, *bedrockruntime.ConverseInput, ...func(*bedrockruntime.Options),
) (*bedrockruntime.ConverseOutput, error) {
	return completeOutput(types.StopReasonEndTurn), nil
}

type valueClient struct{}

func (valueClient) Converse(
	context.Context, *bedrockruntime.ConverseInput, ...func(*bedrockruntime.Options),
) (*bedrockruntime.ConverseOutput, error) {
	return completeOutput(types.StopReasonEndTurn), nil
}

func (valueClient) CountTokens(
	context.Context, *bedrockruntime.CountTokensInput, ...func(*bedrockruntime.Options),
) (*bedrockruntime.CountTokensOutput, error) {
	return &bedrockruntime.CountTokensOutput{InputTokens: aws.Int32(1)}, nil
}

type fakeClient struct {
	converse func(*bedrockruntime.ConverseInput, ...func(*bedrockruntime.Options)) (*bedrockruntime.ConverseOutput, error)
	count    func(*bedrockruntime.CountTokensInput, ...func(*bedrockruntime.Options)) (*bedrockruntime.CountTokensOutput, error)
}

func (client *fakeClient) Converse(
	_ context.Context, input *bedrockruntime.ConverseInput, options ...func(*bedrockruntime.Options),
) (*bedrockruntime.ConverseOutput, error) {
	return client.converse(input, options...)
}

func (client *fakeClient) CountTokens(
	_ context.Context, input *bedrockruntime.CountTokensInput, options ...func(*bedrockruntime.Options),
) (*bedrockruntime.CountTokensOutput, error) {
	return client.count(input, options...)
}

func TestAnthropicSamplingSettingsAreDropped(t *testing.T) {
	temperature, topP := 0.5, 0.7
	client := &fakeClient{converse: func(
		input *bedrockruntime.ConverseInput, _ ...func(*bedrockruntime.Options),
	) (*bedrockruntime.ConverseOutput, error) {
		if input.InferenceConfig != nil && (input.InferenceConfig.Temperature != nil || input.InferenceConfig.TopP != nil) {
			t.Fatalf("unsupported sampling settings were sent: %#v", input.InferenceConfig)
		}
		return completeOutput(types.StopReasonEndTurn), nil
	}}
	model := bedrock.NewModel("us.anthropic.claude-sonnet-5", bedrock.WithClient(client))
	_, err := model.Request(t.Context(), nil, ai.ModelRequestParams{Settings: ai.ModelSettings{
		Temperature: &temperature, TopP: &topP,
	}})
	if err != nil {
		t.Fatal(err)
	}
}

func TestModelRequestAndCountTokens(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
		response.Header().Set("Content-Type", request.URL.Query().Get("type"))
		_, _ = response.Write([]byte("downloaded"))
	}))
	defer server.Close()

	inputData := []byte("inline")
	strict := true
	client := &fakeClient{}
	client.converse = func(
		input *bedrockruntime.ConverseInput, options ...func(*bedrockruntime.Options),
	) (*bedrockruntime.ConverseOutput, error) {
		if *input.ModelId != "us.anthropic.claude-sonnet-4-v1:0" {
			t.Fatalf("unexpected model ID: %q", *input.ModelId)
		}
		if len(input.System) != 2 || len(input.Messages) != 3 {
			t.Fatalf("unexpected conversation shape: system=%d messages=%d", len(input.System), len(input.Messages))
		}
		if input.ToolConfig == nil || len(input.ToolConfig.Tools) != 2 {
			t.Fatalf("unexpected tool config: %#v", input.ToolConfig)
		}
		if _, ok := input.ToolConfig.ToolChoice.(*types.ToolChoiceMemberTool); !ok {
			t.Fatalf("output tool was not forced: %T", input.ToolConfig.ToolChoice)
		}
		if input.InferenceConfig == nil || *input.InferenceConfig.MaxTokens != 123 ||
			*input.InferenceConfig.Temperature != 0.25 || *input.InferenceConfig.TopP != 0.75 {
			t.Fatalf("unexpected inference config: %#v", input.InferenceConfig)
		}
		if input.ServiceTier == nil || input.ServiceTier.Type != types.ServiceTierTypePriority {
			t.Fatalf("unexpected service tier: %#v", input.ServiceTier)
		}
		if input.AdditionalModelRequestFields == nil {
			t.Fatal("additional request fields were omitted")
		}
		if len(options) != 1 {
			t.Fatalf("unexpected option count: %d", len(options))
		}
		settings := bedrockruntime.Options{}
		options[0](&settings)
		if len(settings.APIOptions) != 1 {
			t.Fatalf("extra headers were not configured: %#v", settings.APIOptions)
		}
		return completeOutput(types.StopReasonToolUse), nil
	}
	client.count = func(
		input *bedrockruntime.CountTokensInput, _ ...func(*bedrockruntime.Options),
	) (*bedrockruntime.CountTokensOutput, error) {
		counted, ok := input.Input.(*types.CountTokensInputMemberConverse)
		if !ok || len(counted.Value.Messages) != 3 || counted.Value.ToolConfig == nil ||
			counted.Value.AdditionalModelRequestFields == nil {
			t.Fatalf("unexpected count input: %#v", input)
		}
		return &bedrockruntime.CountTokensOutput{InputTokens: aws.Int32(321)}, nil
	}
	defaults := ai.ModelSettings{MaxTokens: 77, ExtraHeaders: map[string]string{"default": "detached"}}
	model := bedrock.NewModel(
		"us.anthropic.claude-sonnet-4-v1:0", bedrock.WithClient(client),
		bedrock.WithProviderURL("https://bedrock.example/"), bedrock.WithDefaultSettings(defaults),
	)
	defaults.ExtraHeaders["default"] = "mutated"
	if model.Name() != "us.anthropic.claude-sonnet-4-v1:0" || model.ProviderName() != "bedrock" ||
		model.ProviderURL() != "https://bedrock.example" || model.DefaultModelSettings().ExtraHeaders["default"] != "detached" {
		t.Fatalf("unexpected model identity or defaults")
	}

	messages := []ai.ModelMessage{
		ai.ModelRequest{Parts: []ai.RequestPart{
			ai.SystemPromptPart{Content: "history system"},
			ai.UserPromptPart{Contents: []ai.UserContent{
				ai.TextContent{Text: "hello"},
				ai.BinaryContent{Data: inputData, MediaType: "image/png"},
				ai.BinaryContent{Data: []byte("audio"), MediaType: "audio/mpeg"},
				ai.BinaryContent{Data: []byte("video"), MediaType: "video/mp4"},
				ai.BinaryContent{Data: []byte("document"), MediaType: "application/pdf"},
				ai.ImageURL{URL: server.URL + "?type=image%2Fjpeg", ForceDownload: ai.FileDownloadAllowLocal},
				ai.AudioURL{URL: server.URL + "?type=audio%2Fwav", ForceDownload: ai.FileDownloadAllowLocal},
				ai.VideoURL{URL: server.URL + "?type=video%2Fwebm", ForceDownload: ai.FileDownloadAllowLocal},
				ai.DocumentURL{URL: server.URL + "?type=text%2Fplain", ForceDownload: ai.FileDownloadAllowLocal},
				ai.UploadedFile{FileID: "s3://bucket/image.webp", ProviderName: "bedrock"},
				ai.UploadedFile{FileID: "s3://bucket/audio", ProviderName: "bedrock", MediaType: "audio/flac"},
				ai.UploadedFile{FileID: "s3://bucket/video", ProviderName: "bedrock", MediaType: "video/quicktime"},
				ai.UploadedFile{FileID: "s3://bucket/document", ProviderName: "bedrock", MediaType: "text/markdown"},
				ai.CachePoint{TTL: ai.CachePointTTL1Hour},
			}},
			ai.ToolReturnPart{ToolCallID: "call-text", Content: "sunny"},
			ai.ToolReturnPart{ToolCallID: "call-json", Content: map[string]any{"temperature": 20}},
			ai.RetryPromptPart{Content: "try a city"},
			ai.RetryPromptPart{Content: "bad args", ToolCallID: "call-bad"},
			ai.SpeechPart{Speaker: ai.SpeechSpeakerUser, Transcript: aws.String("spoken")},
			ai.SpeechPart{Speaker: ai.SpeechSpeakerUser, Audio: &ai.BinaryContent{Data: []byte("speech"), MediaType: "audio/wav"}},
		}},
		ai.ModelResponse{ProviderName: "bedrock", Parts: []ai.ResponsePart{
			ai.TextPart{Content: "working"},
			ai.ToolCallPart{ToolName: "weather", ToolCallID: "call-1", Args: json.RawMessage(`{"city":"London"}`)},
			ai.ThinkingPart{Content: "reason", Signature: "signature", ProviderName: "bedrock"},
			ai.ThinkingPart{Content: "foreign", ProviderName: "other"},
		}},
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "continue"}}},
	}
	params := ai.ModelRequestParams{
		Instructions: "system", Tools: []ai.ToolDefinition{{
			Name: "weather", Description: "Weather", Schema: map[string]any{"type": "object"}, Strict: &strict,
		}},
		OutputTool: &ai.ToolDefinition{Name: "final", Schema: map[string]any{"type": "object"}},
		Settings: ai.ModelSettings{
			MaxTokens: 123, Temperature: float64Pointer(0.25), TopP: float64Pointer(0.75),
			StopSequences: []string{"STOP"}, ServiceTier: ai.ServiceTierPriority,
			ExtraHeaders: map[string]string{"x-test": "yes"}, ExtraBody: map[string]any{"top_k": 40},
		},
	}
	response, err := model.Request(context.Background(), messages, params)
	if err != nil {
		t.Fatal(err)
	}
	inputData[0] = 'X'
	if response.FinishReason != ai.FinishReasonToolCall || response.Usage.InputTokens != 12 ||
		response.Usage.OutputTokens != 7 || response.Usage.CacheReadTokens != 3 || response.Usage.CacheWriteTokens != 4 ||
		len(response.Parts) != 4 || response.ProviderDetails["latency_ms"] != int64(45) ||
		response.ProviderDetails["service_tier"] != "priority" || response.ProviderResponseID != "request-id" ||
		response.ProviderDetails["performance_latency"] != "optimized" ||
		response.ProviderDetails["additional_model_response_fields"].(map[string]any)["stop_sequence"] != "END" ||
		response.ProviderDetails["trace"].(map[string]any)["promptRouter"].(map[string]any)["invokedModelId"] != "routed-model" {
		t.Fatalf("unexpected response: %#v", response)
	}
	call := response.Parts[1].(ai.ToolCallPart)
	if call.ToolName != "weather" || call.ToolCallID != "call-2" || string(call.Args) != `{"city":"Paris"}` {
		t.Fatalf("unexpected tool call: %#v", call)
	}
	if _, ok := response.Parts[3].(ai.ThinkingPart).ProviderDetails["redacted_content"].([]byte); !ok {
		t.Fatalf("redacted reasoning was not retained: %#v", response.Parts[3])
	}

	usage, err := model.CountTokens(context.Background(), messages, params)
	if err != nil || usage.InputTokens != 321 {
		t.Fatalf("unexpected token count: usage=%#v err=%v", usage, err)
	}
}

func nativeResultOutput(content []types.ToolResultContentBlock, resultType string) *bedrockruntime.ConverseOutput {
	return &bedrockruntime.ConverseOutput{Output: &types.ConverseOutputMemberMessage{Value: types.Message{
		Content: []types.ContentBlock{&types.ContentBlockMemberToolResult{Value: types.ToolResultBlock{
			Type: aws.String(resultType), Content: content,
		}}},
	}}}
}

func completeOutput(reason types.StopReason) *bedrockruntime.ConverseOutput {
	metadata := middleware.Metadata{}
	awsmiddleware.SetRequestIDMetadata(&metadata, "request-id")
	return &bedrockruntime.ConverseOutput{
		Output: &types.ConverseOutputMemberMessage{Value: types.Message{
			Role: types.ConversationRoleAssistant,
			Content: []types.ContentBlock{
				&types.ContentBlockMemberText{Value: "done"},
				&types.ContentBlockMemberToolUse{Value: types.ToolUseBlock{
					Name: aws.String("weather"), ToolUseId: aws.String("call-2"),
					Input: document.NewLazyDocument(map[string]any{"city": "Paris"}),
				}},
				&types.ContentBlockMemberReasoningContent{Value: &types.ReasoningContentBlockMemberReasoningText{Value: types.ReasoningTextBlock{Text: aws.String("thought"), Signature: aws.String("signed")}}},
				&types.ContentBlockMemberReasoningContent{Value: &types.ReasoningContentBlockMemberRedactedContent{
					Value: []byte("encrypted"),
				}},
			},
		}},
		StopReason: reason,
		Usage: &types.TokenUsage{
			InputTokens: aws.Int32(12), OutputTokens: aws.Int32(7),
			CacheReadInputTokens: aws.Int32(3), CacheWriteInputTokens: aws.Int32(4),
		},
		Metrics:                       &types.ConverseMetrics{LatencyMs: aws.Int64(45)},
		ServiceTier:                   &types.ServiceTier{Type: types.ServiceTierTypePriority},
		PerformanceConfig:             &types.PerformanceConfiguration{Latency: types.PerformanceConfigLatencyOptimized},
		AdditionalModelResponseFields: document.NewLazyDocument(map[string]any{"stop_sequence": "END"}),
		Trace: &types.ConverseTrace{
			PromptRouter: &types.PromptRouterTrace{InvokedModelId: aws.String("routed-model")},
			Guardrail: &types.GuardrailTraceAssessment{
				InputAssessment: map[string]types.GuardrailAssessment{"": {}},
				OutputAssessments: map[string][]types.GuardrailAssessment{"guard": {{
					AutomatedReasoningPolicy: &types.GuardrailAutomatedReasoningPolicyAssessment{
						Findings: []types.GuardrailAutomatedReasoningFinding{
							&types.GuardrailAutomatedReasoningFindingMemberTooComplex{},
						},
					},
				}}},
			},
		},
		ResultMetadata: metadata,
	}
}

func TestModelErrorsAndResponseShapes(t *testing.T) {
	tests := []struct {
		name   string
		output *bedrockruntime.ConverseOutput
		err    error
		match  string
	}{
		{name: "nil response", match: "response is nil"},
		{name: "missing output", output: &bedrockruntime.ConverseOutput{}, match: "omitted output message"},
		{name: "unencodable additional response fields", output: &bedrockruntime.ConverseOutput{
			Output:                        &types.ConverseOutputMemberMessage{},
			AdditionalModelResponseFields: document.NewLazyDocument(map[string]any{"": 1}),
		}, match: "encode additional response fields"},
		{name: "unsupported output", output: &bedrockruntime.ConverseOutput{Output: &types.ConverseOutputMemberMessage{Value: types.Message{
			Content: []types.ContentBlock{&types.ContentBlockMemberImage{}},
		}}}, match: "unsupported response content"},
		{name: "nil text", output: &bedrockruntime.ConverseOutput{Output: &types.ConverseOutputMemberMessage{Value: types.Message{
			Content: []types.ContentBlock{(*types.ContentBlockMemberText)(nil)},
		}}}, match: "nil text block"},
		{name: "nil tool use", output: &bedrockruntime.ConverseOutput{Output: &types.ConverseOutputMemberMessage{Value: types.Message{
			Content: []types.ContentBlock{(*types.ContentBlockMemberToolUse)(nil)},
		}}}, match: "nil tool-use block"},
		{name: "nil reasoning", output: &bedrockruntime.ConverseOutput{Output: &types.ConverseOutputMemberMessage{Value: types.Message{
			Content: []types.ContentBlock{&types.ContentBlockMemberReasoningContent{}},
		}}}, match: "nil reasoning block"},
		{name: "nil reasoning text", output: &bedrockruntime.ConverseOutput{Output: &types.ConverseOutputMemberMessage{Value: types.Message{
			Content: []types.ContentBlock{&types.ContentBlockMemberReasoningContent{Value: (*types.ReasoningContentBlockMemberReasoningText)(nil)}},
		}}}, match: "nil reasoning-text block"},
		{name: "nil redacted reasoning", output: &bedrockruntime.ConverseOutput{Output: &types.ConverseOutputMemberMessage{Value: types.Message{
			Content: []types.ContentBlock{&types.ContentBlockMemberReasoningContent{Value: (*types.ReasoningContentBlockMemberRedactedContent)(nil)}},
		}}}, match: "nil redacted-reasoning block"},
		{name: "missing tool input", output: &bedrockruntime.ConverseOutput{Output: &types.ConverseOutputMemberMessage{Value: types.Message{
			Content: []types.ContentBlock{&types.ContentBlockMemberToolUse{}},
		}}}, match: "tool use omitted input"},
		{name: "unknown native result", output: nativeResultOutput(nil, "other"), match: "unsupported native tool result"},
		{name: "nil native result", output: &bedrockruntime.ConverseOutput{Output: &types.ConverseOutputMemberMessage{Value: types.Message{
			Content: []types.ContentBlock{(*types.ContentBlockMemberToolResult)(nil)},
		}}}, match: "unsupported native tool result"},
		{name: "nil native result text", output: nativeResultOutput([]types.ToolResultContentBlock{
			(*types.ToolResultContentBlockMemberText)(nil),
		}, "nova_code_interpreter_result"), match: "nil text"},
		{name: "nil native result JSON", output: nativeResultOutput([]types.ToolResultContentBlock{
			(*types.ToolResultContentBlockMemberJson)(nil),
		}, "nova_code_interpreter_result"), match: "nil JSON"},
		{name: "empty native result JSON", output: nativeResultOutput([]types.ToolResultContentBlock{
			&types.ToolResultContentBlockMemberJson{},
		}, "nova_code_interpreter_result"), match: "nil JSON"},
		{name: "unencodable native result", output: nativeResultOutput([]types.ToolResultContentBlock{
			&types.ToolResultContentBlockMemberJson{Value: document.NewLazyDocument(map[string]any{"": 1})},
		}, "nova_code_interpreter_result"), match: "encode native tool result"},
		{name: "invalid native result JSON", output: nativeResultOutput([]types.ToolResultContentBlock{
			&types.ToolResultContentBlockMemberJson{Value: document.NewLazyDocument(make(chan int))},
		}, "nova_code_interpreter_result"), match: "decode native tool result"},
		{name: "unsupported native result content", output: nativeResultOutput([]types.ToolResultContentBlock{
			&types.ToolResultContentBlockMemberImage{},
		}, "nova_code_interpreter_result"), match: "unsupported native tool result content"},
		{name: "invalid tool input document", output: &bedrockruntime.ConverseOutput{Output: &types.ConverseOutputMemberMessage{Value: types.Message{
			Content: []types.ContentBlock{&types.ContentBlockMemberToolUse{Value: types.ToolUseBlock{
				Input: document.NewLazyDocument(make(chan int)),
			}}},
		}}}, match: "not valid JSON"},
		{name: "unencodable tool input document", output: &bedrockruntime.ConverseOutput{Output: &types.ConverseOutputMemberMessage{Value: types.Message{
			Content: []types.ContentBlock{&types.ContentBlockMemberToolUse{Value: types.ToolUseBlock{
				Input: document.NewLazyDocument(map[string]any{"": 1}),
			}}},
		}}}, match: "encode tool use input"},
		{name: "transport", err: errors.New("offline"), match: "offline"},
		{name: "api", err: &smithyhttp.ResponseError{
			Response: &smithyhttp.Response{Response: &http.Response{StatusCode: http.StatusTooManyRequests}},
			Err:      errors.New("throttled"),
		}, match: "throttled"},
		{name: "data retention", err: &smithyhttp.ResponseError{
			Response: &smithyhttp.Response{Response: &http.Response{StatusCode: http.StatusBadRequest}},
			Err:      errors.New("data retention mode default is not available"),
		}, match: "PutAccountDataRetention"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			client := &fakeClient{converse: func(
				*bedrockruntime.ConverseInput, ...func(*bedrockruntime.Options),
			) (*bedrockruntime.ConverseOutput, error) {
				return test.output, test.err
			}}
			model := bedrock.NewModel("model", bedrock.WithClient(client))
			_, err := model.Request(context.Background(), []ai.ModelMessage{
				ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "hello"}}},
			}, ai.ModelRequestParams{})
			if err == nil || !strings.Contains(err.Error(), test.match) {
				t.Fatalf("unexpected error: %v", err)
			}
			if test.name == "api" || test.name == "data retention" {
				var apiError *bedrock.APIError
				wantStatus := http.StatusTooManyRequests
				if test.name == "data retention" {
					wantStatus = http.StatusBadRequest
				}
				if !errors.As(err, &apiError) || apiError.StatusCode != wantStatus ||
					!apiError.IsModelAPIError() || !errors.Is(err, test.err) ||
					(test.name == "data retention") != (apiError.Hint != "") {
					t.Fatalf("unexpected API error: %#v", err)
				}
			}
		})
	}

	apiError := &bedrock.APIError{}
	if apiError.Error() != "bedrock: API request failed" || apiError.Unwrap() != nil {
		t.Fatalf("unexpected empty API error: %v", apiError)
	}
}

func TestCachePointPlacement(t *testing.T) {
	var captured *bedrockruntime.ConverseInput
	client := &fakeClient{converse: func(
		input *bedrockruntime.ConverseInput, _ ...func(*bedrockruntime.Options),
	) (*bedrockruntime.ConverseOutput, error) {
		captured = input
		return completeOutput(types.StopReasonEndTurn), nil
	}}
	model := bedrock.NewModel("model", bedrock.WithClient(client))
	messages := []ai.ModelMessage{
		ai.ModelRequest{},
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "old"}}},
		ai.ModelResponse{Parts: []ai.ResponsePart{ai.TextPart{Content: "response"}}},
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Contents: []ai.UserContent{
			ai.CachePoint{},
		}}}},
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Contents: []ai.UserContent{
			ai.CachePoint{TTL: ai.CachePointTTL1Hour},
		}}}},
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Contents: []ai.UserContent{
			ai.TextContent{Text: "one"}, ai.CachePoint{},
			ai.TextContent{Text: "two"}, ai.CachePoint{},
			ai.TextContent{Text: "three"}, ai.CachePoint{},
			ai.TextContent{Text: "four"}, ai.CachePoint{},
			ai.TextContent{Text: "five"}, ai.CachePoint{},
		}}}},
	}
	if _, err := model.Request(context.Background(), messages, ai.ModelRequestParams{}); err != nil {
		t.Fatal(err)
	}
	points := 0
	for _, message := range captured.Messages {
		for _, block := range message.Content {
			if _, ok := block.(*types.ContentBlockMemberCachePoint); ok {
				points++
			}
		}
	}
	if points != 4 {
		t.Fatalf("expected newest four cache points, got %d: %#v", points, captured.Messages)
	}

	captured = nil
	_, err := model.Request(context.Background(), []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
		ai.UserPromptPart{Contents: []ai.UserContent{ai.BinaryContent{Data: []byte("pdf"), MediaType: "application/pdf"}}},
	}}}, ai.ModelRequestParams{})
	if err != nil {
		t.Fatal(err)
	}
	content := captured.Messages[0].Content
	if len(content) != 2 {
		t.Fatalf("document prompt did not receive required text: %#v", content)
	}
	if text, ok := content[0].(*types.ContentBlockMemberText); !ok || text.Value != "See attached document(s)." {
		t.Fatalf("unexpected document preface: %#v", content[0])
	}

	_, err = model.Request(context.Background(), []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
		ai.UserPromptPart{Contents: []ai.UserContent{ai.BinaryContent{Data: []byte("image"), MediaType: "image/png"}}},
	}}}, ai.ModelRequestParams{})
	if err != nil {
		t.Fatal(err)
	}
}

func TestCachePointPlacementErrors(t *testing.T) {
	client := &fakeClient{converse: func(
		*bedrockruntime.ConverseInput, ...func(*bedrockruntime.Options),
	) (*bedrockruntime.ConverseOutput, error) {
		t.Fatal("client should not be called")
		return nil, nil
	}}
	tests := []struct {
		name     string
		contents []ai.UserContent
		match    string
	}{
		{name: "first content", contents: []ai.UserContent{ai.CachePoint{}}, match: "requires preceding user content"},
		{name: "consecutive", contents: []ai.UserContent{
			ai.TextContent{Text: "text"}, ai.CachePoint{}, ai.CachePoint{},
		}, match: "require content between"},
		{name: "after only document", contents: []ai.UserContent{
			ai.BinaryContent{Data: []byte("pdf"), MediaType: "application/pdf"}, ai.CachePoint{},
		}, match: "requires preceding non-document content"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			_, err := bedrock.NewModel("model", bedrock.WithClient(client)).Request(
				context.Background(), []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
					ai.UserPromptPart{Contents: test.contents},
				}}}, ai.ModelRequestParams{},
			)
			if err == nil || !strings.Contains(err.Error(), test.match) {
				t.Fatalf("unexpected error: %v", err)
			}
		})
	}
}

func TestNativeCodeExecution(t *testing.T) {
	client := &fakeClient{converse: func(
		input *bedrockruntime.ConverseInput, _ ...func(*bedrockruntime.Options),
	) (*bedrockruntime.ConverseOutput, error) {
		if input.ToolConfig == nil || len(input.ToolConfig.Tools) != 1 {
			t.Fatalf("native code tool missing: %#v", input.ToolConfig)
		}
		systemTool, ok := input.ToolConfig.Tools[0].(*types.ToolMemberSystemTool)
		if !ok || *systemTool.Value.Name != "nova_code_interpreter" {
			t.Fatalf("unexpected native tool: %#v", input.ToolConfig.Tools[0])
		}
		if len(input.Messages) == 1 && len(input.Messages[0].Content) != 3 {
			t.Fatalf("native history was not replayed: %#v", input.Messages)
		}
		return &bedrockruntime.ConverseOutput{
			Output: &types.ConverseOutputMemberMessage{Value: types.Message{Content: []types.ContentBlock{
				&types.ContentBlockMemberToolUse{Value: types.ToolUseBlock{
					Name: aws.String("nova_code_interpreter"), ToolUseId: aws.String("code-1"),
					Type:  types.ToolUseTypeServerToolUse,
					Input: document.NewLazyDocument(map[string]any{"snippet": "print(1)"}),
				}},
				&types.ContentBlockMemberToolResult{Value: types.ToolResultBlock{
					ToolUseId: aws.String("code-1"), Type: aws.String("nova_code_interpreter_result"),
					Status: types.ToolResultStatusSuccess,
					Content: []types.ToolResultContentBlock{&types.ToolResultContentBlockMemberJson{
						Value: document.NewLazyDocument(map[string]any{"stdout": "1"}),
					}},
				}},
				&types.ContentBlockMemberToolResult{Value: types.ToolResultBlock{
					ToolUseId: aws.String("code-2"), Type: aws.String("nova_code_interpreter_result"),
					Status: types.ToolResultStatusError,
					Content: []types.ToolResultContentBlock{
						&types.ToolResultContentBlockMemberText{Value: "failed"},
						&types.ToolResultContentBlockMemberJson{Value: document.NewLazyDocument(map[string]any{"exit": 1})},
					},
				}},
			}}}, StopReason: types.StopReasonEndTurn,
		}, nil
	}}
	model := bedrock.NewModel("model", bedrock.WithClient(client))
	if !model.SupportsNativeTool(ai.CodeExecutionTool{}) || model.SupportsNativeTool(ai.WebSearchTool{}) ||
		model.SupportsNativeTool(nil) {
		t.Fatal("unexpected native-tool support")
	}
	response, err := model.Request(context.Background(), nil, ai.ModelRequestParams{
		NativeTools: []ai.NativeTool{ai.CodeExecutionTool{}},
	})
	if err != nil {
		t.Fatal(err)
	}
	call := response.Parts[0].(ai.NativeToolCallPart)
	result := response.Parts[1].(ai.NativeToolReturnPart)
	failed := response.Parts[2].(ai.NativeToolReturnPart)
	if call.ToolCallID != "code-1" || call.ToolKind != ai.ToolPartKindCodeExecution ||
		result.ToolCallID != "code-1" || result.ToolKind != ai.ToolPartKindCodeExecution ||
		failed.Outcome != ai.ToolReturnOutcomeFailed || len(failed.Content.([]any)) != 2 {
		t.Fatalf("unexpected native parts: %#v", response.Parts)
	}
	_, err = model.Request(context.Background(), []ai.ModelMessage{ai.ModelResponse{
		ProviderName: "bedrock", Parts: []ai.ResponsePart{
			call, result,
			ai.NativeToolCallPart{ProviderName: "other", ToolKind: ai.ToolPartKindCodeExecution},
			ai.NativeToolReturnPart{ProviderName: "other", ToolKind: ai.ToolPartKindCodeExecution},
			ai.NativeToolReturnPart{
				ProviderName: "bedrock", ToolKind: ai.ToolPartKindCodeExecution,
				ToolCallID: "failed", Content: "failed", Outcome: ai.ToolReturnOutcomeFailed,
			},
		},
	}}, ai.ModelRequestParams{NativeTools: []ai.NativeTool{ai.CodeExecutionTool{}}})
	if err != nil {
		t.Fatal(err)
	}
}

func TestNativeCodeExecutionSandboxTimeout(t *testing.T) {
	index := int32(0)
	var replayed []types.ToolResultContentBlock
	client := &streamingClient{fakeClient: &fakeClient{converse: func(
		input *bedrockruntime.ConverseInput, _ ...func(*bedrockruntime.Options),
	) (*bedrockruntime.ConverseOutput, error) {
		if len(input.Messages) > 0 {
			replayed = input.Messages[0].Content[1].(*types.ContentBlockMemberToolResult).Value.Content
		}
		return &bedrockruntime.ConverseOutput{
			Output: &types.ConverseOutputMemberMessage{Value: types.Message{Content: []types.ContentBlock{
				&types.ContentBlockMemberToolResult{Value: types.ToolResultBlock{
					ToolUseId: aws.String("code"), Type: aws.String("nova_code_interpreter_result"),
					Status: types.ToolResultStatusError, Content: []types.ToolResultContentBlock{},
				}},
			}}}, StopReason: types.StopReasonEndTurn,
		}, nil
	}}, stream: func(*bedrockruntime.ConverseStreamInput, ...func(*bedrockruntime.Options)) (bedrock.EventStream, error) {
		return newFakeStream(
			&types.ConverseStreamOutputMemberContentBlockStart{Value: types.ContentBlockStartEvent{
				ContentBlockIndex: &index, Start: &types.ContentBlockStartMemberToolResult{Value: types.ToolResultBlockStart{
					ToolUseId: aws.String("code"), Type: aws.String("nova_code_interpreter_result"),
					Status: types.ToolResultStatusError,
				}},
			}},
			&types.ConverseStreamOutputMemberContentBlockStop{Value: types.ContentBlockStopEvent{ContentBlockIndex: &index}},
			&types.ConverseStreamOutputMemberMessageStop{Value: types.MessageStopEvent{StopReason: types.StopReasonEndTurn}},
		), nil
	}}
	model := bedrock.NewModel("model", bedrock.WithClient(client))
	params := ai.ModelRequestParams{NativeTools: []ai.NativeTool{ai.CodeExecutionTool{}}}
	response, err := model.Request(context.Background(), nil, params)
	if err != nil {
		t.Fatal(err)
	}
	sequence, err := model.StreamRequest(context.Background(), nil, params)
	if err != nil {
		t.Fatal(err)
	}
	var streamed ai.NativeToolReturnPart
	for event, eventErr := range sequence {
		if eventErr != nil {
			t.Fatal(eventErr)
		}
		if value, ok := event.(ai.NativeToolReturnEvent); ok {
			streamed = value.Part
		}
	}
	for _, result := range []ai.NativeToolReturnPart{response.Parts[0].(ai.NativeToolReturnPart), streamed} {
		if result.ToolCallID != "code" || result.Content != nil || result.Outcome != ai.ToolReturnOutcomeFailed {
			t.Fatalf("unexpected sandbox-timeout result: %#v", result)
		}
		_, err = model.Request(context.Background(), []ai.ModelMessage{ai.ModelResponse{
			ProviderName: "bedrock", Parts: []ai.ResponsePart{
				ai.NativeToolCallPart{
					ToolName: "code_execution", ToolCallID: "code", ToolKind: ai.ToolPartKindCodeExecution,
					Args: json.RawMessage(`{"snippet":"while True: pass"}`), ProviderName: "bedrock",
				},
				result,
			},
		}}, params)
		if err != nil {
			t.Fatal(err)
		}
		encoded, err := replayed[0].(*types.ToolResultContentBlockMemberJson).Value.MarshalSmithyDocument()
		if len(replayed) != 1 || err != nil || string(encoded) != "null" {
			t.Fatalf("sandbox-timeout result did not replay as JSON null: %s %v", encoded, err)
		}
	}
}

func TestUnsupportedRequestFeatures(t *testing.T) {
	never := &fakeClient{converse: func(
		*bedrockruntime.ConverseInput, ...func(*bedrockruntime.Options),
	) (*bedrockruntime.ConverseOutput, error) {
		t.Fatal("client should not be called")
		return nil, nil
	}}
	tests := []struct {
		name   string
		params ai.ModelRequestParams
		match  string
	}{
		{name: "nil native tool", params: ai.ModelRequestParams{
			NativeTools: []ai.NativeTool{nil},
		}, match: "must not be nil"},
		{name: "native tools", params: ai.ModelRequestParams{
			NativeTools: []ai.NativeTool{ai.WebSearchTool{}},
		}, match: "native tool"},
		{name: "code execution files", params: ai.ModelRequestParams{
			NativeTools: []ai.NativeTool{ai.CodeExecutionTool{Files: []ai.UploadedFile{{FileID: "file"}}}},
		}, match: "file attachments"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			_, err := bedrock.NewModel("model", bedrock.WithClient(never)).Request(
				context.Background(), nil, test.params,
			)
			if err == nil || !strings.Contains(err.Error(), test.match) {
				t.Fatalf("unexpected error: %v", err)
			}
		})
	}
}

func TestRequestValidationErrors(t *testing.T) {
	never := &fakeClient{converse: func(
		*bedrockruntime.ConverseInput, ...func(*bedrockruntime.Options),
	) (*bedrockruntime.ConverseOutput, error) {
		t.Fatal("client should not be called")
		return nil, nil
	}}
	tests := []struct {
		name    string
		message ai.ModelMessage
		match   string
	}{
		{name: "tool availability", message: ai.ModelRequest{Parts: []ai.RequestPart{
			ai.ToolAvailabilityDeltaPart{ToolsAdded: []string{"later"}},
		}}, match: "tool availability history"},
		{name: "unsupported response part", message: ai.ModelResponse{Parts: []ai.ResponsePart{
			ai.FilePart{},
		}}, match: "unsupported response part"},
		{name: "invalid tool JSON", message: ai.ModelResponse{Parts: []ai.ResponsePart{
			ai.ToolCallPart{ToolName: "bad", Args: json.RawMessage("{")},
		}}, match: "decode tool call"},
		{name: "invalid native tool JSON", message: ai.ModelResponse{Parts: []ai.ResponsePart{
			ai.NativeToolCallPart{
				ProviderName: "bedrock", ToolKind: ai.ToolPartKindCodeExecution, Args: json.RawMessage("{"),
			},
		}}, match: "decode native tool call"},
		{name: "invalid native tool result", message: ai.ModelResponse{Parts: []ai.ResponsePart{
			ai.NativeToolReturnPart{
				ProviderName: "bedrock", ToolKind: ai.ToolPartKindCodeExecution, Content: make(chan int),
			},
		}}, match: "marshal native tool result"},
		{name: "unsupported media", message: ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Contents: []ai.UserContent{
			ai.BinaryContent{Data: []byte("x"), MediaType: "application/zip"},
		}}}}, match: "unsupported binary content"},
		{name: "foreign upload", message: ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Contents: []ai.UserContent{
			ai.UploadedFile{FileID: "s3://bucket/file", ProviderName: "other", MediaType: "application/pdf"},
		}}}}, match: "belongs to provider"},
		{name: "invalid upload URI", message: ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Contents: []ai.UserContent{
			ai.UploadedFile{FileID: "file-1", ProviderName: "bedrock", MediaType: "application/pdf"},
		}}}}, match: "must use an s3:// URI"},
		{name: "invalid upload media", message: ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Contents: []ai.UserContent{
			ai.UploadedFile{FileID: "s3://bucket/file", ProviderName: "bedrock", MediaType: "application/zip"},
		}}}}, match: "unsupported uploaded file media"},
		{name: "invalid uploaded image", message: ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Contents: []ai.UserContent{
			ai.UploadedFile{FileID: "s3://bucket/file", ProviderName: "bedrock", MediaType: "image/svg+xml"},
		}}}}, match: "unsupported uploaded file media"},
		{name: "invalid uploaded audio", message: ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Contents: []ai.UserContent{
			ai.UploadedFile{FileID: "s3://bucket/file", ProviderName: "bedrock", MediaType: "audio/midi"},
		}}}}, match: "unsupported uploaded file media"},
		{name: "invalid uploaded video", message: ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Contents: []ai.UserContent{
			ai.UploadedFile{FileID: "s3://bucket/file", ProviderName: "bedrock", MediaType: "video/avi"},
		}}}}, match: "unsupported uploaded file media"},
		{name: "invalid cache TTL", message: ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Contents: []ai.UserContent{
			ai.CachePoint{TTL: "forever"},
		}}}}, match: "invalid cache point TTL"},
		{name: "unmarshalable tool result", message: ai.ModelRequest{Parts: []ai.RequestPart{
			ai.ToolReturnPart{ToolCallID: "call", Content: make(chan int)},
		}}, match: "marshal tool result"},
		{name: "invalid speech audio", message: ai.ModelRequest{Parts: []ai.RequestPart{
			ai.SpeechPart{Speaker: ai.SpeechSpeakerUser, Audio: &ai.BinaryContent{MediaType: "application/zip"}},
		}}, match: "unsupported binary content"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			model := bedrock.NewModel("model", bedrock.WithClient(never))
			_, err := model.Request(context.Background(), []ai.ModelMessage{test.message}, ai.ModelRequestParams{})
			if err == nil || !strings.Contains(err.Error(), test.match) {
				t.Fatalf("unexpected error: %v", err)
			}
		})
	}
}

func TestCountTokenErrors(t *testing.T) {
	_, err := bedrock.NewModel("model", bedrock.WithClient(converseOnlyClient{})).CountTokens(
		context.Background(), nil, ai.ModelRequestParams{},
	)
	if !errors.Is(err, ai.ErrTokenCountingUnsupported) {
		t.Fatalf("unexpected unsupported token-counting error: %v", err)
	}

	tests := []struct {
		name   string
		output *bedrockruntime.CountTokensOutput
		err    error
		match  string
	}{
		{name: "missing", output: &bedrockruntime.CountTokensOutput{}, match: "omitted inputTokens"},
		{name: "nil", match: "omitted inputTokens"},
		{name: "transport", err: errors.New("offline"), match: "offline"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			client := &fakeClient{count: func(
				*bedrockruntime.CountTokensInput, ...func(*bedrockruntime.Options),
			) (*bedrockruntime.CountTokensOutput, error) {
				return test.output, test.err
			}}
			model := bedrock.NewModel("model", bedrock.WithClient(client))
			_, err := model.CountTokens(context.Background(), nil, ai.ModelRequestParams{})
			if err == nil || !strings.Contains(err.Error(), test.match) {
				t.Fatalf("unexpected error: %v", err)
			}
		})
	}
}

func TestOptionsAndAWSConfiguration(t *testing.T) {
	assertPanic(t, func() { bedrock.WithClient(nil) })
	var typedNil *fakeClient
	assertPanic(t, func() { bedrock.WithClient(typedNil) })
	if model := bedrock.NewModel("model", bedrock.WithClient(valueClient{})); model.Name() != "model" {
		t.Fatal("value client was not accepted")
	}
	sdkClient := bedrockruntime.NewFromConfig(aws.Config{
		Region: "us-east-1", Credentials: credentials.NewStaticCredentialsProvider("key", "secret", ""),
	})
	if model := bedrock.NewModel("model", bedrock.WithClient(sdkClient)); model.Name() != "model" {
		t.Fatal("AWS SDK client was not accepted")
	}

	baseURL := "https://custom.example/"
	model := bedrock.NewModel("model", bedrock.WithAWSConfig(aws.Config{Region: "us-east-1", BaseEndpoint: &baseURL}))
	baseURL = "https://mutated.example"
	if model.ProviderURL() != "https://custom.example" {
		t.Fatalf("AWS configuration was not detached: %q", model.ProviderURL())
	}
	china := bedrock.NewModel("model", bedrock.WithAWSConfig(aws.Config{Region: "cn-north-1"}))
	if china.ProviderURL() != "https://bedrock-runtime.cn-north-1.amazonaws.com.cn" {
		t.Fatalf("unexpected China endpoint: %q", china.ProviderURL())
	}
	standard := bedrock.NewModel("model", bedrock.WithAWSConfig(aws.Config{Region: "eu-west-1"}))
	if standard.ProviderURL() != "https://bedrock-runtime.eu-west-1.amazonaws.com" {
		t.Fatalf("unexpected standard endpoint: %q", standard.ProviderURL())
	}
	empty := bedrock.NewModel("model", bedrock.WithAWSConfig(aws.Config{}))
	if empty.ProviderURL() != "" {
		t.Fatalf("unexpected empty-region endpoint: %q", empty.ProviderURL())
	}

	loadFailure := bedrock.NewModel("model", bedrock.WithAWSLoadOptions(func(*awsconfig.LoadOptions) error {
		return errors.New("load failed")
	}))
	_, err := loadFailure.CountTokens(context.Background(), nil, ai.ModelRequestParams{})
	if err == nil || !strings.Contains(err.Error(), "load AWS configuration") {
		t.Fatalf("unexpected load error: %v", err)
	}
	_, err = loadFailure.Request(context.Background(), nil, ai.ModelRequestParams{})
	if err == nil || !strings.Contains(err.Error(), "load AWS configuration") {
		t.Fatalf("unexpected request load error: %v", err)
	}

	server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
		if request.Header.Get("x-custom") != "present" {
			t.Errorf("custom header was omitted: %v", request.Header)
		}
		if !strings.Contains(request.Header.Get("Authorization"), "x-custom") {
			t.Errorf("custom header was not signed: %v", request.Header)
		}
		response.WriteHeader(http.StatusInternalServerError)
		_, _ = response.Write([]byte(`{"message":"failed"}`))
	}))
	defer server.Close()
	loaded := bedrock.NewModel("model", bedrock.WithAWSLoadOptions(
		awsconfig.WithRegion("us-east-1"),
		awsconfig.WithBaseEndpoint(server.URL),
		awsconfig.WithCredentialsProvider(credentials.NewStaticCredentialsProvider("key", "secret", "")),
	))
	_, err = loaded.Request(context.Background(), []ai.ModelMessage{
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: "hello"}}},
	}, ai.ModelRequestParams{Settings: ai.ModelSettings{ExtraHeaders: map[string]string{"x-custom": "present"}}})
	if err == nil {
		t.Fatal("expected AWS service error")
	}
	if loaded.ProviderURL() != server.URL {
		t.Fatalf("unexpected loaded provider URL: %q", loaded.ProviderURL())
	}
	headerParams := ai.ModelRequestParams{Settings: ai.ModelSettings{ExtraHeaders: map[string]string{"x-custom": "present"}}}
	_, err = loaded.CountTokens(context.Background(), nil, headerParams)
	if err == nil {
		t.Fatal("expected AWS token-count error")
	}
	_, err = loaded.StreamRequest(context.Background(), nil, headerParams)
	if err == nil {
		t.Fatal("expected AWS stream-open error")
	}

	streamServer := httptest.NewTLSServer(http.HandlerFunc(func(response http.ResponseWriter, _ *http.Request) {
		response.Header().Set("Content-Type", "application/vnd.amazon.eventstream")
		response.WriteHeader(http.StatusOK)
	}))
	defer streamServer.Close()
	streamModel := bedrock.NewModel("model", bedrock.WithAWSConfig(aws.Config{
		Region: "us-east-1", BaseEndpoint: aws.String(streamServer.URL), HTTPClient: streamServer.Client(),
		Credentials: credentials.NewStaticCredentialsProvider("key", "secret", ""),
	}))
	sequence, err := streamModel.StreamRequest(context.Background(), nil, ai.ModelRequestParams{})
	if err != nil {
		t.Fatal(err)
	}
	var streamErr error
	for _, eventErr := range sequence {
		streamErr = eventErr
	}
	if streamErr == nil || !strings.Contains(streamErr.Error(), "without message stop") {
		t.Fatalf("unexpected empty AWS stream error: %v", streamErr)
	}
}

func TestToolChoiceAndServiceTiers(t *testing.T) {
	tests := []struct {
		tier ai.ServiceTier
		want types.ServiceTierType
	}{
		{ai.ServiceTierDefault, types.ServiceTierTypeDefault},
		{ai.ServiceTierFlex, types.ServiceTierTypeFlex},
	}
	for _, test := range tests {
		client := &fakeClient{converse: func(
			input *bedrockruntime.ConverseInput, _ ...func(*bedrockruntime.Options),
		) (*bedrockruntime.ConverseOutput, error) {
			if input.ServiceTier == nil || input.ServiceTier.Type != test.want {
				t.Fatalf("unexpected service tier: %#v", input.ServiceTier)
			}
			if _, ok := input.ToolConfig.ToolChoice.(*types.ToolChoiceMemberAuto); !ok {
				t.Fatalf("unexpected tool choice: %T", input.ToolConfig.ToolChoice)
			}
			return completeOutput(types.StopReasonEndTurn), nil
		}}
		_, err := bedrock.NewModel("model", bedrock.WithClient(client)).Request(
			context.Background(), nil, ai.ModelRequestParams{
				Tools:    []ai.ToolDefinition{{Name: "tool", Schema: map[string]any{"type": "object"}}},
				Settings: ai.ModelSettings{ServiceTier: test.tier},
			},
		)
		if err != nil {
			t.Fatal(err)
		}
	}
}

func TestCountTokensRejectsInvalidHistory(t *testing.T) {
	client := &fakeClient{count: func(
		*bedrockruntime.CountTokensInput, ...func(*bedrockruntime.Options),
	) (*bedrockruntime.CountTokensOutput, error) {
		t.Fatal("client should not be called")
		return nil, nil
	}}
	_, err := bedrock.NewModel("model", bedrock.WithClient(client)).CountTokens(
		context.Background(), []ai.ModelMessage{ai.ModelResponse{Parts: []ai.ResponsePart{ai.FilePart{}}}},
		ai.ModelRequestParams{},
	)
	if err == nil || !strings.Contains(err.Error(), "unsupported response part") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestFinishReasonsAndSparseResponses(t *testing.T) {
	tests := []struct {
		stop types.StopReason
		want ai.FinishReason
	}{
		{types.StopReasonEndTurn, ai.FinishReasonStop},
		{types.StopReasonStopSequence, ai.FinishReasonStop},
		{types.StopReasonToolUse, ai.FinishReasonToolCall},
		{types.StopReasonMaxTokens, ai.FinishReasonLength},
		{types.StopReasonModelContextWindowExceeded, ai.FinishReasonLength},
		{types.StopReasonGuardrailIntervened, ai.FinishReasonContentFilter},
		{types.StopReasonContentFiltered, ai.FinishReasonContentFilter},
		{types.StopReasonMalformedModelOutput, ai.FinishReasonError},
	}
	for _, test := range tests {
		client := &fakeClient{converse: func(
			input *bedrockruntime.ConverseInput, options ...func(*bedrockruntime.Options),
		) (*bedrockruntime.ConverseOutput, error) {
			configured := bedrockruntime.Options{}
			options[0](&configured)
			if len(configured.APIOptions) != 0 {
				t.Fatalf("unexpected API options without headers: %#v", configured.APIOptions)
			}
			if input.InferenceConfig != nil || input.ToolConfig != nil {
				t.Fatalf("unexpected empty request configuration: %#v", input)
			}
			output := &bedrockruntime.ConverseOutput{
				Output: &types.ConverseOutputMemberMessage{Value: types.Message{Content: []types.ContentBlock{
					&types.ContentBlockMemberToolUse{Value: types.ToolUseBlock{Input: document.NewLazyDocument(nil)}},
				}}},
				StopReason: test.stop,
			}
			if test.stop != types.StopReasonEndTurn {
				output.Usage = &types.TokenUsage{}
			}
			return output, nil
		}}
		response, err := bedrock.NewModel("model", bedrock.WithClient(client)).Request(
			context.Background(), nil, ai.ModelRequestParams{},
		)
		if err != nil || response.FinishReason != test.want || response.Usage.Requests != 1 {
			t.Fatalf("stop=%q response=%#v err=%v", test.stop, response, err)
		}
	}
}

func float64Pointer(value float64) *float64 { return &value }

func assertPanic(t *testing.T, function func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Fatal("expected panic")
		}
	}()
	function()
}

func TestDefaultSettingsClone(t *testing.T) {
	temperature := 0.4
	model := bedrock.NewModel("model", bedrock.WithDefaultSettings(ai.ModelSettings{
		Temperature: &temperature, StopSequences: []string{"stop"},
	}))
	first := model.DefaultModelSettings()
	first.StopSequences[0] = "mutated"
	*first.Temperature = 1
	second := model.DefaultModelSettings()
	if second.StopSequences[0] != "stop" || *second.Temperature != 0.4 {
		t.Fatalf("settings were not detached: %#v", second)
	}
}

func TestContextCancellationIsNotModelAPIError(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	client := &fakeClient{converse: func(
		*bedrockruntime.ConverseInput, ...func(*bedrockruntime.Options),
	) (*bedrockruntime.ConverseOutput, error) {
		return nil, context.Canceled
	}}
	_, err := bedrock.NewModel("model", bedrock.WithClient(client)).Request(ctx, nil, ai.ModelRequestParams{})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("unexpected cancellation error: %v", err)
	}
	var apiError ai.ModelAPIError
	if errors.As(err, &apiError) {
		t.Fatalf("cancellation was classified as a model API error: %v", err)
	}
}

func TestDownloadValidation(t *testing.T) {
	client := &fakeClient{converse: func(
		*bedrockruntime.ConverseInput, ...func(*bedrockruntime.Options),
	) (*bedrockruntime.ConverseOutput, error) {
		return completeOutput(types.StopReasonEndTurn), nil
	}}
	model := bedrock.NewModel("model", bedrock.WithClient(client))
	_, err := model.Request(context.Background(), []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
		ai.UserPromptPart{Contents: []ai.UserContent{ai.ImageURL{URL: "http://127.0.0.1/image", ForceDownload: "bad"}}},
	}}}, ai.ModelRequestParams{})
	if err == nil || !strings.Contains(err.Error(), "invalid file download mode") {
		t.Fatalf("unexpected mode error: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	_, err = model.Request(ctx, []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
		ai.UserPromptPart{Contents: []ai.UserContent{ai.ImageURL{URL: "ftp://example.com/image"}}},
	}}}, ai.ModelRequestParams{})
	if err == nil || !strings.Contains(err.Error(), "URL scheme") {
		t.Fatalf("unexpected download error: %v", err)
	}
}

func TestMistralToolCallIDLength(t *testing.T) {
	for name, want := range map[string]int{
		"mistral.mistral-large-2407-v1:0": 9, "us.mistral.pixtral-large-2502-v1:0": 9, "us.anthropic.claude-sonnet-5": 0,
	} {
		if got := bedrock.NewModel(name).ModelProfile().ToolCallIDLength; got != want {
			t.Fatalf("%s tool call ID length = %d, want %d", name, got, want)
		}
	}
}

func TestNonNativeThinkingIsCarriedInUserTurnForClaude(t *testing.T) {
	var got []types.Message
	client := &fakeClient{converse: func(
		input *bedrockruntime.ConverseInput, _ ...func(*bedrockruntime.Options),
	) (*bedrockruntime.ConverseOutput, error) {
		got = input.Messages
		return completeOutput(types.StopReasonEndTurn), nil
	}}
	foreign := ai.ModelResponse{ModelName: "gpt-5", ProviderName: "openai", Parts: []ai.ResponsePart{
		ai.ThinkingPart{Content: "plan", ProviderName: "openai"},
		ai.ThinkingPart{Content: "", Signature: "redacted", ProviderName: "openai"},
		ai.TextPart{Content: "answer"},
	}}
	messages := []ai.ModelMessage{
		foreign,
		ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Contents: []ai.UserContent{
			ai.TextContent{Text: "hi"}, ai.CachePoint{},
		}}}},
		foreign,
	}
	model := bedrock.NewModel("us.anthropic.claude-sonnet-4-5-v1:0", bedrock.WithClient(client))
	if !model.ModelProfile().MimicsAssistantMessageFormatting {
		t.Fatal("Claude profile should mimic assistant formatting")
	}
	if _, err := model.Request(t.Context(), messages, ai.ModelRequestParams{AllowText: true}); err != nil {
		t.Fatal(err)
	}
	carried := "<assistant_thinking model=\"gpt-5\" provider=\"openai\">\nplan\n</assistant_thinking>"
	text := func(block types.ContentBlock) string {
		value, _ := block.(*types.ContentBlockMemberText)
		if value == nil {
			return ""
		}
		return value.Value
	}
	if len(got) != 4 || got[0].Role != types.ConversationRoleUser || len(got[0].Content) != 1 ||
		text(got[0].Content[0]) != carried || got[1].Role != types.ConversationRoleAssistant {
		t.Fatalf("expected a new user turn ahead of the first response, got %#v", got)
	}
	user := got[2].Content
	if _, point := user[2].(*types.ContentBlockMemberCachePoint); len(user) != 3 || text(user[0]) != "hi" ||
		text(user[1]) != carried || !point {
		t.Fatalf("expected carried text ahead of the cache point, got %#v", user)
	}

	own := ai.ModelResponse{ModelName: "claude", ProviderName: "bedrock", Parts: []ai.ResponsePart{
		ai.ThinkingPart{Content: "unsigned", ProviderName: "bedrock"},
		ai.ThinkingPart{Content: "signed", Signature: "sig", ProviderName: "bedrock"},
	}}
	if _, err := model.Request(t.Context(), []ai.ModelMessage{own}, ai.ModelRequestParams{AllowText: true}); err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || text(got[0].Content[0]) !=
		"<assistant_thinking model=\"claude\" provider=\"bedrock\">\nunsigned\n</assistant_thinking>" ||
		len(got[1].Content) != 1 {
		t.Fatalf("expected unsigned reasoning carried and signed reasoning kept native, got %#v", got)
	}
	if _, native := got[1].Content[0].(*types.ContentBlockMemberReasoningContent); !native {
		t.Fatalf("expected signed reasoning replayed natively, got %#v", got[1].Content)
	}

	model = bedrock.NewModel("mistral.mistral-large-2407-v1:0", bedrock.WithClient(client))
	if _, err := model.Request(t.Context(), messages[:1], ai.ModelRequestParams{AllowText: true}); err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Role != types.ConversationRoleAssistant || len(got[0].Content) != 1 {
		t.Fatalf("expected foreign thinking dropped for other models, got %#v", got)
	}
}

func TestOpenAIEncryptedReasoningIsNotReplayedToClaude(t *testing.T) {
	gpt := bedrock.NewModel("us.openai.gpt-5.6-luna", bedrock.WithClient(&fakeClient{converse: func(
		*bedrockruntime.ConverseInput, ...func(*bedrockruntime.Options),
	) (*bedrockruntime.ConverseOutput, error) {
		return &bedrockruntime.ConverseOutput{StopReason: types.StopReasonEndTurn, Output: &types.ConverseOutputMemberMessage{
			Value: types.Message{Role: types.ConversationRoleAssistant, Content: []types.ContentBlock{
				&types.ContentBlockMemberReasoningContent{Value: &types.ReasoningContentBlockMemberRedactedContent{
					Value: []byte("rsn_gpt-encrypted-reasoning"),
				}},
				&types.ContentBlockMemberText{Value: "Ok!"},
			}},
		}}, nil
	}}))
	response, err := gpt.Request(t.Context(), nil, ai.ModelRequestParams{AllowText: true})
	if err != nil {
		t.Fatal(err)
	}
	var got []types.Message
	claude := bedrock.NewModel("us.anthropic.claude-sonnet-4-5-v1:0", bedrock.WithClient(&fakeClient{converse: func(
		input *bedrockruntime.ConverseInput, _ ...func(*bedrockruntime.Options),
	) (*bedrockruntime.ConverseOutput, error) {
		got = input.Messages
		return completeOutput(types.StopReasonEndTurn), nil
	}}))
	if _, err := claude.Request(t.Context(), []ai.ModelMessage{*response}, ai.ModelRequestParams{AllowText: true}); err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || len(got[0].Content) != 1 {
		t.Fatalf("expected only the answer text, got %#v", got)
	}
	if text, ok := got[0].Content[0].(*types.ContentBlockMemberText); !ok || text.Value != "Ok!" {
		t.Fatalf("expected only the answer text, got %#v", got[0].Content)
	}
}

func TestWarnsAboutIgnoredParallelToolCalls(t *testing.T) {
	client := &streamingClient{fakeClient: &fakeClient{converse: func(
		*bedrockruntime.ConverseInput, ...func(*bedrockruntime.Options),
	) (*bedrockruntime.ConverseOutput, error) {
		return completeOutput(types.StopReasonEndTurn), nil
	}}, stream: func(*bedrockruntime.ConverseStreamInput, ...func(*bedrockruntime.Options)) (bedrock.EventStream, error) {
		return newFakeStream(
			&types.ConverseStreamOutputMemberMessageStop{Value: types.MessageStopEvent{StopReason: types.StopReasonEndTurn}},
		), nil
	}}
	model := bedrock.NewModel("model", bedrock.WithClient(client))
	var warnings []string
	ctx := ai.WithUnsupportedSettingSink(t.Context(), func(_ context.Context, warning ai.UnsupportedSettingWarning) {
		warnings = append(warnings, warning.Setting)
	})
	disabled := false
	params := ai.ModelRequestParams{
		Tools:    []ai.ToolDefinition{{Name: "lookup", Schema: map[string]any{"type": "object"}}},
		Settings: ai.ModelSettings{ParallelToolCalls: &disabled},
	}
	if _, err := model.Request(ctx, nil, params); err != nil {
		t.Fatal(err)
	}
	sequence, err := model.StreamRequest(ctx, nil, params)
	if err != nil {
		t.Fatal(err)
	}
	for range sequence {
	}
	if len(warnings) != 2 || warnings[0] != ai.SettingParallelToolCalls || warnings[1] != ai.SettingParallelToolCalls {
		t.Fatalf("warnings %v", warnings)
	}
}

func TestGatewayOnlyAdditionalModelResponseFieldsOmitted(t *testing.T) {
	client := &fakeClient{converse: func(
		*bedrockruntime.ConverseInput, ...func(*bedrockruntime.Options),
	) (*bedrockruntime.ConverseOutput, error) {
		return &bedrockruntime.ConverseOutput{
			Output: &types.ConverseOutputMemberMessage{Value: types.Message{
				Role:    types.ConversationRoleAssistant,
				Content: []types.ContentBlock{&types.ContentBlockMemberText{Value: "ok"}},
			}},
			StopReason: types.StopReasonEndTurn,
			AdditionalModelResponseFields: document.NewLazyDocument(map[string]any{
				"pydantic_ai_gateway": map[string]any{"cost": 0.02},
			}),
		}, nil
	}}
	response, err := bedrock.NewModel("model", bedrock.WithClient(client)).Request(t.Context(), nil, ai.ModelRequestParams{})
	if err != nil {
		t.Fatal(err)
	}
	if _, exists := response.ProviderDetails["additional_model_response_fields"]; exists {
		t.Fatalf("gateway-only additional fields should be omitted: %#v", response.ProviderDetails)
	}
}

func TestStopSequencesDroppedForModelsThatRejectThem(t *testing.T) {
	for _, test := range []struct {
		model   string
		dropped bool
	}{
		{model: "us.deepseek.v3.2", dropped: true},
		{model: "qwen.qwen3-32b-v1:0", dropped: true},
		{model: "openai.gpt-oss-120b-1:0", dropped: true},
		{model: "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.mistral.magistral-small-2509", dropped: true},
		{model: "writer.palmyra-vision-7b", dropped: true},
		{model: "writer.palmyra-x5-v1:0"},
		{model: "mistral.mistral-large-2402-v1:0"},
		{model: "us.anthropic.claude-sonnet-4-v1:0"},
	} {
		t.Run(test.model, func(t *testing.T) {
			var sent []string
			client := &fakeClient{converse: func(
				input *bedrockruntime.ConverseInput, _ ...func(*bedrockruntime.Options),
			) (*bedrockruntime.ConverseOutput, error) {
				if input.InferenceConfig != nil {
					sent = input.InferenceConfig.StopSequences
				}
				return completeOutput(types.StopReasonEndTurn), nil
			}}
			var warnings []string
			ctx := ai.WithUnsupportedSettingSink(t.Context(), func(_ context.Context, warning ai.UnsupportedSettingWarning) {
				warnings = append(warnings, warning.Setting)
			})
			model := bedrock.NewModel(test.model, bedrock.WithClient(client))
			params := ai.ModelRequestParams{Settings: ai.ModelSettings{StopSequences: []string{"END"}}}
			if _, err := model.Request(ctx, nil, params); err != nil {
				t.Fatal(err)
			}
			if test.dropped != (len(sent) == 0) || test.dropped != (len(warnings) == 1) {
				t.Fatalf("stop sequences sent %v, warnings %v", sent, warnings)
			}
		})
	}
}

func TestToolResultJSONWrapsNonObjects(t *testing.T) {
	for name, test := range map[string]struct {
		content any
		want    string
	}{
		"object":      {content: map[string]any{"temperature": 20}, want: `{"temperature":20}`},
		"null":        {content: nil, want: `null`},
		"array":       {content: []string{"a", "b"}, want: `{"return_value":["a","b"]}`},
		"empty array": {content: []string{}, want: `{"return_value":[]}`},
		"number":      {content: 42, want: `{"return_value":42}`},
		"bool":        {content: true, want: `{"return_value":true}`},
	} {
		t.Run(name, func(t *testing.T) {
			var got string
			client := &fakeClient{converse: func(
				input *bedrockruntime.ConverseInput, _ ...func(*bedrockruntime.Options),
			) (*bedrockruntime.ConverseOutput, error) {
				result := input.Messages[0].Content[0].(*types.ContentBlockMemberToolResult).Value
				encoded, err := result.Content[0].(*types.ToolResultContentBlockMemberJson).Value.MarshalSmithyDocument()
				if err != nil {
					t.Fatal(err)
				}
				got = string(encoded)
				return completeOutput(types.StopReasonEndTurn), nil
			}}
			model := bedrock.NewModel("mistral.mistral-large-3-675b-instruct", bedrock.WithClient(client))
			messages := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{
				ai.ToolReturnPart{ToolCallID: "call-1", Content: test.content},
			}}}
			if _, err := model.Request(t.Context(), messages, ai.ModelRequestParams{}); err != nil {
				t.Fatal(err)
			}
			if got != test.want {
				t.Fatalf("toolResult json = %s, want %s", got, test.want)
			}
		})
	}
}
