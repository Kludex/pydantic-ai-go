package openrouterdecisions_test

import (
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"net/url"
	"reflect"
	"strings"
	"testing"
	"time"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/infer"
	"github.com/Kludex/pydantic-ai-go/ai/models/openai"
	"github.com/Kludex/pydantic-ai-go/ai/models/openrouterdecisions"
)

// The answers, usage, and ID are those liquid/d1.2 returned for the recorded upstream request.
const handlingReply = `{"model":"liquid/d1.2-20261116","answers":{
	"irreversible":{"type":"noul","noul":0.9708393271235536},
	"area":{"type":"choice","choice":"filesystem","probabilities":{
		"filesystem":0.6288797445650743,"network":0.006938421500617485,"database":0.36418183393430814},
		"confidence":0.44331961684761145}
},"usage":{"input_tokens":149,"output_tokens":0,"cost":2.98e-6,"is_byok":false,
	"cost_details":{"upstream_inference_cost":2.98e-6}},
"id":"gen-dec-1796382881-uPg9jWcevj3Vs93Y1vqA","provider":"Liquid"}`

type handling struct {
	Irreversible bool   `json:"irreversible" jsonschema:"description=Would running this destroy data or leak secrets?"`
	Area         string `json:"area" jsonschema:"enum=filesystem,enum=network,enum=database,description=What does the command act on?"`
}

type exchange struct {
	request *http.Request
	body    map[string]any
}

type fake struct {
	t         *testing.T
	status    int
	replies   []string
	exchanges []exchange
}

func (f *fake) RoundTrip(request *http.Request) (*http.Response, error) {
	var body map[string]any
	if err := json.NewDecoder(request.Body).Decode(&body); err != nil {
		f.t.Errorf("decode request: %v", err)
	}
	f.exchanges = append(f.exchanges, exchange{request: request, body: body})
	if len(f.exchanges) > len(f.replies) {
		return nil, errors.New("unexpected request")
	}
	status := f.status
	if status == 0 {
		status = http.StatusOK
	}
	return reply(status, f.replies[len(f.exchanges)-1]), nil
}

func (f *fake) model(options ...openrouterdecisions.Option) *openrouterdecisions.Model {
	return openrouterdecisions.NewModel("liquid/d1.2", append([]openrouterdecisions.Option{
		openrouterdecisions.WithAPIKey("key"), openrouterdecisions.WithHTTPClient(&http.Client{Transport: f}),
	}, options...)...)
}

type transport func(*http.Request) (*http.Response, error)

func (fn transport) RoundTrip(request *http.Request) (*http.Response, error) { return fn(request) }

type failingBody struct{}

func (failingBody) Read([]byte) (int, error) { return 0, errors.New("broken body") }
func (failingBody) Close() error             { return nil }

func reply(status int, body string) *http.Response {
	return &http.Response{StatusCode: status, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(body))}
}

func prompt(text string) []ai.ModelMessage {
	return []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Content: text}}}}
}

func riskyParams() ai.ModelRequestParams {
	return ai.ModelRequestParams{Instructions: "Decide.", OutputTool: &ai.ToolDefinition{
		Name: "final_result", Schema: map[string]any{"type": "boolean", "description": "Is this risky?"},
	}}
}

func riskyReply(answers, usage string) string {
	return `{"model":"liquid/d1.2-20261116","id":"gen-dec-1","answers":` + answers + `,"usage":` + usage + `}`
}

const risky = `{"response":{"type":"noul","noul":0.97,"confidence":0.97}}`

func TestRecordedAgentRun(t *testing.T) {
	t.Setenv("OPENROUTER_APP_URL", "https://example.com")
	t.Setenv("OPENROUTER_APP_TITLE", "From env")
	f := &fake{t: t, replies: []string{handlingReply}}
	agent := ai.NewAgent[struct{}, handling](f.model(),
		ai.WithInstructions("Decide how to handle a shell command an agent wants to run."))
	result, err := agent.Run(t.Context(), "rm -rf /var/lib/postgresql/data", struct{}{})
	if err != nil {
		t.Fatal(err)
	}
	if result.Output != (handling{Irreversible: true, Area: "filesystem"}) {
		t.Fatalf("output=%+v", result.Output)
	}
	sent := f.exchanges[0]
	if sent.request.URL.String() != "https://openrouter.ai/api/v1/systemone" ||
		sent.request.Header.Get("Authorization") != "Bearer key" ||
		sent.request.Header.Get("HTTP-Referer") != "https://example.com" ||
		sent.request.Header.Get("X-Title") != "From env" {
		t.Fatalf("request=%s %v", sent.request.URL, sent.request.Header)
	}
	questions := sent.body["questions"].(map[string]any)
	if sent.body["model"] != "liquid/d1.2" || questions["irreversible"].(map[string]any)["type"] != "noul" ||
		!reflect.DeepEqual(questions["area"].(map[string]any)["criteria"],
			map[string]any{"filesystem": nil, "network": nil, "database": nil}) {
		t.Fatalf("body=%v", sent.body)
	}
	messages := result.Messages()
	response := messages[1].(ai.ModelResponse)
	cost := 2.98e-6
	want := ai.Usage{Requests: 1, InputTokens: 149, CostUSD: &cost}
	if response.ProviderName != "openrouter-decisions" || response.ProviderURL != "https://openrouter.ai/api/v1" ||
		response.ModelName != "liquid/d1.2-20261116" ||
		response.ProviderResponseID != "gen-dec-1796382881-uPg9jWcevj3Vs93Y1vqA" ||
		!reflect.DeepEqual(response.Usage, want) || result.Usage().CostUSD == nil || *result.Usage().CostUSD != cost {
		t.Fatalf("response=%+v run usage=%+v", response, result.Usage())
	}
}

func TestSettingsAreForwarded(t *testing.T) {
	f := &fake{t: t, replies: []string{riskyReply(risky, `{"input_tokens":39}`)}}
	temperature := 0.5
	settings, err := openrouterdecisions.Settings{Common: ai.ModelSettings{
		Temperature: &temperature, RequestTimeout: time.Second,
		ExtraBody:    map[string]any{"provider": map[string]any{"order": []string{"liquid"}}},
		ExtraHeaders: map[string]string{"X-Title": "Decisions"},
	}}.Build()
	if err != nil {
		t.Fatal(err)
	}
	params := riskyParams()
	params.Settings = settings
	if _, err := f.model().Request(t.Context(), prompt("rm -rf /"), params); err != nil {
		t.Fatal(err)
	}
	sent := f.exchanges[0]
	if _, sentTemperature := sent.body["temperature"]; sentTemperature ||
		!reflect.DeepEqual(sent.body["provider"], map[string]any{"order": []any{"liquid"}}) ||
		sent.request.Header.Get("X-Title") != "Decisions" {
		t.Fatalf("body=%v headers=%v", sent.body, sent.request.Header)
	}
}

func TestRefusal(t *testing.T) {
	f := &fake{t: t, replies: []string{riskyReply(`{"response":{"type":"refusal"}}`, `{"input_tokens":39,"cost":0.0001}`)}}
	_, err := f.model().Request(t.Context(), prompt("rm -rf /"), riskyParams())
	var filtered *ai.ContentFilterError
	if !errors.As(err, &filtered) ||
		!strings.Contains(err.Error(), "Content filter triggered. OpenRouter declined to answer: response") ||
		filtered.Response().ProviderResponseID != "gen-dec-1" || filtered.Response().Usage.CostUSD == nil {
		t.Fatalf("error=%v", err)
	}
	f = &fake{t: t, replies: []string{riskyReply(
		`{"response":{"type":"noul","noul":0.97,"confidence":0.97},"other":{"type":"refusal"}}`, `{}`,
	)}}
	_, err = f.model().Request(t.Context(), prompt("rm -rf /"), riskyParams())
	if !strings.Contains(err.Error(), "openrouter decisions: invalid response: answer names do not match the questions") {
		t.Fatalf("error=%v", err)
	}
}

func TestCost(t *testing.T) {
	for name, test := range map[string]struct {
		usage string
		want  *float64
	}{
		"byok adds the upstream cost":       {`{"cost":0.0001,"is_byok":true,"cost_details":{"upstream_inference_cost":0.002}}`, ptr(0.0021)},
		"byok without upstream cost":        {`{"cost":0.0001,"is_byok":true}`, ptr(0.0001)},
		"upstream cost only counts on byok": {`{"cost":0.0001,"cost_details":{"upstream_inference_cost":0.0001}}`, ptr(0.0001)},
		"no reported cost":                  {`{}`, nil},
	} {
		t.Run(name, func(t *testing.T) {
			f := &fake{t: t, replies: []string{riskyReply(risky, test.usage)}}
			response, err := f.model().Request(t.Context(), prompt("rm -rf /"), riskyParams())
			if err != nil {
				t.Fatal(err)
			}
			got := response.Usage.CostUSD
			if (got == nil) != (test.want == nil) || got != nil && math.Abs(*got-*test.want) > 1e-12 {
				t.Fatalf("cost=%v", got)
			}
		})
	}
	f := &fake{t: t, replies: []string{riskyReply(risky, `{"input_tokens":39,"input_tokens_details":{"cached_tokens":25}}`)}}
	response, err := f.model().Request(t.Context(), prompt("rm -rf /"), riskyParams())
	if err != nil || response.Usage.CacheReadTokens != 25 || response.Usage.InputTokens != 39 {
		t.Fatalf("usage=%+v error=%v", response.Usage, err)
	}
}

func ptr(value float64) *float64 { return &value }

func TestQuestionOverride(t *testing.T) {
	questions := map[string]any{
		"response": map[string]any{"type": "noul", "instructions": "Is this risky?"},
		"extra":    map[string]any{"type": "noul", "instructions": "Extra?"},
	}
	f := &fake{t: t, replies: []string{riskyReply(
		`{"response":{"type":"noul","noul":0.97,"confidence":0.97},"extra":{"type":"noul","noul":0.5,"confidence":0.5}}`, `{}`,
	)}}
	params := riskyParams()
	params.Settings.ExtraBody = map[string]any{"questions": questions}
	response, err := f.model().Request(t.Context(), prompt("rm -rf /"), params)
	if err != nil || string(response.Parts[0].(ai.ToolCallPart).Args) != "true" ||
		len(f.exchanges[0].body["questions"].(map[string]any)) != 2 {
		t.Fatalf("response=%+v error=%v", response, err)
	}
	params.Settings.ExtraBody = map[string]any{"questions": map[string]any{"response": map[string]any{"type": "score"}}}
	if _, err := (&fake{t: t}).model().Request(t.Context(), prompt("rm -rf /"), params); err == nil ||
		!strings.Contains(err.Error(), `openrouter decisions: invalid extra_body.questions override for "response"`) {
		t.Fatalf("error=%v", err)
	}
	params.Settings.ExtraBody = map[string]any{"questions": nil}
	if _, err := (&fake{t: t}).model().Request(t.Context(), prompt("rm -rf /"), params); err == nil ||
		!strings.Contains(err.Error(), "openrouter decisions: invalid extra_body.questions override") {
		t.Fatalf("error=%v", err)
	}
}

func TestIdentityEnvironmentAndInference(t *testing.T) {
	t.Setenv("OPENROUTER_API_KEY", "env-key")
	model := openrouterdecisions.NewModel("liquid/d1.2")
	profile := model.ModelProfile()
	if model.Name() != "liquid/d1.2" || model.ProviderName() != "openrouter-decisions" ||
		model.ProviderURL() != "https://openrouter.ai/api/v1" ||
		profile.DefaultOutputMode != ai.OutputModeTool || profile.SupportsTextOutput == nil || *profile.SupportsTextOutput {
		t.Fatalf("model=%q %q %q profile=%+v", model.Name(), model.ProviderName(), model.ProviderURL(), profile)
	}
	inferred, err := infer.Model("openrouter-decisions:liquid/d1.2")
	if err != nil {
		t.Fatal(err)
	}
	if decisions, ok := inferred.(*openrouterdecisions.Model); !ok || decisions.Name() != "liquid/d1.2" {
		t.Fatalf("inferred=%T", inferred)
	}
	var key string
	model = openrouterdecisions.NewModel("liquid/d1.2", openrouterdecisions.WithBaseURL("https://gateway.test/api/v1/"),
		openrouterdecisions.WithHTTPClient(&http.Client{Transport: transport(func(request *http.Request) (*http.Response, error) {
			key = request.Header.Get("Authorization")
			return reply(http.StatusOK, riskyReply(risky, `{}`)), nil
		})}))
	if _, err := model.Request(t.Context(), prompt("rm -rf /"), riskyParams()); err != nil || key != "Bearer env-key" ||
		model.ProviderURL() != "https://gateway.test/api/v1" {
		t.Fatalf("key=%q url=%q error=%v", key, model.ProviderURL(), err)
	}
}

func TestProvider(t *testing.T) {
	var sent *http.Request
	query := url.Values{"route": {"eu"}}
	provider := openai.ProviderConfig{
		Name: "gateway", BaseURL: "https://gateway.test/api/v1/", Query: query,
		Headers: http.Header{"Http-Referer": {"https://example.com"}},
		HTTPClient: &http.Client{Transport: transport(func(request *http.Request) (*http.Response, error) {
			sent = request
			return reply(http.StatusOK, riskyReply(risky, `{}`)), nil
		})},
		PrepareRequest: func(request *http.Request) error {
			request.Header.Set("Authorization", "Bearer token")
			return nil
		},
	}
	model := openrouterdecisions.NewModel("liquid/d1.2", openrouterdecisions.WithProvider(provider))
	query.Set("route", "us")
	response, err := model.Request(t.Context(), prompt("rm -rf /"), riskyParams())
	if err != nil || response.ProviderName != "openrouter-decisions" ||
		sent.URL.String() != "https://gateway.test/api/v1/systemone?route=eu" ||
		sent.Header.Get("Authorization") != "Bearer token" || sent.Header.Get("HTTP-Referer") != "https://example.com" {
		t.Fatalf("response=%+v request=%v error=%v", response, sent, err)
	}
	failing := openrouterdecisions.NewModel("liquid/d1.2", openrouterdecisions.WithProvider(openai.ProviderConfig{
		PrepareRequest: func(*http.Request) error { return errors.New("no token") },
	}))
	if _, err := failing.Request(t.Context(), prompt("rm -rf /"), riskyParams()); err == nil ||
		err.Error() != "no token" {
		t.Fatalf("error=%v", err)
	}
}

func TestSettings(t *testing.T) {
	threshold := .98
	settings, err := openrouterdecisions.Settings{BooleanThreshold: &threshold}.Build()
	if err != nil {
		t.Fatal(err)
	}
	f := &fake{t: t, replies: []string{riskyReply(risky, `{}`)}}
	model := f.model(openrouterdecisions.WithDefaultSettings(settings))
	params := riskyParams()
	params.Settings = model.DefaultModelSettings()
	response, err := model.Request(t.Context(), prompt("rm -rf /"), params)
	if err != nil || string(response.Parts[0].(ai.ToolCallPart).Args) != "false" {
		t.Fatalf("response=%+v error=%v", response, err)
	}
	if _, exists := f.exchanges[0].body["openrouter_decisions_settings"]; exists {
		t.Fatal("thresholds were sent")
	}
	invalid := 2.0
	for _, test := range []openrouterdecisions.Settings{
		{RouteThreshold: &invalid},
		{BooleanThreshold: &invalid},
		{Common: ai.ModelSettings{ExtraBody: map[string]any{"openrouter_decisions_settings": 1}}},
	} {
		if _, err := test.Build(); err == nil {
			t.Fatalf("settings %+v were accepted", test)
		}
	}
	params = riskyParams()
	params.Settings.ExtraBody = map[string]any{"openrouter_decisions_settings": 1}
	if _, err := (&fake{t: t}).model().Request(t.Context(), prompt("rm -rf /"), params); err == nil {
		t.Fatal("forged thresholds were accepted")
	}
}

func TestImagesAreRefused(t *testing.T) {
	messages := []ai.ModelMessage{ai.ModelRequest{Parts: []ai.RequestPart{ai.UserPromptPart{Contents: []ai.UserContent{
		ai.TextContent{Text: "screenshot"}, ai.BinaryContent{Data: []byte("png"), MediaType: "image/png"},
	}}}}}
	f := &fake{t: t}
	if _, err := f.model().Request(t.Context(), messages, riskyParams()); err == nil || len(f.exchanges) != 0 {
		t.Fatalf("error=%v requests=%d", err, len(f.exchanges))
	}
}

func TestRouteHandOff(t *testing.T) {
	params := ai.ModelRequestParams{Instructions: "Decide.", OutputTool: &ai.ToolDefinition{
		Name: "final_result", Schema: map[string]any{"type": "object", "title": "Verdict", "properties": map[string]any{
			"risky": map[string]any{"type": "boolean", "description": "Is this risky?"},
		}, "required": []any{"risky"}},
	}, Tools: []ai.ToolDefinition{{Name: "escalate", Description: "Ask a human.", Schema: map[string]any{"type": "object"}}}}
	threshold := .9
	settings, err := openrouterdecisions.Settings{RouteThreshold: &threshold}.Build()
	if err != nil {
		t.Fatal(err)
	}
	params.Settings = settings
	f := &fake{t: t, replies: []string{riskyReply(`{
		"Verdict.risky":{"type":"noul","noul":0.9,"confidence":0.9},
		"route":{"type":"choice","choice":"Verdict","confidence":0.6,"probabilities":{"Verdict":0.6,"escalate":0.4}}
	}`, `{}`)}}
	_, err = f.model().Request(t.Context(), prompt("rm -rf /"), params)
	var unsure *openrouterdecisions.UnsureRoute
	var handOff openrouterdecisions.DecisionHandOff
	if !errors.As(err, &unsure) || !errors.As(err, &handOff) || !handOff.IsModelAPIError() ||
		!strings.Contains(err.Error(), `"liquid/d1.2" picked "Verdict" with probability 0.60`) {
		t.Fatalf("error=%v", err)
	}
	if route, probability := handOff.DecisionRoute(); route != "Verdict" || probability != .6 {
		t.Fatalf("route=%q %v", route, probability)
	}

	params.Settings = ai.ModelSettings{}
	params.Tools = []ai.ToolDefinition{{Name: "note", Description: "Leave a note.", Schema: map[string]any{
		"type": "object", "properties": map[string]any{"text": map[string]any{"type": "string"}}, "required": []any{"text"},
	}}}
	f = &fake{t: t, replies: []string{riskyReply(`{
		"Verdict.risky":{"type":"noul","noul":0.9,"confidence":0.9},
		"route":{"type":"choice","choice":"note","confidence":0.9,"probabilities":{"Verdict":0.1,"note":0.9}}
	}`, `{}`)}}
	_, err = f.model().Request(t.Context(), prompt("Note it."), params)
	var cannot *openrouterdecisions.UnfillableRoute
	if !errors.As(err, &cannot) || !cannot.IsModelAPIError() || !strings.Contains(err.Error(), "cannot fill it") {
		t.Fatalf("error=%v", err)
	}
	if route, _ := cannot.DecisionRoute(); route != "note" {
		t.Fatalf("route=%q", route)
	}
}

func TestErrors(t *testing.T) {
	model := func(roundTrip transport) *openrouterdecisions.Model {
		return openrouterdecisions.NewModel("perplexity/pplx-decider-v1.3", openrouterdecisions.WithAPIKey("key"),
			openrouterdecisions.WithHTTPClient(&http.Client{Transport: roundTrip}))
	}
	_, err := model(func(*http.Request) (*http.Response, error) {
		return reply(http.StatusNotFound,
			`{"error":{"message":"No endpoints found for perplexity/pplx-decider-v1.3.","code":404}}`), nil
	}).Request(t.Context(), prompt("rm -rf /"), riskyParams())
	var apiError *openrouterdecisions.APIError
	if !errors.As(err, &apiError) || apiError.StatusCode != http.StatusNotFound || !apiError.IsModelAPIError() ||
		!strings.Contains(err.Error(), `status 404 for "perplexity/pplx-decider-v1.3"`) {
		t.Fatalf("error=%v", err)
	}
	_, err = model(func(*http.Request) (*http.Response, error) {
		return nil, errors.New("connection reset")
	}).Request(t.Context(), prompt("rm -rf /"), riskyParams())
	var transportError *ai.ModelTransportError
	if !errors.As(err, &transportError) || transportError.Operation != "request" {
		t.Fatalf("error=%v", err)
	}
	_, err = model(func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: http.StatusOK, Body: failingBody{}}, nil
	}).Request(t.Context(), prompt("rm -rf /"), riskyParams())
	if !errors.As(err, &transportError) || transportError.Operation != "read response" {
		t.Fatalf("error=%v", err)
	}
	params := riskyParams()
	params.Settings.ExtraBody = map[string]any{"bad": func() {}}
	if _, err := model(nil).Request(t.Context(), prompt("rm -rf /"), params); err == nil ||
		!strings.Contains(err.Error(), "openrouter decisions: encode request") {
		t.Fatalf("error=%v", err)
	}
	bad := openrouterdecisions.NewModel("liquid/d1.2", openrouterdecisions.WithBaseURL("://bad"))
	if _, err := bad.Request(t.Context(), prompt("rm -rf /"), riskyParams()); err == nil ||
		!strings.HasPrefix(err.Error(), "openrouter decisions:") {
		t.Fatalf("error=%v", err)
	}
}

func TestResponseValidation(t *testing.T) {
	for name, body := range map[string]string{
		"not JSON":        `{`,
		"missing model":   `{"answers":{},"usage":{}}`,
		"missing usage":   `{"model":"m","answers":{}}`,
		"negative tokens": riskyReply(risky, `{"input_tokens":-1}`),
		"out of range":    riskyReply(`{"response":{"type":"noul","noul":2,"confidence":1}}`, `{}`),
		"unasked answer":  riskyReply(`{"other":{"type":"noul","noul":0.5,"confidence":0.5}}`, `{}`),
	} {
		t.Run(name, func(t *testing.T) {
			f := &fake{t: t, replies: []string{body}}
			_, err := f.model().Request(t.Context(), prompt("rm -rf /"), riskyParams())
			var unexpected *ai.UnexpectedModelBehaviorError
			if !errors.As(err, &unexpected) || !strings.Contains(err.Error(), "openrouter decisions: invalid response") {
				t.Fatalf("error=%v", err)
			}
		})
	}
}
