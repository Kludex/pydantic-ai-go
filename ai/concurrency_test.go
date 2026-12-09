package ai_test

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	ai "github.com/Kludex/pydantic-ai-go/ai"
	"github.com/Kludex/pydantic-ai-go/ai/models/fakes"
)

func twoToolModel(t *testing.T, names ...string) *fakes.FunctionModel {
	t.Helper()
	return fakes.NewFunctionModel(func(_ context.Context, msgs []ai.ModelMessage, _ ai.ModelRequestParams) (*ai.ModelResponse, error) {
		if len(msgs) == 1 {
			parts := make([]ai.ResponsePart, 0, len(names))
			for _, name := range names {
				parts = append(parts, ai.ToolCallPart{ToolName: name, Args: json.RawMessage(`{}`), ToolCallID: "call_" + name})
			}
			return &ai.ModelResponse{Parts: parts}, nil
		}
		return &ai.ModelResponse{Parts: []ai.ResponsePart{ai.TextPart{Content: "done"}}}, nil
	})
}

func TestIndependentToolCallsRunConcurrently(t *testing.T) {
	model := twoToolModel(t, "first", "second")
	agent := ai.NewAgent[deps, string](model)
	var started atomic.Int32
	bothStarted := make(chan struct{})
	tool := func(ctx context.Context, _ struct{}) (string, error) {
		if started.Add(1) == 2 {
			close(bothStarted)
		}
		select {
		case <-bothStarted:
			return "ok", nil
		case <-ctx.Done():
			return "", ctx.Err()
		}
	}
	ai.AddSimpleTool(agent, "first", tool)
	ai.AddSimpleTool(agent, "second", tool)

	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	if _, err := agent.Run(ctx, "go", deps{}); err != nil {
		t.Fatal(err)
	}
	if started.Load() != 2 {
		t.Fatalf("expected both tools to start, got %d", started.Load())
	}
}

func TestConcurrentToolResultsPreserveModelOrder(t *testing.T) {
	var returned []string
	model := fakes.NewFunctionModel(func(_ context.Context, msgs []ai.ModelMessage, _ ai.ModelRequestParams) (*ai.ModelResponse, error) {
		if len(msgs) == 1 {
			return &ai.ModelResponse{Parts: []ai.ResponsePart{
				ai.ToolCallPart{ToolName: "first", Args: json.RawMessage(`{}`), ToolCallID: "c1"},
				ai.ToolCallPart{ToolName: "second", Args: json.RawMessage(`{}`), ToolCallID: "c2"},
			}}, nil
		}
		request := msgs[len(msgs)-1].(ai.ModelRequest)
		for _, part := range request.Parts {
			returned = append(returned, part.(ai.ToolReturnPart).ToolName)
		}
		return &ai.ModelResponse{Parts: []ai.ResponsePart{ai.TextPart{Content: "done"}}}, nil
	})
	agent := ai.NewAgent[deps, string](model)
	secondDone := make(chan struct{})
	ai.AddSimpleTool(agent, "first", func(ctx context.Context, _ struct{}) (string, error) {
		select {
		case <-secondDone:
			return "first", nil
		case <-ctx.Done():
			return "", ctx.Err()
		}
	})
	ai.AddSimpleTool(agent, "second", func(context.Context, struct{}) (string, error) {
		close(secondDone)
		return "second", nil
	})

	if _, err := agent.Run(t.Context(), "go", deps{}); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(returned, []string{"first", "second"}) {
		t.Fatalf("unexpected result order %v", returned)
	}
}

func TestSequentialToolCreatesBarrier(t *testing.T) {
	model := twoToolModel(t, "before", "barrier", "after")
	agent := ai.NewAgent[deps, string](model)
	var mu sync.Mutex
	var events []string
	record := func(event string) {
		mu.Lock()
		defer mu.Unlock()
		events = append(events, event)
	}
	ai.AddSimpleTool(agent, "before", func(context.Context, struct{}) (string, error) {
		record("before")
		return "", nil
	})
	ai.AddSimpleTool(agent, "barrier", func(context.Context, struct{}) (string, error) {
		record("barrier")
		return "", nil
	}, ai.WithSequential())
	ai.AddSimpleTool(agent, "after", func(context.Context, struct{}) (string, error) {
		record("after")
		return "", nil
	})

	if _, err := agent.Run(t.Context(), "go", deps{}); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(events, []string{"before", "barrier", "after"}) {
		t.Fatalf("unexpected execution order %v", events)
	}
}

func TestAgentWideSequentialToolExecution(t *testing.T) {
	model := twoToolModel(t, "first", "second")
	agent := ai.NewAgent[deps, string](model, ai.WithSequentialToolExecution())
	var mu sync.Mutex
	var events []string
	tool := func(name string) func(context.Context, struct{}) (string, error) {
		return func(context.Context, struct{}) (string, error) {
			mu.Lock()
			defer mu.Unlock()
			events = append(events, name)
			return "", nil
		}
	}
	ai.AddSimpleTool(agent, "first", tool("first"))
	ai.AddSimpleTool(agent, "second", tool("second"))
	if _, err := agent.Run(t.Context(), "go", deps{}); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(events, []string{"first", "second"}) {
		t.Fatalf("unexpected execution order %v", events)
	}
}

func TestToolCallContextIsIsolated(t *testing.T) {
	model := twoToolModel(t, "first", "second")
	agent := ai.NewAgent[deps, string](model)
	ids := make(chan string, 2)
	tool := func(_ context.Context, rc *ai.RunContext[deps], _ struct{}) (string, error) {
		ids <- rc.ToolCallID
		return "", nil
	}
	ai.AddTool(agent, "first", tool)
	ai.AddTool(agent, "second", tool)
	if _, err := agent.Run(t.Context(), "go", deps{}); err != nil {
		t.Fatal(err)
	}
	close(ids)
	got := make([]string, 0, 2)
	for id := range ids {
		got = append(got, id)
	}
	slices.Sort(got)
	if !slices.Equal(got, []string{"call_first", "call_second"}) {
		t.Fatalf("tool call IDs leaked between contexts: %v", got)
	}
}

func TestErrorBeforeSequentialBarrierStopsExecution(t *testing.T) {
	model := twoToolModel(t, "fails", "peer", "barrier")
	agent := ai.NewAgent[deps, string](model)
	boom := errors.New("boom")
	ai.AddSimpleTool(agent, "fails", func(context.Context, struct{}) (string, error) {
		return "", boom
	})
	ai.AddSimpleTool(agent, "peer", func(context.Context, struct{}) (string, error) {
		return "", nil
	})
	barrierRan := false
	ai.AddSimpleTool(agent, "barrier", func(context.Context, struct{}) (string, error) {
		barrierRan = true
		return "", nil
	}, ai.WithSequential())

	_, err := agent.Run(t.Context(), "go", deps{})
	if !errors.Is(err, boom) {
		t.Fatalf("expected tool error, got %v", err)
	}
	if barrierRan {
		t.Fatal("sequential barrier ran after an earlier call failed")
	}
}

func TestToolErrorCancelsConcurrentCalls(t *testing.T) {
	model := twoToolModel(t, "fails", "waits")
	agent := ai.NewAgent[deps, string](model)
	boom := errors.New("boom")
	ai.AddSimpleTool(agent, "fails", func(context.Context, struct{}) (string, error) {
		return "", boom
	})
	cancelled := make(chan struct{})
	ai.AddSimpleTool(agent, "waits", func(ctx context.Context, _ struct{}) (string, error) {
		<-ctx.Done()
		close(cancelled)
		return "", ctx.Err()
	})

	_, err := agent.Run(t.Context(), "go", deps{})
	if !errors.Is(err, boom) {
		t.Fatalf("expected tool error, got %v", err)
	}
	select {
	case <-cancelled:
	default:
		t.Fatal("concurrent tool did not observe cancellation")
	}
}

type peakTracker struct {
	mu           sync.Mutex
	active, peak int
}

func (tracker *peakTracker) enter() {
	tracker.mu.Lock()
	tracker.active++
	tracker.peak = max(tracker.peak, tracker.active)
	tracker.mu.Unlock()
	time.Sleep(10 * time.Millisecond)
	tracker.mu.Lock()
	tracker.active--
	tracker.mu.Unlock()
}

func TestMaxToolConcurrencyCapsConcurrentCalls(t *testing.T) {
	names := []string{"a", "b", "c", "d", "e", "f"}
	for name, test := range map[string]struct {
		options []ai.Option
		peak    int
	}{
		"unlimited":     {peak: 6},
		"limited":       {options: []ai.Option{ai.WithMaxToolConcurrency(2)}, peak: 2},
		"sequential":    {options: []ai.Option{ai.WithMaxToolConcurrency(2), ai.WithSequentialToolExecution()}, peak: 1},
		"gate removed":  {options: []ai.Option{ai.WithMaxToolConcurrency(2), ai.WithToolConcurrencyGate(nil)}, peak: 6},
		"gate replaced": {options: []ai.Option{ai.WithMaxToolConcurrency(2), ai.WithToolConcurrencyGate(ai.NewConcurrencyLimiter(3))}, peak: 3},
	} {
		t.Run(name, func(t *testing.T) {
			agent := ai.NewAgent[deps, string](twoToolModel(t, names...), test.options...)
			tracker := &peakTracker{}
			for _, name := range names {
				ai.AddSimpleTool(agent, name, func(context.Context, struct{}) (string, error) {
					tracker.enter()
					return "ok", nil
				})
			}
			if _, err := agent.Run(t.Context(), "go", deps{}); err != nil {
				t.Fatal(err)
			}
			if tracker.peak != test.peak {
				t.Fatalf("peak = %d, want %d", tracker.peak, test.peak)
			}
		})
	}
}

func TestMaxToolConcurrencyIsPerRunAndGateIsShared(t *testing.T) {
	for name, test := range map[string]struct {
		option ai.Option
		peak   int32
	}{
		"per run": {option: ai.WithMaxToolConcurrency(2), peak: 4},
		"shared":  {option: ai.WithToolConcurrencyGate(ai.NewConcurrencyLimiter(2)), peak: 2},
	} {
		t.Run(name, func(t *testing.T) {
			agent := ai.NewAgent[deps, string](twoToolModel(t, "a", "b", "c"), test.option)
			var active, peak atomic.Int32
			saturated := make(chan struct{})
			var saturate sync.Once
			release := make(chan struct{})
			for _, name := range []string{"a", "b", "c"} {
				ai.AddSimpleTool(agent, name, func(context.Context, struct{}) (string, error) {
					now := active.Add(1)
					defer active.Add(-1)
					for {
						current := peak.Load()
						if now <= current || peak.CompareAndSwap(current, now) {
							break
						}
					}
					if now == test.peak {
						saturate.Do(func() { close(saturated) })
					}
					<-release
					return "ok", nil
				})
			}
			var wg sync.WaitGroup
			for range 2 {
				wg.Go(func() {
					if _, err := agent.Run(t.Context(), "go", deps{}); err != nil {
						t.Error(err)
					}
				})
			}
			<-saturated
			time.Sleep(20 * time.Millisecond)
			close(release)
			wg.Wait()
			if peak.Load() != test.peak {
				t.Fatalf("peak = %d, want %d", peak.Load(), test.peak)
			}
		})
	}
}

type recordingGate struct {
	*ai.ConcurrencyLimiter
	mu      sync.Mutex
	sources []string
}

func (gate *recordingGate) Acquire(ctx context.Context, source string) error {
	gate.mu.Lock()
	gate.sources = append(gate.sources, source)
	gate.mu.Unlock()
	return gate.ConcurrencyLimiter.Acquire(ctx, source)
}

func TestToolConcurrencyGateSeesOutputAndUnknownTools(t *testing.T) {
	for _, strategy := range []ai.EndStrategy{ai.EndStrategyEarly, ai.EndStrategyGraceful, ai.EndStrategyExhaustive} {
		t.Run(string(strategy), func(t *testing.T) {
			model := fakes.NewFunctionModel(func(_ context.Context, msgs []ai.ModelMessage, _ ai.ModelRequestParams) (*ai.ModelResponse, error) {
				if len(msgs) == 1 {
					return &ai.ModelResponse{Parts: []ai.ResponsePart{strategyCall("made_up_tool", "c1", `{}`)}}, nil
				}
				return &ai.ModelResponse{Parts: []ai.ResponsePart{strategyCall("final_result", "c2", `{"value":1}`)}}, nil
			})
			gate := &recordingGate{ConcurrencyLimiter: ai.NewConcurrencyLimiter(1)}
			agent := ai.NewAgent[deps, strategyOutput](model, ai.WithEndStrategy(strategy), ai.WithToolConcurrencyGate(gate))
			result, err := agent.Run(t.Context(), "go", deps{})
			if err != nil || result.Output.Value != 1 {
				t.Fatalf("result = %+v, %v", result, err)
			}
			if !slices.Equal(gate.sources, []string{"tool:unknown", "tool:final_result"}) {
				t.Fatalf("sources = %v", gate.sources)
			}
		})
	}
}

func TestMaxToolConcurrencyQueueLimitFailsTheRun(t *testing.T) {
	gate := ai.NewConcurrencyLimiter(1, ai.WithMaxQueued(0))
	if err := gate.Acquire(t.Context(), "holder"); err != nil {
		t.Fatal(err)
	}
	defer gate.Release()
	agent := ai.NewAgent[deps, string](twoToolModel(t, "a"), ai.WithToolConcurrencyGate(gate))
	ai.AddSimpleTool(agent, "a", func(context.Context, struct{}) (string, error) { return "ok", nil })
	_, err := agent.Run(t.Context(), "go", deps{})
	if !errors.Is(err, ai.ErrConcurrencyLimitExceeded) {
		t.Fatalf("err = %v, want ErrConcurrencyLimitExceeded", err)
	}
}

func TestMaxToolConcurrencyRejectsInvalidLimit(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("expected panic")
		}
	}()
	ai.WithMaxToolConcurrency(0)
}
