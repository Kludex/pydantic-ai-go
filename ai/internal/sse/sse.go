// Package sse streams events while keeping a quiet connection alive.
package sse

import (
	"iter"
	"time"
)

// DefaultKeepalive is how long a stream may stay quiet before a keepalive comment.
const DefaultKeepalive = 15 * time.Second

// Keepalive is the comment a quiet stream sends so proxies and load balancers keep the connection open.
const Keepalive = ": keepalive\n\n"

type item[T any] struct {
	value T
	err   error
}

// Pump calls write for each event of events until it returns false. When interval is positive and
// no event arrived for that long, it calls quiet instead. It returns after events has stopped.
func Pump[T any](
	events iter.Seq2[T, error], interval time.Duration, write func(T, error) bool, quiet func() bool,
) {
	if interval <= 0 {
		for value, err := range events {
			if !write(value, err) {
				return
			}
		}
		return
	}
	items := make(chan item[T])
	next := make(chan bool)
	var recovered any
	go func() {
		defer close(items)
		defer func() { recovered = recover() }()
		for value, err := range events {
			items <- item[T]{value, err}
			if !<-next {
				return
			}
		}
	}()
	timer := time.NewTimer(interval)
	defer timer.Stop()
	for running := true; running; {
		select {
		case received, ok := <-items:
			if !ok {
				running = false
				break
			}
			running = write(received.value, received.err)
			next <- running
			timer.Reset(interval)
		case <-timer.C:
			running = quiet()
			timer.Reset(interval)
		}
	}
	for range items {
		next <- false
	}
	if recovered != nil { // pragma: no cover - re-raises a panic from the event source on the caller's goroutine.
		panic(recovered)
	}
}
