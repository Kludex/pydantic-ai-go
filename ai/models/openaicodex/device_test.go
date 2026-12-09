package openaicodex_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Kludex/pydantic-ai-go/ai/models/openaicodex"
	"gopkg.in/dnaeon/go-vcr.v4/pkg/cassette"
	"gopkg.in/dnaeon/go-vcr.v4/pkg/recorder"
)

const (
	userCodeURL    = "https://auth.openai.com/api/accounts/deviceauth/usercode"
	deviceTokenURL = "https://auth.openai.com/api/accounts/deviceauth/token"
	userCode       = `{"device_auth_id":"secret-device-auth-id","user_code":"ABCD-EFGH","interval":"1"}`
	approved       = `{"authorization_code":"secret-code","code_challenge":"challenge","code_verifier":"secret-verifier"}`
)

func scrubDeviceCodes(body string) string {
	var data map[string]any
	if json.Unmarshal([]byte(body), &data) != nil {
		return body
	}
	for _, key := range []string{"device_auth_id", "user_code", "authorization_code", "code_verifier", "code_challenge"} {
		if _, ok := data[key]; ok {
			data[key] = "scrubbed"
		}
	}
	if _, ok := data["expires_at"]; ok {
		data["expires_at"] = "2099-01-01T00:00:00+00:00"
	}
	scrubbed, _ := json.Marshal(data)
	return string(scrubbed)
}

func TestStartDeviceLoginAgainstOpenAI(t *testing.T) {
	mode := recorder.ModeReplayOnly
	if os.Getenv("RECORD_OPENAI_CODEX_DEVICE") != "" {
		mode = recorder.ModeRecordOnce
	}
	recording, err := recorder.New("testdata/device_start",
		recorder.WithMode(mode),
		recorder.WithHook(func(interaction *cassette.Interaction) error {
			interaction.Request.Body = scrubDeviceCodes(interaction.Request.Body)
			interaction.Response.Body = scrubDeviceCodes(interaction.Response.Body)
			delete(interaction.Response.Headers, "Set-Cookie")
			return nil
		}, recorder.AfterCaptureHook),
		recorder.WithMatcher(cassette.MatcherFunc(func(request *http.Request, interaction cassette.Request) bool {
			return request.Method == interaction.Method && request.URL.String() == interaction.URL
		})),
	)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := recording.Stop(); err != nil {
			t.Error(err)
		}
	})
	authorization, err := openaicodex.StartDeviceLogin(t.Context(), recording.GetDefaultClient())
	if err != nil {
		t.Fatal(err)
	}
	if authorization.DeviceAuthID == "" || authorization.UserCode == "" || authorization.Interval <= 0 ||
		authorization.VerificationURI != "https://auth.openai.com/codex/device" {
		t.Fatalf("unexpected authorization: %#v", authorization)
	}
}

type deviceServer struct {
	mu       sync.Mutex
	requests []*http.Request
	bodies   []string
	handle   func(*http.Request) *http.Response
}

func (server *deviceServer) client() *http.Client {
	return &http.Client{Transport: roundTripFunc(func(request *http.Request) (*http.Response, error) {
		body, _ := io.ReadAll(request.Body)
		server.mu.Lock()
		server.requests = append(server.requests, request)
		server.bodies = append(server.bodies, string(body))
		server.mu.Unlock()
		return server.handle(request), nil
	})}
}

func TestDeviceLoginExchangesApprovedCode(t *testing.T) {
	polls := 0
	server := &deviceServer{handle: func(request *http.Request) *http.Response {
		switch request.URL.String() {
		case userCodeURL:
			return response(http.StatusOK, userCode)
		case deviceTokenURL:
			polls++
			if polls == 1 {
				return response(http.StatusForbidden, `{"error":{"code":"deviceauth_authorization_pending"}}`)
			}
			return response(http.StatusOK, approved)
		}
		return response(http.StatusOK, `{"access_token":"access-new","refresh_token":"refresh-2","account_id":"acc-9"}`)
	}}
	client := server.client()
	authorization, err := openaicodex.StartDeviceLogin(t.Context(), client)
	if err != nil {
		t.Fatal(err)
	}
	if authorization.UserCode != "ABCD-EFGH" || authorization.DeviceAuthID != "secret-device-auth-id" ||
		authorization.Interval != time.Second || !authorization.ExpiresAt.IsZero() {
		t.Fatalf("unexpected authorization: %#v", authorization)
	}
	if text := fmt.Sprint(authorization) + fmt.Sprintf("%#v", authorization); strings.Contains(text, "secret") {
		t.Fatalf("authorization leaked its device id: %s", text)
	}
	credentials, err := openaicodex.WaitForDeviceAuthorization(t.Context(), client, authorization)
	if err != nil {
		t.Fatal(err)
	}
	if credentials.AccessToken != "access-new" || credentials.RefreshToken != "refresh-2" || credentials.AccountID != "acc-9" {
		t.Fatalf("unexpected credentials: %#v", credentials)
	}
	if server.bodies[0] != `{"client_id":"app_EMoamEEZ73f0CkXaXp7hrann"}` ||
		server.bodies[1] != `{"device_auth_id":"secret-device-auth-id","user_code":"ABCD-EFGH"}` ||
		server.requests[0].Header.Get("Content-Type") != "application/json" {
		t.Fatalf("unexpected device requests: %v", server.bodies)
	}
	form, _ := url.ParseQuery(server.bodies[len(server.bodies)-1])
	if form.Get("grant_type") != "authorization_code" || form.Get("code") != "secret-code" ||
		form.Get("code_verifier") != "secret-verifier" ||
		form.Get("redirect_uri") != "https://auth.openai.com/deviceauth/callback" ||
		form.Get("client_id") != "app_EMoamEEZ73f0CkXaXp7hrann" {
		t.Fatalf("unexpected token exchange: %v", form)
	}
}

func TestDeviceLoginAcceptsUsercodeAliasAndNaiveExpiry(t *testing.T) {
	server := &deviceServer{handle: func(*http.Request) *http.Response {
		return response(http.StatusOK, `{"device_auth_id":"id","usercode":"WXYZ","interval":3,"expires_at":"2099-01-01T00:00:00"}`)
	}}
	authorization, err := openaicodex.StartDeviceLogin(t.Context(), server.client())
	if err != nil {
		t.Fatal(err)
	}
	if authorization.UserCode != "WXYZ" || authorization.Interval != 3*time.Second ||
		!authorization.ExpiresAt.Equal(time.Date(2099, 1, 1, 0, 0, 0, 0, time.UTC)) {
		t.Fatalf("unexpected authorization: %#v", authorization)
	}
}

func TestDeviceLoginExpiredCode(t *testing.T) {
	server := &deviceServer{handle: func(request *http.Request) *http.Response {
		if request.URL.String() == userCodeURL {
			return response(http.StatusOK, `{"device_auth_id":"id","user_code":"code","expires_at":"2000-01-01T00:00:00Z"}`)
		}
		t.Error("polled an expired code")
		return response(http.StatusForbidden, "")
	}}
	client := server.client()
	authorization, err := openaicodex.StartDeviceLogin(t.Context(), client)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := openaicodex.WaitForDeviceAuthorization(t.Context(), client, authorization); !errors.Is(err, openaicodex.ErrDeviceCodeExpired) {
		t.Fatalf("err = %v, want ErrDeviceCodeExpired", err)
	}
	if _, err := openaicodex.WaitForDeviceAuthorization(t.Context(), client, openaicodex.DeviceAuthorization{}); err == nil {
		t.Fatal("hand-built authorization succeeded")
	}
}

func TestDeviceLoginFailures(t *testing.T) {
	redirect := func() *http.Response {
		return &http.Response{
			StatusCode: http.StatusFound, Header: http.Header{"Location": {"https://other.example/"}},
			Body: io.NopCloser(strings.NewReader("secret-body")),
		}
	}
	for name, test := range map[string]struct {
		start, poll *http.Response
		err         string
	}{
		"start status":   {start: response(http.StatusInternalServerError, ""), err: "request failed (HTTP 500)"},
		"start redirect": {start: redirect(), err: "request failed (HTTP 302)"},
		"start invalid":  {start: response(http.StatusOK, `{"unexpected":true}`), err: "invalid device-code response"},
		"start not JSON": {start: response(http.StatusOK, `nope`), err: "invalid device-code response"},
		"start interval": {start: response(http.StatusOK, `{"device_auth_id":"id","user_code":"c","interval":"x"}`), err: "invalid device-code response"},
		"start expiry":   {start: response(http.StatusOK, `{"device_auth_id":"id","user_code":"c","expires_at":"soon"}`), err: "invalid device-code response"},
		"poll status":    {start: response(http.StatusOK, userCode), poll: response(http.StatusTooManyRequests, ""), err: "login failed (HTTP 429)"},
		"poll redirect":  {start: response(http.StatusOK, userCode), poll: redirect(), err: "login failed (HTTP 302)"},
		"poll invalid":   {start: response(http.StatusOK, userCode), poll: response(http.StatusOK, `{"authorization_code":"x"}`), err: "invalid device-code token response"},
		"exchange":       {start: response(http.StatusOK, userCode), poll: response(http.StatusOK, approved), err: "invalid_grant"},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			server := &deviceServer{handle: func(request *http.Request) *http.Response {
				switch request.URL.String() {
				case userCodeURL:
					return test.start
				case deviceTokenURL:
					return test.poll
				}
				return response(http.StatusBadRequest, `{"error":"invalid_grant"}`)
			}}
			client := server.client()
			authorization, err := openaicodex.StartDeviceLogin(t.Context(), client)
			if err == nil {
				_, err = openaicodex.WaitForDeviceAuthorization(t.Context(), client, authorization)
			}
			if err == nil || !strings.Contains(err.Error(), test.err) || strings.Contains(err.Error(), "secret-body") {
				t.Fatalf("err = %v, want %q", err, test.err)
			}
			for _, request := range server.requests {
				if request.URL.Host != "auth.openai.com" {
					t.Fatalf("followed a redirect to %s", request.URL)
				}
			}
		})
	}
}

func TestDeviceLoginTransportErrorsAndCancellation(t *testing.T) {
	failing := &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
		return nil, errors.New("offline")
	})}
	if _, err := openaicodex.StartDeviceLogin(t.Context(), failing); err == nil || !strings.Contains(err.Error(), "offline") {
		t.Fatalf("err = %v", err)
	}
	if _, err := openaicodex.StartDeviceLogin(t.Context(), nil); err == nil {
		t.Fatal("nil client succeeded")
	}
	brokenBody := &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(failingReader{})}, nil
	})}
	if _, err := openaicodex.StartDeviceLogin(t.Context(), brokenBody); err == nil {
		t.Fatal("unreadable body succeeded")
	}

	polls := 0
	pending := &deviceServer{handle: func(request *http.Request) *http.Response {
		if request.URL.String() == userCodeURL {
			return response(http.StatusOK, userCode)
		}
		polls++
		if polls == 1 {
			return response(http.StatusNotFound, "")
		}
		return nil
	}}
	client := pending.client()
	authorization, err := openaicodex.StartDeviceLogin(t.Context(), client)
	if err != nil {
		t.Fatal(err)
	}
	transportFailure := &http.Client{Transport: roundTripFunc(func(request *http.Request) (*http.Response, error) {
		if response := pending.handle(request); response != nil {
			return response, nil
		}
		return nil, errors.New("offline")
	})}
	if _, err := openaicodex.WaitForDeviceAuthorization(t.Context(), transportFailure, authorization); err == nil ||
		!strings.Contains(err.Error(), "offline") {
		t.Fatalf("err = %v", err)
	}

	expiring := &deviceServer{handle: func(*http.Request) *http.Response {
		return response(http.StatusOK, `{"device_auth_id":"id","user_code":"code","interval":1,"expires_at":"`+
			time.Now().Add(1500*time.Millisecond).UTC().Format(time.RFC3339Nano)+`"}`)
	}}
	expiringAuthorization, err := openaicodex.StartDeviceLogin(t.Context(), expiring.client())
	if err != nil {
		t.Fatal(err)
	}
	hanging := &http.Client{Transport: roundTripFunc(func(request *http.Request) (*http.Response, error) {
		<-request.Context().Done()
		return nil, request.Context().Err()
	})}
	if _, err := openaicodex.WaitForDeviceAuthorization(t.Context(), hanging, expiringAuthorization); !errors.Is(err, openaicodex.ErrDeviceCodeExpired) {
		t.Fatalf("err = %v, want ErrDeviceCodeExpired", err)
	}

	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := openaicodex.WaitForDeviceAuthorization(ctx, client, authorization); !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
}

type failingReader struct{}

func (failingReader) Read([]byte) (int, error) { return 0, errors.New("broken body") }
