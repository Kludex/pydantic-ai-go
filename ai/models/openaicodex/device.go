package openaicodex

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"time"
)

const (
	deviceUserCodeURL     = "https://auth.openai.com/api/accounts/deviceauth/usercode"
	deviceTokenURL        = "https://auth.openai.com/api/accounts/deviceauth/token"
	deviceVerificationURI = "https://auth.openai.com/codex/device"
	deviceRedirectURI     = "https://auth.openai.com/deviceauth/callback"
	deviceMaxWait         = 15 * time.Minute
)

// ErrDeviceCodeExpired reports a device code that expired before the user approved it.
var ErrDeviceCodeExpired = errors.New("openai-codex: the device code expired before it was approved")

// DeviceAuthorization is a device-code login challenge. Show the user UserCode
// and send them to VerificationURI, then call WaitForDeviceAuthorization.
type DeviceAuthorization struct {
	DeviceAuthID    string
	UserCode        string
	VerificationURI string
	// Interval is how long to wait before each poll.
	Interval time.Duration
	// ExpiresAt is when the code stops working. Zero means the service did not say.
	ExpiresAt time.Time

	deadline time.Time
}

// String formats the challenge without exposing DeviceAuthID.
func (authorization DeviceAuthorization) String() string {
	return fmt.Sprintf(
		"DeviceAuthorization{UserCode:%q VerificationURI:%q Interval:%s}",
		authorization.UserCode, authorization.VerificationURI, authorization.Interval,
	)
}

// GoString formats the challenge without exposing DeviceAuthID.
func (authorization DeviceAuthorization) GoString() string { return authorization.String() }

type deviceUserCodeResponse struct {
	DeviceAuthID string      `json:"device_auth_id"`
	UserCode     string      `json:"user_code"`
	UserCodeAlt  string      `json:"usercode"`
	Interval     json.Number `json:"interval"`
	ExpiresAt    string      `json:"expires_at"`
}

// StartDeviceLogin requests a device code for a machine without a browser.
// The caller owns client. Redirects are never followed, so the one-time code
// stays on auth.openai.com.
func StartDeviceLogin(ctx context.Context, client *http.Client) (DeviceAuthorization, error) {
	status, raw, err := postDeviceJSON(ctx, client, deviceUserCodeURL, map[string]string{"client_id": publicClientID})
	if err != nil {
		return DeviceAuthorization{}, err
	}
	if status != http.StatusOK {
		return DeviceAuthorization{}, fmt.Errorf("openai-codex: device-code login request failed (HTTP %d)", status)
	}
	receivedAt := time.Now()
	var body deviceUserCodeResponse
	if json.Unmarshal(raw, &body) != nil {
		return DeviceAuthorization{}, errors.New("openai-codex: invalid device-code response")
	}
	if body.UserCode == "" {
		body.UserCode = body.UserCodeAlt
	}
	interval := int64(5)
	if body.Interval != "" {
		interval, err = strconv.ParseInt(body.Interval.String(), 10, 64)
	}
	if body.DeviceAuthID == "" || body.UserCode == "" || err != nil || interval <= 0 {
		return DeviceAuthorization{}, errors.New("openai-codex: invalid device-code response")
	}
	authorization := DeviceAuthorization{
		DeviceAuthID: body.DeviceAuthID, UserCode: body.UserCode, VerificationURI: deviceVerificationURI,
		Interval: time.Duration(interval) * time.Second, deadline: receivedAt.Add(deviceMaxWait),
	}
	if body.ExpiresAt != "" {
		authorization.ExpiresAt, err = parseDeviceExpiry(body.ExpiresAt)
		if err != nil {
			return DeviceAuthorization{}, errors.New("openai-codex: invalid device-code response")
		}
		if authorization.ExpiresAt.Before(authorization.deadline) {
			authorization.deadline = authorization.ExpiresAt
		}
	}
	return authorization, nil
}

func parseDeviceExpiry(value string) (time.Time, error) {
	if expiresAt, err := time.Parse(time.RFC3339Nano, value); err == nil {
		return expiresAt, nil
	}
	return time.ParseInLocation("2006-01-02T15:04:05.999999999", value, time.UTC)
}

type deviceCodeResponse struct {
	AuthorizationCode string `json:"authorization_code"`
	CodeVerifier      string `json:"code_verifier"`
}

// WaitForDeviceAuthorization polls until the user approves authorization, then
// exchanges it for credentials. It waits Interval before each poll and returns
// ErrDeviceCodeExpired once the code expires, or after 15 minutes when the
// service gave no expiry. Cancel ctx to stop waiting.
func WaitForDeviceAuthorization(
	ctx context.Context, client *http.Client, authorization DeviceAuthorization,
) (Credentials, error) {
	if authorization.deadline.IsZero() {
		return Credentials{}, errors.New("openai-codex: device authorization must come from StartDeviceLogin")
	}
	ctx, cancel := context.WithDeadlineCause(ctx, authorization.deadline, ErrDeviceCodeExpired)
	defer cancel()
	var code deviceCodeResponse
	for {
		select {
		case <-time.After(authorization.Interval):
		case <-ctx.Done():
			return Credentials{}, context.Cause(ctx)
		}
		status, raw, err := postDeviceJSON(ctx, client, deviceTokenURL, map[string]string{
			"device_auth_id": authorization.DeviceAuthID, "user_code": authorization.UserCode,
		})
		if err != nil {
			if cause := context.Cause(ctx); cause != nil {
				return Credentials{}, cause
			}
			return Credentials{}, err
		}
		if status == http.StatusForbidden || status == http.StatusNotFound {
			continue
		}
		if status != http.StatusOK {
			return Credentials{}, fmt.Errorf("openai-codex: device-code login failed (HTTP %d)", status)
		}
		if json.Unmarshal(raw, &code) != nil || code.AuthorizationCode == "" || code.CodeVerifier == "" {
			return Credentials{}, errors.New("openai-codex: invalid device-code token response")
		}
		break
	}
	response, err := postToken(context.WithoutCancel(ctx), client, map[string]string{
		"grant_type": "authorization_code", "code": code.AuthorizationCode, "code_verifier": code.CodeVerifier,
		"redirect_uri": deviceRedirectURI, "client_id": publicClientID,
	})
	if err != nil {
		return Credentials{}, err
	}
	return credentialsFromTokenResponse(response, "")
}

func postDeviceJSON(ctx context.Context, client *http.Client, url string, body map[string]string) (int, []byte, error) {
	if client == nil {
		return 0, nil, errors.New("openai-codex: OAuth HTTP client must not be nil")
	}
	payload, _ := json.Marshal(body)
	request, _ := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(payload))
	request.Header.Set("Accept", "application/json")
	request.Header.Set("Content-Type", "application/json")
	noRedirects := *client
	noRedirects.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	response, err := noRedirects.Do(request)
	if err != nil {
		return 0, nil, fmt.Errorf("openai-codex: device-code login: %w", err)
	}
	defer func() { _ = response.Body.Close() }()
	raw, err := io.ReadAll(io.LimitReader(response.Body, 1<<20))
	if err != nil {
		return 0, nil, fmt.Errorf("openai-codex: device-code login: %w", err)
	}
	return response.StatusCode, raw, nil
}
