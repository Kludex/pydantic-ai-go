package ai

import (
	"crypto/sha1"
	"encoding/hex"
	"errors"
	"fmt"
	"net/url"
)

var errCannotInferMediaType = errors.New("cannot infer media type")

func resolveURLMediaType(rawURL, explicit, kind string) (string, error) {
	if explicit != "" {
		return explicit, nil
	}
	parsed, err := url.Parse(rawURL)
	if err != nil {
		return "", fmt.Errorf("ai: parse %s URL: %w", kind, err)
	}
	mediaType := inferMediaType(parsed.Path)
	if mediaType == "" {
		return "", fmt.Errorf("ai: %w from %s URL %q", errCannotInferMediaType, kind, rawURL)
	}
	return mediaType, nil
}

func resolveContentIdentifier(explicit string, content []byte) string {
	if explicit != "" {
		return explicit
	}
	digest := sha1.Sum(content)
	return hex.EncodeToString(digest[:])[:6]
}
