package ai

import (
	"crypto/sha256"
	"encoding/hex"
	"net/url"
	"regexp"
	"strings"
)

var (
	redactedQueryValue = regexp.MustCompile(`^REDACTED-[0-9a-f]{8}$`)
	urlScheme          = regexp.MustCompile(`^[A-Za-z][A-Za-z0-9+.-]*:`)
)

// redactProviderURL drops user info and replaces each query value with a short
// digest of its key and value, matching PydanticAI's recorded provider_url.
func redactProviderURL(raw string) string {
	if !strings.ContainsAny(raw, "@?") {
		return raw
	}
	rest, fragment, hasFragment := strings.Cut(raw, "#")
	rest, query, hasQuery := strings.Cut(rest, "?")
	prefix := urlScheme.FindString(rest)
	netloc, path := "", rest[len(prefix):]
	if afterSlashes, ok := strings.CutPrefix(path, "//"); ok {
		prefix += "//"
		netloc, path = afterSlashes, ""
		if slash := strings.Index(afterSlashes, "/"); slash >= 0 {
			netloc, path = afterSlashes[:slash], afterSlashes[slash:]
		}
	}
	if strings.Count(netloc, "[") != strings.Count(netloc, "]") {
		return "REDACTED"
	}
	if !strings.Contains(netloc, "@") && query == "" {
		return raw
	}
	if at := strings.LastIndex(netloc, "@"); at >= 0 {
		netloc = netloc[at+1:]
	}
	params := strings.Split(query, "&")
	for index, param := range params {
		key, value, hasSeparator := strings.Cut(param, "=")
		if !hasSeparator {
			key, value = "", param
		}
		if param == "" || redactedQueryValue.MatchString(value) {
			continue
		}
		sum := sha256.Sum256([]byte("pydantic-ai provider_url v1\x00" + unquotePlus(key) + "=" + unquotePlus(value)))
		value = "REDACTED-" + hex.EncodeToString(sum[:])[:8]
		if hasSeparator {
			params[index] = key + "=" + value
		} else {
			params[index] = value
		}
	}
	redacted := prefix + netloc + path
	if hasQuery && query != "" {
		redacted += "?" + strings.Join(params, "&")
	}
	if hasFragment {
		redacted += "#" + fragment
	}
	return redacted
}

func unquotePlus(value string) string {
	if unquoted, err := url.QueryUnescape(value); err == nil {
		return unquoted
	}
	return value
}
