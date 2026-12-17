package toolcallid

import (
	"crypto/sha256"
	"math/big"
	"strconv"
	"strings"
)

const (
	// Alphabet is the base62 character set used for hashed tool call IDs.
	Alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
	// RestrictedAlphabet is the character set permitted by APIs such as Anthropic Messages.
	RestrictedAlphabet = Alphabet + "_-"
	// DefaultHashLength is the length of hashes used when only characters are restricted.
	DefaultHashLength = 24
)

// Fits reports whether id satisfies length (when positive) or RestrictedAlphabet (when restricted).
func Fits(id string, length int, restricted bool) bool {
	if length > 0 {
		return len(id) == length && strings.Trim(id, Alphabet) == ""
	}
	return !restricted || len(id) > 0 && strings.Trim(id, RestrictedAlphabet) == ""
}

// Hash returns the low-order length base62 digits of the SHA-256 digest of id.
func Hash(id string, length int) string {
	sum := sha256.Sum256([]byte(id))
	number, base, remainder := new(big.Int).SetBytes(sum[:]), big.NewInt(62), new(big.Int)
	digits := make([]byte, length)
	for index := range digits {
		number.DivMod(number, base, remainder)
		digits[index] = Alphabet[remainder.Int64()]
	}
	return string(digits)
}

// Mapper assigns stable, collision-free replacement IDs in history order.
type Mapper struct {
	length       int
	restricted   bool
	hashLength   int
	replacements map[string]string
	taken        map[string]struct{}
}

// NewMapper creates a Mapper for the given length and character restriction.
func NewMapper(length int, restricted bool) *Mapper {
	hashLength := length
	if hashLength == 0 {
		hashLength = DefaultHashLength
	}
	return &Mapper{
		length:       length,
		restricted:   restricted,
		hashLength:   hashLength,
		replacements: make(map[string]string),
		taken:        make(map[string]struct{}),
	}
}

// Fit returns the stable replacement ID for id, or ok == false if no distinct ID remains.
func (m *Mapper) Fit(id string) (string, bool) {
	if replacement, ok := m.replacements[id]; ok {
		return replacement, true
	}
	if m.length > 0 && !m.hasCapacity() {
		return "", false
	}
	replacement := id
	if !Fits(id, m.length, m.restricted) {
		replacement = Hash(id, m.hashLength)
	}
	for attempt := 1; ; attempt++ {
		if _, used := m.taken[replacement]; !used {
			break
		}
		replacement = Hash(id+"#"+strconv.Itoa(attempt), m.hashLength)
	}
	m.replacements[id] = replacement
	m.taken[replacement] = struct{}{}
	return replacement, true
}

func (m *Mapper) hasCapacity() bool {
	// 62^11 exceeds math.MaxInt64, so only small lengths can exhaust len(taken).
	if m.length >= 11 {
		return true
	}
	capacity := 1
	for range m.length {
		capacity *= 62
	}
	return len(m.taken) < capacity
}
