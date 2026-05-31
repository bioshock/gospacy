package patternspec

import (
	"testing"

	"github.com/stretchr/testify/require"
)

// These tests pin the three shared token-pattern value-form parsers. The
// load-bearing invariant is the `len(d) == 1` guard in each function: a spaCy
// token-pattern value such as {"IN": [...]} must carry EXACTLY that one
// operator key. A dict with a stray second key (e.g. {"IN": [...], "LENGTH": 3})
// is malformed for these helpers and must be REJECTED — not silently treated
// as a bare IN, which would honour the IN clause while dropping the second
// constraint and produce wrong matches. That rejection path is exercised only
// indirectly via matcher/loader today; these tests cover it directly.

func TestExtractInList(t *testing.T) {
	tests := []struct {
		name   string
		in     any
		want   []string
		wantOK bool
	}{
		{"valid set", map[string]any{"IN": []any{"a", "b"}}, []string{"a", "b"}, true},
		{"empty list is valid", map[string]any{"IN": []any{}}, []string{}, true},
		{"not a map", "a", nil, false},
		{"nil", nil, nil, false},
		{"wrong operator key", map[string]any{"NOT_IN": []any{"a"}}, nil, false},
		{"extra key rejected", map[string]any{"IN": []any{"a"}, "LENGTH": 3}, nil, false},
		{"value not a list", map[string]any{"IN": "a"}, nil, false},
		{"list with non-string element", map[string]any{"IN": []any{"a", 1}}, nil, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, ok := ExtractInList(tt.in)
			require.Equal(t, tt.wantOK, ok)
			if tt.wantOK {
				require.Equal(t, tt.want, got)
			}
		})
	}
}

func TestExtractNotInList(t *testing.T) {
	tests := []struct {
		name   string
		in     any
		want   []string
		wantOK bool
	}{
		{"valid negated set", map[string]any{"NOT_IN": []any{"x", "y"}}, []string{"x", "y"}, true},
		{"empty list is valid", map[string]any{"NOT_IN": []any{}}, []string{}, true},
		{"not a map", 42, nil, false},
		{"wrong operator key", map[string]any{"IN": []any{"a"}}, nil, false},
		{"extra key rejected", map[string]any{"NOT_IN": []any{"a"}, "OP": "+"}, nil, false},
		{"value not a list", map[string]any{"NOT_IN": "a"}, nil, false},
		{"list with non-string element", map[string]any{"NOT_IN": []any{1}}, nil, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, ok := ExtractNotInList(tt.in)
			require.Equal(t, tt.wantOK, ok)
			if tt.wantOK {
				require.Equal(t, tt.want, got)
			}
		})
	}
}

func TestExtractRegexString(t *testing.T) {
	tests := []struct {
		name   string
		in     any
		want   string
		wantOK bool
	}{
		{"valid regex", map[string]any{"REGEX": "^foo$"}, "^foo$", true},
		{"empty regex is valid", map[string]any{"REGEX": ""}, "", true},
		{"not a map", "^foo$", "", false},
		{"wrong operator key", map[string]any{"IN": []any{"a"}}, "", false},
		{"extra key rejected", map[string]any{"REGEX": "x", "LENGTH": 1}, "", false},
		{"value not a string", map[string]any{"REGEX": 1}, "", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, ok := ExtractRegexString(tt.in)
			require.Equal(t, tt.wantOK, ok)
			if tt.wantOK {
				require.Equal(t, tt.want, got)
			}
		})
	}
}
