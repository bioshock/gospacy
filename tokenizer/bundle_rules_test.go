package tokenizer

import (
	"encoding/base64"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"
)

// pythonWrittenTokenizer is the file spaCy 3.8.21 wrote with
// Tokenizer.to_disk for this hand-made tokenizer (base64):
//
//	prefix_search  (?u)^\(|^\"|^\$|^\w\)
//	suffix_search  \)$|\"$|\.$|,$|(?<=\d)km$
//	infix_finditer (?<=\w)-(?=\w)|(?<=[a-z])(?=[A-Z])|\.\.\.
//	token_match    ^\d+:\d+$
//	url_match      (?u)^https?://\S+$
//	exceptions     don't -> do + n't (NORM not), U.S., :), a.
const pythonWrittenTokenizer = "" +
	"iKV2b2NhYsUB7YOnc3RyaW5nc9oBbVsiXHQiLCJcbiIsIiAiLCIgICIsIlwiIiwiJCIsIigiLCIpIiwiLCIsIi0i" +
	"LCIteCIsIi4iLCIuLi4iLCIuLi5zdGFydCIsIjEwOjMwIiwiMTI6MDAiLCI1IiwiOiIsIjopIiwiQ2FzZSIsIkhl" +
	"IiwiVS5TIiwiVS5TLiIsImEiLCJhLiIsImFfYiIsImFuZCIsImF0IiwiYikiLCJjIiwiY2FtZWwiLCJkbyIsImVu" +
	"ZCIsImdvIiwiaHR0cHM6Ly9leGFtcGxlLmNvbS9hLWIoYyIsImttIiwia25vd24iLCJtaWQiLCJtb3JlIiwibid0" +
	"IiwibmV3bGluZSIsIm5vdCIsIm9rIiwicnVuIiwic2FpZCIsInNlZSIsInNwYWNlcyIsInRoZSIsInRvIiwidHdp" +
	"Y2UiLCJ0d28iLCJ3ZWxsIiwid29yZHMiLCJ4LSIsIlx1MDBiMiIsIlx1MDBiZCIsIlx1MDBlOSJdp3ZlY3RvcnPE" +
	"X4Ona2V5MnJvd8QBgKd2ZWN0b3JzxCqFxAJuZMPEBHR5cGWjPGY0xARraW5kxADEBXNoYXBlkgAAxARkYXRhxACr" +
	"dmVjdG9ycy5jZmeyeyJtb2RlIjoiZGVmYXVsdCJ9p2xvb2t1cHPEAYCtcHJlZml4X3NlYXJjaLUoP3UpXlwofF5c" +
	"InxeXCR8Xlx3XCmtc3VmZml4X3NlYXJjaLlcKSR8XCIkfFwuJHwsJHwoPzw9XGQpa20krmluZml4X2ZpbmRpdGVy" +
	"2SkoPzw9XHcpLSg/PVx3KXwoPzw9W2Etel0pKD89W0EtWl0pfFwuXC5cLqt0b2tlbl9tYXRjaKleXGQrOlxkKySp" +
	"dXJsX21hdGNosig/dSleaHR0cHM/Oi8vXFMrJKpleGNlcHRpb25zhKI6KZGBQaI6KaRVLlMukYFBpFUuUy6iYS6R" +
	"gUGiYS6lZG9uJ3SSgUGiZG+CQaNuJ3RDo25vdLFmYXN0ZXJfaGV1cmlzdGljc8M="

type serTok struct {
	orth string
	idx  int
	ws   bool
	norm string // NORM set by a special case, "" otherwise
}

// The expected tokens are what the same Python tokenizer printed for each
// text. Between them the texts reach every branch of the affix loop: a
// special case found only after prefixes and suffixes are peeled, a special
// case that stops the loop, a URL, a token match, an infix at the start (kept
// in the token), an empty-width infix, a suffix behind a look-behind, and \w
// on characters where regexp2's own \w disagrees with Python's.
func TestSerializedRules_PythonWrittenFile(t *testing.T) {
	data, err := base64.StdEncoding.DecodeString(pythonWrittenTokenizer)
	require.NoError(t, err)

	path := filepath.Join(t.TempDir(), "tokenizer")
	require.NoError(t, os.WriteFile(path, data, 0o600))
	rules, err := LoadRules(path)
	require.NoError(t, err)
	tk := New(rules)

	cases := []struct {
		text string
		want []serTok
	}{
		{"He said (\"don't go\") to the U.S., twice.", []serTok{
			{"He", 0, true, ""},
			{"said", 3, true, ""},
			{"(", 8, false, ""},
			{"\"", 9, false, ""},
			{"do", 10, false, ""},
			{"n't", 12, true, "not"},
			{"go", 16, false, ""},
			{"\"", 18, false, ""},
			{")", 19, true, ""},
			{"to", 21, true, ""},
			{"the", 24, true, ""},
			{"U.S.", 28, false, ""},
			{",", 32, true, ""},
			{"twice", 34, false, ""},
			{".", 39, false, ""},
		}},
		{"well-known camelCase words...and more", []serTok{
			{"well", 0, false, ""},
			{"-", 4, false, ""},
			{"known", 5, true, ""},
			{"camel", 11, false, ""},
			{"Case", 16, true, ""},
			{"words", 21, false, ""},
			{"...", 26, false, ""},
			{"and", 29, true, ""},
			{"more", 33, false, ""},
		}},
		{"see https://example.com/a-b(c), ok", []serTok{
			{"see", 0, true, ""},
			{"https://example.com/a-b(c", 4, false, ""},
			{")", 29, false, ""},
			{",", 30, true, ""},
			{"ok", 32, false, ""},
		}},
		{"at 10:30, run 5km. (a) b) :) -x x- a.", []serTok{
			{"at", 0, true, ""},
			{"10:30", 3, false, ""},
			{",", 8, true, ""},
			{"run", 10, true, ""},
			{"5", 14, false, ""},
			{"km", 15, false, ""},
			{".", 17, true, ""},
			{"(", 19, false, ""},
			{"a", 20, false, ""},
			{")", 21, true, ""},
			{"b)", 23, true, ""},
			{":)", 26, true, ""},
			{"-x", 29, true, ""},
			{"x-", 32, true, ""},
			{"a.", 35, false, ""},
		}},
		{"(U.S.) $5km \"12:00\". don't.", []serTok{
			{"(", 0, false, ""},
			{"U.S.", 1, false, ""},
			{")", 5, true, ""},
			{"$", 7, false, ""},
			{"5", 8, false, ""},
			{"km", 9, true, ""},
			{"\"", 12, false, ""},
			{"12:00", 13, false, ""},
			{"\"", 18, false, ""},
			{".", 19, true, ""},
			{"do", 21, false, ""},
			{"n't", 23, false, "not"},
			{".", 26, false, ""},
		}},
		{"²-½ é-é ...start mid...end... a_b-c", []serTok{
			{"²", 0, false, ""},
			{"-", 1, false, ""},
			{"½", 2, true, ""},
			{"é", 4, false, ""},
			{"-", 5, false, ""},
			{"é", 6, true, ""},
			{"...start", 8, true, ""},
			{"mid", 17, false, ""},
			{"...", 20, false, ""},
			{"end", 23, false, ""},
			{".", 26, false, ""},
			{".", 27, false, ""},
			{".", 28, true, ""},
			{"a_b", 30, false, ""},
			{"-", 33, false, ""},
			{"c", 34, false, ""},
		}},
		{"  two  spaces\tand\nnewline ", []serTok{
			{"  ", 0, false, ""},
			{"two", 2, true, ""},
			{" ", 6, false, ""},
			{"spaces", 7, false, ""},
			{"\t", 13, false, ""},
			{"and", 14, false, ""},
			{"\n", 17, false, ""},
			{"newline", 18, true, ""},
		}},
		{"((a.))", []serTok{
			{"(", 0, false, ""},
			{"(", 1, false, ""},
			{"a.", 2, false, ""},
			{")", 4, false, ""},
			{")", 5, false, ""},
		}},
	}
	for _, tc := range cases {
		var got []serTok
		for _, tok := range tk.Tokenize(tc.text) {
			got = append(got, serTok{tok.Orth, tok.Idx, tok.WS, tok.NormOverride})
		}
		require.Equal(t, tc.want, got, "text %q", tc.text)
	}
}

func TestTranslatePythonRegex(t *testing.T) {
	const w = `\p{L}\p{N}_`
	cases := []struct{ in, want string }{
		{`(?u)^\(|^\)`, `^\(|^\)`},
		{`(?iu)abc`, `(?i)abc`},
		{`\w+`, `[` + w + `]+`},
		{`[\w.]`, `[` + w + `.]`},
		{`\W`, `[^` + w + `]`},
		{`\S+\s`, `[^\t-\r\x1c-\x1f\x85\p{Z}]+[\t-\r\x1c-\x1f\x85\p{Z}]`},
		{`[\s,]`, `[\t-\r\x1c-\x1f\x85\p{Z},]`},
		{`\d{1,3}\D`, `\p{Nd}{1,3}\P{Nd}`},
		{`a\Z`, `a\z`},
		{`\U0001F600`, "\U0001F600"},
		{`[\U0001F600-\U0001F64F]`, "[\U0001F600-\U0001F64F]"},
		{`\U000000E9`, `\u00E9`},
		{`(?P<q>['"]).*(?P=q)`, `(?<q>['"]).*\k<q>`},
		{`[a-[]`, `[a-\[]`},
		{`[]a]`, `[\]a]`},
		{`[^]a]`, `[^\]a]`},
		{`\\w`, `\\w`},
		{`(?<=[0-9])\.(?=[0-9])`, `(?<=[0-9])\.(?=[0-9])`},
	}
	for _, tc := range cases {
		got, err := translatePythonRegex(tc.in)
		require.NoError(t, err, "pattern %q", tc.in)
		require.Equal(t, tc.want, got, "pattern %q", tc.in)
	}

	for _, bad := range []string{`\N{BULLET}`, `[\W]`, `[\S]`, `(?a)\w`, `(?L)x`, `[abc`, `abc\`, `\U0001`, `\U00110000`, `(?P=name`} {
		_, err := translatePythonRegex(bad)
		require.Error(t, err, "pattern %q", bad)
	}
}

// \b has to follow Python's \w, not regexp2's: "²" is a word character in
// Python (str.isalnum) and a combining mark is not.
func TestTranslatePythonRegex_WordBoundary(t *testing.T) {
	r, err := NewRulesFromSerialized(SerializedRules{InfixFinditer: `\b-\b`})
	require.NoError(t, err)
	require.Equal(t, []Span{{1, 2}}, r.FindInfixes("²-a"))
	require.Empty(t, r.FindInfixes("\u0301-a"))
}

func TestDecodeSerializedRules(t *testing.T) {
	payload, err := msgpack.Marshal(map[string]any{
		"prefix_search":     `^\(`,
		"suffix_search":     `\)$`,
		"infix_finditer":    `-`,
		"token_match":       nil,
		"url_match":         `^https?://\S+$`,
		"faster_heuristics": true,
		"exceptions": map[string]any{
			"can't": []any{map[int]any{65: "ca"}, map[int]any{65: "n't", 67: "not"}},
			"e.g.":  []any{map[string]any{"ORTH": "e.g."}},
		},
	})
	require.NoError(t, err)

	got, err := DecodeSerializedRules(payload)
	require.NoError(t, err)
	require.Equal(t, `^\(`, got.PrefixSearch)
	require.Equal(t, `\)$`, got.SuffixSearch)
	require.Equal(t, `-`, got.InfixFinditer)
	require.Equal(t, "", got.TokenMatch)
	require.Equal(t, `^https?://\S+$`, got.URLMatch)
	require.Equal(t, map[string][]SpecialPiece{
		"can't": {{Orth: "ca"}, {Orth: "n't", Norm: "not"}},
		"e.g.":  {{Orth: "e.g."}},
	}, got.Exceptions)
}

func TestDecodeSerializedRules_Rejects(t *testing.T) {
	for name, exceptions := range map[string]map[string]any{
		"an attribute other than ORTH and NORM": {"x": []any{map[int]any{65: "x", 74: "NN"}}},
		"pieces that do not spell the key":      {"abc": []any{map[int]any{65: "ab"}}},
		"a piece without ORTH":                  {"x": []any{map[int]any{67: "x"}}},
		"a value that is not a string":          {"x": []any{map[int]any{65: 7}}},
	} {
		payload, err := msgpack.Marshal(map[string]any{"exceptions": exceptions})
		require.NoError(t, err)
		_, err = DecodeSerializedRules(payload)
		require.Error(t, err, name)
	}
	_, err := DecodeSerializedRules([]byte("not msgpack"))
	require.Error(t, err)
}

func TestLoadRules_MissingFile(t *testing.T) {
	_, err := LoadRules(filepath.Join(t.TempDir(), "tokenizer"))
	require.Error(t, err)
}

func TestNewRulesFromSerialized_BadPattern(t *testing.T) {
	_, err := NewRulesFromSerialized(SerializedRules{PrefixSearch: `^(`})
	require.Error(t, err)
	_, err = NewRulesFromSerialized(SerializedRules{SuffixSearch: `\N{BULLET}$`})
	require.Error(t, err)
}

// A bundle with no patterns at all still tokenizes on whitespace.
func TestNewRulesFromSerialized_Empty(t *testing.T) {
	r, err := NewRulesFromSerialized(SerializedRules{})
	require.NoError(t, err)
	var got []string
	for _, tok := range New(r).Tokenize("a-b (c) d.") {
		got = append(got, tok.Orth)
	}
	require.Equal(t, []string{"a-b", "(c)", "d."}, got)
}
