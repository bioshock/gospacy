package tokenizer

import (
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/dlclark/regexp2"
	"github.com/vmihailenco/msgpack/v5"
)

// spaCy attribute ids used as keys in serialized tokenizer exceptions
// (spacy/attrs.pxd). spaCy v3 allows only these two in a special case
// (Errors.E1005).
const (
	attrORTH = 65
	attrNORM = 67
)

// SerializedRules is the tokenizer state spaCy writes into a model bundle
// (Tokenizer.to_bytes, the file <bundle>/tokenizer). Unlike RulesInput, each
// pattern kind is ONE Python regular expression: spaCy joins the language's
// prefixes as "^a|^b|…", its suffixes as "a$|b$|…" and its infixes as
// "a|b|…" before compiling. An empty string means the bundle has no such
// pattern (None in Python).
type SerializedRules struct {
	PrefixSearch  string
	SuffixSearch  string
	InfixFinditer string
	TokenMatch    string
	URLMatch      string
	Exceptions    map[string][]SpecialPiece
}

// LoadRules reads the tokenizer file of a spaCy model bundle and compiles it,
// so a language needs no generated Go tables for its tokenizer rules.
//
// Rules built this way follow Python's search semantics exactly (see
// NewRulesFromSerialized); rules built by NewRules keep their own.
func LoadRules(path string) (*Rules, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("tokenizer.LoadRules: %w", err)
	}
	in, err := DecodeSerializedRules(data)
	if err != nil {
		return nil, fmt.Errorf("tokenizer.LoadRules: %s: %w", path, err)
	}
	r, err := NewRulesFromSerialized(in)
	if err != nil {
		return nil, fmt.Errorf("tokenizer.LoadRules: %s: %w", path, err)
	}
	return r, nil
}

// DecodeSerializedRules decodes the msgpack payload of Tokenizer.to_bytes.
// Unknown top-level keys are ignored (faster_heuristics only affects how
// Python caches, not the output); an exception that sets any attribute other
// than ORTH and NORM is an error.
func DecodeSerializedRules(data []byte) (SerializedRules, error) {
	var out SerializedRules
	var outer map[string]msgpack.RawMessage
	if err := msgpack.Unmarshal(data, &outer); err != nil {
		return out, fmt.Errorf("decode tokenizer payload: %w", err)
	}
	for _, f := range []struct {
		key string
		dst *string
	}{
		{"prefix_search", &out.PrefixSearch},
		{"suffix_search", &out.SuffixSearch},
		{"infix_finditer", &out.InfixFinditer},
		{"token_match", &out.TokenMatch},
		{"url_match", &out.URLMatch},
	} {
		raw, ok := outer[f.key]
		if !ok {
			continue
		}
		if isMsgpackNil(raw) {
			continue // None in Python: the tokenizer has no such pattern
		}
		if err := msgpack.Unmarshal(raw, f.dst); err != nil {
			return out, fmt.Errorf("decode %s: %w", f.key, err)
		}
	}
	raw, ok := outer["exceptions"]
	if !ok || isMsgpackNil(raw) {
		return out, nil
	}
	var exc map[string][]map[any]any
	if err := msgpack.Unmarshal(raw, &exc); err != nil {
		return out, fmt.Errorf("decode exceptions: %w", err)
	}
	out.Exceptions = make(map[string][]SpecialPiece, len(exc))
	for key, substrings := range exc {
		pieces := make([]SpecialPiece, len(substrings))
		for i, attrs := range substrings {
			for k, v := range attrs {
				s, isStr := v.(string)
				if !isStr {
					return out, fmt.Errorf("exception %q: piece %d: attribute %v has %T value, want string", key, i, k, v)
				}
				switch exceptionAttr(k) {
				case attrORTH:
					pieces[i].Orth = s
				case attrNORM:
					pieces[i].Norm = s
				default:
					return out, fmt.Errorf("exception %q: piece %d: unsupported attribute %v (only ORTH and NORM are allowed)", key, i, k)
				}
			}
			if pieces[i].Orth == "" {
				return out, fmt.Errorf("exception %q: piece %d has no ORTH", key, i)
			}
		}
		// spaCy rejects a special case whose pieces do not spell the key
		// (Errors.E997); without this the token offsets would drift.
		var joined strings.Builder
		for _, p := range pieces {
			joined.WriteString(p.Orth)
		}
		if joined.String() != key {
			return out, fmt.Errorf("exception %q: pieces spell %q", key, joined.String())
		}
		out.Exceptions[key] = pieces
	}
	return out, nil
}

// isMsgpackNil reports whether raw is absent or the msgpack nil value.
func isMsgpackNil(raw msgpack.RawMessage) bool {
	return len(raw) == 0 || (len(raw) == 1 && raw[0] == 0xc0)
}

// exceptionAttr maps a serialized attribute key (the integer id, or the name
// when a special case was added with string keys) to its attribute id; 0 when
// it is neither ORTH nor NORM.
func exceptionAttr(k any) int {
	switch x := k.(type) {
	case string:
		switch x {
		case "ORTH":
			return attrORTH
		case "NORM":
			return attrNORM
		}
		return 0
	case int8:
		return int(x)
	case int16:
		return int(x)
	case int32:
		return int(x)
	case int64:
		return int(x)
	case int:
		return x
	case uint8:
		return int(x)
	case uint16:
		return int(x)
	case uint32:
		return int(x)
	case uint64:
		if x > 1<<16 {
			return 0
		}
		return int(x)
	}
	return 0
}

// NewRulesFromSerialized compiles a bundle's serialized tokenizer state.
//
// The resulting Rules make the Tokenizer follow spaCy's own loop for this
// state (tokenizer.pyx _split_affixes / _attach_tokens):
//
//   - prefix and suffix: the first match of the one joined expression, and
//     only its length is used (re.search);
//   - infixes: the non-overlapping matches of the one joined expression, left
//     to right (re.finditer); a match at the very start is skipped and an
//     empty match splits without emitting a token;
//   - token_match and url_match: a match anchored at the start (re.match).
//
// Patterns are translated from Python's re syntax to regexp2's; see
// translatePythonRegex for what is covered.
func NewRulesFromSerialized(in SerializedRules) (*Rules, error) {
	r := &Rules{specials: in.Exceptions, serialized: true}
	if r.specials == nil {
		r.specials = map[string][]SpecialPiece{}
	}
	for key := range r.specials {
		if n := len([]rune(key)); n > r.maxSpecialRunes {
			r.maxSpecialRunes = n
		}
	}
	for _, f := range []struct {
		name    string
		pattern string
		atStart bool // re.match: anchor at the start of the string
		dst     **regexp2.Regexp
	}{
		{"prefix_search", in.PrefixSearch, false, &r.prefixSearch},
		{"suffix_search", in.SuffixSearch, false, &r.suffixSearch},
		{"infix_finditer", in.InfixFinditer, false, &r.infixFinditer},
		{"token_match", in.TokenMatch, true, &r.tokenRe},
		{"url_match", in.URLMatch, true, &r.urlRe},
	} {
		if f.pattern == "" {
			continue
		}
		translated, err := translatePythonRegex(f.pattern)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", f.name, err)
		}
		if f.atStart {
			translated = `\A(?:` + translated + `)`
		}
		re, err := regexp2.Compile(translated, 0)
		if err != nil {
			return nil, fmt.Errorf("%s: compile: %w", f.name, err)
		}
		*f.dst = re
	}
	return r, nil
}

// pythonWord is Python's \w for str patterns: alphanumeric per str.isalnum
// (letters and numbers of any kind) plus the underscore. regexp2's own \w
// follows .NET (letters, non-spacing marks, decimal digits, connector
// punctuation), which differs on combining marks, on numbers such as "²" or
// "½", and on connector punctuation other than "_".
const pythonWord = `\p{L}\p{N}_`

// pythonSpace is Python's \s for str patterns: every character str.isspace
// accepts. regexp2's own \s lacks the four separators U+001C to U+001F.
const pythonSpace = `\t-\r\x1c-\x1f\x85\p{Z}`

// pythonBoundary and pythonNotBoundary are \b and \B spelled out with
// Python's \w, because regexp2's \b is defined by its own \w.
const (
	pythonBoundary    = `(?:(?<=[` + pythonWord + `])(?![` + pythonWord + `])|(?<![` + pythonWord + `])(?=[` + pythonWord + `]))`
	pythonNotBoundary = `(?:(?<=[` + pythonWord + `])(?=[` + pythonWord + `])|(?<![` + pythonWord + `])(?![` + pythonWord + `]))`
)

// translatePythonRegex rewrites a Python `re` pattern (str, Unicode mode) into
// the syntax regexp2 compiles, keeping its meaning:
//
//   - a leading global flag group loses its "u" (always on in Python 3,
//     unknown to regexp2), so "(?u)" disappears;
//   - \UXXXXXXXX becomes the character itself (regexp2 knows only \uXXXX);
//   - \w, \W, \s, \S, \d, \D, \b and \B become explicit classes and
//     assertions with Python's definitions;
//   - \Z (end of string) becomes \z;
//   - (?P<name>…) and (?P=name) become (?<name>…) and \k<name>;
//   - "[" inside a character class is escaped, because regexp2 would read
//     "-[" there as .NET class subtraction;
//   - "]" right after the opening of a class is escaped, to make its literal
//     reading explicit.
//
// Constructs with no safe translation are errors rather than silent
// approximations: \N{…}, \W or \S inside a class, and the "a" (ASCII) and
// "L" (locale) flags.
func translatePythonRegex(p string) (string, error) {
	src := []rune(p)
	var b strings.Builder
	i := 0

	// Leading global flags, e.g. "(?u)" or "(?iu)".
	if len(src) >= 3 && src[0] == '(' && src[1] == '?' {
		j := 2
		for j < len(src) && strings.ContainsRune("aiLmsux", src[j]) {
			j++
		}
		if j > 2 && j < len(src) && src[j] == ')' {
			var kept []rune
			for _, f := range src[2:j] {
				switch f {
				case 'u':
				case 'a', 'L':
					return "", fmt.Errorf("flag %q in %q is not supported", string(f), string(src[:j+1]))
				default:
					kept = append(kept, f)
				}
			}
			if len(kept) > 0 {
				b.WriteString("(?" + string(kept) + ")")
			}
			i = j + 1
		}
	}

	inClass := false
	for i < len(src) {
		c := src[i]
		if c == '\\' {
			if i+1 >= len(src) {
				return "", fmt.Errorf("pattern ends in a lone backslash")
			}
			e := src[i+1]
			switch e {
			case 'U':
				if i+10 > len(src) {
					return "", fmt.Errorf(`incomplete \U escape at offset %d`, i)
				}
				v, err := strconv.ParseUint(string(src[i+2:i+10]), 16, 32)
				if err != nil || v > 0x10FFFF || (v >= 0xD800 && v <= 0xDFFF) {
					return "", fmt.Errorf(`bad \U escape %q at offset %d`, string(src[i:i+10]), i)
				}
				if v < 0x10000 {
					fmt.Fprintf(&b, `\u%04X`, v)
				} else {
					b.WriteRune(rune(v))
				}
				i += 10
				continue
			case 'w':
				if inClass {
					b.WriteString(pythonWord)
				} else {
					b.WriteString("[" + pythonWord + "]")
				}
			case 'W':
				if inClass {
					return "", fmt.Errorf(`\W inside a character class at offset %d is not supported`, i)
				}
				b.WriteString("[^" + pythonWord + "]")
			case 's':
				if inClass {
					b.WriteString(pythonSpace)
				} else {
					b.WriteString("[" + pythonSpace + "]")
				}
			case 'S':
				if inClass {
					return "", fmt.Errorf(`\S inside a character class at offset %d is not supported`, i)
				}
				b.WriteString("[^" + pythonSpace + "]")
			case 'd':
				b.WriteString(`\p{Nd}`)
			case 'D':
				b.WriteString(`\P{Nd}`)
			case 'b':
				if inClass {
					b.WriteString(`\b`) // backspace in both dialects
				} else {
					b.WriteString(pythonBoundary)
				}
			case 'B':
				if inClass {
					return "", fmt.Errorf(`\B inside a character class at offset %d is not supported`, i)
				}
				b.WriteString(pythonNotBoundary)
			case 'Z':
				b.WriteString(`\z`)
			case 'N':
				return "", fmt.Errorf(`\N escape at offset %d is not supported`, i)
			default:
				b.WriteRune('\\')
				b.WriteRune(e)
			}
			i += 2
			continue
		}
		if inClass {
			switch c {
			case ']':
				inClass = false
				b.WriteRune(c)
			case '[':
				b.WriteString(`\[`)
			default:
				b.WriteRune(c)
			}
			i++
			continue
		}
		switch {
		case c == '[':
			inClass = true
			b.WriteRune(c)
			i++
			if i < len(src) && src[i] == '^' {
				b.WriteRune('^')
				i++
			}
			if i < len(src) && src[i] == ']' {
				b.WriteString(`\]`)
				i++
			}
		case c == '(' && hasRunePrefix(src[i:], "(?P<"):
			b.WriteString("(?<")
			i += 4
		case c == '(' && hasRunePrefix(src[i:], "(?P="):
			j := i + 4
			for j < len(src) && src[j] != ')' {
				j++
			}
			if j >= len(src) {
				return "", fmt.Errorf("unterminated (?P=…) at offset %d", i)
			}
			b.WriteString(`\k<` + string(src[i+4:j]) + ">")
			i = j + 1
		default:
			b.WriteRune(c)
			i++
		}
	}
	if inClass {
		return "", fmt.Errorf("unterminated character class")
	}
	return b.String(), nil
}

func hasRunePrefix(s []rune, prefix string) bool {
	p := []rune(prefix)
	if len(s) < len(p) {
		return false
	}
	for i := range p {
		if s[i] != p[i] {
			return false
		}
	}
	return true
}

// searchLen returns the rune length of the first match of re in s, or 0 when
// re is nil or does not match. Mirrors Tokenizer.find_prefix / find_suffix,
// which use only match.end() - match.start().
func searchLen(re *regexp2.Regexp, s string) int {
	if re == nil {
		return 0
	}
	m, _ := re.FindStringMatch(s)
	if m == nil {
		return 0
	}
	return m.Length
}

// finditer returns the non-overlapping matches of re in s, left to right, as
// rune spans. Mirrors Tokenizer.find_infix.
func finditer(re *regexp2.Regexp, s string) []Span {
	if re == nil {
		return nil
	}
	var out []Span
	m, _ := re.FindStringMatch(s)
	for m != nil {
		out = append(out, Span{Start: m.Index, End: m.Index + m.Length})
		m, _ = re.FindNextMatch(m)
	}
	return out
}
