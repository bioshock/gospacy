package vocab

import "strings"

// baseNorms mirrors spacy.lang.norm_exceptions.BASE_NORMS (spaCy 3.8.21):
// language-independent NORM values for quote, dash and currency variants.
// Python installs them for every language in spacy.vocab.create_vocab.
var baseNorms = map[string]string{
	"'s":   "'s",
	"'S":   "'s",
	"’s":   "'s",
	"’S":   "'s",
	"’":    "'",
	"‘":    "'",
	"´":    "'",
	"`":    "'",
	"”":    "\"",
	"“":    "\"",
	"''":   "\"",
	"``":   "\"",
	"´´":   "\"",
	"„":    "\"",
	"»":    "\"",
	"«":    "\"",
	"‘‘":   "\"",
	"’’":   "\"",
	"？":    "?",
	"！":    "!",
	"，":    ",",
	"；":    ";",
	"：":    ":",
	"。":    ".",
	"।":    ".",
	"…":    "...",
	"—":    "-",
	"–":    "-",
	"--":   "-",
	"---":  "-",
	"——":   "-",
	"€":    "$",
	"£":    "$",
	"¥":    "$",
	"฿":    "$",
	"US$":  "$",
	"C$":   "$",
	"A$":   "$",
	"₺":    "$",
	"₹":    "$",
	"৳":    "$",
	"₩":    "$",
	"Mex$": "$",
	"₣":    "$",
	"E£":   "$",
}

// SetLexemeNorms installs the bundle's lexeme_norm lookup table
// (vocab/lookups.bin). Keys are StringStore hashes of the orth string, values
// are the NORM strings, exactly as spaCy serializes the table. Passing nil
// removes the table.
//
// Call it before the first Get: lexemes are cached with the NORM they were
// built with, so cached entries are dropped here to keep the cache consistent.
// The map is read-only afterwards and shared by Clone.
func (v *Vocab) SetLexemeNorms(table map[uint64]string) {
	v.lexemeNorms = table
	v.lexemes = make(map[uint64]*Lexeme)
}

// HasLexemeNorms reports whether a non-empty lexeme_norm table is installed.
func (v *Vocab) HasLexemeNorms() bool {
	return v != nil && len(v.lexemeNorms) > 0
}

// NormOf returns the NORM string of a lexeme whose orth is str. It follows
// the order of spaCy's NORM getter after Vocab.from_disk: the bundle's
// lexeme_norm table first, then the base norms, then the lower-cased string.
// Tokenizer special cases that carry their own NORM override this per token;
// see tokenizer.ToDoc.
func (v *Vocab) NormOf(str string) string {
	if v != nil && len(v.lexemeNorms) > 0 {
		if norm, ok := v.lexemeNorms[v.strings.Hash(str)]; ok {
			return norm
		}
	}
	return defaultNorm(str)
}

// defaultNorm is the NORM of a vocab without a lexeme_norm table: the base
// norms, then lower-case. Mirrors a blank spaCy pipeline's vocab.
func defaultNorm(str string) string {
	if norm, ok := baseNorms[str]; ok {
		return norm
	}
	return strings.ToLower(str)
}
