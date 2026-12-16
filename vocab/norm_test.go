package vocab

import (
	"testing"

	"github.com/stretchr/testify/require"
)

// Expected values are spaCy 3.8.21's: nlp.vocab[word].norm_ for a blank
// vocabulary (base norms, then lower-case).
func TestVocab_NormOf_BaseNormsThenLower(t *testing.T) {
	v := NewVocab()
	for word, want := range map[string]string{
		"Hello":  "hello",
		"’":      "'",
		"“":      `"`,
		"”":      `"`,
		"—":      "-",
		"–":      "-",
		"--":     "-",
		"…":      "...",
		"€":      "$",
		"£":      "$",
		"US$":    "$",
		"’s":     "'s",
		"'S":     "'s",
		"colour": "colour", // only a bundle's lexeme_norm table maps this
	} {
		require.Equal(t, want, v.NormOf(word), "NormOf(%q)", word)
	}
	require.False(t, v.HasLexemeNorms())
}

// The bundle table is consulted first, on the exact string, as spaCy does
// (lexeme_norm, then base norms, then lower-case).
func TestVocab_NormOf_TableWins(t *testing.T) {
	v := NewVocab()
	ss := v.StringStore()
	v.SetLexemeNorms(map[uint64]string{
		ss.Hash("colour"): "color",
		ss.Hash("Colour"): "color",
		ss.Hash("—"):      "dash", // a table entry beats a base norm
	})
	require.True(t, v.HasLexemeNorms())
	require.Equal(t, "color", v.NormOf("colour"))
	require.Equal(t, "color", v.NormOf("Colour"))
	require.Equal(t, "colour", v.NormOf("COLOUR"), "no entry for this casing: falls back to lower-case")
	require.Equal(t, "dash", v.NormOf("—"))
	require.Equal(t, "-", v.NormOf("–"))
}

func TestVocab_Get_SetsLexemeNorm(t *testing.T) {
	v := NewVocab()
	ss := v.StringStore()
	require.Equal(t, ss.Add("colour"), v.Get("colour").Norm)
	require.Equal(t, ss.Add("'"), v.Get("’").Norm)

	// Installing a table drops lexemes cached with the old norms.
	v.SetLexemeNorms(map[uint64]string{ss.Hash("colour"): "color"})
	require.Equal(t, ss.Add("color"), v.Get("colour").Norm)

	// A clone shares the table.
	c := v.Clone()
	require.Equal(t, "color", c.NormOf("colour"))
	h := c.Get("colour").Norm
	got, ok := c.StringStore().Lookup(h)
	require.True(t, ok)
	require.Equal(t, "color", got)
}

func TestNewLexeme_NormDefaults(t *testing.T) {
	s := NewStringStore()
	require.Equal(t, s.Add("hello"), NewLexeme(s, "Hello").Norm)
	require.Equal(t, s.Add("$"), NewLexeme(s, "€").Norm)
}
