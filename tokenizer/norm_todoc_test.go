package tokenizer_test

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/bioshock/gospacy/v3/lang/en"
	"github.com/bioshock/gospacy/v3/tokenizer"
	"github.com/bioshock/gospacy/v3/vocab"
)

// Token.Norm follows spaCy: a special case's NORM first, then the lexeme's
// norm (bundle lexeme_norm table, base norms, lower-case). Expected strings
// are what Python 3.8.21 prints for [t.norm_ for t in nlp.make_doc(text)]
// with en_core_web_sm, whose table maps "colour" to "color".
func TestTokenizer_ToDoc_Norm(t *testing.T) {
	rules, err := en.MakeRules()
	require.NoError(t, err)
	tk := tokenizer.New(rules)
	v := vocab.NewVocab()
	v.SetLexemeNorms(map[uint64]string{v.StringStore().Hash("colour"): "color"})

	d := tk.ToDoc(v, "I can’t see the colour — “Red”…")
	var texts, norms []string
	for _, tok := range d.Tokens {
		norm, ok := v.StringStore().Lookup(tok.Norm)
		require.True(t, ok)
		texts = append(texts, tok.Text)
		norms = append(norms, norm)
	}
	require.Equal(t, []string{"I", "ca", "n’t", "see", "the", "colour", "—", "“", "Red", "”", "…"}, texts)
	require.Equal(t, []string{"i", "can", "not", "see", "the", "color", "-", `"`, "red", `"`, "..."}, norms)
}
