package pipeline_test

import (
	"testing"

	"github.com/bioshock/gospacy/v3/doc"
	"github.com/bioshock/gospacy/v3/internal/lookups"
	"github.com/bioshock/gospacy/v3/pipeline"
	"github.com/bioshock/gospacy/v3/vocab"
	"github.com/stretchr/testify/require"
)

// Rule tables list the preferred rewrite first. spaCy 3.8.8–3.8.19 let the
// last index hit win ("hoped" → "hop"); 3.8.21 restored first-rule priority,
// with index hits still ahead of non-alphabetic forms.
func TestLemmatizer_RuleOrder(t *testing.T) {
	v := vocab.NewVocab()
	verb := v.StringStore().Add("verb")
	table := func(name string, val any) *lookups.Table {
		return &lookups.Table{Name: name, Data: map[uint64]any{verb: val}}
	}
	lem, err := pipeline.NewLemmatizerForTest(v, &fakeLookups{tables: map[string]*lookups.Table{
		"lemma_rules": table("lemma_rules", []any{
			[]any{"-hoped", "-hop-x"}, []any{"ed", "e"}, []any{"ed", ""},
		}),
		"lemma_index": table("lemma_index", []any{"hope", "hop", "re-hope"}),
	}}, "rule")
	require.NoError(t, err)

	for word, want := range map[string]string{
		"hoped":    "hope",     // first index hit beats the later one
		"re-hoped": "re-hope",  // index hit beats the earlier non-alpha "re-hop-x"
		"co-hoped": "co-hop-x", // non-alpha forms keep rule order
	} {
		d := doc.NewDoc(v, word)
		d.Tokens = []doc.Token{{Text: word, Orth: v.StringStore().Add(word), POS: v.StringStore().Add("VERB")}}
		require.NoError(t, lem.Apply(d))
		got, _ := v.StringStore().Lookup(d.Tokens[0].Lemma)
		require.Equal(t, want, got, word)
	}
}
