package pipeline

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"

	"github.com/bioshock/gospacy/v3/config"
	"github.com/bioshock/gospacy/v3/doc"
	"github.com/bioshock/gospacy/v3/nn"
	"github.com/bioshock/gospacy/v3/vocab"
)

func writeARPatterns(t *testing.T, entries []map[string]any) string {
	t.Helper()
	b, err := msgpack.Marshal(entries)
	require.NoError(t, err)
	dir := filepath.Join(t.TempDir(), "attribute_ruler")
	require.NoError(t, os.MkdirAll(dir, 0o755))
	path := filepath.Join(dir, "patterns")
	require.NoError(t, os.WriteFile(path, b, 0o644))
	return path
}

// arTestSource is the minimal BundleSource NewAttributeRuler needs: a bundle
// directory holding attribute_ruler/patterns, and a vocab.
type arTestSource struct {
	dir string
	v   *vocab.Vocab
}

func (s arTestSource) BundlePath() string           { return s.dir }
func (s arTestSource) BundleVocab() *vocab.Vocab    { return s.v }
func (s arTestSource) BundleConfig() *config.Config { return nil }
func (s arTestSource) PipeLookup(string) (*nn.Model, bool, string, bool) {
	return nil, false, "", false
}

func newTestAttributeRuler(t *testing.T, patternsPath string, v *vocab.Vocab) *AttributeRuler {
	t.Helper()
	ar, err := NewAttributeRuler(arTestSource{dir: filepath.Dir(filepath.Dir(patternsPath)), v: v})
	require.NoError(t, err)
	return ar
}

// TestLoaderRecognisesPOS — the POS key loads as a scalar, an IN set and a
// NOT_IN set, and no longer marks the pattern unsupported. These are the
// shapes the official da/el/nb/pt/ca/es/fr bundles use, e.g.
// {"POS": "ADJ"} → {"TAG": "ADJ"} and {"POS": "SPACE", "IS_SPACE": false}.
func TestLoaderRecognisesPOS(t *testing.T) {
	path := writeARPatterns(t, []map[string]any{
		{
			"patterns": []any{[]any{map[string]any{"POS": "ADJ"}}},
			"attrs":    map[string]any{"TAG": "ADJ"},
			"index":    int64(0),
		},
		{
			"patterns": []any{[]any{map[string]any{"POS": map[string]any{"IN": []any{"NOUN", "PROPN"}}}}},
			"attrs":    map[string]any{"TAG": "N"},
			"index":    int64(0),
		},
		{
			"patterns": []any{[]any{map[string]any{"POS": map[string]any{"NOT_IN": []any{"PUNCT", ""}}}}},
			"attrs":    map[string]any{"TAG": "W"},
			"index":    int64(0),
		},
		{
			"patterns": []any{[]any{map[string]any{"POS": "SPACE", "IS_SPACE": false}}},
			"attrs":    map[string]any{"TAG": "X", "POS": "X", "MORPH": "_"},
			"index":    int64(0),
		},
	})
	pats, err := loadAttributeRulerPatterns(path)
	require.NoError(t, err)
	require.Len(t, pats, 4)
	for i, p := range pats {
		require.False(t, p.Unsupported, "pattern %d", i)
	}
	require.Equal(t, "ADJ", pats[0].TokenSpecs[0].Pos)
	require.Equal(t, []string{"NOUN", "PROPN"}, pats[1].TokenSpecs[0].PosIn)
	require.Equal(t, []string{"PUNCT", ""}, pats[2].TokenSpecs[0].PosNotIn)
	require.Equal(t, "SPACE", pats[3].TokenSpecs[0].Pos)
	require.Equal(t, int8(-1), pats[3].TokenSpecs[0].IsSpace)
}

// TestLoaderPOSUnknownOperatorStaysUnsupported — a POS constraint the matcher
// cannot evaluate keeps the fail-visible Unsupported marking.
func TestLoaderPOSUnknownOperatorStaysUnsupported(t *testing.T) {
	path := writeARPatterns(t, []map[string]any{{
		"patterns": []any{[]any{map[string]any{"POS": map[string]any{"REGEX": "^N"}}}},
		"attrs":    map[string]any{"TAG": "N"},
		"index":    int64(0),
	}})
	pats, err := loadAttributeRulerPatterns(path)
	require.NoError(t, err)
	require.True(t, pats[0].Unsupported)
}

func posTestDoc(v *vocab.Vocab, pos ...string) *doc.Doc {
	d := doc.NewDoc(v, "")
	ss := v.StringStore()
	d.Tokens = make([]doc.Token, len(pos))
	for i, p := range pos {
		d.Tokens[i].Text = "w"
		if p != "" {
			d.Tokens[i].POS = ss.Add(p)
		}
	}
	return d
}

// TestAttributeRuler_POSKey_Apply mirrors the Danish and Portuguese bundles:
// the morphologizer sets POS, and the ruler copies it into TAG.
func TestAttributeRuler_POSKey_Apply(t *testing.T) {
	path := writeARPatterns(t, []map[string]any{
		{
			"patterns": []any{[]any{map[string]any{"POS": "ADJ"}}},
			"attrs":    map[string]any{"TAG": "ADJ"},
			"index":    int64(0),
		},
		{
			"patterns": []any{[]any{map[string]any{"POS": map[string]any{"IN": []any{"NOUN", "PROPN"}}}}},
			"attrs":    map[string]any{"TAG": "N"},
			"index":    int64(0),
		},
		{
			"patterns": []any{[]any{map[string]any{"POS": map[string]any{"NOT_IN": []any{"ADJ", "NOUN", "PROPN", ""}}}}},
			"attrs":    map[string]any{"TAG": "OTHER"},
			"index":    int64(0),
		},
	})
	v := vocab.NewVocab()
	ar := newTestAttributeRuler(t, path, v)
	d := posTestDoc(v, "ADJ", "NOUN", "PROPN", "VERB", "")
	require.NoError(t, ar.Apply(d))
	ss := v.StringStore()
	var tags []string
	for _, tok := range d.Tokens {
		tags = append(tags, ss.LookupOrEmpty(tok.Tag))
	}
	// The last token has no POS: the "" sentinel in NOT_IN excludes it.
	require.Equal(t, []string{"ADJ", "N", "N", "OTHER", ""}, tags)
}

// TestAttributeRuler_MatchesBeforeWriting — every pattern is matched against
// the doc as it was on entry, as spaCy's AttributeRuler does (matcher first,
// set_annotations after). Pattern 0 rewrites POS to X; pattern 1 keys on the
// original POS and must still fire, and pattern 2 keys on X and must not.
func TestAttributeRuler_MatchesBeforeWriting(t *testing.T) {
	path := writeARPatterns(t, []map[string]any{
		{
			"patterns": []any{[]any{map[string]any{"POS": "SPACE"}}},
			"attrs":    map[string]any{"POS": "X"},
			"index":    int64(0),
		},
		{
			"patterns": []any{[]any{map[string]any{"POS": "SPACE"}}},
			"attrs":    map[string]any{"TAG": "WAS_SPACE"},
			"index":    int64(0),
		},
		{
			"patterns": []any{[]any{map[string]any{"POS": "X"}}},
			"attrs":    map[string]any{"TAG": "WAS_X"},
			"index":    int64(0),
		},
	})
	v := vocab.NewVocab()
	ar := newTestAttributeRuler(t, path, v)
	d := posTestDoc(v, "SPACE")
	require.NoError(t, ar.Apply(d))
	ss := v.StringStore()
	require.Equal(t, "X", ss.LookupOrEmpty(d.Tokens[0].POS))
	require.Equal(t, "WAS_SPACE", ss.LookupOrEmpty(d.Tokens[0].Tag))
}

// TestAttributeRuler_DanishBundlePatternsAllSupported — every pattern in an
// official bundle that keys on POS now loads as supported.
func TestAttributeRuler_DanishBundlePatternsAllSupported(t *testing.T) {
	path := filepath.Join("..", "testdata", "models", "da_core_news_sm", "attribute_ruler", "patterns")
	if _, err := os.Stat(path); err != nil {
		t.Skip("da_core_news_sm not downloaded")
	}
	pats, err := loadAttributeRulerPatterns(path)
	require.NoError(t, err)
	require.NotEmpty(t, pats)
	withPOS := 0
	for i, p := range pats {
		require.False(t, p.Unsupported, "pattern %d", i)
		for _, spec := range p.TokenSpecs {
			if spec.Pos != "" || len(spec.PosIn) > 0 || len(spec.PosNotIn) > 0 {
				withPOS++
			}
		}
	}
	require.Greater(t, withPOS, 0)
}
