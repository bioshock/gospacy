package bundle

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"
)

func writeLookups(t *testing.T, tables map[string]any) string {
	t.Helper()
	payload, err := msgpack.Marshal(tables)
	require.NoError(t, err)
	path := filepath.Join(t.TempDir(), "lookups.bin")
	require.NoError(t, os.WriteFile(path, payload, 0o600))
	return path
}

func TestLoadLexemeNorms(t *testing.T) {
	path := writeLookups(t, map[string]any{
		"lexeme_norm": map[uint64]any{11: "color", 12: "center"},
	})
	got, err := loadLexemeNorms(path)
	require.NoError(t, err)
	require.Equal(t, map[uint64]string{11: "color", 12: "center"}, got)
}

// A bundle without the file, or with a file that holds no lexeme_norm table
// (the Swedish models), has no table: NORM then falls back to the base norms.
func TestLoadLexemeNorms_AbsentOrEmpty(t *testing.T) {
	got, err := loadLexemeNorms(filepath.Join(t.TempDir(), "lookups.bin"))
	require.NoError(t, err)
	require.Nil(t, got)

	got, err = loadLexemeNorms(writeLookups(t, map[string]any{}))
	require.NoError(t, err)
	require.Nil(t, got)

	got, err = loadLexemeNorms(writeLookups(t, map[string]any{"lexeme_norm": map[uint64]any{}}))
	require.NoError(t, err)
	require.Nil(t, got)
}

func TestLoadLexemeNorms_RejectsBadTable(t *testing.T) {
	_, err := loadLexemeNorms(writeLookups(t, map[string]any{
		"lexeme_norm": map[uint64]any{11: 7},
	}))
	require.Error(t, err)

	path := filepath.Join(t.TempDir(), "lookups.bin")
	require.NoError(t, os.WriteFile(path, []byte("not msgpack"), 0o600))
	_, err = loadLexemeNorms(path)
	require.Error(t, err)
}

// Token.Norm from a loaded bundle. The expected strings are what Python spaCy
// 3.8.21 prints for [t.norm_ for t in nlp(text)] with the same model.
func TestBundle_Pipe_NormMatchesPython(t *testing.T) {
	modelRoot := os.Getenv("GOSPACY_MODEL_ROOT")
	if modelRoot == "" {
		modelRoot = filepath.Join("..", "testdata", "models")
	}
	cases := []struct {
		model string
		text  string
		texts []string
		norms []string
	}{
		{
			model: "en_core_web_sm",
			text:  "The colour of the centre’s “grey” programme — it’s £5…",
			texts: []string{"The", "colour", "of", "the", "centre", "’s", "“", "grey", "”", "programme", "—", "it", "’s", "£", "5", "…"},
			norms: []string{"the", "color", "of", "the", "center", "'s", `"`, "gray", `"`, "program", "-", "it", "'s", "$", "5", "..."},
		},
		{
			model: "sv_core_news_sm",
			text:  "Hon sa: ”Det kostar 5 € – eller mer…”",
			texts: []string{"Hon", "sa", ":", "”", "Det", "kostar", "5", "€", "–", "eller", "mer", "…", "”"},
			norms: []string{"hon", "sa", ":", `"`, "det", "kostar", "5", "$", "-", "eller", "mer", "...", `"`},
		},
	}
	for _, tc := range cases {
		t.Run(tc.model, func(t *testing.T) {
			modelPath := filepath.Join(modelRoot, tc.model)
			if _, err := os.Stat(filepath.Join(modelPath, "meta.json")); err != nil {
				t.Skipf("%s not downloaded", tc.model)
			}
			b, err := FromDisk(modelPath)
			require.NoError(t, err)
			require.Equal(t, tc.model == "en_core_web_sm", b.Vocab.HasLexemeNorms())

			d, err := b.Pipe(tc.text)
			require.NoError(t, err)
			var texts, norms []string
			for _, tok := range d.Tokens {
				norm, ok := b.Vocab.StringStore().Lookup(tok.Norm)
				require.True(t, ok)
				texts = append(texts, tok.Text)
				norms = append(norms, norm)
			}
			require.Equal(t, tc.texts, texts)
			require.Equal(t, tc.norms, norms)
		})
	}
}
