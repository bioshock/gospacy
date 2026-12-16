package tokenizer_test

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/bioshock/gospacy/v3/lang/en"
	svlang "github.com/bioshock/gospacy/v3/lang/sv"
	"github.com/bioshock/gospacy/v3/tokenizer"
)

// Rules read from a model bundle's own tokenizer file give the same tokens as
// the compiled English and Swedish tables. Skips when the models are absent.
func TestLoadRules_MatchesCompiledTables(t *testing.T) {
	modelRoot := os.Getenv("GOSPACY_MODEL_ROOT")
	if modelRoot == "" {
		modelRoot = filepath.Join("..", "testdata", "models")
	}
	cases := []struct {
		model string
		make  func() (*tokenizer.Rules, error)
		texts []string
	}{
		{"en_core_web_sm", en.MakeRules, []string{
			"I can't believe it's already 5:30 p.m. in the U.S., isn't it?",
			"Dr. Smith (M.D.) paid $1,200.50 for a state-of-the-art e-mail server :)",
			"Visit https://example.com/a-b?c=d or mail me@example.org — \"now\"...",
			"We're gonna need 10km/h, 3x faster... well-known co-op's C++ and #hashtag",
			"‘Don’t’ “quote” me—he said…and left.",
		}},
		{"sv_core_news_sm", svlang.MakeRules, []string{
			"Kl. 14.30 fr.o.m. måndag, dvs. den 3:e maj, bl.a. i Göteborg.",
			"Hon sa: ”Det kostar 5 kr/st – t.ex. på Ica-butiken” (ca 20 %).",
			"E-post: info@example.se, se https://example.se/a-b ... osv.",
			"Sveriges riksdag, s.k. EU-frågor och 1990-talets IT-bubbla.",
		}},
	}
	type tok struct {
		orth string
		idx  int
		ws   bool
		norm string
	}
	dump := func(tk *tokenizer.Tokenizer, text string) []tok {
		var out []tok
		for _, x := range tk.Tokenize(text) {
			out = append(out, tok{x.Orth, x.Idx, x.WS, x.NormOverride})
		}
		return out
	}
	for _, tc := range cases {
		t.Run(tc.model, func(t *testing.T) {
			path := filepath.Join(modelRoot, tc.model, "tokenizer")
			if _, err := os.Stat(path); err != nil {
				t.Skipf("%s not downloaded", tc.model)
			}
			fromBundle, err := tokenizer.LoadRules(path)
			require.NoError(t, err)
			compiled, err := tc.make()
			require.NoError(t, err)
			for _, text := range tc.texts {
				require.Equal(t, dump(tokenizer.New(compiled), text), dump(tokenizer.New(fromBundle), text), "text %q", text)
			}
		})
	}
}
