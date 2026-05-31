package pipeline_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/bioshock/gospacy/v3/bundle"
)

// TestNER_RealBundleSM_StrictMatch is the sm counterpart of the md NER
// differential. Until now only en_core_web_md exercised NER.Apply end-to-end;
// the sm path (whose vector-free tok2vec drives a different set of weights)
// was never differentiated against Python, so an sm-only NER regression would
// have passed silently. This closes that gap.
//
// Why strict 100%: NER decoding is a deterministic greedy BILUO transition
// system (beam_width=1) over a PrecomputableAffine+Linear scorer — identical
// inputs produce identical outputs. gospacy-sm must reproduce spaCy-sm
// exactly; any divergence is a real port bug, not noise.
//
// Golden: testdata/golden/entities_cases.json, regenerated via
// `testharness/.venv/bin/python testharness/dump_entities_cases.py`
// (GOSPACY_MODEL defaults to en_core_web_sm). On these 8 fixture sentences
// spaCy-sm and spaCy-md happen to emit identical entities, but the two Go
// forward passes run different weights, so this remains an independent check.
//
// SKIPped when en_core_web_sm is not downloaded.
func TestNER_RealBundleSM_StrictMatch(t *testing.T) {
	bundlePath := filepath.Join("..", "testdata", "models", "en_core_web_sm")
	if _, err := os.Stat(filepath.Join(bundlePath, "meta.json")); err != nil {
		t.Skipf("en_core_web_sm not present: %s", bundlePath)
	}
	rawGold, err := os.ReadFile(filepath.Join("..", "testdata", "golden", "entities_cases.json"))
	require.NoError(t, err)
	type goldenTok struct {
		Text    string `json:"text"`
		EntIOB  string `json:"ent_iob"`
		EntType string `json:"ent_type"`
	}
	var golden map[string][]goldenTok
	require.NoError(t, json.Unmarshal(rawGold, &golden))
	require.Len(t, golden, 8)

	rawCases, err := os.ReadFile(filepath.Join("..", "testharness", "pipeline_cases.json"))
	require.NoError(t, err)
	var casesFile struct {
		Cases []struct {
			ID   string `json:"id"`
			Text string `json:"text"`
		} `json:"cases"`
	}
	require.NoError(t, json.Unmarshal(rawCases, &casesFile))
	require.Len(t, casesFile.Cases, 8)

	b, err := bundle.FromDisk(bundlePath)
	require.NoError(t, err)
	ss := b.Vocab.StringStore()

	// Map gospacy's internal EntIOB code → spaCy's IOB letter. Internal
	// 0 = missing, 1 = I, 2 = O, 3 = B; spaCy's ent_iob_ exposes
	// "" / "I" / "O" / "B" at inference. (L is collapsed to I — see
	// BiluoApply.LAST sets entIOB=1.)
	iobLetter := func(code uint8) string {
		switch code {
		case 0:
			return ""
		case 1:
			return "I"
		case 2:
			return "O"
		case 3:
			return "B"
		}
		return "?"
	}

	matchIOB, matchType, total := 0, 0, 0
	for _, c := range casesFile.Cases {
		want, ok := golden[c.ID]
		require.Truef(t, ok, "missing golden for %s", c.ID)
		d, err := b.Pipe(c.Text)
		require.NoErrorf(t, err, "Pipe(%q)", c.Text)
		require.Equal(t, len(want), d.NumTokens(),
			"case %s: tokenizer produced %d tokens, golden %d", c.ID, d.NumTokens(), len(want))
		for i, w := range want {
			total++
			gotIOB := iobLetter(d.Tokens[i].EntIOB)
			var gotType string
			if d.Tokens[i].EntType != 0 {
				gotType, _ = ss.Lookup(d.Tokens[i].EntType)
			}
			if gotIOB == w.EntIOB {
				matchIOB++
			} else {
				t.Logf("sm IOB  case %s tok %d (%q): want=%q got=%q", c.ID, i, w.Text, w.EntIOB, gotIOB)
			}
			if gotType == w.EntType {
				matchType++
			} else {
				t.Logf("sm TYPE case %s tok %d (%q): want=%q got=%q", c.ID, i, w.Text, w.EntType, gotType)
			}
		}
	}
	t.Logf("sm NER IOB = %d/%d, Type = %d/%d", matchIOB, total, matchType, total)
	require.Equalf(t, total, matchIOB, "sm NER IOB: %d/%d", matchIOB, total)
	require.Equalf(t, total, matchType, "sm NER Type: %d/%d", matchType, total)
}
