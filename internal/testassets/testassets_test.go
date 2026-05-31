package testassets

import (
	"os"
	"path/filepath"
	"testing"
)

// EnforceEnv flips missing-asset handling from "skip" to "fail". It is set on
// the CI job that downloads assets (the diff-smoke job) and by `make
// test-assets`, so a silent download/regeneration failure becomes a loud test
// failure instead of a green run that quietly skipped the entire
// model-dependent suite (CLAUDE.md Rule 12: fail loud).
const EnforceEnv = "GOSPACY_REQUIRE_ASSETS"

// requiredAssets are the gitignored artifacts that `make download-assets` (and
// the diff-smoke fixture regeneration) are expected to produce. If any is
// missing while EnforceEnv is set, the model/corpus-dependent tests across the
// repo would silently t.Skip; this sentinel turns that into a hard failure.
var requiredAssets = []struct{ path, producedBy string }{
	{"testdata/models/en_core_web_sm/meta.json", "make download-assets"},
	{"testdata/models/en_core_web_md/meta.json", "make download-assets"},
	{"testdata/models/en_core_web_lg/meta.json", "make download-assets"},
	{"testdata/corpora/ud-english-ewt", "make download-assets"},
	{"testdata/corpora/tokenizer-10k.txt", "testharness/build_tokenizer_corpus.py"},
	{"testdata/golden/tokens-tokenizer-10k.json", "make diff-test (dump_all.py)"},
}

// TestRequiredAssetsPresent fails loud — instead of letting the ~26 model- and
// corpus-dependent tests silently t.Skip — when EnforceEnv is set but the
// expected assets are missing. With EnforceEnv unset (the pure-Go `test` job
// and a bare `make test`) it skips, preserving the deliberate assets-optional
// fast lane.
func TestRequiredAssetsPresent(t *testing.T) {
	if os.Getenv(EnforceEnv) == "" {
		t.Skipf("%s unset; asset presence not enforced (set it, or run `make test-assets`)", EnforceEnv)
	}
	root := Root()
	for _, a := range requiredAssets {
		if _, err := os.Stat(filepath.Join(root, a.path)); err != nil {
			t.Errorf("required asset missing: %s (produced by %q): %v", a.path, a.producedBy, err)
		}
	}
}
