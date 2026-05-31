// Package testassets locates the large, gitignored test assets (the downloaded
// spaCy models and corpora) and hosts a CI sentinel that fails loud when they
// are expected but absent.
//
// Most of gospacy's high-value tests are differential: they load a real
// en_core_web_{sm,md,lg} bundle (or a regenerated 10k-corpus golden) and assert
// bit/near-exact parity with spaCy. Those assets are gitignored and only
// present after `make download-assets` + fixture regeneration. Each such test
// guards itself with `os.Stat(...) → t.Skipf(...)`, so in a checkout without
// assets they all silently skip and the suite still reports PASS — fine for the
// deliberate pure-Go `test` lane, but dangerous in the job that is *supposed*
// to have the assets: a broken download would skip the entire integration
// surface and still go green. The sentinel in testassets_test.go closes that
// hole (see GOSPACY_REQUIRE_ASSETS).
package testassets

import (
	"path/filepath"
	"runtime"
)

// Root returns the repository root, resolved from this file's compile-time
// path so it is independent of the running test's working directory.
func Root() string {
	_, file, _, _ := runtime.Caller(0)
	return filepath.Join(filepath.Dir(file), "..", "..")
}
