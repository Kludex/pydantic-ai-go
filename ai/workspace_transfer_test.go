//go:build unix

package ai_test

import (
	"context"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"

	"github.com/Kludex/pydantic-ai-go/ai"
)

// filesOnly exposes a local backend's file methods and Realpath, but no native Move or Copy,
// so Workspace builds them from file methods. fail, when set, injects a failure into an operation.
type filesOnly struct {
	local *ai.LocalWorkspaceBackend
	fail  func(operation, name string) error
}

func (b *filesOnly) check(operation, name string) error {
	if b.fail == nil {
		return nil
	}
	return b.fail(operation, name)
}

func (b *filesOnly) Ref() *ai.WorkspaceRef { return b.local.Ref() }
func (b *filesOnly) WorkingDir(ctx context.Context) (string, error) {
	return b.local.WorkingDir(ctx)
}

func (b *filesOnly) ReadBytes(ctx context.Context, name string) ([]byte, error) {
	if err := b.check("read", name); err != nil {
		return nil, err
	}
	return b.local.ReadBytes(ctx, name)
}

func (b *filesOnly) WriteBytes(ctx context.Context, name string, data []byte) error {
	if err := b.check("write", name); err != nil {
		return err
	}
	return b.local.WriteBytes(ctx, name, data)
}

func (b *filesOnly) Stat(ctx context.Context, name string) (ai.FileEntry, error) {
	if err := b.check("stat", name); err != nil {
		return ai.FileEntry{}, err
	}
	return b.local.Stat(ctx, name)
}

func (b *filesOnly) ListDir(ctx context.Context, name string) ([]ai.FileEntry, error) {
	if err := b.check("list", name); err != nil {
		return nil, err
	}
	return b.local.ListDir(ctx, name)
}

func (b *filesOnly) MakeDir(ctx context.Context, name string) error {
	if err := b.check("mkdir", name); err != nil {
		return err
	}
	return b.local.MakeDir(ctx, name)
}

func (b *filesOnly) Remove(ctx context.Context, name string) error {
	if err := b.check("remove", name); err != nil {
		return err
	}
	return b.local.Remove(ctx, name)
}

func (b *filesOnly) Exists(ctx context.Context, name string) (bool, error) {
	return b.local.Exists(ctx, name)
}

func (b *filesOnly) Realpath(ctx context.Context, name string) (string, error) {
	if err := b.check("realpath", name); err != nil {
		return "", err
	}
	return b.local.Realpath(ctx, name)
}

type filesWithMove struct{ *filesOnly }

func (b filesWithMove) Move(ctx context.Context, src, dst string) error {
	if err := b.check("move", dst); err != nil {
		return err
	}
	return b.local.Move(ctx, src, dst)
}

type filesWithCopy struct{ *filesOnly }

func (b filesWithCopy) Copy(ctx context.Context, src, dst string) error {
	return b.local.Copy(ctx, src, dst)
}

var errInjected = errors.New("injected")

func failOn(operation string, match func(name string) bool) func(string, string) error {
	return func(op, name string) error {
		if op == operation && match(name) {
			return errInjected
		}
		return nil
	}
}

func isTemporary(name string) bool { return strings.HasPrefix(filepath.Base(name), ".pydantic-ai-") }

func transferBackends(t *testing.T) map[string]func() (*ai.Workspace, *filesOnly, string) {
	return map[string]func() (*ai.Workspace, *filesOnly, string){
		"local": func() (*ai.Workspace, *filesOnly, string) {
			local, _, root := localWorkspace(t)
			return ai.NewWorkspace(local), &filesOnly{local: local}, root
		},
		"file methods": func() (*ai.Workspace, *filesOnly, string) {
			local, _, root := localWorkspace(t)
			backend := &filesOnly{local: local}
			return ai.NewWorkspace(backend), backend, root
		},
		"file methods with move": func() (*ai.Workspace, *filesOnly, string) {
			local, _, root := localWorkspace(t)
			backend := &filesOnly{local: local}
			return ai.NewWorkspace(filesWithMove{backend}), backend, root
		},
		"file methods with copy": func() (*ai.Workspace, *filesOnly, string) {
			local, _, root := localWorkspace(t)
			backend := &filesOnly{local: local}
			return ai.NewWorkspace(filesWithCopy{backend}), backend, root
		},
		"wrapped": func() (*ai.Workspace, *filesOnly, string) {
			local, w, root := localWorkspace(t)
			return ai.NewWorkspace(w), &filesOnly{local: local}, root
		},
	}
}

// tree maps every entry under root to its contents, or "/" for a directory.
func tree(t *testing.T, root string) map[string]string {
	t.Helper()
	entries := map[string]string{}
	err := filepath.WalkDir(root, func(name string, entry fs.DirEntry, err error) error {
		if err != nil || name == root {
			return err
		}
		relative, _ := filepath.Rel(root, name)
		switch {
		case entry.Type()&fs.ModeSymlink != 0:
			target, _ := os.Readlink(name)
			entries[relative] = "-> " + target
		case entry.IsDir():
			entries[relative] = "/"
		case !entry.Type().IsRegular():
			entries[relative] = "special"
		default:
			data, _ := os.ReadFile(name)
			entries[relative] = string(data)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return entries
}

func writeTree(t *testing.T, root string, files map[string]string) {
	t.Helper()
	for name, content := range files {
		name = filepath.Join(root, name)
		if err := os.MkdirAll(filepath.Dir(name), 0o755); err != nil {
			t.Fatal(err)
		}
		if content == "/" {
			if err := os.MkdirAll(name, 0o755); err != nil {
				t.Fatal(err)
			}
			continue
		}
		if err := os.WriteFile(name, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

func assertTree(t *testing.T, root string, want map[string]string) {
	t.Helper()
	got := tree(t, root)
	for name := range got {
		if isTemporary(name) {
			t.Fatalf("temporary left behind: %v", got)
		}
	}
	if len(got) != len(want) {
		t.Fatalf("tree = %v, want %v", got, want)
	}
	for name, content := range want {
		if got[name] != content {
			t.Fatalf("tree = %v, want %v", got, want)
		}
	}
}

func TestWorkspaceMoveAndCopy(t *testing.T) {
	ctx := context.Background()
	for name, build := range transferBackends(t) {
		t.Run(name, func(t *testing.T) {
			t.Run("move a file creating parents and replacing a file", func(t *testing.T) {
				w, _, root := build()
				writeTree(t, root, map[string]string{"a.txt": "a", "b.txt": "old"})
				if err := w.Move(ctx, "a.txt", "new/dir/a.txt"); err != nil {
					t.Fatal(err)
				}
				assertTree(t, root, map[string]string{"b.txt": "old", "new": "/", "new/dir": "/", "new/dir/a.txt": "a"})
				if err := w.Move(ctx, "new/dir/a.txt", "b.txt"); err != nil {
					t.Fatal(err)
				}
				assertTree(t, root, map[string]string{"b.txt": "a", "new": "/", "new/dir": "/"})
			})
			t.Run("move a directory tree", func(t *testing.T) {
				w, _, root := build()
				writeTree(t, root, map[string]string{"src/top.txt": "top", "src/sub/deep.txt": "deep", "src/empty": "/"})
				if err := w.Move(ctx, "src", "out/dst"); err != nil {
					t.Fatal(err)
				}
				assertTree(t, root, map[string]string{
					"out": "/", "out/dst": "/", "out/dst/empty": "/", "out/dst/sub": "/",
					"out/dst/sub/deep.txt": "deep", "out/dst/top.txt": "top",
				})
			})
			t.Run("copy a file creating parents and replacing a file", func(t *testing.T) {
				w, _, root := build()
				writeTree(t, root, map[string]string{"a.txt": "a", "b.txt": "old"})
				if err := w.Copy(ctx, "a.txt", "b.txt"); err != nil {
					t.Fatal(err)
				}
				if err := w.Copy(ctx, "a.txt", "new/c.txt"); err != nil {
					t.Fatal(err)
				}
				assertTree(t, root, map[string]string{"a.txt": "a", "b.txt": "a", "new": "/", "new/c.txt": "a"})
			})
			t.Run("copy a directory tree", func(t *testing.T) {
				w, _, root := build()
				files := map[string]string{"src/top.txt": "top", "src/sub/deep.txt": "deep", "src/empty": "/"}
				writeTree(t, root, files)
				if err := w.Copy(ctx, "src", "out/dst"); err != nil {
					t.Fatal(err)
				}
				assertTree(t, root, map[string]string{
					"out": "/", "out/dst": "/", "out/dst/empty": "/", "out/dst/sub": "/",
					"out/dst/sub/deep.txt": "deep", "out/dst/top.txt": "top",
					"src": "/", "src/empty": "/", "src/sub": "/", "src/sub/deep.txt": "deep", "src/top.txt": "top",
				})
			})
			t.Run("refuse what they never do", func(t *testing.T) {
				w, _, root := build()
				writeTree(t, root, map[string]string{"dir/sub": "/", "file.txt": "f"})
				resolved, err := filepath.EvalSymlinks(root)
				if err != nil {
					t.Fatal(err)
				}
				before := tree(t, root)
				for verb, operation := range map[string]func(context.Context, string, string) error{
					"move": w.Move, "copy": w.Copy,
				} {
					if err := operation(ctx, "missing.txt", "x.txt"); !errors.Is(err, fs.ErrNotExist) {
						t.Fatalf("%s missing: %v", verb, err)
					}
					for _, ancestor := range []string{".", resolved, filepath.Dir(resolved), "/"} {
						if err := operation(ctx, ancestor, "elsewhere"); err == nil {
							t.Fatalf("%s %q succeeded", verb, ancestor)
						}
					}
					if err := operation(ctx, "dir", "dir/sub/inner"); err == nil {
						t.Fatalf("%s into itself succeeded", verb)
					}
					if err := operation(ctx, "dir", "DIR/inner"); err == nil {
						t.Fatalf("%s into itself in another case succeeded", verb)
					}
					if err := operation(ctx, "file.txt", "file.txt"); err == nil {
						t.Fatalf("%s onto itself succeeded", verb)
					}
					if err := operation(ctx, "file.txt", "dir"); !errors.Is(err, syscall.EISDIR) {
						t.Fatalf("%s onto a directory: %v", verb, err)
					}
					if err := operation(ctx, "dir", "file.txt"); !errors.Is(err, syscall.ENOTDIR) {
						t.Fatalf("%s a directory onto a file: %v", verb, err)
					}
				}
				assertTree(t, root, before)
			})
			t.Run("replace a symlink at dst, not its target", func(t *testing.T) {
				w, _, root := build()
				writeTree(t, root, map[string]string{"a.txt": "a", "b.txt": "b"})
				for link, target := range map[string]string{"to_a": "a.txt", "to_b": "b.txt"} {
					if err := os.Symlink(target, filepath.Join(root, link)); err != nil {
						t.Fatal(err)
					}
				}
				if err := w.Copy(ctx, "a.txt", "to_b"); err != nil {
					t.Fatal(err)
				}
				if err := w.Move(ctx, "a.txt", "to_a"); err != nil {
					t.Fatal(err)
				}
				assertTree(t, root, map[string]string{"b.txt": "b", "to_a": "a", "to_b": "a"})
			})
			t.Run("move a file to another case", func(t *testing.T) {
				w, _, root := build()
				writeTree(t, root, map[string]string{"a.txt": "a"})
				if err := w.Move(ctx, "a.txt", "A.txt"); err != nil {
					t.Fatal(err)
				}
				assertTree(t, root, map[string]string{"A.txt": "a"})
			})
		})
	}
}

func TestWorkspaceTransferSymlinkedDirectories(t *testing.T) {
	ctx := context.Background()
	for name, build := range transferBackends(t) {
		t.Run(name, func(t *testing.T) {
			native := map[string]bool{
				"copy": name == "local" || name == "wrapped" || name == "file methods with copy",
				"move": name != "file methods",
			}
			w, _, root := build()
			writeTree(t, root, map[string]string{"src/a.txt": "a"})
			if err := os.Symlink(".", filepath.Join(root, "src/loop")); err != nil {
				t.Fatal(err)
			}
			for verb, operation := range map[string]func(context.Context, string, string) error{
				"copy": w.Copy, "move": w.Move,
			} {
				err := operation(ctx, "src", "dst")
				if exists, _ := w.Exists(ctx, "dst"); native[verb] != (err == nil) || native[verb] != exists {
					t.Fatalf("%s a tree holding a directory symlink: %v", verb, err)
				}
				if native[verb] {
					if got := tree(t, filepath.Join(root, "dst")); got["loop"] != "-> ." || got["a.txt"] != "a" {
						t.Fatalf("%s did not keep the link: %v", verb, got)
					}
					if verb == "move" {
						return
					}
					if err := w.Remove(ctx, "dst"); err != nil {
						t.Fatal(err)
					}
				}
			}
			if got := tree(t, filepath.Join(root, "src")); got["a.txt"] != "a" {
				t.Fatalf("refused transfer changed the source: %v", got)
			}
		})
	}
	for name, build := range transferBackends(t) {
		t.Run(name+"/a symlink to a directory is never copied into its target", func(t *testing.T) {
			w, _, root := build()
			writeTree(t, root, map[string]string{"src/a.txt": "a"})
			if err := os.Symlink("src", filepath.Join(root, "link")); err != nil {
				t.Fatal(err)
			}
			for _, operation := range []func(context.Context, string, string) error{w.Copy, w.Move} {
				if err := operation(ctx, "link", "src/out"); err != nil {
					if exists, _ := w.Exists(ctx, "src/out"); exists {
						t.Fatalf("refused copy left src/out: %v", err)
					}
					continue
				}
				if target, err := os.Readlink(filepath.Join(root, "src/out")); err != nil || target != "src" {
					t.Fatalf("not moved or copied as the link itself: %q %v", target, err)
				}
				if err := os.Remove(filepath.Join(root, "src/out")); err != nil {
					t.Fatal(err)
				}
			}
		})
	}
}

func TestWorkspaceTransferPolicies(t *testing.T) {
	ctx := context.Background()
	_, w, root := localWorkspace(t)
	writeTree(t, root, map[string]string{"a.txt": "a"})
	readonly := ai.ReadOnlyWorkspace(w)
	for _, operation := range []func(context.Context, string, string) error{readonly.Move, readonly.Copy} {
		if err := operation(ctx, "a.txt", "b.txt"); !errors.Is(err, ai.ErrWorkspaceReadOnly) {
			t.Fatalf("read-only transfer: %v", err)
		}
	}
	unsupported := ai.NewWorkspace(directoryWorkspace{})
	for _, operation := range []func(context.Context, string, string) error{unsupported.Move, unsupported.Copy} {
		if err := operation(ctx, "a.txt", "b.txt"); !errors.Is(err, ai.ErrWorkspaceUnsupported) {
			t.Fatalf("unsupported transfer: %v", err)
		}
		if err := ai.UnavailableWorkspace("gone").Move(ctx, "a", "b"); !errors.Is(err, ai.ErrWorkspaceUnavailable) {
			t.Fatalf("unavailable transfer: %v", err)
		}
		if err := w.Copy(ctx, "\x00", "b"); err == nil {
			t.Fatal("NUL source accepted")
		}
		if err := w.Copy(ctx, "a.txt", "\x00"); err == nil {
			t.Fatal("NUL destination accepted")
		}
	}
	assertTree(t, root, map[string]string{"a.txt": "a"})
}

func TestWorkspaceTransferFailures(t *testing.T) {
	ctx := context.Background()
	setup := func(t *testing.T, files map[string]string) (*filesOnly, string) {
		local, _, root := localWorkspace(t)
		writeTree(t, root, files)
		return &filesOnly{local: local}, root
	}
	for _, test := range []struct {
		name     string
		files    map[string]string
		wrap     func(*filesOnly) ai.WorkspaceBackend
		fail     func(string, string) error
		transfer func(*ai.Workspace) error
		want     map[string]string
	}{
		{
			name: "resolving the source parent", files: map[string]string{"a.txt": "a"},
			fail:     failOn("realpath", func(name string) bool { return true }),
			transfer: func(w *ai.Workspace) error { return w.Move(ctx, "a.txt", "b.txt") },
			want:     map[string]string{"a.txt": "a"},
		},
		{
			name: "resolving the destination parent", files: map[string]string{"a.txt": "a"},
			fail:     failOn("realpath", func(name string) bool { return strings.HasSuffix(name, "/out") }),
			transfer: func(w *ai.Workspace) error { return w.Move(ctx, "a.txt", "out/b.txt") },
			want:     map[string]string{"a.txt": "a"},
		},
		{
			name: "checking the destination", files: map[string]string{"a.txt": "a"},
			fail:     failOn("stat", func(name string) bool { return strings.HasSuffix(name, "/b.txt") }),
			transfer: func(w *ai.Workspace) error { return w.Move(ctx, "a.txt", "b.txt") },
			want:     map[string]string{"a.txt": "a"},
		},
		{
			name: "copying before removing", files: map[string]string{"a.txt": "a"},
			fail:     failOn("write", func(name string) bool { return strings.HasSuffix(name, "/b.txt") }),
			transfer: func(w *ai.Workspace) error { return w.Move(ctx, "a.txt", "b.txt") },
			want:     map[string]string{"a.txt": "a"},
		},
		{
			name: "reading a file to copy", files: map[string]string{"a.txt": "a"},
			fail:     failOn("read", func(string) bool { return true }),
			transfer: func(w *ai.Workspace) error { return w.Copy(ctx, "a.txt", "b.txt") },
			want:     map[string]string{"a.txt": "a"},
		},
		{
			name: "resolving a copy's destination", files: map[string]string{"a.txt": "a"},
			fail: func() func(string, string) error {
				calls := 0
				return func(op, name string) error {
					if op == "realpath" && strings.HasSuffix(name, "/b.txt") {
						calls++
						if calls == 1 {
							return errInjected
						}
					}
					return nil
				}
			}(),
			transfer: func(w *ai.Workspace) error { return w.Copy(ctx, "a.txt", "b.txt") },
			want:     map[string]string{"a.txt": "a"},
		},
		{
			name: "resolving a copy's destination parent", files: map[string]string{"a.txt": "a"},
			fail: func() func(string, string) error {
				calls := 0
				return func(op, name string) error {
					if op == "realpath" && !strings.HasSuffix(name, ".txt") {
						if calls++; calls == 3 {
							return errInjected
						}
					}
					return nil
				}
			}(),
			transfer: func(w *ai.Workspace) error { return w.Copy(ctx, "a.txt", "b.txt") },
			want:     map[string]string{"a.txt": "a"},
		},
		{
			name: "staging beside a symlink", files: map[string]string{"a.txt": "a", "b.txt": "b"},
			fail:     failOn("write", isTemporary),
			transfer: func(w *ai.Workspace) error { return w.Copy(ctx, "a.txt", "to_b") },
			want:     map[string]string{"a.txt": "a", "b.txt": "b", "to_b": "-> b.txt"},
		},
		{
			name: "removing a symlink to replace", files: map[string]string{"a.txt": "a", "b.txt": "b"},
			fail:     failOn("remove", func(name string) bool { return strings.HasSuffix(name, "/to_b") }),
			transfer: func(w *ai.Workspace) error { return w.Copy(ctx, "a.txt", "to_b") },
			want:     map[string]string{"a.txt": "a", "b.txt": "b", "to_b": "-> b.txt"},
		},
		{
			name: "staging before a native move", files: map[string]string{"a.txt": "a"},
			wrap:     func(b *filesOnly) ai.WorkspaceBackend { return filesWithMove{b} },
			fail:     failOn("write", isTemporary),
			transfer: func(w *ai.Workspace) error { return w.Copy(ctx, "a.txt", "b.txt") },
			want:     map[string]string{"a.txt": "a"},
		},
		{
			name: "moving a staged copy into place", files: map[string]string{"a.txt": "a"},
			wrap:     func(b *filesOnly) ai.WorkspaceBackend { return filesWithMove{b} },
			fail:     failOn("move", func(string) bool { return true }),
			transfer: func(w *ai.Workspace) error { return w.Copy(ctx, "a.txt", "b.txt") },
			want:     map[string]string{"a.txt": "a"},
		},
		{
			name: "a native copy before removing", files: map[string]string{"a.txt": "a", "dir": "/"},
			wrap: func(b *filesOnly) ai.WorkspaceBackend { return filesWithCopy{b} },
			transfer: func(w *ai.Workspace) error {
				if err := os.Chmod(filepath.Join(w.Ref().ID, "dir"), 0o500); err != nil {
					return err
				}
				defer func() { _ = os.Chmod(filepath.Join(w.Ref().ID, "dir"), 0o755) }()
				return w.Move(ctx, "a.txt", "dir/b.txt")
			},
			want: map[string]string{"a.txt": "a", "dir": "/"},
		},
		{
			name: "planning a tree", files: map[string]string{"src/a.txt": "a"},
			fail:     failOn("realpath", func(name string) bool { return strings.HasSuffix(name, "/src") }),
			transfer: func(w *ai.Workspace) error { return w.Copy(ctx, "src", "dst") },
			want:     map[string]string{"src": "/", "src/a.txt": "a"},
		},
		{
			name: "planning a tree's destination", files: map[string]string{"src/a.txt": "a"},
			fail: func() func(string, string) error {
				calls := 0
				return func(op, name string) error {
					if op == "realpath" && !strings.HasSuffix(name, "/src") && !strings.HasSuffix(name, "/dst") {
						if calls++; calls == 3 {
							return errInjected
						}
					}
					return nil
				}
			}(),
			transfer: func(w *ai.Workspace) error { return w.Copy(ctx, "src", "dst") },
			want:     map[string]string{"src": "/", "src/a.txt": "a"},
		},
		{
			name: "listing a tree", files: map[string]string{"src/a.txt": "a"},
			fail:     failOn("list", func(string) bool { return true }),
			transfer: func(w *ai.Workspace) error { return w.Copy(ctx, "src", "dst") },
			want:     map[string]string{"src": "/", "src/a.txt": "a"},
		},
		{
			name: "resolving a directory in a tree", files: map[string]string{"src/sub/a.txt": "a"},
			fail:     failOn("realpath", func(name string) bool { return strings.HasSuffix(name, "/sub") }),
			transfer: func(w *ai.Workspace) error { return w.Copy(ctx, "src", "dst") },
			want:     map[string]string{"src": "/", "src/sub": "/", "src/sub/a.txt": "a"},
		},
		{
			name: "making a directory in a tree", files: map[string]string{"src/sub/a.txt": "a"},
			fail:     failOn("mkdir", func(name string) bool { return strings.HasSuffix(name, "/sub") }),
			transfer: func(w *ai.Workspace) error { return w.Copy(ctx, "src", "dst") },
			want:     map[string]string{"src": "/", "src/sub": "/", "src/sub/a.txt": "a"},
		},
		{
			name: "copying a file in a tree", files: map[string]string{"src/sub/a.txt": "a", "src/b.txt": "b"},
			fail:     failOn("write", func(name string) bool { return strings.HasSuffix(name, "/a.txt") }),
			transfer: func(w *ai.Workspace) error { return w.Copy(ctx, "src", "dst") },
			want:     map[string]string{"src": "/", "src/sub": "/", "src/sub/a.txt": "a", "src/b.txt": "b"},
		},
		{
			name: "reading for a case-only move", files: map[string]string{"a.txt": "a"},
			fail:     failOn("read", func(string) bool { return true }),
			transfer: func(w *ai.Workspace) error { return w.Move(ctx, "a.txt", "A.txt") },
			want:     map[string]string{"a.txt": "a"},
		},
		{
			name: "staging a case-only move", files: map[string]string{"a.txt": "a"},
			fail:     failOn("write", isTemporary),
			transfer: func(w *ai.Workspace) error { return w.Move(ctx, "a.txt", "A.txt") },
			want:     map[string]string{"a.txt": "a"},
		},
		{
			name: "removing the source of a case-only move", files: map[string]string{"a.txt": "a"},
			fail:     failOn("remove", func(name string) bool { return strings.HasSuffix(name, "/a.txt") }),
			transfer: func(w *ai.Workspace) error { return w.Move(ctx, "a.txt", "A.txt") },
			want:     map[string]string{"a.txt": "a"},
		},
		{
			name: "writing the new case puts the file back", files: map[string]string{"a.txt": "a"},
			fail:     failOn("write", func(name string) bool { return strings.HasSuffix(name, "/A.txt") }),
			transfer: func(w *ai.Workspace) error { return w.Move(ctx, "a.txt", "A.txt") },
			want:     map[string]string{"a.txt": "a"},
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			backend, root := setup(t, test.files)
			if test.name == "staging beside a symlink" || test.name == "removing a symlink to replace" {
				if err := os.Symlink("b.txt", filepath.Join(root, "to_b")); err != nil {
					t.Fatal(err)
				}
			}
			backend.fail = test.fail
			var wrapped ai.WorkspaceBackend = backend
			if test.wrap != nil {
				wrapped = test.wrap(backend)
			}
			if err := test.transfer(ai.NewWorkspace(wrapped)); err == nil {
				t.Fatal("expected the transfer to fail")
			}
			assertTree(t, root, test.want)
		})
	}

	t.Run("a failed restore keeps the temporary", func(t *testing.T) {
		backend, root := setup(t, map[string]string{"a.txt": "a"})
		backend.fail = func(op, name string) error {
			if op == "write" && !isTemporary(name) {
				return errInjected
			}
			return nil
		}
		if err := ai.NewWorkspace(backend).Move(ctx, "a.txt", "A.txt"); err == nil {
			t.Fatal("expected the move to fail")
		}
		got := tree(t, root)
		if len(got) != 1 || !slices.ContainsFunc(slices.Collect(func(yield func(string) bool) {
			for name, content := range got {
				if !yield(name) || content != "a" {
					return
				}
			}
		}), isTemporary) {
			t.Fatalf("the only copy was lost: %v", got)
		}
	})

	t.Run("an odd listing entry", func(t *testing.T) {
		local, _, root := localWorkspace(t)
		writeTree(t, root, map[string]string{"src/a.txt": "a"})
		w := ai.NewWorkspace(&oddListing{filesOnly: &filesOnly{local: local}})
		if err := w.Copy(ctx, "src", "dst"); !errors.Is(err, ai.ErrWorkspace) {
			t.Fatalf("odd listing: %v", err)
		}
		assertTree(t, root, map[string]string{"src": "/", "src/a.txt": "a"})
	})
}

// oddListing reports a name with a line break, as a listing parsed from text might split.
type oddListing struct{ *filesOnly }

func (b *oddListing) ListDir(ctx context.Context, name string) ([]ai.FileEntry, error) {
	return []ai.FileEntry{{Name: "a\nb", Path: name + "/a\nb"}}, nil
}

func TestLocalWorkspaceTransferEdges(t *testing.T) {
	ctx := context.Background()
	local, w, root := localWorkspace(t)
	writeTree(t, root, map[string]string{"bin": "#!/bin/sh", "ro/file": "x"})
	resolved, err := filepath.EvalSymlinks(root)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(filepath.Join(root, "bin"), 0o755|os.ModeSetuid); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(filepath.Join(root, "ro"), 0o555); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(filepath.Join(root, "ro"), 0o755) })
	if err := w.Copy(ctx, "bin", "bin-copy"); err != nil {
		t.Fatal(err)
	}
	if info, err := os.Stat(filepath.Join(root, "bin-copy")); err != nil || info.Mode() != 0o755 {
		t.Fatalf("copy kept setuid or lost mode: %v %v", info.Mode(), err)
	}
	if err := w.Copy(ctx, "ro", "ro-copy"); err != nil {
		t.Fatal(err)
	}
	if info, err := os.Stat(filepath.Join(root, "ro-copy")); err != nil || info.Mode().Perm() != 0o555 {
		t.Fatalf("read-only directory copy: %v %v", info.Mode(), err)
	}
	_ = os.Chmod(filepath.Join(root, "ro-copy"), 0o755)
	if err := syscall.Mkfifo(filepath.Join(root, "pipe"), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, src := range []string{"pipe", "ro-copy"} {
		if src == "ro-copy" {
			if err := syscall.Mkfifo(filepath.Join(root, "ro-copy/pipe"), 0o600); err != nil {
				t.Fatal(err)
			}
		}
		if err := w.Copy(ctx, src, "fifo-copy"); err == nil {
			t.Fatalf("copied a FIFO in %q", src)
		}
	}
	for _, operation := range []func(context.Context, string, string) error{local.Move, local.Copy} {
		if err := operation(ctx, "relative", resolved+"/x"); err == nil {
			t.Fatal("relative backend source accepted")
		}
		if err := operation(ctx, resolved+"/bin", "relative"); err == nil {
			t.Fatal("relative backend destination accepted")
		}
		if err := operation(ctx, resolved+"/missing", resolved+"/x"); !errors.Is(err, fs.ErrNotExist) {
			t.Fatalf("missing backend source: %v", err)
		}
		if err := operation(ctx, resolved+"/bin", resolved+"/bin/child"); err == nil {
			t.Fatal("created a parent over a file")
		}
	}
	if err := local.Copy(ctx, resolved+"/ro", resolved+"/ro/child"); err == nil {
		t.Fatal("staged a copy in a read-only directory")
	}
	if err := local.Copy(ctx, resolved+"/bin", resolved+"/ro-copy"); !errors.Is(err, syscall.EISDIR) &&
		!errors.Is(err, syscall.EEXIST) {
		t.Fatalf("renamed a copy onto a directory: %v", err)
	}
	unreadable := filepath.Join(root, "unreadable")
	writeTree(t, root, map[string]string{"unreadable/file": "x", "secret": "x", "holder/secret": "x"})
	for _, name := range []string{unreadable, filepath.Join(root, "secret"), filepath.Join(root, "holder/secret")} {
		if err := os.Chmod(name, 0); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = os.Chmod(name, 0o755) })
		if os.Geteuid() == 0 {
			t.Skip("root reads unreadable files")
		}
		source := name
		if strings.HasSuffix(name, "holder/secret") {
			source = filepath.Dir(name)
		}
		if err := local.Copy(ctx, source, resolved+"/unreadable-copy"); err == nil {
			t.Fatalf("copied unreadable %q", name)
		}
		if err := os.Chmod(name, 0o755); err != nil {
			t.Fatal(err)
		}
	}

	if _, err := os.Stat("/dev/shm"); err != nil {
		t.Skip("no second filesystem to move across")
	}
	other, err := os.MkdirTemp("/dev/shm", "workspace-")
	if err != nil {
		t.Skip("no second filesystem to move across")
	}
	t.Cleanup(func() { _ = os.RemoveAll(other) })
	writeTree(t, other, map[string]string{"tree/a.txt": "a", "single": "s"})
	if err := os.Symlink("a.txt", filepath.Join(other, "tree/link")); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"tree", "single"} {
		if err := local.Move(ctx, filepath.Join(other, name), resolved+"/across-"+name); err != nil {
			t.Fatal(err)
		}
	}
	got := tree(t, root)
	if got["across-tree/a.txt"] != "a" || got["across-tree/link"] != "-> a.txt" || got["across-single"] != "s" {
		t.Fatalf("move across filesystems: %v", got)
	}
	if entries, err := os.ReadDir(other); err != nil || len(entries) != 0 {
		t.Fatalf("move across filesystems left the source: %v %v", entries, err)
	}
	writeTree(t, other, map[string]string{"pipe-dir/ok": "x"})
	if err := syscall.Mkfifo(filepath.Join(other, "pipe-dir/pipe"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := local.Move(ctx, filepath.Join(other, "pipe-dir"), resolved+"/across-pipe"); err == nil {
		t.Fatal("moved a FIFO across filesystems")
	}
	if _, err := os.Stat(filepath.Join(other, "pipe-dir/ok")); err != nil {
		t.Fatalf("refused move removed the source: %v", err)
	}
}
