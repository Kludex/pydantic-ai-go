package ai

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
)

// LocalWorkspaceBackend uses host files and subprocesses. It is not a sandbox:
// paths and commands have the full permissions of this process. The caller owns
// the directory. A missing directory is reported on first use, never created.
type LocalWorkspaceBackend struct {
	directory string
	resolved  string
	env       map[string]string
	mu        sync.Mutex
}

// NewLocalWorkspaceBackend pins directory to an absolute path without I/O.
// Commands inherit only PATH, HOME, LANG, LC_ALL, LC_CTYPE and the supplied env.
// Only POSIX hosts support the local command termination contract.
func NewLocalWorkspaceBackend(directory string, env map[string]string) (*LocalWorkspaceBackend, error) {
	if err := localWorkspacePlatform(); err != nil { // pragma: no cover - exercised only on non-POSIX hosts.
		return nil, err
	}
	if directory == "~" || strings.HasPrefix(directory, "~/") {
		home, err := os.UserHomeDir()
		if err != nil {
			return nil, err
		}
		directory = filepath.Join(home, strings.TrimPrefix(directory, "~"))
	}
	if strings.ContainsRune(directory, 0) {
		return nil, fmt.Errorf("ai: workspace directory contains NUL")
	}
	absolute := directory
	if !filepath.IsAbs(absolute) {
		cwd, err := os.Getwd()
		if err != nil { // pragma: no cover - getcwd failure for a deleted directory is host-dependent.
			return nil, err
		}
		absolute = cwd + "/" + directory
	}
	if err := validateWorkspaceCommand(WorkspaceCommand{Shell: "true", Env: env}); err != nil {
		return nil, err
	}
	merged := map[string]string{}
	for _, name := range []string{"PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE"} {
		if value, ok := os.LookupEnv(name); ok {
			merged[name] = value
		}
	}
	maps.Copy(merged, env)
	return &LocalWorkspaceBackend{directory: absolute, env: merged}, nil
}

// Ref returns the directory identity, available even before first use.
func (b *LocalWorkspaceBackend) Ref() *WorkspaceRef {
	return &WorkspaceRef{Provider: "local", ID: filepath.Clean(b.directory)}
}

// WorkingDir validates and resolves the directory on first use.
func (b *LocalWorkspaceBackend) WorkingDir(ctx context.Context) (string, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.workingDir(ctx)
}

func (b *LocalWorkspaceBackend) workingDir(ctx context.Context) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	root := b.resolved
	if root == "" {
		var err error
		root, err = filepath.EvalSymlinks(b.directory)
		if err != nil {
			return "", fmt.Errorf("%w: %s: %w", ErrWorkspaceUnavailable, b.directory, err)
		}
	}
	info, err := os.Stat(root)
	if err != nil {
		return "", fmt.Errorf("%w: %s: %w", ErrWorkspaceUnavailable, root, err)
	}
	if !info.IsDir() {
		return "", fmt.Errorf("%w: %s is not a directory", ErrWorkspaceUnavailable, root)
	}
	b.resolved = root
	return root, nil
}

func (b *LocalWorkspaceBackend) filePath(ctx context.Context, name string) error {
	if _, err := b.workingDir(ctx); err != nil {
		return err
	}
	if !filepath.IsAbs(name) || strings.ContainsRune(name, 0) {
		return fmt.Errorf("ai: workspace backend path must be absolute and contain no NUL")
	}
	return nil
}

// ReadBytes reads regular files, refusing devices and FIFOs without blocking.
func (b *LocalWorkspaceBackend) ReadBytes(ctx context.Context, name string) (data []byte, err error) {
	// ponytail: serialize file operations per backend; use per-path locks if throughput matters.
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.filePath(ctx, name); err != nil {
		return nil, err
	}
	file, err := os.OpenFile(name, os.O_RDONLY|localWorkspaceNonblock, 0)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, file.Close()) }()
	info, err := file.Stat()
	if err != nil { // pragma: no cover - a valid open descriptor cannot disappear before fstat.
		return nil, err
	}
	if !info.Mode().IsRegular() {
		return nil, &fs.PathError{Op: "read", Path: name, Err: fmt.Errorf("not a regular file")}
	}
	return io.ReadAll(file)
}

// WriteBytes creates parents and rewrites regular files, preserving permissions
// and following existing symlinks. Commands and other processes are not locked.
func (b *LocalWorkspaceBackend) WriteBytes(ctx context.Context, name string, data []byte) (err error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.filePath(ctx, name); err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(name), 0o755); err != nil {
		return err
	}
	file, err := os.OpenFile(name, os.O_WRONLY|os.O_CREATE|localWorkspaceNonblock, 0o666)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, file.Close()) }()
	info, err := file.Stat()
	if err != nil { // pragma: no cover - a valid open descriptor cannot disappear before fstat.
		return err
	}
	if !info.Mode().IsRegular() {
		return &fs.PathError{Op: "write", Path: name, Err: fmt.Errorf("not a regular file")}
	}
	if err := file.Truncate(0); err != nil { // pragma: no cover - requires a host filesystem failure after opening for writing.
		return err
	}
	_, err = file.Write(data)
	return err
}

// Stat returns target metadata for files and directories.
func (b *LocalWorkspaceBackend) Stat(ctx context.Context, name string) (FileEntry, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.filePath(ctx, name); err != nil {
		return FileEntry{}, err
	}
	info, err := os.Stat(name)
	if err != nil {
		return FileEntry{}, err
	}
	return localFileEntry(name, info), nil
}

// ListDir lists sorted entries, retaining dangling symlinks with an unknown size.
func (b *LocalWorkspaceBackend) ListDir(ctx context.Context, name string) ([]FileEntry, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.filePath(ctx, name); err != nil {
		return nil, err
	}
	children, err := os.ReadDir(name)
	if err != nil {
		return nil, err
	}
	entries := make([]FileEntry, 0, len(children))
	for _, child := range children {
		childPath := filepath.Join(name, child.Name())
		info, err := os.Stat(childPath)
		entry := FileEntry{Name: child.Name(), Path: childPath}
		if err == nil {
			entry = localFileEntry(childPath, info)
		}
		entries = append(entries, entry)
	}
	return entries, nil
}

// MakeDir creates a directory and all missing parents.
func (b *LocalWorkspaceBackend) MakeDir(ctx context.Context, name string) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.filePath(ctx, name); err != nil {
		return err
	}
	return os.MkdirAll(name, 0o755)
}

// Remove recursively deletes a directory or unlinks a file or symlink.
// It refuses to delete the workspace's resolved root or any ancestor.
func (b *LocalWorkspaceBackend) Remove(ctx context.Context, name string) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.filePath(ctx, name); err != nil {
		return err
	}
	info, err := os.Lstat(name)
	if err != nil {
		return err
	}
	if info.Mode()&os.ModeSymlink == 0 {
		target, err := filepath.EvalSymlinks(name)
		if err != nil { // pragma: no cover - requires an external deletion between lstat and symlink resolution.
			return err
		}
		if target == b.resolved || strings.HasPrefix(b.resolved, strings.TrimSuffix(target, "/")+"/") {
			return fmt.Errorf("ai: cannot remove the workspace root or an ancestor")
		}
	}
	return os.RemoveAll(name)
}

// Exists follows symlinks and returns false for a missing path.
func (b *LocalWorkspaceBackend) Exists(ctx context.Context, name string) (bool, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.filePath(ctx, name); err != nil {
		return false, err
	}
	_, err := os.Stat(name)
	if errors.Is(err, fs.ErrNotExist) {
		return false, nil
	}
	return err == nil, err
}

// Realpath resolves symlinks before .., leaving missing components in the path.
func (b *LocalWorkspaceBackend) Realpath(ctx context.Context, name string) (string, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.filePath(ctx, name); err != nil {
		return "", err
	}
	resolved := "/"
	parts := strings.Split(name, "/")
	links := 0
	for len(parts) > 0 {
		part := parts[0]
		parts = parts[1:]
		if part == "" || part == "." {
			continue
		}
		if part == ".." {
			resolved = filepath.Dir(resolved)
			continue
		}
		candidate := filepath.Join(resolved, part)
		info, err := os.Lstat(candidate)
		if err != nil && !errors.Is(err, fs.ErrNotExist) {
			return "", err
		}
		if err == nil && info.Mode()&os.ModeSymlink != 0 {
			links++
			if links > 40 {
				return "", fmt.Errorf("ai: too many workspace symlinks")
			}
			target, err := os.Readlink(candidate)
			if err != nil { // pragma: no cover - requires an external symlink replacement between lstat and readlink.
				return "", err
			}
			if filepath.IsAbs(target) {
				resolved = "/"
			}
			parts = append(strings.Split(target, "/"), parts...)
			continue
		}
		resolved = candidate
	}
	return resolved, nil
}

func localFileEntry(name string, info fs.FileInfo) FileEntry {
	entry := FileEntry{Name: filepath.Base(name), Path: name, IsDir: info.IsDir()}
	if !entry.IsDir {
		size := info.Size()
		entry.Size = &size
	}
	return entry
}

// Move renames atomically within one filesystem, replacing a file or symlink at dst rather
// than writing through it. Across filesystems it copies as Copy does, then removes src.
func (b *LocalWorkspaceBackend) Move(ctx context.Context, src, dst string) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.transferPaths(ctx, src, dst); err != nil {
		return err
	}
	err := os.Rename(src, dst)
	if !errors.Is(err, syscall.EXDEV) {
		return err
	}
	// shortcut: the copy gets this process's group and no POSIX ACL; keep the source's when
	// workspaces span filesystems with shared groups.
	if err := replaceWithCopy(src, dst); err != nil {
		return err
	}
	return os.RemoveAll(src)
}

// Copy copies beside dst and renames the copy into place, so dst changes at once. Symlinks
// are copied as symlinks. Only data, mode and timestamps are copied: no extended attributes
// and, as with cp, no setuid, setgid, or file sticky bits.
func (b *LocalWorkspaceBackend) Copy(ctx context.Context, src, dst string) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.transferPaths(ctx, src, dst); err != nil {
		return err
	}
	return replaceWithCopy(src, dst)
}

func (b *LocalWorkspaceBackend) transferPaths(ctx context.Context, src, dst string) error {
	if err := b.filePath(ctx, src); err != nil {
		return err
	}
	if err := b.filePath(ctx, dst); err != nil {
		return err
	}
	return os.MkdirAll(filepath.Dir(dst), 0o755)
}

func replaceWithCopy(src, dst string) (err error) {
	// Reading a device or FIFO may never end, so the copy refuses them as ReadBytes does.
	err = filepath.WalkDir(src, func(name string, entry fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if !entry.Type().IsRegular() && !entry.IsDir() && entry.Type()&fs.ModeSymlink == 0 {
			return &fs.PathError{Op: "copy", Path: name, Err: fmt.Errorf("not a regular file")}
		}
		return nil
	})
	if err != nil {
		return err
	}
	// A fresh 0700 directory, so no one else can open the copy before its mode is set.
	staging, err := os.MkdirTemp(filepath.Dir(dst), ".pydantic-ai-*.tmp")
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, os.RemoveAll(staging)) }()
	temporary := filepath.Join(staging, "payload")
	info, err := copyLocalEntry(src, temporary, false)
	if err != nil {
		return err
	}
	if err := os.Rename(temporary, dst); err != nil {
		return err
	}
	if !info.IsDir() {
		return nil
	}
	// A directory takes its mode once renamed: moving a read-only one into place is refused.
	return setLocalMode(dst, info)
}

// copyLocalEntry copies src to dst with only its data, mode and timestamps, and a symlink as a
// symlink. A directory gets its mode only when setDirMode is set.
func copyLocalEntry(src, dst string, setDirMode bool) (fs.FileInfo, error) {
	info, err := os.Lstat(src)
	if err != nil { // pragma: no cover - the walk before the copy has already read src.
		return nil, err
	}
	if info.Mode()&fs.ModeSymlink != 0 {
		target, err := os.Readlink(src)
		if err != nil { // pragma: no cover - requires an external symlink replacement between lstat and readlink.
			return nil, err
		}
		return info, os.Symlink(target, dst)
	}
	if !info.IsDir() {
		if err := copyLocalFile(src, dst); err != nil {
			return nil, err
		}
		return info, setLocalMode(dst, info)
	}
	if err := os.Mkdir(dst, 0o700); err != nil { // pragma: no cover - dst is new inside a fresh 0700 staging directory.
		return nil, err
	}
	children, err := os.ReadDir(src)
	if err != nil { // pragma: no cover - the walk before the copy has already read the directory.
		return nil, err
	}
	for _, child := range children {
		if _, err := copyLocalEntry(filepath.Join(src, child.Name()), filepath.Join(dst, child.Name()), true); err != nil {
			return nil, err
		}
	}
	if !setDirMode {
		return info, nil
	}
	// After the entries, so a read-only directory can still be filled and keeps the source's times.
	return info, setLocalMode(dst, info)
}

// setLocalMode applies info's permissions and modification time. As with cp, setuid and setgid
// are cleared, and a file's sticky bit: the copy belongs to this process.
func setLocalMode(name string, info fs.FileInfo) error {
	mode := info.Mode() & (fs.ModePerm | os.ModeSticky)
	if !info.IsDir() {
		mode &^= os.ModeSticky
	}
	if err := os.Chmod(name, mode); err != nil { // pragma: no cover - requires the copy to vanish or change owner after creation.
		return err
	}
	// shortcut: the access time is set to the modification time; read it per platform if callers need atime.
	return os.Chtimes(name, info.ModTime(), info.ModTime())
}

func copyLocalFile(src, dst string) (err error) {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, in.Close()) }()
	out, err := os.OpenFile(dst, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil { // pragma: no cover - dst is new inside a fresh 0700 staging directory.
		return err
	}
	defer func() { err = errors.Join(err, out.Close()) }()
	_, err = io.Copy(out, in)
	return err
}
