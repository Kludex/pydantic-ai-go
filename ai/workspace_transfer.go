package ai

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"path"
	"strings"
	"syscall"
)

// WorkspaceMove optionally supplies a native move, atomic where the environment allows.
// Workspace.Move has resolved and checked both paths: src exists and is not the working
// directory or an ancestor, dst is not src or inside it, and dst is not a directory, nor a
// file when src is one. Create missing parents of dst, replace a file there, and move a
// symlink at src as itself.
type WorkspaceMove interface {
	Move(ctx context.Context, src, dst string) error
}

// WorkspaceCopy optionally supplies a native copy of a file or directory tree, with the
// paths checked as for WorkspaceMove. Copy beside dst and rename it into place where the
// environment allows, so dst changes at once.
type WorkspaceCopy interface {
	Copy(ctx context.Context, src, dst string) error
}

// Move moves or renames a file or directory to dst, replacing a file there and creating
// missing parents. dst is the new path, never a directory to move into: a directory there
// fails with syscall.EISDIR, and a file there when src is a directory with syscall.ENOTDIR.
// Moving the working directory or an ancestor, or a directory into itself, fails.
//
// It uses the backend's WorkspaceMove, which LocalWorkspaceBackend implements with an atomic
// rename. Otherwise it copies as Copy does and removes src, which is not atomic. It never
// runs a command.
func (w *Workspace) Move(ctx context.Context, src, dst string) (err error) {
	source, destination, err := w.transferPaths(ctx, src, dst)
	if err != nil {
		return err
	}
	ctx, _, finish := w.startSpan(ctx, "move", source)
	defer func() { finish(err) }()
	if inner, ok := w.backend.(*Workspace); ok {
		return inner.Move(ctx, source, destination)
	}
	isDir, caseOnly, err := w.checkTransfer(ctx, source, destination, "move")
	if err != nil {
		return err
	}
	if native, ok := w.backend.(WorkspaceMove); ok {
		return native.Move(ctx, source, destination)
	}
	if caseOnly && !isDir {
		return w.moveToOtherCase(ctx, source, destination)
	}
	if native, ok := w.backend.(WorkspaceCopy); ok {
		err = native.Copy(ctx, source, destination)
	} else {
		err = w.copyThroughFileMethods(ctx, source, destination, isDir)
	}
	if err != nil {
		return err
	}
	return w.Remove(ctx, source)
}

// Copy copies a file or directory tree to dst, with dst and the errors as for Move.
//
// It uses the backend's WorkspaceCopy, which LocalWorkspaceBackend implements by copying
// beside dst and renaming the copy into place, keeping symlinks as symlinks. Otherwise it
// reads each file and writes it to its new path, moving it into place with the backend's
// WorkspaceMove when there is one, so no file is seen half-written. The file methods cannot
// make a symlink, so that fallback copies what a file symlink leads to and refuses a tree
// holding a directory symlink before writing anything. If a tree copy fails partway, it
// removes dst. It never runs a command.
func (w *Workspace) Copy(ctx context.Context, src, dst string) (err error) {
	source, destination, err := w.transferPaths(ctx, src, dst)
	if err != nil {
		return err
	}
	ctx, _, finish := w.startSpan(ctx, "copy", source)
	defer func() { finish(err) }()
	if inner, ok := w.backend.(*Workspace); ok {
		return inner.Copy(ctx, source, destination)
	}
	isDir, _, err := w.checkTransfer(ctx, source, destination, "copy")
	if err != nil {
		return err
	}
	if native, ok := w.backend.(WorkspaceCopy); ok {
		return native.Copy(ctx, source, destination)
	}
	return w.copyThroughFileMethods(ctx, source, destination, isDir)
}

func (w *Workspace) transferPaths(ctx context.Context, src, dst string) (string, string, error) {
	if w.ReadOnly() {
		return "", "", ErrWorkspaceReadOnly
	}
	if _, err := w.WorkingDir(ctx); err != nil {
		return "", "", err
	}
	source, err := w.Resolve(ctx, src)
	if err != nil {
		return "", "", err
	}
	destination, err := w.Resolve(ctx, dst)
	if err != nil {
		return "", "", err
	}
	if _, ok := w.backend.(WorkspaceFilesystem); !ok {
		return "", "", ErrWorkspaceUnsupported
	}
	return source, destination, nil
}

// checkTransfer refuses what Move and Copy document as errors, and reports whether source is
// a directory and whether destination names it in another case only.
func (w *Workspace) checkTransfer(ctx context.Context, source, destination, verb string) (bool, bool, error) {
	// Parents are resolved, not the entries, so a symlink at src is checked where it is.
	realSource, err := w.realParent(ctx, source)
	if err != nil {
		return false, false, err
	}
	realDestination, err := w.realParent(ctx, destination)
	if err != nil {
		return false, false, err
	}
	root, err := w.WorkingDir(ctx)
	if err != nil { // pragma: no cover - Resolve has already reached the working directory.
		return false, false, err
	}
	if pathContains(realSource, root) {
		return false, false, fmt.Errorf("ai: cannot %s the workspace root or an ancestor", verb)
	}
	caseOnly := realDestination != realSource && strings.EqualFold(realDestination, realSource)
	// A filesystem that ignores case puts SRC/inner inside src, so any case is refused.
	if !caseOnly && pathContains(strings.ToLower(realSource), strings.ToLower(realDestination)) {
		return false, false, fmt.Errorf("ai: cannot %s %q onto or into itself", verb, source)
	}
	entry, err := w.Stat(ctx, source)
	if err != nil {
		return false, false, err
	}
	existing, err := w.Stat(ctx, destination)
	switch {
	case errors.Is(err, fs.ErrNotExist):
		return entry.IsDir, caseOnly, nil
	case err != nil:
		return false, false, err
	case existing.IsDir:
		return false, false, &fs.PathError{Op: verb, Path: destination, Err: syscall.EISDIR}
	case entry.IsDir:
		return false, false, &fs.PathError{Op: verb, Path: destination, Err: syscall.ENOTDIR}
	}
	return false, caseOnly, nil
}

func (w *Workspace) realParent(ctx context.Context, name string) (string, error) {
	parent, err := w.Realpath(ctx, path.Dir(name))
	if err != nil {
		return "", err
	}
	return path.Join(parent, path.Base(name)), nil
}

// pathContains reports whether name is directory or inside it.
func pathContains(directory, name string) bool {
	return name == directory || directory == "/" || strings.HasPrefix(name, directory+"/")
}

func (w *Workspace) temporarySibling(name string) string {
	return path.Join(path.Dir(name), ".pydantic-ai-"+newRunID()+".tmp")
}

// moveToOtherCase moves a file to a name differing only in case through a temporary sibling.
// On a filesystem that ignores case both name one file, so writing destination and then
// removing source would remove the only copy.
func (w *Workspace) moveToOtherCase(ctx context.Context, source, destination string) error {
	data, err := w.ReadBytes(ctx, source)
	if err != nil {
		return err
	}
	temporary := w.temporarySibling(destination)
	if err := w.WriteBytes(ctx, temporary, data); err != nil {
		return err
	}
	if err := w.Remove(ctx, source); err != nil {
		return errors.Join(err, w.Remove(context.WithoutCancel(ctx), temporary))
	}
	if err := w.copyFile(ctx, temporary, destination); err != nil {
		// Put the file back; if that fails too, the temporary holds the only copy and stays.
		if restoreErr := w.WriteBytes(context.WithoutCancel(ctx), source, data); restoreErr != nil {
			return errors.Join(err, restoreErr)
		}
		return errors.Join(err, w.Remove(context.WithoutCancel(ctx), temporary))
	}
	return w.Remove(ctx, temporary)
}

func (w *Workspace) copyThroughFileMethods(ctx context.Context, source, destination string, isDir bool) error {
	if !isDir {
		return w.copyFile(ctx, source, destination)
	}
	plan, err := w.planTreeCopy(ctx, source, destination)
	if err != nil {
		return err
	}
	for _, entry := range plan {
		if entry.isDir {
			err = w.MakeDir(ctx, entry.destination)
		} else {
			err = w.copyFile(ctx, entry.source, entry.destination)
		}
		if err != nil {
			// shortcut: removes all of dst, which this copy created; track created entries if
			// another writer may add to dst while a copy runs.
			return errors.Join(err, w.Remove(context.WithoutCancel(ctx), destination))
		}
	}
	return nil
}

type plannedCopy struct {
	source, destination string
	isDir               bool
}

// planTreeCopy walks the whole tree before anything is written, so a refused copy leaves
// nothing behind. Symlinks to directories are refused: the file methods cannot make a
// symlink, and following one could copy the tree into itself without end.
func (w *Workspace) planTreeCopy(ctx context.Context, source, destination string) ([]plannedCopy, error) {
	realSource, err := w.Realpath(ctx, source)
	if err != nil {
		return nil, err
	}
	realDestination, err := w.realParent(ctx, destination)
	if err != nil {
		return nil, err
	}
	if pathContains(strings.ToLower(realSource), strings.ToLower(realDestination)) {
		return nil, fmt.Errorf("ai: cannot copy %q into itself", source)
	}
	plan := []plannedCopy{{destination: destination, isDir: true}}
	pending := []plannedCopy{{source: source, destination: destination}}
	reals := []string{realSource}
	for len(pending) > 0 {
		directory, realDirectory := pending[0], reals[0]
		pending, reals = pending[1:], reals[1:]
		entries, err := w.ListDir(ctx, directory.source)
		if err != nil {
			return nil, err
		}
		for _, entry := range entries {
			child := path.Join(directory.source, entry.Name)
			if entry.Name == "" || entry.Name == "." || entry.Name == ".." ||
				strings.ContainsAny(entry.Name, "/\n\r") || path.Clean(entry.Path) != child {
				return nil, fmt.Errorf(
					"%w: cannot copy %q: its listing has an entry %q at %q that is not a direct child",
					ErrWorkspace, directory.source, entry.Name, entry.Path,
				)
			}
			planned := plannedCopy{source: child, destination: path.Join(directory.destination, entry.Name), isDir: entry.IsDir}
			plan = append(plan, planned)
			if !entry.IsDir {
				continue
			}
			realChild := path.Join(realDirectory, entry.Name)
			if resolved, err := w.Realpath(ctx, child); err != nil || resolved != realChild {
				return nil, errors.Join(err, fmt.Errorf(
					"ai: cannot copy %q, a symlink to a directory, without a backend that copies itself", child,
				))
			}
			pending, reals = append(pending, planned), append(reals, realChild)
		}
	}
	return plan, nil
}

func (w *Workspace) copyFile(ctx context.Context, source, destination string) error {
	data, err := w.ReadBytes(ctx, source)
	if err != nil {
		return err
	}
	temporary := w.temporarySibling(destination)
	if mover, ok := w.backend.(WorkspaceMove); ok {
		if err := w.WriteBytes(ctx, temporary, data); err != nil {
			return err
		}
		if err := mover.Move(ctx, temporary, destination); err != nil {
			return errors.Join(err, w.Remove(context.WithoutCancel(ctx), temporary))
		}
		return nil
	}
	realDestination, err := w.realParent(ctx, destination)
	if err != nil {
		return err
	}
	resolved, err := w.Realpath(ctx, destination)
	if err != nil {
		return err
	}
	if resolved == realDestination {
		return w.WriteBytes(ctx, destination, data)
	}
	// WriteBytes writes through a symlink, so the link at destination is replaced instead. The
	// data is staged first, so a write the backend refuses fails while the link is still there.
	if err := w.WriteBytes(ctx, temporary, data); err != nil {
		return err
	}
	err = w.Remove(ctx, destination)
	if err == nil {
		err = w.WriteBytes(ctx, destination, data)
	}
	return errors.Join(err, w.Remove(context.WithoutCancel(ctx), temporary))
}
