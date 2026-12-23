import { ArrowUp, ChevronRight, Folder, GitBranch, Home, Laptop } from 'lucide-react';
import { type FormEvent, type ReactElement, useCallback, useEffect, useRef, useState } from 'react';

import { errMessage } from '../lib/errors';
import { type FolderPurpose, registerRemoteFolderPicker } from '../lib/pick-folder';
import { activeHostName, listRemoteDirectoryApi, type RemoteFsListResponse, useRemoteState } from '../lib/remote';
import { getDraftHostScope, subscribeHostScope } from '../pages/chat/drafts';
import { IconButton } from './arc-x/icon-button/icon-button';
import { MorphLoader } from './arc-x/morph-loader/morph-loader';
import { Alert } from './arc/alert/alert';
import { Badge } from './arc/badge/badge';
import { Button } from './arc/button/button';
import { Dialog, DialogContent } from './arc/dialog/dialog';
import { Switch } from './arc/switch/switch';
import styles from './remote-folder-dialog.module.css';

interface ActiveRequest {
  purpose: FolderPurpose;
  resolve: (path: string | null) => void;
}

function dialogTitle(purpose: FolderPurpose, hostName: string): string {
  switch (purpose) {
    case 'work':
      return `Choose folder on ${hostName}`;
    case 'model':
      return `Locate model files on ${hostName}`;
    case 'attach':
      return `Add folder from ${hostName}`;
    case 'skill':
      return `Choose a skill folder on ${hostName}`;
    case 'watch':
      return `Choose a folder to watch on ${hostName}`;
  }
}

function dialogDescription(purpose: FolderPurpose, hostName: string): string {
  switch (purpose) {
    case 'work':
      return `Browse folders on ${hostName} for Work.`;
    case 'model':
      return `Choose the folder on ${hostName} that holds the model files.`;
    case 'attach':
      return `Work reads this folder on ${hostName} in place. Nothing is copied.`;
    case 'skill':
      return 'Choose a folder with a SKILL.md file, or a folder containing skills.';
    case 'watch':
      return `Personal looks at the names, sizes and times of its files on ${hostName}.`;
  }
}

/**
 * In-app remote directory browser registered with `pickFolder()` when controlling a remote host.
 * Mounted once in `AppShell`; opens automatically whenever Chat/Work/Models calls `pickFolder()`.
 */
export function RemoteFolderDialog(): ReactElement {
  const { data: remote } = useRemoteState();
  const hostName = remote === null ? 'Remote device' : activeHostName(remote);

  const [request, setRequest] = useState<ActiveRequest | null>(null);
  const [listing, setListing] = useState<RemoteFsListResponse | null>(null);
  const [pathInput, setPathInput] = useState('');
  const [showHidden, setShowHidden] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const requestRef = useRef<ActiveRequest | null>(null);
  requestRef.current = request;
  const scopeUnsubRef = useRef<(() => void) | null>(null);
  const loadSeqRef = useRef(0);
  const lastPurposeRef = useRef<FolderPurpose>('work');

  const loadDirectory = useCallback((targetPath: string | undefined, hidden: boolean) => {
    const seq = ++loadSeqRef.current;
    const startScope = getDraftHostScope();
    setLoading(true);
    setError(null);
    void listRemoteDirectoryApi(targetPath, hidden).then(
      (next) => {
        if (loadSeqRef.current !== seq || getDraftHostScope() !== startScope) return;
        setListing(next);
        setPathInput(next.path);
        setLoading(false);
      },
      (err: unknown) => {
        if (loadSeqRef.current !== seq || getDraftHostScope() !== startScope) return;
        setError(errMessage(err));
        setLoading(false);
      },
    );
  }, []);

  const settle = useCallback((value: string | null) => {
    const active = requestRef.current;
    if (active === null) return;
    requestRef.current = null;
    scopeUnsubRef.current?.();
    scopeUnsubRef.current = null;
    loadSeqRef.current += 1;
    setRequest(null);
    active.resolve(value);
  }, []);

  useEffect(() => {
    const unregister = registerRemoteFolderPicker((purpose) => {
      if (requestRef.current !== null) return Promise.resolve(null);
      return new Promise<string | null>((resolve) => {
        const startScope = getDraftHostScope();
        const next: ActiveRequest = { purpose, resolve };
        const initialHidden = purpose === 'model' || purpose === 'skill';
        lastPurposeRef.current = purpose;
        requestRef.current = next;
        scopeUnsubRef.current?.();
        scopeUnsubRef.current = subscribeHostScope(() => {
          if (getDraftHostScope() !== startScope) settle(null);
        });
        setRequest(next);
        setListing(null);
        setPathInput('');
        setShowHidden(initialHidden);
        setError(null);
        loadDirectory(undefined, initialHidden);
      });
    });
    return () => {
      unregister();
      scopeUnsubRef.current?.();
      scopeUnsubRef.current = null;
      if (requestRef.current !== null) {
        const pending = requestRef.current;
        requestRef.current = null;
        loadSeqRef.current += 1;
        pending.resolve(null);
      }
    };
  }, [loadDirectory, settle]);

  const handlePathSubmit = (event: FormEvent<HTMLFormElement>): void => {
    event.preventDefault();
    const trimmed = pathInput.trim();
    loadDirectory(trimmed.length > 0 ? trimmed : undefined, showHidden);
  };

  const handleToggleHidden = (checked: boolean): void => {
    setShowHidden(checked);
    loadDirectory(listing?.path ?? (pathInput.trim() || undefined), checked);
  };

  const open = request !== null;
  const purpose = request?.purpose ?? lastPurposeRef.current;

  return (
    <Dialog
      open={open}
      onOpenChange={(nextOpen) => {
        if (!nextOpen) settle(null);
      }}
    >
      <DialogContent
        title={dialogTitle(purpose, hostName)}
        description={dialogDescription(purpose, hostName)}
        className={styles.dialog}
      >
        <div className={styles.body}>
          <div className={styles.toolbar}>
            <IconButton
              label="Home folder"
              icon={<Home size={15} strokeWidth={1.75} aria-hidden="true" />}
              disabled={loading}
              onClick={() => loadDirectory(listing?.home ?? '~', showHidden)}
            />
            <IconButton
              label="Parent folder"
              icon={<ArrowUp size={15} strokeWidth={1.75} aria-hidden="true" />}
              disabled={loading || listing === null || listing.parent === null}
              onClick={() => {
                if (listing?.parent !== null && listing !== null) {
                  loadDirectory(listing.parent, showHidden);
                }
              }}
            />
            <form className={styles.pathForm} onSubmit={handlePathSubmit}>
              <input
                type="text"
                className={styles.pathInput}
                aria-label="Folder path"
                value={pathInput}
                placeholder="~/projects"
                spellCheck={false}
                autoComplete="off"
                onChange={(event) => setPathInput(event.target.value)}
              />
            </form>
          </div>

          <div className={styles.controlsBar}>
            <span className={styles.hostTag}>
              <Laptop size={13} strokeWidth={1.75} aria-hidden="true" />
              <span className={styles.hostTagText}>{hostName}</span>
            </span>
            <Switch label="Show hidden" checked={showHidden} onCheckedChange={handleToggleHidden} />
          </div>

          {error !== null ? (
            <Alert tone="danger" title="Could not open folder">
              {error}
            </Alert>
          ) : null}

          <div className={styles.listFrame}>
            <div
              className={styles.listViewport}
              role="region"
              aria-label="Remote folders"
              aria-busy={loading || undefined}
            >
              {loading && listing === null ? (
                <div className={styles.stateRow} role="status">
                  <MorphLoader size={14} status="loading" />
                  <span>Loading folders…</span>
                </div>
              ) : listing !== null && listing.entries.length === 0 ? (
                <div className={styles.stateRow}>No subfolders here.</div>
              ) : listing !== null ? (
                <ul className={styles.list}>
                  {listing.entries.map((entry) => (
                    <li key={entry.path}>
                      <button
                        type="button"
                        className={styles.entry}
                        onClick={() => loadDirectory(entry.path, showHidden)}
                      >
                        <Folder size={15} strokeWidth={1.75} className={styles.entryIcon} aria-hidden="true" />
                        <span className={styles.entryName}>{entry.name}</span>
                        {entry.isGitRepo === true ? (
                          <Badge size="sm" tone="info" icon={<GitBranch size={11} strokeWidth={1.75} />}>
                            Git
                          </Badge>
                        ) : null}
                        <ChevronRight size={14} strokeWidth={1.75} className={styles.entryChevron} aria-hidden="true" />
                      </button>
                    </li>
                  ))}
                </ul>
              ) : null}
            </div>
          </div>

          <div className={styles.footer}>
            <span className={styles.selectedPath} title={listing?.path ?? ''}>
              {listing?.path ?? ''}
            </span>
            <div className={styles.actions}>
              <Button type="button" variant="ghost" size="sm" onClick={() => settle(null)}>
                Cancel
              </Button>
              <Button
                type="button"
                variant="primary"
                size="sm"
                disabled={listing === null || loading}
                onClick={() => {
                  if (listing !== null) settle(listing.path);
                }}
              >
                Choose folder
              </Button>
            </div>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}
