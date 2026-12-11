import { FolderOpen, Plus, RefreshCw } from 'lucide-react';
import { type FormEvent, type ReactElement, useEffect, useRef, useState } from 'react';

import { ConfirmPopover } from '../../components/arc-x/confirm-popover/confirm-popover';
import { LiveLabel } from '../../components/arc-x/live-label/live-label';
import { MorphLoader } from '../../components/arc-x/morph-loader/morph-loader';
import { PathText } from '../../components/arc-x/path-text/path-text';
import { Placeholder } from '../../components/arc-x/placeholder/placeholder';
import { Alert } from '../../components/arc/alert/alert';
import { Button } from '../../components/arc/button/button';
import { Dialog, DialogContent } from '../../components/arc/dialog/dialog';
import { EmptyState } from '../../components/arc/empty-state/empty-state';
import { Input } from '../../components/arc/input/input';
import { DashboardApiError, mutate } from '../../lib/api';
import { fill } from '../../lib/chat-strings';
import { getConnectionGeneration } from '../../lib/connection';
import { formatRelativeTime } from '../../lib/format';
import { pickFolder } from '../../lib/pick-folder';
import { refusalMessage, SKILLS } from '../../lib/skills-strings';
import { SKILL_REFUSAL_REASONS, type MarketplacesResponse, type MarketplaceSourceInfo } from '../../lib/skills-types';
import { toast } from '../../lib/toast';
import { PageSection } from '../../shell/page';
import settingsStyles from './settings.module.css';
import styles from './skills.module.css';

const MARKETPLACE_MUTATE_TIMEOUT_MS = 120_000;

export interface MarketplacesSectionProps {
  data: MarketplacesResponse | undefined;
  error: Error | undefined;
  loading: boolean;
  onReload: () => void;
  onDataChange: (next: MarketplacesResponse) => void;
  onBrowse: (marketplaceName: string) => void;
  addDialogOpen: boolean;
  onAddDialogOpenChange: (open: boolean) => void;
}

function AddMarketplaceDialog(props: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onAdded: (next: MarketplacesResponse) => void;
}): ReactElement {
  const { open, onOpenChange } = props;
  const [source, setSource] = useState('');
  const [adding, setAdding] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (open) {
      setSource('');
      setError(null);
      setAdding(false);
    }
  }, [open]);

  const handleClose = (next: boolean): void => {
    if (!next && adding) return;
    onOpenChange(next);
  };

  const handleChooseFolder = async (): Promise<void> => {
    const picked = await pickFolder('skill');
    if (picked !== null) {
      setSource(picked);
      setError(null);
    }
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault();
    const trimmed = source.trim();
    if (trimmed === '' || adding) return;
    setAdding(true);
    setError(null);
    try {
      const next = await mutate<MarketplacesResponse>(
        'POST',
        '/skills/marketplaces',
        { source: trimmed },
        { timeoutMs: MARKETPLACE_MUTATE_TIMEOUT_MS },
      );
      setAdding(false);
      toast.success(SKILLS.marketplaces.addedToast);
      props.onAdded(next);
      onOpenChange(false);
    } catch (err: unknown) {
      setAdding(false);
      setError(refusalMessage(err, SKILLS.marketplaces.addErrorTitle));
    }
  };

  return (
    <Dialog open={open} onOpenChange={handleClose}>
      <DialogContent
        title={SKILLS.marketplaces.addDialogTitle}
        description={SKILLS.marketplaces.addDialogDesc}
        onEscapeKeyDown={(event) => {
          if (adding) event.preventDefault();
        }}
        onInteractOutside={(event) => {
          if (adding) event.preventDefault();
        }}
      >
        <form
          className={styles.dialogBody}
          onSubmit={(event) => {
            void handleSubmit(event);
          }}
        >
          <Input
            label={SKILLS.marketplaces.addInputLabel}
            placeholder={SKILLS.marketplaces.addInputPlaceholder}
            value={source}
            disabled={adding}
            onChange={(event) => {
              setSource(event.target.value);
              if (error !== null) setError(null);
            }}
          />
          <div className={styles.inputActionRow}>
            <Button
              type="button"
              variant="secondary"
              size="sm"
              disabled={adding}
              onClick={() => {
                void handleChooseFolder();
              }}
            >
              <FolderOpen size={14} strokeWidth={1.75} aria-hidden="true" />
              {SKILLS.marketplaces.addChooseFolder}
            </Button>
          </div>
          {adding ? (
            <div className={styles.planningBar} role="status">
              <span className={styles.planningStatus}>
                <MorphLoader status="loading" size={16} />
                <LiveLabel active>{SKILLS.marketplaces.addWorking}</LiveLabel>
              </span>
            </div>
          ) : null}
          {error !== null ? (
            <Alert tone="danger" title={SKILLS.marketplaces.addErrorTitle}>
              {error}
            </Alert>
          ) : null}
          <div className={styles.dialogFooter}>
            <div className={styles.footerEnd}>
              <Button type="button" variant="ghost" disabled={adding} onClick={() => handleClose(false)}>
                {SKILLS.install.cancel}
              </Button>
              <Button type="submit" variant="primary" loading={adding} disabled={source.trim() === ''}>
                {SKILLS.marketplaces.addConfirm}
              </Button>
            </div>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}

function MarketplaceRow(props: {
  source: MarketplaceSourceInfo;
  agentAvailable: boolean;
  refreshing: boolean;
  anyRefreshing: boolean;
  onBrowse: () => void;
  onRefresh: () => void;
  onRemoved: (next: MarketplacesResponse) => void;
}): ReactElement {
  const { source } = props;
  const countText =
    source.entryCount === 1
      ? SKILLS.marketplaces.entryCountOne
      : fill(SKILLS.marketplaces.entryCountMany, { n: source.entryCount });
  const syncedText =
    source.syncedAt === undefined
      ? null
      : fill(SKILLS.marketplaces.synced, { when: formatRelativeTime(source.syncedAt) });

  const pendingRemoved = useRef<MarketplacesResponse | null>(null);
  const mountedConnection = useRef(getConnectionGeneration()).current;

  const handleRemove = async (): Promise<void> => {
    if (getConnectionGeneration() !== mountedConnection) {
      throw new DashboardApiError(409, 'E_CONFLICT', 'Connection changed.', SKILL_REFUSAL_REASONS.aborted);
    }
    pendingRemoved.current = await mutate<MarketplacesResponse>(
      'DELETE',
      `/skills/marketplaces/${encodeURIComponent(source.name)}`,
      undefined,
      { timeoutMs: MARKETPLACE_MUTATE_TIMEOUT_MS },
    );
  };

  return (
    <li className={styles.marketRow}>
      <div className={styles.marketInfo}>
        <div className={styles.marketTitleLine}>
          <span className={styles.marketName}>{source.name}</span>
          <span className={styles.metaText}>{countText}</span>
        </div>
        <div className={styles.marketSource}>
          {source.kind === 'local' && source.path !== undefined ? (
            <PathText path={source.path} keepEnd />
          ) : source.url !== undefined ? (
            <span>{source.url}</span>
          ) : null}
          {syncedText !== null ? (
            <span>{source.url !== undefined || source.path !== undefined ? `· ${syncedText}` : syncedText}</span>
          ) : null}
        </div>
      </div>

      <div className={styles.rowActions}>
        <Button type="button" variant="secondary" size="sm" onClick={props.onBrowse}>
          {SKILLS.marketplaces.browseButton}
        </Button>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          aria-label={fill(SKILLS.marketplaces.refreshAria, { name: source.name })}
          loading={props.refreshing}
          disabled={props.anyRefreshing || !props.agentAvailable}
          onClick={props.onRefresh}
        >
          <RefreshCw size={14} strokeWidth={1.75} aria-hidden="true" />
          {SKILLS.marketplaces.refreshButton}
        </Button>
        <ConfirmPopover
          tone="danger"
          align="end"
          disabled={!props.agentAvailable}
          trigger={{ kind: 'button', label: SKILLS.marketplaces.removeButton, variant: 'ghost', size: 'sm' }}
          title={fill(SKILLS.marketplaces.confirmRemoveTitle, { name: source.name })}
          description={SKILLS.marketplaces.confirmRemoveDesc}
          notice={
            source.installedPluginCount === null
              ? SKILLS.marketplaces.removePluginsUnknown
              : source.installedPluginCount > 0
                ? fill(SKILLS.marketplaces.confirmRemovePluginsNotice, { n: source.installedPluginCount })
                : undefined
          }
          confirmLabel={SKILLS.marketplaces.confirmRemoveLabel}
          workingLabel={SKILLS.marketplaces.confirmRemoveWorking}
          successLabel={SKILLS.marketplaces.confirmRemoveSuccess}
          errorTitle={SKILLS.marketplaces.confirmRemoveError}
          onConfirm={handleRemove}
          onDone={() => {
            const next = pendingRemoved.current;
            pendingRemoved.current = null;
            if (next !== null) props.onRemoved(next);
            toast.success(fill(SKILLS.marketplaces.removedToast, { name: source.name }));
          }}
        />
      </div>
    </li>
  );
}

/** Settings → Coding → Marketplaces: add, browse, refresh, and remove plugin marketplace catalogs. */
export function MarketplacesSection(props: MarketplacesSectionProps): ReactElement {
  const { data, error, loading, onReload, onDataChange, onBrowse, addDialogOpen, onAddDialogOpenChange } = props;
  const [refreshingName, setRefreshingName] = useState<string | null>(null);

  const handleRefresh = async (name: string): Promise<void> => {
    if (refreshingName !== null) return;
    setRefreshingName(name);
    try {
      const next = await mutate<MarketplacesResponse>(
        'POST',
        `/skills/marketplaces/${encodeURIComponent(name)}/refresh`,
        undefined,
        { timeoutMs: MARKETPLACE_MUTATE_TIMEOUT_MS },
      );
      onDataChange(next);
      toast.success(fill(SKILLS.marketplaces.refreshedToast, { name }));
    } catch (err: unknown) {
      toast.error(refusalMessage(err, fill(SKILLS.marketplaces.refreshFailed, { name })));
    } finally {
      setRefreshingName(null);
    }
  };

  const sources = data?.sources ?? [];
  const agentAvailable = data?.agentAvailable !== false;

  return (
    <PageSection
      title={SKILLS.marketplaces.title}
      description={SKILLS.marketplaces.description}
      actions={
        <Button
          type="button"
          variant="secondary"
          size="sm"
          disabled={!agentAvailable}
          onClick={() => onAddDialogOpenChange(true)}
        >
          <Plus size={14} strokeWidth={1.75} aria-hidden="true" />
          {SKILLS.marketplaces.addButton}
        </Button>
      }
    >
      <div className={settingsStyles.group}>
        {loading ? (
          <div className={styles.listFlush} aria-busy="true">
            {Array.from({ length: 2 }, (_, index) => (
              <div key={index} className={styles.loadingRow}>
                <div className={styles.loadingLines}>
                  <Placeholder width={`${36 + index * 14}%`} />
                  <Placeholder width={`${54 + index * 10}%`} />
                </div>
                <Placeholder width={120} height={26} radius="control" />
              </div>
            ))}
          </div>
        ) : error !== undefined && data === undefined ? (
          <div className={styles.pad}>
            <Alert tone="danger" title={SKILLS.marketplaces.loadErrorTitle}>
              <span className={styles.errorBody}>
                <span>{refusalMessage(error, SKILLS.marketplaces.loadErrorTitle)}</span>
                <Button type="button" variant="secondary" size="sm" onClick={onReload}>
                  {SKILLS.list.tryAgain}
                </Button>
              </span>
            </Alert>
          </div>
        ) : !agentAvailable && sources.length === 0 ? (
          <p className={settingsStyles.status}>{SKILLS.marketplaces.agentUnavailable}</p>
        ) : sources.length === 0 ? (
          <EmptyState
            title={SKILLS.marketplaces.emptyTitle}
            description={SKILLS.marketplaces.emptyBody}
            action={
              <Button type="button" variant="secondary" size="sm" onClick={() => onAddDialogOpenChange(true)}>
                <Plus size={14} strokeWidth={1.75} aria-hidden="true" />
                {SKILLS.marketplaces.addButton}
              </Button>
            }
          />
        ) : (
          <ul className={styles.listFlush}>
            {sources.map((source) => (
              <MarketplaceRow
                key={source.name}
                source={source}
                agentAvailable={agentAvailable}
                refreshing={refreshingName === source.name}
                anyRefreshing={refreshingName !== null}
                onBrowse={() => onBrowse(source.name)}
                onRefresh={() => {
                  void handleRefresh(source.name);
                }}
                onRemoved={onDataChange}
              />
            ))}
          </ul>
        )}
      </div>

      <AddMarketplaceDialog open={addDialogOpen} onOpenChange={onAddDialogOpenChange} onAdded={onDataChange} />
    </PageSection>
  );
}
