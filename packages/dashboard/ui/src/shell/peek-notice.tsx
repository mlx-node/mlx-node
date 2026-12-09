import { Check, ChevronDown, CircleAlert, Ellipsis, X } from 'lucide-react';
import { type ReactElement, useState } from 'react';

import { IconButton } from '../components/arc-x/icon-button/icon-button';
import { LiveLabel } from '../components/arc-x/live-label/live-label';
import { Menu, MenuGroup, MenuItem, MenuRadio } from '../components/arc-x/menu/menu';
import { Button } from '../components/arc/button/button';
import { ShowMeHow } from '../components/onepassword-switch-guide';
import type { NoticeAction, NoticeModel, SaveAction, SaveNoticeModel } from '../lib/peek-signin-view';
import styles from './peek-signin.module.css';
import pane from './web-pane.module.css';

function toneIcon(tone: NoticeModel['tone']): ReactElement | null {
  if (tone === 'success') {
    return <Check className={styles.noticeIcon} size={14} strokeWidth={2.25} aria-hidden="true" />;
  }
  if (tone === 'danger') {
    return <CircleAlert className={styles.noticeIcon} size={14} strokeWidth={1.75} aria-hidden="true" />;
  }
  return null;
}

function sameNotice(a: NoticeModel, b: NoticeModel): boolean {
  return (
    a.tone === b.tone &&
    a.text === b.text &&
    a.live === b.live &&
    a.close === b.close &&
    a.howTo === b.howTo &&
    a.actions.map((one) => one.kind).join() === b.actions.map((one) => one.kind).join()
  );
}

/**
 * What a line says, for a screen reader: a region mounted with the tab, before the line's first words, and outside the
 * fold that goes inert while closed. Text that arrives with its region, or into an inert one, is often not read.
 */
function Spoken({ text }: { text: string }): ReactElement {
  return (
    <span className={styles.srOnly} role="status">
      {text}
    </span>
  );
}

/** The line under the toolbar about the page's fill. It folds closed with its last words, as the other lines do. */
export function PeekNotice({
  model,
  onAction,
  onClose,
}: {
  model: NoticeModel | null;
  onAction: (kind: NoticeAction) => void;
  onClose: () => void;
}): ReactElement {
  const [last, setLast] = useState<NoticeModel | null>(model);
  if (model !== null && (last === null || !sameNotice(last, model))) setLast(model);
  const spoken = <Spoken text={model?.text ?? ''} />;
  if (last === null) return spoken;
  const open = model !== null;
  const icon = toneIcon(last.tone);
  return (
    <>
      {spoken}
      <div className={pane.foldWrap} data-open={open ? '' : undefined}>
        <div className={pane.foldInner} inert={!open}>
          <div className={styles.notice} data-tone={last.tone} data-wrap="">
            {icon}
            <p className={styles.noticeText}>
              {last.live ? <LiveLabel active={open}>{last.text}</LiveLabel> : last.text}
            </p>
            {last.howTo === true ? (
              <div className={styles.noticeActions}>
                <ShowMeHow />
              </div>
            ) : null}
            {last.actions.length === 0 ? null : (
              <div className={styles.noticeActions}>
                {last.actions.map((action) => (
                  <Button
                    key={action.kind}
                    type="button"
                    variant={action.primary ? 'primary' : 'secondary'}
                    size="sm"
                    onClick={() => onAction(action.kind)}
                  >
                    {action.label}
                  </Button>
                ))}
              </div>
            )}
            {last.close === null ? null : (
              <IconButton label={last.close} icon={<X size={16} strokeWidth={1.75} />} onClick={onClose} />
            )}
          </div>
        </div>
      </div>
    </>
  );
}

/** The save line's vault select: a menu of the vaults, the chosen one checked; a pick closes it. */
function VaultSelect({
  vault,
  onVault,
}: {
  vault: NonNullable<SaveNoticeModel['vault']>;
  onVault: (key: string) => void;
}): ReactElement {
  const [open, setOpen] = useState(false);
  return (
    <Menu
      label={vault.name}
      open={open}
      onOpenChange={setOpen}
      side="bottom"
      align="end"
      trigger={
        <Button type="button" variant="secondary" size="sm" aria-label={vault.name} className={styles.vaultButton}>
          {vault.label}
          <ChevronDown size={12} strokeWidth={2} aria-hidden="true" />
        </Button>
      }
    >
      <MenuGroup label={vault.name}>
        {vault.choices.map((choice) => (
          <MenuRadio
            key={choice.key}
            label={choice.label}
            checked={choice.checked}
            onSelect={() => {
              onVault(choice.key);
              setOpen(false);
            }}
          />
        ))}
      </MenuGroup>
    </Menu>
  );
}

/**
 * The "…" menu of the save line: Never for this site, for the held login it shows. Keyed by that login, so a line about
 * another one gets a closed menu; it closes too while the line is folded, as its panel lies outside the inert fold.
 */
function NeverMenu({
  never,
  shown,
  onNever,
}: {
  never: NonNullable<SaveNoticeModel['never']>;
  shown: boolean;
  onNever: (until: number) => void;
}): ReactElement {
  const [open, setOpen] = useState(false);
  if (open && !shown) setOpen(false);
  return (
    <Menu
      label={never.menu}
      open={open && shown}
      onOpenChange={setOpen}
      side="bottom"
      align="end"
      trigger={<IconButton label={never.menu} icon={<Ellipsis size={16} strokeWidth={1.75} />} />}
    >
      <MenuItem label={never.label} onSelect={() => onNever(never.until)} />
    </Menu>
  );
}

/**
 * The line under the toolbar about a login the person typed, or one Make saved: Save with its vault select (Update
 * instead for a book login), "Waiting for 1Password", then the answer. It folds closed with its last words.
 */
export function PeekSaveNotice({
  model,
  onAction,
  onVault,
  onNever,
  onClose,
}: {
  model: SaveNoticeModel | null;
  onAction: (kind: SaveAction) => void;
  onVault: (key: string) => void;
  onNever: (until: number) => void;
  onClose: () => void;
}): ReactElement {
  const [last, setLast] = useState<SaveNoticeModel | null>(model);
  if (model !== null && (last === null || JSON.stringify(last) !== JSON.stringify(model))) setLast(model);
  const spoken = <Spoken text={model === null ? '' : [model.text, model.username ?? ''].join(' ').trim()} />;
  if (last === null) return spoken;
  const open = model !== null;
  return (
    <>
      {spoken}
      <div className={pane.foldWrap} data-open={open ? '' : undefined}>
        <div className={pane.foldInner} inert={!open}>
          <div className={styles.notice} data-tone={last.tone} data-wrap="">
            {toneIcon(last.tone)}
            <p className={styles.noticeText}>
              {last.live ? <LiveLabel active={open}>{last.text}</LiveLabel> : last.text}
              {last.username === null ? null : (
                <>
                  {' '}
                  <span className={styles.noticeMono}>{last.username}</span>
                </>
              )}
            </p>
            {last.vault === null && last.actions.length === 0 && last.never === null ? null : (
              <div className={styles.noticeActions}>
                {last.vault === null ? null : <VaultSelect vault={last.vault} onVault={onVault} />}
                {last.actions.map((action) => (
                  <Button
                    key={action.kind}
                    type="button"
                    variant={action.primary ? 'primary' : 'secondary'}
                    size="sm"
                    onClick={() => onAction(action.kind)}
                  >
                    {action.label}
                  </Button>
                ))}
                {last.never === null ? null : (
                  <NeverMenu key={last.never.until} never={last.never} shown={open} onNever={onNever} />
                )}
              </div>
            )}
            {last.close === null ? null : (
              <IconButton label={last.close} icon={<X size={16} strokeWidth={1.75} />} onClick={onClose} />
            )}
          </div>
        </div>
      </div>
    </>
  );
}
