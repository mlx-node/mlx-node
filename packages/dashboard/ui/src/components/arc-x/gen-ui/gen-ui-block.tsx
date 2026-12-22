import type { UiFenceMeta } from '@mlx-node/genui/types';
import { memo, useContext, useMemo, useState, type ReactElement, type ReactNode } from 'react';

import { CHAT } from '../../../lib/chat-strings';
import type { UiFenceState } from '../../../lib/ui-store';
import { Button } from '../../arc/button/button';
import { PageButton } from '../gen-ui-page/page-button';
import { isMadeForPage, opensAsPage } from '../gen-ui-page/page-view';
import { isSameView, UiPagesContext } from '../gen-ui-page/pages';
import { LiveLabel } from '../live-label/live-label';
import { NoticeLine } from '../notice-line/notice-line';
import { Panel } from '../panel/panel';
import { StageSwap } from '../stage-swap/stage-swap';
import styles from './gen-ui.module.css';
import { SourceNotice } from './parts';
import { newChoices, type UiAct } from './scope';
import { useView, ViewParts } from './use-view';

export type { UiAct } from './scope';
export { UiEchoContext } from './use-view';

export interface GenUiBlockProps {
  fence: UiFenceState;
  /** The answer's entry index: what an event and the routes name. */
  entry: number;
  act: UiAct | undefined;
  /** The fence's text, for "Show source". */
  source: string;
  /** The fence drawn as code, for a view that drew nothing. */
  panel: ReactNode;
  /** Inline Markdown, drawn as the answer draws its words. */
  markdown: (text: string) => ReactNode;
}

type Look = 'nothing' | 'parts' | 'code' | 'building' | 'failed';

function lookOf(meta: UiFenceMeta): Look {
  const parts = meta.roots.length > 0;
  if (meta.kind === 'inline') {
    if (meta.status === 'broken' || meta.status === 'failed') return 'code';
    if (meta.status === 'waiting') return 'nothing';
    return parts ? 'parts' : 'nothing';
  }
  if (meta.status === 'broken' || meta.status === 'failed') return 'failed';
  if (meta.status === 'waiting') return 'building';
  return parts ? 'parts' : 'building';
}

/** Where a stage sits in the pass: building, then failed or the view. An inline view keeps one stage. */
const STAGE_ORDER: Readonly<Record<string, number>> = { building: 0, failed: 1, view: 2, code: 2 };

/**
 * A view of the generated UI in place of its fence: the parts by the catalog of docs/intelligent-ui-components.md, or
 * the state of a view that is not there yet. Inputs and buttons wait until the view settled.
 */
export const GenUiBlock = memo(function GenUiBlock(props: GenUiBlockProps): ReactElement | null {
  const { fence, entry, act, source, markdown } = props;
  const { meta } = fence;
  const look = lookOf(meta);

  const pages = useContext(UiPagesContext);
  const open = pages?.open ?? null;
  const paged = open !== null && isSameView(open.ref, { entry, ordinal: fence.f, key: meta.key ?? '' }) ? open : null;
  const [choices] = useState(() => paged?.choices ?? newChoices());
  const [watched, setWatched] = useState(paged?.watched ?? false);
  if (!watched && meta.status === 'streaming') setWatched(true);

  const { scope, place, problem } = useView({
    fence,
    entry,
    act,
    draws: look === 'parts',
    choices,
    watched,
    covered: paged !== null,
    markdown,
    source,
  });
  const opens = useMemo(() => opensAsPage(fence), [fence]);
  const inSight = useMemo(() => opens && isMadeForPage(fence), [opens, fence]);
  if (look === 'nothing' && problem === null) return null;

  let body: ReactNode = null;
  if (look === 'parts') {
    body = <ViewParts scope={scope} />;
  } else if (look === 'code') {
    body = (
      <div className={styles.broken}>
        {props.panel}
        <NoticeLine
          tone="warning"
          text={CHAT.genui.notDrawn}
          wrap
          action={
            act === undefined ? undefined : (
              <Button
                variant="secondary"
                size="sm"
                onClick={() =>
                  act.send(CHAT.genui.fixText, {
                    entry,
                    ordinal: fence.f,
                    key: meta.key ?? '',
                    node: '',
                    kind: 'fix',
                  })
                }
              >
                {CHAT.genui.fix}
              </Button>
            )
          }
        />
      </div>
    );
  } else if (look === 'building') {
    body = (
      <Panel ariaLabel={CHAT.genui.building} busy className={styles.building}>
        <LiveLabel active>{CHAT.genui.building}</LiveLabel>
      </Panel>
    );
  } else if (look === 'failed') {
    body = (
      <SourceNotice
        text={CHAT.genui.notBuilt}
        source={meta.source ?? source}
        action={
          act === undefined || place === null ? undefined : (
            <Button variant="secondary" size="sm" onClick={() => act.pass(place)}>
              {CHAT.genui.tryAgain}
            </Button>
          )
        }
      />
    );
  }

  const stage = meta.kind === 'inline' ? (look === 'code' ? 'code' : 'view') : look === 'parts' ? 'view' : look;
  return (
    <div className={styles.block} data-gen-ui="" data-status={meta.status}>
      {pages !== null && opens && place !== null ? (
        <PageButton
          fence={fence}
          inSight={inSight}
          arrives={watched}
          onOpen={(opener) => pages.show({ ref: place, choices, watched, source, markdown }, opener)}
        />
      ) : null}
      <StageSwap className={styles.swap} stage={stage} order={STAGE_ORDER[stage] ?? 0}>
        <div className={styles.stage}>
          {body}
          {problem}
        </div>
      </StageSwap>
    </div>
  );
});
