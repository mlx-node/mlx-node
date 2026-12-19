import { FlaskConical } from 'lucide-react';
import type { CSSProperties, ReactElement, ReactNode } from 'react';
import { Link } from 'react-router-dom';

import { CHAT } from '../../../lib/chat-strings';
import { cn } from '../../../lib/cn';
import { hoverTitle } from '../../../lib/hover-title';
import { truncateMiddle } from '../../../lib/labels';
import { modelColor } from '../../../lib/model-colors';
import { Badge } from '../../arc/badge/badge';
import { HoverCard } from '../../arc/hover-card/hover-card';
import { MiddleText } from '../middle-text/middle-text';
import styles from './model-badge.module.css';
import { ModelLogo, parseModelDisplay } from './model-logos';

export interface ModelBadgeProps {
  name: string;
  /** Color registry key when it is not the printed name: a checkpoint FOLDER is colored by the id it is served and traced under. Default: `name`. */
  colorKey?: string;
  /** Small outline badge after the name. */
  quant?: string | null;
  /** 11 px / 13 px text. Default 'md'. */
  size?: 'sm' | 'md';
  /** Family mark, 14 px. */
  showLogo?: boolean;
  to?: string;
  /** Middle-truncate past this many characters. Default 28. Ignored with `fit="width"`. */
  maxChars?: number;
  /** 'chars' (default): cut at `maxChars`. 'width': the whole name when it fits, else cut in the middle by the width. */
  fit?: 'chars' | 'width';
  /** A second line (quant, size, alias): muted, one line, starts under the name text, not under the dot or logo. */
  detail?: ReactNode;
  className?: string;
}

function titleWhenClipped(node: HTMLElement): void {
  node.removeAttribute('title');
  const title = hoverTitle(node);
  if (title !== null) node.setAttribute('title', title);
}

/** The one way a page prints a model name next to data: the dot always matches the model's color in every chart. */
export function ModelBadge({
  name,
  colorKey,
  quant,
  size = 'md',
  showLogo = false,
  to,
  maxChars = 28,
  fit = 'chars',
  detail,
  className,
}: ModelBadgeProps): ReactElement {
  const color = modelColor(colorKey ?? name);
  const display = parseModelDisplay(name);
  const isPreview = display.preview;
  const visibleName = display.name;
  const shown = truncateMiddle(visibleName, maxChars);
  const dotStyle = { '--model-color': color.color } as CSSProperties;
  const cut = shown !== name;
  const label =
    fit === 'width' ? (
      <MiddleText text={visibleName} title={isPreview ? null : name} />
    ) : (
      <span
        className={styles.name}
        title={isPreview ? undefined : cut ? name : undefined}
        data-clip-title={isPreview || cut ? undefined : name}
        onPointerEnter={isPreview || cut ? undefined : (event) => titleWhenClipped(event.currentTarget)}
      >
        {shown}
      </span>
    );
  const previewCardContent = isPreview ? (
    <div className={styles.previewCard}>
      <div className={styles.previewCardHead}>
        <ModelLogo model={name} className={styles.previewCardMark} />
        <span className={styles.previewCardName}>{display.name}</span>
        <Badge color="amber" size="sm" outline pill>
          {CHAT.modelPreview.badge}
        </Badge>
      </div>
      <p className={styles.previewCardNote}>{CHAT.modelPreview.note}</p>
      <span className={styles.previewCardId}>{name}</span>
    </div>
  ) : null;
  const previewIcon = (
    <FlaskConical
      size={size === 'sm' ? 11 : 12}
      strokeWidth={1.75}
      className={styles.previewIcon}
      data-preview-icon=""
      aria-hidden="true"
    />
  );
  const primaryLabel =
    previewCardContent !== null ? (
      <HoverCard
        content={previewCardContent}
        side="top"
        align="start"
        openDelay={220}
        clickOpens={false}
        className={styles.previewHoverCard}
      >
        {to !== undefined ? (
          <Link className={cn(styles.previewGroup, styles.link)} to={to} data-preview-trigger="">
            {label}
            {previewIcon}
          </Link>
        ) : (
          <span className={styles.previewGroup} data-preview-trigger="">
            {label}
            {previewIcon}
          </span>
        )}
      </HoverCard>
    ) : to !== undefined ? (
      <Link className={styles.link} to={to}>
        {label}
      </Link>
    ) : (
      label
    );
  const line = (
    <>
      {primaryLabel}
      {quant !== undefined && quant !== null && quant.length > 0 ? (
        <Badge tone="neutral" size="sm" outline className={styles.quant}>
          {quant}
        </Badge>
      ) : null}
    </>
  );
  const hasDetail = detail !== undefined && detail !== null && detail !== '';
  return (
    <span
      className={cn(styles.root, className)}
      data-size={size}
      data-model={name}
      data-preview={isPreview ? '' : undefined}
      data-detail={hasDetail ? '' : undefined}
      data-logo={hasDetail && showLogo ? '' : undefined}
    >
      <span className={styles.dot} data-pattern={color.pattern} style={dotStyle} aria-hidden="true" />
      {showLogo ? <ModelLogo model={name} className={styles.logo} /> : null}
      {hasDetail ? (
        <span className={styles.text}>
          <span className={styles.line}>{line}</span>
          <span className={styles.detail} data-model-detail="">
            {detail}
          </span>
        </span>
      ) : (
        line
      )}
    </span>
  );
}
