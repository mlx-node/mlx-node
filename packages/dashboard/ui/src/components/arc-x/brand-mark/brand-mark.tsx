import { SquareTerminal } from 'lucide-react';
import { type ReactElement, useMemo } from 'react';

import { commandProgram, programBrand } from '../../../lib/command-program';
import type { ProviderId } from '../../../lib/providers-types';
import styles from './brand-mark.module.css';
import { type Brand, BRAND_PATHS } from './brand-paths';

function BrandSvg({ brand, size, className }: { brand: Brand; size: number; className?: string }): ReactElement {
  const mark = BRAND_PATHS[brand];
  return (
    <svg className={className} viewBox={mark.viewBox} width={size} height={size} fill={mark.fill} aria-hidden>
      <path d={mark.d} fillRule={mark.fillRule} />
    </svg>
  );
}

export interface CommandMarkProps {
  /** The command line as the agent wrote it. */
  command: string;
}

/** The 14 px glyph of a command row: the logo of the program the command runs, else the terminal glyph. */
export function CommandMark({ command }: CommandMarkProps): ReactElement {
  const brand = useMemo(() => {
    const program = commandProgram(command);
    return program === null ? null : programBrand(program);
  }, [command]);
  if (brand === null) return <SquareTerminal size={14} strokeWidth={1.75} />;
  return <BrandSvg brand={brand} size={14} />;
}

/** The 14 px glyph of a web row: the logo of the provider that answered it. */
export function ProviderGlyph({ id }: { id: ProviderId }): ReactElement {
  return <BrandSvg brand={id} size={14} />;
}

export interface ProviderMarkProps {
  id: ProviderId;
  /** px. Default 16. */
  size?: 16 | 20;
}

/** A web provider's logo, in the box its letter tile had. */
export function ProviderMark({ id, size = 16 }: ProviderMarkProps): ReactElement {
  return <BrandSvg brand={id} size={size} className={styles.provider} />;
}

export interface GithubMarkProps {
  /** px. Default 16. */
  size?: 14 | 16;
}

/** The GitHub mark, in the text color. */
export function GithubMark({ size = 16 }: GithubMarkProps): ReactElement {
  return <BrandSvg brand="github" size={size} className={styles.provider} />;
}

/** The Cloudflare cloud, in Cloudflare orange, 20 px wide. */
export function CloudflareMark(): ReactElement {
  return <BrandSvg brand="cloudflare" size={20} className={styles.provider} />;
}
