import { MlxMark } from '@/brand/MlxMark';
import { MegaMenuMorph, type MegaMenuItem, type MegaMenuLink } from '@/components/arc/mega-menu-morph/mega-menu-morph';
import { navActions, navItems, type NavLink } from '@/data/nav';
import type { HeaderSection } from '@/data/routes';
import { LegatoMark } from '@/legato/Mark';
import { IslandIds } from '@/ui/IslandIds';
import {
  BookOpen,
  Bot,
  Download,
  Gauge,
  GraduationCap,
  History,
  KeyRound,
  Keyboard,
  LaptopMinimal,
  ListOrdered,
  LockKeyhole,
  MessageSquareCode,
  MessagesSquare,
  Mic,
  ScanText,
  Server,
  ShieldCheck,
  Smartphone,
  SquareTerminal,
  TextCursorInput,
  Volume2,
  type LucideIcon,
} from 'lucide-react';
import { type FocusEvent, useEffect, useState } from 'react';

const ICONS: Record<string, LucideIcon | typeof LegatoMark> = {
  chat: MessageSquareCode,
  panel: Gauge,
  phone: Smartphone,
  remote: LaptopMinimal,
  local: LockKeyhole,
  legato: LegatoMark,
  desk: TextCursorInput,
  keyboard: Keyboard,
  key: KeyRound,
  download: Download,
  guide: BookOpen,
  changelog: History,
  cli: SquareTerminal,
  lm: MessagesSquare,
  server: Server,
  agent: Bot,
  vlm: ScanText,
  asr: Mic,
  tts: Volume2,
  rerank: ListOrdered,
  privacy: ShieldCheck,
  trl: GraduationCap,
};

const withIcon = (link: NavLink): MegaMenuLink => {
  const Icon = ICONS[link.icon];
  return {
    label: link.label,
    description: link.description,
    href: link.href,
    icon: <Icon size={16} strokeWidth={1.75} aria-hidden="true" />,
  };
};

/** The destinations come from data/nav.ts; the icons and the feature card's picture are added here. */
const ITEMS: MegaMenuItem[] = navItems.map((item) =>
  'href' in item
    ? item
    : {
        value: item.value,
        label: item.label,
        groups: item.groups.map((group) => ({ title: group.title, links: group.links.map(withIcon) })),
        feature: item.feature
          ? {
              title: item.feature.title,
              description: item.feature.description,
              cta: item.feature.cta,
              href: item.feature.href,
              media: <MlxMark height={28} className="nav-mark" />,
            }
          : undefined,
      },
);

const BRAND = {
  name: 'Portato',
  href: '/',
  mark: <img src="/portato-icon.png" width={22} height={22} alt="" />,
};

/**
 * The block closes its phone sheet on Escape and on a press outside, not when Tab moves focus out of it, so the sheet
 * would stay open over the page while focus walks the links under it. When focus leaves the header for another element
 * on the page and the sheet is open, its toggle closes it (a click on the toggle moves no focus).
 */
const closeSheetOnLeave = (event: FocusEvent<HTMLDivElement>) => {
  const next = event.relatedTarget;
  if (!(next instanceof Node) || event.currentTarget.contains(next)) return;
  const toggle = event.currentTarget.querySelector<HTMLButtonElement>('[data-mm-toggle][aria-expanded="true"]');
  toggle?.click();
};

/**
 * The header of every page: Arc mega-menu-morph with the app and library menus. The island boundary carries a string
 * and a boolean; the icons and the marks are built here. No onNavigate is passed, so every destination is a plain link.
 * The bar sits in the page's column (style.css); `wide` gives it the docs column instead.
 */
export default function SiteTop({ current, wide = false }: { current?: HeaderSection; wide?: boolean }) {
  // The block folds its row from a measurement, which needs a script. Until it runs, style.css keeps a narrow
  // window from showing the unfolded row (data-ready is absent in the server HTML).
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  return (
    <IslandIds name="site-top">
      <div
        className="site-top"
        data-ready={ready || undefined}
        data-wide={wide || undefined}
        onBlur={closeSheetOnLeave}
      >
        <MegaMenuMorph
          brand={BRAND}
          items={ITEMS}
          current={current}
          actions={navActions}
          collapseBelow="auto"
          label="Main"
        />
      </div>
    </IslandIds>
  );
}
