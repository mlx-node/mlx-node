import type { PermissionMode } from './types.js';

type Raised = 'auto' | 'bypass';

const RANK: Readonly<Record<PermissionMode, number>> = { ask: 0, auto: 1, bypass: 2 };

function lowest(a: PermissionMode, b: PermissionMode): PermissionMode {
  return RANK[a] <= RANK[b] ? a : b;
}

interface Slot {
  draft: string;
  mode: PermissionMode;
  /**
   * True: a confirm's move up made it, for `cwd`, the folder `checkWorkFolder` returned (null: no folder, which only
   * a `noFolder` create claims). False: a move down below the default, a ceiling the default never passes.
   */
  confirmed: boolean;
  cwd: string | null;
}

/** What a create takes from its draft: the mode, and whether it came from the default in Settings. */
export interface DraftGrant {
  mode: Raised;
  by: 'user' | 'default';
}

/**
 * The mode picked on the New Work screen before a conversation exists. One at a time; never on disk. A draft with no
 * pick of its own shows the default (`defaultMode`, read at each call), and its create starts in it.
 */
export class PermissionDraft {
  /** Every draft route call and every claim adds 1: a move up that waited is refused when it changed. */
  epoch = 0;
  private slot: Slot | null = null;
  /** Draft -> the conversation that took its pick; apart from the slot, so a later pick or `clear` keeps the forward. */
  private readonly taken = new Map<string, string>();

  constructor(private readonly defaultMode: () => PermissionMode) {}

  private shownMode(slot: Slot): PermissionMode {
    return slot.confirmed ? slot.mode : lowest(slot.mode, this.defaultMode());
  }

  /** The slot's mode when it is this draft's, else the default. */
  modeOf(draft: string): PermissionMode {
    const slot = this.slot;
    return slot !== null && slot.draft === draft ? this.shownMode(slot) : this.defaultMode();
  }

  /** The conversation that took this draft's pick, else null. */
  spent(draft: string): string | null {
    return this.taken.get(draft) ?? null;
  }

  /** A confirmed move up; replaces whatever the slot held. */
  set(draft: string, mode: Raised, cwd: string | null): void {
    this.slot = { draft, mode, confirmed: true, cwd };
  }

  /**
   * A move down. A confirmed pick keeps its folder; with no pick of this draft it becomes a ceiling below the
   * default, which replaces another draft's slot. Ask with an Ask default empties the slot.
   */
  lower(draft: string, target: PermissionMode): void {
    const slot = this.slot;
    const own = slot !== null && slot.draft === draft ? slot : null;
    if (target === 'ask' && this.defaultMode() === 'ask') {
      if (own !== null) this.slot = null;
      return;
    }
    if (own !== null) own.mode = target;
    else this.slot = { draft, mode: target, confirmed: false, cwd: null };
  }

  /**
   * The mode the conversation just made from this draft in `cwd` starts in (null: made without a folder); the slot
   * empties. A confirmed pick made for another folder gives Ask, as does no draft. Null for Ask. `shown`: the mode the
   * page's chip showed at Send when it showed the default (Ask when the page sent none); with no pick the default never
   * passes it, so a default raised after the page drew its chip does not start the conversation higher than the user
   * saw. A pick of the draft keeps its own rules.
   */
  claim(draft: string | undefined, cwd: string | null, conversation: string, shown: PermissionMode): DraftGrant | null {
    if (draft === undefined) return null;
    this.epoch += 1;
    if (this.taken.has(draft)) return null;
    const current = this.defaultMode();
    const slot = this.slot;
    let grant: DraftGrant | null;
    if (slot === null || slot.draft !== draft) {
      const mode = lowest(current, shown);
      grant = mode === 'ask' ? null : { mode, by: 'default' };
    } else {
      this.slot = null;
      const mode = this.shownMode(slot);
      if (mode === 'ask' || (slot.confirmed && slot.cwd !== cwd)) grant = null;
      else grant = { mode, by: !slot.confirmed && mode === current ? 'default' : 'user' };
    }
    if (grant !== null) this.taken.set(draft, conversation);
    return grant;
  }

  /** The conversation was deleted: its draft goes. */
  forget(conversation: string): void {
    for (const [draft, owner] of this.taken) if (owner === conversation) this.taken.delete(draft);
  }

  /** True when something was shown. */
  clear(): boolean {
    const was = this.shown() !== null;
    this.slot = null;
    this.epoch += 1;
    return was;
  }

  /** The slot's draft and the mode it shows; null when empty. */
  shown(): { draft: string; mode: PermissionMode } | null {
    const slot = this.slot;
    return slot === null ? null : { draft: slot.draft, mode: this.shownMode(slot) };
  }
}
