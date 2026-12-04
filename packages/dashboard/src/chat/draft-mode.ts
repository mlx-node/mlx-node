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
   * a `noFolder` create claims). False: a move down below the default, which needs no folder.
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
 * pick of its own shows the default (`defaultMode`, read at each call), and its create starts in it. A pick, up or
 * down, is that mode whatever the default does later.
 */
export class PermissionDraft {
  /** Every draft route call and every claim adds 1: a move up that waited is refused when it changed. */
  epoch = 0;
  private slot: Slot | null = null;
  /** Draft -> the conversation that took its pick; apart from the slot, so a later pick or `clear` keeps the forward. */
  private readonly taken = new Map<string, string>();

  constructor(private readonly defaultMode: () => PermissionMode) {}

  /** The slot's mode when it is this draft's, else the default. */
  modeOf(draft: string): PermissionMode {
    const slot = this.slot;
    return slot !== null && slot.draft === draft ? slot.mode : this.defaultMode();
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
   * A move down by the user: the draft's pick for its life, Ask too, whatever the default does later. A confirmed pick
   * keeps its folder; with no pick of this draft it becomes this draft's pick, which replaces another draft's slot.
   */
  lower(draft: string, target: PermissionMode): void {
    const slot = this.slot;
    if (slot !== null && slot.draft === draft) slot.mode = target;
    else this.slot = { draft, mode: target, confirmed: false, cwd: null };
  }

  /** The draft left the New screen: its slot goes, never another draft's. True when it held the slot. */
  leave(draft: string): boolean {
    this.epoch += 1;
    if (this.slot === null || this.slot.draft !== draft) return false;
    this.slot = null;
    return true;
  }

  /**
   * The mode the conversation just made from this draft in `cwd` starts in (null: made without a folder); the slot
   * empties. The draft's pick, else the default; a confirmed pick made for another folder gives Ask, as does no draft.
   * `shown`: the mode the page's chip showed at Send (Ask when the page sent none); no grant passes it, so a default
   * or a pick that changed after the page drew its chip never starts the conversation higher than the user saw. Null
   * for Ask.
   */
  claim(draft: string | undefined, cwd: string | null, conversation: string, shown: PermissionMode): DraftGrant | null {
    if (draft === undefined) return null;
    this.epoch += 1;
    if (this.taken.has(draft)) return null;
    const slot = this.slot;
    let base: { mode: PermissionMode; by: DraftGrant['by'] };
    if (slot === null || slot.draft !== draft) {
      base = { mode: this.defaultMode(), by: 'default' };
    } else {
      this.slot = null;
      base = { mode: slot.confirmed && slot.cwd !== cwd ? 'ask' : slot.mode, by: 'user' };
    }
    const mode = lowest(base.mode, shown);
    if (mode === 'ask') return null;
    this.taken.set(draft, conversation);
    return { mode, by: base.by };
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

  /** The slot's draft and its mode; null when empty. */
  shown(): { draft: string; mode: PermissionMode } | null {
    const slot = this.slot;
    return slot === null ? null : { draft: slot.draft, mode: slot.mode };
  }
}
