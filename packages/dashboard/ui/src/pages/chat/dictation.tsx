import { Mic } from 'lucide-react';
import { useEffect, useRef, useState, type ReactElement, type RefObject } from 'react';

import { IconButton } from '../../components/arc-x/icon-button/icon-button';
import { Popover, PopoverContent, PopoverTrigger } from '../../components/arc/popover/popover';
import { CHAT } from '../../lib/chat-strings';
import { VoicePanel, type PanelControl } from './dictation-panel';
import { viewDraft, watchCaret, type DraftView, type Placement } from './dictation-target';
import styles from './dictation.module.css';

export interface DictationButtonProps {
  area: RefObject<HTMLTextAreaElement | null>;
  /** The conversation of the draft. The panel stays open when it changes, and its text goes into the draft shown. */
  thread: string;
  /** The text model of the composer. Null: speech goes in as it was said. */
  model: string | null;
  /** The draft; a change of it draws the panel again. */
  value: string;
  /** The draft now, also between two renders. */
  read: () => string;
  onChange: (text: string) => void;
}

/** Types `text` over `start` to `end` of the box as the user would, so Undo takes it back. False: nothing was typed. */
function typeInto(area: HTMLTextAreaElement, { start, end, text }: Placement): boolean {
  area.focus({ preventScroll: true });
  // A page over the chat makes the box inert, and the command would type into the panel.
  if (document.activeElement !== area) return false;
  area.setSelectionRange(start, end);
  return typeof document.execCommand === 'function' && document.execCommand('insertText', false, text);
}

/** The microphone of the composer and its panel. The panel never sends: its text goes into the draft. */
export function DictationButton({ area, thread, model, read, onChange }: DictationButtonProps): ReactElement {
  const [open, setOpen] = useState(false);
  /** One panel for each time it opens; it stays drawn while it fades out. */
  const [visit, setVisit] = useState(0);
  const control = useRef<PanelControl | null>(null);
  /** Where the caret goes once the panel is gone. Null: the focus goes back to the microphone. */
  const caret = useRef<number | null>(null);
  /** The focus comes back from the panel by itself: no tooltip over the draft. */
  const returning = useRef(false);

  useEffect(() => (area.current === null ? undefined : watchCaret(area.current)), [area]);

  const view = (): DraftView => {
    const node = area.current;
    const text = read();
    return node === null
      ? { thread, value: text, start: text.length, end: text.length }
      : viewDraft(node, thread, text);
  };

  const close = (): void => {
    control.current?.stop();
    setOpen(false);
  };

  const apply = (placement: Placement): void => {
    const node = area.current;
    if (node === null) return;
    const { start, end, text } = placement;
    const now = read();
    caret.current = start + text.length;
    if (!typeInto(node, placement)) onChange(now.slice(0, start) + text + now.slice(end));
    close();
  };

  const onOpenChange = (next: boolean): void => {
    if (!next) {
      // A second press of the microphone ends the recording. The other steps hold words that only Cancel or × drop.
      if (control.current?.held === true) control.current.finish();
      else close();
      return;
    }
    caret.current = null;
    setVisit((n) => n + 1);
    setOpen(true);
  };

  const keep = (event: Event): void => {
    if (control.current?.held === true) event.preventDefault();
  };

  return (
    <Popover open={open} onOpenChange={onOpenChange}>
      <PopoverTrigger asChild>
        <IconButton
          label={CHAT.voice.label}
          size="md"
          icon={<Mic size={17} aria-hidden="true" />}
          onFocus={(event) => {
            if (returning.current) event.preventDefault();
            returning.current = false;
          }}
        />
      </PopoverTrigger>
      <PopoverContent
        side="top"
        align="end"
        aria-label={CHAT.voice.label}
        className={styles.panel}
        // Each step puts the focus on its own control.
        onOpenAutoFocus={(event) => event.preventDefault()}
        onEscapeKeyDown={(event) => {
          keep(event);
          // This Escape takes back a word of an input method.
          if (event.isComposing || event.keyCode === 229) event.preventDefault();
        }}
        onInteractOutside={(event) => {
          keep(event);
          if (control.current?.typed === true) event.preventDefault();
        }}
        onCloseAutoFocus={(event) => {
          const at = caret.current;
          returning.current = at === null;
          if (at === null) return;
          event.preventDefault();
          caret.current = null;
          const node = area.current;
          if (node === null || document.activeElement === node) return;
          node.focus({ preventScroll: true });
          node.setSelectionRange(at, at);
        }}
      >
        <VoicePanel key={visit} control={control} model={model} view={view} onApply={apply} onClose={close} />
      </PopoverContent>
    </Popover>
  );
}
