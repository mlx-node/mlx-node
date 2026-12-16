// The parts the Chat and Work mocks share: the list column, the composer dock, the thread menu, the delete popover.
// Each is the app's own component with the props pages/chat.tsx and pages/chat/list-pane.tsx give it; the values are
// constants here, where the page computes them from live state.
import { type pdfModel, run, type workModel } from '@/data/portato-run';
import { CompactField } from '@dashboard/components/arc-x/compact-field/compact-field';
import { ComposerTray } from '@dashboard/components/arc-x/composer-tray/composer-tray';
import { Composer } from '@dashboard/components/arc-x/composer/composer';
import { ConfirmPopover, type ConfirmContent } from '@dashboard/components/arc-x/confirm-popover/confirm-popover';
import {
  ConversationList,
  type ConversationGroup,
} from '@dashboard/components/arc-x/conversation-list/conversation-list';
import { ModelPicker, type ModelBaseOption } from '@dashboard/components/arc-x/model-picker/model-picker';
import { ToolChip } from '@dashboard/components/arc-x/tool-chip/tool-chip';
import { SearchField } from '@dashboard/components/arc/search-field/search-field';
import { CHAT } from '@dashboard/lib/chat-strings';
import { ThreadMenu } from '@dashboard/pages/chat/thread-bar';
import { Plus, Trash2 } from 'lucide-react';
import type { ReactNode } from 'react';

import { noop } from './still';

/** The delete popover's words. Never opened in a picture; ThreadBar needs them to draw its delete button. */
export const REMOVE: ConfirmContent = {
  title: 'Delete this conversation?',
  description: 'It is removed with its history.',
  confirmLabel: 'Delete',
  workingLabel: 'Deleting…',
  successLabel: 'Deleted',
  onConfirm: async () => {},
};

/** The model a message box names. */
export type ComposerModel = Pick<
  typeof run.model | typeof pdfModel | typeof workModel,
  'name' | 'folder' | 'quant' | 'contextWindow'
>;

/**
 * The model menu, closed: only its chip ("Qwen3.8-27B High") is drawn. The rows are never shown, so they hold the
 * run's model alone (the app builds them from the loaded models with `modelBases()`).
 */
function bases(model: ComposerModel): ModelBaseOption[] {
  const chat = model === run.model;
  return [
    {
      base: model.name,
      ...(chat ? { note: 'Best tool use', recommended: true } : {}),
      state: 'loaded',
      facts: chat ? ['reads 190K words'] : [],
      preselect: model.folder,
      variants: [
        {
          id: model.folder,
          label: model.quant,
          state: 'loaded',
          facts: chat ? ['GGUF', '18.6 GB'] : [],
          effort: {
            levels: [
              { value: 'off', label: 'Off' },
              { value: 'low', label: 'Low' },
              { value: 'high', label: 'High' },
            ],
            value: 'high',
            defaultValue: 'high',
          },
        },
      ],
    },
  ];
}

export function threadMenu(): ReactNode {
  return (
    <ThreadMenu
      fork={{ off: null, onFork: noop }}
      compact={{ off: null, full: null, onCompact: noop }}
      recap={{ off: null, onRecap: noop }}
    />
  );
}

function deleteControl(): ReactNode {
  return (
    <ConfirmPopover
      trigger={{ kind: 'icon', label: CHAT.remove, icon: <Trash2 size={14} strokeWidth={1.75} /> }}
      align="end"
      {...REMOVE}
    />
  );
}

/** The list column, as list-pane.tsx lays it out: the search field over the conversation list. */
export function listPane(groups: ConversationGroup[], currentId: string, now: number): ReactNode {
  return (
    <div className="grid content-start gap-1">
      <div className="px-3 pt-2 pb-1">
        <CompactField>
          <SearchField label={CHAT.listSearch} placeholder={CHAT.listSearchPlaceholder} value="" onValueChange={noop} />
        </CompactField>
      </div>
      <ConversationList
        label={CHAT.conversations}
        groups={groups}
        currentId={currentId}
        hrefFor={() => '#'}
        onOpen={noop}
        onRename={noop}
        renderDelete={deleteControl}
        now={now}
      />
    </div>
  );
}

/**
 * The dock: the message box at rest, empty, with the conversation's context ring. `extra` is the Work chip that
 * follows the model chip.
 */
export function composer(
  used: number,
  crowded: boolean,
  extra?: ReactNode,
  model: ComposerModel = run.model,
): ReactNode {
  return (
    <div className="grid gap-2">
      <ComposerTray tray={null} label={CHAT.tray.label}>
        <Composer
          value=""
          onValueChange={noop}
          placeholder={CHAT.placeholderReply}
          phase="idle"
          onSend={noop}
          onStop={noop}
          context={{ used, window: model.contextWindow }}
          tools={
            <>
              <ToolChip compact icon={<Plus size={14} strokeWidth={1.75} />} label={CHAT.tools} />
              <ModelPicker value={model.folder} bases={bases(model)} onValueChange={noop} crowded={crowded} />
              {extra}
            </>
          }
        />
      </ComposerTray>
    </div>
  );
}
