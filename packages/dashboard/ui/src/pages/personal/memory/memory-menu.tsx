import { Download, Ellipsis, Trash2 } from 'lucide-react';
import { type ReactElement, useRef, useState } from 'react';

import { IconButton } from '../../../components/arc-x/icon-button/icon-button';
import { Menu, MenuItem, MenuSeparator } from '../../../components/arc-x/menu/menu';
import { useRemoteSnapshot } from '../../../lib/remote';
import { DeleteEverything } from './delete-everything';
import { MEMORY_PAGE } from './memory-strings';
import { useExport } from './use-export';

/** What can be done with all notes at once. */
export function MemoryMenu({
  notes,
  onDeleted,
}: {
  notes: number | null;
  /** Every note is gone, and its history. */
  onDeleted: () => void;
}): ReactElement {
  const isRemote = useRemoteSnapshot()?.isRemoteSession === true;
  const [open, setOpen] = useState(false);
  const [asks, setAsks] = useState(false);
  const trigger = useRef<HTMLButtonElement>(null);
  const { isRunning, run } = useExport();
  return (
    <>
      <Menu
        label={MEMORY_PAGE.menu}
        open={open}
        onOpenChange={setOpen}
        side="bottom"
        align="end"
        trigger={
          <IconButton
            ref={trigger}
            label={MEMORY_PAGE.menu}
            loading={isRunning}
            icon={<Ellipsis size={16} strokeWidth={1.75} />}
          />
        }
      >
        <MenuItem
          icon={<Download size={14} strokeWidth={1.75} />}
          label={MEMORY_PAGE.export}
          note={MEMORY_PAGE.exportNote}
          onSelect={() => void run()}
        />
        {isRemote ? null : (
          <>
            <MenuSeparator />
            <MenuItem
              icon={<Trash2 size={14} strokeWidth={1.75} />}
              label={MEMORY_PAGE.remove}
              note={MEMORY_PAGE.removeNote}
              onSelect={() => setAsks(true)}
            />
          </>
        )}
      </Menu>
      <DeleteEverything
        what="memory"
        notes={notes}
        open={asks}
        onOpenChange={setAsks}
        onDone={onDeleted}
        returnFocus={() => trigger.current}
      />
    </>
  );
}
