import { ChevronDown, PencilLine } from 'lucide-react';
import { type ReactElement, type RefObject, useState } from 'react';

import { Menu, MenuItem, MenuSeparator } from '../../../components/arc-x/menu/menu';
import { StarterPrompts } from '../../../components/arc-x/starter-prompts/starter-prompts';
import { Button } from '../../../components/arc/button/button';
import { fill } from '../../../lib/chat-strings';
import { PERSONAL } from '../../../lib/personal/personal-strings';
import { usePersonalValue } from '../../../lib/personal/state';
import { JOB_KINDS, type JobKind } from '../../../lib/personal/types';
import { ROUTINES_PAGE } from './routines-strings';
import { type TemplateId, TEMPLATES } from './templates';

const WORDS = ROUTINES_PAGE;

/** The New button: the templates, then the empty form. */
export function NewMenu(props: {
  buttonRef: RefObject<HTMLButtonElement | null>;
  disabled: boolean;
  onPick: (template: TemplateId | null) => void;
}): ReactElement {
  const [open, setOpen] = useState(false);
  return (
    <Menu
      label={WORDS.new}
      open={open}
      onOpenChange={setOpen}
      side="bottom"
      align="end"
      trigger={
        <Button ref={props.buttonRef} type="button" size="sm" disabled={props.disabled}>
          {WORDS.new}
          <ChevronDown size={14} strokeWidth={1.75} aria-hidden="true" />
        </Button>
      }
    >
      {TEMPLATES.map(({ id, icon: Icon, label, note }) => (
        <MenuItem
          key={id}
          icon={<Icon size={16} strokeWidth={1.75} />}
          label={label}
          note={note}
          onSelect={() => props.onPick(id)}
        />
      ))}
      <MenuSeparator />
      <MenuItem
        icon={<PencilLine size={16} strokeWidth={1.75} />}
        label={WORDS.emptyForm}
        onSelect={() => props.onPick(null)}
      />
    </Menu>
  );
}

/** The page before the first job: the templates as cards. */
export function FirstJobs({ onPick }: { onPick: (template: TemplateId) => void }): ReactElement {
  const agent = usePersonalValue((state) => state?.agentName ?? PERSONAL.title);
  const kinds: readonly JobKind[] = JOB_KINDS.filter((kind) => TEMPLATES.some((template) => template.kind === kind));
  return (
    <div className="grid justify-items-center">
      <StarterPrompts
        title={WORDS.empty.title}
        description={fill(WORDS.empty.description, { agent })}
        groups={kinds.map((kind) => ({ id: kind, label: WORDS.filters[kind] }))}
        prompts={TEMPLATES.map(({ id, kind, label, note }) => ({
          id,
          group: kind,
          title: label,
          description: note,
          prompt: '',
        }))}
        count={TEMPLATES.length}
        words={{ all: WORDS.empty.all, tabs: WORDS.empty.tabs }}
        onPick={({ id }) => onPick(id as TemplateId)}
      />
    </div>
  );
}
