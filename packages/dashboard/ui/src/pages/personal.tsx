import type { ComponentType, ReactElement } from 'react';
import { useLocation } from 'react-router-dom';

import Activity from './personal/activity';
import { PersonalLayout, type PersonalTab, personalTabOf } from './personal/layout';
import Memory from './personal/memory';
import Routines from './personal/routines';
import Thread from './personal/thread';

const PAGES: Record<PersonalTab, ComponentType> = {
  thread: Thread,
  routines: Routines,
  memory: Memory,
  activity: Activity,
};

/** `/personal` and its three other addresses: one page, which stays mounted between its tabs. */
export default function Personal(): ReactElement {
  const tab = personalTabOf(useLocation().pathname);
  const Shown = PAGES[tab];
  return (
    <PersonalLayout tab={tab}>
      <Shown />
    </PersonalLayout>
  );
}
