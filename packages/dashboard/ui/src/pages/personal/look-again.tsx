import { type ReactElement, useState } from 'react';

import { Button } from '../../components/arc/button/button';
import { PERSONAL } from '../../lib/personal/personal-strings';
import { personalState } from '../../lib/personal/state';

/** Reads the state of Personal again. */
export function LookAgain(): ReactElement {
  const [isLooking, setLooking] = useState(false);
  const look = async (): Promise<void> => {
    setLooking(true);
    await personalState.reload();
    setLooking(false);
  };
  return (
    <Button size="sm" variant="secondary" loading={isLooking} onClick={() => void look()}>
      {PERSONAL.load.again}
    </Button>
  );
}
