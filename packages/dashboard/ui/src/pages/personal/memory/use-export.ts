import { useState } from 'react';

import { getExport } from '../../../lib/personal/api';
import { PERSONAL } from '../../../lib/personal/personal-strings';
import { problemDetail } from '../../../lib/personal/problem-words';
import { saveText } from '../../../lib/personal/save-text';
import { toast } from '../../../lib/toast';

/** The notes and routines as one Markdown file, through the window's own download. */
export function useExport(): { isRunning: boolean; run: () => Promise<void> } {
  const [isRunning, setRunning] = useState(false);
  const run = async (): Promise<void> => {
    if (isRunning) return;
    setRunning(true);
    try {
      const { name, text } = await getExport();
      saveText(name, text);
    } catch (error) {
      toast.error(PERSONAL.off.exportFailed, { description: problemDetail(error) });
    }
    setRunning(false);
  };
  return { isRunning, run };
}
