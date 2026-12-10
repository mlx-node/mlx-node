import { useEffect, useState } from 'react';

import { getJson } from '../../lib/api';
import { useRemoteSnapshot } from '../../lib/remote';
import type { ModelsResponse } from '../../lib/types';

/**
 * The engine in use is this device's and it is stopped (`stopped`) with no model on the disk, so the way on is Models
 * and not the engine. False until that is known.
 */
export function useNoLocalModels(stopped: boolean): boolean {
  const own = useRemoteSnapshot()?.active.mode !== 'remote-engine';
  const ask = stopped && own;
  const [none, setNone] = useState(false);
  useEffect(() => {
    if (!ask) return;
    let shown = true;
    getJson<ModelsResponse>('/models').then(
      (body) => {
        if (shown) setNone(body.models.length === 0);
      },
      () => {},
    );
    return () => {
      shown = false;
      setNone(false);
    };
  }, [ask]);
  return ask && none;
}
