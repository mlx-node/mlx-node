import { useEffect, useLayoutEffect, useRef } from 'react';
import { useNavigate } from 'react-router-dom';

import { onOpenTarget } from '../lib/open-target';

/** Goes to what a click on a system notification opens, from every page, the first run included. */
export function OpenTargetHost(): null {
  const navigate = useNavigate();
  const navigateRef = useRef(navigate);
  useLayoutEffect(() => {
    navigateRef.current = navigate;
  }, [navigate]);
  useEffect(
    () =>
      onOpenTarget((path) => {
        if (window.location.pathname + window.location.search !== path) void navigateRef.current(path);
      }),
    [],
  );
  return null;
}
