import { createContext, type ReactElement, type ReactNode, useContext, useEffect, useState } from 'react';
import { Navigate, useLocation, useNavigate } from 'react-router-dom';

import { DashboardApiError } from '../lib/api';
import { hasDismissedOnboarding } from '../lib/onboarding';
import type { ModelsResponse } from '../lib/types';
import { useJson } from '../lib/use-api';

const FirstRunCheckingContext = createContext(false);

/** True while the first-run gate at `/` is still waiting for `/models` to settle. */
export function useFirstRunChecking(): boolean {
  return useContext(FirstRunCheckingContext);
}

/**
 * Entry at `/` with an empty model library (not dismissed for that library) goes to `/welcome`. Decided once, on
 * entry: a user already in the workspace who deletes the last model stays where they are. A models folder that is a
 * link to a missing disk is not an empty library: that entry goes to `/models`, which says so.
 */
export function FirstRunGate({ children }: { children: ReactNode }): ReactElement {
  const location = useLocation();
  const navigate = useNavigate();
  const [initialLocation] = useState(() => ({
    pathname: location.pathname,
    search: location.search,
    hash: location.hash,
    key: location.key,
  }));
  const [checking, setChecking] = useState(location.pathname === '/' && location.search === '' && location.hash === '');
  const models = useJson<ModelsResponse>('/models');
  const onInitialRoot =
    location.pathname === '/' &&
    location.search === initialLocation.search &&
    location.hash === initialLocation.hash &&
    location.key === initialLocation.key;
  const active = checking && onInitialRoot;
  const settled = active && !models.loading && !models.refreshing;
  const unavailable =
    settled && models.error instanceof DashboardApiError && models.error.reason === 'models-dir-unavailable';
  const shouldOnboard =
    settled &&
    models.error === undefined &&
    models.data !== undefined &&
    models.data.dir.length > 0 &&
    models.data.models.length === 0 &&
    !hasDismissedOnboarding(models.data.dir);

  useEffect(() => {
    if (!checking) return;
    if (!onInitialRoot) {
      setChecking(false);
      return;
    }
    if (!settled) return;
    if (unavailable) {
      setChecking(false);
      void navigate('/models', { replace: true });
      return;
    }
    if (!shouldOnboard) {
      setChecking(false);
    }
  }, [checking, onInitialRoot, settled, unavailable, shouldOnboard, navigate]);

  if (shouldOnboard) {
    return <Navigate to="/welcome" replace />;
  }
  return <FirstRunCheckingContext.Provider value={active}>{children}</FirstRunCheckingContext.Provider>;
}
