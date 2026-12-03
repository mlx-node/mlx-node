import { defineEnv, string } from 'void/env';

export default defineEnv({
  /** Read by routes/download.ts. GitHub's unauthenticated API limit is per IP, and Worker IPs are shared. */
  GITHUB_TOKEN: string().optional(),
});
