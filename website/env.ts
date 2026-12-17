import { defineEnv, string } from 'void/env';

export default defineEnv({
  /** Read by routes/download.ts. GitHub's unauthenticated API limit is per IP, and Worker IPs are shared. */
  GITHUB_TOKEN: string().optional(),
  /** Read by src/push/service.ts: the key that seals the push addresses, 32 bytes in base64. */
  PUSH_SEAL_KEY: string().optional(),
  /** Read by src/push/service.ts: the Apple team that both APNs keys belong to. */
  APNS_TEAM_ID: string().optional(),
  /** Read by src/push/service.ts: the text of the `.p8` file that signs pushes to TestFlight and App Store builds. */
  APNS_KEY_P8: string().optional(),
  /** Read by src/push/service.ts: the ID that Apple shows for APNS_KEY_P8. */
  APNS_KEY_ID: string().optional(),
  /** Read by src/push/service.ts: the text of the `.p8` file that signs pushes to builds from Xcode. */
  APNS_SANDBOX_KEY_P8: string().optional(),
  /** Read by src/push/service.ts: the ID that Apple shows for APNS_SANDBOX_KEY_P8. */
  APNS_SANDBOX_KEY_ID: string().optional(),
});
