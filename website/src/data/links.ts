/** Every external link the site uses, written once. */
export const REPO = 'https://github.com/mlx-node/mlx-node';

/** A file in the repository on the default branch. */
export const gh = (path: string) => `${REPO}/blob/main/${path}`;

/** The site's own route (routes/download.ts): a redirect to the latest build for the visitor's system. */
export const DOWNLOAD = '/download';
/** The same for Legato for Mac (routes/download/legato.ts). */
export const LEGATO_DOWNLOAD = '/download/legato';
/** The same for Legato for Windows (routes/download/legato-win.ts). */
export const LEGATO_WIN_DOWNLOAD = '/download/legato-win';
/** Links to the release pages. Never a link to a file: file names carry a version (O14). */
export const RELEASE = `${REPO}/releases/latest`;
export const RELEASES = `${REPO}/releases`;
export const ISSUES = `${REPO}/issues`;
export const I142 = `${REPO}/issues/142`;

/** The organization page. The org owns the ten public packages and the native ones (checked against the registry's org package list). */
export const NPM_ORG = 'https://www.npmjs.com/org/mlx-node';

export const LICENSE = gh('LICENSE');
/** Names the Arc Pro files, which the MIT license does not cover. */
export const NOTICES = gh('THIRD_PARTY_NOTICES');
export const CONTRIBUTING = gh('CONTRIBUTING.md');
export const ARCHITECTURE = gh('docs/architecture.md');
export const CONCURRENT_NOTES = gh('docs/concurrent-inference.md#dflash2-lanes-qwen35-dense');
export const DEEPSEEK_NOTES = gh('docs/models.md#deepseek-v41-flash');
export const DESKTOP_UPDATES = gh('packages/desktop/README.md#updates');
/** Portato for iPhone has no store page yet: the public link of its external TestFlight group. */
export const TESTFLIGHT = 'https://testflight.apple.com/join/1NSyRSWV';
/** Legato for iPhone and iPad: the public link of its TestFlight group, once the group is open to all. */
export const LEGATO_TESTFLIGHT: string | null = null;
/** Portato in the Microsoft Store: Windows 11 on ARM64. */
export const STORE = 'https://apps.microsoft.com/detail/9NR38V5FCX2N';
