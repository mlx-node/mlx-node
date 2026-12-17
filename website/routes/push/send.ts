import { defineHandler } from 'void';

import { handleSend } from '../../src/push/service';
import { pushDeps } from './_deps';

// The default export takes every method: with named ones, the others would get the site's 404 page and not a 405.
export default defineHandler((c) => handleSend(c.req.raw, pushDeps(c)));
