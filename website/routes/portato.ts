import { defineHandler } from 'void';

/** The old Portato page is part of / now. A browser keeps the link's #hash across the redirect. */
export const GET = defineHandler(
  () =>
    new Response(null, {
      status: 301,
      headers: { Location: '/', 'Cache-Control': 'public, max-age=86400' },
    }),
);
