/**
 * The site matcher's case table. `site-match.test.ts` runs it on MAIN's copy (`src/onepassword/site-match.ts`) and on
 * the Control Panel's hint copy (`@mlx-node/dashboard`), so both answer every row the same.
 */

import type { Autofill, FillableOrigin, SiteRule, SiteVerdict } from '../src/onepassword/site-match.js';

export interface VerdictCase {
  name: string;
  websites: SiteRule[];
  origin: string;
  verdict: SiteVerdict;
}

const site = (url: string, autofill: Autofill): SiteRule => ({ url, autofill });

export const VERDICT_CASES: VerdictCase[] = [
  // exact: scheme, host and port.
  {
    name: 'exact, same origin',
    websites: [site('https://github.com/login', 'exact')],
    origin: 'https://github.com',
    verdict: 'match',
  },
  {
    name: 'exact, port differs',
    websites: [site('https://github.com:8443', 'exact')],
    origin: 'https://github.com',
    verdict: 'not-for-site',
  },
  {
    name: 'exact, origin on another port',
    websites: [site('https://github.com', 'exact')],
    origin: 'https://github.com:8443',
    verdict: 'not-for-site',
  },
  {
    name: 'exact, subdomain',
    websites: [site('https://github.com', 'exact')],
    origin: 'https://gist.github.com',
    verdict: 'not-for-site',
  },
  {
    name: 'exact, default port written out on both sides',
    websites: [site('https://github.com:443/login', 'exact')],
    origin: 'https://github.com:443',
    verdict: 'match',
  },
  // anywhere: the registrable domain, private section of the list included.
  {
    name: 'anywhere, subdomain',
    websites: [site('https://github.com', 'anywhere')],
    origin: 'https://gist.github.com',
    verdict: 'match',
  },
  {
    name: 'anywhere, rule on a subdomain, origin on the parent',
    websites: [site('https://gist.github.com', 'anywhere')],
    origin: 'https://github.com',
    verdict: 'match',
  },
  {
    name: 'anywhere, another port on the same site',
    websites: [site('https://github.com', 'anywhere')],
    origin: 'https://github.com:8443',
    verdict: 'match',
  },
  {
    name: 'anywhere, github.io sites are separate',
    websites: [site('https://a.github.io', 'anywhere')],
    origin: 'https://b.github.io',
    verdict: 'not-for-site',
  },
  {
    name: 'anywhere, under one github.io site',
    websites: [site('https://a.github.io', 'anywhere')],
    origin: 'https://docs.a.github.io',
    verdict: 'match',
  },
  {
    name: 'anywhere, vercel.app sites are separate',
    websites: [site('https://app-one.vercel.app', 'anywhere')],
    origin: 'https://app-two.vercel.app',
    verdict: 'not-for-site',
  },
  {
    name: 'anywhere, a rule on the bare vercel.app suffix',
    websites: [site('https://vercel.app', 'anywhere')],
    origin: 'https://app-one.vercel.app',
    verdict: 'not-for-site',
  },
  {
    name: 'anywhere, co.uk subdomain',
    websites: [site('https://www.bbc.co.uk', 'anywhere')],
    origin: 'https://account.bbc.co.uk',
    verdict: 'match',
  },
  {
    name: 'anywhere, another co.uk site',
    websites: [site('https://bbc.co.uk', 'anywhere')],
    origin: 'https://itv.co.uk',
    verdict: 'not-for-site',
  },
  {
    name: 'anywhere, a rule on the bare co.uk suffix',
    websites: [site('https://co.uk', 'anywhere')],
    origin: 'https://bbc.co.uk',
    verdict: 'not-for-site',
  },
  {
    name: 'anywhere, unknown suffix, another host',
    websites: [site('https://b.corp.internal', 'anywhere')],
    origin: 'https://a.corp.internal',
    verdict: 'not-for-site',
  },
  {
    name: 'anywhere, unknown suffix, same host',
    websites: [site('https://b.corp.internal', 'anywhere')],
    origin: 'https://b.corp.internal',
    verdict: 'match',
  },
  {
    name: 'anywhere on an IP is exact',
    websites: [site('https://10.0.0.5', 'anywhere')],
    origin: 'https://10.0.0.6',
    verdict: 'not-for-site',
  },
  {
    name: 'anywhere on an IP, same address',
    websites: [site('https://10.0.0.5', 'anywhere')],
    origin: 'https://10.0.0.5',
    verdict: 'match',
  },
  // IDN: URL gives the punycode host on both sides.
  {
    name: 'IDN rule, punycode origin, anywhere',
    websites: [site('https://bücher.de/login', 'anywhere')],
    origin: 'https://www.xn--bcher-kva.de',
    verdict: 'match',
  },
  {
    name: 'IDN rule, punycode origin, exact',
    websites: [site('https://bücher.de', 'exact')],
    origin: 'https://xn--bcher-kva.de',
    verdict: 'match',
  },
  // Loopback: http or https on localhost, 127.0.0.1 and [::1], always by exact origin.
  {
    name: 'http://localhost:3000, exact',
    websites: [site('http://localhost:3000', 'exact')],
    origin: 'http://localhost:3000',
    verdict: 'match',
  },
  {
    name: 'localhost, port differs',
    websites: [site('http://localhost:3000', 'exact')],
    origin: 'http://localhost:4000',
    verdict: 'not-for-site',
  },
  {
    name: 'localhost, anywhere is still exact',
    websites: [site('http://localhost:3000', 'anywhere')],
    origin: 'http://localhost:4000',
    verdict: 'not-for-site',
  },
  {
    name: 'localhost, scheme differs',
    websites: [site('https://localhost:3000', 'exact')],
    origin: 'http://localhost:3000',
    verdict: 'not-for-site',
  },
  {
    name: '127.0.0.1 over http',
    websites: [site('http://127.0.0.1:8080/admin', 'exact')],
    origin: 'http://127.0.0.1:8080',
    verdict: 'match',
  },
  {
    name: '[::1] over http',
    websites: [site('http://[::1]:5173', 'anywhere')],
    origin: 'http://[::1]:5173',
    verdict: 'match',
  },
  {
    name: 'a host:port rule with no scheme is https',
    websites: [site('localhost:3000', 'exact')],
    origin: 'https://localhost:3000',
    verdict: 'match',
  },
  {
    name: 'a host:port rule with no scheme does not cover http',
    websites: [site('localhost:3000', 'exact')],
    origin: 'http://localhost:3000',
    verdict: 'not-for-site',
  },
  // Not https.
  {
    name: 'http://192.168.1.1 origin',
    websites: [site('http://192.168.1.1', 'exact')],
    origin: 'http://192.168.1.1',
    verdict: 'not-https',
  },
  {
    name: 'http://192.168.1.1 rule, https origin',
    websites: [site('http://192.168.1.1', 'exact')],
    origin: 'https://192.168.1.1',
    verdict: 'not-https',
  },
  {
    name: 'http rule that would cover the origin over https',
    websites: [site('http://example.com', 'anywhere')],
    origin: 'https://www.example.com',
    verdict: 'not-https',
  },
  {
    name: 'http rule that would not cover the origin even over https',
    websites: [site('http://example.com', 'exact')],
    origin: 'https://www.example.com',
    verdict: 'not-for-site',
  },
  {
    name: 'http origin on a public host',
    websites: [site('https://github.com', 'anywhere')],
    origin: 'http://github.com',
    verdict: 'not-https',
  },
  { name: '"null" origin', websites: [site('https://github.com', 'anywhere')], origin: 'null', verdict: 'not-https' },
  {
    name: 'file: origin',
    websites: [site('https://github.com', 'anywhere')],
    origin: 'file:///Users/me/login.html',
    verdict: 'not-https',
  },
  {
    name: 'an address with a path is not an origin',
    websites: [site('https://github.com', 'anywhere')],
    origin: 'https://github.com/login',
    verdict: 'not-https',
  },
  {
    name: 'an origin with a user name is not an origin',
    websites: [site('https://github.com', 'anywhere')],
    origin: 'https://me@github.com',
    verdict: 'not-https',
  },
  // Spelling.
  {
    name: 'uppercase rule host',
    websites: [site('HTTPS://GitHub.COM/Login', 'exact')],
    origin: 'https://github.com',
    verdict: 'match',
  },
  {
    name: 'uppercase origin host',
    websites: [site('https://github.com', 'exact')],
    origin: 'https://GITHUB.com',
    verdict: 'match',
  },
  {
    name: 'a rule with no scheme is https',
    websites: [site('github.com', 'anywhere')],
    origin: 'https://gist.github.com',
    verdict: 'match',
  },
  {
    name: 'trailing dot on the origin is another host',
    websites: [site('https://github.com', 'anywhere')],
    origin: 'https://github.com.',
    verdict: 'not-for-site',
  },
  {
    name: 'trailing dot on the rule is another host',
    websites: [site('https://github.com.', 'exact')],
    origin: 'https://github.com',
    verdict: 'not-for-site',
  },
  {
    name: 'a rule with a user name and password',
    websites: [site('https://me:pw@github.com', 'exact')],
    origin: 'https://github.com',
    verdict: 'not-for-site',
  },
  {
    name: 'a rule whose user name looks like a host',
    websites: [site('https://github.com@evil.example.com', 'anywhere')],
    origin: 'https://evil.example.com',
    verdict: 'not-for-site',
  },
  {
    name: 'an app link rule',
    websites: [site('android://com.github.android', 'anywhere')],
    origin: 'https://github.com',
    verdict: 'not-for-site',
  },
  {
    name: 'a javascript: rule',
    websites: [site('javascript:alert(1)', 'anywhere')],
    origin: 'https://github.com',
    verdict: 'not-for-site',
  },
  { name: 'no websites', websites: [], origin: 'https://github.com', verdict: 'not-for-site' },
  // never.
  { name: 'never', websites: [site('https://github.com', 'never')], origin: 'https://github.com', verdict: 'never' },
  {
    name: 'never covers the whole site',
    websites: [site('https://github.com', 'never')],
    origin: 'https://gist.github.com',
    verdict: 'never',
  },
  {
    name: 'never on an http origin',
    websites: [site('https://github.com', 'never')],
    origin: 'http://github.com',
    verdict: 'never',
  },
  {
    name: 'never alongside anywhere on the same site',
    websites: [site('https://github.com', 'never'), site('https://github.com/login', 'anywhere')],
    origin: 'https://github.com',
    verdict: 'match',
  },
  {
    name: 'never alongside anywhere, origin on the never site',
    websites: [site('https://gitlab.com', 'never'), site('https://github.com', 'anywhere')],
    origin: 'https://gitlab.com',
    verdict: 'never',
  },
  {
    name: 'never alongside anywhere, origin on the anywhere site',
    websites: [site('https://gitlab.com', 'never'), site('https://github.com', 'anywhere')],
    origin: 'https://github.com',
    verdict: 'match',
  },
  {
    name: 'never alongside an exact rule that names the site',
    websites: [site('https://github.com', 'never'), site('https://gist.github.com', 'exact')],
    origin: 'https://api.github.com',
    verdict: 'not-for-site',
  },
  {
    name: 'never on another github.io site',
    websites: [site('https://a.github.io', 'never')],
    origin: 'https://b.github.io',
    verdict: 'not-for-site',
  },
  {
    name: 'an autofill value outside the type reads as never',
    websites: [{ url: 'https://github.com', autofill: 'always' as Autofill }],
    origin: 'https://github.com',
    verdict: 'never',
  },
];

export interface OriginCase {
  origin: string;
  fillable: FillableOrigin | null;
}

const https = (host: string, port: string, site: string | null): FillableOrigin => ({
  origin: `https://${host}${port === '' ? '' : `:${port}`}`,
  scheme: 'https',
  host,
  port,
  site,
});

export const ORIGIN_CASES: OriginCase[] = [
  { origin: 'https://github.com', fillable: https('github.com', '', 'github.com') },
  { origin: 'https://github.com/', fillable: https('github.com', '', 'github.com') },
  { origin: 'https://github.com:443', fillable: https('github.com', '', 'github.com') },
  { origin: 'https://GITHUB.com', fillable: https('github.com', '', 'github.com') },
  { origin: 'https://gist.github.com:8443', fillable: https('gist.github.com', '8443', 'github.com') },
  { origin: 'https://docs.a.github.io', fillable: https('docs.a.github.io', '', 'a.github.io') },
  { origin: 'https://www.bbc.co.uk', fillable: https('www.bbc.co.uk', '', 'bbc.co.uk') },
  { origin: 'https://www.xn--bcher-kva.de', fillable: https('www.xn--bcher-kva.de', '', 'xn--bcher-kva.de') },
  { origin: 'https://192.168.1.1', fillable: https('192.168.1.1', '', null) },
  { origin: 'https://a.corp.internal', fillable: https('a.corp.internal', '', null) },
  { origin: 'https://github.com.', fillable: https('github.com.', '', null) },
  {
    origin: 'http://localhost:3000',
    fillable: { origin: 'http://localhost:3000', scheme: 'loopback', host: 'localhost', port: '3000', site: null },
  },
  {
    origin: 'https://localhost',
    fillable: { origin: 'https://localhost', scheme: 'loopback', host: 'localhost', port: '', site: null },
  },
  {
    origin: 'http://127.0.0.1:80',
    fillable: { origin: 'http://127.0.0.1', scheme: 'loopback', host: '127.0.0.1', port: '', site: null },
  },
  {
    origin: 'http://[::1]:5173',
    fillable: { origin: 'http://[::1]:5173', scheme: 'loopback', host: '[::1]', port: '5173', site: null },
  },
  { origin: 'null', fillable: null },
  { origin: '', fillable: null },
  { origin: 'file:///etc/hosts', fillable: null },
  { origin: 'data:text/html,<form>', fillable: null },
  { origin: 'http://github.com', fillable: null },
  { origin: 'http://192.168.1.1', fillable: null },
  { origin: 'http://localhost.', fillable: null },
  { origin: 'http://[::ffff:127.0.0.1]', fillable: null },
  { origin: 'ws://localhost:3000', fillable: null },
  { origin: 'https://me:pw@github.com', fillable: null },
  { origin: 'https://github.com/login', fillable: null },
  { origin: 'https://github.com/?next=1', fillable: null },
  { origin: 'https://github.com#top', fillable: null },
];

export const DOMAIN_CASES: Array<{ host: string; domain: string | null }> = [
  { host: 'github.com', domain: 'github.com' },
  { host: 'gist.github.com', domain: 'github.com' },
  { host: 'a.github.io', domain: 'a.github.io' },
  { host: 'docs.a.github.io', domain: 'a.github.io' },
  { host: 'github.io', domain: null },
  { host: 'x.app-one.vercel.app', domain: 'app-one.vercel.app' },
  { host: 'www.bbc.co.uk', domain: 'bbc.co.uk' },
  { host: 'co.uk', domain: null },
  { host: 'www.xn--bcher-kva.de', domain: 'xn--bcher-kva.de' },
  { host: 'b.unknowntld', domain: null },
  { host: 'a.corp.internal', domain: null },
  { host: 'localhost', domain: null },
  { host: '127.0.0.1', domain: null },
  { host: '[::1]', domain: null },
  { host: '10.0.0.5', domain: null },
  { host: 'github.com.', domain: null },
  { host: '', domain: null },
];

export const SHOWN_HOST_CASES: Array<{ url: string; host: string | null }> = [
  { url: 'https://github.com/login', host: 'github.com' },
  { url: 'github.com', host: 'github.com' },
  { url: 'HTTPS://GitHub.COM:443/x', host: 'github.com' },
  { url: 'https://bücher.de/login', host: 'xn--bcher-kva.de' },
  { url: 'http://[::1]:3000', host: '[::1]' },
  { url: 'localhost:3000', host: 'localhost' },
  { url: '  https://github.com  ', host: 'github.com' },
  { url: 'null', host: null },
  { url: '', host: null },
  { url: 'android://com.github.android', host: null },
  { url: 'https://me@github.com', host: null },
  { url: 'javascript:alert(1)', host: null },
];

export const RULE_HTTPS_CASES: Array<{ url: string; https: boolean }> = [
  { url: 'https://github.com', https: true },
  { url: 'github.com', https: true },
  { url: 'https://192.168.1.1', https: true },
  { url: 'http://localhost:3000', https: true },
  { url: 'http://127.0.0.1', https: true },
  { url: 'http://[::1]:5173', https: true },
  { url: 'http://github.com', https: false },
  { url: 'http://192.168.1.1', https: false },
  { url: 'android://com.github.android', https: false },
  { url: '', https: false },
];
