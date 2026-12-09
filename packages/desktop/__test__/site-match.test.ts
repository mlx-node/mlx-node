/**
 * The site matcher (`src/onepassword/site-match.ts`) on the case table in `site-match-cases.ts`, and the pin that keeps
 * the Control Panel's hint copy (`@mlx-node/dashboard`'s `hintSiteVerdict` and `hintFillableOrigin`) giving the same
 * answers: the same table runs on both, and the two source files must be byte-equal.
 */

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { hintFillableOrigin, hintSiteVerdict, type OnePasswordHelperWebsite } from '@mlx-node/dashboard';
import { describe, expect, expectTypeOf, it } from 'vite-plus/test';

import type { HelperWebsite } from '../src/onepassword/protocol.js';
import {
  fillableOrigin,
  registrableDomain,
  ruleHttps,
  shownHost,
  siteVerdict,
  type SiteRule,
} from '../src/onepassword/site-match.js';
import { DOMAIN_CASES, ORIGIN_CASES, RULE_HTTPS_CASES, SHOWN_HOST_CASES, VERDICT_CASES } from './site-match-cases.js';

const read = (relative: string): string => readFileSync(fileURLToPath(new URL(relative, import.meta.url)), 'utf8');

describe('site matcher', () => {
  it('holds at least 30 verdict rows, each named once', () => {
    expect(VERDICT_CASES.length).toBeGreaterThanOrEqual(30);
    expect(new Set(VERDICT_CASES.map((row) => row.name)).size).toBe(VERDICT_CASES.length);
  });

  it.each(VERDICT_CASES)('siteVerdict: $name', ({ websites, origin, verdict }) => {
    expect(siteVerdict(websites, origin)).toBe(verdict);
  });

  it.each(ORIGIN_CASES)('fillableOrigin($origin)', ({ origin, fillable }) => {
    expect(fillableOrigin(origin)).toEqual(fillable);
  });

  it.each(DOMAIN_CASES)('registrableDomain($host)', ({ host, domain }) => {
    expect(registrableDomain(host)).toBe(domain);
  });

  it.each(SHOWN_HOST_CASES)('shownHost($url)', ({ url, host }) => {
    expect(shownHost(url)).toBe(host);
  });

  it.each(RULE_HTTPS_CASES)('ruleHttps($url)', ({ url, https }) => {
    expect(ruleHttps({ url, autofill: 'anywhere' })).toBe(https);
    expect(ruleHttps({ url, autofill: 'never' })).toBe(https);
  });

  it('a fillable origin is one siteVerdict can match, and an unfillable one never matches', () => {
    for (const { origin, fillable } of ORIGIN_CASES) {
      const verdict = siteVerdict([{ url: origin, autofill: 'exact' }], origin);
      expect(verdict === 'match').toBe(fillable !== null);
    }
  });

  it('reads the websites the helper and the Control Panel hold', () => {
    expectTypeOf<HelperWebsite>().toEqualTypeOf<SiteRule>();
    expectTypeOf<OnePasswordHelperWebsite>().toEqualTypeOf<SiteRule>();
  });
});

describe('site matcher hint copy in the Control Panel', () => {
  it('is the same source file', () => {
    expect(read('../../dashboard/src/onepassword/site-match.ts')).toBe(read('../src/onepassword/site-match.ts'));
  });

  it('has the same signatures', () => {
    expectTypeOf(hintSiteVerdict).toEqualTypeOf(siteVerdict);
    expectTypeOf(hintFillableOrigin).toEqualTypeOf(fillableOrigin);
  });

  it.each(VERDICT_CASES)('hintSiteVerdict: $name', ({ websites, origin, verdict }) => {
    expect(hintSiteVerdict(websites, origin)).toBe(verdict);
  });

  it.each(ORIGIN_CASES)('hintFillableOrigin($origin)', ({ origin, fillable }) => {
    expect(hintFillableOrigin(origin)).toEqual(fillable);
  });
});
