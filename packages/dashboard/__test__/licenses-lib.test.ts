/** The license list logic of Settings, Licenses (`ui/src/lib/licenses.ts`). */

import { describe, expect, it } from 'vite-plus/test';

import { filterGroups, type LicenseData, licenseCounts, queryWords, readLicenseData } from '../ui/src/lib/licenses.js';

function data(): LicenseData {
  return {
    schema: 1,
    app: { name: 'Portato', version: '1.0.0' },
    groups: [
      { id: 'portato', entries: [{ name: 'Portato', version: '1.0.0', license: 'MIT', texts: [0] }] },
      {
        id: 'interface',
        entries: [
          { name: 'react', version: '19.3.1', license: 'MIT', homepage: 'https://react.dev', texts: [0] },
          { name: 'lucide-react', version: '1.70.0', license: 'ISC', texts: [1] },
          { name: 'pdfjs-dist', version: '6.5.438', license: 'Apache-2.0', texts: [2] },
        ],
      },
      { id: 'adapted', entries: [{ name: 'Arc Pro activity terrain', license: 'Arc Pro license', texts: [] }] },
    ],
    texts: ['MIT text', 'ISC text', 'Apache text'],
  };
}

describe('readLicenseData', () => {
  it('reads a well-formed file', () => {
    expect(readLicenseData(JSON.parse(JSON.stringify(data())))).toEqual(data());
  });

  it('rejects a wrong schema, an unknown group, an out-of-range text and a link that is not https', () => {
    const wrong = (change: (value: LicenseData) => void): unknown => {
      const value = data();
      change(value);
      return JSON.parse(JSON.stringify(value));
    };
    expect(readLicenseData(wrong((value) => Object.assign(value, { schema: 2 })))).toBeNull();
    expect(readLicenseData(wrong((value) => Object.assign(value.groups[0]!, { id: 'other' })))).toBeNull();
    expect(readLicenseData(wrong((value) => (value.groups[1]!.entries[0]!.texts = [3])))).toBeNull();
    expect(readLicenseData(wrong((value) => (value.groups[1]!.entries[0]!.texts = [-1])))).toBeNull();
    expect(readLicenseData(wrong((value) => (value.groups[1]!.entries[0]!.homepage = 'http://react.dev')))).toBeNull();
    expect(readLicenseData(wrong((value) => (value.groups[1]!.entries[0]!.source = 'javascript:alert(1)')))).toBeNull();
    expect(readLicenseData('<!doctype html>')).toBeNull();
    expect(readLicenseData(null)).toBeNull();
  });
});

describe('filterGroups', () => {
  it('keeps entries holding every word, in name, version or license, and drops empty groups', () => {
    const names = (words: string[], license = 'all'): string[][] =>
      filterGroups(data(), words, license).map((group) => group.entries.map((entry) => entry.name));
    expect(names([])).toEqual([['Portato'], ['react', 'lucide-react', 'pdfjs-dist'], ['Arc Pro activity terrain']]);
    expect(names(queryWords('  REACT  '))).toEqual([['react', 'lucide-react']]);
    expect(names(queryWords('react isc'))).toEqual([['lucide-react']]);
    expect(names(queryWords('6.5'))).toEqual([['pdfjs-dist']]);
    expect(names([], 'MIT')).toEqual([['Portato'], ['react']]);
    expect(names(queryWords('lucide'), 'MIT')).toEqual([]);
    expect(names(queryWords('raect'))).toEqual([]);
  });
});

describe('licenseCounts', () => {
  it('counts each license, most used first, then by name', () => {
    expect(licenseCounts(data())).toEqual([
      { license: 'MIT', count: 2 },
      { license: 'Apache-2.0', count: 1 },
      { license: 'Arc Pro license', count: 1 },
      { license: 'ISC', count: 1 },
    ]);
  });
});
