import { describe, expect, it } from 'vite-plus/test';

import { compactTick, headWithUnit, withUnit } from '../ui/src/components/arc-x/chart/value-format';
import { numberStyle, numberText, shown, statReading } from '../ui/src/components/arc-x/gen-ui/scope';

/** The same cases as `UiNumbersTests.swift` on the phone and `polish_tests.rs` in the engine. */
describe('the numbers of a view', () => {
  it('read as a person writes them', () => {
    const cases: [number, string][] = [
      [100 / 3, '33.33'],
      [0.1 + 0.2, '0.3'],
      [0.0042, '0.0042'],
      [0.000123456, '0.000123'],
      [1.0842, '1.0842'],
      [1.08421, '1.08'],
      [1_234_567, '1,234,567'],
      [-1234.5, '-1,234.5'],
      [2026, '2026'],
      [1899, '1,899'],
      [2026.5, '2,026.5'],
      [0, '0'],
      [1e-9, '0.000000001'],
    ];
    expect(cases.map(([value]) => shown(value))).toEqual(cases.map(([, text]) => text));
  });

  it('have their unit where it belongs', () => {
    expect(statReading(1_284_000, '$')).toEqual({ text: '$1,284,000' });
    expect(statReading(1580.5, '$')).toEqual({ text: '$1,580.50' });
    expect(statReading(-3250, '€')).toEqual({ text: '-€3,250' });
    expect(statReading(2000, '$')).toEqual({ text: '$2,000' });
    expect(statReading(2000, undefined)).toEqual({ text: '2000' });
    expect(statReading(14, '°C')).toEqual({ text: '14', unit: '°C' });
    expect(statReading('$1,200', '$')).toEqual({ text: '$1,200' });
    expect(statReading('25%', '%')).toEqual({ text: '25%' });
    expect(statReading('—', '$')).toEqual({ text: '—' });
    expect([withUnit('10', '%'), withUnit('14', '°C'), withUnit('3', 'nights'), withUnit('5', '')]).toEqual([
      '10%',
      '14°C',
      '3 nights',
      '5',
    ]);
  });

  it('name their unit once in a column head', () => {
    const heads: [string, string][] = [
      ['Done %', '%'],
      ['Weight (g)', 'g'],
      ['Weight', 'g'],
      ['Price', '$/mo'],
      ['City', ''],
    ];
    expect(heads.map(([label, unit]) => headWithUnit(label, unit))).toEqual([
      'Done %',
      'Weight (g)',
      'Weight (g)',
      'Price ($/mo)',
      'City',
    ]);
  });

  it('read one way in one column', () => {
    expect(numberText(1998, numberStyle([1998, 2024], undefined))).toBe('1998');
    expect(numberText(1998, numberStyle([1998, 2600], undefined))).toBe('1,998');
    expect(numberText(1720, numberStyle([1580.5, 1720, null, 'x'], '$'))).toBe('1,720.00');
    expect([compactTick(3_000_000), compactTick(250_500)]).toEqual(['3M', '250.5K']);
  });
});
