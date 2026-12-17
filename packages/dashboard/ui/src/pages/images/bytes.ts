import { decimalBytesParts } from '../../components/download-progress';

/** `25.3 GB`, in powers of 1000 as the catalog counts. With `of`, the unit is left out when it is the same: `15.7`. */
export function bytesText(bytes: number, of?: number): string {
  const { value, unit } = decimalBytesParts(bytes);
  if (of !== undefined && decimalBytesParts(of).unit === unit) return value;
  return `${value} ${unit}`;
}
