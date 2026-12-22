import type { UiNode, UiValue } from '@mlx-node/genui/types';
import type { ReactElement } from 'react';

import { CHAT } from '../../../lib/chat-strings';
import { Input } from '../../arc/input/input';
import { NumberField } from '../../arc/number-field/number-field';
import SegmentedControl from '../../arc/segmented-control/segmented-control';
import { Select } from '../../arc/select/select';
import { Slider } from '../../arc/slider/slider';
import { Switch } from '../../arc/switch/switch';
import { withUnit } from '../chart/value-format';
import styles from './gen-ui.module.css';
import { fixRange, gridStart, rangeOf } from './range';
import { numberStyle, numberText, optionsOf, stringProp, useUiScope, withUnitOnce, type UiOption } from './scope';

/** The longest text an `Input` holds, as the engine cuts it. */
const INPUT_MAX = 500;

/** The host rounds a range value at 1e-9: every digit it keeps shows. */
const NUMBER_DIGITS = { maximumFractionDigits: 9 };
const YEAR_DIGITS = { maximumFractionDigits: 0, useGrouping: false };

export interface Binding {
  name: string | undefined;
  value: UiValue | undefined;
  /** The view settled and the control names a state: it moves. */
  live: boolean;
  set(value: UiValue): void;
  label: string;
}

export function useBinding(node: UiNode): Binding {
  const scope = useUiScope();
  const name = stringProp(node, 'bind');
  const { ref, act } = scope;
  const live = name !== undefined && ref !== null && act !== undefined;
  return {
    name,
    value: name === undefined ? undefined : scope.values[name],
    live,
    set(value) {
      if (name === undefined || ref === null || act === undefined) return;
      act.input(ref, name, value);
    },
    label: stringProp(node, 'label') ?? name ?? CHAT.genui.value,
  };
}

/** The option the value names (strict equality); with no value, the first, as the engine declares it. */
function pickedIndex(options: readonly UiOption[], value: UiValue | undefined): number {
  if (value === undefined) return options.length > 0 ? 0 : -1;
  return options.findIndex((option) => option.value === value);
}

export function UiSlider({ node }: { node: UiNode }): ReactElement {
  const bound = useBinding(node);
  const range = rangeOf(node, true);
  const min = range.min ?? 0;
  const max = range.max ?? min;
  const unit = stringProp(node, 'unit');
  const style = numberStyle([min, max, range.step], unit);
  const years = numberStyle([min, max], unit).years;
  return (
    <Slider
      label={bound.label}
      value={typeof bound.value === 'number' ? bound.value : min}
      min={min}
      max={max}
      step={range.step}
      stepBase={gridStart(range)}
      disabled={!bound.live}
      format={(value) => withUnitOnce(numberText(value, { ...style, years }), unit)}
      onValueChange={(value: number) => bound.set(fixRange(value, range))}
    />
  );
}

export function UiToggle({ node }: { node: UiNode }): ReactElement {
  const bound = useBinding(node);
  return (
    <Switch
      label={bound.label}
      checked={bound.value === true}
      disabled={!bound.live}
      onCheckedChange={(on) => bound.set(on)}
    />
  );
}

export function UiSelect({ node }: { node: UiNode }): ReactElement {
  const bound = useBinding(node);
  const options = optionsOf(node);
  const index = pickedIndex(options, bound.value);
  return (
    <Select
      label={bound.label}
      value={index < 0 ? '' : String(index)}
      options={options.map((option, at) => ({ value: String(at), label: option.label }))}
      disabled={!bound.live}
      onValueChange={(key) => {
        const option = options[Number(key)];
        if (option !== undefined) bound.set(option.value);
      }}
    />
  );
}

export function UiSegmented({ node }: { node: UiNode }): ReactElement {
  const bound = useBinding(node);
  const options = optionsOf(node);
  const index = pickedIndex(options, bound.value);
  const label = stringProp(node, 'label');
  return (
    <fieldset className={styles.field} disabled={!bound.live}>
      {label !== undefined ? (
        <span className={styles.fieldLabel} aria-hidden="true">
          {label}
        </span>
      ) : null}
      <SegmentedControl
        label={bound.label}
        options={options.map((option, at) => ({ value: String(at), label: option.label }))}
        value={index < 0 ? '' : String(index)}
        onValueChange={(key) => {
          const option = options[Number(key)];
          if (option !== undefined) bound.set(option.value);
        }}
      />
    </fieldset>
  );
}

export function UiInput({ node }: { node: UiNode }): ReactElement {
  const bound = useBinding(node);
  return (
    <Input
      label={bound.label}
      placeholder={stringProp(node, 'placeholder')}
      value={typeof bound.value === 'string' ? bound.value : ''}
      maxLength={INPUT_MAX}
      disabled={!bound.live}
      onChange={(event) => bound.set(event.currentTarget.value)}
    />
  );
}

export function UiNumberField({ node }: { node: UiNode }): ReactElement {
  const bound = useBinding(node);
  const range = rangeOf(node, false);
  const unit = stringProp(node, 'unit') ?? '';
  const years = range.min !== undefined && range.max !== undefined && numberStyle([range.min, range.max], unit).years;
  const [prefix = '', suffix = ''] = withUnit('0', unit).split('0');
  return (
    <NumberField
      label={bound.label}
      value={typeof bound.value === 'number' ? bound.value : (range.min ?? 0)}
      min={range.min ?? Number.NEGATIVE_INFINITY}
      max={range.max ?? Number.MAX_SAFE_INTEGER}
      step={range.step}
      stepBase={gridStart(range)}
      formatOptions={years ? YEAR_DIGITS : NUMBER_DIGITS}
      prefix={prefix}
      suffix={suffix}
      disabled={!bound.live}
      onValueChange={(value) => bound.set(fixRange(value, range))}
    />
  );
}
