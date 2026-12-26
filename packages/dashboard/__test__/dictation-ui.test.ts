/** @vitest-environment happy-dom */
import { createElement } from 'react';
import { afterEach, expect, it, vi } from 'vite-plus/test';

import { CHAT } from '../ui/src/lib/chat-strings.js';
import { recordClip } from '../ui/src/pages/chat/dictation-audio.js';
import { DictationButton } from '../ui/src/pages/chat/dictation.js';
import { mount, rerender, unmountAll } from './helpers/mount.js';
import { accessibleName, press, stubApi, waitFor, type StubbedApi } from './render.js';

let api: StubbedApi | undefined;
afterEach(() => {
  unmountAll();
  api?.();
  api = undefined;
  vi.restoreAllMocks();
});

const copy = CHAT.voice;
const button = (label: string) =>
  Array.from(document.querySelectorAll('button')).findLast((b) => accessibleName(b) === label)!;

async function review() {
  const onChange = vi.fn();
  const area = document.createElement('textarea');
  area.value = 'See you on Monday.';
  area.setSelectionRange(11, 17);
  const props = { area: { current: area }, model: 'writer', value: area.value, read: () => area.value, onChange };
  const calls: unknown[] = [];
  api = stubApi(
    { '/dictation/models': { models: [] }, 'POST /dictation': { text: 'Friday', warnings: [] } },
    {
      onCall: (call) => {
        if (call.method === 'POST') calls.push(call.body);
      },
    },
  );
  mount(createElement(DictationButton, props));
  await press(button(copy.label));
  await waitFor(() => !!button(copy.clean));
  await press(button(copy.clean));
  await waitFor(() => !!button(copy.replace));
  expect(calls).toMatchObject([{ task: 'transcribe', text: 'Monday', model: 'writer' }]);
  expect(onChange).not.toHaveBeenCalled();
  return props;
}

it('reviews a selection and only edits the selected range on confirmation', async () => {
  const props = await review();
  await press(button(copy.replace));
  expect(props.onChange).toHaveBeenCalledWith('See you on Friday.');
});

it('does not overwrite a changed draft', async () => {
  const props = await review();
  props.area.current.value = 'Different text';
  rerender(createElement(DictationButton, { ...props, value: props.area.current.value }));
  expect(button(copy.replace).disabled).toBe(true);
  expect(document.body.textContent).toContain(copy.changed);
  await press(button(copy.replace));
  expect(props.onChange).not.toHaveBeenCalled();
});

it('releases the microphone if a pending permission request resolves after cancellation', async () => {
  const controller = new AbortController();
  const stop = vi.fn();
  const start = vi.fn();
  const original = Object.getOwnPropertyDescriptor(navigator, 'mediaDevices');
  Object.defineProperty(navigator, 'mediaDevices', {
    configurable: true,
    value: {
      getUserMedia: async () => ({ getTracks: () => [{ stop }] }),
    },
  });
  try {
    const result = recordClip(controller.signal, start);
    controller.abort();
    await expect(result).rejects.toMatchObject({ name: 'AbortError' });
    expect(stop).toHaveBeenCalledOnce();
    expect(start).not.toHaveBeenCalled();
  } finally {
    if (original) Object.defineProperty(navigator, 'mediaDevices', original);
    else Reflect.deleteProperty(navigator, 'mediaDevices');
  }
});
