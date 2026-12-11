/**
 * @vitest-environment happy-dom
 */

import { act, createElement, type ReactElement, useRef } from 'react';
import { afterEach, describe, expect, it } from 'vite-plus/test';

import { shouldFocusComposerOnTab, useTabToComposer } from '../ui/src/pages/chat/tab-focus.js';
import { mount, rerender, unmountAll } from './helpers/mount.js';

afterEach(() => {
  unmountAll();
  document.body.innerHTML = '';
});

function tabEvent(init: KeyboardEventInit = {}): KeyboardEvent {
  return new KeyboardEvent('keydown', { key: 'Tab', bubbles: true, cancelable: true, ...init });
}

function makeComposer(): HTMLTextAreaElement {
  const composer = document.createElement('textarea');
  document.body.appendChild(composer);
  return composer;
}

function resetFocus(): void {
  if (document.activeElement instanceof HTMLElement) {
    document.activeElement.blur();
  }
}

describe('shouldFocusComposerOnTab', () => {
  it('allows plain Tab from body, documentElement, main[tabindex=-1], message article/p, and tabindex=-1 containers', () => {
    const composer = makeComposer();
    const main = document.createElement('main');
    main.id = 'content';
    main.tabIndex = -1;
    const article = document.createElement('article');
    const paragraph = document.createElement('p');
    paragraph.textContent = 'Assistant message';
    article.appendChild(paragraph);
    const viewport = document.createElement('div');
    viewport.tabIndex = -1;
    main.append(article, viewport);
    document.body.appendChild(main);

    for (const target of [document.body, document.documentElement, main, article, paragraph, viewport]) {
      resetFocus();
      if (target instanceof HTMLElement) {
        target.focus();
      }
      const event = tabEvent();
      Object.defineProperty(event, 'target', { value: target });
      expect(shouldFocusComposerOnTab(event, composer, document)).toBe(true);
    }
  });

  it('does not intercept when focus is already on the composer', () => {
    const composer = makeComposer();
    composer.focus();
    const event = tabEvent();
    Object.defineProperty(event, 'target', { value: composer });
    expect(shouldFocusComposerOnTab(event, composer, document)).toBe(false);
  });

  it('preserves forward Tab traversal across composer, form tools, ComposerTray chips, SkipLink, and Peek', () => {
    const skipLink = document.createElement('a');
    skipLink.href = '#content';
    skipLink.textContent = 'Skip to content';

    const main = document.createElement('main');
    main.id = 'content';
    main.tabIndex = -1;
    const message = document.createElement('p');
    message.textContent = 'Hello';

    const trayRoot = document.createElement('div');
    const form = document.createElement('form');
    const composer = document.createElement('textarea');
    const attachButton = document.createElement('button');
    attachButton.type = 'button';
    attachButton.textContent = 'Attach';
    const modelButton = document.createElement('button');
    modelButton.type = 'button';
    modelButton.textContent = 'Model';
    const sendButton = document.createElement('button');
    sendButton.type = 'submit';
    sendButton.textContent = 'Send';
    form.append(composer, attachButton, modelButton, sendButton);

    const trayPocket = document.createElement('div');
    trayPocket.setAttribute('role', 'group');
    const folderChip = document.createElement('button');
    folderChip.type = 'button';
    folderChip.textContent = 'Folder';
    const branchChip = document.createElement('button');
    branchChip.type = 'button';
    branchChip.textContent = 'Branch';
    trayPocket.append(folderChip, branchChip);
    trayRoot.append(form, trayPocket);

    const webPane = document.createElement('div');
    webPane.setAttribute('data-web-pane', '');
    const peekButton = document.createElement('button');
    peekButton.type = 'button';
    peekButton.textContent = 'Close Peek';
    webPane.appendChild(peekButton);

    main.append(message, trayRoot);
    document.body.append(skipLink, main, webPane);

    for (const control of [
      skipLink,
      composer,
      attachButton,
      modelButton,
      sendButton,
      folderChip,
      branchChip,
      peekButton,
    ]) {
      control.focus();
      const event = tabEvent();
      Object.defineProperty(event, 'target', { value: control });
      expect(shouldFocusComposerOnTab(event, composer, document)).toBe(false);
    }

    for (const nonInteractive of [document.body, main, message]) {
      resetFocus();
      nonInteractive.focus();
      const event = tabEvent();
      Object.defineProperty(event, 'target', { value: nonInteractive });
      expect(shouldFocusComposerOnTab(event, composer, document)).toBe(true);
    }
  });

  it('does not intercept modified Tab or non-Tab keys', () => {
    const composer = makeComposer();
    document.body.focus();
    expect(shouldFocusComposerOnTab(tabEvent({ shiftKey: true }), composer, document)).toBe(false);
    expect(shouldFocusComposerOnTab(tabEvent({ metaKey: true }), composer, document)).toBe(false);
    expect(shouldFocusComposerOnTab(tabEvent({ ctrlKey: true }), composer, document)).toBe(false);
    expect(shouldFocusComposerOnTab(tabEvent({ altKey: true }), composer, document)).toBe(false);
    expect(shouldFocusComposerOnTab(tabEvent({ key: 'Enter' }), composer, document)).toBe(false);
  });

  it('does not intercept defaultPrevented or composing events', () => {
    const composer = makeComposer();
    const prevented = tabEvent();
    prevented.preventDefault();
    expect(shouldFocusComposerOnTab(prevented, composer, document)).toBe(false);

    const composing = tabEvent({ isComposing: true });
    expect(shouldFocusComposerOnTab(composing, composer, document)).toBe(false);

    const ime229 = tabEvent({ keyCode: 229 });
    expect(shouldFocusComposerOnTab(ime229, composer, document)).toBe(false);
  });

  it('does not intercept on interactive controls, inputs, contenteditable, custom tabindex>=0 widgets, or their children', () => {
    const composer = makeComposer();
    const button = document.createElement('button');
    button.type = 'button';
    const buttonLabel = document.createElement('span');
    buttonLabel.textContent = 'Copy';
    button.appendChild(buttonLabel);

    const link = document.createElement('a');
    link.href = '/settings';
    const linkLabel = document.createElement('span');
    linkLabel.textContent = 'Settings';
    link.appendChild(linkLabel);

    const skipLink = document.createElement('a');
    skipLink.href = '#content';
    skipLink.textContent = 'Skip to content';

    const inputs = ['text', 'search', 'checkbox', 'radio', 'button', 'submit', 'reset'].map((type) => {
      const input = document.createElement('input');
      input.type = type;
      return input;
    });
    const defaultInput = document.createElement('input');

    const otherTextarea = document.createElement('textarea');
    const select = document.createElement('select');

    const editableTrue = document.createElement('div');
    editableTrue.setAttribute('contenteditable', 'true');
    editableTrue.tabIndex = 0;
    const editableChild = document.createElement('span');
    editableTrue.appendChild(editableChild);
    const editableEmpty = document.createElement('div');
    editableEmpty.setAttribute('contenteditable', '');
    editableEmpty.tabIndex = 0;
    const editablePlain = document.createElement('div');
    editablePlain.setAttribute('contenteditable', 'plaintext-only');
    editablePlain.tabIndex = 0;

    const customTabbable = document.createElement('div');
    customTabbable.setAttribute('role', 'slider');
    customTabbable.tabIndex = 0;
    const customTabbableChild = document.createElement('span');
    customTabbableChild.textContent = 'Thumb';
    customTabbable.appendChild(customTabbableChild);

    document.body.append(
      button,
      link,
      skipLink,
      defaultInput,
      ...inputs,
      otherTextarea,
      select,
      editableTrue,
      editableEmpty,
      editablePlain,
      customTabbable,
    );

    const targets: HTMLElement[] = [
      button,
      buttonLabel,
      link,
      linkLabel,
      skipLink,
      defaultInput,
      ...inputs,
      otherTextarea,
      select,
      editableTrue,
      editableChild,
      editableEmpty,
      editablePlain,
      customTabbable,
      customTabbableChild,
    ];

    for (const el of targets) {
      resetFocus();
      el.focus();
      const event = tabEvent();
      Object.defineProperty(event, 'target', { value: el });
      expect(shouldFocusComposerOnTab(event, composer, document)).toBe(false);
    }
  });

  it('does not intercept when focus is inside an interaction card or web pane, even on a non-interactive child', () => {
    const composer = makeComposer();
    for (const attr of ['data-interaction-card', 'data-web-pane']) {
      const container = document.createElement('div');
      container.setAttribute(attr, '');
      const btn = document.createElement('button');
      const nonInteractive = document.createElement('p');
      nonInteractive.textContent = 'Card body';
      const focusableContainer = document.createElement('div');
      focusableContainer.tabIndex = -1;
      container.append(btn, nonInteractive, focusableContainer);
      document.body.appendChild(container);

      for (const el of [btn, nonInteractive, focusableContainer]) {
        resetFocus();
        el.focus();
        const event = tabEvent();
        Object.defineProperty(event, 'target', { value: el });
        expect(shouldFocusComposerOnTab(event, composer, document)).toBe(false);
      }
      container.remove();
    }
  });

  it('does not intercept when an open overlay exists', () => {
    const composer = makeComposer();
    const cases: Array<() => HTMLElement> = [
      () => {
        const el = document.createElement('div');
        el.setAttribute('role', 'dialog');
        return el;
      },
      () => {
        const el = document.createElement('div');
        el.setAttribute('role', 'alertdialog');
        return el;
      },
      () => {
        const el = document.createElement('div');
        el.setAttribute('role', 'menu');
        return el;
      },
      () => {
        const el = document.createElement('div');
        el.setAttribute('role', 'listbox');
        return el;
      },
      () => {
        const el = document.createElement('div');
        el.setAttribute('data-radix-popper-content-wrapper', '');
        return el;
      },
    ];

    for (const makeOverlay of cases) {
      const overlay = makeOverlay();
      document.body.appendChild(overlay);
      document.body.focus();
      expect(shouldFocusComposerOnTab(tabEvent(), composer, document)).toBe(false);
      overlay.remove();
    }
  });

  it('still allows Tab from body or main when a dialog is inside a hidden [data-web-pane][data-away]', () => {
    const composer = makeComposer();
    const main = document.createElement('main');
    main.id = 'content';
    main.tabIndex = -1;
    const webPane = document.createElement('div');
    webPane.setAttribute('data-web-pane', '');
    webPane.setAttribute('data-away', '');
    const dialog = document.createElement('div');
    dialog.setAttribute('role', 'dialog');
    webPane.appendChild(dialog);
    document.body.append(main, webPane);

    for (const surface of [document.body, main]) {
      surface.focus();
      const event = tabEvent();
      Object.defineProperty(event, 'target', { value: surface });
      expect(shouldFocusComposerOnTab(event, composer, document)).toBe(true);
    }
  });

  it('does not intercept when composer is null, disabled, disconnected, hidden, or inert', () => {
    expect(shouldFocusComposerOnTab(tabEvent(), null, document)).toBe(false);

    const disconnected = document.createElement('textarea');
    expect(shouldFocusComposerOnTab(tabEvent(), disconnected, document)).toBe(false);

    const disabled = makeComposer();
    disabled.disabled = true;
    expect(shouldFocusComposerOnTab(tabEvent(), disabled, document)).toBe(false);

    const hiddenWrap = document.createElement('div');
    hiddenWrap.hidden = true;
    const hiddenComposer = document.createElement('textarea');
    hiddenWrap.appendChild(hiddenComposer);
    document.body.appendChild(hiddenWrap);
    expect(shouldFocusComposerOnTab(tabEvent(), hiddenComposer, document)).toBe(false);

    const inertWrap = document.createElement('div');
    inertWrap.setAttribute('inert', '');
    const inertComposer = document.createElement('textarea');
    inertWrap.appendChild(inertComposer);
    document.body.appendChild(inertWrap);
    expect(shouldFocusComposerOnTab(tabEvent(), inertComposer, document)).toBe(false);
  });
});

function Harness(props: { enabled: boolean }): ReactElement {
  const ref = useRef<HTMLTextAreaElement | null>(null);
  useTabToComposer(ref, props.enabled);
  return createElement(
    'div',
    null,
    createElement('a', { href: '#content', id: 'skip' }, 'Skip to content'),
    createElement(
      'main',
      { id: 'content', tabIndex: -1 },
      createElement('button', { type: 'button', id: 'other' }, 'Other'),
      createElement(
        'form',
        null,
        createElement('textarea', { ref, id: 'composer' }),
        createElement('button', { type: 'button', id: 'attach' }, 'Attach'),
        createElement('button', { type: 'submit', id: 'send' }, 'Send'),
      ),
      createElement(
        'div',
        { role: 'group' },
        createElement('button', { type: 'button', id: 'folder-chip' }, 'Folder'),
        createElement('button', { type: 'button', id: 'branch-chip' }, 'Branch'),
      ),
    ),
    createElement('div', { 'data-web-pane': '' }, createElement('button', { type: 'button', id: 'peek' }, 'Peek')),
  );
}

describe('useTabToComposer', () => {
  it('focuses composer and calls preventDefault on plain Tab when enabled and focus is on body or main', () => {
    const container = mount(createElement(Harness, { enabled: true }));
    const main = container.querySelector<HTMLElement>('#content')!;
    const composer = container.querySelector<HTMLTextAreaElement>('#composer')!;

    for (const surface of [document.body, main]) {
      resetFocus();
      surface.focus();
      expect(document.activeElement).toBe(surface);

      const event = tabEvent();
      act(() => {
        surface.dispatchEvent(event);
      });
      expect(event.defaultPrevented).toBe(true);
      expect(document.activeElement).toBe(composer);
    }
  });

  it('does not intercept plain Tab on interactive controls across SkipLink, buttons, form tools, ComposerTray chips, and Peek', () => {
    const container = mount(createElement(Harness, { enabled: true }));
    const controls = [
      container.querySelector<HTMLElement>('#skip')!,
      container.querySelector<HTMLElement>('#other')!,
      container.querySelector<HTMLElement>('#composer')!,
      container.querySelector<HTMLElement>('#attach')!,
      container.querySelector<HTMLElement>('#send')!,
      container.querySelector<HTMLElement>('#folder-chip')!,
      container.querySelector<HTMLElement>('#branch-chip')!,
      container.querySelector<HTMLElement>('#peek')!,
    ];

    for (const control of controls) {
      control.focus();
      expect(document.activeElement).toBe(control);

      const event = tabEvent();
      act(() => {
        control.dispatchEvent(event);
      });
      expect(event.defaultPrevented).toBe(false);
      expect(document.activeElement).toBe(control);
    }
  });

  it('does not intercept when disabled (exiting page)', () => {
    const container = mount(createElement(Harness, { enabled: false }));
    const main = container.querySelector<HTMLElement>('#content')!;
    main.focus();

    const event = tabEvent();
    act(() => {
      main.dispatchEvent(event);
    });
    expect(event.defaultPrevented).toBe(false);
    expect(document.activeElement).toBe(main);

    rerender(createElement(Harness, { enabled: true }));
    const enabledEvent = tabEvent();
    act(() => {
      main.dispatchEvent(enabledEvent);
    });
    expect(enabledEvent.defaultPrevented).toBe(true);
    expect(document.activeElement).toBe(container.querySelector('#composer'));
  });
});
