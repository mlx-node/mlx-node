// PostCSS plugin: scopes Portato's stylesheets (packages/dashboard/ui/src and src/portato/portato.css) to the
// `.portato` element, so the site draws the app's real components with the app's look and neither side's rules reach
// the other.
//
// - `:root`, `html`, `body`, `#root` become the wrapper. `:root[attr]` keeps its test on <html> (the site and the app
//   both put data-theme there): `:root[data-theme="dark"] .portato`.
// - Every other selector gets `.portato ` in front, so specificity rises by 0,1,0 for all of them alike and the app's
//   own order of rules holds.
// - The app's boot rules (`:root:not([data-theme])`) are dropped. In their place each `[data-theme="dark"]` rule is
//   copied under `@media (prefers-color-scheme: dark)` with `:not([data-theme])`: with JavaScript off the site's theme
//   script never sets data-theme, and the picture then follows the OS like the rest of the site.
// - `100vh` in a value becomes `var(--portato-vh, 100vh)`: a window mock sets its own height there.
// - Keyframes, @font-face and @property stay global (names, not selectors).
import type { AtRule, Container, Declaration, Plugin, Rule } from 'postcss';

const SCOPE = '.portato';
const VH = '100vh';
const VH_SWAP = 'var(--portato-vh, 100vh)';

/** Splits on top-level commas (not inside (), [] or quotes). */
function splitList(selector: string): string[] {
  const out: string[] = [];
  let depth = 0;
  let quote: string | null = null;
  let start = 0;
  for (let i = 0; i < selector.length; i += 1) {
    const ch = selector[i];
    if (quote !== null) {
      if (ch === '\\') i += 1;
      else if (ch === quote) quote = null;
      continue;
    }
    if (ch === '"' || ch === "'") quote = ch;
    else if (ch === '(' || ch === '[') depth += 1;
    else if (ch === ')' || ch === ']') depth -= 1;
    else if (ch === ',' && depth === 0) {
      out.push(selector.slice(start, i).trim());
      start = i + 1;
    }
  }
  out.push(selector.slice(start).trim());
  return out.filter((part) => part !== '');
}

/** The first compound selector and the rest (which starts at its combinator, or is empty). */
function firstCompound(selector: string): [string, string] {
  let depth = 0;
  let quote: string | null = null;
  for (let i = 0; i < selector.length; i += 1) {
    const ch = selector[i];
    if (quote !== null) {
      if (ch === '\\') i += 1;
      else if (ch === quote) quote = null;
      continue;
    }
    if (ch === '"' || ch === "'") quote = ch;
    else if (ch === '(' || ch === '[') depth += 1;
    else if (ch === ')' || ch === ']') depth -= 1;
    else if (depth === 0 && (ch === ' ' || ch === '>' || ch === '+' || ch === '~' || ch === '\n' || ch === '\t')) {
      return [selector.slice(0, i), selector.slice(i)];
    }
  }
  return [selector, ''];
}

function isWrapperName(compound: string): boolean {
  return compound === 'html' || compound === 'body' || compound === '#root';
}

/** One selector of a list, scoped; null drops it. `scope` is `.portato`, or `:global(.portato)` in a CSS module. */
function scopeOne(selector: string, scope: string): string | null {
  const [head, rest] = firstCompound(selector);
  // A CSS module's `:global(:root[data-theme="dark"]) .x`.
  if (head.startsWith(':global(:root') && head.endsWith(')')) {
    const tests = head.slice(':global(:root'.length, -1);
    if (tests.includes(':not([data-theme])')) return null;
    return `:global(:root${tests}) ${scope}${rest}`;
  }
  if (head.startsWith(':root')) {
    const tests = head.slice(':root'.length);
    if (tests.includes(':not([data-theme])')) return null;
    let tail = rest;
    const [next, after] = firstCompound(rest.trimStart());
    // `:root[x] body`: the body is the wrapper too.
    if (rest.startsWith(' ') && isWrapperName(next)) tail = after;
    return tests === '' ? `${scope}${tail}` : `:root${tests} ${scope}${tail}`;
  }
  if (isWrapperName(head)) return `${scope}${rest}`;
  return `${scope} ${selector}`;
}

function scopeList(selector: string, scope: string): string | null {
  const parts: string[] = [];
  for (const part of splitList(selector)) {
    const scoped = scopeOne(part, scope);
    if (scoped !== null && !parts.includes(scoped)) parts.push(scoped);
  }
  return parts.length === 0 ? null : parts.join(', ');
}

const DARK_TESTS = ['[data-theme="dark"]', "[data-theme='dark']", '[data-theme=dark]'];

function darkTest(selector: string): string | undefined {
  return DARK_TESTS.find((test) => selector.includes(test));
}

function insideKeyframes(rule: Rule): boolean {
  let parent: Container | undefined = rule.parent as Container | undefined;
  while (parent !== undefined && parent.type !== 'root') {
    if (parent.type === 'atrule' && (parent as AtRule).name.endsWith('keyframes')) return true;
    if (parent.type === 'rule') return true; // a nested rule: its parent is scoped already
    parent = parent.parent as Container | undefined;
  }
  return false;
}

function isNameChar(ch: string | undefined): boolean {
  if (ch === undefined) return false;
  const code = ch.charCodeAt(0);
  return (
    (code >= 48 && code <= 57) || // 0-9
    (code >= 65 && code <= 90) || // A-Z
    (code >= 97 && code <= 122) || // a-z
    ch === '-' ||
    ch === '_' ||
    ch === '.'
  );
}

/** `100vh` as a whole value token becomes the wrapper's height; `1100vh`, `100vhx` or `--x100vh` stay. */
function swapViewportHeight(value: string): string {
  let out = '';
  let at = 0;
  for (;;) {
    const found = value.indexOf(VH, at);
    if (found === -1) return out + value.slice(at);
    const before = found === 0 ? undefined : value[found - 1];
    const after = value[found + VH.length];
    const whole = !isNameChar(before) && !isNameChar(after);
    out += value.slice(at, found) + (whole ? VH_SWAP : VH);
    at = found + VH.length;
  }
}

/** Already swapped: the fallback inside `var(--portato-vh, 100vh)` must not be swapped again. */
function swapped(decl: Declaration): boolean {
  return decl.value.includes('--portato-vh');
}

export function portatoScope(isPortatoCss: (file: string) => boolean): Plugin {
  return {
    postcssPlugin: 'portato-scope',
    Once(root, { AtRule: AtRuleNode }) {
      const file = root.source?.input.file ?? '';
      if (!isPortatoCss(file)) return;
      // Vite hashes a CSS module's classes after this plugin runs, so there the wrapper's name is marked global.
      const scope = file.split('?')[0]?.endsWith('.module.css') ? `:global(${SCOPE})` : SCOPE;
      const made = new Set<Rule>();
      root.walkDecls((decl) => {
        if (!swapped(decl) && decl.value.includes(VH)) decl.value = swapViewportHeight(decl.value);
      });
      root.walkRules((rule) => {
        if (made.has(rule) || insideKeyframes(rule)) return;
        const original = rule.selector;
        const scoped = scopeList(original, scope);
        if (scoped === null) {
          rule.remove();
          return;
        }
        // The app shell fills the window (`html, body, #root { height: 100% }`); the picture takes its own height.
        if (splitList(original).every((part) => isWrapperName(part))) {
          rule.walkDecls('height', (decl) => {
            decl.remove();
          });
          if (rule.nodes.length === 0) {
            rule.remove();
            return;
          }
        }
        rule.selector = scoped;
        // A clone for JavaScript off: the same dark rule, keyed on the OS instead of data-theme.
        const parts = splitList(scoped).filter((part) => darkTest(part) !== undefined);
        if (parts.length > 0) {
          const clone = rule.clone();
          clone.selector = parts
            .map((part) => {
              let out = part;
              for (const test of DARK_TESTS) out = out.split(test).join(':not([data-theme])');
              return out;
            })
            .join(', ');
          // Keep the clone in the same @layer / @media / @supports as its source.
          made.add(clone);
          const media = new AtRuleNode({ name: 'media', params: '(prefers-color-scheme: dark)' });
          media.append(clone);
          rule.after(media);
        }
      });
    },
  };
}
portatoScope.postcss = true;
