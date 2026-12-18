/**
 * A folder or a file a Work message attaches by its path: the path text rule, the note the prompt carries and the reader's way back, the
 * prompt's block order, the check when it is added and again at send, and the queue store.
 */

import { mkdirSync, mkdtempSync, realpathSync, renameSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, expectTypeOf, it } from 'vite-plus/test';

import { promptParams } from '../src/chat/agent/profiles.js';
import { assertSendPaths, checkAttachFile, checkAttachFolder } from '../src/chat/attach-folder.js';
import {
  type AttachFileProblem,
  type AttachFolderProblem,
  attachmentView,
  type AttachmentInput,
  estimateTokens,
  FILE_NOTE_MARKER,
  fileNote,
  FOLDER_NOTE_MARKER,
  FOLDER_PATH_MAX_CHARS,
  folderName,
  folderNote,
  IMAGE_TOKENS,
  isFolderNoteText,
  isFolderPathText,
  numberedBytes,
  pathNotes,
  pdfNote,
  pdfNotes,
  planPdfs,
  readFileNote,
  readFolderNote,
  sentViews,
} from '../src/chat/attachment-rule.js';
import { readComposerRecord } from '../src/chat/composer-store.js';
import type { CwdProblem } from '../src/chat/types.js';
import type { WorkFolderRules } from '../src/chat/work-folder.js';

const folder = (path: string): AttachmentInput => ({ kind: 'folder', path });
const clip = (path: string, bytes = 9): AttachmentInput => ({ kind: 'path', path, bytes });
const PNG = 'iVBORw0KGgoAAAANSUhEUg==';
const PAGE = '/9j/4AAQ';

describe('the folder path text', () => {
  // Mutation: let a control character through → a newline splits the note's lines.
  it('takes an absolute path of 1 to 4,096 characters with no control character, on every platform', () => {
    for (const path of [
      '/',
      '/Users/me/My code/C#',
      '/Users/me/项目 2',
      `/${'a'.repeat(FOLDER_PATH_MAX_CHARS - 1)}`,
      'C:\\Users\\me\\proj',
      'c:/Users/me/proj',
      '\\\\server\\share\\proj',
    ]) {
      expect([path, isFolderPathText(path)]).toEqual([path, true]);
    }
    for (const path of [
      '',
      `/${'a'.repeat(FOLDER_PATH_MAX_CHARS)}`,
      'code/app',
      '~/code',
      'C:code',
      'C:',
      '\\server',
      '\\\\',
      '/a\nb',
      '/a\rb',
      '/a\tb',
      '/a\u0000b',
      '/a\u007fb',
      '/a\u0085b',
      '/a\ud800b',
    ]) {
      expect([path, isFolderPathText(path)]).toEqual([path, false]);
    }
  });

  it('names a folder by its last part, cleaned as a file name is', () => {
    expect(folderName('/Users/me/code/lib')).toBe('lib');
    expect(folderName('C:\\Users\\me\\proj')).toBe('proj');
    expect(folderName('/Users/me/C#')).toBe('C_');
  });
});

describe('the folder note', () => {
  const PATHS = ['/Users/me/code/lib', 'C:\\Users\\me\\My proj', '/Users/me/My code/C#', '/Users/me/项目: two'];

  // Mutation: the sentence leaves out the label → a small model lists /attached/<name>.
  it('carries the marker, the name, the path, and a line that calls /attached/<name> a label', () => {
    expect(folderNote('/Users/me/code/lib').split('\n')).toEqual([
      FOLDER_NOTE_MARKER,
      'name: lib',
      'path: /Users/me/code/lib',
      'The user attached the folder at the path above. Its files are not in this message: list, read and search them with your file tools at that path. /attached/lib is only the label of this note, not a folder. Change files there only when the user asks.',
    ]);
    expect(isFolderNoteText(folderNote('/a'))).toBe(true);
    expect(isFolderNoteText('Portato folder note 1\r\nname: a')).toBe(true);
    expect(isFolderNoteText('Portato folder note 10\nname: a')).toBe(false);
  });

  it('reads back as the name and the path, POSIX and Windows, spaces, #, CJK and ": " in the path', () => {
    for (const path of PATHS) {
      expect(readFolderNote(folderNote(path))).toEqual({ name: folderName(path), path });
      expect(readFolderNote(folderNote(path).split('\n').join('\r\n'))).toEqual({ name: folderName(path), path });
    }
  });

  // Mutation: the reader needs the sentence → a note sent before the wording changed reads as a file.
  it('is read from the marker, name and path lines only; anything else is no note', () => {
    expect(readFolderNote('Portato folder note 1\nname: lib\npath: /a/lib\nAn older sentence.')).toEqual({
      name: 'lib',
      path: '/a/lib',
    });
    expect(readFolderNote('Portato folder note 1\nname: lib\npath: /a/lib')).toEqual({ name: 'lib', path: '/a/lib' });
    for (const text of [
      'Portato PDF note 1\nname: lib\npath: /a/lib',
      'Portato folder note 1\nname: lib',
      'Portato folder note 1\nname: lib\npath: a/lib',
      'Portato folder note 1\nname: lib\npath: /a\tlib',
      'Portato folder note 1\nname: \npath: /a/lib',
      'Portato folder note 1\nname: a/lib\npath: /a/lib',
      'Portato folder note 1\npath: /a/lib\nname: lib',
      'Portato folder note 1\nname:lib\npath: /a/lib',
      'notes\nPortato folder note 1\nname: lib\npath: /a/lib',
    ]) {
      expect([text, readFolderNote(text)]).toEqual([text, null]);
    }
  });

  it('views a folder by name and path, with no size', () => {
    expect(attachmentView(folder('/Users/me/code/lib'))).toEqual({
      kind: 'folder',
      name: 'lib',
      path: '/Users/me/code/lib',
    });
    expect(pathNotes([folder('/a/x'), { kind: 'file', name: 'n', text: 't' }, clip('/a/y.mp4')])).toEqual([
      folderNote('/a/x'),
      fileNote('/a/y.mp4', 9),
    ]);
  });

  // Mutation: leave the note out of the estimate → a draft near the window passes and the agent cuts it.
  it("counts each note's numbered bytes in the token estimate and the PDF plan", () => {
    const path = '/Users/me/code/lib';
    const note = numberedBytes(folderNote(path));
    expect(estimateTokens('hi', [folder(path)])).toBe(Math.ceil((2 + note) / 3));
    const plan = (attachments: AttachmentInput[]) =>
      planPdfs({
        text: 'hi',
        attachments,
        pdfs: [{ name: 'a.pdf', sizes: [{ width: 100, height: 100 }], chars: 8 }],
        family: null,
        window: null,
        contextUsed: null,
        held: 0,
        stored: 0,
        tool: false,
      }).tokens;
    const pdf = numberedBytes(pdfNote({ name: 'a.pdf', pages: 1, way: 'message', from: 1 }));
    expect(plan([])).toBe(Math.ceil((2 + pdf) / 3) + IMAGE_TOKENS);
    expect(plan([folder(path)])).toBe(Math.ceil((2 + note + pdf) / 3) + IMAGE_TOKENS);
  });

  it('pins its problem words to the Work folder rule plus bad-path', () => {
    expectTypeOf<Exclude<AttachFolderProblem, 'bad-path'>>().toEqualTypeOf<CwdProblem>();
  });
});

describe('the note of a file sent by its path', () => {
  const path = '/Users/me/My clips/a: b.mp4';

  // Mutation: drop the path or the size from the note → the agent cannot open the file, or the chip loses its size.
  it('names the path and the size, and reads back as both', () => {
    const note = fileNote(path, 48_211_034);
    expect(note.split('\n').slice(0, 4)).toEqual([
      FILE_NOTE_MARKER,
      'name: a: b.mp4',
      `path: ${path}`,
      'bytes: 48211034',
    ]);
    expect(readFileNote(note)).toEqual({ name: 'a: b.mp4', path, bytes: 48_211_034 });
    expect(readFolderNote(note)).toBeNull();
    expect(attachmentView(clip(path))).toEqual({ kind: 'file', name: 'a: b.mp4', bytes: 9, path });
    expect(estimateTokens('hi', [clip(path)])).toBe(Math.ceil((2 + numberedBytes(fileNote(path, 9))) / 3));
  });

  it('anything else is no note', () => {
    for (const lines of [
      ['name: a.mp4', 'path: /a.mp4'],
      ['name: a.mp4', 'path: a.mp4', 'bytes: 1'],
      ['name: a.mp4', 'path: /a.mp4', 'bytes: 01'],
      ['name: a.mp4', 'path: /a.mp4', 'bytes: -1'],
      ['name: a.mp4', 'path: /a.mp4', 'bytes: '],
    ]) {
      expect([lines, readFileNote([FILE_NOTE_MARKER, ...lines].join('\n'))]).toEqual([lines, null]);
    }
  });

  it('goes as one resource note after the text files', () => {
    const prompt = promptParams('sid', 'look', [clip(path), { kind: 'file', name: 'n.md', text: 'n' }]).prompt;
    expect((prompt as unknown[]).slice(2)).toEqual([
      {
        type: 'resource',
        resource: { uri: 'file:///attached/a: b.mp4', mimeType: 'text/plain', text: fileNote(path, 9) },
      },
    ]);
  });
});

describe('a folder in the prompt', () => {
  const FILE: AttachmentInput = { kind: 'file', name: 'notes.md', text: '# notes\n' };
  const PICTURE: AttachmentInput = { kind: 'image', mediaType: 'image/png', data: PNG };
  const PDF: AttachmentInput = { kind: 'pdf', name: 'paper.pdf', images: [PAGE, PAGE] };
  const LIB = folder('/Users/me/My code/C#');

  // Mutation: the folder note put after the PDF notes, or its path in the uri → red.
  it('goes as one resource note after the text files and before the PDF notes, its uri a label, no _meta', () => {
    const params = promptParams('sid', 'look', [PICTURE, LIB, PDF, FILE]);
    const prompt = params.prompt as Array<Record<string, unknown>>;
    expect(prompt.map((b) => (b.type === 'resource' ? (b.resource as { uri: string }).uri : b.type))).toEqual([
      'text',
      'file:///attached/notes.md',
      'file:///attached/C_',
      'file:///attached/paper.pdf',
      'image',
      'image',
      'image',
    ]);
    expect(prompt[2]).toEqual({
      type: 'resource',
      resource: { uri: 'file:///attached/C_', mimeType: 'text/plain', text: folderNote('/Users/me/My code/C#') },
    });
    expect(prompt.some((b) => '_meta' in b)).toBe(false);
    expect(params).not.toHaveProperty('_meta');
  });

  // Mutation: count the folder note among the image blocks → the picture's block and the PDF's page range move.
  it('moves no picture block and no PDF page range', () => {
    const without = [PICTURE, PDF, PICTURE];
    const withFolder = [PICTURE, LIB, PDF, folder('/a/b'), PICTURE];
    const blocks = (items: AttachmentInput[]) => sentViews(items).flatMap((v) => (v.kind === 'image' ? [v.block] : []));
    expect(blocks(withFolder)).toEqual(blocks(without));
    expect(blocks(withFolder)).toEqual([0, 1]);
    expect(pdfNotes(withFolder, 'sid')).toEqual(pdfNotes(without, 'sid'));
    const images = (items: AttachmentInput[]) =>
      (promptParams('sid', 'x', items).prompt as Array<Record<string, unknown>>).filter((b) => b.type === 'image');
    expect(images(withFolder)).toEqual(images(without));
  });
});

describe('the folder checks', () => {
  let root: string;
  let home: string;
  let rules: WorkFolderRules;
  let lib: string;

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'dash-attach-folder-'));
    home = join(root, 'home');
    lib = join(home, 'code', 'lib');
    mkdirSync(lib, { recursive: true });
    mkdirSync(join(home, '.mlx-agent', 'sessions'), { recursive: true });
    writeFileSync(join(home, 'code', 'notes.txt'), 'x');
    symlinkSync(lib, join(home, 'code', 'link'));
    rules = { home, refused: [join(home, '.mlx-node'), join(home, '.mlx-agent')] };
  });

  afterEach(() => {
    rmSync(root, { recursive: true, force: true });
  });

  // Mutation: answer the path as given instead of its real path → a link's spelling reaches the note.
  it('answers the real path and its name; a link answers where it leads', async () => {
    const real = realpathSync(lib);
    expect(await checkAttachFolder(lib, rules)).toEqual({ ok: true, path: real, name: 'lib' });
    expect(await checkAttachFolder(join(home, 'code', 'link'), rules)).toEqual({ ok: true, path: real, name: 'lib' });
    expect(await checkAttachFolder(join(home, 'code', '..', 'code', 'lib'), rules)).toEqual({
      ok: true,
      path: real,
      name: 'lib',
    });
  });

  it('refuses by the Work folder rule and by the path text rule', async () => {
    const cases: Array<[string, AttachFolderProblem]> = [
      [join(home, 'code', 'gone'), 'missing'],
      [join(home, 'code', 'notes.txt'), 'not-directory'],
      [home, 'home'],
      [root, 'home'],
      ['/', 'root'],
      [join(home, '.mlx-agent'), 'app-data'],
      [join(home, '.mlx-agent', 'sessions'), 'app-data'],
      ['code/lib', 'bad-path'],
      [`${lib}\nx`, 'bad-path'],
      [`/${'a'.repeat(FOLDER_PATH_MAX_CHARS)}`, 'bad-path'],
    ];
    for (const [path, problem] of cases) {
      expect([path, await checkAttachFolder(path, rules)]).toEqual([path, { ok: false, problem }]);
    }
  });

  // Mutation: check only the path as given → a link to a folder whose name holds a newline reaches the note.
  it.runIf(process.platform !== 'win32')('refuses a link whose real path the note cannot carry', async () => {
    const odd = join(home, 'code', 'two\nlines');
    mkdirSync(odd);
    symlinkSync(odd, join(home, 'code', 'plain'));
    expect(await checkAttachFolder(join(home, 'code', 'plain'), rules)).toEqual({ ok: false, problem: 'bad-path' });
  });

  // Mutations: answer the path as given; take a folder; skip the refused folders → red.
  it('a file answers its real path, name and size, or why it cannot be named', async () => {
    const notes = join(home, 'code', 'notes.txt');
    const link = join(home, 'clip');
    symlinkSync(notes, link);
    writeFileSync(join(home, '.mlx-agent', 'auth.json'), '{}');
    symlinkSync(join(home, '.mlx-agent', 'auth.json'), join(home, 'auth'));
    const found = { ok: true, path: realpathSync(notes), name: 'notes.txt', bytes: 1 };
    expect(await checkAttachFile(notes, rules)).toEqual(found);
    expect(await checkAttachFile(link, rules)).toEqual(found);
    const cases: Array<[string, AttachFileProblem]> = [
      [join(home, 'gone.mp4'), 'missing'],
      [lib, 'not-file'],
      [join(home, '.mlx-agent', 'auth.json'), 'app-data'],
      [join(home, 'auth'), 'app-data'],
      ['notes.txt', 'bad-path'],
    ];
    for (const [path, problem] of cases) {
      expect([path, await checkAttachFile(path, rules)]).toEqual([path, { ok: false, problem }]);
    }
  });

  const refusal = async (run: Promise<void>): Promise<string | null> => {
    try {
      await run;
      return null;
    } catch (error) {
      return (error as { reason?: string }).reason ?? 'thrown';
    }
  };

  // Mutations: let Chat take a folder; skip the send-time check; compare the path text only → red.
  it('at send: Chat takes none; Work takes a folder whose real path is still the one held, each once', async () => {
    const real = realpathSync(lib);
    const text: AttachmentInput = { kind: 'file', name: 'a.md', text: 'a' };
    expect(await refusal(assertSendPaths('chat', [text], rules))).toBeNull();
    expect(await refusal(assertSendPaths('chat', [folder(real)], rules))).toBe('attachment-refused');
    expect(await refusal(assertSendPaths('work', [text, folder(real)], rules))).toBeNull();
    expect(await refusal(assertSendPaths('work', [folder(real), folder(real)], rules))).toBe('attachment-refused');
    expect(await refusal(assertSendPaths('work', [folder(join(home, 'code', 'link'))], rules))).toBe(
      'attachment-refused',
    );
    expect(await refusal(assertSendPaths('work', [folder(home)], rules))).toBe('attachment-refused');

    const notes = realpathSync(join(home, 'code', 'notes.txt'));
    expect(await refusal(assertSendPaths('chat', [clip(notes)], rules))).toBe('attachment-refused');
    expect(await refusal(assertSendPaths('work', [clip(notes)], rules))).toBeNull();
    expect(await refusal(assertSendPaths('work', [clip(join(home, '.mlx-agent'))], rules))).toBe('attachment-refused');

    const other = join(home, 'code', 'other');
    mkdirSync(other);
    renameSync(lib, join(home, 'code', 'lib-old'));
    symlinkSync(other, lib);
    expect(await refusal(assertSendPaths('work', [folder(real)], rules))).toBe('attachment-refused');
    rmSync(lib);
    expect(await refusal(assertSendPaths('work', [folder(real)], rules))).toBe('attachment-refused');
  });
});

describe('a queued folder or file sent by its path', () => {
  it('reads back from composer/<id>.json; a row with a bad folder item is dropped', () => {
    const row = (id: string, attachments: unknown[]) => ({ id, text: 'look', attachments, queuedAt: 1 });
    const record = readComposerRecord(
      JSON.stringify({
        queue: [
          row('r1', [
            { kind: 'folder', path: '/Users/me/code/lib' },
            { kind: 'path', path: '/Users/me/a.mp4', bytes: 9 },
            { kind: 'file', name: 'a.md', text: 'a' },
          ]),
          row('r2', [{ kind: 'folder', path: 'code/lib' }]),
          row('r3', [{ kind: 'folder', path: '/a', name: 'a' }]),
          row('r4', [
            { kind: 'folder', path: '/a' },
            { kind: 'folder', path: '/a' },
          ]),
          row('r5', [{ kind: 'file', name: 'a.md', text: `${FOLDER_NOTE_MARKER}\nname: a\npath: /a` }]),
          row('r6', [{ kind: 'file', name: 'a.md', text: fileNote('/a', 1) }]),
          row('r7', [{ kind: 'path', path: 'a.mp4', bytes: 9 }]),
          row('r8', [{ kind: 'path', path: '/a.mp4', bytes: -1 }]),
        ],
      }),
    );
    expect(record.queue).toEqual([
      row('r1', [
        { kind: 'folder', path: '/Users/me/code/lib' },
        { kind: 'path', path: '/Users/me/a.mp4', bytes: 9 },
        { kind: 'file', name: 'a.md', text: 'a' },
      ]),
    ]);
  });
});
