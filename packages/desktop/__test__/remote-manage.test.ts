/** The list of `/remote/manage/*` calls and the copies of their answers that may leave a host. */

import { catalogPartTargets } from '@mlx-node/agent/catalog';
import type { ApiResponse, RemoteHostApiRequest } from '@mlx-node/dashboard';
import { describe, expect, it } from 'vite-plus/test';

import { REMOTE_ENGINE_START_WAIT_MS, REMOTE_HOST_API_MS } from '../../dashboard/src/remote/types.js';
import {
  engineOffOf,
  engineOffReason,
  hostControlTimeoutMs,
  manageFailure,
  manageRoute,
  manageRuntimeCall,
  mayHoldPath,
  parseManageRequest,
  PICTURE_PART_FOLDERS,
  projectManageReply,
} from '../src/remote/manage.js';
import { ENGINE_START_WAIT_MS, HOST_API_TIMEOUT_MS } from '../src/remote/manager.js';

const JOB = '3f1f4c1e-8a0e-4a52-9b57-0d4f3c0f7a11';

const ALLOWED: RemoteHostApiRequest[] = [
  { method: 'GET', path: 'host' },
  { method: 'GET', path: 'models' },
  { method: 'GET', path: 'catalog' },
  { method: 'GET', path: 'catalog/updates' },
  { method: 'GET', path: 'downloads' },
  { method: 'POST', path: 'downloads', body: { slug: 'qwen3.8-27b' } },
  { method: 'DELETE', path: `downloads/${JOB}` },
  { method: 'POST', path: 'engine/start' },
  { method: 'POST', path: 'engine/stop' },
];

describe('the list of calls', () => {
  it('lets exactly the nine calls through, and sends each to its own runtime route', () => {
    for (const request of ALLOWED) {
      const body = 'body' in request ? request.body : undefined;
      expect(manageRoute(request.method, request.path)).toBe('allowed');
      expect(parseManageRequest(request.method, request.path, body)).toEqual(request);
      const call = manageRuntimeCall(request);
      expect(call).toEqual({
        method: request.method,
        path: `/api/${request.path}`,
        ...(body !== undefined ? { body } : {}),
      });
      expect(hostControlTimeoutMs(call)).toBeGreaterThan(0);
    }
  });

  it('finds no path that only a decoder or a normalizer would read as one of them', () => {
    for (const path of [
      '',
      'host/',
      '/host',
      'Host',
      'host?x=1',
      'host#x',
      'host%20',
      'ho%73t',
      './host',
      'models/../host',
      'catalog//updates',
      'catalog%2Fupdates',
      'catalog/updates/',
      'engine',
      'engine/restart',
      'engine/start/',
      'engine/start?force=1',
      'downloads/',
      'downloads/..',
      'downloads/../models',
      `downloads/${JOB}/`,
      `downloads/${JOB}/events`,
      `downloads/${JOB}?x=1`,
      'downloads/a%2Fb',
      'downloads/a.b',
      'downloads/adopt_plan',
      `downloads/${'a'.repeat(65)}`,
      'models/qwen',
      'sessions',
      'remote/state',
      'runtime/live',
    ]) {
      for (const method of ['GET', 'POST', 'DELETE']) {
        expect(manageRoute(method, path), `${method} ${path}`).toBe('not-found');
        expect(parseManageRequest(method, path, undefined), `${method} ${path}`).toBeNull();
      }
    }
  });

  it('refuses a listed path with another method, and a method in another case', () => {
    for (const [method, path] of [
      ['POST', 'host'],
      ['DELETE', 'models'],
      ['PUT', 'downloads'],
      ['DELETE', 'downloads'],
      ['GET', `downloads/${JOB}`],
      ['GET', 'engine/start'],
      ['HEAD', 'host'],
      ['get', 'host'],
      ['Post', 'engine/stop'],
    ] as const) {
      expect(manageRoute(method, path), `${method} ${path}`).toBe('method-not-allowed');
      expect(parseManageRequest(method, path, undefined), `${method} ${path}`).toBeNull();
    }
  });

  it('takes a body for a download alone, and there exactly a slug', () => {
    for (const body of [
      undefined,
      null,
      'qwen',
      ['qwen'],
      {},
      { slug: '' },
      { slug: 7 },
      { slug: 'a'.repeat(257) },
      { slug: 'qwen', adopt: 'f'.repeat(64) },
      { slug: 'qwen', locate: 'f'.repeat(64) },
      { slug: 'qwen', replaceBlocker: {} },
      { slug: 'qwen', extra: undefined },
    ]) {
      expect(parseManageRequest('POST', 'downloads', body), JSON.stringify(body)).toBeNull();
    }
    for (const request of ALLOWED) {
      if ('body' in request) continue;
      expect(parseManageRequest(request.method, request.path, {}), request.path).toBeNull();
    }
  });

  it('leaves the files of the picture models to the device itself', () => {
    const slugs = catalogPartTargets('darwin').map((target) => target.slug);
    for (const slug of slugs) expect(PICTURE_PART_FOLDERS.has(slug), slug).toBe(true);
    const job = { id: JOB, repo: 'org/repo', kind: 'install', state: 'running', receivedBytes: 1, totalBytes: 2 };
    for (const slug of PICTURE_PART_FOLDERS) {
      expect(parseManageRequest('POST', 'downloads', { slug }), slug).toBeNull();
      expect(hostControlTimeoutMs({ method: 'POST', path: '/api/downloads', body: { slug } }), slug).toBeNull();
      const jobs = [
        { ...job, slug },
        { ...job, slug: 'qwen3.8-27b' },
      ];
      expect(projectManageReply({ method: 'GET', path: 'downloads' }, { jobs })).toEqual({
        jobs: [{ ...job, slug: 'qwen3.8-27b' }],
      });
    }
  });

  it('keeps the own runtime call to the same list, the two telemetry reads and the views read', () => {
    expect(hostControlTimeoutMs({ method: 'GET', path: '/api/runtime/live' })).toBe(5_000);
    expect(hostControlTimeoutMs({ method: 'GET', path: '/api/chat/ui' })).toBe(5_000);
    expect(hostControlTimeoutMs({ method: 'GET', path: '/api/runtime/series?from=1&to=2&bucketMs=1' })).toBe(5_000);
    expect(hostControlTimeoutMs({ method: 'GET', path: '/api/catalog/updates' })).toBeGreaterThan(15_000);
    for (const call of [
      { method: 'GET', path: '/api/sessions' },
      { method: 'GET', path: '/api/runtime/series' },
      { method: 'POST', path: '/api/runtime/live' },
      { method: 'DELETE', path: '/api/models/qwen' },
      { method: 'GET', path: 'host' },
      { method: 'POST', path: '/api/downloads', body: { slug: 'qwen', adopt: 'f'.repeat(64) } },
      { method: 'POST', path: '/api/engine/start', body: {} },
    ]) {
      expect(hostControlTimeoutMs(call), `${call.method} ${call.path}`).toBeNull();
    }
  });

  it('answers inside the time the page and the Control Panel wait', () => {
    expect(HOST_API_TIMEOUT_MS).toBe(REMOTE_HOST_API_MS);
    expect(ENGINE_START_WAIT_MS).toBe(REMOTE_ENGINE_START_WAIT_MS);
    for (const request of ALLOWED) {
      // The host may first wait 5 s for its control port.
      expect(5_000 + (hostControlTimeoutMs(manageRuntimeCall(request)) ?? 0)).toBeLessThan(HOST_API_TIMEOUT_MS);
    }
  });
});

describe('what leaves the host', () => {
  const HOME = '/Users/ada';

  const replies: Array<[RemoteHostApiRequest, unknown]> = [
    [
      { method: 'GET', path: 'host' },
      {
        totalMemBytes: 137438953472,
        diskFreeBytes: 1000,
        platform: 'linux',
        gpu: { backend: 'cuda', totalMemoryBytes: 5, isUnifiedMemory: true, driver: `${HOME}/driver` },
        engineControl: true,
        home: HOME,
      },
    ],
    [
      { method: 'GET', path: 'models' },
      {
        dir: `${HOME}/.mlx-node/models`,
        models: [
          {
            name: 'qwen3.8-27b',
            path: `${HOME}/.mlx-node/models/qwen3.8-27b`,
            modelType: 'qwen3_5',
            quant: 'UD-Q4_K_XL',
            contextWindow: 262144,
            sizeBytes: 10,
            fileCount: 2,
            servedIds: ['qwen3.8-27b/UD-Q4_K_XL', `${HOME}/x`],
            located: { from: `${HOME}/Downloads/qwen`, mode: 'linked', filesAvailable: true, filesStay: true },
            link: false,
            secret: HOME,
          },
          {
            name: 'odd~name',
            path: HOME,
            modelType: `${HOME}/config`,
            quant: null,
            contextWindow: null,
            sizeBytes: 1,
            fileCount: 1,
            servedIds: [],
            located: null,
            link: true,
          },
          { name: `${HOME}/escaped` },
          'not a row',
        ],
        companions: [{ name: 'draft', path: `${HOME}/draft`, sizeBytes: 3, fileCount: 1 }],
        warnings: ['broken: no readable config.json; skipped', `cannot read ${HOME}/x`],
      },
    ],
    [
      { method: 'GET', path: 'catalog' },
      {
        items: [
          {
            label: 'Qwen3.8 27B',
            description: 'Chat / code',
            category: 'chat',
            minMemoryGb: 32,
            isDefault: true,
            platforms: ['darwin'],
            builds: [
              {
                id: 'UD-Q4_K_XL',
                hfRepo: 'unsloth/Qwen3.8-27B-GGUF',
                sizeGb: 17,
                source: 'Unsloth GGUF',
                note: '1.1 GB smaller',
                slug: 'qwen3.8-27b',
                installed: false,
                present: false,
                heldBy: null,
                blockedByForeignDir: true,
                blocker: {
                  kind: 'symlink',
                  fileCount: 0,
                  sizeBytes: 0,
                  truncated: false,
                  names: ['private-notes.txt'],
                  listed: false,
                  modelLike: false,
                  holdsModel: false,
                  linkTarget: `${HOME}/elsewhere`,
                  dangling: true,
                  linkToFile: false,
                  locked: false,
                },
                localRevision: null,
                localAssetsRepo: HOME,
                localAssetsRevision: null,
                located: { from: `${HOME}/Downloads`, mode: 'shared', filesAvailable: false },
                listed: false,
              },
            ],
            draft: {
              label: 'Draft',
              hfRepo: 'org/draft',
              sizeGb: 1,
              autoInstall: true,
              slug: 'draft',
              installed: true,
              present: true,
              blockedByForeignDir: false,
              blocker: null,
              localRevision: 'abc',
              path: HOME,
            },
          },
        ],
      },
    ],
    [
      { method: 'GET', path: 'catalog/updates' },
      { items: [{ hfRepo: 'org/repo', remoteRevision: 'abc', cache: HOME }, { hfRepo: 'org/other' }] },
    ],
    [
      { method: 'GET', path: 'downloads' },
      {
        jobs: [
          {
            id: JOB,
            slug: 'qwen',
            repo: 'org/repo',
            kind: 'cleanup',
            state: 'done',
            receivedBytes: 5,
            totalBytes: 5,
            keptDir: `${HOME}/.mlx-node/models/.staging/qwen.kept`,
            removed: 'trash',
            entry: { kind: 'directory', linkToFile: false, path: HOME },
            error: `ENOENT ${HOME}`,
          },
        ],
      },
    ],
    [
      { method: 'POST', path: 'downloads', body: { slug: 'qwen' } },
      { id: JOB, slug: 'qwen', repo: 'org/repo', kind: 'install', target: HOME },
    ],
    [
      { method: 'DELETE', path: `downloads/${JOB}` },
      { cancelled: true, id: JOB, dir: HOME },
    ],
    [
      { method: 'POST', path: 'engine/start' },
      { requested: 'start', entry: HOME },
    ],
    [
      { method: 'POST', path: 'engine/stop' },
      { requested: 'stop', entry: HOME },
    ],
  ];

  it('names no place on the disk in any answer, and keeps what the page shows', () => {
    const out = new Map<string, unknown>();
    for (const [request, body] of replies) {
      const reply = projectManageReply(request, body);
      expect(reply, `${request.method} ${request.path}`).not.toBeNull();
      const wire = JSON.stringify(reply);
      for (const secret of [HOME, 'private-notes', 'elsewhere', '.staging', 'ENOENT', '"path"', '"dir"', '"from"']) {
        expect(wire, `${request.method} ${request.path}`).not.toContain(secret);
      }
      // A second copy on the client changes nothing.
      expect(projectManageReply(request, JSON.parse(wire))).toEqual(reply);
      out.set(`${request.method} ${request.path}`, reply);
    }

    expect(out.get('GET host')).toEqual({
      totalMemBytes: 137438953472,
      diskFreeBytes: 1000,
      platform: 'linux',
      gpu: { backend: 'cuda', totalMemoryBytes: 5, isUnifiedMemory: true },
      engineControl: true,
    });
    expect(out.get('GET models')).toEqual({
      models: [
        {
          name: 'qwen3.8-27b',
          modelType: 'qwen3_5',
          quant: 'UD-Q4_K_XL',
          contextWindow: 262144,
          sizeBytes: 10,
          fileCount: 2,
          servedIds: ['qwen3.8-27b/UD-Q4_K_XL'],
          located: { mode: 'linked', filesAvailable: true, filesStay: true },
          link: false,
        },
        {
          name: 'odd~name',
          modelType: '',
          quant: null,
          contextWindow: null,
          sizeBytes: 1,
          fileCount: 1,
          servedIds: [],
          located: null,
          link: true,
        },
      ],
      companions: [{ name: 'draft', sizeBytes: 3, fileCount: 1 }],
      warnings: ['broken: no readable config.json; skipped'],
    });
    expect(out.get('GET catalog')).toEqual({
      items: [
        {
          label: 'Qwen3.8 27B',
          description: 'Chat / code',
          category: 'chat',
          minMemoryGb: 32,
          isDefault: true,
          platforms: ['darwin'],
          builds: [
            {
              id: 'UD-Q4_K_XL',
              hfRepo: 'unsloth/Qwen3.8-27B-GGUF',
              sizeGb: 17,
              source: 'Unsloth GGUF',
              note: '1.1 GB smaller',
              slug: 'qwen3.8-27b',
              installed: false,
              present: false,
              heldBy: null,
              blockedByForeignDir: true,
              blocker: {
                kind: 'symlink',
                fileCount: 0,
                sizeBytes: 0,
                truncated: false,
                listed: false,
                modelLike: false,
                holdsModel: false,
                dangling: true,
                linkToFile: false,
                locked: false,
              },
              localRevision: null,
              localAssetsRepo: null,
              localAssetsRevision: null,
              located: { mode: 'shared', filesAvailable: false },
              listed: false,
            },
          ],
          draft: {
            label: 'Draft',
            hfRepo: 'org/draft',
            sizeGb: 1,
            autoInstall: true,
            slug: 'draft',
            installed: true,
            present: true,
            blockedByForeignDir: false,
            blocker: null,
            localRevision: 'abc',
          },
        },
      ],
    });
    expect(out.get('GET catalog/updates')).toEqual({ items: [{ hfRepo: 'org/repo', remoteRevision: 'abc' }] });
    expect(out.get('GET downloads')).toEqual({
      jobs: [
        {
          id: JOB,
          slug: 'qwen',
          repo: 'org/repo',
          kind: 'cleanup',
          state: 'done',
          receivedBytes: 5,
          totalBytes: 5,
          removed: 'trash',
          entry: { kind: 'directory', linkToFile: false },
        },
      ],
    });
    expect(out.get('POST downloads')).toEqual({ id: JOB, slug: 'qwen', repo: 'org/repo', kind: 'install' });
    expect(out.get(`DELETE downloads/${JOB}`)).toEqual({ cancelled: true, id: JOB });
    expect(out.get('POST engine/start')).toEqual({ requested: 'start' });
    expect(out.get('POST engine/stop')).toEqual({ requested: 'stop' });
  });

  it('reads an answer of another shape as no answer', () => {
    for (const [request] of replies) {
      for (const body of [null, 'text', [], {}, { models: 'x', items: 'x', jobs: 'x', requested: 'restart' }]) {
        expect(projectManageReply(request, body), `${request.method} ${request.path}`).toBeNull();
      }
    }
  });

  it('keeps a path out of a refusal, and the sentence and reason of any other', () => {
    const refused = (message: string, reason?: string): Extract<ApiResponse, { ok: false }> => ({
      ok: false,
      code: 'E_CONFLICT',
      status: 409,
      message,
      ...(reason !== undefined ? { reason } : {}),
    });
    expect(manageFailure(refused('"qwen" holds UD-Q4_K_M. Delete it in Local models, then install Q8.'))).toEqual({
      status: 409,
      code: 'E_CONFLICT',
      message: '"qwen" holds UD-Q4_K_M. Delete it in Local models, then install Q8.',
    });
    expect(manageFailure(refused('No build of org/repo.', 'no-build')).reason).toBe('no-build');
    expect(
      manageFailure(
        refused('The models folder /Volumes/T9/models is a link to a missing disk.', 'models-dir-unavailable'),
      ),
    ).toEqual({
      status: 409,
      code: 'E_CONFLICT',
      message: 'The models folder on the host is not available. Connect its disk, then try again.',
      reason: 'models-dir-unavailable',
    });
    for (const message of [
      'ENOENT: no such file, open /Users/ada/x',
      "open '/Users/ada/x'",
      'file:///Users/ada/x',
      'C:\\Users\\ada\\x',
      '\\\\server\\share',
      '~/models',
      '',
      'x'.repeat(501),
    ]) {
      expect(manageFailure(refused(message)).message, message).toBe('The host could not do this.');
    }
    for (const reason of ['/Users/ada', 'Has Spaces', '', 'x'.repeat(65)]) {
      expect('reason' in manageFailure(refused('No.', reason)), reason).toBe(false);
    }
  });

  it('reads a slash between two names as no path', () => {
    for (const text of ['org/repo', 'gguf/model-Q4_K.gguf', 'a-/b', 'plain']) expect(mayHoldPath(text)).toBe(false);
    for (const text of ['/x', ' /x', '(/x)', 'a:/x', 'a//b', '\u201c/x']) expect(mayHoldPath(text), text).toBe(true);
  });
});

describe('the engine a paired device is told about', () => {
  it('maps every supervisor state, and reads a host that says nothing as stopped', () => {
    expect(engineOffOf('stopped')).toBe('stopped');
    expect(engineOffOf('failed')).toBe('failed');
    for (const state of ['starting', 'restarting', 'running', 'lying'] as const) {
      expect(engineOffOf(state)).toBe('starting');
    }
    expect(engineOffReason('stopped')).toBe('engine-stopped');
    expect(engineOffReason('starting')).toBe('engine-starting');
    expect(engineOffReason('failed')).toBe('engine-failed');
    expect(engineOffReason('remote-engine')).toBe('host-uses-remote-engine');
    expect(engineOffReason(undefined)).toBe('engine-stopped');
    expect(engineOffReason('melting')).toBe('engine-stopped');
  });
});
