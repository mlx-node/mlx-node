import { ClefModel as NativeClefModel, ClefCancellation } from '@mlx-node/core';

import {
  formatClefResult,
  validateClefRequest,
  type ClefNativeResult,
  type ClefRequest,
  type ClefResult,
  type DecisionModel,
} from './clef-types.js';

/** CLEF, CLEF Flash and multimodal Clef-2 inference. All questions share one native backbone pass. */
export class ClefModel implements DecisionModel {
  readonly kind = 'decision' as const;
  /** @internal Use ClefModel.load(). */
  constructor(private readonly native: NativeClefModel) {}
  static async load(path: string): Promise<ClefModel> {
    return new ClefModel(await NativeClefModel.load(path));
  }
  async dispose(): Promise<void> {
    await this.native.dispose();
  }
  async decide(request: ClefRequest, options?: { signal?: AbortSignal }): Promise<ClefResult> {
    validateClefRequest(request);
    // Snapshot only `questions` (never `state` or multi-MB `images`) so caller
    // mutations to `request.questions` while inference is in flight cannot alter
    // formatted score legends relative to the serialized request.
    const questions = structuredClone(request.questions);
    return this.decideValidated(JSON.stringify({ ...request, questions }), { state: null, questions }, options);
  }
  async decideRaw(raw: string, options?: { signal?: AbortSignal }): Promise<ClefResult> {
    const request: unknown = JSON.parse(raw);
    validateClefRequest(request);
    return this.decideValidated(raw, request, options);
  }
  /** @internal Dispatch a request already parsed and validated by the caller (e.g. HTTP endpoint). */
  async decideValidated(raw: string, request: ClefRequest, options?: { signal?: AbortSignal }): Promise<ClefResult> {
    const signal = options?.signal;
    signal?.throwIfAborted();
    const cancellation = new ClefCancellation();
    const abort = () => cancellation.cancel();
    signal?.addEventListener('abort', abort, { once: true });
    try {
      const result = await this.native.decideJson(raw, cancellation);
      signal?.throwIfAborted();
      return formatClefResult(JSON.parse(result) as ClefNativeResult, request);
    } finally {
      signal?.removeEventListener('abort', abort);
    }
  }
}
