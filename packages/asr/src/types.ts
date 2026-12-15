export type AsrFamily = 'qwen3_asr' | 'cohere_asr_v2';

export type AsrStreamingMode = 'revision' | 'none';

export type AsrTranscriptMode = 'verbatim' | 'clean';

export type AsrTimestampMode = 'none' | 'ctc' | 'word';

export interface AsrCapabilities {
  readonly family: AsrFamily;
  readonly variant: string;
  readonly sampleRate: number;
  readonly streaming: AsrStreamingMode;
  readonly wordTimestamps: boolean;
  readonly languages: readonly string[];
  readonly modes: readonly AsrTranscriptMode[];
  readonly inputFormats: readonly string[];
}

export interface AsrWordTimestamp {
  word: string;
  start: number;
  end: number;
}

export interface AsrTranscribeOptions {
  sampleRate?: number;
  language?: string;
  prompt?: string;
  maxTokens?: number;
  mode?: AsrTranscriptMode;
  punctuation?: boolean;
  timestamps?: AsrTimestampMode;
  dither?: number;
}

export interface AsrResult {
  text: string;
  language?: string;
  words?: AsrWordTimestamp[];
  alignmentError?: string;
  tokenIds: number[];
  reachedMaxTokens: boolean;
  audioSeconds: number;
  featureMs: number;
  prefillMs: number;
  decodeMs: number;
  totalMs: number;
  chunks?: number;
  rawText?: string;
  stableText?: string;
  provisionalText?: string;
  revision?: number;
  isFinal?: boolean;
}

export interface AsrTask {
  cancel(): void;
  result(): Promise<AsrResult>;
}

export interface AsrStreamOptions {
  sampleRate?: number;
  prompt?: string;
  language?: string;
  maxTokens?: number;
  chunkSeconds?: number;
  provisionalTokens?: number;
  unfixedChunks?: number;
}

export interface AsrStream {
  feed(samples: Float32Array): Promise<AsrResult | null | undefined>;
  finish(): Promise<AsrResult>;
  cancel(): void;
  dispose(): Promise<unknown>;
}

export interface AsrModel {
  readonly capabilities: AsrCapabilities;
  isModelThreadHealthy?(): boolean;
  modelThreadPanicReason?(): string | null;
  transcribe(audio: Float32Array, options?: AsrTranscribeOptions): Promise<AsrResult>;
  startTranscription(audio: Float32Array, options?: AsrTranscribeOptions): AsrTask;
  createStream?(options?: AsrStreamOptions): Promise<AsrStream>;
  dispose(): Promise<void>;
}
