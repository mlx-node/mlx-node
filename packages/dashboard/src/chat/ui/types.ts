/** The generated UI's wire and store types, as the engine (`@mlx-node/genui`) sends and takes them. Type only. */

import type { UiDocs } from '@mlx-node/genui';

export type {
  UiEntry,
  UiError,
  UiErrorCode,
  UiEvent,
  UiFence,
  UiFenceMeta,
  UiFenceStatus,
  UiInput,
  UiLive,
  UiNode,
  UiOp,
  UiPassAsk,
  UiRefusal,
  UiResult,
  UiSentResult,
  UiStoredFence,
  UiStoredFile,
  UiStoredPass,
  UiTextChange,
  UiTone,
  UiValue,
} from '@mlx-node/genui/types';

export type { UiDocs };

/** What the runtime entries load with `import('@mlx-node/genui')`. */
export interface GenuiModule {
  UiDocs: typeof UiDocs;
}
