// What the Control Panel frame turns off (PanelWindow's `limit`), by the app's own labels. No app code here:
// check-portato-mock reads this file and holds each `proof` to the app's source, so a label the app renames is found
// by the check and not by a button that works again.

/** A button whose name starts with `label` is disabled: `proof` is the text of `app` (under the app's src) that shows it. */
export interface OffButton {
  label: string;
  why: 'writes' | 'asks the runtime' | 'not in the frame';
  app: string;
  proof: string;
}

export const OFF_BUTTONS: readonly OffButton[] = [
  { label: 'Install', why: 'writes', app: 'pages/models/catalog.tsx', proof: "`Install ${build.id}` : 'Install'" },
  { label: 'Locate…', why: 'writes', app: 'pages/models/catalog.tsx', proof: "label: 'Locate…'" },
  { label: 'Add ', why: 'writes', app: 'pages/models/catalog.tsx', proof: '`Add ${draft.label}, ${draft.sizeGb} GB`' },
  {
    label: 'Delete ',
    why: 'writes',
    app: 'pages/models/local-models.tsx',
    proof: "label: `${removesOnlyFromApp(model) ? 'Remove' : 'Delete'} ${model.name}`",
  },
  {
    label: 'Remove ',
    why: 'writes',
    app: 'pages/models/local-models.tsx',
    proof: "label: `${removesOnlyFromApp(model) ? 'Remove' : 'Delete'} ${model.name}`",
  },
  { label: 'Check for updates', why: 'asks the runtime', app: 'pages/models.tsx', proof: "label: 'Check for updates'" },
  { label: 'Refresh', why: 'asks the runtime', app: 'pages/metrics.tsx', proof: 'label="Refresh data"' },
  { label: 'Refresh', why: 'asks the runtime', app: 'pages/session-detail.tsx', proof: 'label="Refresh"' },
  {
    label: 'Search or jump to…',
    why: 'not in the frame',
    app: 'shell/title-bar.tsx',
    proof: '<span className={styles.searchText}>Search or jump to…</span>',
  },
  {
    label: 'Transcript',
    why: 'not in the frame',
    app: 'pages/session-detail.tsx',
    proof: '<TabsTrigger value="transcript" title={TRANSCRIPT_ROWS_TIP}> Transcript',
  },
];

/**
 * A range the data was not made for: in a group with one of these names, every choice but the pressed one is
 * disabled. `proof` as above.
 */
export const OFF_GROUPS: ReadonlyArray<{ label: string; app: string; proof: string }> = [
  { label: 'Range', app: 'pages/metrics.tsx', proof: 'label="Range"' },
  { label: 'History range', app: 'pages/engine.tsx', proof: 'label="History range"' },
];
