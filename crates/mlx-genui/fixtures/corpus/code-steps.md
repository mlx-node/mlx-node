The button gets a busy state in two steps.

```ui
<CodeSteps language="tsx" file="save-button.tsx">
  <CodeStep title="Start with a button">
    export function SaveButton() {
      return <button>Save</button>;
    }
  </CodeStep>
  <CodeStep title="Track the busy state" note="Disable it & say so.">
    import { useState } from "react";

    // 保存 while <CodeStep> waits
    export function SaveButton({ onSave }) {
      const [busy, setBusy] = useState(false);
      return (
        <button disabled={busy} onClick={() => onSave(`now ${1 + 1}`)}>
          {busy ? "Saving" : "Save"}
        </button>
      );
    }
  </CodeStep>
</CodeSteps>
```

Then test it.
