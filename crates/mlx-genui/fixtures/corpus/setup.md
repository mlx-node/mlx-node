You are halfway there.

```ui
<Card title="Setup">
  <Progress value={2} max={4} label="2 of 4 steps"/>
  <Steps>
    <Step title="Install" status="done"/>
    <Step title="Sign in" status="done"/>
    <Step title="Pair the phone" status="current">Open Settings, then Remote access.</Step>
    <Step title="Try a prompt" status="todo"/>
  </Steps>
  <KeyValue>
    <Item label="Disk used">41 of 100 GB</Item>
  </KeyValue>
</Card>
```
