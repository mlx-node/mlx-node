The cost depends on the nights. Move the slider.

```ui
<State nights={3}/>
<Card title="Kyoto hotel">
  <Slider bind="nights" min={1} max={14} label="Nights"/>
  <Stat label="Total" value={format(nights * 120, "currency", "USD")}/>
  <Button tone="info" send={"Find a Kyoto hotel for " + nights + " nights."}>Find hotels</Button>
</Card>
```
