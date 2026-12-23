Here is a short plan for Tokyo. The first two days look clear.

```ui
<State nights={3}/>
<Card title="Tokyo, 3 days">
  <Columns>
    <Stat label="High" value={14} unit="°C"/>
    <Stat label="Rain" value="10%" tone="info"/>
  </Columns>
  <Table columns={["Day", "Sky", {label: "High", unit: "°C"}]}>
    <Row cells={["Mon", "Clear", 14]}/>
    <Row cells={["Tue", "Cloudy", 12]}/>
  </Table>
  <Slider bind="nights" min={1} max={7} label="Nights"/>
  <Text>About **{format(nights * 120, "currency", "USD")}** for the hotel.</Text>
  <Button tone="info" send={"Book " + nights + " nights"}>Book</Button>
</Card>
```

Pack a light jacket for the evenings.
