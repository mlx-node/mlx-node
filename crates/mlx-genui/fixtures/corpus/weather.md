Tomorrow is mild in both cities. Osaka is a little warmer and has more rain.

```ui
<Card title="Tomorrow">
  <Columns>
    <Stat label="Tokyo" value={14} unit="°C"/>
    <Stat label="Osaka" value={16} unit="°C" delta="+2" tone="info"/>
  </Columns>
  <Table columns={["City", {label: "Low", unit: "°C"}, {label: "Rain", unit: "%"}]}>
    <Row cells={["Tokyo", 6, 10]}/>
    <Row cells={["Osaka", 8, 40]}/>
  </Table>
</Card>
```
