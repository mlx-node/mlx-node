All three take good pictures. The C3 lasts longest; the B2 is the lightest.

```ui
<Card title="Three small cameras">
  <Table columns={["Camera", {label: "Price", unit: "$"}, {label: "Weight", unit: "g"}, "Shots per charge"]}>
    <Row cells={["A1", 499, 320, 410]}/>
    <Row cells={["B2", 649, 290, 520]}/>
    <Row cells={["C3", 799, 350, 610]}/>
  </Table>
  <Chart kind="bar" title="Shots per charge" labels={["A1", "B2", "C3"]} series={[{name: "Shots", values: [410, 520, 610]}]}/>
  <Choice prompt="Which one do you want to know more about?">
    <Option send="Tell me more about the A1.">A1</Option>
    <Option send="Tell me more about the B2.">B2</Option>
    <Option send="Tell me more about the C3.">C3</Option>
  </Choice>
</Card>
```
