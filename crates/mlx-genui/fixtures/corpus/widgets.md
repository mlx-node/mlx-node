A few more parts.

```ui
<Stack direction="vertical" gap="s" align="center">
  <Heading>Release *notes*</Heading>
  <Diff before="The quick brown fox jumps" after="The quick red fox leaps high"/>
  <Chart kind="bars" labels={["Q1", "Q2", "Q3", "Q4"]} series={[{name: "Sales", values: [3, 5]}, {name: "Cost", values: [1, 2, 2, 3]}]} unit="k" stacked/>
  <Progress value={140} label="Over"/>
  <Tabs>
    <Tab label="One"><Text>First tab with `code` and [a link](https://example.com).</Text></Tab>
    <Tab label="Two">Plain text in a tab.</Tab>
  </Tabs>
  <Callout title="Only a title"/>
  <Badge tone="warning">Beta</Badge>
  <KeyValue>
    <Item label="Version">0.0.38</Item>
    <Item label="Size" value="12 MB"/>
  </KeyValue>
  <Toggle bind="dark" label="Dark mode"/>
  <Select bind="size" options={["S", "M", "L"]} label="Size"/>
  <Segmented bind="plan" options={[{label: "Free", value: 0}, {label: "Pro", value: 1}]}/>
  <Input bind="name" label="Name" placeholder="Your name"/>
  <Text when={dark}>Dark mode is on for {name || "you"}, size {size}, plan {plan}.</Text>
  <Text key="a/b%">Keyed</Text>
  <Text key="a/b%">Same key</Text>
</Stack>
```
