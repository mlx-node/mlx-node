This answer has a view that went wrong.

```ui
<Card title="Broken parts" tone="purple">
  <Stat label="No value"/>
  <Row cells={[1, 2]}/>
  <Weird size={3}>Inside an <b>unknown</b> tag</Weird>
  <Text>Calling <tool_call> is text, so is a < b and &amp; &copy; &#65;&#x42;</Text>
  <Table columns={["A", "B"]}>
    <Row cells={["x", 1, "extra"]}/>
    <Row cells={["y"]}/>
    <Text>dropped</Text>
  </Table>
  <Button send="/reset">Reset</Button>
  <Stack direction="horizontal" gap="xl">
    <Text muted>One {/* a comment */} two</Text>
  </Card>
  <Badge {...rest}>Spread</Badge>
  <Text>{missing + 1} and {1 +}</Text>
  </Nothing>
  <Heading>Last
```
