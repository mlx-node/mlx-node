Three days in Kyoto, with the walk of the second day.

```ui
<State umbrella={false}/>
<Cover title="Kyoto in winter" subtitle="Jan 5 to 7, 2 people" tone="info"><Badge>3 days</Badge><Badge tone="warning">Cold</Badge></Cover>
<Tabs>
  <Tab label="Tue 5" date="2027-01-05">
    <Timeline>
      <Event time="09:10" end="11:25" title="Tokyo to Kyoto" by="train" tone="info">Seats on the right see **Mount Fuji**.</Event>
      <Event time="13:00" title="Walk to the market" by="foot">Slow, with food.
        <Callout tone="warning" title="Closed on Wednesday">Many stalls are shut the day after.</Callout>
        <Steps><Step title="Leave the bags" status="done"/><Step title="Lunch"/></Steps>
      </Event>
      <Event title="Hot bath">In the hotel.</Event>
    </Timeline>
    <Ticket kind="train" title="Nozomi 211" code="KX-2041" time="09:10" end="11:25"><Item label="Seats">7D, 7E</Item><Item label="Car">12</Item></Ticket>
    <Ticket kind="hotel" title="Hotel Gion" code="G/77-3" time="Jan 5 to 7"/>
  </Tab>
  <Tab label="Wed 6" date="2027-01-06" open>
    <Route title="Old town loop" areas={[{kind: "park", name: "Imperial garden", shape: [[35.017, 135.759], [35.030, 135.759], [35.030, 135.767], [35.017, 135.767]]}, {kind: "water", shape: [[35.03, 135.7715], [35.00, 135.7702], [35.00, 135.7710], [35.03, 135.7725]]}]}>
      <Stop name="Nijo Castle" at={[35.0142, 135.7481]} time="09:00" end="10:30" tone="info">
        <Text>The floor sings when you walk.</Text>
        <KeyValue><Item label="Ticket">800 yen</Item></KeyValue>
      </Stop>
      <Stop name="Nishiki Market" at={[35.0050, 135.7649]} by="walk" leg="25 min" time="11:00">Try the *tamagoyaki*.</Stop>
      <Stop name="Ginkaku-ji" at={[35.0270, 135.7982]} by="bus" leg="35 min" time="13:30" place="Ginkaku-ji temple Kyoto"/>
      <Stop name="The canal path" by="walk" leg="5 min"/>
      <Stop name="Nanzen-ji" at={[35.0114, 135.7933]} by="walk" leg="30 min" when={!umbrella}>Leave out in the rain.</Stop>
      <Stop name="Nijo Castle" by="metro" leg="15 min"/>
    </Route>
    <MapLink place="Kyoto Station"/>
    <Check bind="umbrella" label="It rains"/>
  </Tab>
  <Tab label="Thu 7" date="2027-01-07">
    <Forecast title="Kyoto" unit="°C">
      <Day label="Tue" sky="sun" low={-1} high={8}/>
      <Day label="Wed" sky="Partly cloudy" low={1} high={9} rain={20}/>
      <Day label="Thu" sky="sleet" low={-3} high={2} rain={80}/>
    </Forecast>
    <MapLink place="Fushimi Inari Taisha">Find the gates</MapLink>
  </Tab>
</Tabs>
```

```ui
<Card title="Packing"><State nights={2}/>
<Check bind="gloves" label="Gloves"/><Slider bind="nights" min={1} max={9} label="Nights"/><Text>{nights + 1} days</Text></Card>
```
