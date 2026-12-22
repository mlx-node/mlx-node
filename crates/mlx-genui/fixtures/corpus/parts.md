Here is the trip in one place. First the days and the money.

```ui
<Card title="Kyoto in May" subtitle="5 nights for two">
  <Timeline>
    <Event time="09:00" title="Land at Kansai" tone="success">Take the **Haruka** train to Kyoto, 75 minutes.</Event>
    <Event time="13:00" title="Lunch at Nishiki market"/>
    <Event time="Day 2" title="Fushimi Inari" tone="info">Go before 8:00. The path is quiet then.</Event>
    <Event time="Day 5" title="Rain in the forecast" tone="warning">Keep the museum for this day.</Event>
  </Timeline>
  <Flow title="Where the money goes" unit="$" links={[
    ["Savings", "Trip", 1800], ["Gift", "Trip", 400],
    ["Trip", "Flights", 980], ["Trip", "Hotel", 720], ["Trip", "Food", 500],
    {from: "Food", to: "Restaurants", value: 360}, {from: "Food", to: "Markets", value: 140}
  ]}/>
  <Chart kind="share" title="Cost by part" labels={["Flights", "Hotel", "Food"]} series={[{name: "Cost", values: [980, 720, 500]}]} unit="$"/>
</Card>
```

Two hotels are left. Sora is close to everything, Mori is quiet.

```ui
<Card title="Sora or Mori">
  <Chart kind="radar" title="Scores out of 10" labels={["Location", "Rooms", "Food", "Quiet", "Price"]} series={[{name: "Sora", values: [9, 7, 8, 5, 6]}, {name: "Mori", values: [6, 8, 7, 9, 8]}]} max={10}/>
  <Columns>
    <Rating label="Sora, 1,204 reviews" value={4.3}/>
    <Stat label="Sora, a night" value={144} unit="$" delta="+12" trend={[118, 121, 119, 126, 132, 129, 138, 144]}/>
  </Columns>
  <Chart kind="funnel" title="How the list got short" labels={["Hotels in Kyoto", "Two beds", "Under $150", "Free in May"]} series={[{name: "Hotels", values: [412, 168, 61, 14]}]}/>
  <Rings title="A day on foot">
    <Ring label="Steps" value={11840} max={10000} unit="steps"/>
    <Ring label="Distance" value={6.2} max={8} unit="km"/>
    <Ring label="Active" value={48} max={60} unit="min"/>
  </Rings>
</Card>
```

Pick your days here.

```ui
<State start="2027-05-03" end="" arrive="15:10" passport={true}/>
<Card title="Your plan">
  <Columns>
    <DateField bind="start" label="First day" min="2027-05-01" max="2027-05-31"/>
    <DateField bind="end" label="Last day" min={start}/>
    <TimeField bind="arrive" label="Check-in" step={15}/>
  </Columns>
  <Stat label="Nights" value={days(start, end)}/>
  <Text>You land on {format(start, "weekday")}, {format(start, "date")}. Cancel for free until {format(addDays(start, -7), "date")}.</Text>
  <Details label="What to pack" open>
    <Check bind="passport" label="Passport"/>
    <Check bind="adapter" label="Power adapter"/>
    <Check bind="shoes" label="Walking shoes"/>
  </Details>
  <Rating bind="stars" label="How is this plan?"/>
  <Button tone="info" send={"Book Kyoto from " + start + " to " + end + ", check-in at " + arrive + "."}>Book it</Button>
</Card>
```
