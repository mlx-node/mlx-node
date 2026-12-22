Here is the trip at a glance.

```ui
<Card title="Trip">
  <Columns>
    <Stat label="Days" value={5}/>
    <Stat label="Budget" value={format(1800, "currency", "USD")} delta="-5%" tone="success"/>
  </Columns>
  <Badge tone="success">Booked</Badge>
</Card>
```

Then choose how to travel between the cities.

```ui
<Choice prompt="How do you want to travel?">
  <Option send="Show me train times." detail="2 h 15 min">Train</Option>
  <Option send="Show me flights." detail="1 h 10 min">Plane</Option>
</Choice>
```

I can also compare the hotels.

```ui-request
{intent: "compare the hotels by price and distance", data: {hotels: [{name: "Sora", price: 120, km: 0.4}, {name: "Mori", price: 95, km: 1.8}]}}
```
