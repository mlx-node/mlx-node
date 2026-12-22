Here is your month. Change the numbers to see what is left.

```ui
<State income={4200} rent={1500} food={600} save={10}/>
<Card title="Monthly budget">
  <Columns>
    <Stat label="Left" value={format(income - rent - food - income * save / 100, "currency", "USD")}
          tone={income - rent - food - income * save / 100 < 0 ? "danger" : "success"}/>
    <Stat label="Saved" value={format(income * save / 100, "currency", "USD")}/>
  </Columns>
  <NumberField bind="rent" min={0} max={10000} step={50} label="Rent"/>
  <NumberField bind="food" min={0} max={5000} step={25} label="Food"/>
  <Slider bind="save" min={0} max={50} label="Save" unit="%"/>
  <Callout tone="warning" title="Over budget" when={income - rent - food - income * save / 100 < 0}>
    Lower the rent, the food or the savings.
  </Callout>
  <Button send={"Help me plan a budget with rent " + rent + ", food " + food + " and " + save + "% saved."}>Plan it with me</Button>
</Card>
```
