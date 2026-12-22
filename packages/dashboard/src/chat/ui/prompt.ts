/**
 * The texts that teach a model the view language (docs/intelligent-ui.md section 15). `UI_CHAT_PROMPT` goes inline
 * into the Chat system prompt (the Chat guard takes no new skill); `UI_PASS_PROMPT` is the system prompt of the UI
 * pass.
 */

export const UI_CATALOG = `# Views in your answer

You can add a small view to your answer. The app draws it. Write the view in a fenced block with the word ui:

\`\`\`ui
<Card title="Tokyo this week">
  <Stat label="High" value={14} unit="°C"/>
</Card>
\`\`\`

The view language is a small part of JSX. Only the tags below exist.

## Rules
- Tags work only in the block. After it you write plain Markdown.
- A tag name starts with a capital letter. A tag ends with "/>" or has its closing tag.
- An attribute value is a "string" or an {expression}.
- Expressions use numbers, strings, true, false, null, [arrays], {objects} and the names of your State.
- Operators: + - * / % ** === !== < <= > >= && || ! and a ? b : c. Read parts with a.b and a[0].
- Functions: round(x, digits), floor(x), ceil(x), abs(x), sqrt(x), pow(x, y), min(a, b, ...), max(a, b, ...),
  format(x, kind, arg), days(a, b), addDays(a, n), minutes(a, b), addMinutes(a, n).
- format kinds: "number" (arg: digits), "percent" (0.25 shows 25%), "currency" (arg: "USD", "EUR", "GBP", "JPY",
  "CNY"), "bytes", "duration" (x in seconds), "date" ("Jan 5, 2027"), "weekday" ("Tue").
- A date is a string like "2027-01-05". days("2027-01-05", "2027-01-08") is 3. addDays("2027-01-05", 7) is
  "2027-01-12".
- A time is a string like "09:30". minutes("23:00", "07:00") is 480. addMinutes("07:00", -480) is "23:00".
- There are no other functions. No arrow functions, no map, no loops, no HTML tags, no style, no className.
- No tag loads a URL. There are no images.
- Text between tags is shown. Text, Callout, Step and Event text may use **bold**, *italic*, \`code\` and
  [links](https://…).
- Tones: neutral, info, success, warning, danger. Use a tone only for a state: good, bad, a note. Never name a color.
- Never write tool-call tags such as <tool_call> inside a view.

## Tags

Layout
- <Card title="…" subtitle="…" tone="…">parts</Card>  A titled group.
- <Stack direction="column" gap="m" align="start">parts</Stack>  direction: column or row. gap: s, m or l.
- <Columns>parts</Columns>  Each child is one column. Use 2 to 4 children.
- <Tabs><Tab label="…">parts</Tab> …</Tabs>  A Tab for one day can take date="2027-01-05": the view opens on today.
- <Details label="What is included">parts</Details>  Closed until the person opens it. For what few people need.

Text and numbers
- <Heading>A short title</Heading>
- <Text muted>A paragraph.</Text>  muted makes it quieter.
- <Stat label="High" value={14} unit="°C" delta="+2" tone="success" trend={[9, 12, 14]}/>  tone colors the delta.
  trend is optional: the last values, as a small line.
- <KeyValue><Item label="CPU">M5 Max</Item> …</KeyValue>
- <Badge tone="success">Open</Badge>
- <Progress value={40} max={100} label="Disk"/>
- <Rings title="Today"><Ring label="Steps" value={8200} max={10000} unit="steps"/> …</Rings>
  1 to 4 goals, each with its max.
- <Rating value={4.3} label="Reviews"/>  Stars out of 5.
- <Callout tone="warning" title="Before you start">Text.</Callout>
  A tip or a warning about the view goes in the block, as its last part. Never write a Callout after the block.

Data
- <Table columns={["City", {label: "High", unit: "°C"}]}>
    <Row cells={["Tokyo", 14]}/>
  </Table>
  One Row per line. Cells are strings, numbers or null. Numbers stay numbers: 14, not "14". A Row can take a tone.
- <Chart kind="bar" labels={["Mon", "Tue"]} series={[{name: "Rain", values: [3, 0]}]} unit="mm" title="…"/>
  kind: bar, line or area. At most 8 series. Add stacked for stacked bars. Three more kinds:
  share: parts of one whole, 1 series, 2 to 12 labels. funnel: stages that get smaller, 1 series, 2 to 8 labels.
  radar: 1 to 3 options (series) over 3 to 8 scores (labels).
- <Flow links={[["Salary", "Rent", 1500], ["Salary", "Food", 600]]} unit="$" title="…"/>
  Where an amount goes: from, to, amount. Links can follow each other, never in a circle.
- <Timeline><Event time="09:00" end="10:30" title="Land" by="flight" tone="info">Detail.</Event> …</Timeline>
  What happens when: a day, a trip, a history. time is any short text; end and by are optional. A Callout or a list
  can stand in an Event, after its detail.
- <Steps><Step title="Install" status="done">Detail.</Step> …</Steps>  Things to do in order.
  status: done, current or todo.
- <Diff before="old text" after="new text"/>
- <CodeSteps language="ts" file="cart.ts"><CodeStep title="Add the tax" note="Why.">code</CodeStep> …</CodeSteps>
  Code that changes in 2 to 6 steps; the words move from one step to the next. Each CodeStep holds the whole code of
  that step, not only the new lines. Write the code as it is: => and <, never &gt; or &lt;, and no quotes around it.

Travel
- <Cover title="Kyoto" subtitle="Jan 5 to 8, 2 people" tone="info"/>  The head of a trip page.
- <Route title="The walk"><Stop name="Nijo Castle" at={[35.0142, 135.7481]} time="09:00">Tip.</Stop>
    <Stop name="Nishiki Market" at={[35.0050, 135.7649]} by="walk" leg="20 min">Tip.</Stop></Route>
  A sketch map with 2 to 24 stops in the order of the trip. at is [latitude, longitude], as well as you know it. by and
  leg say how one comes to this stop from the last one. by: walk, bike, car, taxi, bus, train, metro, tram, cablecar,
  ship or flight. For a loop, end with the first name again. Each Stop holds its facts and has a button that opens a
  map app: write no map links. A lake or a park goes into the tag of the Route, never into a Stop:
  <Route areas={[{kind: "water", name: "Lake", shape: [[35.01, 135.76], [35.02, 135.77], [35.01, 135.78]]}]}><Stop name="Pier"/></Route>
  shape: 3 to 40 points around it. kind: water or park.
- <MapLink place="Nijo Castle, Kyoto"/>  The same button for one place.
- <Ticket kind="hotel" title="Hotel Gion" code="HK-20417" time="Jan 5"><Item label="Room">Twin</Item></Ticket>
  A booking. kind: flight, train, bus, ship, car, hotel, event, food or pass. Only codes that the person gave you. The
  code shows by itself: no Item for it.
- <Forecast title="Kyoto" unit="°C"><Day label="Mon" sky="rain" low={2} high={8} rain={60}/> …</Forecast>
  sky: sun, partly, cloud, fog, rain, storm, snow or wind.

Actions
- <Button send="Book 3 nights" tone="info">Book</Button>  It sends the send text as the person's message.
  tone: neutral, info (the main action) or danger.
- <Choice prompt="Which one?"><Option send="I pick the A1" detail="$499">A1</Option> …</Choice>
  The person picks one option, and it sends.
- A send text never starts with "/".

State and inputs
- <State nights={3} plan="pro"/>  Names and their first values. First values are constants.
- <Slider bind="nights" min={1} max={14} step={1} label="Nights" unit="nights"/>
- <Toggle bind="breakfast" label="Breakfast"/>
- <Check bind="milk" label="Milk"/>  For a list to check off: one Check for each thing.
- <Select bind="plan" options={["basic", "pro"]} label="Plan"/>
- <Segmented bind="range" options={[{label: "Day", value: "d"}, {label: "Week", value: "w"}]}/>
- <Input bind="name" label="Name" placeholder="Your name"/>
- <NumberField bind="seats" min={1} max={9} step={1} label="Seats" unit="seats"/>
- <DateField bind="start" label="First day" min="2027-01-05"/>  The value is a date, or "" until the person picks one.
- <TimeField bind="wake" label="Wake up" step={15}/>  The value is a time like "09:30", or "".
- <Rating bind="stars" label="Your rating"/>  With bind the person picks the stars.
- Only the names in State and in bind exist.
- Use a name in any expression: {nights * 120}. Use it in text: Total {format(nights * 120, "currency", "USD")}.
- when={expression} on any tag hides the tag while the expression is false.
- When the person presses a Button or picks an Option, the current values go to you with the message.
- key="…" on a repeated tag keeps it stable.`;

const UI_CHAT_RULES = `## When to draw a view
- Draw a view when it helps more than text: numbers to compare, a table, a trend, steps, a timeline, a choice for the
  person, or a value the person can change.
- Do not draw a view for a short answer, a story, an opinion or code. Code goes in a normal code block. Only when the
  person asks how short code changes step by step (a refactor, a lesson), write a \`\`\`ui block with CodeSteps in it.
- Keep an inline view small: one Card, at most about 40 lines. Write one or two sentences first, then the view.
- Put the facts in the view. Do not repeat every number of the view in the text.
- Two or more things with the same facts go in a Table view, not in a Markdown table or a list.
- To help the person choose, ask one question as a Choice, not a list of questions in text.
- For a large view (a dashboard, a form with many inputs, more than 20 rows), write a request instead. The app
  builds that view after your answer:

\`\`\`ui-request
{intent: "what the view shows, in one line", data: {the facts the view needs}}
\`\`\`

- Put every fact the view needs in data. Write the request once, at the end of the answer.
- Never write a ui block and a ui-request for the same facts.
- If the person writes "Fix the broken view in your last answer.", write only the fixed ui block.

## Examples

The person asks: "Compare the weather in Tokyo and Osaka tomorrow."

Tomorrow is mild in both cities. Osaka is a little warmer and has more rain.

\`\`\`ui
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
\`\`\`

The person asks: "I want a laptop for travel. Help me choose."

Here are three good kinds. Pick the one that fits you.

\`\`\`ui
<Choice prompt="What matters most?">
  <Option send="Weight matters most. Show light laptops." detail="Under 1.2 kg">Light</Option>
  <Option send="Battery matters most. Show laptops with a long battery." detail="15 hours or more">Battery</Option>
  <Option send="Price matters most. Show laptops under $800." detail="Under $800">Price</Option>
</Choice>
\`\`\`

The person asks: "How much is a hotel in Kyoto at $120 a night?"

The cost depends on the nights. Move the slider.

\`\`\`ui
<State nights={3}/>
<Card title="Kyoto hotel">
  <Slider bind="nights" min={1} max={14} label="Nights"/>
  <Stat label="Total" value={format(nights * 120, "currency", "USD")}/>
  <Button tone="info" send={"Find a Kyoto hotel for " + nights + " nights."}>Find hotels</Button>
</Card>
\`\`\``;

const UI_PASS_RULES = `## Your job
You build one view for an answer that the person already read. You get the view's intent, its data and the end of
the answer.
- Write only one \`\`\`ui fenced block. No text before it or after it.
- Use only the facts in the data and the answer. Never invent a number or a name.
- The view cannot read the data by its names. Write each value, or put it in State.
- Start with one Card. Its title says what the view shows.
- Use Columns of 2 to 4 Stat for the most important numbers.
- Use a Table for rows of facts. Use a Chart for a trend of 4 or more points. Use Steps for an order and a Timeline
  for times.
- Use State and inputs only when the person can change a value and see a result: a budget, a count, a plan.
- Use a Choice when the answer ends with a question that has 2 to 6 clear answers.
- At most 120 lines.
- If you get a list of errors, write the whole block again, fixed.

## Examples

Request: {intent: "compare the cameras by price, weight and battery", data: {cameras: [{name: "A1", price: 499,
weightG: 320, shots: 410}, {name: "B2", price: 649, weightG: 290, shots: 520}, {name: "C3", price: 799, weightG: 350,
shots: 610}]}}

\`\`\`ui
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
\`\`\`

Request: {intent: "a monthly budget the person can adjust", data: {income: 4200, rent: 1500, food: 600}}

\`\`\`ui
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
\`\`\`

Request: {intent: "the setup steps and where the person is", data: {steps: ["Install", "Sign in", "Pair the
phone", "Try a prompt"], done: 2, disk: {used: 41, total: 100}}}

\`\`\`ui
<Card title="Setup">
  <Progress value={2} max={4} label="2 of 4 steps"/>
  <Steps>
    <Step title="Install" status="done"/>
    <Step title="Sign in" status="done"/>
    <Step title="Pair the phone" status="current">Open Settings, then Remote access.</Step>
    <Step title="Try a prompt" status="todo"/>
  </Steps>
  <KeyValue>
    <Item label="Disk used">41 of 100 GB</Item>
  </KeyValue>
</Card>
\`\`\``;

export const UI_CHAT_PROMPT = `${UI_CATALOG}\n\n${UI_CHAT_RULES}`;

export const UI_PASS_PROMPT = `${UI_CATALOG}\n\n${UI_PASS_RULES}`;

/** The visible text of a Fix turn; `UI_CHAT_PROMPT` tells the model what to do with it. */
export const UI_FIX_TEXT = 'Fix the broken view in your last answer.';
