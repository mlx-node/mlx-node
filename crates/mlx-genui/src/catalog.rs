//! The tag table (section 5): content model, props, defaults, enums, aliases, and the props each tag sends.

use serde_json::{Map, Value};

use crate::code;
use crate::date::{parse_date, parse_time, print_time};
use crate::diff::segments;
use crate::format::{number_of, show_num, show_nums};
use crate::route::{self, Visit};
use crate::value::{MAX_STR, as_f64, cut_to, display_text, num, strict_eq, utf16_len};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tag {
    Group,
    Card,
    Stack,
    Columns,
    Heading,
    Text,
    Stat,
    KeyValue,
    Item,
    Table,
    Row,
    Chart,
    Steps,
    Step,
    Diff,
    Callout,
    Badge,
    Progress,
    Tabs,
    Tab,
    Choice,
    Option,
    Button,
    State,
    Slider,
    Toggle,
    Select,
    Segmented,
    Input,
    NumberField,
    Flow,
    Rings,
    Ring,
    Timeline,
    Event,
    Details,
    Rating,
    Check,
    DateField,
    TimeField,
    CodeSteps,
    CodeStep,
    Route,
    Stop,
    Cover,
    MapLink,
    Ticket,
    Forecast,
    Day,
}

/// What a tag holds between its start and end tags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Content {
    /// Parts: elements become nodes, stray text becomes `Text` nodes.
    Parts,
    /// Only the one child tag; anything else is dropped.
    List(Tag),
    /// The main text; elements inside are flattened into it.
    Inline,
    /// The main text, and parts after it. Text tags are flattened into the text.
    Story,
    /// The text up to the end tag as it stands, markup or not.
    Raw,
    /// Nothing; content is dropped.
    Leaf,
}

pub const TONES: [&str; 5] = ["neutral", "info", "success", "warning", "danger"];

/// Words of other UI libraries for the words of the catalog, as `plain_word` writes them.
type Aliases = [(&'static str, &'static str)];
const TONE_WORDS: &Aliases = &[
    ("default", "neutral"),
    ("muted", "neutral"),
    ("secondary", "neutral"),
    ("primary", "info"),
    ("accent", "info"),
    ("information", "info"),
    ("note", "info"),
    ("tip", "info"),
    ("positive", "success"),
    ("good", "success"),
    ("ok", "success"),
    ("warn", "warning"),
    ("caution", "warning"),
    ("error", "danger"),
    ("critical", "danger"),
    ("negative", "danger"),
    ("bad", "danger"),
    ("destructive", "danger"),
];
const STATUS_WORDS: &Aliases = &[
    ("pending", "todo"),
    ("upcoming", "todo"),
    ("planned", "todo"),
    ("next", "todo"),
    ("active", "current"),
    ("in-progress", "current"),
    ("doing", "current"),
    ("now", "current"),
    ("complete", "done"),
    ("completed", "done"),
    ("finished", "done"),
];
const GAP_WORDS: &Aliases = &[
    ("small", "s"),
    ("sm", "s"),
    ("medium", "m"),
    ("md", "m"),
    ("large", "l"),
    ("lg", "l"),
];
const ALIGN_WORDS: &Aliases = &[
    ("left", "start"),
    ("top", "start"),
    ("flex-start", "start"),
    ("middle", "center"),
    ("right", "end"),
    ("bottom", "end"),
    ("flex-end", "end"),
];
const KINDS: [&str; 6] = ["bar", "line", "area", "share", "radar", "funnel"];
const KIND_WORDS: &Aliases = &[
    ("column", "bar"),
    ("bars", "bar"),
    ("split", "share"),
    ("pie", "share"),
    ("donut", "share"),
    ("doughnut", "share"),
    ("ring", "share"),
    ("spider", "radar"),
    ("web", "radar"),
    ("polar", "radar"),
    ("pipeline", "funnel"),
];

const WAYS: [&str; 11] = [
    "walk", "bike", "car", "taxi", "bus", "train", "metro", "tram", "cablecar", "ship", "flight",
];
const WAY_WORDS: &Aliases = &[
    ("foot", "walk"),
    ("on-foot", "walk"),
    ("walking", "walk"),
    ("hike", "walk"),
    ("hiking", "walk"),
    ("cycle", "bike"),
    ("bicycle", "bike"),
    ("drive", "car"),
    ("driving", "car"),
    ("cab", "taxi"),
    ("coach", "bus"),
    ("rail", "train"),
    ("subway", "metro"),
    ("underground", "metro"),
    ("cable-car", "cablecar"),
    ("ropeway", "cablecar"),
    ("gondola", "cablecar"),
    ("boat", "ship"),
    ("ferry", "ship"),
    ("cruise", "ship"),
    ("plane", "flight"),
    ("air", "flight"),
    ("fly", "flight"),
    // An answer in Chinese has these now and then.
    ("步行", "walk"),
    ("徒步", "walk"),
    ("走路", "walk"),
    ("自行车", "bike"),
    ("骑行", "bike"),
    ("自驾", "car"),
    ("汽车", "car"),
    ("出租车", "taxi"),
    ("打车", "taxi"),
    ("公交", "bus"),
    ("巴士", "bus"),
    ("大巴", "bus"),
    ("火车", "train"),
    ("电车", "train"),
    ("新干线", "train"),
    ("高铁", "train"),
    ("地铁", "metro"),
    ("有轨电车", "tram"),
    ("缆车", "cablecar"),
    ("船", "ship"),
    ("渡轮", "ship"),
    ("游船", "ship"),
    ("海贼船", "ship"),
    ("飞机", "flight"),
];
const TICKETS: [&str; 9] = [
    "pass", "flight", "train", "bus", "ship", "car", "hotel", "event", "food",
];
const TICKET_WORDS: &Aliases = &[
    ("plane", "flight"),
    ("rail", "train"),
    ("ferry", "ship"),
    ("boat", "ship"),
    ("rental", "car"),
    ("taxi", "car"),
    ("stay", "hotel"),
    ("museum", "event"),
    ("concert", "event"),
    ("show", "event"),
    ("restaurant", "food"),
    ("dinner", "food"),
    ("ticket", "pass"),
    ("other", "pass"),
];
const SKIES: [&str; 8] = [
    "sun", "partly", "cloud", "fog", "rain", "storm", "snow", "wind",
];
const SKY_WORDS: &Aliases = &[
    ("sunny", "sun"),
    ("clear", "sun"),
    ("partly-cloudy", "partly"),
    ("partly-sunny", "partly"),
    ("cloudy", "cloud"),
    ("clouds", "cloud"),
    ("overcast", "cloud"),
    ("foggy", "fog"),
    ("mist", "fog"),
    ("haze", "fog"),
    ("rainy", "rain"),
    ("showers", "rain"),
    ("drizzle", "rain"),
    ("thunder", "storm"),
    ("thunderstorm", "storm"),
    ("snowy", "snow"),
    ("sleet", "snow"),
    ("windy", "wind"),
];

/// What a map app looks for.
fn shorter(mut words: String) -> String {
    let end = words
        .char_indices()
        .nth(120)
        .map_or(words.len(), |(i, _)| i);
    words.truncate(end);
    words.trim().to_string()
}

fn plain_word(s: &str) -> String {
    s.trim().to_ascii_lowercase().replace(['_', ' '], "-")
}

/// The words of a state name, for a control with no label: `monthlyRate` and `monthly_rate` are "Monthly rate".
fn words_of_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 4);
    let mut lower = false;
    for c in name.chars() {
        if matches!(c, '_' | '-' | '$') {
            lower = false;
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            continue;
        }
        if c.is_uppercase() && lower {
            out.push(' ');
        }
        lower = c.is_lowercase() || c.is_ascii_digit();
        if out.is_empty() {
            out.extend(c.to_uppercase());
        } else {
            out.extend(c.to_lowercase());
        }
    }
    out.truncate(out.trim_end().len());
    out
}

impl Tag {
    pub fn lookup(name: &str) -> Option<Tag> {
        Some(match name {
            "Card" => Tag::Card,
            "Stack" => Tag::Stack,
            "Columns" => Tag::Columns,
            "Heading" => Tag::Heading,
            "Text" => Tag::Text,
            "Stat" => Tag::Stat,
            "KeyValue" => Tag::KeyValue,
            "Item" => Tag::Item,
            "Table" => Tag::Table,
            "Row" => Tag::Row,
            "Chart" => Tag::Chart,
            "Steps" => Tag::Steps,
            "Step" => Tag::Step,
            "Diff" => Tag::Diff,
            "Callout" => Tag::Callout,
            "Badge" => Tag::Badge,
            "Progress" => Tag::Progress,
            "Tabs" => Tag::Tabs,
            "Tab" => Tag::Tab,
            "Choice" => Tag::Choice,
            "Option" => Tag::Option,
            "Button" => Tag::Button,
            "State" => Tag::State,
            "Slider" => Tag::Slider,
            "Toggle" => Tag::Toggle,
            "Select" => Tag::Select,
            "Segmented" => Tag::Segmented,
            "Input" => Tag::Input,
            "NumberField" => Tag::NumberField,
            "Flow" | "Sankey" => Tag::Flow,
            "Rings" => Tag::Rings,
            "Ring" => Tag::Ring,
            "Timeline" => Tag::Timeline,
            "Event" => Tag::Event,
            "Details" | "Accordion" | "Collapsible" => Tag::Details,
            "Rating" | "Stars" => Tag::Rating,
            "Check" | "Checkbox" => Tag::Check,
            "DateField" | "DatePicker" => Tag::DateField,
            "TimeField" | "TimePicker" => Tag::TimeField,
            "CodeSteps" | "CodeMagicMove" | "MagicMove" => Tag::CodeSteps,
            "CodeStep" => Tag::CodeStep,
            "Route" | "RouteMap" | "Map" => Tag::Route,
            "Stop" => Tag::Stop,
            "Cover" | "Hero" | "Banner" => Tag::Cover,
            "MapLink" | "OpenInMaps" => Tag::MapLink,
            "Ticket" | "Voucher" | "BoardingPass" => Tag::Ticket,
            "Forecast" | "Weather" => Tag::Forecast,
            "Day" => Tag::Day,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Tag::Group => "Group",
            Tag::Card => "Card",
            Tag::Stack => "Stack",
            Tag::Columns => "Columns",
            Tag::Heading => "Heading",
            Tag::Text => "Text",
            Tag::Stat => "Stat",
            Tag::KeyValue => "KeyValue",
            Tag::Item => "Item",
            Tag::Table => "Table",
            Tag::Row => "Row",
            Tag::Chart => "Chart",
            Tag::Steps => "Steps",
            Tag::Step => "Step",
            Tag::Diff => "Diff",
            Tag::Callout => "Callout",
            Tag::Badge => "Badge",
            Tag::Progress => "Progress",
            Tag::Tabs => "Tabs",
            Tag::Tab => "Tab",
            Tag::Choice => "Choice",
            Tag::Option => "Option",
            Tag::Button => "Button",
            Tag::State => "State",
            Tag::Slider => "Slider",
            Tag::Toggle => "Toggle",
            Tag::Select => "Select",
            Tag::Segmented => "Segmented",
            Tag::Input => "Input",
            Tag::NumberField => "NumberField",
            Tag::Flow => "Flow",
            Tag::Rings => "Rings",
            Tag::Ring => "Ring",
            Tag::Timeline => "Timeline",
            Tag::Event => "Event",
            Tag::Details => "Details",
            Tag::Rating => "Rating",
            Tag::Check => "Check",
            Tag::DateField => "DateField",
            Tag::TimeField => "TimeField",
            Tag::CodeSteps => "CodeSteps",
            Tag::CodeStep => "CodeStep",
            Tag::Route => "Route",
            Tag::Stop => "Stop",
            Tag::Cover => "Cover",
            Tag::MapLink => "MapLink",
            Tag::Ticket => "Ticket",
            Tag::Forecast => "Forecast",
            Tag::Day => "Day",
        }
    }

    pub fn content(self) -> Content {
        match self {
            Tag::Group
            | Tag::Card
            | Tag::Stack
            | Tag::Columns
            | Tag::Tab
            | Tag::Details
            | Tag::Stop
            | Tag::Cover => Content::Parts,
            Tag::Route => Content::List(Tag::Stop),
            Tag::Ticket => Content::List(Tag::Item),
            Tag::Forecast => Content::List(Tag::Day),
            Tag::Event => Content::Story,
            Tag::KeyValue => Content::List(Tag::Item),
            Tag::Table => Content::List(Tag::Row),
            Tag::Steps => Content::List(Tag::Step),
            Tag::Tabs => Content::List(Tag::Tab),
            Tag::Choice => Content::List(Tag::Option),
            Tag::Rings => Content::List(Tag::Ring),
            Tag::Timeline => Content::List(Tag::Event),
            Tag::CodeSteps => Content::List(Tag::CodeStep),
            Tag::CodeStep => Content::Raw,
            Tag::Heading
            | Tag::Text
            | Tag::Item
            | Tag::Step
            | Tag::Callout
            | Tag::Badge
            | Tag::MapLink
            | Tag::Option
            | Tag::Button => Content::Inline,
            Tag::Stat
            | Tag::Row
            | Tag::Chart
            | Tag::Diff
            | Tag::Progress
            | Tag::State
            | Tag::Slider
            | Tag::Toggle
            | Tag::Select
            | Tag::Segmented
            | Tag::Input
            | Tag::NumberField
            | Tag::Flow
            | Tag::Ring
            | Tag::Rating
            | Tag::Check
            | Tag::DateField
            | Tag::TimeField
            | Tag::Day => Content::Leaf,
        }
    }

    /// The parent a child-only tag needs. Outside it the tag is a `Group`.
    pub fn parent(self) -> Option<Tag> {
        match self {
            Tag::Item => Some(Tag::KeyValue),
            Tag::Row => Some(Tag::Table),
            Tag::Step => Some(Tag::Steps),
            Tag::Tab => Some(Tag::Tabs),
            Tag::Option => Some(Tag::Choice),
            Tag::Ring => Some(Tag::Rings),
            Tag::Event => Some(Tag::Timeline),
            Tag::CodeStep => Some(Tag::CodeSteps),
            Tag::Stop => Some(Tag::Route),
            Tag::Day => Some(Tag::Forecast),
            _ => None,
        }
    }

    /// How many of a child-only tag its parent draws.
    pub fn most(self) -> Option<usize> {
        match self {
            Tag::Ring => Some(4),
            Tag::Event => Some(50),
            Tag::CodeStep => Some(12),
            Tag::Stop => Some(route::MAX_STOPS),
            Tag::Day => Some(14),
            _ => None,
        }
    }

    /// Inline tags whose text keeps its inline Markdown.
    pub fn marks(self) -> bool {
        matches!(self, Tag::Text | Tag::Callout | Tag::Step | Tag::Event)
    }

    /// The tags that a `bind` belongs to. A `Rating` with none only shows its value.
    pub fn is_control(self) -> bool {
        matches!(
            self,
            Tag::Slider
                | Tag::Toggle
                | Tag::Select
                | Tag::Segmented
                | Tag::Input
                | Tag::NumberField
                | Tag::Rating
                | Tag::Check
                | Tag::DateField
                | Tag::TimeField
        )
    }

    /// Nodes with `kids` in what they send.
    pub fn has_kids(self) -> bool {
        matches!(
            self.content(),
            Content::Parts | Content::List(_) | Content::Story
        )
    }

    /// The text of the node is its main text.
    pub fn has_text(self) -> bool {
        matches!(self.content(), Content::Inline | Content::Story)
    }

    /// A tag that draws as a part inside a `Content::Story`.
    pub fn stands_in_story(self) -> bool {
        self.parent().is_none()
            && !matches!(self, Tag::Group | Tag::Text | Tag::Heading | Tag::State)
    }

    fn fallback(self) -> Option<&'static str> {
        match self {
            Tag::Heading | Tag::Text | Tag::Callout | Tag::Badge => Some("text"),
            Tag::Item => Some("value"),
            Tag::Option | Tag::Button | Tag::MapLink => Some("label"),
            _ => None,
        }
    }
}

/// One error found while resolving props: byte offset in the fence body, code, message.
#[derive(Clone, Debug, PartialEq)]
pub struct PropError {
    pub at: u32,
    pub code: &'static str,
    pub message: String,
}

/// An attribute value after evaluation, with its offset in the body.
pub struct AttrValue<'a> {
    pub name: &'a str,
    pub value: &'a Value,
    pub at: u32,
}

/// What the parent and the children say, for the tags that need it.
#[derive(Default)]
pub struct Context {
    /// A `Row`: the column count of its `Table`.
    pub columns: Option<usize>,
    /// A `Table`: per column, whether every non-null cell of its rows is a number (and one is).
    pub numeric: Vec<bool>,
    /// A `Route`: its stops that draw.
    pub visits: Vec<Visit>,
    /// A `Route`: the areas that stand in its stops.
    pub areas: Vec<Value>,
    /// The first child of its parent.
    pub first: bool,
    /// The count of child nodes of the list tag (`Item` in `KeyValue`, …).
    pub items: usize,
    /// Stray text, and an inline tag whose text has an expression in it: with no text now, the part is blank, not broken.
    pub live_text: bool,
}

pub enum Resolved {
    Node {
        props: Map<String, Value>,
        text: Option<String>,
    },
    Broken(String),
    /// Its text comes from an expression that gives none now: `{over && "Over budget"}`. It is hidden.
    Blank,
}

struct Reader<'a, 'b> {
    tag: Tag,
    attrs: &'a [AttrValue<'a>],
    errors: &'b mut Vec<PropError>,
    at: u32,
}

impl<'a> Reader<'a, '_> {
    fn find(&self, name: &str) -> Option<&'a AttrValue<'a>> {
        self.attrs.iter().rev().find(|a| a.name == name)
    }

    fn bad(&mut self, at: u32, message: String) {
        self.errors.push(PropError {
            at,
            code: "prop",
            message,
        });
    }

    fn present(&self, name: &str) -> bool {
        self.find(name).is_some_and(|a| !a.value.is_null())
    }

    /// A text prop: a string, or a number printed.
    fn string(&mut self, name: &str) -> Option<String> {
        let a = self.find(name)?;
        let (value, at) = (a.value, a.at);
        match value {
            Value::String(s) => {
                let mut s = s.clone();
                cut_to(&mut s, MAX_STR);
                Some(s)
            }
            Value::Number(n) => Some(show_num(n.as_f64().unwrap_or(0.0))),
            Value::Null => None,
            _ => {
                let tag = self.tag.name();
                self.bad(at, format!("{tag} {name} must be text"));
                None
            }
        }
    }

    fn unit(&mut self) -> Option<String> {
        self.string("unit").map(|unit| unit.trim().to_string())
    }

    /// A text prop that shows as plain words.
    fn words(&mut self, name: &str) -> Option<String> {
        self.string(name).map(plain)
    }

    /// The first of these text props that says something.
    fn first(&mut self, names: &[&str]) -> Option<String> {
        names
            .iter()
            .find_map(|name| self.words(name).filter(|w| !w.trim().is_empty()))
    }

    /// A number prop: a number, or a numeric string.
    fn number(&mut self, name: &str) -> Option<f64> {
        let a = self.find(name)?;
        let (value, at) = (a.value, a.at);
        match value {
            Value::Null => None,
            v => match number_of(v) {
                Some(x) => Some(x),
                None => {
                    let tag = self.tag.name();
                    self.bad(at, format!("{tag} {name} must be a number"));
                    None
                }
            },
        }
    }

    /// A number or a string, kept as given (a numeric string stays a string).
    fn number_or_string(&mut self, name: &str) -> Option<Value> {
        let a = self.find(name)?;
        let (value, at) = (a.value, a.at);
        match value {
            Value::Number(_) => Some(value.clone()),
            Value::String(s) => {
                let mut s = s.clone();
                cut_to(&mut s, MAX_STR);
                Some(Value::String(plain(s)))
            }
            Value::Null => None,
            _ => {
                let tag = self.tag.name();
                self.bad(at, format!("{tag} {name} must be a number or text"));
                None
            }
        }
    }

    fn boolean(&mut self, name: &str, default: bool) -> bool {
        let Some(a) = self.find(name) else {
            return default;
        };
        let (value, at) = (a.value, a.at);
        match value {
            Value::Bool(b) => *b,
            Value::Null => default,
            _ => {
                let tag = self.tag.name();
                self.bad(at, format!("{tag} {name} must be true or false"));
                default
            }
        }
    }

    /// An enum prop: one of `allowed` (with aliases as `(alias, value)`), else the default.
    fn choice(
        &mut self,
        name: &str,
        allowed: &[&'static str],
        aliases: &Aliases,
        default: &'static str,
    ) -> &'static str {
        let Some(a) = self.find(name) else {
            return default;
        };
        let (value, at) = (a.value, a.at);
        if let Value::String(s) = value {
            let word = plain_word(s);
            if let Some(hit) = allowed.iter().find(|x| **x == word) {
                return hit;
            }
            if let Some((_, hit)) = aliases.iter().find(|(alias, _)| *alias == word) {
                return hit;
            }
        }
        if !value.is_null() {
            let tag = self.tag.name();
            self.bad(
                at,
                format!("{tag} {name} must be one of {}", allowed.join(", ")),
            );
        }
        default
    }

    fn tone(&mut self, default: &'static str) -> &'static str {
        self.choice("tone", &TONES, TONE_WORDS, default)
    }

    /// As `choice`, but a word that is not known is left out with no error.
    fn quiet_choice(
        &mut self,
        name: &str,
        allowed: &[&'static str],
        aliases: &Aliases,
    ) -> Option<String> {
        let word = plain_word(self.find(name)?.value.as_str()?);
        let hit = allowed.iter().find(|x| **x == word).copied();
        hit.or_else(|| aliases.iter().find(|(a, _)| *a == word).map(|(_, x)| *x))
            .map(str::to_string)
    }

    /// How one gets there.
    fn by(&mut self) -> Option<String> {
        self.quiet_choice("by", &WAYS, WAY_WORDS)
    }

    /// `time`, and `end` after it: "09:00–11:00".
    fn time_span(&mut self) -> Option<String> {
        match (self.first(&["time"]), self.first(&["end"])) {
            (Some(time), Some(end)) => Some(format!("{time}\u{2013}{end}")),
            (time, end) => time.or(end),
        }
    }

    /// A day of the calendar as "2027-03-05". Anything else is an error.
    fn day(&mut self, name: &str) -> Option<String> {
        let day = self.first(&[name])?;
        if parse_date(day.trim()).is_some() {
            return Some(day.trim().to_string());
        }
        let at = self.find(name)?.at;
        let tag = self.tag.name();
        self.bad(at, format!("{tag} {name} must be a date like 2027-03-05"));
        None
    }

    /// Given, but `null`: an expression that has no value now, such as a division by 0.
    fn is_null(&self, name: &str) -> bool {
        self.find(name).is_some_and(|a| a.value.is_null())
    }

    /// `value` against a `max`: one that has no value now is 0.
    fn amount(&mut self) -> Option<f64> {
        if self.is_null("value") {
            return Some(0.0);
        }
        self.number("value")
    }

    /// `value` of a part that shows a dash for one that has no value now: `Some(Null)`.
    fn amount_or_null(&mut self, fix: impl Fn(f64) -> f64) -> Option<Value> {
        if self.is_null("value") {
            return Some(Value::Null);
        }
        self.number("value").map(|x| num(fix(x)))
    }

    /// The `max` of a `value`: above 0, else 100.
    fn whole(&mut self) -> f64 {
        let max = self.number("max").unwrap_or(100.0);
        if max > 0.0 {
            return max;
        }
        self.above_0("max");
        100.0
    }

    fn above_0(&mut self, name: &str) {
        if let Some(a) = self.find(name) {
            let (at, tag) = (a.at, self.tag.name());
            self.bad(at, format!("{tag} {name} must be above 0"));
        }
    }

    fn required(&mut self, what: &str) -> Resolved {
        let tag = self.tag.name();
        let reason = format!("{tag} needs {what}");
        self.errors.push(PropError {
            at: self.at,
            code: "required",
            message: reason.clone(),
        });
        Resolved::Broken(reason)
    }
}

fn put(props: &mut Map<String, Value>, name: &str, value: Option<String>) {
    if let Some(v) = value {
        props.insert(name.to_string(), Value::String(v));
    }
}

fn put_str(props: &mut Map<String, Value>, name: &str, value: &str) {
    props.insert(name.to_string(), Value::String(value.to_string()));
}

/// Resolve a node's props and text. `text` is the children's text for inline tags (`None` for others); `closed`
/// says whether the element has ended, so its children are known.
pub fn resolve(
    tag: Tag,
    attrs: &[AttrValue<'_>],
    text: Option<String>,
    closed: bool,
    ctx: &Context,
    at: u32,
    errors: &mut Vec<PropError>,
) -> Resolved {
    let mut r = Reader {
        tag,
        attrs,
        errors,
        at,
    };
    let mut props = Map::new();
    let mut text = text.map(|t| {
        if tag.content() == Content::Raw {
            t
        } else if tag.marks() {
            images_to_alt(&t)
        } else {
            strip_marks(&t)
        }
    });
    if tag.has_text() && text.as_deref().is_none_or(str::is_empty) {
        let given = tag.fallback().and_then(|prop| match r.find(prop)?.value {
            Value::Bool(b) if tag == Tag::Item => Some(if *b { "Yes" } else { "No" }.into()),
            _ => r.string(prop),
        });
        if let Some(t) = given {
            text = Some(if tag.marks() {
                images_to_alt(&t)
            } else {
                strip_marks(&t)
            });
        }
        if text.is_none() {
            text = Some(String::new());
        }
    }
    let empty = text.as_deref().is_none_or(|t| t.trim().is_empty());
    let needs_text = match tag {
        Tag::Heading | Tag::Text | Tag::Badge | Tag::Option | Tag::Button => true,
        Tag::Callout => !r
            .find("title")
            .is_some_and(|a| a.value.as_str().is_none_or(|t| !t.trim().is_empty())),
        _ => false,
    };
    if empty && needs_text && ctx.live_text {
        return Resolved::Blank;
    }
    match tag {
        Tag::Group
        | Tag::Columns
        | Tag::KeyValue
        | Tag::Steps
        | Tag::Timeline
        | Tag::Tabs
        | Tag::State => {}
        Tag::Card => {
            put(&mut props, "title", r.words("title"));
            put(&mut props, "subtitle", r.words("subtitle"));
            put_str(&mut props, "tone", r.tone("neutral"));
        }
        Tag::Stack => {
            let d = r.choice(
                "direction",
                &["column", "row"],
                &[("horizontal", "row"), ("vertical", "column")],
                "column",
            );
            let g = r.choice("gap", &["s", "m", "l"], GAP_WORDS, "m");
            let a = r.choice("align", &["start", "center", "end"], ALIGN_WORDS, "start");
            put_str(&mut props, "direction", d);
            put_str(&mut props, "gap", g);
            put_str(&mut props, "align", a);
        }
        Tag::Heading | Tag::Badge => {
            if tag == Tag::Badge {
                put_str(&mut props, "tone", r.tone("neutral"));
            }
            if closed && empty {
                return r.required("text");
            }
        }
        Tag::Text => {
            let muted = r.boolean("muted", false);
            props.insert("muted".into(), Value::Bool(muted));
            if closed && empty {
                return r.required("text");
            }
        }
        Tag::Stat => {
            let label = r.words("label");
            let value = if r.is_null("value") {
                Some(Value::String("—".into()))
            } else {
                r.number_or_string("value")
            };
            let unit = r.unit();
            let delta = r.number_or_string("delta");
            let tone = r.tone("neutral");
            let trend = stat_trend(&mut r);
            let Some(label) = label else {
                return r.required("a label");
            };
            let Some(value) = value else {
                return r.required("a value");
            };
            props.insert("label".into(), Value::String(label));
            props.insert("value".into(), value);
            put(&mut props, "unit", unit);
            if let Some(delta) = delta {
                props.insert("delta".into(), delta);
            }
            put_str(&mut props, "tone", tone);
            if let Some(trend) = trend {
                props.insert("trend".into(), Value::Array(trend));
            }
        }
        Tag::Item => {
            let Some(label) = r.words("label") else {
                return r.required("a label");
            };
            props.insert("label".into(), Value::String(label));
        }
        Tag::Table => {
            let sort = r.boolean("sort", true);
            let Some(columns) = table_columns(&mut r, &ctx.numeric) else {
                return r.required("columns");
            };
            props.insert("columns".into(), Value::Array(columns));
            props.insert("sort".into(), Value::Bool(sort));
        }
        Tag::Row => {
            let Some(a) = r.find("cells") else {
                return r.required("cells");
            };
            let (value, at) = (a.value, a.at);
            let Value::Array(items) = value else {
                r.bad(at, "Row cells must be an array".into());
                return r.required("cells");
            };
            let mut cells: Vec<Value> = Vec::with_capacity(items.len());
            for item in items {
                cells.push(match item {
                    Value::String(s) => Value::String(plain(s.clone())),
                    Value::Number(_) | Value::Null => item.clone(),
                    Value::Bool(b) => Value::String(if *b { "Yes" } else { "No" }.into()),
                    _ => {
                        r.bad(
                            at,
                            "a Row cell is text, a number, true, false or null".into(),
                        );
                        Value::Null
                    }
                });
            }
            if let Some(n) = ctx.columns {
                cells.resize(n, Value::Null);
            }
            props.insert("cells".into(), Value::Array(cells));
            if r.present("tone") {
                put_str(&mut props, "tone", r.tone("neutral"));
            }
        }
        Tag::Chart => {
            if !r.present("kind") {
                return r.required("a kind");
            }
            let asked = r.choice("kind", &KINDS, KIND_WORDS, "bar");
            let Some(labels) = chart_labels(&mut r) else {
                return r.required("labels");
            };
            let Some(series) = chart_series(&mut r, labels.len()) else {
                return r.required("series");
            };
            let kind = chart_kind(&mut r, asked, series.len(), labels.len());
            let split = asked == "share" && series.len() > 1;
            let max = (kind == "radar").then(|| radar_max(&mut r, &series));
            put_str(&mut props, "kind", kind);
            props.insert(
                "labels".into(),
                Value::Array(labels.into_iter().map(Value::String).collect()),
            );
            props.insert("series".into(), Value::Array(series));
            put(&mut props, "unit", r.unit());
            if let Some(max) = max {
                props.insert("max".into(), num(max));
            }
            if matches!(kind, "bar" | "line" | "area") {
                let stacked = split || r.boolean("stacked", false);
                props.insert("stacked".into(), Value::Bool(stacked));
            }
            put(&mut props, "title", r.words("title"));
        }
        Tag::Step => {
            let Some(title) = r.words("title") else {
                return r.required("a title");
            };
            let status = r.choice("status", &["todo", "current", "done"], STATUS_WORDS, "todo");
            props.insert("title".into(), Value::String(title));
            put_str(&mut props, "status", status);
        }
        Tag::Diff => {
            let before = r.string("before");
            let after = r.string("after");
            let Some(before) = before else {
                return r.required("before");
            };
            let Some(after) = after else {
                return r.required("after");
            };
            let segs = segments(&before, &after)
                .into_iter()
                .map(|(op, text)| {
                    let mut m = Map::new();
                    put_str(&mut m, "op", op.name());
                    m.insert("text".into(), Value::String(text));
                    Value::Object(m)
                })
                .collect();
            props.insert("segments".into(), Value::Array(segs));
        }
        Tag::CodeSteps => {
            let file = r.first(&["file", "filename"]);
            let language = r
                .first(&["language", "lang"])
                .map(|l| plain_word(&l).trim_start_matches('.').to_string())
                .filter(|l| !l.is_empty())
                .or_else(|| code::language_of(file.as_deref()?));
            put(&mut props, "language", language);
            put(&mut props, "file", file);
        }
        Tag::CodeStep => {
            let given = r.string("code").filter(|_| empty);
            let raw = given.or_else(|| text.take()).unwrap_or_default();
            let (code, cut) = code::within_limits(code::clean(&raw, closed));
            if closed && code.is_empty() {
                return r.required("code");
            }
            if cut && closed {
                r.errors.push(PropError {
                    at: r.at,
                    code: "limit",
                    message: "a CodeStep has more than 200 lines or 8 KiB; the rest is not drawn"
                        .into(),
                });
            }
            put(&mut props, "title", r.first(&["title"]));
            put(&mut props, "note", r.first(&["note", "description"]));
            put(&mut props, "file", r.first(&["file", "filename"]));
            if !closed {
                props.insert("partial".into(), Value::Bool(true));
            }
            // Only the first step is drawn before it ends.
            let shown = closed || ctx.first;
            put_str(&mut props, "code", if shown { &code } else { "" });
        }
        Tag::Callout => {
            put_str(&mut props, "tone", r.tone("info"));
            let title = r.words("title");
            let has_title = title.as_deref().is_some_and(|t| !t.trim().is_empty());
            put(&mut props, "title", title);
            if closed && empty && !has_title {
                return r.required("text or a title");
            }
        }
        Tag::Progress => {
            let Some(value) = r.amount() else {
                return r.required("a value");
            };
            let max = r.whole();
            props.insert("value".into(), num(value.clamp(0.0, max)));
            props.insert("max".into(), num(max));
            put(&mut props, "label", r.words("label"));
        }
        Tag::Flow => {
            let Some((nodes, links)) = flow(&mut r) else {
                return r.required("links");
            };
            put(&mut props, "title", r.words("title"));
            put(&mut props, "unit", r.unit());
            props.insert("nodes".into(), Value::Array(nodes));
            props.insert("links".into(), Value::Array(links));
        }
        Tag::Rings => {
            put(&mut props, "title", r.words("title"));
        }
        Tag::Ring => {
            let Some(label) = r.words("label") else {
                return r.required("a label");
            };
            let Some(value) = r.amount_or_null(|x| x.max(0.0)) else {
                return r.required("a value");
            };
            let max = r.whole();
            props.insert("label".into(), Value::String(label));
            props.insert("value".into(), value);
            props.insert("max".into(), num(max));
            put(&mut props, "unit", r.unit());
        }
        Tag::Event => {
            let Some(title) = r.words("title") else {
                return r.required("a title");
            };
            props.insert("title".into(), Value::String(title));
            put(&mut props, "time", r.time_span());
            put(&mut props, "by", r.by());
            put_str(&mut props, "tone", r.tone("neutral"));
        }
        Tag::Details => {
            let Some(label) = r.words("label").or_else(|| r.words("title")) else {
                return r.required("a label");
            };
            let open = r.boolean("open", false);
            props.insert("label".into(), Value::String(label));
            props.insert("open".into(), Value::Bool(open));
        }
        Tag::Rating if bind_name(attrs).is_none() => {
            bind_error(&mut r);
            let max = rating_max(&mut r);
            let Some(value) = r.amount_or_null(|x| x.clamp(0.0, max)) else {
                return r.required("a value or a bind");
            };
            props.insert("value".into(), value);
            props.insert("max".into(), num(max));
            put(&mut props, "label", r.words("label"));
        }
        Tag::Tab => {
            let Some(label) = r.words("label") else {
                return r.required("a label");
            };
            props.insert("label".into(), Value::String(label));
            put(&mut props, "date", r.day("date"));
            if r.boolean("open", false) {
                props.insert("open".into(), Value::Bool(true));
            }
        }
        Tag::Route => {
            put(&mut props, "title", r.words("title"));
            let own = r.find("areas").or_else(|| r.find("area")).map(|a| a.value);
            let areas: Vec<&Value> = own.into_iter().chain(&ctx.areas).collect();
            route::draw(&ctx.visits, &areas, &mut props);
        }
        Tag::Stop => {
            let Some(name) = r.first(&["name", "title", "label"]) else {
                return r.required("a name");
            };
            if let Some(a) = r.find("at")
                && !a.value.is_null()
                && route::position(a.value).is_none()
            {
                r.bad(a.at, "Stop at must be [latitude, longitude]".into());
            }
            let find = r.first(&["place"]).unwrap_or_else(|| name.clone());
            props.insert("name".into(), Value::String(name));
            put(&mut props, "time", r.time_span());
            put(&mut props, "by", r.by());
            put(&mut props, "leg", r.first(&["leg"]));
            put_str(&mut props, "tone", r.tone("neutral"));
            put_str(&mut props, "find", &shorter(find));
        }
        Tag::Cover => {
            let Some(title) = r.first(&["title"]) else {
                return r.required("a title");
            };
            props.insert("title".into(), Value::String(title));
            put(&mut props, "subtitle", r.first(&["subtitle"]));
            put_str(&mut props, "tone", r.tone("neutral"));
        }
        Tag::MapLink => {
            let Some(find) = r
                .first(&["place", "query", "name"])
                .or_else(|| text.take().filter(|t| !t.trim().is_empty()))
            else {
                return if closed {
                    r.required("a place")
                } else {
                    Resolved::Blank
                };
            };
            put_str(&mut props, "find", &shorter(find));
        }
        Tag::Ticket => {
            let Some(title) = r.first(&["title", "name"]) else {
                return r.required("a title");
            };
            let kind = r.choice("kind", &TICKETS, TICKET_WORDS, "pass");
            put_str(&mut props, "kind", kind);
            props.insert("title".into(), Value::String(title));
            let code = r.first(&["code"]);
            // A number is written as an amount, with a comma after each thousand. A booking code is no amount.
            let is_number = matches!(r.find("code").map(|a| a.value), Some(Value::Number(_)));
            let code = code.map(|c| if is_number { c.replace(',', "") } else { c });
            put(&mut props, "code", code);
            put(&mut props, "time", r.time_span());
        }
        Tag::Forecast => {
            put(&mut props, "title", r.words("title"));
            put(&mut props, "unit", r.unit());
        }
        Tag::Day => {
            let Some(label) = r.first(&["label", "date"]) else {
                return r.required("a label");
            };
            props.insert("label".into(), Value::String(label));
            put(&mut props, "sky", r.quiet_choice("sky", &SKIES, SKY_WORDS));
            for name in ["low", "high"] {
                if let Some(x) = r.number(name) {
                    props.insert(name.into(), num(x));
                }
            }
            if let Some(x) = r.number("rain") {
                props.insert("rain".into(), num(x.clamp(0.0, 100.0)));
            }
        }
        Tag::Choice => {
            put(&mut props, "prompt", r.words("prompt"));
        }
        Tag::Option | Tag::Button => {
            if tag == Tag::Button {
                let tone = r.tone("neutral");
                let tone = if matches!(tone, "info" | "danger") {
                    tone
                } else {
                    "neutral"
                };
                put_str(&mut props, "tone", tone);
            } else {
                put(&mut props, "detail", r.words("detail"));
            }
            if closed && empty {
                return r.required("a label");
            }
            let label = text.clone().unwrap_or_default();
            let send = r
                .string("send")
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(label);
            if send.trim_start().starts_with('/') {
                let at = r.find("send").map_or(r.at, |a| a.at);
                r.bad(
                    at,
                    format!("{} send text must not start with \"/\"", tag.name()),
                );
                props.insert("disabled".into(), Value::Bool(true));
            } else {
                props.insert("send".into(), Value::String(send));
            }
        }
        Tag::Slider
        | Tag::Toggle
        | Tag::Select
        | Tag::Segmented
        | Tag::Input
        | Tag::NumberField
        | Tag::Rating
        | Tag::Check
        | Tag::DateField
        | Tag::TimeField => {
            control_props(&mut r, tag, &mut props);
        }
    }
    let needs = match tag {
        Tag::KeyValue => Some("an Item"),
        Tag::Steps => Some("a Step"),
        Tag::Tabs => Some("a Tab"),
        Tag::Choice => Some("an Option"),
        Tag::Rings => Some("a Ring"),
        Tag::Timeline => Some("an Event"),
        Tag::CodeSteps => Some("a CodeStep"),
        Tag::Route => Some("a Stop"),
        Tag::Forecast => Some("a Day"),
        _ => None,
    };
    if let Some(what) = needs
        && closed
        && ctx.items == 0
    {
        return r.required(what);
    }
    let text = if tag.has_text() { text } else { None };
    Resolved::Node { props, text }
}

fn table_columns(r: &mut Reader<'_, '_>, numeric: &[bool]) -> Option<Vec<Value>> {
    let a = r.find("columns")?;
    let (value, at) = (a.value, a.at);
    let Value::Array(items) = value else {
        r.bad(at, "Table columns must be an array".into());
        return None;
    };
    let show = show_nums(items.iter());
    let mut out = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let (label, align, unit) = match item {
            Value::String(s) => (plain(s.clone()), None, None),
            Value::Number(n) => (show(n.as_f64().unwrap_or(0.0)), None, None),
            Value::Object(m) => {
                let label = ["label", "header", "title", "name"]
                    .iter()
                    .find_map(|k| m.get(*k));
                let label = match label {
                    Some(Value::String(s)) => plain(s.clone()),
                    Some(Value::Number(n)) => show_num(n.as_f64().unwrap_or(0.0)),
                    _ => {
                        r.bad(at, "a Table column needs a label".into());
                        String::new()
                    }
                };
                let word = m.get("align").and_then(Value::as_str).map(plain_word);
                let word = word.as_deref().map(|w| {
                    let known = ALIGN_WORDS.iter().find(|(alias, _)| *alias == w);
                    known.map_or(w, |(_, align)| align)
                });
                let align = match (word, m.get("align")) {
                    (Some(w @ ("start" | "center" | "end")), _) => Some(w.to_string()),
                    (_, Some(Value::Null) | None) => None,
                    _ => {
                        r.bad(at, "a Table column align is start, center or end".into());
                        None
                    }
                };
                let unit = match m.get("unit") {
                    Some(Value::String(s)) => Some(s.trim().to_string()),
                    _ => None,
                };
                (label, align, unit)
            }
            _ => {
                r.bad(at, "a Table column is text or {label, align, unit}".into());
                (String::new(), None, None)
            }
        };
        let align = align.unwrap_or_else(|| {
            // The first of several columns names the row, also when its names are years.
            let names = i == 0 && items.len() > 1;
            if !names && numeric.get(i).copied().unwrap_or(false) {
                "end".into()
            } else {
                "start".into()
            }
        });
        let mut m = Map::new();
        m.insert("label".into(), Value::String(label));
        m.insert("align".into(), Value::String(align));
        m.insert("unit".into(), unit.map_or(Value::Null, Value::String));
        out.push(Value::Object(m));
    }
    Some(out)
}

const MAX_LABELS: usize = 500;
const MAX_SERIES: usize = 8;

fn chart_labels(r: &mut Reader<'_, '_>) -> Option<Vec<String>> {
    let a = r.find("labels")?;
    let (value, at) = (a.value, a.at);
    let Value::Array(items) = value else {
        r.bad(at, "Chart labels must be an array".into());
        return None;
    };
    if items.len() > MAX_LABELS {
        r.errors.push(PropError {
            at,
            code: "limit",
            message: "a Chart has more than 500 labels".into(),
        });
    }
    let show = show_nums(items.iter());
    Some(
        items
            .iter()
            .take(MAX_LABELS)
            .map(|v| match v {
                Value::String(s) => s.clone(),
                Value::Number(n) => show(n.as_f64().unwrap_or(0.0)),
                _ => String::new(),
            })
            .collect(),
    )
}

fn chart_series(r: &mut Reader<'_, '_>, labels: usize) -> Option<Vec<Value>> {
    let a = r.find("series")?;
    let (value, at) = (a.value, a.at);
    let Value::Array(items) = value else {
        r.bad(at, "Chart series must be an array".into());
        return None;
    };
    if items.len() > MAX_SERIES {
        r.errors.push(PropError {
            at,
            code: "limit",
            message: "a Chart has more than 8 series".into(),
        });
    }
    let mut out = Vec::new();
    for item in items.iter().take(MAX_SERIES) {
        let Value::Object(m) = item else {
            r.bad(at, "a Chart series is {name, values}".into());
            continue;
        };
        let name = match m.get("name").or_else(|| m.get("label")) {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Number(n)) => show_num(n.as_f64().unwrap_or(0.0)),
            _ => String::new(),
        };
        let mut values: Vec<Value> = match m.get("values").or_else(|| m.get("data")) {
            Some(Value::Array(vs)) => vs
                .iter()
                .take(labels)
                .map(|v| number_of(v).map_or(Value::Null, num))
                .collect(),
            _ => {
                r.bad(at, "a Chart series needs values".into());
                Vec::new()
            }
        };
        values.resize(labels, Value::Null);
        let mut s = Map::new();
        s.insert("name".into(), Value::String(name));
        s.insert("values".into(), Value::Array(values));
        out.push(Value::Object(s));
    }
    Some(out)
}

/// The kind to draw. Only the counts decide, never the values, so an input of the view does not flip the kind.
fn chart_kind(
    r: &mut Reader<'_, '_>,
    asked: &'static str,
    series: usize,
    labels: usize,
) -> &'static str {
    let (fits, takes) = match asked {
        "share" => (
            series == 1 && (2..=12).contains(&labels),
            "1 series and 2 to 12 labels",
        ),
        "radar" => (
            (1..=3).contains(&series) && (3..=8).contains(&labels),
            "1 to 3 series and 3 to 8 labels",
        ),
        "funnel" => (
            series == 1 && (2..=8).contains(&labels),
            "1 series and 2 to 8 labels",
        ),
        _ => return asked,
    };
    if fits {
        return asked;
    }
    let at = r.find("kind").map_or(r.at, |a| a.at);
    r.bad(
        at,
        format!("a Chart of kind {asked} takes {takes}; this one draws as bars"),
    );
    "bar"
}

/// The top of every axis of a radar: the model's `max`, else the first round number that no value is over.
fn radar_max(r: &mut Reader<'_, '_>, series: &[Value]) -> f64 {
    match r.number("max") {
        Some(max) if max > 0.0 => return max,
        Some(_) => r.above_0("max"),
        None => {}
    }
    let top = series
        .iter()
        .filter_map(|s| s["values"].as_array())
        .flatten()
        .filter_map(as_f64)
        .fold(0.0, f64::max);
    for max in [5.0, 10.0, 100.0] {
        if top <= max {
            return max;
        }
    }
    let mut power = top.log10().floor() as i32 - 1;
    loop {
        for step in ["1", "2", "2.5", "5"] {
            // Read from text: `10.0.powi(23)` is not the number that `1e23` is.
            let max: f64 = format!("{step}e{power}").parse().unwrap_or(top);
            if max >= top {
                return if max.is_finite() { max } else { top };
            }
        }
        power += 1;
    }
}

const TREND: std::ops::RangeInclusive<usize> = 2..=60;

fn stat_trend(r: &mut Reader<'_, '_>) -> Option<Vec<Value>> {
    let a = r.find("trend").filter(|a| !a.value.is_null())?;
    let (value, at) = (a.value, a.at);
    let numbers: Option<Vec<Value>> = value.as_array().and_then(|items| {
        items
            .iter()
            .filter(|v| !v.is_null())
            .map(|v| number_of(v).map(num))
            .collect()
    });
    let trend = numbers.filter(|n| TREND.contains(&n.len()));
    if trend.is_none() {
        r.bad(at, "Stat trend is an array of 2 to 60 numbers".into());
    }
    trend
}

const MAX_FLOW_LINKS: usize = 40;
const MAX_FLOW_NAMES: usize = 24;

fn flow_name(v: Option<&Value>) -> Option<String> {
    let name = match v? {
        Value::String(s) => plain(s.clone()).trim().to_string(),
        Value::Number(n) => show_num(n.as_f64().unwrap_or(0.0)),
        _ => return None,
    };
    (!name.is_empty()).then_some(name)
}

/// Whether the links lead from `from` to `to`.
fn leads(links: &[(usize, usize, f64)], from: usize, to: usize) -> bool {
    let mut seen = [false; MAX_FLOW_NAMES];
    let mut todo = vec![from];
    while let Some(at) = todo.pop() {
        if at == to {
            return true;
        }
        if !std::mem::replace(&mut seen[at], true) {
            todo.extend(links.iter().filter(|l| l.0 == at).map(|l| l.1));
        }
    }
    false
}

/// The nodes and links of a `Flow`, with no circle, so every node has a column and the clients do no graph work.
/// `None`: no link is good.
fn flow(r: &mut Reader<'_, '_>) -> Option<(Vec<Value>, Vec<Value>)> {
    let a = r.find("links")?;
    let (value, at) = (a.value, a.at);
    let Value::Array(items) = value else {
        r.bad(at, "Flow links must be an array".into());
        return None;
    };
    let mut names: Vec<String> = Vec::new();
    let mut links: Vec<(usize, usize, f64)> = Vec::new();
    let mut over = false;
    for (i, item) in items.iter().enumerate() {
        let n = i + 1;
        let (from, to, value) = match item {
            Value::Array(parts) => (parts.first(), parts.get(1), parts.get(2)),
            Value::Object(m) => (
                m.get("from").or_else(|| m.get("source")),
                m.get("to").or_else(|| m.get("target")),
                m.get("value"),
            ),
            _ => (None, None, None),
        };
        let (Some(from), Some(to)) = (flow_name(from), flow_name(to)) else {
            r.bad(at, format!("Flow link {n} is not [from, to, value]"));
            continue;
        };
        let Some(value) = value.and_then(number_of).filter(|x| *x > 0.0) else {
            r.bad(at, format!("Flow link {n} needs a value above 0"));
            continue;
        };
        if from == to {
            r.bad(at, format!("Flow link {n} goes to itself"));
            continue;
        }
        let known = |name: &str| names.iter().position(|n| n == name);
        let (a, b) = (known(&from), known(&to));
        if let (Some(a), Some(b)) = (a, b) {
            if let Some(link) = links.iter_mut().find(|l| (l.0, l.1) == (a, b)) {
                link.2 = (link.2 + value).min(f64::MAX);
                continue;
            }
            if leads(&links, b, a) {
                r.bad(at, format!("Flow link {n} closes a circle"));
                continue;
            }
        }
        let new = usize::from(a.is_none()) + usize::from(b.is_none());
        if links.len() == MAX_FLOW_LINKS || names.len() + new > MAX_FLOW_NAMES {
            over = true;
            continue;
        }
        let mut place = |found: Option<usize>, name: String| {
            found.unwrap_or_else(|| {
                names.push(name);
                names.len() - 1
            })
        };
        let link = (place(a, from), place(b, to), value);
        links.push(link);
    }
    if over {
        r.errors.push(PropError {
            at,
            code: "limit",
            message: "a Flow has more than 40 links or 24 names; the rest are dropped".into(),
        });
    }
    if links.is_empty() {
        return None;
    }
    let mut columns = vec![0usize; names.len()];
    // The longest way has at most one link less than there are names, and a pass settles one more link of it.
    for _ in 1..names.len() {
        for (from, to, _) in &links {
            columns[*to] = columns[*to].max(columns[*from] + 1);
        }
    }
    let nodes = names.into_iter().zip(columns).map(|(name, column)| {
        let mut m = Map::new();
        m.insert("name".into(), Value::String(name));
        m.insert("column".into(), num(column as f64));
        Value::Object(m)
    });
    let links = links.into_iter().map(|(from, to, value)| {
        let mut m = Map::new();
        m.insert("from".into(), num(from as f64));
        m.insert("to".into(), num(to as f64));
        m.insert("value".into(), num(value));
        Value::Object(m)
    });
    Some((nodes.collect(), links.collect()))
}

// ---------------------------------------------------------------------------------------------------------------
// Controls

/// How a bound value is checked and fixed (5.4).
#[derive(Clone, Debug, PartialEq)]
pub enum ControlSpec {
    Range {
        min: Option<f64>,
        max: Option<f64>,
        step: f64,
        slider: bool,
    },
    Toggle,
    Pick {
        values: Vec<Value>,
    },
    Text,
    /// `min` and `max` are good dates, which compare as text.
    Date {
        min: Option<String>,
        max: Option<String>,
    },
    /// The step in minutes.
    Time {
        step: i64,
    },
}

pub const MAX_OPTIONS: usize = 50;
/// Cells of one Table after padding. Every Row is padded to the column count, so 600 empty rows of 1,000 columns
/// would hold 600,000 cells from 15 KB of text. Rows past the budget are hidden, and the first gives a `limit` error.
pub const MAX_TABLE_CELLS: usize = 10_000;
pub const MAX_INPUT: usize = 500;

pub fn bind_name(attrs: &[AttrValue<'_>]) -> Option<String> {
    match attrs
        .iter()
        .rev()
        .find(|a| a.name == "bind")
        .map(|a| a.value)
    {
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        _ => None,
    }
}

fn options(r: &mut Reader<'_, '_>) -> Vec<(String, Value)> {
    let Some(a) = r.find("options") else {
        return Vec::new();
    };
    let (value, at) = (a.value, a.at);
    let Value::Array(items) = value else {
        r.bad(at, format!("{} options must be an array", r.tag.name()));
        return Vec::new();
    };
    if items.len() > MAX_OPTIONS {
        r.errors.push(PropError {
            at,
            code: "limit",
            message: "more than 50 options; the rest are dropped".into(),
        });
    }
    let show = show_nums(items.iter());
    let mut out = Vec::new();
    for item in items.iter().take(MAX_OPTIONS) {
        match item {
            Value::String(s) => out.push((s.clone(), item.clone())),
            Value::Number(n) => out.push((show(n.as_f64().unwrap_or(0.0)), item.clone())),
            Value::Bool(b) => out.push((b.to_string(), item.clone())),
            Value::Object(m) => {
                let value = match m.get("value") {
                    Some(v @ (Value::String(_) | Value::Number(_) | Value::Bool(_))) => v.clone(),
                    _ => {
                        r.bad(at, "an option value is text, a number or true/false".into());
                        continue;
                    }
                };
                let label = match m.get("label") {
                    Some(Value::String(s)) => s.clone(),
                    _ => {
                        let mut t = String::new();
                        display_text(&value, &mut t);
                        t
                    }
                };
                out.push((label, value));
            }
            _ => r.bad(at, "an option is text or {label, value}".into()),
        }
    }
    out
}

fn range(r: &mut Reader<'_, '_>, slider: bool) -> (Option<f64>, Option<f64>, f64) {
    let mut min = r.number("min");
    let mut max = r.number("max");
    if slider {
        min = Some(min.unwrap_or(0.0));
        max = Some(max.unwrap_or(100.0));
    }
    if let (Some(lo), Some(hi)) = (min, max)
        && hi < lo
    {
        max = Some(lo);
    }
    let mut step = r.number("step").unwrap_or(1.0);
    if step <= 0.0 {
        step = 1.0;
    }
    (min, max, step)
}

fn rating_max(r: &mut Reader<'_, '_>) -> f64 {
    let Some(given) = r.number("max") else {
        return 5.0;
    };
    let max = given.round().clamp(3.0, 10.0);
    if max != given {
        let at = r.find("max").map_or(r.at, |a| a.at);
        r.bad(at, "Rating max is a whole number from 3 to 10".into());
    }
    max
}

/// A date limit. `""` is a date that is not picked yet, as `min={start}` reads it, so it limits nothing.
fn date_limit(r: &mut Reader<'_, '_>, name: &str) -> Option<String> {
    let a = r.find(name)?;
    let (value, at) = (a.value, a.at);
    match value {
        Value::Null => None,
        Value::String(s) if s.is_empty() => None,
        Value::String(s) if parse_date(s).is_some() => Some(s.clone()),
        _ => {
            r.bad(
                at,
                format!("DateField {name} must be a date such as \"2027-01-05\""),
            );
            None
        }
    }
}

fn date_limits(r: &mut Reader<'_, '_>) -> (Option<String>, Option<String>) {
    let min = date_limit(r, "min");
    let max = date_limit(r, "max");
    match (&min, &max) {
        (Some(lo), Some(hi)) if hi < lo => (min.clone(), min),
        _ => (min, max),
    }
}

fn time_step(r: &mut Reader<'_, '_>) -> i64 {
    let given = r.number("step").unwrap_or(5.0);
    let far = |step: &i64| (*step as f64 - given).abs();
    // The first of two that are as near, so the finer one.
    [1, 5, 10, 15, 30]
        .into_iter()
        .min_by(|a, b| far(a).total_cmp(&far(b)))
        .unwrap_or(5)
}

fn bind_error(r: &mut Reader<'_, '_>) {
    if let Some(a) = r.find("bind").filter(|a| !a.value.is_string()) {
        let (at, tag) = (a.at, r.tag.name());
        r.bad(at, format!("{tag} bind must be a \"name\""));
    }
}

fn control_props(r: &mut Reader<'_, '_>, tag: Tag, props: &mut Map<String, Value>) {
    let bind = bind_name(r.attrs);
    bind_error(r);
    match &bind {
        Some(name) => {
            props.insert("bind".into(), Value::String(name.clone()));
        }
        None => {
            props.insert("disabled".into(), Value::Bool(true));
        }
    }
    let own = r.words("label").filter(|l| !l.trim().is_empty());
    // The words of a Segmented say what it is; a label over them shows only when the model wrote one.
    let label = own.or_else(|| {
        (tag != Tag::Segmented)
            .then(|| bind.as_deref().map(words_of_name))
            .flatten()
    });
    put(props, "label", label);
    match tag {
        Tag::Slider | Tag::NumberField => {
            let (min, max, step) = range(r, tag == Tag::Slider);
            if let Some(min) = min {
                props.insert("min".into(), num(min));
            }
            if let Some(max) = max {
                props.insert("max".into(), num(max));
            }
            props.insert("step".into(), num(step));
            put(props, "unit", r.unit());
        }
        Tag::Rating => {
            props.insert("max".into(), num(rating_max(r)));
        }
        Tag::DateField => {
            let (min, max) = date_limits(r);
            put(props, "min", min);
            put(props, "max", max);
        }
        Tag::TimeField => {
            props.insert("step".into(), num(time_step(r) as f64));
        }
        Tag::Toggle | Tag::Check => {}
        Tag::Select | Tag::Segmented => {
            let opts = options(r);
            if opts.is_empty() {
                props.insert("disabled".into(), Value::Bool(true));
            }
            let list = opts
                .into_iter()
                .map(|(label, value)| {
                    let mut m = Map::new();
                    m.insert("label".into(), Value::String(label));
                    m.insert("value".into(), value);
                    Value::Object(m)
                })
                .collect();
            props.insert("options".into(), Value::Array(list));
        }
        _ => put(props, "placeholder", r.string("placeholder")),
    }
}

/// The spec of a control node and its value when no `State` names it.
pub fn control_spec(tag: Tag, attrs: &[AttrValue<'_>]) -> Option<(ControlSpec, Value)> {
    let mut errors = Vec::new();
    let mut r = Reader {
        tag,
        attrs,
        errors: &mut errors,
        at: 0,
    };
    Some(match tag {
        Tag::Slider | Tag::NumberField => {
            let (min, max, step) = range(&mut r, tag == Tag::Slider);
            let spec = ControlSpec::Range {
                min,
                max,
                step,
                slider: tag == Tag::Slider,
            };
            let default = num(min.unwrap_or(0.0));
            (spec, default)
        }
        Tag::Toggle | Tag::Check => (ControlSpec::Toggle, Value::Bool(false)),
        Tag::Rating => {
            let spec = ControlSpec::Range {
                min: Some(0.0),
                max: Some(rating_max(&mut r)),
                step: 1.0,
                slider: false,
            };
            (spec, num(0.0))
        }
        Tag::DateField => {
            let (min, max) = date_limits(&mut r);
            (ControlSpec::Date { min, max }, Value::String(String::new()))
        }
        Tag::TimeField => {
            let step = time_step(&mut r);
            (ControlSpec::Time { step }, Value::String(String::new()))
        }
        Tag::Select | Tag::Segmented => {
            let values: Vec<Value> = options(&mut r).into_iter().map(|(_, v)| v).collect();
            let default = values.first().cloned().unwrap_or(Value::Null);
            (ControlSpec::Pick { values }, default)
        }
        Tag::Input => (ControlSpec::Text, Value::String(String::new())),
        _ => return None,
    })
}

fn same_text(a: &Value, b: &Value) -> bool {
    let text = |v: &Value| match v {
        Value::String(s) => Some(s.trim().to_string()),
        Value::Number(n) => n.as_f64().map(crate::value::fmt_num),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    };
    text(a).is_some_and(|t| text(b) == Some(t))
}

/// Where the steps count from: `min`, or 0 without one. `min={1000} max={1000000} step={5000}` means 5,000, 10,000 and
/// so on: a `min` under one step that does not reach `max` in whole steps is only a limit.
fn grid_start(min: Option<f64>, max: Option<f64>, step: f64) -> f64 {
    let (Some(lo), Some(hi)) = (min, max) else {
        return min.unwrap_or(0.0);
    };
    let steps = (hi - lo) / step;
    let reaches = (steps - steps.round()).abs() < 1e-9;
    if lo > 0.0 && lo < step && !reaches {
        0.0
    } else {
        lo
    }
}

/// The value a control keeps for `v`: clamped and snapped, or `None` when `v` has the wrong type. A kept value is
/// kept again unchanged: a reload reads it back as input. So a bound is kept as it is even when it is off the step,
/// and the float cleanup runs before the clamp, never on a bound.
pub fn fix_value(spec: &ControlSpec, v: &Value) -> Option<Value> {
    match spec {
        ControlSpec::Range { min, max, step, .. } => {
            let x = as_f64(v)?;
            if let Some(hi) = max
                && x >= *hi
            {
                return Some(num(*hi));
            }
            if let Some(lo) = min
                && x <= *lo
            {
                return Some(num(*lo));
            }
            let base = grid_start(*min, *max, *step);
            let mut y = base + ((x - base) / step).round() * step;
            if y.abs() < 1e6 {
                y = (y * 1e9).round() / 1e9;
            }
            if let Some(lo) = min {
                y = y.max(*lo);
            }
            if let Some(hi) = max {
                y = y.min(*hi);
            }
            Some(num(y))
        }
        ControlSpec::Toggle => matches!(v, Value::Bool(_)).then(|| v.clone()),
        // `State years={30}` with the options "15" and "30" picks "30": the option's own value is kept.
        ControlSpec::Pick { values } => values
            .iter()
            .find(|o| strict_eq(o, v))
            .or_else(|| values.iter().find(|o| same_text(o, v)))
            .cloned(),
        // `""` is no date or no time yet.
        ControlSpec::Date { .. } | ControlSpec::Time { .. } if v.as_str() == Some("") => {
            Some(v.clone())
        }
        ControlSpec::Date { min, max } => {
            let mut date = v.as_str().filter(|s| parse_date(s).is_some())?;
            if let Some(hi) = max {
                date = date.min(hi);
            }
            if let Some(lo) = min {
                date = date.max(lo);
            }
            Some(Value::String(date.to_string()))
        }
        ControlSpec::Time { step } => {
            let minutes = parse_time(v.as_str()?)?;
            Some(Value::String(print_time(minutes - minutes % step)))
        }
        ControlSpec::Text => match v {
            Value::String(s) => {
                if utf16_len(s) <= MAX_INPUT {
                    return Some(v.clone());
                }
                Some(Value::String(
                    crate::value::utf16_prefix(s, MAX_INPUT).to_string(),
                ))
            }
            _ => None,
        },
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Inline Markdown

/// Reads the Markdown helpers may make per byte of a text, and the depth of marks inside marks. A text of unmatched
/// brackets otherwise reads its rest once per bracket. Past either bound the rest is literal text.
const MARK_READS: usize = 8;
const MAX_MARK_DEPTH: u32 = 8;

fn mark_budget(s: &str) -> usize {
    MARK_READS * s.len() + 8 * 1024
}

/// `![alt](url)` becomes `alt`, so no client loads an image.
pub fn images_to_alt(s: &str) -> String {
    images_in(s, &mut mark_budget(s))
}

fn images_in(s: &str, work: &mut usize) -> String {
    if !s.contains("![") {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while *work > 0
        && let Some(at) = rest.find("![")
    {
        out.push_str(&rest[..at]);
        let tail = &rest[at..];
        match link_parts(&tail[1..], work) {
            Some((label, used)) => {
                out.push_str(label);
                rest = &tail[1 + used..];
            }
            None => {
                out.push_str("![");
                rest = &tail[2..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// At `[label](url)`: the label and the bytes used. It reads at most `work` bytes and takes what it read off.
fn link_parts<'s>(s: &'s str, work: &mut usize) -> Option<(&'s str, usize)> {
    let b = s.as_bytes();
    if b.first() != Some(&b'[') {
        return None;
    }
    let limit = b.len().min(*work);
    let mut depth = 0;
    let mut close = None;
    let mut i = 0;
    while i < limit {
        match b[i] {
            b'[' => depth += 1,
            b']' => {
                depth -= 1;
                if depth == 0 {
                    close = Some(i);
                    break;
                }
            }
            b'\n' => break,
            _ => {}
        }
        i += 1;
    }
    let Some(close) = close else {
        *work -= (i + 1).min(*work);
        return None;
    };
    let mut j = close + 1;
    if b.get(j) == Some(&b'(') {
        j += 1;
        while j < limit && b[j] != b')' && b[j] != b'\n' {
            j += 1;
        }
    }
    *work -= (j + 1).min(*work);
    if b.get(close + 1) != Some(&b'(') || j >= limit || b[j] != b')' {
        return None;
    }
    Some((&s[1..close], j + 1))
}

/// The words of a title, a label or a cell: `**Total**` without its marks. A lone `*` or `_` there is a sign or a name,
/// so only text with marks that mean nothing else is read as Markdown.
pub fn plain(s: String) -> String {
    let has_marks = s.contains("**") || s.contains('`') || s.contains("](");
    if has_marks { strip_marks(&s) } else { s }
}

/// Plain text for the inline tags that keep no Markdown: emphasis, strike, code marks and link targets removed.
pub fn strip_marks(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    strip_in(s, 0, &mut mark_budget(s), &mut out);
    out
}

fn strip_in(s: &str, depth: u32, work: &mut usize, out: &mut String) {
    if depth > MAX_MARK_DEPTH
        || !s
            .bytes()
            .any(|c| matches!(c, b'*' | b'_' | b'~' | b'`' | b'[' | b'\\'))
    {
        out.push_str(s);
        return;
    }
    let s = images_in(s, work);
    let chars: Vec<char> = s.chars().collect();
    let bytes =
        |from: usize, to: usize| chars[from..to].iter().map(|c| c.len_utf8()).sum::<usize>();
    let mut i = 0;
    let mut at = 0;
    while i < chars.len() {
        if *work == 0 {
            out.push_str(&s[at..]);
            return;
        }
        let c = chars[i];
        if c == '\\' && i + 1 < chars.len() && "*_~`[]\\".contains(chars[i + 1]) {
            out.push(chars[i + 1]);
            at += 1 + chars[i + 1].len_utf8();
            i += 2;
            continue;
        }
        if c == '`' {
            let run = chars[i..].iter().take_while(|&&x| x == '`').count();
            if let Some(close) = find_run(&chars, i + run, '`', run, work) {
                out.extend(&chars[i + run..close]);
                at += 2 * run + bytes(i + run, close);
                i = close + run;
                continue;
            }
        }
        if c == '['
            && let Some((label, used)) = link_parts(&s[at..], work)
        {
            strip_in(label, depth + 1, work, out);
            i += s[at..at + used].chars().count();
            at += used;
            continue;
        }
        if matches!(c, '*' | '_' | '~') {
            let run = chars[i..].iter().take_while(|&&x| x == c).count();
            let opens = i + run < chars.len()
                && !chars[i + run].is_whitespace()
                && (c != '_' || i == 0 || !chars[i - 1].is_alphanumeric());
            let wanted = if c == '~' { run >= 2 } else { run <= 3 };
            if opens
                && wanted
                && let Some(close) = find_run(&chars, i + run, c, run, work)
                && !chars[close - 1].is_whitespace()
                && (c != '_' || close + run >= chars.len() || !chars[close + run].is_alphanumeric())
            {
                let from = at + run;
                let to = from + bytes(i + run, close);
                strip_in(&s[from..to], depth + 1, work, out);
                at = to + run;
                i = close + run;
                continue;
            }
            out.extend(std::iter::repeat_n(c, run));
            at += run;
            i += run;
            continue;
        }
        out.push(c);
        at += c.len_utf8();
        i += 1;
    }
}

/// The start of the next run of exactly `len` copies of `c` at or after `from`. It reads at most `work` characters
/// and takes what it read off.
fn find_run(chars: &[char], from: usize, c: char, len: usize, work: &mut usize) -> Option<usize> {
    let limit = chars.len().min(from.saturating_add(*work));
    let mut i = from;
    let mut found = None;
    while i < limit {
        if chars[i] == c {
            let run = chars[i..].iter().take_while(|&&x| x == c).count();
            if run == len && i > from {
                found = Some(i);
                break;
            }
            i += run;
        } else {
            i += 1;
        }
    }
    *work -= (i - from).min(*work);
    found
}
