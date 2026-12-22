//! The map of a `Route`: where its places stand in units of the map's width. It is a sketch: the positions are the
//! model's, near places are moved apart, and a place with no position stands between its neighbors.

use serde_json::{Map, Value, json};

use crate::format::number_of;

pub const MAX_STOPS: usize = 24;
pub const MAX_AREAS: usize = 4;
const MAX_POINTS: usize = 40;
const LEAST_HEIGHT: f64 = 0.42;
const MOST_HEIGHT: f64 = 0.72;
const SIDE: f64 = 0.12;
const TOP: f64 = 0.1;
/// Two places are never nearer.
const NEAREST: f64 = 0.085;

/// One `Stop` that draws: its node, its name and its position (degrees, north and east).
#[derive(Clone, Debug, PartialEq)]
pub struct Visit {
    pub id: String,
    pub name: String,
    pub at: Option<(f64, f64)>,
}

/// `[lat, lng]`, `{lat, lng}` or `"lat, lng"`. `None` when it is no place on the earth, and for `[0, 0]`.
pub fn position(v: &Value) -> Option<(f64, f64)> {
    let (a, b) = match v {
        Value::Array(items) => (number_of(items.first()?)?, number_of(items.get(1)?)?),
        Value::Object(o) => {
            let read = |names: &[&str]| names.iter().find_map(|n| o.get(*n)).and_then(number_of);
            (
                read(&["lat", "latitude"])?,
                read(&["lng", "lon", "long", "longitude"])?,
            )
        }
        Value::String(s) => {
            let (a, b) = s.split_once(',')?;
            (a.trim().parse().ok()?, b.trim().parse().ok()?)
        }
        _ => return None,
    };
    let (lat, lng) = if a.abs() > 90.0 && b.abs() <= 90.0 {
        (b, a)
    } else {
        (a, b)
    };
    let real = lat.abs() <= 90.0 && lng.abs() <= 180.0 && (lat != 0.0 || lng != 0.0);
    real.then_some((lat, lng))
}

/// The text before an `areas=` at its end: models write the attribute of the `Route` into the text of a `Stop`.
pub fn before_areas(text: &str) -> Option<&str> {
    let rest = text.trim_end().strip_suffix('=')?.trim_end();
    let rest = rest.strip_suffix("areas")?;
    (!rest.ends_with(|c: char| c.is_alphanumeric())).then_some(rest)
}

struct Place {
    name: String,
    key: String,
    at: Option<(f64, f64)>,
}

fn key_of(name: &str) -> String {
    name.trim().to_lowercase()
}

/// The degrees between two longitudes, the short way around.
fn turn(from: f64, to: f64) -> f64 {
    (to - from + 540.0).rem_euclid(360.0) - 180.0
}

fn round(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// `stops`, `places`, and `height` and `areas` when there is a map to draw.
pub fn draw(visits: &[Visit], areas: &[&Value], props: &mut Map<String, Value>) {
    let mut places: Vec<Place> = Vec::new();
    let mut order = Vec::with_capacity(visits.len());
    for v in visits {
        let key = key_of(&v.name);
        let i = places
            .iter()
            .position(|p| p.key == key)
            .unwrap_or(places.len());
        if i == places.len() {
            places.push(Place {
                name: v.name.clone(),
                key,
                at: None,
            });
        }
        if places[i].at.is_none() {
            places[i].at = v.at;
        }
        order.push(i);
    }
    let stops = visits
        .iter()
        .zip(&order)
        .map(|(v, &i)| json!({"id": v.id, "place": i}))
        .collect();
    props.insert("stops".into(), Value::Array(stops));

    let points = Sheet::of(&places).map(|sheet| sheet.points(&places, &order, areas, props));
    let list = places.iter().enumerate().map(|(i, p)| {
        let mut o = Map::new();
        o.insert("name".into(), Value::String(p.name.clone()));
        if let Some((x, y)) = points.as_ref().map(|points| points[i]) {
            o.insert("x".into(), json!(round(x)));
            o.insert("y".into(), json!(round(y)));
        }
        Value::Object(o)
    });
    props.insert("places".into(), Value::Array(list.collect()));
}

/// Degrees to a flat plane with one scale: x to the east, y to the south.
struct Sheet {
    east: f64,
    squeeze: f64,
}

impl Sheet {
    fn of(places: &[Place]) -> Option<Sheet> {
        let known: Vec<(f64, f64)> = places.iter().filter_map(|p| p.at).collect();
        let first = *known.first()?;
        if known
            .iter()
            .all(|p| p.0 == first.0 && turn(first.1, p.1) == 0.0)
        {
            return None;
        }
        let lat = known.iter().map(|p| p.0).sum::<f64>() / known.len() as f64;
        Some(Sheet {
            east: first.1,
            squeeze: lat.to_radians().cos().max(0.05),
        })
    }

    fn flat(&self, (lat, lng): (f64, f64)) -> (f64, f64) {
        (turn(self.east, lng) * self.squeeze, -lat)
    }

    fn points(
        &self,
        places: &[Place],
        order: &[usize],
        areas: &[&Value],
        props: &mut Map<String, Value>,
    ) -> Vec<(f64, f64)> {
        let way: Vec<_> = order
            .iter()
            .map(|&i| places[i].at.map(|at| self.flat(at)))
            .collect();
        let way = between(&way);
        let mut points = vec![(0.0, 0.0); places.len()];
        for (&i, p) in order.iter().zip(way).rev() {
            points[i] = p;
        }
        let shapes = self.shapes(areas);

        let mut low = (f64::INFINITY, f64::INFINITY);
        let mut high = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for p in &points {
            low = (low.0.min(p.0), low.1.min(p.1));
            high = (high.0.max(p.0), high.1.max(p.1));
        }
        // The shapes make the map wider, but never so much that the places come together.
        let room = 0.25 * (high.0 - low.0).max(high.1 - low.1);
        let edge = ((low.0 - room, low.1 - room), (high.0 + room, high.1 + room));
        for p in shapes.iter().flat_map(|s| &s.points) {
            let p = (p.0.clamp(edge.0.0, edge.1.0), p.1.clamp(edge.0.1, edge.1.1));
            low = (low.0.min(p.0), low.1.min(p.1));
            high = (high.0.max(p.0), high.1.max(p.1));
        }

        let (wide, tall) = (high.0 - low.0, high.1 - low.1);
        let inner = 1.0 - 2.0 * SIDE;
        let height = if wide > 0.0 {
            (tall * inner / wide + 2.0 * TOP).clamp(LEAST_HEIGHT, MOST_HEIGHT)
        } else {
            MOST_HEIGHT
        };
        let inner_height = height - 2.0 * TOP;
        let scale = f64::min(
            if wide > 0.0 {
                inner / wide
            } else {
                f64::INFINITY
            },
            if tall > 0.0 {
                inner_height / tall
            } else {
                f64::INFINITY
            },
        );
        let middle = ((low.0 + high.0) / 2.0, (low.1 + high.1) / 2.0);
        let place = |p: (f64, f64)| {
            (
                0.5 + (p.0 - middle.0) * scale,
                height / 2.0 + (p.1 - middle.1) * scale,
            )
        };
        for p in &mut points {
            *p = place(*p);
        }
        move_apart(&mut points, height);
        props.insert("height".into(), json!(round(height)));
        let shapes: Vec<Value> = shapes
            .into_iter()
            .map(|s| {
                let points: Vec<Value> = s
                    .points
                    .iter()
                    .map(|&p| {
                        let (x, y) = place(p);
                        json!([round(x.clamp(-1.0, 2.0)), round(y.clamp(-1.0, 2.0))])
                    })
                    .collect();
                let mut o = Map::new();
                o.insert("kind".into(), json!(s.kind));
                if let Some(name) = s.name {
                    o.insert("name".into(), json!(name));
                }
                o.insert("shape".into(), Value::Array(points));
                Value::Object(o)
            })
            .collect();
        if !shapes.is_empty() {
            props.insert("areas".into(), Value::Array(shapes));
        }
        points
    }

    fn shapes(&self, areas: &[&Value]) -> Vec<Shape> {
        let list = areas.iter().flat_map(|areas| match areas {
            Value::Array(list) => list.as_slice(),
            one => std::slice::from_ref(*one),
        });
        list.filter_map(|area| {
            let o = area.as_object()?;
            let points: Vec<(f64, f64)> = o
                .get("shape")
                .or_else(|| o.get("points"))?
                .as_array()?
                .iter()
                .filter_map(position)
                .take(MAX_POINTS)
                .map(|p| self.flat(p))
                .collect();
            let word = |key: &str| o.get(key).and_then(Value::as_str).map(str::trim);
            (points.len() >= 3).then(|| Shape {
                kind: match word("kind") {
                    Some("park" | "forest" | "green" | "land" | "garden") => "park",
                    _ => "water",
                },
                name: word("name").filter(|n| !n.is_empty()).map(str::to_string),
                points,
            })
        })
        .take(MAX_AREAS)
        .collect()
    }
}

struct Shape {
    kind: &'static str,
    name: Option<String>,
    points: Vec<(f64, f64)>,
}

/// The unknown ones stand on the line between the known ones before and after them, or at the known one at an end.
fn between(points: &[Option<(f64, f64)>]) -> Vec<(f64, f64)> {
    let known: Vec<(usize, (f64, f64))> = points
        .iter()
        .enumerate()
        .filter_map(|(i, p)| p.map(|p| (i, p)))
        .collect();
    (0..points.len())
        .map(|i| {
            let after = known.partition_point(|&(k, _)| k < i);
            match (after.checked_sub(1).map(|k| known[k]), known.get(after)) {
                (_, Some(&(k, p))) if k == i => p,
                (Some((a, p)), Some(&(b, q))) => {
                    let t = (i - a) as f64 / (b - a) as f64;
                    (p.0 + (q.0 - p.0) * t, p.1 + (q.1 - p.1) * t)
                }
                (Some((_, p)), None) | (None, Some(&(_, p))) => p,
                (None, None) => (0.0, 0.0),
            }
        })
        .collect()
}

fn move_apart(points: &mut [(f64, f64)], height: f64) {
    for _ in 0..80 {
        let mut moved = false;
        for a in 0..points.len() {
            for b in a + 1..points.len() {
                let (mut x, mut y) = (points[b].0 - points[a].0, points[b].1 - points[a].1);
                let far = x.hypot(y);
                if far >= NEAREST - 1e-6 {
                    continue;
                }
                if far < 1e-6 {
                    // On one point: each pair goes its own way.
                    (x, y) = ((b as f64 * 2.4).cos(), (b as f64 * 2.4).sin());
                } else {
                    (x, y) = (x / far, y / far);
                }
                let step = (NEAREST - far) / 2.0 + 1e-4;
                points[a] = (points[a].0 - x * step, points[a].1 - y * step);
                points[b] = (points[b].0 + x * step, points[b].1 + y * step);
                moved = true;
            }
        }
        for p in points.iter_mut() {
            *p = (
                p.0.clamp(SIDE / 2.0, 1.0 - SIDE / 2.0),
                p.1.clamp(TOP * 0.7, height - TOP * 0.7),
            );
        }
        if !moved {
            break;
        }
    }
}
