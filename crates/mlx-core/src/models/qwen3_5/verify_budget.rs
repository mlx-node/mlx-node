// Single-lane port of Splash runtime/model/VerifyBudget.{hpp,cpp} at
// 9124ff2ce1e6d19dab6bb0f2aa94b214b1271ce2 (Apache-2.0).
// Keep the source attribution in THIRD_PARTY_NOTICES when integrating.
// CPU policy only: the GPU consumes parameters() and selects the live prefix.

pub const POSITIONS: usize = 7;
pub const BLOCK_ROWS: usize = 8;
const REFIT_CYCLES: u64 = 64;
pub const LABELS: usize = 4096;
const EXPLORE_CYCLES: u64 = 32;
pub const DECAY: f64 = 0.97;
const PRIOR_CYCLES: f64 = 5.0;
const PARAMETERS: usize = POSITIONS + 1;
const NOTICE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(60);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Acceptance {
    pub slope: f32,
    pub intercepts: [f32; POSITIONS],
}

pub const PRIOR: Acceptance = Acceptance {
    slope: 0.7,
    intercepts: [0.0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45],
};

#[derive(Clone, Copy, Debug)]
pub struct BudgetParameters {
    pub acceptance: Acceptance,
    /// Index zero is unused; index r gives the cost of r live target rows.
    pub costs: [f32; BLOCK_ROWS + 1],
    pub every_row: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct CycleObservation {
    pub confidence: [f32; POSITIONS],
    pub verify_rows: u32,
    /// Raw prefix matches, before clamping retained tokens. A valid final
    /// row can label one more proposal than the retained prefix includes.
    pub accepted: u32,
    /// False for replaced/forced thinking proposals or other non-draft ids.
    pub labels: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Label {
    pub position: usize,
    pub feature: f32,
    pub accepted: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Cost {
    pub weight: f64,
    pub rows: f64,
    pub rows_squared: f64,
    pub time: f64,
    pub rows_time: f64,
}

#[derive(Clone, Debug)]
pub struct VerifyBudget {
    pub acceptance: Acceptance,
    pub labels: Vec<Label>,
    next: usize,
    pub cycles: u64,
    // Constrained and unconstrained cycles have distinct wall-time models.
    pub tables: [Cost; 2],
    table_cycles: [u64; 2],
    cuts: u64,
    next_notice: Option<std::time::Instant>,
}

impl Default for VerifyBudget {
    fn default() -> Self {
        Self {
            acceptance: PRIOR,
            labels: Vec::new(),
            next: 0,
            cycles: 0,
            tables: [Cost::default(); 2],
            table_cycles: [0; 2],
            cuts: 0,
            next_notice: None,
        }
    }
}

impl VerifyBudget {
    pub fn parameters(&self, constrained: bool, adaptive: bool) -> BudgetParameters {
        BudgetParameters {
            acceptance: self.acceptance,
            costs: self.costs(constrained),
            every_row: !adaptive || self.explores(constrained),
        }
    }

    pub fn line(&self, constrained: bool) -> Option<(f64, f64)> {
        let cost = self.tables[usize::from(constrained)];
        if cost.weight <= 0.0 {
            return None;
        }
        let mean_rows = cost.rows / cost.weight;
        let mean_time = cost.time / cost.weight;
        let spread = (cost.rows_squared / cost.weight - mean_rows * mean_rows).max(0.0);
        let covariance = cost.rows_time / cost.weight - mean_rows * mean_time;
        let seed_slope = (seed(BLOCK_ROWS) - seed(1)) / (BLOCK_ROWS - 1) as f64;
        let prior_slope = seed_slope * mean_time / seed(mean_rows.round() as usize);
        let slope = ((cost.weight * covariance + PRIOR_CYCLES * prior_slope)
            / (cost.weight * spread + PRIOR_CYCLES))
            .max(0.0);
        Some((mean_time - slope * mean_rows, slope))
    }

    pub fn costs(&self, constrained: bool) -> [f32; BLOCK_ROWS + 1] {
        let mut result = [0.0; BLOCK_ROWS + 1];
        let fit = self.line(constrained);
        let cost = self.tables[usize::from(constrained)];
        for (rows, value) in result.iter_mut().enumerate().skip(1) {
            *value = match fit {
                None => seed(rows) as f32,
                Some((intercept, slope)) => {
                    (intercept + slope * rows as f64).max(0.05 * cost.time / cost.weight) as f32
                }
            };
        }
        result
    }

    pub fn explores(&self, constrained: bool) -> bool {
        self.table_cycles[usize::from(constrained)] % EXPLORE_CYCLES == EXPLORE_CYCLES - 1
    }

    /// Call only after the whole cycle successfully commits. Wall time must
    /// describe the same draft + verification work whose row budget is chosen.
    pub fn observe(
        &mut self,
        lane: CycleObservation,
        constrained: bool,
        mut milliseconds: f64,
    ) -> Result<(), &'static str> {
        if lane.verify_rows == 0
            || lane.verify_rows > BLOCK_ROWS as u32
            || lane.accepted > POSITIONS as u32
        {
            return Err("invalid verify budget lane");
        }
        let index = usize::from(constrained);
        let rows = f64::from(lane.verify_rows);
        self.table_cycles[index] += 1;
        if milliseconds.is_finite() && milliseconds > 0.0 {
            // The mean keeps the cap up where a stall tilted the line to next
            // to nothing; a cap at the line alone would hold it there.
            if let Some((intercept, slope)) = self.line(constrained) {
                let cost = self.tables[index];
                let counted =
                    milliseconds.min(2.0 * (intercept + slope * rows).max(cost.time / cost.weight));
                if counted < 0.5 * milliseconds {
                    self.notice_cut(rows, milliseconds, counted);
                }
                milliseconds = counted;
            }
            let cost = &mut self.tables[index];
            cost.weight = DECAY * cost.weight + 1.0;
            cost.rows = DECAY * cost.rows + rows;
            cost.rows_squared = DECAY * cost.rows_squared + rows * rows;
            cost.time = DECAY * cost.time + milliseconds;
            cost.rows_time = DECAY * cost.rows_time + rows * milliseconds;
        }
        if lane.labels {
            let last = lane
                .accepted
                .min(lane.verify_rows - 1)
                .min(POSITIONS as u32 - 1) as usize;
            for position in 0..=last {
                let confidence = lane.confidence[position];
                if !(0.0..=1.0).contains(&confidence) {
                    continue;
                }
                let label = Label {
                    position,
                    feature: logit(f64::from(confidence)) as f32,
                    accepted: position < lane.accepted as usize,
                };
                if self.labels.len() < LABELS {
                    self.labels.push(label);
                } else {
                    self.labels[self.next] = label;
                    self.next = (self.next + 1) % LABELS;
                }
            }
        }
        self.cycles += 1;
        if self.cycles.is_multiple_of(REFIT_CYCLES) && !self.labels.is_empty() {
            self.acceptance = fit(&self.ordered_labels(), self.acceptance);
        }
        Ok(())
    }

    fn notice_cut(&mut self, rows: f64, milliseconds: f64, counted: f64) {
        self.cuts += 1;
        let now = std::time::Instant::now();
        if self.next_notice.is_some_and(|next| now < next) {
            return;
        }
        let cuts = self.cuts;
        tracing::warn!(
            "Verify budget: a cycle of 1 lane and {rows} rows took {milliseconds:.1} ms and counts as {counted:.1} ms ({cuts} {} cut by over half since the last such line)",
            if cuts == 1 { "cycle" } else { "cycles" }
        );
        self.cuts = 0;
        self.next_notice = Some(now + NOTICE_INTERVAL);
    }

    pub fn ordered_labels(&self) -> Vec<Label> {
        self.labels[self.next..]
            .iter()
            .chain(&self.labels[..self.next])
            .copied()
            .collect()
    }
}

fn seed(rows: usize) -> f64 {
    assert!((1..=BLOCK_ROWS).contains(&rows));
    let knots = [1.0, 2.0, 4.0, 8.0];
    let shape = [0.60, 0.69, 0.85, 1.0];
    let mut upper = 1;
    while upper < 3 && rows as f64 > knots[upper] {
        upper += 1;
    }
    let t = (rows as f64 - knots[upper - 1]) / (knots[upper] - knots[upper - 1]);
    shape[upper - 1] + t * (shape[upper] - shape[upper - 1])
}

pub fn logit(p: f64) -> f64 {
    let p = p.clamp(1.0e-6, 1.0 - 1.0e-6);
    (p / (1.0 - p)).ln()
}

type Parameters = [f64; PARAMETERS];
fn prior_precision(parameter: usize) -> f64 {
    if parameter == 0 { 50.0 } else { 4.0 }
}

fn parameters_of(acceptance: Acceptance) -> Parameters {
    let mut result = [0.0; PARAMETERS];
    result[0] = f64::from(acceptance.slope);
    for position in 0..POSITIONS {
        result[1 + position] = f64::from(acceptance.intercepts[position]);
    }
    result
}

fn objective(labels: &[Label], theta: &Parameters, prior: &Parameters) -> f64 {
    let mut value = 0.0;
    for label in labels {
        let z = theta[0] * f64::from(label.feature) + theta[1 + label.position];
        let margin = if label.accepted { z } else { -z };
        value += if margin > 0.0 {
            (-margin).exp().ln_1p()
        } else {
            -margin + margin.exp().ln_1p()
        };
    }
    for i in 0..PARAMETERS {
        value += 0.5 * prior_precision(i) * (theta[i] - prior[i]) * (theta[i] - prior[i]);
    }
    value
}

fn solve(mut h: [Parameters; PARAMETERS], mut g: Parameters) -> Parameters {
    for column in 0..PARAMETERS {
        let mut pivot = column;
        for row in column + 1..PARAMETERS {
            if h[row][column].abs() > h[pivot][column].abs() {
                pivot = row;
            }
        }
        h.swap(column, pivot);
        g.swap(column, pivot);
        for row in column + 1..PARAMETERS {
            let factor = h[row][column] / h[column][column];
            let (pivot_rows, remaining_rows) = h.split_at_mut(row);
            let pivot = &pivot_rows[column];
            let current = &mut remaining_rows[0];
            for (value, pivot) in current[column..].iter_mut().zip(&pivot[column..]) {
                *value -= factor * pivot;
            }
            g[row] -= factor * g[column];
        }
    }
    let mut result = [0.0; PARAMETERS];
    for row in (0..PARAMETERS).rev() {
        let mut sum = g[row];
        for k in row + 1..PARAMETERS {
            sum -= h[row][k] * result[k];
        }
        result[row] = sum / h[row][row];
    }
    result
}

pub fn fit(labels: &[Label], start: Acceptance) -> Acceptance {
    let prior = parameters_of(PRIOR);
    let mut theta = parameters_of(start);
    let mut current = objective(labels, &theta, &prior);
    for _ in 0..16 {
        let mut gradient = [0.0; PARAMETERS];
        let mut hessian = [[0.0; PARAMETERS]; PARAMETERS];
        for label in labels {
            let b = 1 + label.position;
            let feature = f64::from(label.feature);
            let p = 1.0 / (1.0 + (-(theta[0] * feature + theta[b])).exp());
            let residual = p - f64::from(label.accepted);
            let weight = p * (1.0 - p);
            gradient[0] += residual * feature;
            gradient[b] += residual;
            hessian[0][0] += weight * feature * feature;
            hessian[0][b] += weight * feature;
            hessian[b][0] += weight * feature;
            hessian[b][b] += weight;
        }
        for i in 0..PARAMETERS {
            gradient[i] += prior_precision(i) * (theta[i] - prior[i]);
            hessian[i][i] += prior_precision(i);
        }
        let step = solve(hessian, gradient);
        let mut next = [0.0; PARAMETERS];
        let mut value = current;
        let mut scale = 1.0;
        let mut moved = false;
        for _ in 0..30 {
            for i in 0..PARAMETERS {
                next[i] = theta[i] - scale * step[i];
            }
            value = objective(labels, &next, &prior);
            if value <= current {
                moved = true;
                break;
            }
            scale *= 0.5;
        }
        if !moved {
            break;
        }
        let mut largest: f64 = 0.0;
        for i in 0..PARAMETERS {
            largest = largest.max((next[i] - theta[i]).abs());
        }
        theta = next;
        current = value;
        if largest < 1.0e-9 {
            break;
        }
    }
    let mut result = Acceptance {
        slope: theta[0] as f32,
        intercepts: [0.0; POSITIONS],
    };
    for position in 0..POSITIONS {
        result.intercepts[position] = theta[1 + position] as f32;
    }
    result
}
