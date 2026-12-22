//! Calendar days and times of day as text (4.3, 5.4): `2027-01-05` and `09:30`. No clock and no time zone.

const MONTHS: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];
const WEEKDAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

/// Days of a 400-year cycle, and from the day the cycles count from (0000-03-01) to 1970-01-01.
const CYCLE: i64 = 146_097;
const TO_1970: i64 = 719_468;

fn digits(b: &[u8]) -> Option<i64> {
    b.iter().try_fold(0, |n, c| {
        c.is_ascii_digit().then(|| n * 10 + i64::from(c - b'0'))
    })
}

fn month_days(year: i64, month: i64) -> i64 {
    match month {
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

/// `YYYY-MM-DD` as days from 1970-01-01: a real day of the years 1 to 9999, in exactly this form. Good dates in this
/// form sort as text.
pub fn parse_date(s: &str) -> Option<i64> {
    let b = s.as_bytes();
    if b.len() != 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let (year, month, day) = (digits(&b[..4])?, digits(&b[5..7])?, digits(&b[8..])?);
    let good =
        year >= 1 && (1..=12).contains(&month) && (1..=month_days(year, month)).contains(&day);
    good.then(|| from_civil(year, month, day))
}

/// A date as a view may hold it: as above, or as `show_date` prints it.
pub fn read_date(s: &str) -> Option<i64> {
    parse_date(s).or_else(|| {
        let (month, rest) = s.split_once(' ')?;
        let (day, year) = rest.split_once(", ")?;
        let month = MONTHS.iter().position(|m| *m == month)? + 1;
        if !matches!(day.len(), 1 | 2) || !matches!(year.len(), 1..=4) {
            return None;
        }
        parse_date(&format!("{year:0>4}-{month:02}-{day:0>2}"))
    })
}

/// The day as `YYYY-MM-DD`, or `None` outside the years 1 to 9999.
pub fn print_date(days: i64) -> Option<String> {
    let (year, month, day) = civil(days);
    (1..=9999)
        .contains(&year)
        .then(|| format!("{year:04}-{month:02}-{day:02}"))
}

/// `Jan 5, 2027`
pub fn show_date(days: i64) -> String {
    let (year, month, day) = civil(days);
    format!("{} {day}, {year}", MONTHS[(month - 1) as usize])
}

/// `Tue`
pub fn show_weekday(days: i64) -> &'static str {
    // 1970-01-01 was a Thursday.
    WEEKDAYS[(days + 4).rem_euclid(7) as usize]
}

/// The year starts on March 1 here, so a leap day is the last day of its year.
fn from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = year - i64::from(month <= 2);
    let cycle = year.div_euclid(400);
    let of_cycle = year.rem_euclid(400);
    let day_of_year = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
    let day_of_cycle = of_cycle * 365 + of_cycle / 4 - of_cycle / 100 + day_of_year;
    cycle * CYCLE + day_of_cycle - TO_1970
}

fn civil(days: i64) -> (i64, i64, i64) {
    let days = days + TO_1970;
    let cycle = days.div_euclid(CYCLE);
    let day_of_cycle = days.rem_euclid(CYCLE);
    let of_cycle =
        (day_of_cycle - day_of_cycle / 1460 + day_of_cycle / 36_524 - day_of_cycle / 146_096) / 365;
    let day_of_year = day_of_cycle - (365 * of_cycle + of_cycle / 4 - of_cycle / 100);
    let from_march = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * from_march + 2) / 5 + 1;
    let month = (from_march + 2) % 12 + 1;
    (of_cycle + cycle * 400 + i64::from(month <= 2), month, day)
}

/// `HH:MM` or `H:MM` of a 24-hour clock as minutes from 00:00.
pub fn parse_time(s: &str) -> Option<i64> {
    let (hour, minute) = s.split_once(':')?;
    if !matches!(hour.len(), 1 | 2) || minute.len() != 2 {
        return None;
    }
    let (hour, minute) = (digits(hour.as_bytes())?, digits(minute.as_bytes())?);
    (hour < 24 && minute < 60).then_some(hour * 60 + minute)
}

/// The time `n` minutes after `minutes`, past midnight too.
pub fn later(minutes: i64, n: i64) -> i64 {
    (minutes + n).rem_euclid(24 * 60)
}

pub fn print_time(minutes: i64) -> String {
    format!("{:02}:{:02}", minutes / 60, minutes % 60)
}
