//! The daily cap on what hybrid pairs spend on their hosted halves.
//!
//! Today's total is read once from `crate::usage`'s ledger at startup and
//! kept in memory after that. A request reserves an estimate before it is
//! sent, and what it is found to owe replaces that when it ends, so requests
//! in flight count against the cap too. While the total is under the cap the
//! next request is let through: the cap can be passed by the last one, not by
//! a burst.

use std::collections::HashSet;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};

use chrono::NaiveDate;

use crate::hybrid::Estimate;
use crate::usage::{hybrid_spend, LedgerLine, Rate, Tokens};

/// Most models remembered as already warned about.
const MAX_WARNED: usize = 256;

pub(super) struct Spend {
    /// Billionths of a dollar, like every amount here.
    pub(super) cap: u64,
    today: fn() -> NaiveDate,
    day: Mutex<Day>,
    warned: Mutex<HashSet<String>>,
}

struct Day {
    date: NaiveDate,
    spent: u64,
    reserved: u64,
}

fn local_today() -> NaiveDate {
    chrono::Local::now().date_naive()
}

impl Spend {
    /// A cap of `cap` a day, with what the ledger at `path` says today spent.
    pub(super) fn load(cap: u64, path: &Path) -> std::io::Result<Arc<Self>> {
        Self::load_with(cap, path, local_today)
    }

    pub(super) fn load_with(
        cap: u64,
        path: &Path,
        today: fn() -> NaiveDate,
    ) -> std::io::Result<Arc<Self>> {
        let lines: Vec<LedgerLine> = crate::promptlog::read_lines(path)?;
        let date = today();
        Ok(Arc::new(Self {
            cap,
            today,
            day: Mutex::new(Day {
                date,
                spent: hybrid_spend(&lines, date),
                reserved: 0,
            }),
            warned: Mutex::default(),
        }))
    }

    fn lock(&self) -> MutexGuard<'_, Day> {
        self.day.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The current day's totals. Only a later date starts a new day, so a
    /// clock set back does not forget what was spent.
    fn current(&self) -> MutexGuard<'_, Day> {
        let today = (self.today)();
        let mut day = self.lock();
        if today > day.date {
            *day = Day {
                date: today,
                spent: 0,
                reserved: 0,
            };
        }
        day
    }

    /// What was spent today, without what is only reserved.
    pub(super) fn spent(&self) -> u64 {
        self.current().spent
    }

    /// What was spent today and what is reserved.
    #[cfg(test)]
    pub(super) fn total(&self) -> u64 {
        let day = self.current();
        day.spent + day.reserved
    }

    fn take(self: &Arc<Self>, mut day: MutexGuard<'_, Day>, amount: u64) -> Reservation {
        day.reserved = day.reserved.saturating_add(amount);
        Reservation {
            spend: self.clone(),
            date: day.date,
            amount,
            owed: 0,
            kept: 0,
        }
    }

    /// Reserves `amount` whatever the total: a request the caller pinned.
    pub(super) fn reserve(self: &Arc<Self>, amount: u64) -> Reservation {
        self.take(self.current(), amount)
    }

    /// Reserves `amount` if the day's total is under the cap, else returns
    /// that total.
    pub(super) fn try_reserve(self: &Arc<Self>, amount: u64) -> Result<Reservation, u64> {
        let day = self.current();
        let total = day.spent.saturating_add(day.reserved);
        if total >= self.cap {
            return Err(total);
        }
        Ok(self.take(day, amount))
    }

    /// Whether `model` has not been warned about yet.
    pub(super) fn warn_once(&self, model: &str) -> bool {
        let mut warned = self.warned.lock().unwrap_or_else(|e| e.into_inner());
        warned.len() < MAX_WARNED && warned.insert(model.to_string())
    }
}

/// One request's estimate, held against the cap until this drops, when what
/// the request is known to owe by then takes its place: at first nothing.
pub(super) struct Reservation {
    spend: Arc<Spend>,
    date: NaiveDate,
    amount: u64,
    owed: u64,
    /// What of `owed` is final.
    kept: u64,
}

impl Reservation {
    fn owe(&mut self, owed: u64) {
        self.owed = self.kept.saturating_add(owed);
    }

    /// What it owes by now is final, and `amount` is held for what comes next.
    fn keep(&mut self, amount: u64) {
        self.kept = self.owed;
        let before = std::mem::replace(&mut self.amount, self.kept.saturating_add(amount));
        let mut day = self.spend.lock();
        if day.date == self.date {
            day.reserved = day.reserved.saturating_sub(before);
            day.reserved = day.reserved.saturating_add(self.amount);
        }
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        let mut day = self.spend.lock();
        // A new day started without it.
        if day.date == self.date {
            day.reserved = day.reserved.saturating_sub(self.amount);
            day.spent = day.spent.saturating_add(self.owed);
        }
    }
}

/// What one request owes as it goes, so that it is counted right wherever it
/// ends: a provider bills a prompt it accepted and the output up to a
/// disconnect.
pub(super) struct Bill {
    reservation: Reservation,
    estimate: Estimate,
    /// Times it was sent to the provider and not refused.
    open: u32,
    answered: bool,
    reply_bytes: u64,
}

impl Bill {
    pub(super) fn new(reservation: Reservation, estimate: Estimate) -> Self {
        Self {
            reservation,
            estimate,
            open: 0,
            answered: false,
            reply_bytes: 0,
        }
    }

    /// On its way to the provider, which may accept it: the prompt.
    pub(super) fn sent(&mut self) {
        self.open += 1;
        if !self.answered {
            self.reservation.owe(self.estimate.cut_short(None, 0));
        }
    }

    /// Never reached the provider, or got an error status: nothing.
    pub(super) fn refused(&mut self) {
        self.open = self.open.saturating_sub(1);
        if self.open == 0 {
            self.reservation.owe(0);
        }
    }

    /// Got a success status: the whole estimate, as how much of the reply was
    /// read is not known until it is relayed.
    pub(super) fn answered(&mut self) {
        self.answered = true;
        self.reservation.owe(self.estimate.most());
    }

    /// `bytes` more of the reply went to the client: the prompt and the
    /// output so far.
    pub(super) fn relayed(&mut self, bytes: usize) {
        self.reply_bytes = self.reply_bytes.saturating_add(bytes as u64);
        self.cut_short(None);
    }

    /// The same, with what the provider `reported` of the prompt and its rate.
    pub(super) fn cut_short(&mut self, reported: Option<(Tokens, Rate)>) {
        if self.open > 0 {
            let owed = self.estimate.cut_short(reported, self.reply_bytes);
            self.reservation.owe(owed);
        }
    }

    /// The reply is whole and reported no usage: the whole estimate, or a
    /// provider that never reports any would never reach the cap.
    pub(super) fn unreported(&mut self) {
        if self.open > 0 {
            self.reservation.owe(self.estimate.most());
        }
    }

    /// The reply's usage came to `cost`.
    pub(super) fn cost(&mut self, cost: u64) {
        self.reservation.owe(cost);
    }

    /// The reply is settled and the model is asked again, with `added_bytes`
    /// more than before: a request of its own, past the cap or not.
    pub(super) fn again(&mut self, added_bytes: u64) {
        self.estimate.grow(added_bytes);
        self.reservation.keep(self.estimate.most());
        self.open = 0;
        self.answered = false;
        self.reply_bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hybrid::Reply;
    use std::cell::Cell;

    thread_local! {
        static TODAY: Cell<u32> = const { Cell::new(10) };
    }

    fn date(day: u32) -> NaiveDate {
        NaiveDate::from_ymd_opt(2026, 3, day).unwrap()
    }

    fn spend(cap: u64) -> Arc<Spend> {
        Spend::load_with(cap, Path::new("no-such-ledger"), || date(TODAY.get())).unwrap()
    }

    fn settle(mut reservation: Reservation, owed: u64) {
        reservation.owe(owed);
    }

    /// 100 tokens in and at most 100 out, a billionth of a dollar each.
    fn bill(spend: &Arc<Spend>) -> Bill {
        let mut model = crate::providers::Model::new("m");
        model.cost = Some(crate::providers::Cost::flat(0.001, 0.001));
        model.max_output = Some(100);
        let estimate = Estimate::of(&model, Some(400), Reply::default()).unwrap();
        Bill::new(spend.reserve(estimate.most()), estimate)
    }

    /// What a request that went through `steps` and then ended counts as.
    fn counted(steps: impl FnOnce(&mut Bill)) -> u64 {
        let spend = spend(1);
        let mut bill = bill(&spend);
        steps(&mut bill);
        assert_eq!(spend.total(), 200, "reserved until it ends");
        drop(bill);
        assert_eq!(spend.total(), spend.spent());
        spend.spent()
    }

    #[test]
    fn a_request_counts_for_what_the_provider_may_have_done() {
        assert_eq!(counted(|_| ()), 0, "never sent");
        assert_eq!(counted(Bill::unreported), 0, "never sent, answered here");
        assert_eq!(counted(Bill::sent), 100, "sent: the prompt");
        let refused = |b: &mut Bill| {
            b.sent();
            b.refused();
        };
        assert_eq!(counted(refused), 0);
        let answered = |b: &mut Bill| {
            b.sent();
            b.answered();
        };
        assert_eq!(counted(answered), 200, "answered: nobody knows how much");
        let relayed = |bytes| {
            move |b: &mut Bill| {
                answered(b);
                b.relayed(0);
                b.relayed(bytes);
            }
        };
        assert_eq!(counted(relayed(0)), 100);
        assert_eq!(counted(relayed(37)), 110);
        assert_eq!(counted(relayed(1 << 20)), 200, "never past the estimate");
        let whole = |b: &mut Bill| {
            relayed(4)(b);
            b.unreported();
        };
        assert_eq!(counted(whole), 200);
        let priced = |b: &mut Bill| {
            relayed(4)(b);
            b.cost(7);
        };
        assert_eq!(counted(priced), 7);
    }

    /// `/api/embed` sends one request per input.
    #[test]
    fn one_refusal_does_not_forget_the_others() {
        let both = |b: &mut Bill| {
            b.sent();
            b.sent();
            b.refused();
        };
        assert_eq!(counted(both), 100);
        let first_answered = |b: &mut Bill| {
            b.sent();
            b.answered();
            b.sent();
            b.refused();
        };
        assert_eq!(counted(first_answered), 200);
    }

    #[test]
    fn a_reply_already_given_stays_owed_when_the_model_is_asked_again() {
        let spend = spend(1);
        let mut bill = bill(&spend);
        bill.sent();
        bill.answered();
        bill.cost(7);
        bill.again(40);
        assert_eq!(spend.total(), 7 + 210, "the next reply's estimate is held");
        bill.sent();
        bill.refused();
        drop(bill);
        assert_eq!((spend.total(), spend.spent()), (7, 7));
    }

    #[test]
    fn requests_in_flight_count_until_they_settle_or_drop() {
        let spend = spend(100);
        let first = spend.try_reserve(60).ok().unwrap();
        let second = spend.try_reserve(60).ok().unwrap();
        assert_eq!(spend.try_reserve(1).err(), Some(120), "a burst stops here");
        drop(second);
        settle(first, 5);
        assert_eq!(spend.spent(), 5);
        // Nothing is reserved any more: only the 5 spent count.
        let third = spend.try_reserve(95).ok().unwrap();
        assert_eq!(spend.try_reserve(1).err(), Some(100));
        settle(third, 95);
        assert_eq!(spend.spent(), 100);
        assert!(spend.try_reserve(0).is_err());
    }

    /// A cap of $0.50 and replies of $0.15: the fourth passes it, and a larger
    /// burst no further.
    #[test]
    fn a_larger_burst_does_not_pass_the_cap_by_more() {
        let mut model = crate::providers::Model::new("m");
        model.cost = Some(crate::providers::Cost::flat(3.0, 15.0));
        model.max_output = Some(8_000);
        let most = Estimate::of(&model, Some(40_000), Reply::default())
            .unwrap()
            .most();
        assert_eq!(most, 150_000_000);
        let spent = |burst: usize| {
            let spend = spend(500_000_000);
            let start = std::sync::Barrier::new(burst);
            let sent: Vec<Reservation> = std::thread::scope(|scope| {
                let request = || {
                    start.wait();
                    spend.try_reserve(most).ok()
                };
                let burst: Vec<_> = (0..burst).map(|_| scope.spawn(request)).collect();
                burst
                    .into_iter()
                    .filter_map(|request| request.join().unwrap())
                    .collect()
            });
            for reservation in sent {
                settle(reservation, most);
            }
            spend.spent()
        };
        assert_eq!(spent(10), 600_000_000);
        assert_eq!(spent(50), 600_000_000);
    }

    #[test]
    fn a_pinned_request_passes_the_cap_and_still_counts() {
        let spend = spend(10);
        settle(spend.reserve(50), 40);
        assert_eq!(spend.spent(), 40);
        assert_eq!(spend.try_reserve(1).err(), Some(40));
    }

    #[test]
    fn a_cap_of_nothing_lets_nothing_through() {
        assert_eq!(spend(0).try_reserve(0).err(), Some(0));
    }

    #[test]
    fn a_new_day_starts_at_nothing_and_a_clock_set_back_does_not() {
        let spend = spend(100);
        settle(spend.reserve(100), 100);
        let overnight = spend.reserve(30);
        TODAY.set(11);
        assert_eq!(spend.spent(), 0);
        let today = spend.try_reserve(20).ok().unwrap();
        // Yesterday's request neither counts today nor frees today's.
        settle(overnight, 30);
        assert_eq!(spend.lock().reserved, 20);
        settle(today, 20);
        TODAY.set(10);
        assert_eq!(spend.spent(), 20);
    }

    #[test]
    fn todays_spend_is_read_back_from_the_ledger() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(crate::usage::FILE);
        // Noon local, so the day is the same in every time zone.
        let noon = |day: u32| {
            date(day)
                .and_hms_opt(12, 0, 0)
                .unwrap()
                .and_local_timezone(chrono::Local)
                .unwrap()
                .to_rfc3339()
        };
        for (day, hybrid, cost) in [
            (10, Some("queue"), Some(0.25)),
            (10, Some("pinned"), Some(0.5)),
            (10, Some("size"), None),
            // Not a pair's, and not today's.
            (10, None, Some(1.0)),
            (9, Some("size"), Some(2.0)),
        ] {
            let line = serde_json::json!({
                "id": "x", "time": noon(day), "route": "/v1/messages", "model": "m",
                "tokens": { "input": 1, "output": 1 }, "cost": cost, "hybrid": hybrid,
            });
            crate::promptlog::append_line(&path, &line).unwrap();
        }
        let spend = Spend::load_with(1, &path, || date(10)).unwrap();
        assert_eq!(spend.spent(), 750_000_000);
    }

    #[test]
    fn a_model_is_warned_about_once() {
        let spend = spend(1);
        assert!(spend.warn_once("a"));
        assert!(!spend.warn_once("a"));
        assert!(spend.warn_once("b"));
    }
}
