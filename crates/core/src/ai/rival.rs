//! Placing against the opponent as it plays, not as it might.
//!
//! What an opponent knows of us is public: the fleets we have shown and the
//! shots it has fired. So copies of the shooters it could be are kept, taught
//! by the same games, and believed by how well each explains the shots the
//! opponent really fired. Before a game, fleets of every kind are drawn and
//! played out against the copies, the best are bred further, and one of those
//! that last longest is placed.
//!
//! A copy that learns moves with the opponent: once it has caught on to a
//! kind of fleet, that fleet falls quickly in the trials too, and another
//! kind is placed. One of several good fleets is taken, out of new draws
//! every game, so that knowing the method does not give the fleet away.

use super::Shooter;
use super::baseline::{Density, HuntTarget};
use super::engine::{self, Broadside, Search, Step};
use super::habits::Habits;
use super::net::{self, Net};
use crate::bitboard::{Bits, CELLS};
use crate::fleet::{SHIPS, SLOTS};
use crate::game::{Board, Knowledge, Layout};
use crate::rng::Rng;
use crate::sim::play_out;
use std::collections::HashMap;
use std::sync::Arc;

/// Shots that no model explains are put down to whim this often.
const WHIM: f64 = 0.1;
/// What a shot's evidence counts for. The models are no more than sketches
/// of a real opponent: a mixture of them is often the better guess.
const TEMPER: f64 = 0.3;
/// How much of a game's evidence still counts a game later.
const FADE: f64 = 0.8;
/// A model believed less than this is not worth playing against.
const UNLIKELY: f64 = 0.05;

/// How surely a model fires at the cell it likes best: this is the power its
/// scores are raised to, near enough.
const SHARP: f64 = 12.0;

/// Fleets that further ones are bred from.
const PARENTS: usize = 8;
/// More trials for each of the fleets that are left at the end.
const FINALS: u32 = 4;
/// How many times as many fleets are tried where no trial is expensive.
const CHEAP: usize = 8;
/// Shots into a game up to which different fleets lead a model through the
/// same positions often enough to remember what it does there.
const SHARED: u32 = 14;
/// Symmetries of the board a model with a network plays under in trials.
const TURNS: u64 = 2;

/// A shooter the opponent could be.
enum Model {
    /// Exact chances and everything the engine learns, without the search;
    /// judging its shots by the network or by the rules it had before.
    Exact(Box<Broadside>),
    Density(Density),
    /// Around its hits, else anywhere, or on one colour of a checkerboard.
    Hunter(HuntTarget),
}

impl Model {
    fn exact(net: Option<Arc<Net>>) -> Self {
        let base = Broadside::new();
        Model::Exact(Box::new(Broadside {
            search: Search {
                exact_limit: 0,
                last_nodes: 0,
                ..base.search
            },
            net,
            ..base
        }))
    }

    fn shooter(&mut self) -> &mut dyn Shooter {
        match self {
            Model::Exact(e) => e.as_mut(),
            Model::Density(d) => d,
            Model::Hunter(h) => h,
        }
    }

    /// Games played for one trial. One says little, the less the more a
    /// model leaves to chance, but those of the simple models are over in no
    /// time.
    fn games(&self) -> usize {
        match self {
            Model::Exact(_) => 1,
            Model::Density(_) => 2,
            Model::Hunter(_) => 12,
        }
    }

    /// How likely the model is to fire at each cell, near misses included:
    /// an opponent that reasons alike may weigh things a little differently.
    fn odds(&self, k: &Knowledge, rng: &mut Rng) -> [f64; CELLS] {
        let unknown = k.unknown().0;
        let (scores, top, pool) = match self {
            Model::Hunter(h) => {
                let options = h.options(k);
                let each = 1.0 / options.count_ones() as f64;
                return std::array::from_fn(|c| (options >> c & 1) as f64 * each);
            }
            Model::Density(d) => {
                let s = d.scores(k);
                let top = Bits(unknown).map(|c| s[c]).fold(0.0, f64::max);
                (s, top, unknown)
            }
            Model::Exact(e) => match e.consider(k, e.search, rng) {
                Step::Hunt(h) if let Some(net) = &e.net => {
                    let scores = e.judged(net, k, &h);
                    let top = Bits(h.pool).map(|c| scores[c]).fold(f64::MIN, f64::max);
                    let own = scores.map(|s| 1.0 + (s - top) / SHARP);
                    (own, 1.0, h.pool)
                }
                Step::Hunt(h) => {
                    let top = Bits(h.pool).map(|c| h.scores[c]).fold(0.0, f64::max);
                    (h.scores, top, h.pool)
                }
                Step::Shot(c) => return std::array::from_fn(|x| (x == c) as u8 as f64),
                Step::Search(_) => unreachable!("the search is off"),
            },
        };
        let pull = |c: usize| match pool >> c & 1 {
            0 => 0.0,
            _ => (SHARP * (scores[c] / top.max(1e-300) - 1.0)).exp(),
        };
        let z: f64 = (0..CELLS).map(pull).sum();
        std::array::from_fn(|c| pull(c) / z)
    }
}

pub struct Rivals {
    models: Vec<Model>,
    /// ln of the belief in each, up to a constant.
    belief: Vec<f64>,
    start: Vec<f64>,
}

impl Default for Rivals {
    fn default() -> Self {
        Self::new()
    }
}

impl Rivals {
    pub fn new() -> Self {
        let off = HuntTarget {
            shift: 1,
            ..HuntTarget::parity()
        };
        let models = vec![
            (Model::exact(Some(net::standard())), 0.2),
            (Model::exact(None), 0.2),
            (Model::Density(Density::default()), 0.25),
            (Model::Hunter(HuntTarget::parity()), 0.17),
            (Model::Hunter(off), 0.08),
            (Model::Hunter(HuntTarget::anywhere()), 0.1),
        ];
        let start: Vec<f64> = models.iter().map(|m| f64::ln(m.1)).collect();
        Self {
            models: models.into_iter().map(|m| m.0).collect(),
            belief: start.clone(),
            start,
        }
    }

    /// The chance that the opponent plays like each model.
    pub fn trust(&self) -> Vec<f64> {
        let top = self
            .belief
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = self.belief.iter().map(|b| (b - top).exp()).collect();
        let z: f64 = w.iter().sum();
        w.iter().map(|w| w / z).collect()
    }

    /// After a game: our fleet and the opponent's shots at it, in order.
    pub fn observe(&mut self, layout: &Layout, shots: &[usize]) {
        // Only for choices the engine leaves to chance; none matter here.
        let mut rng = Rng::new(0x21BA1);
        for (b, s) in self.belief.iter_mut().zip(&self.start) {
            *b = s + FADE * (*b - s);
        }
        let mut board = Board::new(*layout);
        let mut k = Knowledge::new();
        for &c in shots {
            let blind = WHIM / k.unknown().count() as f64;
            for (m, b) in self.models.iter().zip(&mut self.belief) {
                *b += TEMPER * ((1.0 - WHIM) * m.odds(&k, &mut rng)[c] + blind).ln();
            }
            k.record(c, board.fire(c));
        }
        for m in &mut self.models {
            m.shooter().learn(layout, shots);
        }
    }

    /// The best `keep` of the fleets drawn by `draw` and of others bred from
    /// them, by how often they would hold out against the models; one of
    /// them is to be placed. About `draws` fleets are tried, two at least.
    pub fn hardest(
        &mut self,
        draws: usize,
        keep: usize,
        rng: &mut Rng,
        mut draw: impl FnMut(usize, &mut Rng) -> Layout,
    ) -> Vec<Layout> {
        let trust = self.trust();
        let likely: Vec<(usize, f64)> = trust
            .into_iter()
            .enumerate()
            .filter(|t| t.1 >= UNLIKELY)
            .collect();
        let exact = |m: &Model| matches!(m, Model::Exact(_));
        let draws = match likely.iter().any(|l| exact(&self.models[l.0])) {
            true => draws.max(2),
            false => draws.max(2) * CHEAP,
        };
        let mut seen = Seen::new();
        // How well a fleet did so far, summed over its trials.
        let mut field: Vec<(f64, u32, Layout)> = Vec::with_capacity(draws);
        let models = &mut self.models;
        let mut trial = |entry: &mut (f64, u32, Layout), last: bool, rng: &mut Rng| {
            for &(i, w) in &likely {
                let n = models[i].games();
                let held: f64 = (0..n)
                    .map(|_| holds(models[i].play(i, last, entry.2, &mut seen, rng)))
                    .sum();
                entry.0 += w * held / n as f64;
            }
            entry.1 += 1;
        };
        let rank = |field: &mut Vec<(f64, u32, Layout)>| {
            field.sort_by(|a, b| (b.0 / b.1 as f64).total_cmp(&(a.0 / a.1 as f64)));
        };
        // Half are drawn; the others follow the best so far, one ship moved.
        for round in 0..3 {
            for i in 0..if round == 0 { draws / 2 } else { draws / 4 } {
                let layout = match round {
                    0 => draw(i, rng),
                    _ => moved(&field[i % PARENTS.min(draws / 2)].2, rng),
                };
                let mut entry = (0.0, 0, layout);
                trial(&mut entry, false, rng);
                field.push(entry);
            }
            rank(&mut field);
        }
        field.truncate((4 * keep).min(draws / 5).max(keep));
        for entry in &mut field {
            for _ in 0..FINALS {
                trial(entry, true, rng);
            }
        }
        rank(&mut field);
        field.truncate(keep);
        field.into_iter().map(|f| f.2).collect()
    }
}

/// What the models do in positions met before, during one search for a fleet.
type Seen = HashMap<(usize, bool, usize, Knowledge), Vec<(u8, f64)>>;

impl Model {
    /// Shots the model, number `i`, needs to sink `layout`. What the engine
    /// believes about the spacing of our ships triples the work and changes
    /// little; it is taken into account when it matters, among the `last`
    /// fleets and for the rules, which leave nothing to chance.
    fn play(
        &mut self,
        i: usize,
        last: bool,
        layout: Layout,
        seen: &mut Seen,
        rng: &mut Rng,
    ) -> u32 {
        let Model::Exact(e) = self else {
            return play_out(self.shooter(), layout, rng);
        };
        let all = last && e.net.is_none();
        let habits = e.habits;
        if !all {
            e.habits = Habits::neutral();
        }
        e.turn = rng.below(TURNS) as usize;
        let (mut board, mut k) = (Board::new(layout), Knowledge::new());
        while !k.won() {
            let c = if k.shots_fired() < SHARED {
                let options = seen
                    .entry((i, all, e.turn, k))
                    .or_insert_with(|| e.leaning(&k, rng));
                engine::draw(options, rng)
            } else {
                engine::draw(&e.leaning(&k, rng), rng)
            };
            k.record(c, board.fire(c));
        }
        e.habits = habits;
        k.shots_fired()
    }
}

/// The chance that our own shots sink the opponent before it has fired
/// `shots`: they take about 44, give or take 8.
fn holds(shots: u32) -> f64 {
    1.0 / (1.0 + ((44.0 - shots as f64) / 4.5).exp())
}

/// `layout` with one ship somewhere else.
fn moved(layout: &Layout, rng: &mut Rng) -> Layout {
    loop {
        let mut slots = layout.slots;
        slots[rng.below(SHIPS as u64) as usize] = rng.below(SLOTS as u64) as u8;
        if slots != layout.slots
            && let Some(l) = Layout::new(slots)
        {
            return l;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Games of `shooter` against random fleets, watched by new rivals.
    fn watched(shooter: &mut dyn Shooter, games: usize) -> Rivals {
        let (mut rivals, mut rng) = (Rivals::new(), Rng::new(3));
        for _ in 0..games {
            let layout = Layout::random(&mut rng);
            let shots = crate::sim::play_game(shooter, layout, &mut rng);
            rivals.observe(&layout, &shots);
        }
        rivals
    }

    #[test]
    fn opponents_are_told_apart_by_their_shots() {
        let mut opponents: [(usize, Box<dyn Shooter>); 3] = [
            (2, Box::new(Density::default())),
            (3, Box::new(HuntTarget::parity())),
            (5, Box::new(HuntTarget::anywhere())),
        ];
        for (i, shooter) in &mut opponents {
            let trust = watched(shooter.as_mut(), 3).trust();
            assert!((trust.iter().sum::<f64>() - 1.0).abs() < 1e-9);
            assert!(trust[*i] > 0.8, "opponent {i}: {trust:?}");
        }
    }

    #[test]
    fn fleets_that_pass_the_trials_last_longer() {
        let mut density = Density::default();
        let mut rivals = watched(&mut density, 3);
        let mut rng = Rng::new(8);
        let mut mean = |fleets: &[Layout]| {
            let shots: usize = fleets
                .iter()
                .map(|&l| play_out(&mut density, l, &mut rng) as usize)
                .sum();
            shots as f64 / fleets.len() as f64
        };
        let mut draws = Rng::new(9);
        let random: Vec<Layout> = (0..400).map(|_| Layout::random(&mut draws)).collect();
        let hard: Vec<Layout> = (0..8)
            .flat_map(|_| rivals.hardest(60, 5, &mut draws, |_, rng| Layout::random(rng)))
            .collect();
        assert_eq!(hard.len(), 40);
        let (hard, random) = (mean(&hard), mean(&random));
        assert!(hard > random + 3.0, "{hard} against {random}");
    }

    #[test]
    fn few_draws_are_enough_for_a_fleet() {
        let (mut rivals, mut rng) = (Rivals::new(), Rng::new(13));
        for draws in 0..4 {
            let fleets = rivals.hardest(draws, 5, &mut rng, |_, rng| Layout::random(rng));
            assert!(!fleets.is_empty(), "{draws} draws");
        }
    }

    #[test]
    fn a_moved_fleet_differs_in_one_ship() {
        let mut rng = Rng::new(10);
        for _ in 0..200 {
            let l = Layout::random(&mut rng);
            let m = moved(&l, &mut rng);
            assert!(Layout::new(m.slots).is_some());
            let differ = (0..SHIPS).filter(|&s| l.slots[s] != m.slots[s]).count();
            assert_eq!(differ, 1);
        }
    }

    /// Remembering positions must not change what a model does there.
    #[test]
    fn a_model_plays_like_the_engine_it_copies() {
        let mut rng = Rng::new(11);
        let mut model = Model::exact(None);
        let mut engine = Broadside::greedy();
        engine.search = Search {
            exact_limit: 0,
            last_nodes: 0,
            ..Broadside::new().search
        };
        let (mut seen, mut sums) = (Seen::new(), [0.0; 2]);
        for _ in 0..60 {
            let l = Layout::random(&mut rng);
            sums[0] += model.play(1, true, l, &mut seen, &mut rng) as f64 / 60.0;
            sums[1] += play_out(&mut engine, l, &mut rng) as f64 / 60.0;
        }
        assert!(!seen.is_empty());
        // Alike but for ties, which both leave to chance.
        assert!((sums[0] - sums[1]).abs() < 3.0, "{sums:?}");
    }
}
