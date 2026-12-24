//! Placing against the opponent as it plays, not as it might.
//!
//! What an opponent knows of us is public: the fleets we have shown and the
//! shots it has fired. So copies of the shooters it could be are kept, taught
//! by the same games, and believed by how well each explains the shots the
//! opponent really fired. Before a game, fleets of every kind are drawn and
//! played out against the copies, and one of those that last longest is
//! placed.
//!
//! A copy that learns moves with the opponent: once it has caught on to a
//! kind of fleet, that fleet falls quickly in the trials too, and another
//! kind is placed. One of several good fleets is taken, out of new draws
//! every game, so that knowing the method does not give the fleet away.

use super::Shooter;
use super::baseline::{Density, HuntTarget};
use super::engine::{Broadside, Search, Step};
use crate::bitboard::{Bits, CELLS};
use crate::game::{Board, Knowledge, Layout};
use crate::rng::Rng;
use crate::sim::play_out;

/// Shots that no model explains are put down to whim this often.
const WHIM: f64 = 0.1;
/// What a shot's evidence counts for. The models are no more than sketches
/// of a real opponent: a mixture of them is often the better guess.
const TEMPER: f64 = 0.3;
/// How much of a game's evidence still counts a game later.
const FADE: f64 = 0.8;
/// A model believed less than this is not worth playing against.
const UNLIKELY: f64 = 0.05;

/// Trials of each finalist against the models themselves.
const FINALS: u32 = 2;

/// A shooter the opponent could be.
enum Model {
    /// Exact chances and everything the engine learns, without the search.
    Exact(Box<Broadside>),
    Density(Density),
    /// Around its hits, else anywhere, or on one colour of a checkerboard.
    Hunter(HuntTarget),
}

impl Model {
    fn exact() -> Self {
        let base = Broadside::new();
        Model::Exact(Box::new(Broadside {
            search: Search {
                exact_limit: 0,
                last_nodes: 0,
                ..base.search
            },
            net: None,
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

    /// The same shooter for a quick trial.
    fn sketch(&self) -> Box<dyn Shooter> {
        match self {
            Model::Exact(e) => Box::new(e.sketch()),
            Model::Density(_) => Box::new(Density::default()),
            Model::Hunter(h) => Box::new(*h),
        }
    }

    /// Games played for one trial, in the first rounds and among the last
    /// few fleets. One game says little, the less the more a model leaves to
    /// chance, but those of the simple models are over in no time.
    fn games(&self) -> [usize; 2] {
        match self {
            Model::Exact(_) => [1, 1],
            Model::Density(_) => [1, 10],
            Model::Hunter(_) => [12, 120],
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
            _ => (12.0 * (scores[c] / top.max(1e-300) - 1.0)).exp(),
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
            (Model::exact(), 0.35),
            (Model::Density(Density::default()), 0.3),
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

    /// The best `keep` of the fleets drawn by `draw`, by the shots the
    /// models need to sink them; one of them is to be placed.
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
        // Shots so far and trials, per fleet.
        let mut field: Vec<(f64, u32, Layout)> =
            (0..draws).map(|i| (0.0, 0, draw(i, rng))).collect();
        let mut quick: Vec<Box<dyn Shooter>> =
            likely.iter().map(|l| self.models[l.0].sketch()).collect();
        let games: Vec<[usize; 2]> = likely.iter().map(|l| self.models[l.0].games()).collect();
        let round = |field: &mut Vec<(f64, u32, Layout)>,
                     trials: u32,
                     last: bool,
                     play: &mut dyn FnMut(usize, Layout) -> f64| {
            for (sum, n, layout) in field.iter_mut() {
                for _ in 0..trials {
                    for (i, &(_, w)) in likely.iter().enumerate() {
                        let n = games[i][last as usize];
                        let shots: f64 = (0..n).map(|_| play(i, *layout)).sum();
                        *sum += w * shots / n as f64;
                    }
                    *n += 1;
                }
            }
            field.sort_by(|a, b| (b.0 / b.1 as f64).total_cmp(&(a.0 / a.1 as f64)));
        };
        // Everyone gets one quick trial against each model and the better
        // third four more.
        let mut sketched = |i: usize, l: Layout| play_out(quick[i].as_mut(), l, rng) as f64;
        round(&mut field, 1, false, &mut sketched);
        field.truncate((draws / 3).max(keep));
        round(&mut field, 4, false, &mut sketched);
        // The finalists meet the models themselves, and that alone counts.
        field.truncate(2 * keep);
        for f in &mut field {
            (f.0, f.1) = (0.0, 0);
        }
        round(&mut field, FINALS, true, &mut |i, l| {
            play_out(self.models[likely[i].0].shooter(), l, rng) as f64
        });
        field.truncate(keep);
        field.into_iter().map(|f| f.2).collect()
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
            (1, Box::new(Density::default())),
            (2, Box::new(HuntTarget::parity())),
            (4, Box::new(HuntTarget::anywhere())),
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
}
