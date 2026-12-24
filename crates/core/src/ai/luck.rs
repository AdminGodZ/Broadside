//! Taking the luck out of a score.
//!
//! A game swings by about eight shots, nearly all of it chance: whether a
//! shot at a cell that holds a ship one time in three happens to hit. But
//! when fleets are placed at random the engine knows that chance exactly, so
//! it can work out how lucky each shot was: how much shorter or longer than
//! expected the game got when the outcome became known. Taking that off the
//! number of shots leaves a score with the same average and a fraction of
//! the spread.
//!
//! The average is untouched however badly the length of the game is judged:
//! the judgement of the outcome that came, less the mean judgement over all
//! outcomes by their exact chances, is zero on average, shot by shot. A good
//! judgement only makes the scores quieter.
//!
//! This holds for fleets placed uniformly at random, and for nothing else.

use super::engine::{Broadside, Prior};
use super::net::{Acts, Input, Net};
use super::search::{self, Tree};
use crate::game::{Knowledge, Outcome};
use crate::posterior::Posterior;
use std::sync::Arc;

pub struct Judge {
    net: Arc<Net>,
    /// Sees positions the way the network was trained to.
    eyes: Broadside,
    /// Positions with at most this many placements left are judged by
    /// playing them out over every placement.
    limit: usize,
    /// The symmetry the network sees the board under.
    pub turn: usize,
    acts: Box<Acts>,
    /// The position the last shot led to, as the network saw it.
    came: Option<(Knowledge, Box<Input>, Box<Acts>)>,
}

impl Judge {
    pub fn new(net: Arc<Net>, limit: usize) -> Self {
        Self {
            net,
            eyes: Broadside {
                learner: None,
                ..Broadside::new()
            },
            limit,
            turn: 0,
            acts: Default::default(),
            came: None,
        }
    }

    /// Whether this judge thinks with `net` itself.
    pub fn shares(&self, net: &Arc<Net>) -> bool {
        Arc::ptr_eq(&self.net, net)
    }

    /// The network's view of `k` and what it made of it, if `k` is the
    /// position that the shot judged last led to.
    pub fn take(&mut self, k: &Knowledge) -> Option<(Box<Input>, Box<Acts>)> {
        let (_, x, a) = self.came.take_if(|c| c.0 == *k)?;
        Some((x, a))
    }

    /// Shots the network expects the rest of the game to take.
    pub fn expects(&mut self, k: &Knowledge) -> f64 {
        self.look(k).map_or(0.0, |x| x.1)
    }

    fn look(&mut self, k: &Knowledge) -> Option<(Box<Input>, f64)> {
        if k.won() {
            return None;
        }
        let x = self.eyes.view(k, self.turn);
        let x = Box::new(x.expect("reports that fit some fleet"));
        self.net.forward(&x, &mut self.acts);
        let v = self.net.value(&self.acts).0 as f64;
        Some((x, v))
    }

    /// How many shots longer than expected the game became when the shot at
    /// `cell` had `outcome`.
    pub fn luck(&mut self, k: &Knowledge, cell: usize, outcome: Outcome) -> f64 {
        let p = Posterior::cached(k, 1);
        if let Some(worlds) = search::worlds(k, &p, self.limit, Prior::NONE) {
            let mut tree = Tree::new(&worlds, self.eyes.search);
            let by = tree.outcomes(cell, k.hits.0);
            let came = match outcome {
                Outcome::Miss => 0,
                Outcome::Hit => 1,
                Outcome::Sunk(s) => 2 + s.index(),
            };
            let total: f64 = by.iter().map(|o| o.0).sum();
            return by[came].1 - by.iter().map(|o| o.0 * o.1).sum::<f64>() / total;
        }
        if p.cells[cell] == 0 {
            return 0.0;
        }
        // The miss comes last: its posterior follows from the others'.
        let outcomes = k.occupied_outcomes(cell).into_iter().chain([Outcome::Miss]);
        let outcomes: Vec<(Outcome, Knowledge, u64)> = outcomes
            .filter_map(|o| {
                let mut after = *k;
                after.record(cell, o);
                let layouts = Posterior::cached(&after, 1).layouts;
                (layouts > 0).then_some((o, after, layouts))
            })
            .collect();
        if outcomes.len() == 1 {
            return 0.0;
        }
        let (mut mean, mut came) = (0.0, 0.0);
        for (o, after, layouts) in outcomes {
            let seen = self.look(&after);
            let v = seen.as_ref().map_or(0.0, |x| x.1);
            mean += layouts as f64 / p.layouts as f64 * v;
            if o == outcome {
                came = v;
                self.came = seen.map(|(x, _)| (after, x, std::mem::take(&mut self.acts)));
            }
        }
        came - mean
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{Board, Layout};
    use crate::rng::Rng;

    /// Whatever the judgement, the luck of a shot averages to nothing over
    /// the layouts still possible.
    #[test]
    fn luck_averages_to_nothing() {
        let mut rng = Rng::new(21);
        let mut net = Net::zeros();
        for w in &mut net.w {
            *w = (rng.f64() as f32 - 0.5) * 0.2;
        }
        let net = Arc::new(net);
        for limit in [0, 3000] {
            let mut judge = Judge::new(net.clone(), limit);
            let mut checked = 0;
            while checked < 6 {
                let mut board = Board::new(Layout::random(&mut rng));
                let mut k = Knowledge::new();
                for _ in 0..45 {
                    let c = rng.pick_bit(k.unknown().0);
                    k.record(c, board.fire(c));
                }
                let p = Posterior::compute(&k);
                let Some(worlds) = p.enumerate_afloat(&k, 3000) else {
                    continue;
                };
                let cell = rng.pick_bit(k.unknown().0);
                let (mut sum, mut spread) = (0.0, 0.0);
                for (slots, n) in worlds {
                    let ships = slots.iter().enumerate().filter_map(|(s, slot)| {
                        let len = crate::fleet::LENGTHS[s];
                        slot.map(|i| (s, crate::fleet::SEGMENTS[len][i as usize]))
                    });
                    let struck = ships.into_iter().find(|x| x.1 >> cell & 1 == 1);
                    let o = match struck {
                        None => Outcome::Miss,
                        Some((s, m)) if m & !(k.hits.0 | 1 << cell) == 0 => {
                            Outcome::Sunk(crate::Ship::from_index(s))
                        }
                        Some(_) => Outcome::Hit,
                    };
                    let luck = judge.luck(&k, cell, o);
                    sum += n as f64 * luck;
                    spread += n as f64 * luck.abs();
                }
                assert!(sum.abs() <= 1e-4 * spread.max(1.0), "{sum} of {spread}");
                checked += 1;
            }
        }
    }
}
