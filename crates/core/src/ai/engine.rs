//! The Broadside shooter: exact Bayesian inference over every fleet layout,
//! plus search where it pays off.
//!
//! The base policy is greedy: fire at the cell most likely to hold a ship.
//! Greedy is myopic about what a shot teaches, which matters most when few
//! ships remain and they hide in fragmented water. Once the afloat ships have
//! few enough joint placements to list, the engine searches over all of them
//! (see `search`): small positions are solved outright, larger ones compare
//! the likeliest shots by playing each line to the end. Positions too large
//! to list can fall back on rollouts against sampled layouts.

use super::Shooter;
use super::habits::{self, Habits, KINDS, Mix};
use super::hiding::Hiding;
use super::last;
use super::net::{self, Net};
use super::placement::Tilt;
use super::repeats::{Repeats, SlotWeights};
use super::search::{self, Tree};
use crate::bitboard::{Bits, CELLS};
use crate::fleet::{FLEET_CELLS, LENGTHS, SEGMENTS, SHIPS, Ship};
use crate::game::{Knowledge, Layout, Outcome};
use crate::posterior::Posterior;
use crate::rng::Rng;
use crate::symmetry::TRANSFORMS;
use std::sync::Arc;

/// What the shooter expects of the opponent's placement beyond the rules:
/// habits per cell, habits per ship and placement, or both.
#[derive(Clone, Copy, Default)]
pub struct Prior<'a> {
    /// P(layout) ∝ Π e^θ over its cells.
    pub tilt: Option<&'a Tilt>,
    /// ln weight of each ship at each slot.
    pub slots: Option<&'a SlotWeights>,
}

impl Prior<'_> {
    pub const NONE: Prior<'static> = Prior {
        tilt: None,
        slots: None,
    };

    pub fn is_none(&self) -> bool {
        self.tilt.is_none() && self.slots.is_none()
    }

    /// ln weight of `ship` at `slot` when `unknown` are the unshot cells.
    /// Of the tilt only the unshot cells count: every consistent layout
    /// holds all the hit cells, so their weight says nothing.
    #[inline]
    pub fn ln_weight(&self, ship: usize, slot: usize, unknown: u128) -> f64 {
        let cells = self.tilt.map_or(0.0, |t| {
            Bits(SEGMENTS[LENGTHS[ship]][slot] & unknown)
                .map(|c| t.theta[c])
                .sum()
        });
        cells + self.slots.map_or(0.0, |w| w[ship][slot])
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Search {
    /// Search exactly while the afloat ships have at most this many joint
    /// placements (0 = never).
    pub exact_limit: usize,
    /// Most likely cells compared at each searched position.
    pub candidates: usize,
    /// With at most this many placements left, the position is solved for
    /// the optimal shot (0 = never, at most 64)...
    pub solve_worlds: usize,
    /// ...if the solver gets there by opening at most this many positions.
    pub solve_nodes: u64,
    /// Lines of play through positions with at most this many placements
    /// continue with the best of the likeliest cells instead of greedily.
    pub deep_worlds: usize,
    /// Likeliest cells tried at each of those positions.
    pub deep_candidates: usize,
    /// Positions too large to list: search over sampled placements while at
    /// most this many ships are afloat (0 = never).
    pub max_afloat: usize,
    /// Placements sampled per decision.
    pub samples: usize,
    /// The last ship, while none of its cells is hit: the best order to look
    /// for it is searched exactly, opening at most this many positions
    /// (0 = never; see `last`).
    pub last_nodes: u64,
    /// Against an opponent: rollouts of its play that estimate how many
    /// shots it still needs; the search then plays for the win, not for the
    /// fewest shots (0 = ignore the race).
    pub race: usize,
    /// How far, in tenths of a shot, the opponent may stray from the
    /// rollouts' estimate.
    pub spread: usize,
    /// Base bonus for a cell of a smallest cover of the Destroyer's
    /// places (0 = no cover rule). Scaled before search when hunt is on.
    pub cover: f64,
    /// Before the search, prefer a first hit on a short ship and retain
    /// some cover pressure while resolving other hits.
    pub hunt: bool,
    /// Learn whether the opponent hides the Destroyer along the rim or next to a larger ship.
    pub formations: bool,
    /// Test for an exact replay of the previous fleet during play.
    pub replay: bool,
    /// With a network: the symmetries of the board it looks at a position
    /// under, 1 to 8. What it makes of them is averaged.
    pub views: usize,
    /// With a network: 0 always takes the cell it likes best. At 1 the shot is
    /// drawn by the odds it gives the best cells, which costs next to nothing
    /// and keeps an opponent from knowing beforehand where we fire; between
    /// and beyond, the odds are sharpened and flattened.
    pub loose: f64,
}

pub struct Broadside {
    pub threads: usize,
    pub search: Search,
    /// Expected placement habits of the opponent (None = uniform).
    pub prior: Option<Arc<Tilt>>,
    /// Learns the opponent's habits from revealed layouts, replacing `prior`
    /// (None = keep `prior` fixed).
    pub learner: Option<Learner>,
    /// In a game against an opponent: our fleet and what it knows of it.
    pub race: Option<(Layout, Knowledge)>,
    /// What the opponent is believed to do about spacing its ships; learns
    /// from its fleets while `learner` is set.
    pub habits: Habits,
    /// Whether the opponent puts ships back where they lay before; learns
    /// from its fleets while `learner` is set.
    pub repeats: Repeats,
    /// Whether the opponent hides its ships where our hunting comes late;
    /// learns from its fleets and our shots while `learner` is set.
    pub hiding: Hiding,
    /// Judges the shots before the search (None = the hand-made rules).
    pub net: Option<Arc<Net>>,
    /// The symmetry the network sees this game's board under.
    pub turn: usize,
}

/// Learns the opponent's placement habits by model selection.
///
/// Candidates: uniform placement, the tilt family, and free per-cell
/// occupancy shrunk toward uniform by various amounts. Before each revealed
/// layout is counted, every candidate predicts each cell's occupancy and is
/// scored by log-likelihood (prequential scoring), so a model only wins by
/// predicting unseen layouts better. Against a uniform placer, uniform wins and
/// nothing is lost to noise.
#[derive(Clone, Default)]
pub struct Learner {
    seen: Vec<u32>,
    games: u32,
    scores: Vec<f64>,
    targets: Vec<[f64; CELLS]>,
    formations: super::formation::Formations,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Model {
    Tilt(f64),
    PerCell(f64),
}

const MODELS: [Model; 15] = [
    Model::Tilt(0.0),
    Model::Tilt(0.25),
    Model::Tilt(0.5),
    Model::Tilt(0.75),
    Model::Tilt(1.0),
    Model::Tilt(1.25),
    Model::Tilt(1.5),
    Model::Tilt(1.75),
    Model::Tilt(2.0),
    Model::Tilt(2.5),
    Model::Tilt(3.0),
    Model::PerCell(10.0),
    Model::PerCell(30.0),
    Model::PerCell(100.0),
    Model::PerCell(300.0),
];

impl Learner {
    fn predict(&self, i: usize, u: &Posterior) -> [f64; CELLS] {
        match MODELS[i] {
            Model::Tilt(_) => self.targets[i],
            Model::PerCell(k) => {
                let n = self.games as f64;
                let mut out = [0.0; CELLS];
                for (c, o) in out.iter_mut().enumerate() {
                    *o = (self.seen[c] as f64 + k * u.prob(c)) / (n + k);
                }
                out
            }
        }
    }

    /// Scores every model on `layout`, then adds it; returns the best prior.
    fn observe(&mut self, layout: &crate::game::Layout) -> Option<Arc<Tilt>> {
        let u = Posterior::cached(&Knowledge::new(), 1);
        if self.seen.is_empty() {
            self.seen = vec![0; CELLS];
            self.scores = vec![0.0; MODELS.len()];
            self.targets = MODELS
                .iter()
                .map(|m| match *m {
                    Model::Tilt(a) => Tilt::target_occupancy(a),
                    Model::PerCell(_) => [0.0; CELLS],
                })
                .collect();
        }
        self.formations.observe(layout);
        let occupied = layout.occupied();
        for i in 0..MODELS.len() {
            let p = self.predict(i, &u);
            self.scores[i] += (0..CELLS)
                .map(|c| {
                    let q = p[c].clamp(1e-3, 1.0 - 1e-3);
                    if occupied.has(c) {
                        q.ln()
                    } else {
                        (1.0 - q).ln()
                    }
                })
                .sum::<f64>();
        }
        for c in Bits(occupied.0) {
            self.seen[c] += 1;
        }
        self.games += 1;

        let best = (0..MODELS.len())
            .max_by(|&a, &b| self.scores[a].total_cmp(&self.scores[b]).then(b.cmp(&a)))?;
        match MODELS[best] {
            Model::Tilt(0.0) => None,
            Model::Tilt(a) => Some(super::placement::fitted(a)),
            Model::PerCell(_) => {
                // First-order tilt: occupancy scales with e^theta.
                let p = self.predict(best, &u);
                let mut theta = [0.0; CELLS];
                for (c, t) in theta.iter_mut().enumerate() {
                    *t = (p[c] / u.prob(c)).ln();
                }
                Some(Arc::new(Tilt::from_theta(theta)))
            }
        }
    }
}

impl Broadside {
    pub fn new() -> Self {
        Self {
            threads: 1,
            search: Search {
                exact_limit: 200_000,
                candidates: 6,
                solve_worlds: 16,
                solve_nodes: 2_000,
                deep_worlds: 0,
                deep_candidates: 6,
                max_afloat: 0,
                samples: 4000,
                last_nodes: 2_000,
                race: 0,
                spread: 15,
                cover: 0.1,
                hunt: true,
                formations: true,
                replay: true,
                views: 1,
                loose: 0.0,
            },
            prior: None,
            learner: Some(Learner::default()),
            race: None,
            habits: Habits::neutral(),
            repeats: Repeats::new(),
            hiding: Hiding::new(),
            net: Some(net::standard()),
            turn: 0,
        }
    }

    /// The chance of a ship on each unshot cell as the engine sees it, with
    /// everything it has learned about the opponent (0 for shot cells).
    pub fn chances(&self, k: &Knowledge) -> [f64; CELLS] {
        let p = Posterior::cached(k, self.threads);
        let slots = self.slots(k, &p);
        let prior = Prior {
            tilt: self.prior.as_deref(),
            slots: slots.as_deref(),
        };
        let mix = self
            .spacing()
            .and_then(|kinds| Mix::new(k, &p, &kinds, self.threads));
        // Scores are chances under a prior, weights of layouts without.
        let (scores, total) = match (&mix, prior.is_none()) {
            (Some(m), _) => (m.scores(prior, k), m.weight()),
            (None, false) => (cell_scores(&p, prior, k), 1.0),
            (None, true) => (cell_scores(&p, prior, k), p.layouts as f64),
        };
        let unknown = k.unknown();
        let mut out = [0.0; CELLS];
        for c in (0..CELLS).filter(|&c| unknown.has(c) && total > 0.0) {
            out[c] = (scores[c] / total).min(1.0);
        }
        if self.search.replay
            && let Some((mask, odds)) = self.repeats.replay(k, &p)
        {
            for c in Bits(unknown.0) {
                out[c] = (out[c] + odds * ((mask >> c & 1) as f64)) / (1.0 + odds);
            }
        }
        out
    }

    /// What the opponent's habits with single ships (putting them back, or
    /// where we look late) make of each ship's places; `None` for nothing.
    fn slots(&self, k: &Knowledge, p: &Posterior) -> Option<Arc<SlotWeights>> {
        let repeats = if self.search.replay && self.repeats.whole_only() {
            None
        } else {
            self.repeats.weights()
        };
        let mut slots = match (repeats, self.hiding.weights()) {
            (Some(a), Some(b)) => {
                let mut sum = *a;
                for (x, y) in sum.iter_mut().flatten().zip(b.iter().flatten()) {
                    *x += y;
                }
                Some(Arc::new(sum))
            }
            (a, b) => a.or(b),
        };
        if self.search.formations
            && !k.is_sunk(Ship::Destroyer)
            && let Some(l) = &self.learner
            && let Some(row) = l.formations.weights(p)
        {
            let weights = Arc::make_mut(
                slots.get_or_insert_with(|| Arc::new([[0.0; crate::fleet::SLOTS]; SHIPS])),
            );
            for (v, add) in weights[Ship::Destroyer.index()].iter_mut().zip(row) {
                *v += add;
            }
        }
        slots
    }

    /// The belief about the opponent's spacing now; `None` while it is what
    /// the rules alone say.
    pub fn spacing(&self) -> Option<[f64; KINDS]> {
        let kinds = self.habits.belief();
        (kinds != habits::neutral()).then_some(kinds)
    }

    /// No search and no cover rule: always the likeliest cell.
    pub fn greedy() -> Self {
        Self {
            search: Search {
                exact_limit: 0,
                max_afloat: 0,
                last_nodes: 0,
                cover: 0.0,
                hunt: false,
                ..Self::new().search
            },
            net: None,
            ..Self::new()
        }
    }
}

impl Default for Broadside {
    fn default() -> Self {
        Self::new()
    }
}

/// How much each unshot cell is worth shooting: its probability of holding
/// a ship.
///
/// Without a prior these are the exact layout counts. With one, each afloat
/// ship's exact placement counts are reweighted by the prior and renormalized
/// (a product-of-experts approximation: exact constraints, approximate
/// prior). Only a placement's unshot cells count: every consistent layout
/// holds all the hit cells, so their weight says nothing.
pub fn cell_scores(p: &Posterior, prior: Prior, k: &Knowledge) -> [f64; CELLS] {
    shot_scores(p, prior, k, 0.0)
}

/// The first hit on a short ship saves a long hunt later. A placement
/// already hit gets no bonus. Use the same distribution as the heat map,
/// including any opponent prior, and apply the bonus after normalization.
pub(super) fn shot_scores(p: &Posterior, prior: Prior, k: &Knowledge, focus: f64) -> [f64; CELLS] {
    let unknown = k.unknown().0;
    let mut out = if prior.is_none() {
        p.cells.map(|n| n as f64)
    } else {
        [0.0; CELLS]
    };
    for ship in Bits(k.afloat_mask() as u128) {
        let (len, w) = (LENGTHS[ship], &p.ships[ship]);
        let bonus = focus
            * match len {
                2 => 4.0,
                3 => 0.5,
                _ => 0.0,
            };
        if prior.is_none() {
            if bonus > 0.0 {
                for (slot, &count) in w.iter().enumerate().filter(|&(_, &n)| n != 0) {
                    let m = SEGMENTS[len][slot];
                    if m & k.hits.0 == 0 {
                        for c in Bits(m) {
                            out[c] += bonus * count as f64;
                        }
                    }
                }
            }
            continue;
        }
        let log = |slot: usize| prior.ln_weight(ship, slot, unknown);
        let live = || (0..w.len()).filter(|&slot| w[slot] > 0);
        let top = live().map(log).fold(f64::NEG_INFINITY, f64::max);
        let z: f64 = live()
            .map(|slot| w[slot] as f64 * (log(slot) - top).exp())
            .sum();
        for slot in live() {
            let m = SEGMENTS[len][slot];
            let mut v = w[slot] as f64 * (log(slot) - top).exp() / z;
            if m & k.hits.0 == 0 {
                v *= 1.0 + bonus;
            }
            for c in Bits(m & unknown) {
                out[c] += v;
            }
        }
    }
    out
}

/// Highest-scoring cell of `pool`, ties broken at random.
pub fn best_random(pool: u128, scores: &[f64; CELLS], rng: &mut Rng) -> usize {
    let mut best = (f64::NEG_INFINITY, 0u128);
    for c in Bits(pool) {
        if scores[c] > best.0 {
            best = (scores[c], 1 << c);
        } else if scores[c] == best.0 {
            best.1 |= 1 << c;
        }
    }
    rng.pick_bit(best.1)
}

/// Cells whose chance is a smaller share of the favourite's are left out.
const FAINT: f64 = 0.1;

/// The chances of the cells of `pool` when each is as likely as the
/// exponential of its score, divided by `loose`.
pub(super) fn odds(pool: u128, scores: &[f64; CELLS], loose: f64) -> Vec<(u8, f64)> {
    let top = Bits(pool).map(|c| scores[c]).fold(f64::MIN, f64::max);
    let mut out: Vec<(u8, f64)> = Bits(pool)
        .map(|c| (c as u8, ((scores[c] - top) / loose).exp()))
        .filter(|o| o.1 >= FAINT)
        .collect();
    let z: f64 = out.iter().map(|o| o.1).sum();
    for o in &mut out {
        o.1 /= z;
    }
    out
}

/// One of the cells, by their chances.
pub(super) fn draw(odds: &[(u8, f64)], rng: &mut Rng) -> usize {
    let mut r = rng.f64();
    for &(c, p) in odds {
        r -= p;
        if r < 0.0 {
            return c as usize;
        }
    }
    odds[odds.len() - 1].0 as usize
}

/// Highest-scoring cell of `pool`, ties to the lowest cell. Rollouts need a
/// deterministic base policy: with random ties each evaluation is a noisy
/// draw, and picking the best of several noisy estimates selects noise.
pub fn best_det(pool: u128, scores: &[f64; CELLS]) -> usize {
    let mut best = (f64::NEG_INFINITY, usize::MAX);
    for c in Bits(pool) {
        if scores[c] > best.0 {
            best = (scores[c], c);
        }
    }
    best.1
}

/// Unshot cells that hold a ship in every consistent layout, and the lowest
/// one that the same ship holds in every layout.
///
/// The second kind is never wrong to fire at first: it must be hit anyway, and
/// hitting it early can only bring that ship's sinking report forward. A cell
/// that is certain but could belong to different ships is another matter: when
/// it is hit decides which later shot announces which sinking, and that can
/// cost information.
fn certain_cells(p: &Posterior, k: &Knowledge) -> (u128, Option<usize>) {
    let certain = Bits(k.unknown().0)
        .filter(|&c| p.cells[c] == p.layouts)
        .fold(0u128, |m, c| m | 1 << c);
    if certain == 0 {
        return (0, None);
    }
    let by_ship = p.ship_cells();
    let forced = Bits(certain).find(|&c| by_ship.iter().any(|s| s[c] == p.layouts));
    (certain, forced)
}

#[cfg(test)]
/// The base policy's shot: a cell one ship certainly holds, else a certain
/// hit, else the likeliest cell; lowest cell on ties.
fn base_move(k: &Knowledge, p: &Posterior, prior: Prior) -> usize {
    let (certain, forced) = certain_cells(p, k);
    if let Some(c) = forced {
        return c;
    }
    let pool = if certain != 0 { certain } else { k.unknown().0 };
    best_det(pool, &cell_scores(p, prior, k))
}

/// The base policy's shot per position. Rollouts from one decision keep
/// meeting the same positions: before their layouts tell them apart, and
/// where two lines fire the same shots in a different order.
#[cfg(test)]
pub(crate) type BaseMoves = std::collections::HashMap<Knowledge, usize>;

#[cfg(test)]
/// Shots to finish the game from `k`, firing `first` and then following the
/// base policy, when the afloat ships truly lie at `truth` (slot per ship).
pub(crate) fn rollout(
    k: &Knowledge,
    first: usize,
    truth: &[Option<u8>; SHIPS],
    prior: Prior,
    seen: &mut BaseMoves,
) -> u32 {
    let ships: Vec<(usize, u128)> = (0..SHIPS)
        .filter_map(|s| truth[s].map(|slot| (s, SEGMENTS[LENGTHS[s]][slot as usize])))
        .collect();
    let mut k = *k;
    let mut cell = first;
    let mut shots = 0;
    loop {
        let outcome = match ships.iter().find(|(_, m)| m >> cell & 1 == 1) {
            None => Outcome::Miss,
            Some(&(s, m)) if m & !(k.hits.0 | 1 << cell) == 0 => Outcome::Sunk(Ship::from_index(s)),
            Some(_) => Outcome::Hit,
        };
        k.record(cell, outcome);
        shots += 1;
        if k.won() {
            return shots;
        }
        cell = *seen
            .entry(k)
            .or_insert_with(|| base_move(&k, &Posterior::cached(&k, 1), prior));
    }
}

/// Shots the opponent still needs from what it knows, `k`, against our
/// fleet, playing greedily (random ties).
fn opponent_rollout(fleet: &Layout, k: &Knowledge, rng: &mut Rng) -> usize {
    let mut k = *k;
    let mut shots = 0;
    while !k.won() {
        let p = Posterior::cached(&k, 1);
        let (certain, forced) = certain_cells(&p, &k);
        let pool = if certain != 0 { certain } else { k.unknown().0 };
        let cell =
            forced.unwrap_or_else(|| best_random(pool, &cell_scores(&p, Prior::NONE, &k), rng));
        let outcome = match fleet.ship_at(cell) {
            None => Outcome::Miss,
            Some(s) if fleet.ship(s).0 & !(k.hits.0 | 1 << cell) == 0 => Outcome::Sunk(s),
            Some(_) => Outcome::Hit,
        };
        k.record(cell, outcome);
        shots += 1;
    }
    shots
}

impl Broadside {
    /// `lose[t]`: the chance that the opponent sinks us first if we need
    /// `t` more shots, this one included; `None` unless that depends on how
    /// we play from here.
    fn race_odds(&self, k: &Knowledge, rng: &mut Rng) -> Option<Vec<f64>> {
        let (fleet, against) = self.race.as_ref()?;
        let n = self.search.race;
        if n == 0 {
            return None;
        }
        // P(U = u) for the opponent's remaining shots U, each rollout blurred
        // over the counts it can still reach.
        let floor = 17 - against.hits.count() as usize;
        let mut dist = vec![0.0; CELLS + 2];
        let sigma = self.search.spread as f64 / 10.0;
        for _ in 0..n {
            let u = opponent_rollout(fleet, against, rng);
            if sigma == 0.0 || u == 0 {
                dist[u] += 1.0;
                continue;
            }
            let w: Vec<f64> = (floor..=CELLS)
                .map(|v| (-((v as f64 - u as f64) / sigma).powi(2) / 2.0).exp())
                .collect();
            let z: f64 = w.iter().sum();
            for (v, w) in (floor..=CELLS).zip(w) {
                dist[v] += w / z;
            }
        }
        let mut lose = vec![0.0; CELLS + 2];
        for t in 1..lose.len() {
            lose[t] = lose[t - 1] + dist[t - 1] / n as f64;
        }
        // Between the fewest shots we could need and the most.
        let (least, most) = (17 - k.hits.count() as usize, k.unknown().count() as usize);
        let live = lose[least] < 1.0 - 1e-3 && lose[most] > 1e-3;
        // Fewer shots still break ties: they win against any opponent.
        live.then(|| {
            lose.iter()
                .enumerate()
                .map(|(t, l)| l + 1e-3 * t as f64)
                .collect()
        })
    }
}

impl Shooter for Broadside {
    fn learn(&mut self, layout: &crate::game::Layout, shots: &[usize]) {
        if let Some(l) = self.learner.as_mut() {
            self.prior = l.observe(layout);
            self.habits.observe(layout.contact());
            self.repeats.observe(layout);
            self.hiding.observe(layout, shots);
        }
    }

    fn set_threads(&mut self, threads: usize) {
        self.threads = threads.max(1);
    }

    fn race(&mut self, fleet: &Layout, against: &Knowledge) {
        self.race = Some((*fleet, *against));
    }

    fn name(&self) -> String {
        if self.search.exact_limit == 0 && self.search.max_afloat == 0 {
            "greedy".into()
        } else {
            "broadside".into()
        }
    }

    fn choose(&mut self, k: &Knowledge, rng: &mut Rng) -> usize {
        self.choose_inner::<true>(k, rng)
    }
}

impl Broadside {
    /// The browser uses the default exact search. Specialize away the two
    /// optional rollout modes so the worker need not download either one.
    pub fn choose_without_rollouts(&mut self, k: &Knowledge, rng: &mut Rng) -> usize {
        self.choose_inner::<false>(k, rng)
    }

    fn choose_inner<const ROLLOUTS: bool>(&mut self, k: &Knowledge, rng: &mut Rng) -> usize {
        if k.shots_fired() == 0 {
            if self.search.last_nodes > 0 {
                last::new_game();
            }
            if self.net.is_some() {
                // The network is not symmetric to the last digit. Turning
                // the board anew every game keeps the opening from always
                // starting in the same corner.
                self.turn = rng.below(TRANSFORMS as u64) as usize;
            }
        }
        let mut s = self.search;
        if !ROLLOUTS {
            s.race = 0;
            s.max_afloat = 0;
            s.samples = 0;
        }
        let hunt = match self.consider(k, s, rng) {
            Step::Shot(c) => return c,
            Step::Search(worlds) => {
                let mut tree = Tree::new(&worlds, s);
                // Its own random stream (as below): whatever the search draws
                // must not shift the tie-breaks of later moves.
                let race = (self.race.is_some() && s.race > 0)
                    .then(|| self.race_odds(k, &mut Rng::new(rng.next_u64())))
                    .flatten();
                return match race {
                    Some(lose) => tree.choose_for(k.hits.0, self.threads, &lose),
                    None => tree.choose(k.hits.0, self.threads),
                };
            }
            Step::Hunt(h) => h,
        };
        if let Some(net) = &self.net {
            let scores = self.judged(net, k, &hunt);
            if s.loose > 0.0 {
                return draw(&odds(hunt.pool, &scores, s.loose), rng);
            }
            return best_random(hunt.pool, &scores, rng);
        }
        let (scores, pool) = (hunt.scores, hunt.pool);
        let sample = hunt.mix.is_none() && s.samples >= 2;
        if (k.afloat_mask().count_ones() as usize) <= s.max_afloat && sample {
            let mut cands: Vec<usize> = Bits(pool).collect();
            // Stable sort: ties keep the lowest cell first, like `best_det`.
            super::sort_cells(&mut cands, |&a, &b| scores[b].total_cmp(&scores[a]));
            cands.truncate(s.candidates.max(1));
            if cands.len() > 1 {
                let mut own = Rng::new(rng.next_u64());
                let prior = Prior {
                    tilt: self.prior.as_deref(),
                    slots: hunt.slots.as_deref(),
                };
                let worlds = search::sampled(k, &hunt.p, s.samples, prior, &mut own);
                return Tree::new(&worlds, s).choose_sampled(k.hits.0, self.threads, &cands);
            }
        }
        best_random(pool, &scores, rng)
    }

    /// What the network makes of each cell, over all the views it takes: the
    /// more, the better; as logarithms of how readily it would fire there.
    pub(super) fn judged(&self, net: &Net, k: &Knowledge, hunt: &Hunt) -> [f64; CELLS] {
        let q = hunt.chances(k, self.prior.as_deref());
        let views = self.search.views.clamp(1, TRANSFORMS);
        let mut scores = [0.0; CELLS];
        for t in (self.turn..).take(views).map(|t| t % TRANSFORMS) {
            let own = net::unturn(&net.scores(&hunt.input(k, &q, t)), t);
            for (s, o) in scores.iter_mut().zip(own) {
                *s += o / views as f64;
            }
        }
        if views == TRANSFORMS {
            // Cells that mirror each other are now alike but for the
            // rounding. Let chance decide between them.
            scores = scores.map(|s| (s * 1024.0).round() / 1024.0);
        }
        scores
    }

    /// Where it would fire before any search, and how readily: the chances
    /// of an engine that draws its shots, or the ties of one that does not.
    pub(super) fn leaning(&self, k: &Knowledge, rng: &mut Rng) -> Vec<(u8, f64)> {
        let h = match self.consider(k, self.search, rng) {
            Step::Shot(c) => return vec![(c as u8, 1.0)],
            Step::Search(_) => unreachable!("only for engines that do not search"),
            Step::Hunt(h) => h,
        };
        match &self.net {
            Some(net) => odds(h.pool, &self.judged(net, k, &h), 1.0),
            None => {
                let top = Bits(h.pool).map(|c| h.scores[c]).fold(f64::MIN, f64::max);
                let ties: Vec<usize> = Bits(h.pool).filter(|&c| h.scores[c] == top).collect();
                let each = 1.0 / ties.len() as f64;
                ties.into_iter().map(|c| (c as u8, each)).collect()
            }
        }
    }

    /// How the next shot is to be found: outright, by search over the
    /// placements left, or by judgement while they are too many to list.
    pub fn consider(&self, k: &Knowledge, s: Search, rng: &mut Rng) -> Step {
        let p = Posterior::cached(k, self.threads);
        let unknown = k.unknown().0;
        if p.layouts == 0 {
            // Contradictory reports: nothing to reason from.
            return Step::Shot(rng.pick_bit(unknown));
        }
        // A belief about spacing that fits nothing known was wrong: the
        // rules alone are left.
        let mix = self
            .spacing()
            .and_then(|kinds| Mix::new(k, &p, &kinds, self.threads));
        let (certain, forced) = certain_cells(mix.as_ref().map_or(&p, |m| &m.support), k);
        if let Some(c) = forced {
            return Step::Shot(c);
        }
        let replay = if s.replay {
            self.repeats.replay(k, &p)
        } else {
            None
        };
        if let Some((mask, odds)) = replay
            && odds >= 1.0
        {
            // Probe a cell that also has good support if the fleet is new.
            let support = p.cells.map(|w| w as f64);
            return Step::Shot(best_random(mask & unknown, &support, rng));
        }
        let slots = self.slots(k, &p);
        let prior = Prior {
            tilt: self.prior.as_deref(),
            slots: slots.as_deref(),
        };
        // One ship left and no hit on it: every placement in the unshot
        // cells is as likely as any other, and the best order to try them
        // can be found outright.
        let afloat = k.afloat_mask();
        let plain = mix.is_none() && prior.is_none() && (self.race.is_none() || s.race == 0);
        if s.last_nodes > 0 && plain && afloat.count_ones() == 1 {
            let len = LENGTHS[afloat.trailing_zeros() as usize];
            if k.hits.count() as usize + len == FLEET_CELLS as usize
                && let Some(order) = last::best(k.unknown(), len, s.last_nodes)
            {
                return Step::Shot(order.shot);
            }
        }
        let worlds = match &mix {
            Some(m) => m.worlds(k, s.exact_limit, prior),
            None => search::worlds(k, &p, s.exact_limit, prior),
        };
        if let Some(worlds) = worlds {
            return Step::Search(worlds);
        }
        Step::Hunt(Box::new(self.hunt(k, s, p, mix, slots, certain, replay)))
    }

    /// The network's view of a position, whatever the engine would do there,
    /// on the board turned by `t`. `None` for contradictory reports.
    pub fn view(&self, k: &Knowledge, t: usize) -> Option<net::Input> {
        let p = Posterior::cached(k, self.threads);
        if p.layouts == 0 {
            return None;
        }
        let mix = self
            .spacing()
            .and_then(|kinds| Mix::new(k, &p, &kinds, self.threads));
        let (certain, _) = certain_cells(mix.as_ref().map_or(&p, |m| &m.support), k);
        let slots = self.slots(k, &p);
        let hunt = self.hunt(k, self.search, p, mix, slots, certain, None);
        Some(hunt.input(k, &hunt.chances(k, self.prior.as_deref()), t))
    }

    #[allow(clippy::too_many_arguments)]
    fn hunt(
        &self,
        k: &Knowledge,
        s: Search,
        p: Posterior,
        mix: Option<Mix>,
        slots: Option<Arc<SlotWeights>>,
        certain: u128,
        replay: Option<(u128, f64)>,
    ) -> Hunt {
        let prior = Prior {
            tilt: self.prior.as_deref(),
            slots: slots.as_deref(),
        };
        let unknown = k.unknown().0;
        let sunk_len: u32 = (0..SHIPS)
            .filter(|&s| k.sunk[s].is_some())
            .map(|s| LENGTHS[s] as u32)
            .sum();
        let hunting = k.hits.count() == sunk_len;
        let focus = if !s.hunt || certain != 0 {
            0.0
        } else if hunting {
            1.0
        } else {
            0.1
        };
        // With no prior the scores are counts. With a prior they are
        // normalized within each spacing class, just as in `chances`.
        let (mut scores, whole) = match (&mix, prior.is_none()) {
            (Some(m), _) => (m.shot_scores(prior, k, focus), m.weight()),
            (None, false) => (shot_scores(&p, prior, k, focus), 1.0),
            (None, true) => (shot_scores(&p, prior, k, focus), p.layouts as f64),
        };
        let pool = if certain != 0 { certain } else { unknown };
        // Even while following a hit, prefer a probe that also rules out
        // places for an untouched Destroyer. Scale the bonus by the chance
        // that the Destroyer is still untouched.
        let mut cover = 0;
        if s.cover > 0.0 && (hunting || s.hunt) && k.sunk[SHIPS - 1].is_none() && certain == 0 {
            let support = mix.as_ref().map_or(&p, |m| &m.support);
            let live = &support.ships[SHIPS - 1];
            let (mut across, mut down, mut unhit) = (0u128, 0u128, 0u64);
            for (slot, &n) in live.iter().enumerate().filter(|&(_, &n)| n > 0) {
                if SEGMENTS[2][slot] & k.hits.0 == 0 {
                    unhit += n;
                    if slot % 2 == 0 {
                        across |= 1 << (slot / 2);
                    } else {
                        down |= 1 << (slot / 2);
                    }
                }
            }
            let scale = if !s.hunt {
                1.0
            } else if hunting {
                1.5
            } else {
                0.8 * unhit as f64 / support.layouts as f64
            };
            cover = super::cover::cover_cells(across, down);
            for c in Bits(cover) {
                scores[c] += s.cover * scale * whole;
            }
        }
        // Leave ties alone until a replay has at least one chance in a
        // hundred against a fresh fleet.
        if let Some((mask, odds)) = replay
            && odds >= 0.01
        {
            for c in Bits(mask & pool) {
                scores[c] += odds * whole;
            }
        }
        Hunt {
            scores,
            whole,
            pool,
            cover,
            slots,
            mix,
            p,
        }
    }
}

/// How the engine goes about a shot (see `Broadside::consider`).
pub enum Step {
    /// This cell, no question.
    Shot(usize),
    /// Every placement of the ships afloat, listed for the search.
    Search(Vec<search::World>),
    /// Too many placements to list.
    Hunt(Box<Hunt>),
}

/// What there is to judge a shot by before the search.
pub struct Hunt {
    /// How much each cell is worth by the hand-made rules, `whole` being a
    /// certain hit.
    pub scores: [f64; CELLS],
    pub whole: f64,
    /// The cells to choose from.
    pub pool: u128,
    /// The smallest cover of the Destroyer's places.
    pub cover: u128,
    slots: Option<Arc<SlotWeights>>,
    mix: Option<Mix>,
    p: Posterior,
}

impl Hunt {
    /// The chance of each afloat ship at each placement, for an opponent
    /// expected to place by `tilt`.
    pub fn chances(&self, k: &Knowledge, tilt: Option<&Tilt>) -> Box<net::Chances> {
        let slots = self.slots.as_deref();
        slot_chances(&self.p, self.mix.as_ref(), Prior { tilt, slots }, k)
    }

    /// The network's view of the position on the board turned by `t`, with
    /// the ships' chances `q`.
    pub fn input(&self, k: &Knowledge, q: &net::Chances, t: usize) -> net::Input {
        let base = self.scores.map(|s| s / self.whole);
        net::input(k, q, self.p.layouts as f64, self.cover, &base, t)
    }
}

/// The chance of each afloat ship at each placement, under everything
/// believed about the opponent (see `cell_scores`).
fn slot_chances(
    p: &Posterior,
    mix: Option<&Mix>,
    prior: Prior,
    k: &Knowledge,
) -> Box<net::Chances> {
    let mut out: Box<net::Chances> = Box::new([[0.0; crate::fleet::SLOTS]; SHIPS]);
    let mut add = |p: &Posterior, share: f64| {
        let unknown = k.unknown().0;
        for ship in Bits(k.afloat_mask() as u128) {
            let w = &p.ships[ship];
            if prior.is_none() {
                for (o, &n) in out[ship].iter_mut().zip(w.iter()) {
                    *o += (share * n as f64 / p.layouts as f64) as f32;
                }
                continue;
            }
            let logs: Vec<(usize, f64)> = (0..w.len())
                .filter(|&slot| w[slot] > 0)
                .map(|slot| (slot, prior.ln_weight(ship, slot, unknown)))
                .collect();
            let top = logs.iter().map(|x| x.1).fold(f64::NEG_INFINITY, f64::max);
            let weight = |&(slot, log): &(usize, f64)| w[slot] as f64 * (log - top).exp();
            let z: f64 = logs.iter().map(weight).sum();
            for x in &logs {
                out[ship][x.0] += (share * weight(x) / z) as f32;
            }
        }
    };
    match mix {
        None => add(p, 1.0),
        Some(m) => {
            for (kind, share) in m.kinds().into_iter().enumerate() {
                if share > 0.0 {
                    add(&m.posterior(kind), share);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{Board, Layout};

    /// One miss in the middle of an empty board: the smallest cover of the
    /// Destroyer's places is the miss's own colour of the checkerboard.
    fn one_miss() -> (Knowledge, u128) {
        let mut k = Knowledge::new();
        k.record(44, Outcome::Miss);
        let colour = Bits(k.unknown().0)
            .filter(|c| (c / 10 + c % 10) % 2 == 0)
            .fold(0u128, |m, c| m | 1 << c);
        (k, colour)
    }

    #[test]
    fn hunting_keeps_to_a_cover_of_the_destroyer() {
        let (k, colour) = one_miss();
        let mut e = Broadside::new();
        for seed in 0..40 {
            let c = e.choose(&k, &mut Rng::new(seed));
            assert!(colour >> c & 1 == 1, "cell {c} is off the cover");
        }
    }

    #[test]
    fn a_likely_cell_outweighs_the_cover() {
        let (k, colour) = one_miss();
        // An opponent known to keep a ship on cell 45, which is off the
        // cover: the cover's bonus must not stand in the way.
        assert!(colour >> 45 & 1 == 0);
        let mut theta = [0.0; CELLS];
        theta[45] = 6.0;
        let mut e = Broadside {
            prior: Some(Arc::new(Tilt::from_theta(theta))),
            learner: None,
            ..Broadside::new()
        };
        assert_eq!(e.choose(&k, &mut Rng::new(1)), 45);
    }

    #[test]
    fn short_ship_bonuses_only_apply_to_unwounded_placements() {
        let mut k = Knowledge::new();
        k.record(41, Outcome::Hit);
        let mut p = Posterior {
            layouts: 2,
            cells: [0; CELLS],
            ships: Box::new([[0; crate::fleet::SLOTS]; SHIPS]),
        };
        // Destroyer at E2:E3 in one layout, G2:G3 in the other.
        p.ships[Ship::Destroyer.index()][82] = 1;
        p.ships[Ship::Destroyer.index()][122] = 1;
        for c in [41, 42, 61, 62] {
            p.cells[c] = 1;
        }
        let mut theta = [0.0; CELLS];
        theta[61] = 2f64.ln();
        let tilt = Tilt::from_theta(theta);
        for prior in [
            Prior::NONE,
            Prior {
                tilt: Some(&tilt),
                slots: None,
            },
        ] {
            let plain = cell_scores(&p, prior, &k);
            let bonus = shot_scores(&p, prior, &k, 1.0);
            assert_eq!(plain[42], bonus[42]);
            assert_eq!(5.0 * plain[61], bonus[61]);
            assert_eq!(5.0 * plain[62], bonus[62]);
        }
    }

    #[test]
    fn heat_reports_probability_without_the_hunting_bonus() {
        let (k, _) = one_miss();
        let e = Broadside::new();
        let p = Posterior::cached(&k, 1);
        let heat = e.chances(&k);
        for (c, chance) in heat.iter().enumerate() {
            assert_eq!(*chance, p.prob(c));
        }
        let mut replay = Broadside::new();
        let l = Layout::new([0, 40, 80, 120, 160]).unwrap();
        replay.repeats.prior = 0.2;
        replay.repeats.observe(&l);
        let heat = replay.chances(&k);
        assert!(heat[0] > p.prob(0));
        assert_eq!(heat[44], 0.0);
        assert!((heat.iter().sum::<f64>() - 17.0).abs() < 1e-9);
    }

    #[test]
    fn outcome_posteriors_partition_occupied_layouts() {
        let mut rng = Rng::new(3);
        for _ in 0..40 {
            let layout = Layout::random(&mut rng);
            let mut board = Board::new(layout);
            let mut k = Knowledge::new();
            let shots = 50 + rng.below(30);
            for _ in 0..shots {
                if k.won() {
                    break;
                }
                let h = k.hits.0;
                let near = crate::bitboard::neighbours4(h) & k.unknown().0;
                let c = if near != 0 {
                    rng.pick_bit(near)
                } else {
                    rng.pick_bit(k.unknown().0)
                };
                let o = board.fire(c);
                k.record(c, o);
            }
            if k.won() {
                continue;
            }
            let p = Posterior::compute(&k);
            for x in Bits(k.unknown().0) {
                let total: u64 = k
                    .occupied_outcomes(x)
                    .into_iter()
                    .map(|o| {
                        let mut k2 = k;
                        k2.record(x, o);
                        Posterior::compute(&k2).layouts
                    })
                    .sum();
                assert_eq!(total, p.cells[x], "cell {x} in {k:?}");
            }
        }
    }
}

#[cfg(test)]
mod learner_tests {
    use super::*;
    use crate::game::Layout;

    #[test]
    fn shots_are_drawn_by_their_odds() {
        let mut scores = [0.0; CELLS];
        scores[7] = 2f64.ln();
        scores[9] = -5.0;
        scores[11] = 9.0;
        // Cell 11 is not in the pool and 9 too unlikely to bother with.
        let o = odds(1 << 7 | 1 << 8 | 1 << 9, &scores, 1.0);
        assert_eq!(o.iter().map(|o| o.0).collect::<Vec<_>>(), [7, 8]);
        assert!((o[0].1 - 2.0 / 3.0).abs() < 1e-12);
        let mut rng = Rng::new(5);
        let n = (0..30_000).filter(|_| draw(&o, &mut rng) == 7).count();
        assert!((n as f64 / 30_000.0 - 2.0 / 3.0).abs() < 0.02, "{n}");
        // Half as loose: the odds are squared.
        assert!((odds(1 << 7 | 1 << 8, &scores, 0.5)[0].1 - 0.8).abs() < 1e-12);
    }

    #[test]
    fn learner_keeps_uniform_prior_against_uniform_placement() {
        let mut l = Learner::default();
        let mut rng = Rng::new(17);
        let mut prior = None;
        for _ in 0..80 {
            prior = l.observe(&Layout::random(&mut rng));
        }
        assert!(
            prior.is_none(),
            "picked a non-uniform model against uniform layouts"
        );
    }

    #[test]
    fn learner_recognizes_edge_heavy_placement() {
        let mut l = Learner::default();
        let mut placer = super::super::placement::TiltedPlacer::new(2.0);
        let mut rng = Rng::new(18);
        let mut prior = None;
        for _ in 0..40 {
            prior = l.observe(&super::super::Placer::place(&mut placer, &mut rng));
        }
        let corner = prior.expect("a non-uniform model").theta[0];
        assert!(corner > 1.0, "corner weight {corner}");
    }
}
