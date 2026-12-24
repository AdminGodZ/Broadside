//! Endgame search over explicit worlds.
//!
//! Late in the game the ships still afloat have few enough joint placements
//! to list them all. Each is a "world", weighted by the number of layouts
//! behind it (arrangements of the sunk ships) and by the opponent prior. A
//! shot's outcome depends only on the world, so every later position is just
//! the subset of worlds that agree with the shots fired since. A whole line of
//! play is then evaluated by splitting index lists: no further inference.
//!
//! Values are total shots to finish, summed over worlds by weight. With a
//! uniform prior the weights are integers and all arithmetic is exact.
//!
//! With few worlds left the position is solved outright (`Exact`). Otherwise
//! the likeliest shots are compared by playing each line to the end, greedily
//! (the likeliest cell every time) or, optionally and at a price, by trying
//! the likeliest cells again at each later position of moderate size.

use super::engine::{Prior, Search};
use crate::bitboard::{Bits, CELLS};
use crate::fleet::{LENGTHS, SEGMENTS, SHIPS};
use crate::game::Knowledge;
use crate::posterior::Posterior;
use crate::rng::Rng;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

/// One joint placement of the ships still afloat.
#[derive(Clone, Copy, Debug)]
pub struct World {
    /// Cells per ship; 0 for ships already sunk.
    pub ships: [u128; SHIPS],
    pub all: u128,
    pub weight: f64,
}

/// Every world consistent with `k` (whose posterior is `p`), or `None` if
/// there are more than `limit`.
pub fn worlds(k: &Knowledge, p: &Posterior, limit: usize, prior: Prior) -> Option<Vec<World>> {
    let placements = p.enumerate_afloat(k, limit)?;
    Some(build(
        k,
        placements.into_iter().map(|(s, n)| (s, n as f64)).collect(),
        prior,
    ))
}

/// `n` worlds drawn from the posterior `p` of `k`, repeats merged.
pub fn sampled(k: &Knowledge, p: &Posterior, n: usize, prior: Prior, rng: &mut Rng) -> Vec<World> {
    let mut seen: HashMap<[Option<u8>; SHIPS], u64> = HashMap::new();
    for slots in p.sample_afloat(k, n, rng) {
        *seen.entry(slots).or_insert(0) += 1;
    }
    let mut draws: Vec<_> = seen.into_iter().collect();
    // Hash order is random per process: fix it, so choices repeat.
    draws.sort_unstable();
    build(
        k,
        draws.into_iter().map(|(s, n)| (s, n as f64)).collect(),
        prior,
    )
}

/// Worlds from placements of the afloat ships and the weight of each (how
/// many layouts or draws stand behind it), weighted further by the prior.
pub(crate) fn build(
    k: &Knowledge,
    placements: Vec<([Option<u8>; SHIPS], f64)>,
    prior: Prior,
) -> Vec<World> {
    let unknown = k.unknown().0;
    let mut logs = if prior.is_none() {
        Vec::new()
    } else {
        Vec::with_capacity(placements.len())
    };
    let mut out: Vec<World> = placements
        .into_iter()
        .map(|(slots, layouts)| {
            let mut ships = [0u128; SHIPS];
            let mut log = 0.0;
            for (s, slot) in slots.iter().enumerate() {
                if let Some(slot) = slot {
                    ships[s] = SEGMENTS[LENGTHS[s]][*slot as usize];
                    if !prior.is_none() {
                        log += prior.ln_weight(s, *slot as usize, unknown);
                    }
                }
            }
            if !prior.is_none() {
                logs.push(log);
            }
            World {
                ships,
                all: ships.iter().fold(0, |a, m| a | m),
                weight: layouts,
            }
        })
        .collect();
    if !prior.is_none() {
        let top = logs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        for (w, l) in out.iter_mut().zip(logs) {
            w.weight *= (l - top).exp();
        }
        out.retain(|w| w.weight > 0.0);
    }
    out
}

/// Outcomes of a shot: miss, hit, or sinking one of the ships.
pub const OUTCOMES: usize = 2 + SHIPS;

#[inline]
fn outcome(w: &World, x: usize, hits: u128) -> usize {
    if w.all >> x & 1 == 0 {
        return 0;
    }
    let s = (0..SHIPS).find(|&s| w.ships[s] >> x & 1 == 1).unwrap();
    if w.ships[s] & !(hits | 1 << x) == 0 {
        2 + s
    } else {
        1
    }
}

/// The hits standing after a shot at `x` had outcome `o`.
#[inline]
fn advance(o: usize, x: usize, hits: u128) -> u128 {
    if o == 0 { hits } else { hits | 1 << x }
}

/// What a set of worlds has in common.
struct Summary {
    weight: f64,
    /// Unshot ship cells present in every world / in any world.
    and: u128,
    or: u128,
    /// Unshot cells that one and the same ship holds in every world.
    forced: u128,
}

impl Summary {
    fn of<'a>(worlds: impl Iterator<Item = &'a World>, hits: u128) -> Self {
        let (mut weight, mut and, mut or) = (0.0, u128::MAX, 0u128);
        let mut same = [u128::MAX; SHIPS];
        for w in worlds {
            weight += w.weight;
            and &= w.all;
            or |= w.all;
            for (a, m) in same.iter_mut().zip(w.ships) {
                *a &= m;
            }
        }
        Self {
            weight,
            and: and & !hits,
            or: or & !hits,
            forced: same.iter().fold(0, |a, m| a | m) & !hits,
        }
    }

    /// Every world has the same cells left: each remaining shot is a hit.
    fn settled(&self) -> Option<f64> {
        (self.and == self.or).then(|| self.weight * self.or.count_ones() as f64)
    }
}

/// Weight of the worlds holding each unshot cell.
fn occupancy<'a>(worlds: impl Iterator<Item = &'a World>, hits: u128) -> [f64; CELLS] {
    let mut occ = [0.0; CELLS];
    for w in worlds {
        for c in Bits(w.all & !hits) {
            occ[c] += w.weight;
        }
    }
    occ
}

/// Unshot cells some world holds, likeliest first (lowest cell on ties).
fn ranked(occ: &[f64; CELLS], or: u128) -> Vec<usize> {
    let mut cells: Vec<usize> = Bits(or).collect();
    super::sort_cells(&mut cells, |&a, &b| occ[b].total_cmp(&occ[a]));
    cells
}

/// Values by position: (XOR of surviving world tags, hits standing), or
/// (horizontal starts, vertical starts) for a single unhit ship.
type Table = HashMap<(u128, u128), f64, BuildHasherDefault<Mix>>;

pub struct Tree<'a> {
    worlds: &'a [World],
    /// The worlds' `all` and `weight`, packed: the loops over big positions
    /// touch nothing else.
    all: Vec<u128>,
    weight: Vec<f64>,
    cfg: Search,
    /// A random tag per world. Lines of play that fire the same shots in a
    /// different order reach the same position; keying positions by their
    /// worlds lets the tables below recognize them.
    tags: Vec<u128>,
    /// Tables 0 and 1 hold ordinary positions without and with improvement.
    /// Tables 2..=5 hold greedy hunts for a single unhit ship of that length.
    values: [Table; 6],
    unit_weights: bool,
    /// Scratch for `split`: the outcome per world.
    outcomes: Vec<u8>,
    /// Where the two-cell ship lies per world: its first cell, and whether
    /// it runs down (255 if it is sunk).
    small: Vec<(u8, bool)>,
}

/// Smaller positions are quicker to evaluate than to look up.
const TABLE_MIN: usize = 4;
/// Lines of play follow the cover rule in positions of at least this many
/// placements; in smaller ones it gained nothing when measured.
const COVER_MIN: usize = 8;
/// From this many worlds on, counting all cells at once is quicker.
const TALLY_MIN: usize = 24;
/// Positions kept per table (about 50 bytes each).
const TABLE_MAX: usize = 2_000_000;

impl<'a> Tree<'a> {
    pub fn new(worlds: &'a [World], cfg: Search) -> Self {
        let mut rng = Rng::new(0x7A65);
        let tag = |_| (rng.next_u64() as u128) << 64 | rng.next_u64() as u128;
        Self {
            worlds,
            all: worlds.iter().map(|w| w.all).collect(),
            weight: worlds.iter().map(|w| w.weight).collect(),
            cfg,
            tags: (0..worlds.len()).map(tag).collect(),
            values: Default::default(),
            unit_weights: worlds.iter().all(|w| w.weight == 1.0),
            outcomes: vec![0; worlds.len()],
            small: worlds
                .iter()
                .map(|w| {
                    let m = w.ships[SHIPS - 1];
                    let c = m.trailing_zeros() as usize;
                    if m == 0 {
                        (255, false)
                    } else {
                        (c as u8, m >> (c + 1) & 1 == 0)
                    }
                })
                .collect(),
        }
    }

    /// Sorts the worlds of `from` into `to` by the outcome of a shot at `x`;
    /// returns where each outcome's group starts.
    fn split(
        &mut self,
        x: usize,
        hits: u128,
        from: &[u32],
        to: &mut [u32],
    ) -> [usize; OUTCOMES + 1] {
        // Until a ship is wounded no shot can sink it. Partition directly
        // from the packed masks, keeping the input order in both groups
        // so even floating-point ties are resolved as before.
        if from.len() >= 16 && self.hunting(from, hits) {
            let mut misses = 0;
            let mut end = from.len();
            let bit = 1u128 << x;
            for &i in from {
                let hit = (self.all[i as usize] & bit != 0) as usize;
                to[misses] = i;
                to[end - 1] = i;
                misses += 1 - hit;
                end -= hit;
            }
            to[misses..from.len()].reverse();
            let mut cuts = [from.len(); OUTCOMES + 1];
            cuts[0] = 0;
            cuts[1] = misses;
            return cuts;
        }
        let mut cuts = [0usize; OUTCOMES + 1];
        for (&i, o) in from.iter().zip(self.outcomes.iter_mut()) {
            // Most worlds miss; only the others need a look at their ships.
            *o = if self.all[i as usize] >> x & 1 == 0 {
                0
            } else {
                outcome(&self.worlds[i as usize], x, hits) as u8
            };
            cuts[*o as usize + 1] += 1;
        }
        for o in 0..OUTCOMES {
            cuts[o + 1] += cuts[o];
        }
        let mut at = cuts;
        for (&i, &o) in from.iter().zip(&self.outcomes) {
            to[at[o as usize]] = i;
            at[o as usize] += 1;
        }
        cuts
    }

    /// `Summary` of the worlds in `idx`, and their key for the tables.
    fn scan(&self, idx: &[u32], hits: u128) -> (Summary, u128) {
        let (mut weight, mut and, mut or, mut key) = (0.0, u128::MAX, 0u128, 0u128);
        for &i in idx {
            let i = i as usize;
            weight += self.weight[i];
            and &= self.all[i];
            or |= self.all[i];
            key ^= self.tags[i];
        }
        (
            self.summary(idx, hits, weight, and & !hits, or & !hits),
            key,
        )
    }

    /// The `Summary` of the worlds in `idx` from what they are known to have
    /// in common.
    fn summary(&self, idx: &[u32], hits: u128, weight: f64, and: u128, or: u128) -> Summary {
        // Only a cell every world holds can be one every world gives to
        // the same ship; mostly there is none, and the ships stay untouched.
        let mut forced = 0;
        if and != 0 {
            let mut same = [u128::MAX; SHIPS];
            for &i in idx {
                for (a, m) in same.iter_mut().zip(self.worlds[i as usize].ships) {
                    *a &= m;
                }
            }
            forced = same.iter().fold(0, |a, m| a | m) & !hits;
        }
        Summary {
            weight,
            and,
            or,
            forced,
        }
    }

    /// `scan` for worlds of weight 1 whose counts per cell are known.
    fn read(&self, idx: &[u32], hits: u128, occ: &[f64; CELLS]) -> Summary {
        let n = idx.len() as f64;
        let (mut and, mut or) = (0u128, 0u128);
        for (c, &x) in occ.iter().enumerate() {
            or |= ((x > 0.0) as u128) << c;
            and |= ((x == n) as u128) << c;
        }
        self.summary(idx, hits, n, and, or)
    }

    /// The shot to fire with `hits` standing, given every world: the cell.
    /// With `threads` above 1 the candidate shots are judged in parallel;
    /// the choice is the same.
    pub fn choose(&mut self, hits: u128, threads: usize) -> usize {
        let root: Vec<u32> = (0..self.worlds.len() as u32).collect();
        let s = Summary::of(self.worlds.iter(), hits);
        if s.settled().is_some() || s.forced != 0 {
            return (if s.forced != 0 { s.forced } else { s.or }).trailing_zeros() as usize;
        }
        if let Some((_, cell)) = self.solve(hits) {
            return cell;
        }
        let occ = occupancy(self.worlds.iter(), hits);
        let mut cands = ranked(&occ, s.or);
        let n = self.cfg.candidates.max(1);
        if let Some(cover) = self.cover(&root, hits) {
            // The likeliest two cells whatever they cover, then the best
            // by the cover rule.
            let mut by_cover = cands.clone();
            let bonus = self.cfg.cover * s.weight;
            let score = |c: usize| occ[c] + bonus * (cover >> c & 1) as f64;
            super::sort_cells(&mut by_cover, |&a, &b| score(b).total_cmp(&score(a)));
            cands.truncate(2);
            for c in by_cover {
                if !cands.contains(&c) {
                    cands.push(c);
                }
            }
        }
        cands.truncate(n);
        let values = self.judge(&cands, threads, &|tree, x| tree.after(x, hits, &root));
        let mut best = (f64::INFINITY, 0);
        for (&x, v) in cands.iter().zip(values) {
            // Leave the likeliest cell only for a real gain.
            if v < best.0 - 1e-9 * s.weight {
                best = (v, x);
            }
        }
        best.1
    }

    /// Expected shots to finish with `hits` standing when every line is
    /// played on greedily.
    pub fn expected(&mut self, hits: u128) -> f64 {
        let n = self.worlds.len();
        let mut x: Vec<u32> = (0..n as u32).collect();
        let (mut y, total) = (vec![0u32; n], self.weight.iter().sum::<f64>());
        self.value(&mut x, &mut y, &mut [], hits, false, None) / total
    }

    /// For each outcome of a shot at `x`: the weight of the worlds that give
    /// it, and the shots they then take on average, played on greedily.
    pub fn outcomes(&mut self, x: usize, hits: u128) -> [(f64, f64); OUTCOMES] {
        let n = self.worlds.len();
        let root: Vec<u32> = (0..n as u32).collect();
        let (mut y, mut z) = (vec![0u32; n], vec![0u32; n]);
        let cuts = self.split(x, hits, &root, &mut y);
        std::array::from_fn(|o| {
            let r = cuts[o]..cuts[o + 1];
            if r.is_empty() {
                return (0.0, 0.0);
            }
            let weight = y[r.clone()].iter().map(|&i| self.weight[i as usize]).sum();
            let h = advance(o, x, hits);
            let total = self.value(&mut y[r.clone()], &mut z[r], &mut [], h, false, None);
            (weight, total / weight)
        })
    }

    /// The shot to fire when finishing in `t` more shots (this one
    /// included) costs `cost[t]` per unit of weight, e.g. the chance that
    /// the opponent gets there first. Lines are played on greedily.
    pub fn choose_for(&mut self, hits: u128, threads: usize, cost: &[f64]) -> usize {
        let s = Summary::of(self.worlds.iter(), hits);
        if s.settled().is_some() || s.forced != 0 {
            return (if s.forced != 0 { s.forced } else { s.or }).trailing_zeros() as usize;
        }
        let occ = occupancy(self.worlds.iter(), hits);
        let mut cands = ranked(&occ, s.or);
        cands.truncate(self.cfg.candidates.max(1));
        let values = self.judge(&cands, threads, &|tree, x| {
            let t = tree.finish(x, hits);
            t.iter()
                .zip(&tree.weight)
                .map(|(&t, w)| w * cost[t as usize])
                .sum()
        });
        let mut best = (f64::INFINITY, 0);
        for (&x, v) in cands.iter().zip(values) {
            if v < best.0 - 1e-9 * s.weight {
                best = (v, x);
            }
        }
        best.1
    }

    /// The shot to fire among `cands` (the default first) when the worlds
    /// are a sample: another cell must save shots by a clear margin, two
    /// standard errors of the paired difference over the worlds.
    pub fn choose_sampled(&mut self, hits: u128, threads: usize, cands: &[usize]) -> usize {
        let times = self.judge(cands, threads, &|tree, x| tree.finish(x, hits));
        let w = &self.weight;
        let (n, total) = (w.len() as f64, w.iter().sum::<f64>());
        let mut best = (0.0, cands[0]);
        for (&x, t) in cands.iter().zip(&times).skip(1) {
            let d: Vec<f64> = times[0]
                .iter()
                .zip(t)
                .map(|(&a, &b)| a as f64 - b as f64)
                .collect();
            let mean = d.iter().zip(w).map(|(d, w)| d * w).sum::<f64>() / total;
            let var = n / (n - 1.0).max(1.0)
                * d.iter()
                    .zip(w)
                    .map(|(d, w)| (w * (d - mean)).powi(2))
                    .sum::<f64>()
                / (total * total);
            if mean > 2.0 * var.sqrt() + 1e-9 && mean > best.0 {
                best = (mean, x);
            }
        }
        best.1
    }

    /// `f(tree, x)` for every candidate `x`; with `threads` above 1 in
    /// parallel, a tree of its own per thread (the tables are not shared,
    /// but a position's value does not depend on them).
    fn judge<T: Send>(
        &mut self,
        cands: &[usize],
        threads: usize,
        f: &(dyn Fn(&mut Tree, usize) -> T + Sync),
    ) -> Vec<T> {
        if cfg!(target_arch = "wasm32") || threads <= 1 || cands.len() == 1 {
            return cands.iter().map(|&x| f(self, x)).collect();
        }
        let (worlds, cfg, next) = (self.worlds, self.cfg, AtomicUsize::new(0));
        let mut values: Vec<Option<T>> = cands.iter().map(|_| None).collect();
        thread::scope(|scope| {
            let workers: Vec<_> = (0..threads.min(cands.len()))
                .map(|_| {
                    scope.spawn(|| {
                        let mut tree = Tree::new(worlds, cfg);
                        let mut done = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            let Some(&x) = cands.get(i) else {
                                return done;
                            };
                            done.push((i, f(&mut tree, x)));
                        }
                    })
                })
                .collect();
            for w in workers {
                for (i, v) in w.join().unwrap() {
                    values[i] = Some(v);
                }
            }
        });
        values.into_iter().map(Option::unwrap).collect()
    }

    /// Shots each world takes to finish, this shot at `x` included, when
    /// play goes on greedily. By world.
    fn finish(&mut self, x: usize, hits: u128) -> Vec<u8> {
        let n = self.worlds.len();
        let mut t = vec![0u8; n];
        let (mut a, mut b): (Vec<u32>, Vec<u32>) = ((0..n as u32).collect(), vec![0; n]);
        let cuts = self.split(x, hits, &a, &mut b);
        for o in 0..OUTCOMES {
            let r = cuts[o]..cuts[o + 1];
            if !r.is_empty() {
                let h = advance(o, x, hits);
                self.times(&mut b[r.clone()], &mut a[r], h, 1, &mut t);
            }
        }
        t
    }

    /// Writes to `t` the shots each world in `x` takes to finish under
    /// greedy play, `depth` shots already fired. `y` is scratch.
    fn times(&mut self, x: &mut [u32], y: &mut [u32], hits: u128, depth: u8, t: &mut [u8]) {
        let (s, _) = self.scan(x, hits);
        if s.and == s.or {
            let done = depth + s.or.count_ones() as u8;
            for &i in x.iter() {
                t[i as usize] = done;
            }
            return;
        }
        let cell = if s.forced != 0 {
            s.forced.trailing_zeros() as usize
        } else {
            self.greedy_cell(x, hits, &s, &self.counts(x, hits))
        };
        let cuts = self.split(cell, hits, x, y);
        for o in 0..OUTCOMES {
            let r = cuts[o]..cuts[o + 1];
            if !r.is_empty() {
                let h = advance(o, cell, hits);
                self.times(&mut y[r.clone()], &mut x[r], h, depth + 1, t);
            }
        }
    }

    fn counts(&self, x: &[u32], hits: u128) -> [f64; CELLS] {
        if self.unit_weights && x.len() >= TALLY_MIN {
            return self.tally(x, hits).map(|n| n as f64);
        }
        let mut occ = [0.0; CELLS];
        for &i in x {
            for c in Bits(self.all[i as usize] & !hits) {
                occ[c] += self.weight[i as usize];
            }
        }
        occ
    }

    /// How many of the worlds hold each unshot cell. All cells are counted at
    /// once: bit `c` of `planes[j]` is bit `j` of the count of cell `c`, and
    /// eight worlds at a time go through carry-save adders.
    fn tally(&self, x: &[u32], hits: u128) -> [u32; CELLS] {
        #[inline(always)]
        fn add(a: u128, b: u128, c: u128) -> (u128, u128) {
            let u = a ^ b;
            (u ^ c, (a & b) | (u & c))
        }
        // Worlds are indexed by u32, so no count outgrows the planes.
        let mut planes = [0u128; 33];
        let (blocks, rest) = x.as_chunks::<8>();
        let carry = |planes: &mut [u128; 33], mut c: u128, mut j: usize| {
            while c != 0 {
                (planes[j], c) = (planes[j] ^ c, planes[j] & c);
                j += 1;
            }
        };
        for block in blocks {
            let w = block.map(|i| self.all[i as usize]);
            let (s, a) = add(planes[0], w[0], w[1]);
            let (s, b) = add(s, w[2], w[3]);
            let (t, a2) = add(planes[1], a, b);
            let (s, a) = add(s, w[4], w[5]);
            let (s, b) = add(s, w[6], w[7]);
            let (t, b2) = add(t, a, b);
            let (f, eights) = add(planes[2], a2, b2);
            (planes[0], planes[1], planes[2]) = (s, t, f);
            carry(&mut planes, eights, 3);
        }
        for &i in rest {
            carry(&mut planes, self.all[i as usize], 0);
        }
        let mut out = [0; CELLS];
        let bits = usize::BITS - x.len().leading_zeros();
        for (j, plane) in planes[..bits as usize].iter().enumerate() {
            for c in Bits(plane & !hits) {
                out[c] += 1 << j;
            }
        }
        out
    }

    /// Likeliest cell with the cover bonus, lowest on ties. Keep the raw
    /// counts intact for the position after a miss.
    fn greedy_cell(&self, x: &[u32], hits: u128, s: &Summary, occ: &[f64; CELLS]) -> usize {
        let cover = self.cover(x, hits).unwrap_or(0);
        let bonus = self.cfg.cover * s.weight;
        // `cover` is there only while hunting for the Destroyer among others.
        let short = (self.cfg.tree_focus > 0.0 && cover != 0).then(|| {
            let mut n = [0.0; CELLS];
            for &i in x {
                let (c, vertical) = self.small[i as usize];
                let next = c as usize + if vertical { crate::bitboard::SIZE } else { 1 };
                n[c as usize] += self.weight[i as usize];
                n[next] += self.weight[i as usize];
            }
            n
        });
        let mut best = (f64::NEG_INFINITY, 0);
        for c in Bits(s.or) {
            let mut score = if cover >> c & 1 != 0 {
                occ[c] + bonus
            } else {
                occ[c]
            };
            if let Some(n) = &short {
                score += self.cfg.tree_focus * n[c];
            }
            if score > best.0 {
                best = (score, c);
            }
        }
        best.1
    }

    /// Every world has seen the same ships sink. Any extra hits must be
    /// on ships still afloat.
    fn hunting(&self, x: &[u32], hits: u128) -> bool {
        let first = &self.worlds[x[0] as usize];
        first.ships.iter().all(|&m| m & hits == 0 || m & !hits == 0)
    }

    /// While hunting with the two-cell ship afloat: the cells of a smallest
    /// cover of its places in the worlds `x` (see `cover`).
    fn cover(&self, x: &[u32], hits: u128) -> Option<u128> {
        if self.cfg.cover <= 0.0 || x.len() < COVER_MIN {
            return None;
        }
        let first = &self.worlds[x[0] as usize];
        if first.ships[SHIPS - 1] & !hits == 0 || !self.hunting(x, hits) {
            return None;
        }
        let (mut across, mut down) = (0u128, 0u128);
        for &i in x {
            let (c, vertical) = self.small[i as usize];
            if vertical {
                down |= 1 << c;
            } else {
                across |= 1 << c;
            }
        }
        Some(super::cover::cover_cells(across, down))
    }

    /// Total shots to finish after firing at `x`, less the shot itself.
    fn after(&mut self, x: usize, hits: u128, root: &[u32]) -> f64 {
        let n = root.len();
        let (mut y, mut z, mut t) = (vec![0u32; n], vec![0u32; n], vec![0u32; n]);
        let cuts = self.split(x, hits, root, &mut y);
        let mut v = 0.0;
        for o in 0..OUTCOMES {
            let r = cuts[o]..cuts[o + 1];
            if !r.is_empty() {
                let h = advance(o, x, hits);
                v += self.value(
                    &mut y[r.clone()],
                    &mut z[r.clone()],
                    &mut t[r],
                    h,
                    true,
                    None,
                );
            }
        }
        v
    }

    /// With just one ship left and no hits on it, the sunk ships and all
    /// previous shots cease to matter. Record its possible starts by
    /// direction. Multiple worlds can leave the same placement behind;
    /// those multiplicities would be lost, so fall back to the full key.
    fn hunt_key(&self, x: &[u32], hits: u128) -> Option<(u128, u128)> {
        let first = &self.worlds[x[0] as usize];
        if !first.ships.contains(&(first.all & !hits)) {
            return None;
        }
        let (mut across, mut down) = (0u128, 0u128);
        for &i in x {
            let m = self.all[i as usize] & !hits;
            let start = m.isolate_lowest_one();
            if m & (start << 1) != 0 {
                across |= start;
            } else {
                down |= start;
            }
        }
        (across.count_ones() + down.count_ones() == x.len() as u32).then_some((across, down))
    }

    /// The best candidate after greedy continuations in every branch.
    fn improved_cell(
        &mut self,
        x: &[u32],
        y: &mut [u32],
        z: &mut [u32],
        hits: u128,
        s: &Summary,
        occ: &[f64; CELLS],
    ) -> usize {
        let mut best = (f64::INFINITY, 0);
        for c in ranked(occ, s.or).into_iter().take(self.cfg.deep_candidates) {
            let cuts = self.split(c, hits, x, y);
            let mut v = 0.0;
            for o in 0..OUTCOMES {
                let r = cuts[o]..cuts[o + 1];
                if !r.is_empty() {
                    let h = advance(o, c, hits);
                    v += self.value(&mut y[r.clone()], &mut z[r], &mut [], h, false, None);
                }
            }
            if v < best.0 - 1e-9 * s.weight {
                best = (v, c);
            }
        }
        best.1
    }

    /// Total shots to finish from the worlds in `x`, by the strongest policy
    /// the position's size allows. `y` and `z` are scratch of the same length;
    /// all three are overwritten. With `improve` off, play is greedy
    /// and `z` stays untouched. `known`: the counts per cell and the key of
    /// `x`, if the caller has them.
    fn value(
        &mut self,
        x: &mut [u32],
        y: &mut [u32],
        z: &mut [u32],
        hits: u128,
        improve: bool,
        known: Option<(&mut [f64; CELLS], u128)>,
    ) -> f64 {
        if x.len() == 1 {
            let i = x[0] as usize;
            return self.weight[i] * (self.all[i] & !hits).count_ones() as f64;
        }
        let (s, key, counts) = match known {
            Some((occ, key)) => (self.read(x, hits, occ), key, Some(occ)),
            None => {
                let (s, key) = self.scan(x, hits);
                (s, key, None)
            }
        };
        let worlds_key = key;
        if let Some(v) = s.settled() {
            return v;
        }
        let left = (self.all[x[0] as usize] & !hits).count_ones() as usize;
        if self.unit_weights && left == 1 && s.or.count_ones() as usize == x.len() {
            // Each world needs a different final cell. Every order costs
            // one shot in the first world, two in the second, and so on.
            return (x.len() * (x.len() + 1) / 2) as f64;
        }
        if self.unit_weights && x.len() == 2 && s.and == 0 {
            // The next shot distinguishes the worlds and misses in one.
            return (2 * left + 1) as f64;
        }
        let (table, key) = if x.len() >= TABLE_MIN
            && self.unit_weights
            && (2..=5).contains(&left)
            && (!improve || self.cfg.deep_worlds == 0)
            && let Some(starts) = self.hunt_key(x, hits)
        {
            (left, starts)
        } else {
            (improve as usize, (key, hits))
        };
        if x.len() >= TABLE_MIN
            && let Some(&v) = self.values[table].get(&key)
        {
            return v;
        }

        let mut local;
        let occ = match counts {
            Some(occ) => occ,
            None => {
                local = if s.forced == 0 {
                    self.counts(x, hits)
                } else {
                    [0.0; CELLS]
                };
                &mut local
            }
        };
        let cell = if s.forced != 0 {
            s.forced.trailing_zeros() as usize
        } else if improve && x.len() <= self.cfg.deep_worlds {
            self.improved_cell(x, y, z, hits, &s, occ)
        } else {
            self.greedy_cell(x, hits, &s, occ)
        };
        let cuts = self.split(cell, hits, x, y);
        let mut total = s.weight;
        for o in 0..OUTCOMES {
            let r = cuts[o]..cuts[o + 1];
            if r.is_empty() {
                continue;
            }
            // On a miss most worlds survive. Subtract the discarded hits
            // instead of going through the survivors again. Only unit weights:
            // rounding after subtraction can change a tie under a prior.
            let next = if o == 0 && self.unit_weights && r.len() >= 128 && r.len() > x.len() / 2 {
                for (o, n) in occ.iter_mut().zip(self.tally(&y[r.end..], hits)) {
                    *o -= n as f64;
                }
                // Tags cancel, so the rest of the key is left over too.
                let gone = &y[r.end..];
                let key = gone
                    .iter()
                    .fold(worlds_key, |k, &i| k ^ self.tags[i as usize]);
                Some((&mut *occ, key))
            } else {
                None
            };
            let h = advance(o, cell, hits);
            total += if improve {
                self.value(
                    &mut y[r.clone()],
                    &mut z[r.clone()],
                    &mut x[r],
                    h,
                    true,
                    next,
                )
            } else {
                // Two buffers suffice, and the caller's third must survive.
                self.value(&mut y[r.clone()], &mut x[r], &mut [], h, false, next)
            };
        }
        if x.len() >= TABLE_MIN && self.values[table].len() < TABLE_MAX {
            self.values[table].insert(key, total);
        }
        total
    }

    /// Optimal total shots and first shot, if there are few enough worlds
    /// and the solver finishes within its budget.
    fn solve(&self, hits: u128) -> Option<(f64, usize)> {
        let n = self.worlds.len();
        if n > self.cfg.solve_worlds.min(64) {
            return None;
        }
        let mut e = Exact {
            worlds: self.worlds,
            memo: HashMap::default(),
            budget: self.cfg.solve_nodes,
        };
        let r = e.solve(u64::MAX >> (64 - n), hits);
        r.map(|(v, c)| (v, c as usize))
    }
}

/// Exact solver: the least expected shots from a small set of worlds, by
/// memoized search over (surviving worlds, hits standing).
struct Exact<'a> {
    worlds: &'a [World],
    memo: HashMap<(u64, u128), (f64, u8), BuildHasherDefault<Mix>>,
    /// Positions that may still be opened.
    budget: u64,
}

impl Exact<'_> {
    fn at(&self, set: u64) -> impl Iterator<Item = &World> {
        Bits(set as u128).map(|i| &self.worlds[i])
    }

    /// Least total shots over the worlds in `set`, and a first shot that
    /// achieves it. `None` when out of budget.
    fn solve(&mut self, set: u64, hits: u128) -> Option<(f64, u8)> {
        let s = Summary::of(self.at(set), hits);
        if let Some(v) = s.settled() {
            return Some((v, s.or.trailing_zeros() as u8));
        }
        let key = (set, hits);
        if let Some(&v) = self.memo.get(&key) {
            return Some(v);
        }
        if self.budget == 0 {
            return None;
        }
        self.budget -= 1;
        let best = if s.forced != 0 {
            // A cell the same ship holds in every world costs nothing to take
            // first: the only thing it can change is when that ship's sinking
            // is announced, and that only gets earlier.
            let x = s.forced.trailing_zeros() as usize;
            (s.weight + self.after(set, x, hits, f64::INFINITY)?, x as u8)
        } else {
            let occ = occupancy(self.at(set), hits);
            let left = (self.worlds[set.trailing_zeros() as usize].all & !hits).count_ones();
            let mut best = (f64::INFINITY, 0u8);
            for x in ranked(&occ, s.or) {
                // Even if every later shot hits, this one misses in the worlds
                // without `x`. Cells come likeliest first, so once that floor
                // reaches the best line, no later cell can beat it.
                if s.weight * left as f64 + (s.weight - occ[x]) >= best.0 {
                    break;
                }
                let v = s.weight + self.after(set, x, hits, best.0 - s.weight)?;
                if v < best.0 {
                    best = (v, x as u8);
                }
            }
            best
        };
        self.memo.insert(key, best);
        Some(best)
    }

    /// Total over the outcomes of a shot at `x` of the solved sub-positions;
    /// infinity as soon as it cannot come in under `cap`.
    fn after(&mut self, set: u64, x: usize, hits: u128, cap: f64) -> Option<f64> {
        let mut groups = [0u64; OUTCOMES];
        for i in Bits(set as u128) {
            groups[outcome(&self.worlds[i], x, hits)] |= 1 << i;
        }
        // Floor per group: every cell still to hit takes a shot.
        let mut floors = [0.0; OUTCOMES];
        for o in (0..OUTCOMES).filter(|&o| groups[o] != 0) {
            let h = advance(o, x, hits);
            let left = (self.worlds[groups[o].trailing_zeros() as usize].all & !h).count_ones();
            let weight: f64 = self.at(groups[o]).map(|w| w.weight).sum();
            floors[o] = weight * left as f64;
        }
        let mut rest: f64 = floors.iter().sum();
        let mut total = 0.0;
        for o in (0..OUTCOMES).filter(|&o| groups[o] != 0) {
            if total + rest >= cap {
                return Some(f64::INFINITY);
            }
            rest -= floors[o];
            total += self.solve(groups[o], advance(o, x, hits))?.0;
        }
        Some(total)
    }
}

/// Cheap hasher for the solver's memo keys.
#[derive(Default)]
struct Mix(u64);

impl Hasher for Mix {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    fn write_u128(&mut self, x: u128) {
        self.write_u64(x as u64);
        self.write_u64((x >> 64) as u64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::Shooter;
    use crate::ai::engine::{Broadside, rollout};
    use crate::ai::placement::Tilt;
    use crate::fleet::Ship;
    use crate::game::{Board, Layout, Outcome};

    fn cfg(solve_worlds: usize, deep_worlds: usize) -> Search {
        Search {
            solve_worlds,
            solve_nodes: 100_000,
            deep_worlds,
            ..Broadside::new().search
        }
    }

    fn mask(cells: &[usize]) -> u128 {
        cells.iter().fold(0, |m, &c| m | 1 << c)
    }

    fn slot(cells: &[usize]) -> u8 {
        SEGMENTS[cells.len()]
            .iter()
            .position(|&m| m == mask(cells))
            .expect("a straight ship") as u8
    }

    /// A legal game in which every cell outside `actual` and `open` was
    /// missed, then `hit_order` fired.
    fn restricted(actual: Layout, open: u128, hit_order: &[usize]) -> Knowledge {
        let allowed = actual.occupied().0 | open;
        let mut board = Board::new(actual);
        let mut k = Knowledge::new();
        for c in (0..CELLS).filter(|&c| allowed >> c & 1 == 0) {
            k.record(c, board.fire(c));
        }
        for &c in hit_order {
            let o = board.fire(c);
            assert_ne!(o, Outcome::Miss);
            k.record(c, o);
        }
        k
    }

    /// Two layouts left; H2 and H3 both certainly hold a ship, but only H3
    /// tells the layouts apart (it sinks the Destroyer in one of them).
    fn two_worlds() -> Knowledge {
        let a = Layout::new([0, 40, 143, 80, 145]).unwrap();
        let b = Layout::new([0, 40, 160, 80, 142]).unwrap();
        restricted(
            a,
            b.occupied().0,
            &[0, 1, 2, 3, 4, 20, 21, 22, 23, 40, 41, 42, 81, 82],
        )
    }

    /// Eight layouts; the only certain cell (H2) is a worse shot than H4.
    fn eight_worlds() -> Knowledge {
        let actual = Layout::new([
            slot(&[0, 1, 2, 3, 4]),
            slot(&[20, 21, 22, 23]),
            slot(&[72, 73, 74]),
            slot(&[40, 41, 42]),
            slot(&[61, 71]),
        ])
        .unwrap();
        restricted(
            actual,
            mask(&[61, 70, 71, 72, 73, 74, 75, 91]),
            &[0, 1, 2, 3, 4, 20, 21, 22, 23, 40, 41, 42, 74],
        )
    }

    /// Nine places left for the Destroyer; greedy continuation misjudges J3.
    fn nine_worlds() -> Knowledge {
        let actual = Layout::new([
            slot(&[0, 1, 2, 3, 4]),
            slot(&[20, 21, 22, 23]),
            slot(&[40, 41, 42]),
            slot(&[60, 61, 62]),
            slot(&[76, 77]),
        ])
        .unwrap();
        restricted(
            actual,
            mask(&[76, 77, 79, 82, 85, 88, 89, 91, 92, 93, 95, 97, 98]),
            &[0, 1, 2, 3, 4, 20, 21, 22, 23, 40, 41, 42, 60, 61, 62],
        )
    }

    /// Optimal total shots by plain search over every shot: no pruning, no
    /// forced moves, no memo.
    fn brute(worlds: &[World], hits: u128) -> f64 {
        let s = Summary::of(worlds.iter(), hits);
        if let Some(v) = s.settled() {
            return v;
        }
        Bits(s.or)
            .map(|x| {
                let mut groups: [Vec<World>; OUTCOMES] = Default::default();
                for w in worlds {
                    groups[outcome(w, x, hits)].push(*w);
                }
                s.weight
                    + (0..OUTCOMES)
                        .filter(|&o| !groups[o].is_empty())
                        .map(|o| brute(&groups[o], advance(o, x, hits)))
                        .sum::<f64>()
            })
            .fold(f64::INFINITY, f64::min)
    }

    fn solved(k: &Knowledge) -> (f64, usize) {
        let w = worlds(k, &Posterior::compute(k), 64, Prior::NONE).unwrap();
        Tree::new(&w, cfg(64, 0)).solve(k.hits.0).unwrap()
    }

    #[test]
    fn a_certain_hit_is_not_always_the_right_shot() {
        // Firing H3 separates the two layouts: 3 shots either way (6 in
        // total). H2 leaves a coin flip for the last Cruiser cell: 7.
        let k = two_worlds();
        assert_eq!(Posterior::compute(&k).layouts, 2);
        assert_eq!(solved(&k), (6.0, 72));
        assert_eq!(Broadside::new().choose(&k, &mut Rng::new(7)), 72);

        // H2, the only certain cell, takes 39 shots over the eight layouts
        // even with perfect play afterwards; H4 takes 37.
        let k = eight_worlds();
        assert_eq!(Posterior::compute(&k).layouts, 8);
        assert_eq!(solved(&k), (37.0, 73));
        let w = worlds(&k, &Posterior::compute(&k), 64, Prior::NONE).unwrap();
        assert_eq!(brute(&w, k.hits.0), 37.0);
        assert_eq!(Broadside::new().choose(&k, &mut Rng::new(7)), 73);
    }

    #[test]
    fn solver_beats_greedy_continuation() {
        let k = nine_worlds();
        assert_eq!(Posterior::compute(&k).layouts, 9);
        assert_eq!(solved(&k), (36.0, 92));
        // Rollouts alone settle for I10, at 37 shots over the nine layouts.
        let w = worlds(&k, &Posterior::compute(&k), 64, Prior::NONE).unwrap();
        assert_eq!(Tree::new(&w, cfg(0, 0)).choose(k.hits.0, 1), 89);
        assert_eq!(Tree::new(&w, cfg(0, 0)).choose(k.hits.0, 4), 89);
        assert_eq!(Broadside::new().choose(&k, &mut Rng::new(7)), 92);
    }

    #[test]
    fn prior_weighs_only_unshot_cells() {
        // One Cruiser cell left, J2 or I1; the prior makes I1 twice as
        // likely. The weight on H2 must not matter: it is hit in both.
        let mut k = two_worlds();
        k.record(71, Outcome::Hit);
        k.record(72, Outcome::Sunk(Ship::Destroyer));
        let mut theta = [0.0; CELLS];
        theta[80] = 2f64.ln();
        for h2 in [4f64.ln(), 0.0] {
            theta[71] = h2;
            let tilt = Tilt::from_theta(theta);
            let prior = Prior {
                tilt: Some(&tilt),
                slots: None,
            };
            let w = worlds(&k, &Posterior::compute(&k), 64, prior).unwrap();
            let (j2, i1) = (w[0].weight, w[1].weight);
            assert!(w[0].all >> 91 & 1 == 1 && (i1 / j2 - 2.0).abs() < 1e-12);
            let mut engine = Broadside::new();
            engine.prior = Some(std::sync::Arc::new(tilt));
            assert_eq!(engine.choose(&k, &mut Rng::new(1)), 80);
        }
    }

    /// Late positions of games played by a shooter that likes neighbours of
    /// hits, with at most `limit` worlds.
    fn late_states(seed: u64, n: usize, limit: usize) -> Vec<Knowledge> {
        let mut rng = Rng::new(seed);
        let mut out = Vec::new();
        while out.len() < n {
            let mut board = Board::new(Layout::random(&mut rng));
            let mut k = Knowledge::new();
            let shots = 50 + rng.below(35);
            for _ in 0..shots {
                if k.won() {
                    break;
                }
                let near = crate::bitboard::neighbours4(k.hits.0) & k.unknown().0;
                let c = if near != 0 && rng.below(4) != 0 {
                    rng.pick_bit(near)
                } else {
                    rng.pick_bit(k.unknown().0)
                };
                k.record(c, board.fire(c));
            }
            if !k.won() && worlds(&k, &Posterior::compute(&k), limit, Prior::NONE).is_some() {
                out.push(k);
            }
        }
        out
    }

    #[test]
    fn solver_matches_plain_search() {
        let mut checked = 0;
        for k in late_states(11, 200, 6) {
            let w = worlds(&k, &Posterior::compute(&k), 6, Prior::NONE).unwrap();
            if w.len() < 3 {
                continue;
            }
            assert_eq!(solved(&k).0, brute(&w, k.hits.0), "{k:?}");
            checked += 1;
        }
        assert!(checked > 30, "{checked} positions");
    }

    #[test]
    fn tree_values_match_rollouts_on_real_posteriors() {
        for k in late_states(12, 12, 60) {
            let w = worlds(&k, &Posterior::compute(&k), 60, Prior::NONE).unwrap();
            let lists = Posterior::compute(&k).enumerate_afloat(&k, 60).unwrap();
            let n = w.len();
            let idx: Vec<u32> = (0..n as u32).collect();
            let (mut y, mut z) = (vec![0u32; n], vec![0u32; n]);
            // The rollouts play plainly greedily: no cover rule in the tree.
            let plain = Search {
                cover: 0.0,
                ..cfg(0, 0)
            };
            let mut tree = Tree::new(&w, plain);
            for x in Bits(k.unknown().0).take(12) {
                let mut seen = Default::default();
                let by_rollout: f64 = lists
                    .iter()
                    .map(|(t, n)| *n as f64 * rollout(&k, x, t, Prior::NONE, &mut seen) as f64)
                    .sum();
                let cuts = tree.split(x, k.hits.0, &idx, &mut y);
                let mut by_tree: f64 = w.iter().map(|w| w.weight).sum();
                for o in 0..OUTCOMES {
                    let r = cuts[o]..cuts[o + 1];
                    if !r.is_empty() {
                        let h = advance(o, x, k.hits.0);
                        by_tree +=
                            tree.value(&mut y[r.clone()], &mut z[r], &mut [], h, false, None);
                    }
                }
                assert_eq!(by_tree, by_rollout, "cell {x} in {k:?}");
                // Shot by shot, world by world, play goes the same way.
                let by_world: f64 = tree
                    .finish(x, k.hits.0)
                    .iter()
                    .zip(&w)
                    .map(|(&t, w)| t as f64 * w.weight)
                    .sum();
                assert_eq!(by_world, by_rollout, "cell {x} in {k:?}");
            }
        }
    }

    #[test]
    fn hunting_partitions_and_cached_values_match_individual_worlds() {
        // A Cruiser and Destroyer in four open rows. Enough worlds to
        // update counts along the miss line and revisit single-ship hunts.
        let actual = Layout::new([0, 40, 120, 80, 180]).unwrap();
        let k = restricted(
            actual,
            ((1u128 << 40) - 1) << 60,
            &[0, 1, 2, 3, 4, 20, 21, 22, 23, 40, 41, 42],
        );
        let mut w = worlds(&k, &Posterior::compute(&k), 5000, Prior::NONE).unwrap();
        assert!(w.len() > 1000);
        let idx: Vec<_> = (0..w.len() as u32).collect();
        let mut ordered = vec![0; w.len()];
        for weighted in [false, true] {
            if weighted {
                for (i, world) in w.iter_mut().enumerate() {
                    world.weight = (1 + i % 7) as f64 / 8.0;
                }
            }
            let mut tree = Tree::new(&w, cfg(0, 0));
            for c in [60, 63, 74, 88, 99] {
                let cuts = tree.split(c, k.hits.0, &idx, &mut ordered);
                for o in 0..OUTCOMES {
                    let expected = idx
                        .iter()
                        .copied()
                        .filter(|&i| outcome(&w[i as usize], c, k.hits.0) == o);
                    assert!(ordered[cuts[o]..cuts[o + 1]].iter().copied().eq(expected));
                }
                // finish plays out every shot without the value tables
                // or incremental counts. after excludes the first shot.
                let expected: f64 = tree
                    .finish(c, k.hits.0)
                    .iter()
                    .zip(&w)
                    .map(|(&n, world)| (n - 1) as f64 * world.weight)
                    .sum();
                assert_eq!(tree.after(c, k.hits.0, &idx), expected);
            }
            assert_eq!(!tree.values[2].is_empty(), !weighted);
            assert_eq!(!tree.values[3].is_empty(), !weighted);
        }
    }

    #[test]
    fn costing_each_shot_plays_for_the_fewest_shots() {
        let shots: Vec<f64> = (0..=CELLS + 1).map(|t| t as f64).collect();
        for k in late_states(14, 40, 3000) {
            let w = worlds(&k, &Posterior::compute(&k), 3000, Prior::NONE).unwrap();
            let plain = Tree::new(&w, cfg(0, 0)).choose(k.hits.0, 1);
            assert_eq!(
                Tree::new(&w, cfg(0, 0)).choose_for(k.hits.0, 2, &shots),
                plain
            );
        }
    }

    #[test]
    fn stronger_continuations_never_cost_shots() {
        for k in late_states(13, 40, 300) {
            let w = worlds(&k, &Posterior::compute(&k), 300, Prior::NONE).unwrap();
            let n = w.len();
            let value = |solve, deep| {
                let mut x: Vec<u32> = (0..n as u32).collect();
                let (mut y, mut z) = (vec![0u32; n], vec![0u32; n]);
                Tree::new(&w, cfg(solve, deep)).value(&mut x, &mut y, &mut z, k.hits.0, true, None)
            };
            let greedy = value(0, 0);
            assert!(value(0, 300) <= greedy, "{k:?}");
            // Where the solver gets through, nothing beats it.
            if let Some((best, _)) = Tree::new(&w, cfg(64, 0)).solve(k.hits.0) {
                assert!(best <= value(0, 300), "{k:?}");
            }
        }
    }
}
