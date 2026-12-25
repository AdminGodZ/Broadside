//! Exact posterior over fleet layouts, given everything the shooter knows.
//!
//! A layout is consistent with the knowledge when
//! - no ship covers a miss and every hit is covered,
//! - each sunk ship contains its finishing shot and lies inside the hits that
//!   stood when it sank,
//! - no ship still afloat is fully hit.
//!
//! Under a uniform prior every consistent layout is equally likely, so the
//! posterior is a count. We count exactly, in three layers:
//! 1. enumerate placements of sunk ships (few candidates each);
//! 2. exact-cover search: take the lowest uncovered hit and branch on which
//!    afloat ship covers it, until every hit is accounted for;
//! 3. the ships left over touch no hit: they are "free" in the unexplored
//!    region. We loop over all but two of them and count the last pair in
//!    closed form with popcounts (pairs = n_a * n_b - overlapping pairs).
//!
//! Counts per (ship, placement) fall out of the loops for free, and cell
//! probabilities follow from those.

use crate::bitboard::{Bits, CELLS, NOT_COL0, NOT_COL9, SIZE, grow8, neighbours4};
use crate::fleet::{LENGTHS, SEGMENTS, SHIPS, SLOTS, Ship, THROUGH, starts};
use crate::game::{Knowledge, Outcome};
use crate::symmetry::{self, CELL_MAP, SLOT_MAP};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;

mod opening;

/// Layouts of an empty board per spacing (`empty_board_counts_every_layout`).
const TOTAL_FREE: u64 = 30_093_975_536;
const TOTAL_NO_EDGES: u64 = 5_797_542_752;
const TOTAL_APART: u64 = 3_851_502_784;

/// Positions worth caching: early ones, which recur across games and are the
/// slowest to count.
const CACHE_MIN_LAYOUTS: u64 = 100_000_000;
const CACHE_MAX_SHOTS: u32 = 24;
/// Each takes about 9 KB. A browser tab, on a phone too, gets by with less.
const CACHE_CAPACITY: usize = if cfg!(target_family = "wasm") {
    1_500
} else {
    10_000
};

const CRUISER: usize = Ship::Cruiser.index();
const SUBMARINE: usize = Ship::Submarine.index();
const THREES: u8 = (1 << CRUISER) | (1 << SUBMARINE);

type Cache = Mutex<HashMap<(Knowledge, Spacing), Arc<Posterior>>>;

fn cache() -> &'static Cache {
    static CACHE: OnceLock<Cache> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The positions this thread looked at last, whatever their size.
#[derive(Default)]
struct Recent {
    kept: Vec<(Knowledge, Spacing, Posterior)>,
    next: usize,
}

/// Enough for a position under every spacing and those one shot later.
const RECENT_KEPT: usize = 6;

thread_local! {
    static RECENT: RefCell<Recent> = const { RefCell::new(Recent { kept: Vec::new(), next: 0 }) };
}

impl Recent {
    fn get(&self, k: &Knowledge, gap: Spacing) -> Option<&Posterior> {
        let found = self.kept.iter().find(|e| e.1 == gap && e.0 == *k);
        found.map(|e| &e.2)
    }

    /// A position that differs from `k` only by one of its misses: the cell
    /// of that miss, and the position's posterior.
    fn before_miss(&self, k: &Knowledge, gap: Spacing) -> Option<(usize, Posterior)> {
        self.kept.iter().find_map(|(b, g, p)| {
            let new = k.misses.0 & !b.misses.0;
            let same = *g == gap && b.hits == k.hits && b.sunk == k.sunk;
            (same && new.is_power_of_two() && b.misses.0 & !k.misses.0 == 0)
                .then(|| (new.trailing_zeros() as usize, p.clone()))
        })
    }

    /// Replaces the oldest once full.
    fn put(&mut self, k: &Knowledge, gap: Spacing, p: Posterior) {
        if self.kept.len() < RECENT_KEPT {
            self.kept.push((*k, gap, p));
        } else {
            self.kept[self.next] = (*k, gap, p);
            self.next = (self.next + 1) % RECENT_KEPT;
        }
    }
}

/// How far apart the ships of a layout must lie for it to count.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Spacing {
    /// The rules: ships may touch.
    Free,
    /// No two ships share an edge (corners may meet).
    NoEdges,
    /// No two ships touch, not even at a corner.
    Apart,
}

impl Spacing {
    /// `m` and the cells around it that no other ship may use.
    #[inline]
    pub fn reach(self, m: u128) -> u128 {
        match self {
            Spacing::Free => m,
            Spacing::NoEdges => m | neighbours4(m),
            Spacing::Apart => grow8(m),
        }
    }
}

/// `Spacing::reach`, with the spacing fixed at compile time (0 = free,
/// 1 = no edges, 2 = apart) for the counting loops.
#[inline(always)]
fn reach<const G: u8>(m: u128) -> u128 {
    match G {
        0 => m,
        1 => m | neighbours4(m),
        _ => grow8(m),
    }
}

pub type Weights = [[u64; SLOTS]; SHIPS];

#[derive(Clone)]
pub struct Posterior {
    /// Number of layouts consistent with the knowledge.
    pub layouts: u64,
    /// `ships[s][slot]`: consistent layouts with ship `s` at placement `slot`.
    pub ships: Box<Weights>,
    /// `cells[i]`: consistent layouts with a ship on cell `i`.
    pub cells: [u64; CELLS],
}

impl Posterior {
    pub fn compute(k: &Knowledge) -> Self {
        Self::compute_with(k, 1)
    }

    /// Uses up to `threads` threads for the expensive counting loops.
    pub fn compute_with(k: &Knowledge, threads: usize) -> Self {
        Self::compute_fixed(k, &[], threads)
    }

    /// Like `compute_with`, but shares results for early positions (up to
    /// symmetry) through a process-wide cache. Results are identical.
    pub fn cached(k: &Knowledge, threads: usize) -> Self {
        Self::cached_spaced(k, Spacing::Free, threads)
    }

    /// Counts only the layouts that keep `gap` between their ships.
    pub fn compute_spaced(k: &Knowledge, gap: Spacing, threads: usize) -> Self {
        Self::count(k, &[], gap, threads)
    }

    /// `compute_spaced` through the cache.
    pub fn cached_spaced(k: &Knowledge, gap: Spacing, threads: usize) -> Self {
        // Heat, shot selection and judging visit the same position back to
        // back, even when it is too late or too small for the shared cache.
        if let Some(p) = RECENT.with_borrow(|recent| recent.get(k, gap).cloned()) {
            return p;
        }
        let p = Self::lookup(k, gap, threads);
        RECENT.with_borrow_mut(|recent| recent.put(k, gap, p.clone()));
        p
    }

    /// The layouts that fit a miss are those that fit the position before it,
    /// less those that would have made the shot a hit or a sinking. A ship
    /// through a given cell leaves far fewer to count.
    fn after_recent(k: &Knowledge, gap: Spacing, threads: usize) -> Option<Self> {
        let (cell, mut p) = RECENT.with_borrow(|recent| recent.before_miss(k, gap))?;
        let mut before = *k;
        before.misses.0 &= !(1 << cell);
        for o in before.occupied_outcomes(cell) {
            if p.cells[cell] == 0 {
                break;
            }
            let mut hit = before;
            hit.record(cell, o);
            let known = RECENT.with_borrow(|recent| recent.get(&hit, gap).cloned());
            p = p.minus(&known.unwrap_or_else(|| Self::compute_spaced(&hit, gap, threads)));
        }
        debug_assert_eq!(p.cells[cell], 0);
        Some(p)
    }

    fn lookup(k: &Knowledge, gap: Spacing, threads: usize) -> Self {
        let count = || {
            Self::after_recent(k, gap, threads)
                .unwrap_or_else(|| Self::compute_spaced(k, gap, threads))
        };
        if k.shots_fired() > CACHE_MAX_SHOTS {
            return count();
        }
        let (canon, t) = symmetry::canonical(k);
        if let Some(p) = cache().lock().unwrap().get(&(canon, gap)).cloned() {
            return p.untransform(t);
        }
        let p = if canon == Knowledge::new() {
            opening::expand(gap)
        } else {
            Self::after_miss(&canon, gap, threads).map_or_else(count, |p| p.untransform(t))
        };
        // Spaced counts are smaller for the same work: scale the bar by how
        // many layouts the spacing leaves in all.
        let bar = (CACHE_MIN_LAYOUTS as u128 * Self::total(gap) as u128
            / Self::total(Spacing::Free) as u128) as u64;
        if p.layouts >= bar {
            let image = Arc::new(p.transform(t));
            let mut c = cache().lock().unwrap();
            if c.len() < CACHE_CAPACITY {
                c.insert((canon, gap), image);
            }
        }
        p
    }

    /// A miss rules out just the layouts that would have given a hit.
    /// Before the first hit, no ship can sink, so this is one smaller
    /// count: a ship must run through the shot instead of starting anywhere.
    /// Any cached position one miss earlier works, in any orientation.
    fn after_miss(k: &Knowledge, gap: Spacing, threads: usize) -> Option<Self> {
        if k.hits.0 != 0 || threads > 1 {
            return None;
        }
        for c in Bits(k.misses.0) {
            let mut before = *k;
            before.misses.0 &= !(1 << c);
            let (canon, t) = symmetry::canonical(&before);
            let cached = cache().lock().unwrap().get(&(canon, gap)).cloned();
            if let Some(p) = cached {
                let parent = p.untransform(t);
                if parent.cells[c] == 0 {
                    return Some(parent);
                }
                before.hits.0 |= 1 << c;
                let hit = Self::compute_spaced(&before, gap, threads);
                debug_assert_eq!(hit.layouts, parent.cells[c]);
                return Some(parent.minus(&hit));
            }
        }
        None
    }

    /// What a shot at `cell` can lead to: every outcome that fits some
    /// layout, the position after it, and its share of the layouts. `self`
    /// must be the posterior of `k`.
    pub fn branches(&self, k: &Knowledge, cell: usize) -> Vec<(Outcome, Knowledge, f64)> {
        let mut out = Vec::with_capacity(4);
        // The miss comes last: its posterior follows from the others'.
        let hits = (self.cells[cell] > 0).then(|| k.occupied_outcomes(cell));
        for o in hits.into_iter().flatten().chain([Outcome::Miss]) {
            let mut after = *k;
            after.record(cell, o);
            let layouts = Self::cached(&after, 1).layouts;
            if layouts > 0 {
                out.push((o, after, layouts as f64 / self.layouts as f64));
            }
        }
        out
    }

    /// Layouts of an empty board that keep `gap` between their ships.
    pub fn total(gap: Spacing) -> u64 {
        match gap {
            Spacing::Free => TOTAL_FREE,
            Spacing::NoEdges => TOTAL_NO_EDGES,
            Spacing::Apart => TOTAL_APART,
        }
    }

    /// Maps a posterior of the image under transform `t` back to the original.
    fn untransform(&self, t: usize) -> Self {
        let mut out = Posterior {
            layouts: self.layouts,
            ships: Box::new([[0; SLOTS]; SHIPS]),
            cells: [0; CELLS],
        };
        for (c, &img) in CELL_MAP[t].iter().enumerate() {
            out.cells[c] = self.cells[img as usize];
        }
        for (ship, &len) in LENGTHS.iter().enumerate() {
            for slot in 0..SLOTS {
                if SEGMENTS[len][slot] != 0 {
                    out.ships[ship][slot] = self.ships[ship][SLOT_MAP[t][len][slot] as usize];
                }
            }
        }
        out
    }

    /// The posterior of the image under transform `t`.
    fn transform(&self, t: usize) -> Self {
        let mut out = Posterior {
            layouts: self.layouts,
            ships: Box::new([[0; SLOTS]; SHIPS]),
            cells: [0; CELLS],
        };
        for (c, &img) in CELL_MAP[t].iter().enumerate() {
            out.cells[img as usize] = self.cells[c];
        }
        for (ship, &len) in LENGTHS.iter().enumerate() {
            for slot in (0..SLOTS).filter(|&i| SEGMENTS[len][i] != 0) {
                out.ships[ship][SLOT_MAP[t][len][slot] as usize] = self.ships[ship][slot];
            }
        }
        out
    }

    /// Posterior with some ships additionally pinned to given placements.
    pub fn compute_fixed(k: &Knowledge, fixed: &[(usize, u8)], threads: usize) -> Self {
        Self::count(k, fixed, Spacing::Free, threads)
    }

    fn count(k: &Knowledge, fixed: &[(usize, u8)], gap: Spacing, threads: usize) -> Self {
        let mut s = Solver {
            misses: k.misses.0,
            hits: k.hits.0,
            gap,
            threads: threads.max(1),
            w: Box::new([[0; SLOTS]; SHIPS]),
        };
        let sunk: Vec<(usize, Vec<u8>)> = (0..SHIPS)
            .filter_map(|ship| {
                let len = LENGTHS[ship];
                if let Some(&(_, slot)) = fixed.iter().find(|f| f.0 == ship) {
                    let m = SEGMENTS[len][slot as usize];
                    let ok = m != 0
                        && m & k.misses.0 == 0
                        && match k.sunk[ship] {
                            Some(sk) => m >> sk.cell & 1 == 1 && m & !sk.hits.0 == 0,
                            None => m & !k.hits.0 != 0,
                        };
                    return Some((ship, if ok { vec![slot] } else { vec![] }));
                }
                let sk = k.sunk[ship]?;
                let t = THROUGH[len][sk.cell as usize];
                let cands = t.slots[..t.n as usize]
                    .iter()
                    .copied()
                    .filter(|&slot| SEGMENTS[len][slot as usize] & !sk.hits.0 == 0)
                    .collect();
                Some((ship, cands))
            })
            .collect();
        let afloat = fixed.iter().fold(k.afloat_mask(), |m, f| m & !(1 << f.0));
        let layouts = s.sunk(&sunk, 0, 0, afloat);

        // When neither three-cell ship was fixed or sunk, swapping their
        // names preserves every constraint. `cover` counted both orders
        // under one name. Split their combined counts evenly at every slot.
        if afloat & THREES == THREES && k.hits.0 != 0 {
            let (before, after) = s.w.split_at_mut(SUBMARINE);
            for (a, b) in before[CRUISER].iter_mut().zip(&mut after[0]) {
                debug_assert_eq!((*a + *b) % 2, 0);
                *a = (*a + *b) / 2;
                *b = *a;
            }
        }

        Self::from_counts(layouts, s.w)
    }

    fn from_counts(layouts: u64, ships: Box<Weights>) -> Self {
        let mut cells = [0u64; CELLS];
        for (ship, w) in ships.iter().enumerate() {
            for (slot, &n) in w.iter().enumerate() {
                if n != 0 {
                    for c in Bits(SEGMENTS[LENGTHS[ship]][slot]) {
                        cells[c] += n;
                    }
                }
            }
        }
        Posterior {
            layouts,
            ships,
            cells,
        }
    }

    /// Every joint placement of the afloat ships with its layout count (how
    /// many arrangements of the sunk ships go with it), ordered by slots.
    /// `self` must be the posterior of `k`. `None` if there are more than
    /// `limit` placements, or if walking them would take more than
    /// `ENUM_WORK * limit` layouts. Index by ship.
    pub fn enumerate_afloat(
        &self,
        k: &Knowledge,
        limit: usize,
    ) -> Option<Vec<([Option<u8>; SHIPS], u64)>> {
        self.enumerate_spaced(k, limit, Spacing::Free)
    }

    /// `enumerate_afloat` over the layouts that keep `gap` between their
    /// ships; `self` must be the posterior of `k` under the same `gap`.
    pub fn enumerate_spaced(
        &self,
        k: &Knowledge,
        limit: usize,
        gap: Spacing,
    ) -> Option<Vec<([Option<u8>; SHIPS], u64)>> {
        let sunk: Vec<(usize, Vec<u8>)> = (0..SHIPS)
            .filter_map(|ship| {
                let sk = k.sunk[ship]?;
                let len = LENGTHS[ship];
                let t = THROUGH[len][sk.cell as usize];
                let cands = t.slots[..t.n as usize]
                    .iter()
                    .copied()
                    .filter(|&slot| SEGMENTS[len][slot as usize] & !sk.hits.0 == 0)
                    .collect();
                Some((ship, cands))
            })
            .collect();
        // Each placement stands for at most one layout per arrangement of
        // the sunk ships: more layouts than that cannot fit the limit.
        let arrangements = sunk.iter().map(|(_, c)| c.len()).product::<usize>();
        if self.layouts > (limit as u64).saturating_mul(arrangements.max(1) as u64) {
            return None;
        }
        let mut e = Enumerator {
            misses: k.misses.0,
            hits: k.hits.0,
            gap,
            budget: limit.saturating_mul(arrangements.clamp(1, ENUM_WORK)),
            keys: Vec::new(),
        };
        // One byte per ship, first ship most significant; 0xFF = sunk.
        let none = sunk.iter().fold(0u64, |m, (s, _)| m | slot_key(*s, 0xFF));
        if !e.sunk(&sunk, 0, 0, k.afloat_mask(), none) {
            return None;
        }
        e.keys.sort_unstable();
        let mut out: Vec<([Option<u8>; SHIPS], u64)> = Vec::new();
        let mut last = None;
        for key in e.keys {
            if last == Some(key) {
                out.last_mut().unwrap().1 += 1;
                continue;
            }
            if out.len() == limit {
                return None;
            }
            last = Some(key);
            let mut t = [None; SHIPS];
            for (s, slot) in t.iter_mut().enumerate() {
                let b = (key >> (8 * (SHIPS - 1 - s))) as u8;
                *slot = (b != 0xFF).then_some(b);
            }
            out.push((t, 1));
        }
        Some(out)
    }

    /// `n` independent draws of placements for the ships still afloat,
    /// exactly from the posterior. `self` must be the posterior of `k`.
    /// Ships are drawn one at a time, each given the ones before it. Index
    /// by ship.
    pub fn sample_afloat(
        &self,
        k: &Knowledge,
        n: usize,
        rng: &mut crate::rng::Rng,
    ) -> Vec<[Option<u8>; SHIPS]> {
        let ships: Vec<usize> = Bits(k.afloat_mask() as u128).collect();
        // The second ship's odds depend on the first ship's slot alone, and
        // they are the costliest to count: keep them across draws.
        let mut second: HashMap<u8, Posterior> = HashMap::new();
        (0..n)
            .map(|_| {
                let mut fixed: Vec<(usize, u8)> = Vec::new();
                let mut out = [None; SHIPS];
                for (depth, &ship) in ships.iter().enumerate() {
                    let deeper;
                    let p = match depth {
                        0 => self,
                        1 => second
                            .entry(fixed[0].1)
                            .or_insert_with(|| Self::compute_fixed(k, &fixed, 1)),
                        _ => {
                            deeper = Self::compute_fixed(k, &fixed, 1);
                            &deeper
                        }
                    };
                    let mut r = rng.below(p.layouts);
                    let slot = p.ships[ship].iter().position(|&x| {
                        if r < x {
                            true
                        } else {
                            r -= x;
                            false
                        }
                    });
                    let slot = slot.expect("weights of each ship sum to the layout count") as u8;
                    fixed.push((ship, slot));
                    out[ship] = Some(slot);
                }
                out
            })
            .collect()
    }

    /// The layouts counted here but not in `inner`, which must count a
    /// subset of them.
    pub fn minus(&self, inner: &Posterior) -> Posterior {
        let mut out = self.clone();
        out.layouts -= inner.layouts;
        for (a, b) in out.cells.iter_mut().zip(&inner.cells) {
            *a -= b;
        }
        for (a, b) in out
            .ships
            .iter_mut()
            .flatten()
            .zip(inner.ships.iter().flatten())
        {
            *a -= b;
        }
        out
    }

    /// The layouts counted here or in `other`, which must count none of
    /// the same.
    pub fn plus(&self, other: &Posterior) -> Posterior {
        let mut out = self.clone();
        out.layouts += other.layouts;
        for (a, b) in out.cells.iter_mut().zip(&other.cells) {
            *a += b;
        }
        for (a, b) in out
            .ships
            .iter_mut()
            .flatten()
            .zip(other.ships.iter().flatten())
        {
            *a += b;
        }
        out
    }

    /// `[s][cell]`: consistent layouts with ship `s` on `cell`.
    pub fn ship_cells(&self) -> [[u64; CELLS]; SHIPS] {
        let mut out = [[0u64; CELLS]; SHIPS];
        for (ship, w) in self.ships.iter().enumerate() {
            for (slot, &n) in w.iter().enumerate() {
                if n != 0 {
                    for c in Bits(SEGMENTS[LENGTHS[ship]][slot]) {
                        out[ship][c] += n;
                    }
                }
            }
        }
        out
    }

    /// Probability that `cell` holds a ship.
    pub fn prob(&self, cell: usize) -> f64 {
        if self.layouts == 0 {
            0.0
        } else {
            self.cells[cell] as f64 / self.layouts as f64
        }
    }
}

struct Solver {
    misses: u128,
    hits: u128,
    gap: Spacing,
    threads: usize,
    w: Box<Weights>,
}

impl Solver {
    /// `placed`: cells of the ships placed so far; `near`: those cells and
    /// the ones around them that the spacing keeps clear of other ships.
    fn sunk(&mut self, list: &[(usize, Vec<u8>)], placed: u128, near: u128, afloat: u8) -> u64 {
        let Some(((ship, cands), rest)) = list.split_first() else {
            return self.cover(near, self.hits & !placed, afloat, 1);
        };
        let mut z = 0;
        for &slot in cands {
            let m = SEGMENTS[LENGTHS[*ship]][slot as usize];
            if m & near != 0 {
                continue;
            }
            let c = self.sunk(rest, placed | m, near | self.gap.reach(m), afloat);
            self.w[*ship][slot as usize] += c;
            z += c;
        }
        z
    }

    /// Assigns the uncovered hits to afloat ships, then counts the rest.
    fn cover(&mut self, near: u128, uncovered: u128, afloat: u8, copies: u64) -> u64 {
        if uncovered == 0 {
            return self.free(
                !(self.misses | near) & crate::Bitboard::FULL.0,
                afloat,
                copies,
            );
        }
        // Prune: the afloat ships must have room for every uncovered hit,
        // and each keeps at least one cell unhit.
        let room: usize = Bits(afloat as u128).map(|s| LENGTHS[s] - 1).sum();
        if room < uncovered.count_ones() as usize {
            return 0;
        }
        let h = uncovered.trailing_zeros() as usize;
        let blocked = self.misses | near;
        let mut z = 0;
        for ship in Bits(afloat as u128) {
            // Only branch on the Cruiser when both three-cell ships can
            // cover this hit. Everything below it has a second labelling.
            let copies = match ship {
                SUBMARINE if afloat & THREES == THREES => continue,
                CRUISER if afloat & THREES == THREES => 2,
                _ => copies,
            };
            let len = LENGTHS[ship];
            let t = THROUGH[len][h];
            for &slot in &t.slots[..t.n as usize] {
                let m = SEGMENTS[len][slot as usize];
                if m & blocked != 0 || m & !self.hits == 0 {
                    continue;
                }
                let c = self.cover(
                    near | self.gap.reach(m),
                    uncovered & !m,
                    afloat & !(1 << ship),
                    copies,
                );
                self.w[ship][slot as usize] += c;
                z += c;
            }
        }
        z
    }

    /// Ships in `afloat` placed anywhere inside `free`, touching no hit.
    fn free(&mut self, free: u128, afloat: u8, copies: u64) -> u64 {
        // Fixed-size bookkeeping: this runs at every leaf of the search and
        // inside rollouts, so it must not allocate.
        let mut ships = [0usize; SHIPS];
        let mut k = 0;
        for s in Bits(afloat as u128) {
            ships[k] = s;
            k += 1;
        }
        if k == 0 {
            return copies;
        }
        if k == 1 {
            let ship = ships[0];
            let mut z = 0;
            each(LENGTHS[ship], free, |slot, _| {
                self.w[ship][slot] += copies;
                z += copies;
            });
            return z;
        }
        let mut lens = [0usize; SHIPS];
        let mut n = [0u64; SHIPS];
        for i in 0..k {
            lens[i] = LENGTHS[ships[i]];
            let (h, v) = starts(lens[i], free);
            n[i] = (h.count_ones() + v.count_ones()) as u64;
            if n[i] == 0 {
                return 0;
            }
        }
        let lengths_of = |set: u32| {
            (0..k)
                .filter(|&i| set >> i & 1 == 1)
                .fold(0u8, |m, i| m | 1 << lens[i])
        };
        let all_ships = (1u32 << k) - 1;

        // Pick runs (choice of inner ships) until every length is an outer
        // ship of some run; outer loops are where per-placement counts come from.
        let inner_size = if k >= 3 { 2 } else { k as u32 - 1 };
        let mut runs = [0u32; SHIPS]; // inner ship sets, as bitmasks over 0..k
        let mut n_runs = 0;
        let mut covered = 0u8; // by length
        while covered != lengths_of(all_ships) {
            let mut best = (f64::INFINITY, 0u32);
            for inner in (0..=all_ships).filter(|b| b.count_ones() == inner_size) {
                let outer = all_ships & !inner;
                let new = lengths_of(outer) & !covered;
                if new == 0 {
                    continue;
                }
                let work: f64 = (0..k)
                    .filter(|&i| outer >> i & 1 == 1)
                    .map(|i| n[i] as f64)
                    .product();
                let score = work * inner_cost(&lens, inner) / new.count_ones() as f64;
                if score < best.0 {
                    best = (score, inner);
                }
            }
            covered |= lengths_of(all_ships & !best.1);
            runs[n_runs] = best.1;
            n_runs += 1;
        }

        let mut z_total = None;
        let mut done = 0u8;
        let mut local = [[0u64; SLOTS]; 3];
        for &inner in &runs[..n_runs] {
            let (mut outer, mut n_outer) = ([0usize; 3], 0);
            let (mut outer_lens, mut inner_lens) = ([0usize; 3], [0usize; 2]);
            let mut n_inner = 0;
            let mut work = inner_cost(&lens, inner);
            for i in 0..k {
                if inner >> i & 1 == 1 {
                    inner_lens[n_inner] = lens[i];
                    n_inner += 1;
                } else {
                    outer[n_outer] = i;
                    outer_lens[n_outer] = lens[i];
                    n_outer += 1;
                    work *= n[i] as f64;
                }
            }
            let threads = if work > 2e6 { self.threads } else { 1 };
            let local = &mut local[..n_outer];
            for row in local.iter_mut() {
                row.fill(0);
            }
            let (o, i) = (&outer_lens[..n_outer], &inner_lens[..n_inner]);
            let z = match self.gap {
                Spacing::Free => exec_parallel::<0>(o, i, free, local, threads),
                Spacing::NoEdges => exec_parallel::<1>(o, i, free, local, threads),
                Spacing::Apart => exec_parallel::<2>(o, i, free, local, threads),
            };
            debug_assert!(z_total.is_none_or(|t| t == z));
            z_total = Some(z);
            for (pos, &i) in outer[..n_outer].iter().enumerate() {
                let len = lens[i];
                if done >> len & 1 == 1 {
                    continue;
                }
                done |= 1 << len;
                for &ship in ships[..k].iter().filter(|&&s| LENGTHS[s] == len) {
                    for (acc, &x) in self.w[ship].iter_mut().zip(local[pos].iter()) {
                        *acc += copies * x;
                    }
                }
            }
        }
        copies * z_total.unwrap_or(1)
    }
}

/// Layouts `enumerate_afloat` may walk through per placement it may return.
const ENUM_WORK: usize = 16;

#[inline]
fn slot_key(ship: usize, slot: usize) -> u64 {
    (slot as u64) << (8 * (SHIPS - 1 - ship))
}

/// Walks every consistent layout like `Solver`, but lists the afloat ships'
/// placements instead of counting them.
struct Enumerator {
    misses: u128,
    hits: u128,
    gap: Spacing,
    /// Layouts left to walk before giving up.
    budget: usize,
    keys: Vec<u64>,
}

impl Enumerator {
    fn sunk(
        &mut self,
        list: &[(usize, Vec<u8>)],
        placed: u128,
        near: u128,
        afloat: u8,
        key: u64,
    ) -> bool {
        let Some(((ship, cands), rest)) = list.split_first() else {
            return self.cover(near, self.hits & !placed, afloat, key);
        };
        for &slot in cands {
            let m = SEGMENTS[LENGTHS[*ship]][slot as usize];
            if m & near == 0 && !self.sunk(rest, placed | m, near | self.gap.reach(m), afloat, key)
            {
                return false;
            }
        }
        true
    }

    fn cover(&mut self, near: u128, uncovered: u128, afloat: u8, key: u64) -> bool {
        if uncovered == 0 {
            return self.free(!(self.misses | near) & crate::Bitboard::FULL.0, afloat, key);
        }
        let room: usize = Bits(afloat as u128).map(|s| LENGTHS[s] - 1).sum();
        if room < uncovered.count_ones() as usize {
            return true;
        }
        let h = uncovered.trailing_zeros() as usize;
        let blocked = self.misses | near;
        for ship in Bits(afloat as u128) {
            let len = LENGTHS[ship];
            let t = THROUGH[len][h];
            for &slot in &t.slots[..t.n as usize] {
                let m = SEGMENTS[len][slot as usize];
                if m & blocked != 0 || m & !self.hits == 0 {
                    continue;
                }
                let key = key | slot_key(ship, slot as usize);
                let near = near | self.gap.reach(m);
                if !self.cover(near, uncovered & !m, afloat & !(1 << ship), key) {
                    return false;
                }
            }
        }
        true
    }

    fn free(&mut self, free: u128, afloat: u8, key: u64) -> bool {
        if afloat == 0 {
            if self.budget == 0 {
                return false;
            }
            self.budget -= 1;
            self.keys.push(key);
            return true;
        }
        let ship = afloat.trailing_zeros() as usize;
        let len = LENGTHS[ship];
        let rest = afloat & !(1 << ship);
        let (h, v) = starts(len, free);
        for (starts, vertical) in [(h, 0), (v, 1)] {
            for start in Bits(starts) {
                let slot = 2 * start + vertical;
                if !self.free(
                    free & !self.gap.reach(SEGMENTS[len][slot]),
                    rest,
                    key | slot_key(ship, slot),
                ) {
                    return false;
                }
            }
        }
        true
    }
}

/// Relative cost of the closed-form count for the `inner` ships (bitmask).
fn inner_cost(lens: &[usize; SHIPS], inner: u32) -> f64 {
    let mut l = (0..SHIPS).filter(|&i| inner >> i & 1 == 1).map(|i| lens[i]);
    match (l.next(), l.next()) {
        (Some(a), Some(b)) => (2 * (a + b - 1) + 2 * a * b + 6) as f64,
        _ => 2.0,
    }
}

/// Runs `exec` over `threads` disjoint shares of the outermost loop and sums.
fn exec_parallel<const G: u8>(
    outer: &[usize],
    inner: &[usize],
    free: u128,
    w: &mut [[u64; SLOTS]],
    threads: usize,
) -> u64 {
    if cfg!(target_arch = "wasm32") || threads <= 1 || outer.is_empty() {
        return exec::<G>(outer, inner, free, w, (0, 1));
    }
    let results: Vec<(u64, Vec<[u64; SLOTS]>)> = thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                s.spawn(move || {
                    let mut local = vec![[0u64; SLOTS]; outer.len()];
                    let z = exec::<G>(outer, inner, free, &mut local, (t, threads));
                    (z, local)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut z = 0;
    for (zt, local) in results {
        z += zt;
        for (acc, l) in w.iter_mut().zip(local) {
            for (a, x) in acc.iter_mut().zip(l) {
                *a += x;
            }
        }
    }
    z
}

/// Counts layouts of `outer` ships (looped, outermost first) plus `inner`
/// ships (closed form) inside `free`, adding per-placement counts of each outer
/// ship to `w`. `share = (i, n)`: only every n-th outermost placement, from i.
/// `G`: the spacing between ships, see `reach`.
fn exec<const G: u8>(
    outer: &[usize],
    inner: &[usize],
    free: u128,
    w: &mut [[u64; SLOTS]],
    share: (usize, usize),
) -> u64 {
    macro_rules! with_inner {
        ($f:expr) => {{
            // Share the loop nests across inner counts in the browser.
            // Keep each pair's arithmetic specialized for its lengths.
            #[cfg(target_arch = "wasm32")]
            let inner: fn(u128) -> u64 = $f;
            #[cfg(not(target_arch = "wasm32"))]
            let inner = $f;
            match outer.len() {
                0 => inner(free),
                1 => run1::<G>(outer, free, inner, w, share),
                2 => run2::<G>(outer, free, inner, w, share),
                3 => run3::<G>(outer, free, inner, w, share),
                _ => unreachable!("at most three outer ships"),
            }
        }};
    }
    macro_rules! pair {
        ($($a:literal $b:literal),*) => {
            match (inner[0], inner[1]) {
                $(($a, $b) => with_inner!(pair_count::<$a, $b, G>),)*
                _ => unreachable!("inner ships are a subsequence of LENGTHS"),
            }
        };
    }
    match inner.len() {
        0 => with_inner!(|_| 1),
        1 => match inner[0] {
            2 => with_inner!(count::<2>),
            3 => with_inner!(count::<3>),
            4 => with_inner!(count::<4>),
            5 => with_inner!(count::<5>),
            _ => unreachable!("ship lengths are 2..=5"),
        },
        // The loops preserve fleet order, and only length 3 occurs twice.
        _ => pair!(5 4, 5 3, 5 2, 4 3, 4 2, 3 3, 3 2),
    }
}

/// Calls `f(slot, mask)` for every `len`-ship placement inside `free`.
#[inline(always)]
fn each(len: usize, free: u128, mut f: impl FnMut(usize, u128)) {
    let (h, v) = starts(len, free);
    let seg = &SEGMENTS[len];
    for start in Bits(h) {
        f(2 * start, seg[2 * start]);
    }
    for start in Bits(v) {
        f(2 * start + 1, seg[2 * start + 1]);
    }
}

/// `each` restricted to every `share.1`-th placement starting at `share.0`.
#[inline(always)]
fn each_shared(len: usize, free: u128, share: (usize, usize), mut f: impl FnMut(usize, u128)) {
    let mut i = 0;
    each(len, free, |slot, m| {
        if i % share.1 == share.0 {
            f(slot, m);
        }
        i += 1;
    });
}

fn run1<const G: u8>(
    l: &[usize],
    free: u128,
    inner: impl Fn(u128) -> u64,
    w: &mut [[u64; SLOTS]],
    share: (usize, usize),
) -> u64 {
    let mut z = 0;
    each_shared(l[0], free, share, |s0, m0| {
        let c = inner(free & !reach::<G>(m0));
        w[0][s0] += c;
        z += c;
    });
    z
}

fn run2<const G: u8>(
    l: &[usize],
    free: u128,
    inner: impl Fn(u128) -> u64,
    w: &mut [[u64; SLOTS]],
    share: (usize, usize),
) -> u64 {
    let mut z = 0;
    each_shared(l[0], free, share, |s0, m0| {
        let f0 = free & !reach::<G>(m0);
        let mut z0 = 0;
        each(l[1], f0, |s1, m1| {
            let c = inner(f0 & !reach::<G>(m1));
            w[1][s1] += c;
            z0 += c;
        });
        w[0][s0] += z0;
        z += z0;
    });
    z
}

fn run3<const G: u8>(
    l: &[usize],
    free: u128,
    inner: impl Fn(u128) -> u64,
    w: &mut [[u64; SLOTS]],
    share: (usize, usize),
) -> u64 {
    let mut z = 0;
    each_shared(l[0], free, share, |s0, m0| {
        let f0 = free & !reach::<G>(m0);
        let mut z0 = 0;
        each(l[1], f0, |s1, m1| {
            let f1 = f0 & !reach::<G>(m1);
            let mut z1 = 0;
            each(l[2], f1, |s2, m2| {
                let c = inner(f1 & !reach::<G>(m2));
                w[2][s2] += c;
                z1 += c;
            });
            w[1][s1] += z1;
            z0 += z1;
        });
        w[0][s0] += z0;
        z += z0;
    });
    z
}

/// Placements of one `L`-ship inside `free`.
#[inline(always)]
fn count<const L: usize>(free: u128) -> u64 {
    let (h, v) = starts(L, free);
    (h.count_ones() + v.count_ones()) as u64
}

#[inline(always)]
fn pop(x: u128) -> u64 {
    x.count_ones() as u64
}

/// Parallel ships with the second starting at or after the first along
/// their direction. Count it once, at its start. A side neighbour overlaps
/// the same projection, an end neighbour begins one cell past the end.
#[inline(always)]
fn parallel<const L: usize, const G: u8>(
    (ha, va): (u128, u128),
    (hb, vb): (u128, u128),
    include_zero: bool,
) -> u64 {
    let mut n = 0;
    let left = (vb >> 1) & NOT_COL9;
    let right = (vb << 1) & NOT_COL0;
    for i in 0..L {
        if i == 0 && !include_zero {
            continue;
        }
        let (h, v) = (ha << i, va << (SIZE * i));
        n += pop(h & hb) + pop(v & vb);
        if G != 0 {
            n += pop(h & (hb << SIZE)) + pop(h & (hb >> SIZE));
            n += pop(v & left) + pop(v & right);
        }
    }
    if G != 0 {
        let (h, v) = ((ha << L) & NOT_COL0, va << (SIZE * L));
        n += pop(h & hb) + pop(v & vb);
        if G == 2 {
            n += pop(h & (hb << SIZE)) + pop(h & (hb >> SIZE));
            n += pop(v & left) + pop(v & right);
        }
    }
    n
}

/// Horizontal and vertical ships can cross at only one cell. Extend each
/// by one cell at both ends to count contacts too. A corner contact uses
/// an extension on both ships, an edge contact on exactly one.
#[inline(always)]
fn crossing<const H: usize, const V: usize, const G: u8>(h: u128, v: u128) -> u64 {
    let (left, right) = ((h >> 1) & NOT_COL9, (h << H) & NOT_COL0);
    let (up, down) = (v >> SIZE, v << (SIZE * V));
    let mut n = 0;
    for i in 0..H {
        let row = h << i;
        for j in 0..V {
            n += pop(row & (v << (SIZE * j)));
        }
        if G != 0 {
            n += pop(row & up) + pop(row & down);
        }
    }
    if G != 0 {
        for j in 0..V {
            let col = v << (SIZE * j);
            n += pop(left & col) + pop(right & col);
        }
        if G == 2 {
            n += pop(left & up) + pop(right & up) + pop(left & down) + pop(right & down);
        }
    }
    n
}

/// All pairs minus those that overlap or violate the spacing. Shifts along
/// a ship stay on the board by construction; only extensions past an end
/// and shifts to a neighbouring column need a column mask.
#[inline(always)]
fn pair_count<const A: usize, const B: usize, const G: u8>(free: u128) -> u64 {
    let a = starts(A, free);
    let b = starts(B, free);
    let na = pop(a.0) + pop(a.1);
    let nb = pop(b.0) + pop(b.1);
    let ab = parallel::<A, G>(a, b, false) + crossing::<A, B, G>(a.0, b.1);
    if A == B {
        // Swapping equal-length ships mirrors every offset and crossing.
        // At offset zero only, the ordered pairs are already all present.
        let sides = if G != 0 {
            2 * (pop(a.0 & (a.0 << SIZE)) + pop(a.1 & (a.1 << 1) & NOT_COL0))
        } else {
            0
        };
        na * nb - 2 * ab - na - sides
    } else {
        na * nb - ab - parallel::<B, G>(b, a, true) - crossing::<B, A, G>(b.0, a.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fleet::FLEET;
    use crate::game::{Board, Layout, Outcome};
    use crate::rng::Rng;

    fn brute_pairs(a: usize, b: usize, free: u128, gap: Spacing) -> u64 {
        let pa: Vec<u128> = (0..SLOTS)
            .map(|s| SEGMENTS[a][s])
            .filter(|&m| m != 0 && m & !free == 0)
            .collect();
        let pb: Vec<u128> = (0..SLOTS)
            .map(|s| SEGMENTS[b][s])
            .filter(|&m| m != 0 && m & !free == 0)
            .collect();
        pa.iter()
            .map(|x| pb.iter().filter(|y| gap.reach(*x) & **y == 0).count() as u64)
            .sum()
    }

    #[test]
    fn pair_count_matches_brute_force() {
        let mut rng = Rng::new(42);
        for trial in 0..60 {
            // Free masks from dense to sparse.
            let density = trial % 6;
            let mut free = crate::Bitboard::FULL.0;
            for _ in 0..density * 12 {
                free &= !(1u128 << rng.below(100));
            }
            macro_rules! check {
                ($($a:literal $b:literal),*) => {$(
                    assert_eq!(pair_count::<$a, $b, 0>(free), brute_pairs($a, $b, free, Spacing::Free), "{} {}", $a, $b);
                    assert_eq!(pair_count::<$a, $b, 1>(free), brute_pairs($a, $b, free, Spacing::NoEdges), "{} {} no edges", $a, $b);
                    assert_eq!(pair_count::<$a, $b, 2>(free), brute_pairs($a, $b, free, Spacing::Apart), "{} {} apart", $a, $b);
                )*};
            }
            check!(5 4, 5 3, 5 2, 4 3, 4 2, 3 3, 3 2, 2 2, 2 5, 5 5);
        }
    }

    /// Direct enumeration of the consistency definition, for cross-checking.
    fn naive(k: &Knowledge) -> (u64, [u64; CELLS]) {
        naive_spaced(k, Spacing::Free)
    }

    fn naive_spaced(k: &Knowledge, gap: Spacing) -> (u64, [u64; CELLS]) {
        let cands: Vec<Vec<u128>> = (0..SHIPS)
            .map(|s| {
                let len = LENGTHS[s];
                (0..SLOTS)
                    .map(|slot| SEGMENTS[len][slot])
                    .filter(|&m| m != 0 && m & k.misses.0 == 0)
                    .filter(|&m| match k.sunk[s] {
                        Some(sk) => m >> sk.cell & 1 == 1 && m & !sk.hits.0 == 0,
                        None => m & !k.hits.0 != 0,
                    })
                    .collect()
            })
            .collect();
        let mut z = 0;
        let mut cells = [0u64; CELLS];
        let mut stack = [0u128; SHIPS];
        #[allow(clippy::too_many_arguments)]
        fn rec(
            i: usize,
            used: u128,
            cands: &[Vec<u128>],
            k: &Knowledge,
            gap: Spacing,
            stack: &mut [u128; SHIPS],
            z: &mut u64,
            cells: &mut [u64; CELLS],
        ) {
            if i == SHIPS {
                if k.hits.0 & !used == 0 {
                    *z += 1;
                    for c in Bits(used) {
                        cells[c] += 1;
                    }
                }
                return;
            }
            for &m in &cands[i] {
                if stack[..i].iter().all(|&other| gap.reach(other) & m == 0) {
                    stack[i] = m;
                    rec(i + 1, used | m, cands, k, gap, stack, z, cells);
                }
            }
        }
        rec(0, 0, &cands, k, gap, &mut stack, &mut z, &mut cells);
        (z, cells)
    }

    /// Plays a game with a shooter that loves shooting next to hits, so we get
    /// states with clustered, partly-sunk ships.
    fn random_state(rng: &mut Rng, shots: usize) -> Knowledge {
        let layout = Layout::random(rng);
        let mut board = Board::new(layout);
        let mut k = Knowledge::new();
        for _ in 0..shots {
            let unknown = k.unknown().0;
            if unknown == 0 || k.won() {
                break;
            }
            let h = k.hits.0;
            let near = ((h << 1) | (h >> 1) | (h << 10) | (h >> 10)) & unknown;
            let cell = if near != 0 && rng.below(4) != 0 {
                rng.pick_bit(near)
            } else {
                rng.pick_bit(unknown)
            };
            let o = board.fire(cell);
            k.record(cell, o);
        }
        k
    }

    #[test]
    fn matches_naive_enumeration() {
        let mut rng = Rng::new(7);
        let mut checked = 0;
        while checked < 150 {
            let shots = 45 + rng.below(40) as usize;
            let k = random_state(&mut rng, shots);
            let (z, cells) = naive(&k);
            let p = Posterior::compute(&k);
            assert!(z > 0, "the true layout is always consistent");
            assert_eq!(p.layouts, z, "{k:?}");
            assert_eq!(p.cells, cells, "{k:?}");
            checked += 1;
        }
    }

    /// States from games on layouts that keep the spacing, so that spaced
    /// counts are not mostly zero.
    fn spaced_state(rng: &mut Rng, shots: usize, gap: Spacing) -> Knowledge {
        loop {
            let layout = Layout::random(rng);
            let apart = (0..SHIPS).all(|a| {
                (0..a).all(|b| gap.reach(layout.ship(FLEET[a]).0) & layout.ship(FLEET[b]).0 == 0)
            });
            if !apart {
                continue;
            }
            let mut board = Board::new(layout);
            let mut k = Knowledge::new();
            for _ in 0..shots {
                let unknown = k.unknown().0;
                if k.won() {
                    break;
                }
                let near = neighbours4(k.hits.0) & unknown;
                let cell = if near != 0 && rng.below(4) != 0 {
                    rng.pick_bit(near)
                } else {
                    rng.pick_bit(unknown)
                };
                let o = board.fire(cell);
                k.record(cell, o);
            }
            return k;
        }
    }

    #[test]
    fn spaced_counts_match_naive_enumeration() {
        let mut rng = Rng::new(71);
        for gap in [Spacing::NoEdges, Spacing::Apart] {
            let mut positive = 0;
            for i in 0..120 {
                let shots = 45 + rng.below(40) as usize;
                // Half the states come from layouts that break the spacing.
                let k = if i % 2 == 0 {
                    spaced_state(&mut rng, shots, gap)
                } else {
                    random_state(&mut rng, shots)
                };
                let (z, cells) = naive_spaced(&k, gap);
                let p = Posterior::compute_spaced(&k, gap, 1);
                assert_eq!(p.layouts, z, "{gap:?} {k:?}");
                assert_eq!(p.cells, cells, "{gap:?} {k:?}");
                positive += (z > 0) as usize;
                if i % 2 == 0 {
                    assert!(z > 0, "the true layout keeps the spacing");
                }
                // Its placements are those of the free count that keep it.
                if let Some(f) = p.enumerate_spaced(&k, 3000, gap) {
                    assert_eq!(f.iter().map(|x| x.1).sum::<u64>(), z);
                    let mut ships = [[0u64; SLOTS]; SHIPS];
                    for (t, w) in &f {
                        for s in 0..SHIPS {
                            if let Some(slot) = t[s] {
                                ships[s][slot as usize] += w;
                            }
                        }
                    }
                    for s in (0..SHIPS).filter(|&s| k.sunk[s].is_none()) {
                        assert_eq!(ships[s], p.ships[s]);
                    }
                }
            }
            assert!(positive >= 60);
        }
    }

    /// No hits at all: every ship is counted by the loops and the closed
    /// form, the path an empty board takes.
    #[test]
    fn spaced_counts_match_naive_enumeration_without_hits() {
        let mut rng = Rng::new(73);
        for trial in 0..8 {
            let mut k = Knowledge::new();
            for _ in 0..38 + trial {
                let c = rng.pick_bit(k.unknown().0);
                k.record(c, Outcome::Miss);
            }
            for gap in [Spacing::Free, Spacing::NoEdges, Spacing::Apart] {
                let (z, cells) = naive_spaced(&k, gap);
                let p = Posterior::compute_spaced(&k, gap, 1 + trial % 3);
                assert!(z > 0 || trial > 0);
                assert_eq!(p.layouts, z, "{gap:?} {k:?}");
                assert_eq!(p.cells, cells, "{gap:?} {k:?}");
            }
        }
    }

    #[test]
    fn spaced_counts_are_nested() {
        let mut rng = Rng::new(72);
        for _ in 0..10 {
            let k = spaced_state(&mut rng, 25, Spacing::Apart);
            let free = Posterior::compute(&k);
            let edges = Posterior::compute_spaced(&k, Spacing::NoEdges, 2);
            let apart = Posterior::compute_spaced(&k, Spacing::Apart, 2);
            assert!(apart.layouts > 0 && apart.layouts < edges.layouts);
            assert!(edges.layouts < free.layouts);
            for c in 0..CELLS {
                assert!(apart.cells[c] <= edges.cells[c] && edges.cells[c] <= free.cells[c]);
            }
            let cached = Posterior::cached_spaced(&k, Spacing::Apart, 1);
            assert_eq!(cached.cells, apart.cells);
            assert_eq!(cached.ships, apart.ships);
        }
    }

    #[test]
    fn parallel_matches_serial() {
        let mut rng = Rng::new(8);
        for _ in 0..5 {
            let k = random_state(&mut rng, 20);
            let a = Posterior::compute(&k);
            let b = Posterior::compute_with(&k, 4);
            assert_eq!(a.layouts, b.layouts);
            assert_eq!(a.cells, b.cells);
        }
    }

    #[test]
    fn cached_matches_direct_under_symmetry() {
        let mut rng = Rng::new(21);
        for _ in 0..20 {
            let k = random_state(&mut rng, 30);
            for t in 0..crate::symmetry::TRANSFORMS {
                let img = crate::symmetry::map_knowledge(t, &k);
                let a = Posterior::compute(&img);
                let b = Posterior::compute(&crate::symmetry::canonical(&img).0)
                    .untransform(crate::symmetry::canonical(&img).1);
                assert_eq!(a.cells, b.cells);
                assert_eq!(a.ships, b.ships);
            }
        }
    }

    #[test]
    #[ignore] // Dense opening positions are slow in debug builds.
    fn subtracting_a_hit_preserves_every_placement_count() {
        let mut k = Knowledge::new();
        for c in [92, 88, 57, 23, 1] {
            k.record(c, Outcome::Miss);
        }
        for gap in [Spacing::Free, Spacing::NoEdges, Spacing::Apart] {
            Posterior::cached_spaced(&k, gap, 1);
            let mut next = symmetry::map_knowledge(5, &k);
            let c = CELL_MAP[5][46] as usize;
            next.record(c, Outcome::Miss);
            let fast = Posterior::after_miss(&next, gap, 1).unwrap();
            let direct = Posterior::compute_spaced(&next, gap, 1);
            assert_eq!(fast.layouts, direct.layouts);
            assert_eq!(fast.cells, direct.cells);
            assert_eq!(fast.ships, direct.ships);
        }
    }

    #[test]
    fn enumerated_futures_sum_to_layouts() {
        let mut rng = Rng::new(31);
        let mut checked = 0;
        while checked < 30 {
            let shots = 50 + rng.below(25) as usize;
            let k = random_state(&mut rng, shots);
            if k.won() {
                continue;
            }
            let p = Posterior::compute(&k);
            if let Some(f) = p.enumerate_afloat(&k, 5000) {
                assert_eq!(f.iter().map(|x| x.1).sum::<u64>(), p.layouts);
                checked += 1;
            }
        }
    }

    #[test]
    fn enumerated_futures_match_pinned_counts() {
        let mut rng = Rng::new(32);
        let mut checked = 0;
        while checked < 30 {
            let shots = 45 + rng.below(35) as usize;
            let k = random_state(&mut rng, shots);
            let p = Posterior::compute(&k);
            let Some(f) = p.enumerate_afloat(&k, 3000) else {
                continue;
            };
            if k.won() {
                continue;
            }
            // One below the support is refused.
            assert!(p.enumerate_afloat(&k, f.len() - 1).is_none());
            let mut ships = [[0u64; SLOTS]; SHIPS];
            for (t, w) in &f {
                let fixed: Vec<(usize, u8)> = (0..SHIPS)
                    .filter_map(|s| t[s].map(|slot| (s, slot)))
                    .collect();
                assert_eq!(Posterior::compute_fixed(&k, &fixed, 1).layouts, *w);
                for &(s, slot) in &fixed {
                    ships[s][slot as usize] += w;
                }
            }
            for s in (0..SHIPS).filter(|&s| k.sunk[s].is_none()) {
                assert_eq!(ships[s], p.ships[s]);
            }
            checked += 1;
        }
    }

    #[test]
    fn samples_follow_the_posterior() {
        let mut rng = Rng::new(33);
        let mut checked = 0;
        while checked < 5 {
            let shots = 60 + rng.below(20) as usize;
            let k = random_state(&mut rng, shots);
            let p = Posterior::compute(&k);
            let Some(f) = p.enumerate_afloat(&k, 40) else {
                continue;
            };
            if k.won() || f.len() < 2 {
                continue;
            }
            let n = 20_000;
            let mut seen = vec![0u64; f.len()];
            for t in p.sample_afloat(&k, n, &mut rng) {
                let i = f.iter().position(|(u, _)| *u == t).expect("in the support");
                seen[i] += 1;
            }
            for ((_, layouts), &count) in f.iter().zip(&seen) {
                let expect = *layouts as f64 / p.layouts as f64;
                assert!((count as f64 / n as f64 - expect).abs() < 0.02, "{k:?}");
            }
            checked += 1;
        }
    }

    #[test]
    fn sunk_ship_cells_are_certain() {
        let mut rng = Rng::new(5);
        let layout = Layout::random(&mut rng);
        let mut board = Board::new(layout);
        let mut k = Knowledge::new();
        for c in layout.ship(FLEET[0]).iter() {
            let o = board.fire(c);
            k.record(c, o);
        }
        assert_eq!(k.sunk[0].map(|s| s.hits), Some(layout.ship(FLEET[0])));
        let p = Posterior::compute(&k);
        for c in layout.ship(FLEET[0]).iter() {
            assert_eq!(p.cells[c], p.layouts);
        }
        let _ = Outcome::Miss;
    }

    /// Slow in debug builds: `cargo test --release -- --ignored`
    #[test]
    #[ignore]
    fn empty_board_counts_every_layout() {
        let p = Posterior::compute_with(&Knowledge::new(), 8);
        assert_eq!(p.layouts, 30_093_975_536);
        // Each ship's placement counts sum to the total.
        for s in 0..SHIPS {
            assert_eq!(p.ships[s].iter().sum::<u64>(), p.layouts);
        }
        // Expected occupied cells is exactly 17.
        assert_eq!(p.cells.iter().sum::<u64>(), 17 * p.layouts);
        for gap in [Spacing::Free, Spacing::NoEdges, Spacing::Apart] {
            let p = Posterior::compute_spaced(&Knowledge::new(), gap, 8);
            assert_eq!(p.layouts, Posterior::total(gap), "{gap:?}");
            assert_eq!(p.cells.iter().sum::<u64>(), 17 * p.layouts);
        }
    }
}
