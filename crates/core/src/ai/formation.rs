//! Hiding the Destroyer beside a longer ship, and recognizing an opponent
//! who does the same. All information used here is public after a game.

use crate::bitboard::{Bitboard, CELLS, NOT_COL0, NOT_COL9, SIZE};
use crate::fleet::{LENGTHS, SEGMENTS, SHIPS, SLOTS, Ship};
use crate::game::Layout;
use crate::rng::Rng;
use std::sync::OnceLock;

const D: usize = Ship::Destroyer.index();
const TOP: u128 = (1 << SIZE) - 1;
const SIDES: u128 = Bitboard::FULL.0 & !(NOT_COL0 & NOT_COL9);
const RIM: u128 = TOP | TOP << (CELLS - SIZE) | SIDES;
const CORNERS: u128 = (TOP | TOP << (CELLS - SIZE)) & SIDES;

/// Long ships that lie parallel to the Destroyer and flush with one end.
/// Index by Destroyer slot, then by which side of it the larger ship is on.
type Flanks = [[Vec<(usize, usize)>; 2]; SLOTS];

fn flanks() -> &'static Flanks {
    static FLANKS: OnceLock<Flanks> = OnceLock::new();
    FLANKS.get_or_init(|| {
        let mut flanks: Flanks = std::array::from_fn(|_| Default::default());
        // Draw the pair facing right with the Destroyer above. Rotations
        // and reflections give both ends, both sides and both directions.
        for (ship, &len) in LENGTHS[..D].iter().enumerate() {
            for row in 1..SIZE {
                for col in 0..=SIZE - len {
                    let start = row * SIZE + col;
                    for t in &crate::symmetry::SLOT_MAP {
                        let long = t[len][2 * start] as usize;
                        let short = t[2][2 * (start - SIZE)] as usize;
                        let line = |s: usize| {
                            if s.is_multiple_of(2) {
                                s / 2 / SIZE
                            } else {
                                s / 2 % SIZE
                            }
                        };
                        let side = (line(long) > line(short)) as usize;
                        flanks[short][side].push((ship, long));
                    }
                }
            }
        }
        flanks
    })
}

fn sheltered(layout: &Layout) -> bool {
    flanks()[layout.slots[D] as usize].iter().all(|side| {
        side.is_empty()
            || side
                .iter()
                .any(|&(ship, slot)| layout.slots[ship] as usize == slot)
    })
}

/// On the rim a single parallel neighbour is enough. In the interior
/// use a longer ship on each side. Varying the formation keeps the
/// opponent from finding the Destroyer just by searching the four corners.
pub(super) fn guarded(rng: &mut Rng, corner: bool) -> Layout {
    let ship = if rng.below(4) == 0 {
        Ship::Battleship.index()
    } else {
        Ship::Carrier.index()
    };
    let t = &crate::symmetry::SLOT_MAP[rng.below(crate::symmetry::TRANSFORMS as u64) as usize];
    let col = if corner {
        0
    } else {
        rng.below((SIZE - LENGTHS[ship] + 1) as u64) as usize
    };
    let mut slots = [None; SHIPS];
    slots[D] = Some(t[2][2 * col]);
    slots[ship] = Some(t[LENGTHS[ship]][2 * (SIZE + col)]);
    complete(slots, RIM, rng)
}

/// Sandwich the short ship between the Carrier and Battleship. Neither
/// side nor the end of the longer ships is fixed.
pub(super) fn interior(rng: &mut Rng) -> Layout {
    let t = &crate::symmetry::SLOT_MAP[rng.below(crate::symmetry::TRANSFORMS as u64) as usize];
    let mut slots = [None; SHIPS];
    let row = 1 + rng.below((SIZE - 2) as u64) as usize;
    let col = rng.below((SIZE - 1) as u64) as usize;
    slots[D] = Some(t[2][2 * (SIZE * row + col)]);
    for (ship, r) in [(Ship::Carrier, row - 1), (Ship::Battleship, row + 1)] {
        let len = ship.size();
        // At least one alignment always fits on a ten-cell line.
        let x = if col + len > SIZE || (col + 2 >= len && rng.below(2) == 0) {
            col + 2 - len
        } else {
            col
        };
        slots[ship.index()] = Some(t[len][2 * (SIZE * r + x)]);
    }
    complete(slots, 0, rng)
}

/// Ships that do not lie side by side, with as few cells as possible on one
/// colour of the checkerboard. `None` if none came up.
pub(super) fn scattered(rng: &mut Rng, avoid: usize) -> Option<Layout> {
    (0..200).map(|_| Layout::random(rng)).find(|layout| {
        layout.contact() != 2
            && LENGTHS.iter().enumerate().all(|(s, len)| {
                len.is_multiple_of(2) || colour(layout.slots[s] as usize / 2) != avoid
            })
    })
}

fn complete(mut slots: [Option<u8>; SHIPS], avoid: u128, rng: &mut Rng) -> Layout {
    let mut used = avoid;
    for (s, slot) in slots.iter().enumerate() {
        if let Some(i) = slot {
            used |= SEGMENTS[LENGTHS[s]][*i as usize];
        }
    }
    for (s, slot) in slots.iter_mut().enumerate().filter(|(_, x)| x.is_none()) {
        let (h, v) = crate::fleet::starts(LENGTHS[s], Bitboard::FULL.0 & !used);
        let n = h.count_ones() + v.count_ones();
        if n == 0 {
            return Layout::random(rng);
        }
        let vertical = rng.below(n as u64) >= h.count_ones() as u64;
        let i = 2 * rng.pick_bit(if vertical { v } else { h }) + vertical as usize;
        *slot = Some(i as u8);
        used |= SEGMENTS[LENGTHS[s]][i];
    }
    Layout {
        slots: slots.map(Option::unwrap),
    }
}

/// Both formations have the same aim but different ways of giving the
/// game away. Keep separate records so that spotting one leaves the other.
#[derive(Default)]
pub(super) struct Defence {
    last: Option<usize>,
    exposed: [f64; 2],
    colours: [f64; 2],
}

fn colour(c: usize) -> usize {
    (c / SIZE + c % SIZE) % 2
}

impl Defence {
    pub(super) fn place(&mut self, rng: &mut Rng, first: bool) -> Option<Layout> {
        self.last = None;
        // A checkerboard hunter is hurt most by spaced ships with as
        // few cells as possible on its chosen colour. Touching gives it
        // free hits when it probes the neighbours of a hit.
        let hunts = self.colours.iter().sum::<f64>();
        if hunts >= 14.0
            && let Some(chosen) = self.colours.iter().position(|&x| x >= 0.95 * hunts)
            && let Some(layout) = scattered(rng, chosen)
        {
            return Some(layout);
        }
        // Leave a share for ordinary fleets even when both formations
        // work. Occasionally retry one the opponent used to read.
        let rim = if self.exposed[0] >= 1.5 {
            0.1
        } else if first {
            0.65
        } else {
            0.55
        };
        let inside = if self.exposed[1] >= 1.5 { 0.1 } else { 0.8 };
        if rng.f64() < rim {
            self.last = Some(0);
            let corner = first && rng.below(2) == 0;
            Some(guarded(rng, corner))
        } else if rng.f64() < inside {
            self.last = Some(1);
            Some(interior(rng))
        } else {
            None
        }
    }

    pub(super) fn observe(&mut self, layout: &Layout, shots: &[usize]) {
        let d = layout.ship(Ship::Destroyer);
        if let Some(i) = self.last.take() {
            // A game ending before shot 30 tells us nothing about an
            // untouched Destroyer. Two early discoveries prompt a switch.
            if shots.iter().take(30).any(|&c| d.has(c)) {
                self.exposed[i] = (self.exposed[i] + 1.0).min(3.0);
            } else if shots.len() >= 30 {
                self.exposed[i] = (self.exposed[i] - 0.75).max(0.0);
            }
        }
        // Count unprompted shots only, until the Destroyer is found.
        // The opponent can switch lattices once it has sunk.
        self.colours = self.colours.map(|v| v * 0.65);
        let fleet = crate::fleet::FLEET.map(|s| layout.ship(s).0);
        let mut fired = 0u128;
        for &c in shots {
            if !fleet.iter().any(|&m| m & fired != 0 && m & !fired != 0) {
                self.colours[colour(c)] += 1.0;
            }
            if d.has(c) {
                break;
            }
            fired |= 1 << c;
        }
    }
}

/// A fixed opponent for measuring how fast a shooter learns this pattern.
pub(super) struct Guarded;

impl super::Placer for Guarded {
    fn name(&self) -> String {
        "guarded".into()
    }
    fn place(&mut self, rng: &mut Rng) -> Layout {
        guarded(rng, false)
    }
}

/// Three possible habits for the Destroyer. The first two depend only
/// on its own slot. The third can suddenly become much more likely at a
/// particular slot when a larger ship is located.
#[derive(Clone, Default)]
pub(super) struct Formations {
    evidence: [f64; 3],
}

// Rates under random placement, rounded from 240,000 uniform games.
// A guard can be any of the other four ships.
const RANDOM: [f64; 3] = [0.218, 0.051, 0.0126];
const PRIOR: [f64; 3] = [0.005, 0.002, 0.001];
const HABIT: f64 = 0.85;

impl Formations {
    pub(super) fn observe(&mut self, layout: &Layout) {
        let d = SEGMENTS[2][layout.slots[D] as usize];
        let guarded = sheltered(layout);
        for (i, seen) in [d & RIM == d, d & CORNERS != 0, guarded]
            .into_iter()
            .enumerate()
        {
            let ratio = if seen {
                HABIT / RANDOM[i]
            } else {
                (1.0 - HABIT) / (1.0 - RANDOM[i])
            };
            // Bound the history in both directions so a change of habit
            // takes only a few games to notice.
            self.evidence[i] = (self.evidence[i] + ratio.ln()).clamp(-5.0, 10.0);
        }
    }

    /// Relative likelihoods at Destroyer slots. For a guard we use the
    /// posterior marginal of each possible protecting ship. This is an
    /// approximation while the guard's own location is still uncertain.
    pub(super) fn weights(&self, p: &crate::Posterior) -> Option<[f64; SLOTS]> {
        let odds: [f64; 3] = std::array::from_fn(|i| PRIOR[i] * self.evidence[i].exp());
        let sum = odds.iter().sum::<f64>();
        if sum < 0.05 || p.layouts == 0 {
            return None;
        }
        let mut out = [0.0; SLOTS];
        for (slot, v) in out.iter_mut().enumerate() {
            let d = SEGMENTS[2][slot];
            if d == 0 {
                continue;
            }
            // Each flank must be protected by a ship or the board edge.
            // Placements on the same side overlap. Between the sides use
            // a product of marginals, excluding the same ship twice.
            let mut sides = [[0.0; SHIPS]; 2];
            for (side, candidates) in sides.iter_mut().zip(&flanks()[slot]) {
                if candidates.is_empty() {
                    // The Destroyer's own index is unused by the larger
                    // ships, so it can stand for the board edge.
                    side[D] = 1.0;
                }
                for &(ship, i) in candidates {
                    side[ship] += p.ships[ship][i] as f64 / p.layouts as f64;
                }
            }
            let total = sides[1].iter().sum::<f64>();
            let guarded: f64 = sides[0]
                .iter()
                .zip(sides[1])
                .map(|(a, b)| a * (total - b))
                .sum();
            let mut w = 1.0;
            for (i, chance) in [
                (d & RIM == d) as u8 as f64,
                (d & CORNERS != 0) as u8 as f64,
                guarded.clamp(0.0, 1.0),
            ]
            .into_iter()
            .enumerate()
            {
                w += odds[i]
                    * (chance * HABIT / RANDOM[i]
                        + (1.0 - chance) * (1.0 - HABIT) / (1.0 - RANDOM[i]));
            }
            *v = (w / (1.0 + sum)).ln();
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Posterior;
    use crate::bitboard::neighbours4;
    use crate::game::{Knowledge, Outcome};

    #[test]
    fn formations_are_legal_and_vary_with_the_draw() {
        let mut rng = Rng::new(735);
        let mut rim = [false; SLOTS];
        let mut inside = [false; SLOTS];
        for _ in 0..2000 {
            let a = guarded(&mut rng, false);
            let b = interior(&mut rng);
            assert_eq!(Some(a), Layout::new(a.slots));
            assert_eq!(Some(b), Layout::new(b.slots));
            assert!(sheltered(&a));
            assert!(sheltered(&b));
            let d = b.ship(Ship::Destroyer).0;
            assert_ne!(d & !RIM, 0);
            for s in [Ship::Carrier, Ship::Battleship] {
                assert_eq!(d & neighbours4(b.ship(s).0), d);
            }
            rim[a.slots[D] as usize] = true;
            inside[b.slots[D] as usize] = true;
        }
        assert_eq!(rim.iter().filter(|&&b| b).count(), 36);
        assert!(inside.iter().filter(|&&b| b).count() > 130);
    }

    #[test]
    fn scattered_ships_keep_off_a_colour() {
        let mut rng = Rng::new(736);
        for avoid in [0, 1] {
            let found: Vec<Layout> = (0..40).filter_map(|_| scattered(&mut rng, avoid)).collect();
            assert!(found.len() > 30, "{}", found.len());
            for l in found {
                assert!(l.contact() < 2);
                // 17 cells, three ships of odd length: 7 is the fewest.
                let on = l.occupied().iter().filter(|&c| colour(c) == avoid).count();
                assert_eq!(on, 7);
            }
        }
    }

    #[test]
    fn short_games_are_censored_and_only_the_tried_formation_is_judged() {
        let mut rng = Rng::new(109);
        let layout = guarded(&mut rng, true);
        let mut defence = Defence::default();
        let d = layout.ship(Ship::Destroyer);
        let misses: Vec<_> = (!layout.occupied()).iter().take(30).collect();
        let hit = d.iter().next().unwrap();
        for _ in 0..2 {
            defence.last = Some(0);
            defence.observe(&layout, &[hit]);
        }
        assert_eq!(defence.exposed, [2.0, 0.0]);
        defence.last = Some(0);
        defence.observe(&layout, &misses[..29]);
        assert_eq!(defence.exposed, [2.0, 0.0]);
        defence.last = Some(0);
        defence.observe(&layout, &misses);
        assert_eq!(defence.exposed, [1.25, 0.0]);
    }

    #[test]
    fn checkerboard_detection_ignores_targeting_and_stops_at_the_destroyer() {
        let mut rng = Rng::new(42);
        let l = Layout::new([0, 40, 80, 120, 160]).unwrap();
        let mut defence = Defence::default();
        let mut shots: Vec<_> = (!l.occupied())
            .iter()
            .filter(|&x| colour(x) == 0)
            .take(20)
            .collect();
        // B1 is a miss following an open hit. Nothing after I1 counts.
        shots.extend([0, 10, 1, 2, 3, 4, 80, 81, 91, 93]);
        defence.observe(&l, &shots);
        assert_eq!(defence.colours, [22.0, 0.0]);
        let layout = defence.place(&mut rng, false).unwrap();
        assert!(layout.contact() < 2);
        for (s, &len) in LENGTHS.iter().enumerate() {
            if len % 2 == 1 {
                assert_eq!(colour(layout.slots[s] as usize / 2), 1);
            }
        }
    }

    #[test]
    fn learning_a_guard_changes_the_search_when_the_guard_is_found() {
        // Carrier at B3..B7. A3:A4 and A6:A7 are the two sheltered slots.
        let mut k = Knowledge::new();
        for c in 12..16 {
            k.record(c, Outcome::Hit);
        }
        k.record(16, Outcome::Sunk(Ship::Carrier));
        let p = Posterior::compute(&k);
        let mut f = Formations::default();
        assert!(f.weights(&p).is_none());
        let mut rng = Rng::new(917);
        for _ in 0..3 {
            f.observe(&guarded(&mut rng, false));
        }
        let w = f.weights(&p).unwrap();
        assert!(w[4] > w[6] + 2.0 && w[10] > w[6] + 2.0);
        // The opponent changes its mind. A single lucky guess shouldn't
        // keep the shooter searching this way forever.
        let plain = Layout::new([0, 40, 80, 120, 166]).unwrap();
        for _ in 0..10 {
            f.observe(&plain);
        }
        assert!(f.weights(&p).is_none());
    }
}
