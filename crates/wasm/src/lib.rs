//! The engine for the browser, one game against a human at a time.
//!
//! A plain C ABI over WebAssembly, so the page needs no glue code: every
//! call takes and returns numbers. Cells are `row * 10 + col`; ships are
//! indexed Carrier, Battleship, Cruiser, Submarine, Destroyer; placement slots
//! are `top-left cell * 2 + vertical`. Outcomes: 0 miss, 1 hit, 2 + ship sunk.
//!
//! The engine and its placer persist across games, so over a session it
//! learns where the player likes to put ships and where they shoot.

use broadside_core::ai::engine::Broadside;
use broadside_core::ai::placement::AdaptivePlacer;
use broadside_core::ai::{Placer, Shooter};
use broadside_core::{Board, Knowledge, Layout, Outcome, Rng};
use std::cell::RefCell;

struct Session {
    shooter: Broadside,
    placer: AdaptivePlacer,
    rng: Rng,
    /// The player's fleet once placed.
    fleet: Option<Layout>,
    // Commit the tie-breaks only if the prepared shot actually fires.
    pending: Option<(usize, Rng)>,
    engine_fleet: Layout,
    /// The one for the next game, if it was looked for ahead.
    next_fleet: Option<Layout>,
    /// The engine's fleet as the player shoots it, and the player's as the
    /// engine does; what each side knows.
    their_board: Board,
    our_board: Option<Board>,
    player: Knowledge,
    engine: Knowledge,
    player_shots: Vec<usize>,
    engine_shots: Vec<usize>,
    heat: [f32; 100],
}

thread_local! {
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
}

fn with<T>(f: impl FnOnce(&mut Session) -> T) -> T {
    SESSION.with(|s| f(s.borrow_mut().as_mut().expect("bs_new_game first")))
}

fn code(o: Outcome) -> i32 {
    match o {
        Outcome::Miss => 0,
        Outcome::Hit => 1,
        Outcome::Sunk(s) => 2 + s.index() as i32,
    }
}

/// The engine's belief, before it has seen a fleet, that the player puts
/// ships back where they lay. The play page offers the last fleet again, so
/// this starts far above the engine's own default. Measured over matches
/// against fleets kept for three games it saves 6.1 shots a game instead
/// of 4.9, and costs 0.06 against the equilibrium mix, which never repeats.
const PLAYER_REPEATS: f64 = 0.2;

/// Fleets the engine tries out before it places one. The browser runs on one
/// thread, on phones too, so it tries fewer than the engine's own default.
const TRIALS: usize = 40;

/// Starts a game (the first call also starts the session). The engine
/// places its fleet; the player places theirs with `bs_set_fleet`.
#[unsafe(no_mangle)]
pub extern "C" fn bs_new_game(seed: f64) {
    SESSION.with(|s| {
        let mut s = s.borrow_mut();
        if let Some(session) = s.as_mut() {
            session.engine_fleet = match session.next_fleet.take() {
                Some(fleet) => fleet,
                None => session.placer.place(&mut session.rng),
            };
            session.their_board = Board::new(session.engine_fleet);
            session.fleet = None;
            session.pending = None;
            session.our_board = None;
            session.player = Knowledge::new();
            session.engine = Knowledge::new();
            session.player_shots.clear();
            session.engine_shots.clear();
        } else {
            let mut rng = Rng::new(seed as u64);
            let mut placer = AdaptivePlacer::new();
            placer.trials = TRIALS;
            let engine_fleet = placer.place(&mut rng);
            let mut shooter = Broadside::new();
            shooter.repeats.prior = PLAYER_REPEATS;
            *s = Some(Session {
                shooter,
                placer,
                rng,
                fleet: None,
                pending: None,
                engine_fleet,
                next_fleet: None,
                their_board: Board::new(engine_fleet),
                our_board: None,
                player: Knowledge::new(),
                engine: Knowledge::new(),
                player_shots: Vec::new(),
                engine_shots: Vec::new(),
                heat: [0.0; 100],
            });
        }
    });
}

/// The player's fleet by slot per ship: 1 if legal (and taken), else 0.
#[unsafe(no_mangle)]
pub extern "C" fn bs_set_fleet(a: i32, b: i32, c: i32, d: i32, e: i32) -> i32 {
    let slots = [a, b, c, d, e].map(|x| x.clamp(0, 255) as u8);
    let Some(layout) = Layout::new(slots) else {
        return 0;
    };
    with(|s| {
        s.pending = None;
        s.fleet = Some(layout);
        s.our_board = Some(Board::new(layout));
    });
    1
}

/// The player fires at `cell` of the engine's fleet: the outcome, or -1 if
/// the cell is off the board or already shot.
#[unsafe(no_mangle)]
pub extern "C" fn bs_player_fire(cell: i32) -> i32 {
    with(|s| {
        if !(0..100).contains(&cell) || s.player.shots().has(cell as usize) {
            return -1;
        }
        let c = cell as usize;
        let o = s.their_board.fire(c);
        s.player.record(c, o);
        s.player_shots.push(c);
        code(o)
    })
}

/// Only the engine's own shot history matters with race search off. Don't
/// fire or observe an outcome until it's actually the engine's turn.
#[unsafe(no_mangle)]
pub extern "C" fn bs_ponder() {
    with(|s| {
        if s.pending.is_none() && s.our_board.is_some() && !s.engine.won() && !s.player.won() {
            let mut rng = s.rng.clone();
            let cell = s.shooter.choose_without_rollouts(&s.engine, &mut rng);
            s.pending = Some((cell, rng));
        }
    });
}

/// The engine fires: `cell * 16 + outcome`, or -1 before the player's
/// fleet is placed or after the engine has won.
#[unsafe(no_mangle)]
pub extern "C" fn bs_engine_fire() -> i32 {
    with(|s| {
        let Some(board) = s.our_board.as_mut() else {
            return -1;
        };
        if s.engine.won() {
            return -1;
        }
        let c = if let Some((cell, rng)) = s.pending.take() {
            s.rng = rng;
            cell
        } else {
            s.shooter.choose_without_rollouts(&s.engine, &mut s.rng)
        };
        let o = board.fire(c);
        s.engine.record(c, o);
        s.engine_shots.push(c);
        c as i32 * 16 + code(o)
    })
}

/// 1 once the player has sunk the engine's whole fleet.
#[unsafe(no_mangle)]
pub extern "C" fn bs_player_won() -> i32 {
    with(|s| s.player.won() as i32)
}

/// 1 once the engine has sunk the player's whole fleet.
#[unsafe(no_mangle)]
pub extern "C" fn bs_engine_won() -> i32 {
    with(|s| s.engine.won() as i32)
}

/// Close the board (including on resignation) and return the five slots
/// for the reveal. Read the bytes before calling the engine again.
#[unsafe(no_mangle)]
pub extern "C" fn bs_reveal() -> *const u8 {
    with(|s| {
        s.our_board = None;
        s.pending = None;
        s.engine_fleet.slots.as_ptr()
    })
}

/// After a game: both sides of the engine learn from it.
#[unsafe(no_mangle)]
pub extern "C" fn bs_finish() {
    with(|s| {
        if let Some(fleet) = s.fleet {
            s.shooter.learn(&fleet, &s.engine_shots);
        }
        s.placer.learn(&s.engine_fleet, &s.player_shots);
    });
}

/// After `bs_finish`: looks for the engine's next fleet ahead of the next
/// `bs_new_game`, which can take a second or more. The fleet is the same.
#[unsafe(no_mangle)]
pub extern "C" fn bs_prepare() {
    with(|s| {
        if s.next_fleet.is_none() {
            s.next_fleet = Some(s.placer.place(&mut s.rng));
        }
    });
}

/// Return the 100 probabilities in board order. The caller copies them
/// before the next call, which could grow WebAssembly memory.
#[unsafe(no_mangle)]
pub extern "C" fn bs_update_heat() -> *const f32 {
    with(|s| {
        s.heat = s.shooter.chances(&s.engine).map(|c| c as f32);
        s.heat.as_ptr()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pondering_is_speculative_and_does_not_change_play() {
        let play = |ponder: bool| {
            SESSION.with_borrow_mut(|s| *s = None);
            let mut results = Vec::new();
            for _ in 0..2 {
                bs_new_game(42.0);
                assert_eq!(bs_set_fleet(0, 20, 40, 60, 80), 1);
                for i in 0..4 {
                    if ponder {
                        bs_ponder();
                        bs_ponder();
                        with(|s| {
                            assert!(s.pending.is_some());
                            assert_eq!(s.engine.shots_fired(), i);
                        });
                    }
                    results.push(bs_player_fire(i as i32));
                    results.push(bs_engine_fire());
                }
                if ponder {
                    bs_ponder(); // discarded on resignation
                }
                bs_reveal();
                assert_eq!(bs_engine_fire(), -1);
                bs_finish();
                if ponder {
                    bs_prepare();
                    bs_prepare();
                }
                with(|s| results.extend(s.engine_fleet.slots.map(i32::from)));
            }
            results
        };
        assert_eq!(play(true), play(false));
    }
}
