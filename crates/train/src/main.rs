//! Trains the hunting network (`broadside_core::ai::net`) by playing.
//!
//! The network chooses the shots until the placements left can be listed;
//! from there the exact value of the position (play continued greedily over
//! every placement) stands in for the rest of the game. Games are scored in
//! shots, and the policy improves by proximal policy optimization with a
//! learned value as the baseline.
//!
//! `broadside-train train --out net.bin --minutes 60`
//! `broadside-train eval --net net.bin --games 20000`
//! `broadside-train pack --net net.bin --out hunt.net`
//!
//! It also writes the fleets the engine opens a match with:
//! `broadside-train book --out first.fleets`

mod grad;

use broadside_core::ai::Placer;
use broadside_core::ai::engine::{Broadside, Search, Step, best_det, best_random};
use broadside_core::ai::luck::Judge;
use broadside_core::ai::net::{Acts, HIDDEN, Input, Net, PARAMS, POLICY};
use broadside_core::ai::placement::AdaptivePlacer;
use broadside_core::ai::search::Tree;
use broadside_core::bitboard::{Bits, CELLS};
use broadside_core::fleet::SHIPS;
use broadside_core::symmetry::{CELL_MAP, TRANSFORMS};
use broadside_core::{Board, Knowledge, Layout, Rng};
use grad::{Adam, backward};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

struct Decision {
    x: Box<Input>,
    /// Cells to choose from, on the turned board, and the one chosen.
    pool: u128,
    shot: u8,
    logp: f32,
    value: f32,
    /// Shots until the next decision, or to the end of the game.
    cost: f32,
    advantage: f32,
    target: f32,
}

/// `log softmax` of `scores` over the cells of `pool`; -inf elsewhere.
fn log_softmax(scores: &[f32; CELLS], pool: u128) -> [f32; CELLS] {
    let top = Bits(pool)
        .map(|c| scores[c])
        .fold(f32::NEG_INFINITY, f32::max);
    let z: f32 = Bits(pool).map(|c| (scores[c] - top).exp()).sum();
    let ln = top + z.ln();
    let mut out = [f32::NEG_INFINITY; CELLS];
    for c in Bits(pool) {
        out[c] = scores[c] - ln;
    }
    out
}

fn turn_mask(m: u128, t: usize) -> u128 {
    Bits(m).fold(0, |a, c| a | 1 << CELL_MAP[t][c])
}

/// One game up to the point where the placements can be listed.
struct Played {
    /// Its expected length: the shots fired and the exact value of the
    /// position reached, less the luck on the way.
    length: f64,
    /// The same with the luck left in.
    raw: f64,
}

/// Plays a game with `judge` taking out the luck. The decisions go to `out`
/// if it is played to learn from (shots drawn from the policy) rather than
/// to be measured (best shots); with them comes how much of what follows a
/// shot counts toward its advantage per shot of distance.
fn play(
    e: &Broadside,
    s: Search,
    judge: &mut Judge,
    layout: Layout,
    rng: &mut Rng,
    out: Option<(&mut Vec<Decision>, f32)>,
) -> Played {
    let mut a = Box::<Acts>::default();
    let mut board = Board::new(layout);
    let mut k = Knowledge::new();
    let t = rng.below(TRANSFORMS as u64) as usize;
    judge.turn = t;
    let mut game: Vec<Decision> = Vec::new();
    let sampling = out.is_some();
    // Shots so far, less the luck.
    let mut fired = 0.0f64;
    let rest = loop {
        if k.won() {
            break 0.0;
        }
        let shot = match e.consider(&k, s, rng) {
            Step::Shot(c) => c,
            Step::Search(worlds) => {
                let rest = Tree::new(&worlds, s).expected(k.hits.0);
                if sampling && e.net.is_some() {
                    // Nothing to decide, but the value is known exactly.
                    game.push(Decision {
                        x: match judge.take(&k) {
                            Some((x, _)) => x,
                            None => Box::new(e.view(&k, t).expect("a live position")),
                        },
                        pool: 0,
                        shot: 0,
                        logp: 0.0,
                        value: rest as f32,
                        cost: fired as f32,
                        advantage: 0.0,
                        target: rest as f32,
                    });
                }
                break rest;
            }
            Step::Hunt(h) => match &e.net {
                None => best_random(h.pool, &h.scores, rng),
                Some(net) => {
                    let x = match judge.take(&k) {
                        Some((x, seen)) if judge.shares(net) => {
                            a = seen;
                            x
                        }
                        _ => {
                            let q = h.chances(&k, e.prior.as_deref());
                            let x = Box::new(h.input(&k, &q, t));
                            net.forward(&x, &mut a);
                            x
                        }
                    };
                    let scores = net.policy(&x, &a);
                    let pool = turn_mask(h.pool, t);
                    let shot = if sampling {
                        let lp = log_softmax(&scores, pool);
                        let mut r = rng.f64() as f32;
                        let shot = Bits(pool)
                            .find(|&c| {
                                r -= lp[c].exp();
                                r < 0.0
                            })
                            .unwrap_or(pool.trailing_zeros() as usize);
                        game.push(Decision {
                            value: net.value(&a).0,
                            x,
                            pool,
                            shot: shot as u8,
                            logp: lp[shot],
                            cost: fired as f32,
                            advantage: 0.0,
                            target: 0.0,
                        });
                        shot
                    } else {
                        best_det(pool, &scores.map(|x| x as f64))
                    };
                    (0..CELLS)
                        .find(|&c| CELL_MAP[t][c] as usize == shot)
                        .unwrap()
                }
            },
        };
        let outcome = board.fire(shot);
        fired += 1.0 - judge.luck(&k, shot, outcome);
        k.record(shot, outcome);
    };
    if let Some((out, lambda)) = out {
        let (mut next, mut next_value, mut adv) = ((fired + rest) as f32, 0.0, 0.0);
        for d in game.iter_mut().rev() {
            if d.pool == 0 {
                (next, next_value) = (d.cost, d.value);
                continue;
            }
            let at = d.cost;
            d.cost = next - at;
            next = at;
            adv = d.cost + next_value - d.value + lambda * adv;
            next_value = d.value;
            d.advantage = adv;
            d.target = d.value + adv;
        }
        out.append(&mut game);
    }
    Played {
        length: fired + rest,
        raw: k.shots_fired() as f64 + rest,
    }
}

/// Plays `games` games over `threads` threads; layouts from `seed`.
fn play_many(
    e: &(dyn Fn() -> Broadside + Sync),
    critic: &Arc<Net>,
    s: Search,
    games: u64,
    seed: u64,
    threads: usize,
    learn: Option<f32>,
) -> (Vec<Played>, Vec<Decision>) {
    let next = AtomicU64::new(0);
    let parts: Vec<_> = thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let e = e();
                    let mut judge = Judge::new(critic.clone(), 0);
                    let (mut lengths, mut decisions) = (Vec::new(), Vec::new());
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= games {
                            return (lengths, decisions);
                        }
                        let layout = Layout::random(&mut Rng::stream(seed, 2 * i));
                        let mut rng = Rng::stream(seed, 2 * i + 1);
                        let out = learn.map(|lambda| (&mut decisions, lambda));
                        let n = play(&e, s, &mut judge, layout, &mut rng, out);
                        lengths.push((i, n));
                    }
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().unwrap()).collect()
    });
    let mut lengths: Vec<Option<Played>> = (0..games).map(|_| None).collect();
    let mut decisions = Vec::new();
    for (l, mut d) in parts {
        for (i, n) in l {
            lengths[i as usize] = Some(n);
        }
        decisions.append(&mut d);
    }
    (lengths.into_iter().map(Option::unwrap).collect(), decisions)
}

fn mean_se(x: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let m = x.iter().sum::<f64>() / n;
    let v = x.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0);
    (m, (v / n).sqrt())
}

fn engine(net: Option<Arc<Net>>) -> Broadside {
    Broadside {
        net,
        learner: None,
        ..Broadside::new()
    }
}

fn search(exact: usize) -> Search {
    Search {
        exact_limit: exact,
        ..Broadside::new().search
    }
}

#[derive(Default)]
struct Losses {
    value: f64,
    values: f64,
    entropy: f64,
    kl: f64,
    n: f64,
}

/// The gradient of the loss over `batch`, summed, and its parts.
fn gradient(
    net: &Net,
    all: &[Decision],
    batch: &[u32],
    scale: f32,
    beta: f32,
    g: &mut [f32],
) -> Losses {
    const CLIP: f32 = 0.2;
    let mut l = Losses::default();
    let mut a = Box::<Acts>::default();
    for d in batch.iter().map(|&i| &all[i as usize]) {
        net.forward(&d.x, &mut a);
        let (v, h) = net.value(&a);
        // Value: squared error in units of ten shots.
        let err = v - d.target;
        l.value += (err * err) as f64;
        l.values += 1.0;
        let dv = 0.5 * err / 100.0;
        if d.pool == 0 {
            backward(net, &d.x, &a, &h, &[0.0; CELLS], dv, g);
            continue;
        }
        let lp = log_softmax(&net.policy(&d.x, &a), d.pool);
        let shot = d.shot as usize;
        let gain = -d.advantage * scale;
        let ratio = (lp[shot] - d.logp).exp();
        let clipped = if gain > 0.0 {
            ratio > 1.0 + CLIP
        } else {
            ratio < 1.0 - CLIP
        };
        // Loss: -ratio * gain - beta * entropy. By the scores:
        let pull = if clipped { 0.0 } else { -ratio * gain };
        let entropy: f32 = -Bits(d.pool).map(|c| lp[c].exp() * lp[c]).sum::<f32>();
        let mut ds = [0.0f32; CELLS];
        for c in Bits(d.pool) {
            let p = lp[c].exp();
            ds[c] = -pull * p + beta * p * (lp[c] + entropy);
        }
        ds[shot] += pull;
        backward(net, &d.x, &a, &h, &ds, dv, g);
        l.entropy += entropy as f64;
        l.kl += (d.logp - lp[shot]) as f64;
        l.n += 1.0;
    }
    l
}

struct Opts(HashMap<String, String>);

impl Opts {
    fn get<T: std::str::FromStr>(&self, name: &str, default: T) -> T {
        self.0.get(name).map_or(default, |v| {
            v.parse()
                .unwrap_or_else(|_| panic!("bad value for --{name}: {v}"))
        })
    }
}

fn load(path: &str) -> Net {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    Net::from_bytes(&bytes).unwrap_or_else(|| panic!("{path}: not a network"))
}

fn save(net: &Net, path: &str) {
    let bytes: Vec<u8> = net.w.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(path, bytes).unwrap_or_else(|e| panic!("{path}: {e}"));
}

/// Small random weights, except the policy's own output: it starts at zero,
/// so that play starts out as the hand-made rules, a little shaken.
fn fresh(rng: &mut Rng, sharpness: f32) -> Net {
    use broadside_core::ai::net::{LAYERS, VALUE, VALUE_IN, VALUE_OUT, block};
    let mut net = Net::zeros();
    let mut fill = |at: usize, n: usize, inputs: f32| {
        for w in &mut net.w[at..at + n] {
            *w = ((rng.f64() * 2.0 - 1.0) as f32) * (3.0 / inputs).sqrt();
        }
    };
    for l in 0..LAYERS {
        let b = block(l);
        // Residual layers start small.
        let shrink = if l == 0 { 1.0 } else { 4.0 };
        fill(
            b.conv,
            9 * b.inputs * HIDDEN,
            9.0 * b.inputs as f32 * shrink,
        );
        fill(b.side, b.sides * HIDDEN, b.sides as f32 * 4.0);
    }
    fill(VALUE_IN, HIDDEN * VALUE, HIDDEN as f32);
    fill(VALUE_OUT, VALUE, 4.0 * VALUE as f32);
    net.w[POLICY + HIDDEN] = sharpness;
    net
}

/// Plays the network's best shots and the hand-made rules on the same
/// layouts, the network also taking the luck out of both.
fn measure(net: &Arc<Net>, s: Search, games: u64, seed: u64, threads: usize) {
    let run = |own: Option<Arc<Net>>| {
        let e = || engine(own.clone());
        play_many(&e, net, s, games, seed, threads, None).0
    };
    let (a, b) = (run(Some(net.clone())), run(None));
    let by = |f: fn(&Played) -> f64| {
        let (a, b): (Vec<f64>, Vec<f64>) = (a.iter().map(f).collect(), b.iter().map(f).collect());
        let saved: Vec<f64> = a.iter().zip(&b).map(|(a, b)| b - a).collect();
        (mean_se(&a), mean_se(&b), mean_se(&saved))
    };
    let (a, b, d) = by(|g| g.length);
    let (_, raw, raw_d) = by(|g| g.raw);
    println!(
        "net {:.4} ± {:.4}  rules {:.4} ± {:.4}  saves {:+.4} ± {:.4}  (with luck: rules {:.3} ± {:.3}, saves {:+.3} ± {:.3})",
        a.0, a.1, b.0, b.1, d.0, d.1, raw.0, raw.1, raw_d.0, raw_d.1
    );
}

fn train(o: &Opts) {
    let out: String = o.get("out", "net.bin".into());
    let threads = o.get(
        "threads",
        thread::available_parallelism().map_or(1, |n| n.get()),
    );
    let (games, epochs, size) = (
        o.get("games", 2048u64),
        o.get("epochs", 3),
        o.get("batch", 4096usize),
    );
    let (lr0, lr1): (f32, f32) = (o.get("lr", 1e-3), o.get("lr-end", 1e-4));
    let (beta0, beta1): (f32, f32) = (o.get("entropy", 0.003), o.get("entropy-end", 0.0));
    let lambda: f32 = o.get("lambda", 0.9);
    let minutes: f64 = o.get("minutes", 10.0);
    let seed: u64 = o.get("seed", 1);
    let every: u32 = o.get("eval-every", 25);
    let eval_games: u64 = o.get("eval-games", 8000);
    let s = search(o.get("exact", 3000));
    let mut rng = Rng::new(seed ^ 0x5EED);
    let mut net = match o.0.get("init") {
        Some(p) => load(p),
        None => fresh(&mut rng, o.get("sharpness", 60.0)),
    };
    println!("{PARAMS} weights, {threads} threads");
    let start = Instant::now();
    let mut adam = Adam::new();
    let mut it = 0u32;
    loop {
        let done = start.elapsed().as_secs_f64() / 60.0 / minutes;
        let shared = Arc::new(net.clone());
        if it.is_multiple_of(every) || done >= 1.0 {
            print!(
                "it {it:5} {:6.1} min  ",
                start.elapsed().as_secs_f64() / 60.0
            );
            measure(&shared, s, eval_games, 77, threads);
            save(&net, &out);
        }
        if done >= 1.0 {
            return;
        }
        let lr = lr0 * (lr1 / lr0).powf(done as f32);
        let beta = beta0 + (beta1 - beta0) * done as f32;
        let t0 = Instant::now();
        let factory = || engine(Some(shared.clone()));
        let (lengths, decisions) = play_many(
            &factory,
            &shared,
            s,
            games,
            seed.wrapping_mul(1_000_003) + it as u64,
            threads,
            Some(lambda),
        );
        let t1 = t0.elapsed();
        let var = decisions
            .iter()
            .map(|d| (d.advantage as f64).powi(2))
            .sum::<f64>()
            / decisions.iter().filter(|d| d.pool != 0).count() as f64;
        let scale = 1.0 / var.sqrt() as f32;
        let mut order: Vec<u32> = (0..decisions.len() as u32).collect();
        let mut sum = Losses::default();
        for epoch in 0..epochs {
            for i in (1..order.len()).rev() {
                order.swap(i, rng.below(i as u64 + 1) as usize);
            }
            for batch in order.chunks(size).filter(|b| b.len() * 2 > size) {
                let share = batch.len().div_ceil(threads);
                let parts: Vec<(Vec<f32>, Losses)> = thread::scope(|scope| {
                    let workers: Vec<_> = batch
                        .chunks(share)
                        .map(|part| {
                            let (net, decisions) = (&net, &decisions);
                            scope.spawn(move || {
                                let mut g = vec![0.0; PARAMS];
                                let l = gradient(net, decisions, part, scale, beta, &mut g);
                                (g, l)
                            })
                        })
                        .collect();
                    workers.into_iter().map(|w| w.join().unwrap()).collect()
                });
                let mut g = vec![0.0f32; PARAMS];
                for (part, l) in &parts {
                    for (a, b) in g.iter_mut().zip(part) {
                        *a += b / batch.len() as f32;
                    }
                    if epoch + 1 == epochs {
                        sum.value += l.value;
                        sum.values += l.values;
                        sum.entropy += l.entropy;
                        sum.kl += l.kl;
                        sum.n += l.n;
                    }
                }
                adam.update(&mut net.w, &g, lr);
            }
        }
        if it.is_multiple_of(o.get("log-every", 5)) {
            let length: Vec<f64> = lengths.iter().map(|g| g.length).collect();
            let raw: Vec<f64> = lengths.iter().map(|g| g.raw).collect();
            println!(
                "it {it:5}  sampled {:.3} ± {:.3} ({:.3})  {} decisions  value rmse {:.2}  spread {:.2}  entropy {:.3}  kl {:.4}  factor {:.1}  play {:.1}s learn {:.1}s",
                mean_se(&length).0,
                mean_se(&length).1,
                mean_se(&raw).0,
                decisions.len(),
                (sum.value / sum.values).sqrt(),
                var.sqrt(),
                sum.entropy / sum.n,
                sum.kl / sum.n,
                net.w[POLICY + HIDDEN],
                t1.as_secs_f64(),
                (t0.elapsed() - t1).as_secs_f64(),
            );
        }
        it += 1;
    }
}

/// Writes `count` fleets for the first game against an unknown opponent, each
/// from a search of its own with `trials` trials, for `crates/core`:
/// `book --count 2000 --trials 1000 --out first.fleets`.
fn book(o: &Opts) {
    let threads = o.get(
        "threads",
        thread::available_parallelism().map_or(1, |n| n.get()),
    );
    let (count, trials) = (o.get("count", 2000usize), o.get("trials", 1000usize));
    let (seed, out) = (
        o.get("seed", 1u64),
        o.get::<String>("out", "first.fleets".into()),
    );
    let start = Instant::now();
    let next = AtomicUsize::new(0);
    let fleets = Mutex::new(vec![[0u8; SHIPS]; count]);
    thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= count {
                        return;
                    }
                    let mut placer = AdaptivePlacer::new();
                    (placer.trials, placer.book) = (trials, false);
                    let mut rng = Rng::new(seed.wrapping_mul(1_000_003) + i as u64);
                    fleets.lock().unwrap()[i] = placer.place(&mut rng).slots;
                    if (i + 1).is_multiple_of(100) {
                        println!("{} fleets, {:.0} s", i + 1, start.elapsed().as_secs_f64());
                    }
                }
            });
        }
    });
    let bytes = fleets.into_inner().unwrap().concat();
    std::fs::write(&out, bytes).unwrap_or_else(|e| panic!("{out}: {e}"));
}

fn main() {
    let mut args = std::env::args().skip(1);
    let command = args.next().unwrap_or_default();
    let mut o = HashMap::new();
    while let Some(a) = args.next() {
        let name = a
            .strip_prefix("--")
            .unwrap_or_else(|| panic!("what is {a}?"));
        o.insert(
            name.to_string(),
            args.next()
                .unwrap_or_else(|| panic!("--{name} needs a value")),
        );
    }
    let o = Opts(o);
    match command.as_str() {
        "train" => train(&o),
        "eval" => {
            let all = thread::available_parallelism().map_or(1, |n| n.get());
            let net = Arc::new(load(&o.get::<String>("net", "net.bin".into())));
            let s = search(o.get("exact", 3000));
            measure(
                &net,
                s,
                o.get("games", 20_000),
                o.get("seed", 78),
                o.get("threads", all),
            );
        }
        // Half the size, for `crates/core`: `pack --net n.bin --out hunt.net`.
        "pack" => {
            let net = load(&o.get::<String>("net", "net.bin".into()));
            let out = o.get::<String>("out", "hunt.net".into());
            std::fs::write(&out, net.packed()).unwrap_or_else(|e| panic!("{out}: {e}"));
        }
        "book" => book(&o),
        _ => {
            eprintln!("usage: broadside-train train|eval|pack|book [--option value ...]");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hand-written gradient against differences of the loss.
    #[test]
    fn gradient_matches_differences() {
        let mut rng = Rng::new(5);
        let mut net = fresh(&mut rng, 20.0);
        for w in &mut net.w[POLICY..POLICY + HIDDEN] {
            *w = rng.f64() as f32 - 0.5;
        }
        let shared = Arc::new(net.clone());
        let critic = shared.clone();
        let (_, d) = play_many(
            &|| engine(Some(shared.clone())),
            &critic,
            search(400),
            2,
            3,
            1,
            Some(0.9),
        );
        let batch: Vec<u32> = (0..d.len() as u32).collect();
        let batch: Vec<u32> = batch
            .into_iter()
            .filter(|&i| d[i as usize].pool != 0)
            .collect();
        let batch = &batch[batch.len() / 3..batch.len() / 3 + 4];
        let loss = |net: &Net| -> f64 {
            let mut a = Box::<Acts>::default();
            let mut sum = 0.0;
            for d in batch.iter().map(|&i| &d[i as usize]) {
                net.forward(&d.x, &mut a);
                let lp = log_softmax(&net.policy(&d.x, &a), d.pool);
                let v = net.value(&a).0;
                let entropy: f64 = -Bits(d.pool)
                    .map(|c| (lp[c].exp() * lp[c]) as f64)
                    .sum::<f64>();
                let ratio = (lp[d.shot as usize] - d.logp).exp() as f64;
                sum += ratio * d.advantage as f64 * 0.1 - 0.01 * entropy
                    + 0.25 * ((v - d.target) as f64).powi(2) / 100.0;
            }
            sum
        };
        let mut g = vec![0.0; PARAMS];
        gradient(&net, &d, batch, 0.1, 0.01, &mut g);
        let (mut checked, mut close) = (0, 0);
        for _ in 0..400 {
            let i = rng.below(PARAMS as u64) as usize;
            let h = 2e-3f32;
            let (mut up, mut down) = (net.clone(), net.clone());
            up.w[i] += h;
            down.w[i] -= h;
            let slope = (loss(&up) - loss(&down)) / (2.0 * h as f64);
            if slope.abs() > 1e-2 {
                checked += 1;
                // A step across a kink of the network misses; few do.
                close += ((slope - g[i] as f64).abs() < 0.05 * slope.abs() + 1e-3) as u32;
            }
        }
        assert!(
            checked > 30 && close * 10 >= checked * 9,
            "{close} of {checked}"
        );
    }
}
