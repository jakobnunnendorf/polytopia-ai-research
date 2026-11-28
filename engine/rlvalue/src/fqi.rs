//! Fitted Q-iteration over a level set and the full state (experiment 37, David, issue #166).
//!
//! The level experiments 29-36 keyed their tables on (turn, level): the state did not record what the earlier
//! levels built, so the reward of a turn depended on the history that led there and the random walk's data valued
//! far-away levels as short visits. Here the state is the full learner state (cities, income, units, city levels,
//! techs, `strategic::fqi_phi`) and Q is a function of it: one linear model Q_t(s, a) = w . phi(s) per turn t and
//! level a, fitted by least squares (a small ridge) on the walk data, backwards from the last turn:
//!
//!   y = r + max over the levels a' one step from a of Q_{t+1}(s', a')        (0 after the last turn)
//!
//! with r the score gained during the turn. A level with fewer than min-count samples at a turn gets no model;
//! where no reachable level at the next turn has one, the target uses the observed rest of the game instead.
//! Alongside, the same regression evaluates "keep the default level" (fitted Q evaluation) for the predicted gain.
use crate::vi::DEFAULT_ACTION;
use crate::{read, Traj, R};
use rl_value::strategic::{fqi_phi, ActionSet, Fqi, State, FQI_FEATURES};
use serde_json::json;
use std::collections::HashMap;
use std::path::PathBuf;

const K: usize = FQI_FEATURES.len();

/// one learner turn of a game: state, level before, level played, reward of the turn, next state, observed rest
struct Sample {
    s: State,
    a: usize,
    r: f64,
    next: Option<State>,
    /// the observed score from the next state to the end (fallback when no next model exists)
    rest: f64,
}

/// (A / n + ridge I) w = b / n by Gaussian elimination with partial pivoting
pub(crate) fn solve(a: &[[f64; K]; K], b: &[f64; K], n: f64, ridge: f64) -> Option<Vec<f64>> {
    let mut m = [[0.0; K + 1]; K];
    for i in 0..K {
        for j in 0..K {
            m[i][j] = a[i][j] / n + if i == j { ridge } else { 0.0 };
        }
        m[i][K] = b[i] / n;
    }
    for c in 0..K {
        let p = (c..K).max_by(|&x, &y| m[x][c].abs().total_cmp(&m[y][c].abs()))?;
        if m[p][c].abs() < 1e-12 {
            return None;
        }
        m.swap(c, p);
        for r in 0..K {
            if r != c {
                let f = m[r][c] / m[c][c];
                for k in c..=K {
                    m[r][k] -= f * m[c][k];
                }
            }
        }
    }
    Some((0..K).map(|i| m[i][K] / m[i][i]).collect())
}

#[derive(Default, Clone)]
pub(crate) struct Acc {
    pub(crate) a: [[f64; K]; K],
    pub(crate) b: [f64; K],
    pub(crate) n: u32,
    yy: f64,
    y: f64,
}

impl Acc {
    pub(crate) fn add(&mut self, p: &[f64; K], y: f64) {
        for i in 0..K {
            for j in 0..K {
                self.a[i][j] += p[i] * p[j];
            }
            self.b[i] += p[i] * y;
        }
        self.n += 1;
        self.y += y;
        self.yy += y * y;
    }
}

pub struct FqiFit {
    pub fqi: Fqi,
    /// samples per turn and level
    pub n: Vec<Vec<u32>>,
    /// "keep the default level": one model per turn (for the default level only)
    pub stay: Vec<Option<Vec<f64>>>,
    /// mean over the games' first states: max Q at the default level, and the stay model's value
    pub v_start: f64,
    pub v_stay_start: f64,
    /// in-sample R^2 of the fitted models, pooled over all (turn, level)
    pub r2: f64,
}

fn dot(w: &[f64], s: &State) -> f64 {
    w.iter().zip(fqi_phi(s).iter()).map(|(x, y)| x * y).sum()
}

pub fn fit_fqi(train: &[Traj], set: &ActionSet, min_count: u32, ridge: f64) -> R<FqiFit> {
    let start = set.default.ok_or("a level set needs a default level")?;
    let mut by_turn: HashMap<i32, Vec<Sample>> = HashMap::new();
    let mut firsts: Vec<State> = Vec::new();
    for tr in train {
        let mut prev = start;
        for i in 0..tr.states.len() {
            let a = tr.actions[i];
            if a == DEFAULT_ACTION || a as usize >= set.len() {
                return Err(format!("action {a} in the data: not a level of {}", set.id));
            }
            let a = a as usize;
            if set.step(prev, a) != a {
                return Err(format!("level {prev} -> {a}: more than one step (data not from a level walk?)"));
            }
            let (r, next) = match tr.states.get(i + 1) {
                Some(s1) => ((tr.scores[i + 1] - tr.scores[i]) as f64, Some(*s1)),
                None => ((tr.fin - tr.scores[i]) as f64, None),
            };
            let rest = match next {
                Some(_) => (tr.fin - tr.scores[i + 1]) as f64,
                None => 0.0,
            };
            if i == 0 {
                firsts.push(tr.states[0]);
            }
            by_turn.entry(tr.states[i][0]).or_default().push(Sample { s: tr.states[i], a, r, next, rest });
            prev = a;
        }
    }
    let last = *by_turn.keys().max().ok_or("no data")?;
    if *by_turn.keys().min().unwrap() < 0 {
        return Err("negative turn in the data".into());
    }
    let nt = last as usize + 1;
    let na = set.len();
    let mut fqi = Fqi { w: vec![vec![None; na]; nt] };
    let mut stay: Vec<Option<Vec<f64>>> = vec![None; nt];
    let mut n = vec![vec![0u32; na]; nt];
    let (mut sse, mut sst) = (0.0, 0.0);
    for t in (0..nt).rev() {
        let Some(samples) = by_turn.get(&(t as i32)) else { continue };
        let mut acc = vec![Acc::default(); na];
        let mut acc_stay = Acc::default();
        for x in samples {
            let p = fqi_phi(&x.s);
            // the next turn's models are fitted already (later turns first)
            let (v, v_stay) = match &x.next {
                None => (0.0, 0.0),
                Some(s1) => {
                    let v = fqi.best(set, s1, x.a).map_or(x.rest, |b| b.1);
                    let vs = stay.get(s1[0] as usize).and_then(|w| w.as_ref()).map_or(x.rest, |w| dot(w, s1));
                    (v, vs)
                }
            };
            acc[x.a].add(&p, x.r + v);
            if x.a == start {
                acc_stay.add(&p, x.r + v_stay);
            }
        }
        for a in 0..na {
            n[t][a] = acc[a].n;
            if acc[a].n >= min_count {
                if let Some(w) = solve(&acc[a].a, &acc[a].b, acc[a].n as f64, ridge) {
                    fqi.w[t][a] = Some(w);
                }
            }
        }
        if acc_stay.n >= min_count {
            stay[t] = solve(&acc_stay.a, &acc_stay.b, acc_stay.n as f64, ridge);
        }
        // in-sample fit: residuals of this turn's targets under the fitted models
        for x in samples {
            if let Some(w) = &fqi.w[t][x.a] {
                let y = x.r + x.next.as_ref().map_or(0.0, |s1| fqi.best(set, s1, x.a).map_or(x.rest, |b| b.1));
                let e = y - dot(w, &x.s);
                sse += e * e;
            }
        }
        for a in 0..na {
            if fqi.w[t][a].is_some() && acc[a].n > 0 {
                sst += acc[a].yy - acc[a].y * acc[a].y / acc[a].n as f64;
            }
        }
    }
    let mean = |f: &dyn Fn(&State) -> Option<f64>| -> f64 {
        let v: Vec<f64> = firsts.iter().filter_map(|s| f(s)).collect();
        v.iter().sum::<f64>() / v.len().max(1) as f64
    };
    let v_start = mean(&|s| fqi.best(set, s, start).map(|b| b.1));
    let v_stay_start = mean(&|s| stay[s[0] as usize].as_ref().map(|w| dot(w, s)));
    Ok(FqiFit { fqi, n, stay, v_start, v_stay_start, r2: if sst > 0.0 { 1.0 - sse / sst } else { f64::NAN } })
}

pub fn fit_fqi_cmd(m: &HashMap<String, String>) -> R<()> {
    let files: Vec<&str> = m.get("train").ok_or("--train <file.tsv>[,<file.tsv>...] is required")?.split(',').filter(|x| !x.is_empty()).collect();
    let (meta, mut train) = read(files[0])?;
    let set = ActionSet::by_id(meta["actionSet"].as_str())?;
    if !set.is_level() {
        return Err(format!("{}: action set {} is not a level set (collect --driver walk)", files[0], set.id));
    }
    for f in &files[1..] {
        let (mt, tr) = read(f)?;
        for k in ["model", "opp", "players", "difficulty", "humanLearner", "actionSet"] {
            if mt[k] != meta[k] {
                return Err(format!("{f}: {k} {} differs from {}'s {}", mt[k], files[0], meta[k]));
            }
        }
        train.extend(tr);
    }
    let ridge: f64 = crate::get(m, "ridge", 1e-4)?;
    let out = PathBuf::from(m.get("out").ok_or("--out <dir> is required")?);
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let counts: Vec<u32> = m
        .get("min-count")
        .map(|s| s.split(',').map(|x| x.parse().map_err(|_| format!("--min-count {x:?}"))).collect::<R<Vec<_>>>())
        .transpose()?
        .unwrap_or(vec![100, 1000]);
    let mut runs = vec![];
    for &mc in &counts {
        let r = fit_fqi(&train, set, mc, ridge)?;
        let models: usize = r.fqi.w.iter().map(|row| row.iter().filter(|w| w.is_some()).count()).sum();
        let f = out.join(format!("policy-fqi-m{mc}.json"));
        let doc = json!({"tool": "rl-value fit-fqi", "model": meta["model"], "actions": set.id, "actionNames": set.names,
                         "features": FQI_FEATURES, "minCount": mc, "ridge": ridge, "train": files, "trainGames": train.len(),
                         "opp": meta["opp"], "players": meta["players"], "difficulty": meta["difficulty"], "humanLearner": meta["humanLearner"],
                         "vStart": r.v_start, "vKeepDefaultStart": r.v_stay_start, "predictedGain": r.v_start - r.v_stay_start, "r2": r.r2,
                         "models": models, "samples": r.n, "weights": r.fqi.w, "stayWeights": r.stay});
        std::fs::write(&f, serde_json::to_string(&doc).unwrap()).map_err(|e| e.to_string())?;
        println!(
            "fqi min-count {mc:>4}: {models} models over {} turns x {} levels, in-sample R^2 {:.3}; V(start) {:.0}, keep {} {:.0}, predicted gain {:+.0}  -> {}",
            r.fqi.w.len(),
            set.len(),
            r.r2,
            r.v_start,
            set.names[set.default.unwrap()],
            r.v_stay_start,
            r.v_start - r.v_stay_start,
            f.display()
        );
        runs.push(json!({"minCount": mc, "models": models, "r2": r.r2, "vStart": r.v_start, "vKeepDefaultStart": r.v_stay_start,
                         "predictedGain": r.v_start - r.v_stay_start, "policy": f.display().to_string()}));
    }
    let f = out.join("fqi-summary.json");
    std::fs::write(&f, serde_json::to_string_pretty(&json!({"tool": "rl-value fit-fqi", "actions": set.id, "features": FQI_FEATURES, "ridge": ridge,
                                                             "trainSetup": meta, "trainFiles": files, "trainGames": train.len(), "runs": runs})).unwrap())
        .map_err(|e| e.to_string())?;
    println!("json  {}", f.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rl_value::strategic::{read_fqi, StrategicPolicy, ECON5};

    /// a game on econ5 from x1 (3): the levels played and the scores at each turn's start, the final score;
    /// income (column 2) is `inc` every turn
    fn game(levels: &[u8], scores: &[i32], fin: i32, inc: i32) -> Traj {
        let states = (0..levels.len()).map(|t| [t as i32, 1, inc, 1, 1, 1]).collect();
        Traj { states, scores: scores.to_vec(), actions: levels.to_vec(), fin, won: false }
    }

    #[test]
    fn solve_recovers_a_linear_function() {
        // y = 3 + 2 * income/20 exactly: the fit gets the two weights and zero elsewhere
        let mut acc = Acc::default();
        for inc in [5, 10, 20, 40, 60] {
            for c in [1, 2, 4] {
                let s = [0, c, inc, 3, 4, 5];
                acc.add(&fqi_phi(&s), 3.0 + 2.0 * inc as f64 / 20.0);
            }
        }
        // with 15 points and 11 features the system is singular without the ridge: a tiny ridge makes it solvable
        let w = solve(&acc.a, &acc.b, acc.n as f64, 1e-9).unwrap();
        for inc in [7, 33] {
            let s = [0, 3, inc, 3, 4, 5];
            assert!((dot(&w, &s) - (3.0 + 2.0 * inc as f64 / 20.0)).abs() < 1e-3);
        }
    }

    #[test]
    fn fqi_learns_that_the_better_level_depends_on_income() {
        // from x1 (3), one turn: at income 10 going down to x0.75 (2) pays 30 against 10 for staying;
        // at income 40 staying pays 50 against 20 for going down. A (turn, level) table must pick one level for
        // both; the fitted Q picks by income.
        let mut g = vec![];
        for _ in 0..30 {
            g.push(game(&[2], &[0], 30, 10));
            g.push(game(&[3], &[0], 10, 10));
            g.push(game(&[2], &[0], 20, 40));
            g.push(game(&[3], &[0], 50, 40));
            // a third income so a curve through the four points is determined
            g.push(game(&[2], &[0], 25, 25));
            g.push(game(&[3], &[0], 30, 25));
        }
        let r = fit_fqi(&g, &ECON5, 10, 1e-6).unwrap();
        let low = [0, 1, 10, 1, 1, 1];
        let high = [0, 1, 40, 1, 1, 1];
        assert_eq!(r.fqi.best(&ECON5, &low, 3).unwrap().0, 2, "low income: down");
        assert_eq!(r.fqi.best(&ECON5, &high, 3).unwrap().0, 3, "high income: stay");
        assert!(r.fqi.w[0][4].is_none(), "x1.5 never played: no model");
        // stay value at the start: the mean over the starts of the stay model (10, 50, 30 -> 30)
        assert!((r.v_stay_start - 30.0).abs() < 0.5, "{}", r.v_stay_start);
    }

    #[test]
    fn two_turns_back_up_the_best_next_level() {
        // turn 0 at x1 then turn 1: from x0.75 (2) the next turn can reach x0.5 (1), which pays 100; from x1 (3)
        // only up to x0.75, which pays 10. So turn 0 should go down although its own reward is lower.
        let mut g = vec![];
        for _ in 0..20 {
            g.push(game(&[2, 1], &[0, 0], 100, 10)); // down, down: 0 + 100
            g.push(game(&[3, 2], &[0, 20], 30, 10)); // stay, down: 20 + 10
            g.push(game(&[3, 3], &[0, 20], 25, 10)); // stay, stay: 20 + 5
        }
        let r = fit_fqi(&g, &ECON5, 10, 1e-6).unwrap();
        let s0 = [0, 1, 10, 1, 1, 1];
        assert_eq!(r.fqi.best(&ECON5, &s0, 3).unwrap().0, 2);
        assert!((r.v_start - 100.0).abs() < 1.0 && (r.v_stay_start - 25.0).abs() < 1.0, "{} {}", r.v_start, r.v_stay_start);
    }

    #[test]
    fn policy_files_round_trip_and_play_one_step_at_a_time() {
        let mut g = vec![];
        for _ in 0..20 {
            g.push(game(&[2, 1], &[0, 0], 100, 10));
            g.push(game(&[3, 3], &[0, 20], 25, 10));
        }
        let r = fit_fqi(&g, &ECON5, 10, 1e-6).unwrap();
        let dir = std::env::temp_dir().join(format!("fqi-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("p.json");
        let doc = json!({"model": "greedy-full-probe-perf-r15", "actions": "econ5", "features": FQI_FEATURES, "weights": r.fqi.w});
        std::fs::write(&f, doc.to_string()).unwrap();
        let (_, set, back) = read_fqi(f.to_str().unwrap()).unwrap();
        assert_eq!((set.id, &back), ("econ5", &r.fqi));
        let p = StrategicPolicy::load(f.to_str().unwrap()).unwrap();
        let mut pick = p.picker();
        assert_eq!(pick(&[0, 1, 10, 1, 1, 1]), Some(2));
        assert_eq!(pick(&[1, 1, 10, 1, 1, 1]), Some(1));
        // a later turn without models keeps the level
        assert_eq!(pick(&[5, 1, 10, 1, 1, 1]), Some(1));
        // other features than this build's are refused
        std::fs::write(&f, json!({"model": "greedy-full-probe-perf-r15", "actions": "econ5", "features": ["1"], "weights": r.fqi.w}).to_string()).unwrap();
        assert!(read_fqi(f.to_str().unwrap()).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
