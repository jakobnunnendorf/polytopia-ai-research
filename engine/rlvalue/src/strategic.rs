//! The strategic-action learner of David's track (issue #166), shared by `rl-value` and `rl-gate`.
//!
//! State: six exact integers of the learner seat, read at the start of each of its turns
//! (turn, cities, income, units, sum of city levels, techs).
//! Action: one action of an action set (`ActionSet`), chosen at the start of a learner turn and held for that turn.
//! An action multiplies the base bot's move-type factors (`FullWeights::ty`) of its move types by the boost.
//! `strategic5` (experiments 15, 21, 22): bot, expand, economy, army, research, where action 0 is the base bot
//! unchanged; `spend3` (experiment 23): economy, army, research; `spend4` (experiment 26): bot, economy, army,
//! research; `econ5` (experiment 29): a lasting economy level (build factor x0.25 .. x1.5), one step per turn;
//! `army5` and `research5` (experiments 30, 31): the same for train + attack and for research, x0.5 .. x2.
//! Policy: a table state -> action (`rl-value fit-vi` writes it), keyed on a subset of the six features
//! (`FeatureMask`; dropped features are 0 in the table). A state without an entry plays the action set's default:
//! action 0 for strategic5, the base bot unchanged for spend3.
use polycore::actions::apply_action;
use polycore::bot::{bot_step, GreedyWeights};
use polycore::bot_full::full_bot_step;
pub use polycore::bot_full::{full_weights, FullWeights};
use polycore::types::{Action, GameState};
use polycore::state::{self as st, NewGameOptions};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::BufRead;
use std::path::{Path, PathBuf};

pub type R<T> = Result<T, String>;

/// The learner's state: turn, cities, income, units, sum of city levels, techs.
pub type State = [i32; 6];
pub const FEATURES: [&str; 6] = ["turn", "cities", "income", "units", "levels", "techs"];

pub const ACTION_NAMES: [&str; 5] = ["bot", "expand", "economy", "army", "research"];
pub const NA: usize = ACTION_NAMES.len();
/// move types boosted by each action (indices into bot_full::FULL_ACTION_TYPES)
pub const BOOSTED: [&[usize]; NA] = [
    &[],      // bot: unchanged
    &[3, 5],  // expand: capture, examine
    &[13],    // economy: build
    &[12, 2], // army: train, attack
    &[0],     // research: research
];

/// An action set: the actions' names, the move types each one boosts, and what a state without a policy entry
/// plays (`default`: an action of the set, or None for the base bot unchanged).
#[derive(Debug, PartialEq)]
pub struct ActionSet {
    pub id: &'static str,
    pub names: &'static [&'static str],
    pub boosted: &'static [&'static [usize]],
    pub default: Option<usize>,
    /// a level set (experiment 29): action i multiplies the boosted types by `scale[i]` instead of the boost, and the
    /// action is a lasting level: the policy keys on the level before the turn and moves it one step at most
    pub scale: Option<&'static [f64]>,
    /// a pair of level sets (experiment 32): level i is (first set's level i / n, second set's level i % n), n the
    /// second set's size; each part moves one step at most per turn, and both parts' factors apply
    pub pair: Option<(&'static ActionSet, &'static ActionSet)>,
}

/// The five strategic actions of experiments 15, 21 and 22; action 0 is the base bot unchanged.
pub const STRATEGIC5: ActionSet = ActionSet { id: "strategic5", names: &ACTION_NAMES, boosted: &BOOSTED, default: Some(0), scale: None, pair: None };
/// Spending only (experiment 23, David): build, train and attack, research; expansion stays at the base weights.
pub const SPEND3: ActionSet = ActionSet { id: "spend3", names: &["economy", "army", "research"], boosted: &[&[13], &[12, 2], &[0]], default: None, scale: None, pair: None };
/// Spending with the bot unchanged as an action (experiment 26, David): bot, build, train and attack, research;
/// action 0 is also the default, so a state without an entry plays the bot unchanged.
pub const SPEND4: ActionSet =
    ActionSet { id: "spend4", names: &["bot", "economy", "army", "research"], boosted: &[&[], &[13], &[12, 2], &[0]], default: Some(0), scale: None, pair: None };
/// The economy level (experiment 29, David): the base bot's build factor times 0.25, 0.5, 0.75, 1 or 1.5, held
/// from turn to turn; it starts at x1 (the default, the base bot unchanged) and moves one step per turn at most.
pub const ECON5: ActionSet = ActionSet {
    id: "econ5",
    names: &["x0.25", "x0.5", "x0.75", "x1", "x1.5"],
    boosted: &[&[13], &[13], &[13], &[13], &[13]],
    default: Some(3),
    scale: Some(&[0.25, 0.5, 0.75, 1.0, 1.5]),
    pair: None,
};
/// Symmetric levels for a factor without a known direction (experiments 30 and 31): x0.5, x0.75, x1, x1.33, x2.
const SYM5_NAMES: [&str; 5] = ["x0.5", "x0.75", "x1", "x1.33", "x2"];
const SYM5_SCALE: [f64; 5] = [0.5, 0.75, 1.0, 1.33, 2.0];
/// The army level (experiment 30, David): the train and attack factors together (as spend3's army), held from turn
/// to turn, one step per turn, from x1.
pub const ARMY5: ActionSet = ActionSet { id: "army5", names: &SYM5_NAMES, boosted: &[&[12, 2], &[12, 2], &[12, 2], &[12, 2], &[12, 2]], default: Some(2), scale: Some(&SYM5_SCALE), pair: None };
/// The research level (experiment 31, David): the research factor, held from turn to turn, one step per turn, from x1.
pub const RESEARCH5: ActionSet = ActionSet { id: "research5", names: &SYM5_NAMES, boosted: &[&[0], &[0], &[0], &[0], &[0]], default: Some(2), scale: Some(&SYM5_SCALE), pair: None };
/// Economy and research levels together (experiment 32, David): econ5 times research5, 25 level pairs, index
/// economy * 5 + research; from (x1, x1), each part one step per turn.
pub const ECON_RESEARCH25: ActionSet = ActionSet {
    id: "econ-research25",
    names: &[
        "e0.25 r0.5", "e0.25 r0.75", "e0.25 r1", "e0.25 r1.33", "e0.25 r2",
        "e0.5 r0.5", "e0.5 r0.75", "e0.5 r1", "e0.5 r1.33", "e0.5 r2",
        "e0.75 r0.5", "e0.75 r0.75", "e0.75 r1", "e0.75 r1.33", "e0.75 r2",
        "e1 r0.5", "e1 r0.75", "e1 r1", "e1 r1.33", "e1 r2",
        "e1.5 r0.5", "e1.5 r0.75", "e1.5 r1", "e1.5 r1.33", "e1.5 r2",
    ],
    boosted: &[],
    default: Some(3 * 5 + 2),
    scale: None,
    pair: Some((&ECON5, &RESEARCH5)),
};
/// The economy level with symmetric levels (experiment 34, David): for a base whose build factor is already cut
/// (Probe Lean, r15 with build x0.25), x0.5, x0.75, x1, x1.33, x2; from x1, one step per turn.
pub const ECON5_SYM: ActionSet = ActionSet { id: "econ5-sym", names: &SYM5_NAMES, boosted: &[&[13], &[13], &[13], &[13], &[13]], default: Some(2), scale: Some(&SYM5_SCALE), pair: None };
/// Finer economy levels around Probe Lean's build weight (experiment 39, David, 8 Dec 2026): seven factors,
/// about 10-20% apart (roughly geometric), x1 = the base bot bit for bit.
const FINE7_NAMES: [&str; 7] = ["x0.67", "x0.8", "x0.9", "x1", "x1.1", "x1.25", "x1.5"];
const FINE7_SCALE: [f64; 7] = [0.67, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5];
pub const ECON7_FINE: ActionSet = ActionSet { id: "econ7-fine", names: &FINE7_NAMES, boosted: &[&[13], &[13], &[13], &[13], &[13], &[13], &[13]], default: Some(3), scale: Some(&FINE7_SCALE), pair: None };
/// Symmetric economy and research levels together (experiment 36, David): econ5-sym times research5, index
/// economy * 5 + research; from (x1, x1), each part one step per turn.
pub const ECON_RESEARCH_SYM25: ActionSet = ActionSet {
    id: "econ-research-sym25",
    names: &[
        "e0.5 r0.5", "e0.5 r0.75", "e0.5 r1", "e0.5 r1.33", "e0.5 r2",
        "e0.75 r0.5", "e0.75 r0.75", "e0.75 r1", "e0.75 r1.33", "e0.75 r2",
        "e1 r0.5", "e1 r0.75", "e1 r1", "e1 r1.33", "e1 r2",
        "e1.33 r0.5", "e1.33 r0.75", "e1.33 r1", "e1.33 r1.33", "e1.33 r2",
        "e2 r0.5", "e2 r0.75", "e2 r1", "e2 r1.33", "e2 r2",
    ],
    boosted: &[],
    default: Some(2 * 5 + 2),
    scale: None,
    pair: Some((&ECON5_SYM, &RESEARCH5)),
};
pub const ACTION_SETS: [&ActionSet; 10] = [&STRATEGIC5, &SPEND3, &SPEND4, &ECON5, &ARMY5, &RESEARCH5, &ECON_RESEARCH25, &ECON5_SYM, &ECON_RESEARCH_SYM25, &ECON7_FINE];

impl ActionSet {
    pub fn len(&self) -> usize {
        self.names.len()
    }
    /// By id; a missing id (files from before the field) is strategic5.
    pub fn by_id(id: Option<&str>) -> R<&'static ActionSet> {
        let id = id.unwrap_or(STRATEGIC5.id);
        ACTION_SETS.iter().copied().find(|a| a.id == id).ok_or(format!("unknown action set {id:?} (one of {})", ACTION_SETS.map(|a| a.id).join(", ")))
    }
    /// The base weights under each action of the set.
    pub fn weights<W: TypeScale>(&self, base: &W, boost: f64) -> Vec<W> {
        if let Some((a, b)) = self.pair {
            let wa = a.weights(base, boost);
            let nb = b.len();
            return (0..self.len())
                .map(|i| {
                    let mut w = wa[i / nb].clone();
                    let f = b.scale.map_or(boost, |s| s[i % nb]);
                    for &t in b.boosted[i % nb] {
                        w.scale_type(t, f);
                    }
                    w
                })
                .collect();
        }
        self.boosted
            .iter()
            .enumerate()
            .map(|(i, types)| {
                let f = self.scale.map_or(boost, |s| s[i]);
                let mut w = base.clone();
                for &t in *types {
                    w.scale_type(t, f);
                }
                w
            })
            .collect()
    }
    /// a level set: the action is a lasting level (see `scale`)
    pub fn is_level(&self) -> bool {
        self.scale.is_some() || self.pair.is_some()
    }
    /// the next level from `prev` for a wanted level `want`: at most one step (in each part of a pair)
    pub fn step(&self, prev: usize, want: usize) -> usize {
        if let Some((a, b)) = self.pair {
            let nb = b.len();
            return a.step(prev / nb, want / nb) * nb + b.step(prev % nb, want % nb);
        }
        want.clamp(prev.saturating_sub(1), (prev + 1).min(self.len() - 1))
    }
    /// a random-walk step from `prev` for the hash `h`: down, stay or up (in each part of a pair, independently);
    /// the caller still applies `step`
    pub fn walk(&self, prev: usize, h: u64) -> usize {
        if let Some((a, b)) = self.pair {
            let nb = b.len();
            return a.walk(prev / nb, h).min(a.len() - 1) * nb + b.walk(prev % nb, h / 3).min(nb - 1);
        }
        (prev + (h % 3) as usize).saturating_sub(1)
    }
    /// the factors of a level: one for a level set, one per part for a pair
    pub fn factors(&self, level: usize) -> Vec<f64> {
        match (self.pair, self.scale) {
            (Some((a, b)), _) => [a.factors(level / b.len()), b.factors(level % b.len())].concat(),
            (None, Some(s)) => vec![s[level]],
            (None, None) => vec![],
        }
    }
}

/// Weights an action set can scale: by move type, an index into bot_full::FULL_ACTION_TYPES.
pub trait TypeScale: Clone {
    fn scale_type(&mut self, t: usize, f: f64);
}

/// greedy-full: the type factor (`ty`), a multiplier on every positive score of that move type.
impl TypeScale for FullWeights {
    fn scale_type(&mut self, t: usize, f: f64) {
        self.ty[t] *= f;
    }
}

/// The learner seat's bot: greedy-full (experiments 15 to 39) or the simple greedy bot of 20 weights (`kind:
/// "greedy"`, bot.rs; experiment 41).
#[derive(Clone, Debug, PartialEq)]
pub enum BotWeights {
    Full(FullWeights),
    Greedy(GreedyWeights),
}

impl BotWeights {
    /// the bot's next move, as polyapi `playGames` plays a "full" or a "greedy" policy
    pub fn step(&self, s: &GameState) -> Action {
        match self {
            BotWeights::Full(w) => full_bot_step(s, w),
            BotWeights::Greedy(w) => bot_step(s, w),
        }
    }
    /// the greedy-full weights; panics for the simple bot (for tests and greedy-full-only code)
    pub fn full(&self) -> &FullWeights {
        match self {
            BotWeights::Full(w) => w,
            BotWeights::Greedy(_) => panic!("not a greedy-full bot"),
        }
    }
}

/// The simple bot has no type factors; a move type is scaled through the weights that score it (bot.rs
/// `score_with`): research -> research; attack -> kill, hit; capture; examine; train; build -> growBase,
/// growPerPop, otherBuild (the economy buildings; a population building scores growBase + growPerPop * pop -
/// cost, so the cost is not scaled). Only the types the action sets boost are mapped.
impl TypeScale for BotWeights {
    fn scale_type(&mut self, t: usize, f: f64) {
        match self {
            BotWeights::Full(w) => w.scale_type(t, f),
            BotWeights::Greedy(w) => match t {
                0 => w.research *= f,
                2 => {
                    w.kill *= f;
                    w.hit *= f;
                }
                3 => w.capture *= f,
                5 => w.examine *= f,
                12 => w.train *= f,
                13 => {
                    w.grow_base *= f;
                    w.grow_per_pop *= f;
                    w.other_build *= f;
                }
                _ => panic!("move type {t} has no simple-bot weight to scale"),
            },
        }
    }
}

/// The base weights under each strategic action of strategic5; index 0 is the base unchanged.
pub fn action_weights(base: &FullWeights, boost: f64) -> Vec<FullWeights> {
    STRATEGIC5.weights(base, boost)
}

/// Which of the six features a policy keys on; a dropped feature is set to 0 before the lookup.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureMask(pub [bool; 6]);

impl FeatureMask {
    pub const ALL: FeatureMask = FeatureMask([true; 6]);
    /// From feature names (a subset of FEATURES, any order).
    pub fn from_names<S: AsRef<str>>(names: &[S]) -> R<FeatureMask> {
        let mut m = [false; 6];
        for n in names {
            let i = FEATURES.iter().position(|f| *f == n.as_ref()).ok_or(format!("unknown feature {:?} (one of {})", n.as_ref(), FEATURES.join(", ")))?;
            m[i] = true;
        }
        if !m.iter().any(|x| *x) {
            return Err("no features".into());
        }
        Ok(FeatureMask(m))
    }
    /// From a header's "features" field; missing = all six.
    pub fn from_json(v: &Value) -> R<FeatureMask> {
        match v {
            Value::Null => Ok(FeatureMask::ALL),
            Value::Array(a) => FeatureMask::from_names(&a.iter().map(|x| x.as_str().unwrap_or("?").to_string()).collect::<Vec<_>>()),
            _ => Err("\"features\" must be a list of feature names".into()),
        }
    }
    pub fn names(&self) -> Vec<&'static str> {
        (0..6).filter(|&i| self.0[i]).map(|i| FEATURES[i]).collect()
    }
    pub fn has_turn(&self) -> bool {
        self.0[0]
    }
    pub fn project(&self, s: &State) -> State {
        let mut o = *s;
        for i in 0..6 {
            if !self.0[i] {
                o[i] = 0;
            }
        }
        o
    }
}

/// The state of seat `p` now.
pub fn features(s: &polycore::types::GameState, p: i32) -> State {
    let mut cities = 0;
    let mut levels = 0;
    for c in s.cities.iter().filter(|c| c.owner == p) {
        cities += 1;
        levels += c.level;
    }
    let units = s.units.iter().filter(|u| u.owner == p).count() as i32;
    [s.turn, cities, st::income(s, p), units, levels, s.players[p as usize].techs.len() as i32]
}

pub fn repo_root() -> PathBuf {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    p.canonicalize().unwrap_or(p)
}

/// A file path as given (from the working directory), else from the repo root.
pub fn resolve(path: &str) -> PathBuf {
    let p = Path::new(path);
    if p.exists() {
        p.to_path_buf()
    } else {
        repo_root().join(path)
    }
}

/// The model.json of a model id under models/, a model folder or a model.json path.
fn model_json(id: &str) -> R<(PathBuf, Value)> {
    let p = Path::new(id);
    let f = if p.is_file() {
        p.to_path_buf()
    } else if p.join("model.json").is_file() {
        p.join("model.json")
    } else {
        repo_root().join("models").join(id).join("model.json")
    };
    let text = std::fs::read_to_string(&f).map_err(|e| format!("{}: {e}", f.display()))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", f.display()))?;
    Ok((f, v))
}

/// greedy-full weights of a model id under models/, a model folder or a model.json path
pub fn model_weights(id: &str) -> R<FullWeights> {
    let (f, v) = model_json(id)?;
    if v["kind"].as_str() != Some("greedy-full") {
        return Err(format!("{}: only greedy-full models are supported", f.display()));
    }
    full_weights(&v["full"])
}

/// The learner's bot of a model: greedy-full, or the simple greedy bot (its `weights` as polyapi reads them;
/// greedy-v1 stores `{}`, the default weights, as rl-gate's `bot_policy`).
pub fn model_bot(id: &str) -> R<BotWeights> {
    let (f, v) = model_json(id)?;
    match v["kind"].as_str() {
        Some("greedy-full") => Ok(BotWeights::Full(full_weights(&v["full"])?)),
        Some("greedy") => {
            let w = &v["weights"];
            if w.is_null() || w.as_object().map_or(false, |o| o.is_empty()) {
                Ok(BotWeights::Greedy(GreedyWeights::default_weights()))
            } else {
                Ok(BotWeights::Greedy(GreedyWeights::from_json(w).map_err(|e| format!("{}: {e}", f.display()))?))
            }
        }
        k => Err(format!("{}: model kind {k:?}: only greedy-full and greedy models can be the learner's bot", f.display())),
    }
}

/// A policy file: an optional `# {json}` header line (fit-vi writes the base model and the boost there), a column
/// header, then one row per state: turn, cities, income, units, levels, techs, action, and further columns that are
/// ignored.
pub fn read_table(path: &str) -> R<(Value, HashMap<State, u8>)> {
    let f = resolve(path);
    let file = std::fs::File::open(&f).map_err(|e| format!("{}: {e}", f.display()))?;
    let mut meta = Value::Null;
    let mut t = HashMap::new();
    for line in std::io::BufReader::new(file).lines() {
        let line = line.map_err(|e| e.to_string())?;
        if let Some(m) = line.strip_prefix("# ") {
            meta = serde_json::from_str(m).map_err(|e| format!("{path}: header: {e}"))?;
            continue;
        }
        if line.starts_with("turn") || line.starts_with('#') || line.is_empty() {
            continue;
        }
        let v: Vec<&str> = line.split('\t').collect();
        if v.len() < 7 {
            return Err(format!("{path}: bad row {line:?}"));
        }
        let n = |i: usize| v[i].parse::<i32>().map_err(|_| format!("{path}: bad row {line:?}"));
        let a = n(6)?;
        // the action set's own range is checked by the caller, which knows the set (25 levels for econ-research25)
        if a < 0 || a > u8::MAX as i32 {
            return Err(format!("{path}: action {a} out of range 0..{}", u8::MAX));
        }
        t.insert([n(0)?, n(1)?, n(2)?, n(3)?, n(4)?, n(5)?], a as u8);
    }
    Ok((meta, t))
}

/// A fitted-Q policy file (JSON): its whole content, its level set and the model.
pub fn read_fqi(path: &str) -> R<(Value, &'static ActionSet, Fqi)> {
    let f = resolve(path);
    let text = std::fs::read_to_string(&f).map_err(|e| format!("{}: {e}", f.display()))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    let actions = ActionSet::by_id(v["actions"].as_str()).map_err(|e| format!("{path}: {e}"))?;
    if !actions.is_level() {
        return Err(format!("{path}: fitted-Q policies are for level sets, not {}", actions.id));
    }
    if v["features"] != json!(FQI_FEATURES) {
        return Err(format!("{path}: features {} differ from this build's {:?}", v["features"], FQI_FEATURES));
    }
    let fqi = Fqi::from_json(&v["weights"], actions).map_err(|e| format!("{path}: {e}"))?;
    Ok((v, actions, fqi))
}

/// The state features of a fitted-Q policy (experiment 37): the six exact integers scaled to about 1, plus squares
/// and products, so a linear model per (turn, level) can bend.
pub const FQI_FEATURES: [&str; 11] = ["1", "cities", "income", "units", "levels", "techs", "income^2", "techs^2", "cities*income", "income*techs", "units*income"];

pub fn fqi_phi(s: &State) -> [f64; 11] {
    let (c, i, u, l, t) = (s[1] as f64 / 3.0, s[2] as f64 / 20.0, s[3] as f64 / 12.0, s[4] as f64 / 14.0, s[5] as f64 / 20.0);
    [1.0, c, i, u, l, t, i * i, t * t, c * i, i * t, u * i]
}

/// A fitted-Q policy over a level set (experiment 37, `rl-value fit-fqi`): one linear model Q_t(s, a) = w . phi(s)
/// per turn t and level a; None where the level had fewer than min-count samples at that turn.
#[derive(Clone, Debug, PartialEq)]
pub struct Fqi {
    pub w: Vec<Vec<Option<Vec<f64>>>>,
}

impl Fqi {
    pub fn q(&self, s: &State, a: usize) -> Option<f64> {
        let w = self.w.get(s[0].max(0) as usize)?.get(a)?.as_ref()?;
        Some(w.iter().zip(fqi_phi(s).iter()).map(|(x, y)| x * y).sum())
    }
    /// the level with the highest Q among those one step (per part) from `prev`; None if none has a model here
    pub fn best(&self, set: &ActionSet, s: &State, prev: usize) -> Option<(usize, f64)> {
        (0..set.len()).filter(|&a| set.step(prev, a) == a).filter_map(|a| self.q(s, a).map(|q| (a, q))).max_by(|x, y| x.1.total_cmp(&y.1))
    }
    /// From the "weights" of a policy file: per turn, per level, null or the weights
    pub fn from_json(v: &Value, set: &ActionSet) -> R<Fqi> {
        let turns = v.as_array().ok_or("fqi weights: not an array of turns")?;
        let mut w = Vec::new();
        for (t, row) in turns.iter().enumerate() {
            let row = row.as_array().ok_or(format!("fqi weights, turn {t}: not an array of levels"))?;
            if row.len() != set.len() {
                return Err(format!("fqi weights, turn {t}: {} levels, {} has {}", row.len(), set.id, set.len()));
            }
            w.push(
                row.iter()
                    .map(|x| match x {
                        Value::Null => Ok(None),
                        Value::Array(a) if a.len() == FQI_FEATURES.len() => a.iter().map(|y| y.as_f64().ok_or("fqi weight: not a number".to_string())).collect::<R<Vec<f64>>>().map(Some),
                        _ => Err(format!("fqi weights, turn {t}: a level is neither null nor {} numbers", FQI_FEATURES.len())),
                    })
                    .collect::<R<Vec<_>>>()?,
            );
        }
        Ok(Fqi { w })
    }
}

/// The table key of a level policy (experiment 29): turn, the level before this turn, and the income bucket
/// (income / `bucket`, 0 when `bucket` is 0, i.e. no income in the state); the other three columns are 0.
pub fn level_key(s: &State, prev: usize, bucket: i32) -> State {
    [s[0], prev as i32, if bucket > 0 { s[2] / bucket } else { 0 }, 0, 0, 0]
}

/// `"levelKey": {"incomeBucket": B}` in a policy header: the table is a level policy keyed by `level_key`
pub fn level_bucket(meta: &Value) -> R<Option<i32>> {
    match &meta["levelKey"] {
        Value::Null => Ok(None),
        k => k["incomeBucket"].as_i64().map(|b| Some(b as i32)).ok_or("levelKey: expected {\"incomeBucket\": B}".into()),
    }
}

/// A value-iteration policy ready to play: the table, the base bot and its weights under each action.
#[derive(Clone)]
pub struct StrategicPolicy {
    pub path: String,
    pub model: String,
    pub boost: f64,
    pub table: HashMap<State, u8>,
    pub actions: &'static ActionSet,
    pub features: FeatureMask,
    /// the base bot's weights (what the set's default None plays)
    pub base: BotWeights,
    /// the base weights under each action of the set
    pub weights: Vec<BotWeights>,
    /// a level policy: the income bucket of its key (`level_key`); None for a policy keyed on the features
    pub level: Option<i32>,
    /// a fitted-Q level policy (a .json policy file, experiment 37): it picks the level, the table is empty
    pub fqi: Option<Fqi>,
}

impl std::fmt::Debug for StrategicPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "StrategicPolicy({}, base {}, boost {}, {}, features {:?}, {} states)", self.path, self.model, self.boost, self.actions.id, self.features.names(), self.table.len())
    }
}

impl StrategicPolicy {
    /// A strategic5 policy on all six features.
    pub fn new(path: &str, model: &str, boost: f64, table: HashMap<State, u8>) -> R<Self> {
        Self::with(path, model, boost, table, &STRATEGIC5, FeatureMask::ALL)
    }
    pub fn with(path: &str, model: &str, boost: f64, table: HashMap<State, u8>, actions: &'static ActionSet, features: FeatureMask) -> R<Self> {
        if !(boost > 0.0) {
            return Err(format!("{path}: boost must be positive, got {boost}"));
        }
        if let Some((_, a)) = table.iter().find(|(_, a)| **a as usize >= actions.len()) {
            return Err(format!("{path}: action {a} out of range for {} (0..{})", actions.id, actions.len() - 1));
        }
        let base = model_bot(model)?;
        let weights = actions.weights(&base, boost);
        Ok(StrategicPolicy { path: path.to_string(), model: model.to_string(), boost, table, actions, features, base, weights, level: None, fqi: None })
    }
    /// Load a policy file. Its header must name the base model ("model") and the boost ("boost"); "actions" (the
    /// action set's id) and "features" (the feature names it keys on) default to strategic5 and all six.
    pub fn load(path: &str) -> R<Self> {
        if path.ends_with(".json") {
            let (meta, actions, fqi) = read_fqi(path)?;
            let model = meta["model"].as_str().ok_or(format!("{path}: no base model"))?;
            return Ok(StrategicPolicy { fqi: Some(fqi), ..Self::with(path, model, 1.0, HashMap::new(), actions, FeatureMask::ALL)? });
        }
        let (meta, table) = read_table(path)?;
        let model = meta["model"].as_str().ok_or(format!("{path}: no base model in the header (a `# {{\"model\": .., \"boost\": ..}}` line; rl-value fit-vi writes it)"))?;
        let boost = meta["boost"].as_f64().ok_or(format!("{path}: no boost in the header"))?;
        let actions = ActionSet::by_id(meta["actions"].as_str()).map_err(|e| format!("{path}: {e}"))?;
        let features = FeatureMask::from_json(&meta["features"]).map_err(|e| format!("{path}: {e}"))?;
        let level = level_bucket(&meta).map_err(|e| format!("{path}: {e}"))?;
        if level.is_some() != actions.is_level() {
            return Err(format!("{path}: a levelKey goes with a level action set and only with one ({} is {})", actions.id, if actions.is_level() { "one" } else { "not" }));
        }
        Ok(StrategicPolicy { level, ..Self::with(path, model, boost, table, actions, features)? })
    }
    /// A fresh chooser for one game. A level policy keeps the level between turns (starting at the set's default);
    /// a state without an entry keeps the level. Any other policy looks up each state on its own (`action`).
    pub fn picker(&self) -> Box<dyn FnMut(&State) -> Option<usize> + '_> {
        if let Some(q) = &self.fqi {
            let mut prev = self.actions.default.expect("a level set has a default level");
            return Box::new(move |s: &State| {
                let want = q.best(self.actions, s, prev).map_or(prev, |b| b.0);
                prev = self.actions.step(prev, want);
                Some(prev)
            });
        }
        match self.level {
            None => Box::new(move |s: &State| self.action(s)),
            Some(b) => {
                let mut prev = self.actions.default.expect("a level set has a default level");
                Box::new(move |s: &State| {
                    let want = self.table.get(&level_key(s, prev, b)).map_or(prev, |a| *a as usize);
                    prev = self.actions.step(prev, want);
                    Some(prev)
                })
            }
        }
    }
    /// The action in state `s` (looked up on the policy's features), or the set's default.
    pub fn action(&self, s: &State) -> Option<usize> {
        self.table.get(&self.features.project(s)).map(|a| *a as usize).or(self.actions.default)
    }
}

/// One game, played move by move as polyapi `playGames` plays it (same stop rule: game over, `max_moves` moves or
/// past `max_turn`). The learner seat plays `learner[a]`, with the action `a` picked by `pick` at the start of each
/// of its turns, or `base` when `pick` gives None; seat i (other than the learner) plays `opps[i - 1]` (the learner
/// is seat 0). The action column of a row is -1 for a turn played by `base`.
pub struct Outcome {
    /// one row per learner turn: state, score, 0, action; then the terminal row: state, final score, 1, won (0/1)
    pub rows: Vec<[i32; 9]>,
    pub score: i32,
    pub winner: Option<i32>,
}

pub fn play_game(opts: &Value, learner: &[BotWeights], base: &BotWeights, pick: &mut dyn FnMut(&State) -> Option<usize>, opps: &[&FullWeights], max_turn: i32, max_moves: i64) -> R<Outcome> {
    const LEARNER: i32 = 0;
    let mut s = st::create_game(&NewGameOptions::from_json(opts)?)?;
    if opps.len() + 1 != s.players.len() {
        return Err(format!("{} opponent weights for {} players", opps.len(), s.players.len()));
    }
    let mut rows = Vec::with_capacity(32);
    let mut last = (-1, -1);
    let mut moves = 0;
    let mut act: Option<usize> = None;
    while !s.over && moves < max_moves && s.turn <= max_turn {
        if s.current == LEARNER && last != (s.turn, s.current) {
            let f = features(&s, LEARNER);
            act = pick(&f);
            if let Some(a) = act.filter(|a| *a >= learner.len()) {
                return Err(format!("action {a} out of range 0..{}", learner.len() - 1));
            }
            rows.push([f[0], f[1], f[2], f[3], f[4], f[5], st::score_of(&s, LEARNER), 0, act.map_or(-1, |a| a as i32)]);
        }
        last = (s.turn, s.current);
        let a = if s.current == LEARNER { act.map_or(base, |a| &learner[a]).step(&s) } else { full_bot_step(&s, opps[s.current as usize - 1]) };
        apply_action(&mut s, &a)?;
        moves += 1;
    }
    let f = features(&s, LEARNER);
    let score = st::score_of(&s, LEARNER);
    rows.push([f[0], f[1], f[2], f[3], f[4], f[5], score, 1, (s.winner == Some(LEARNER)) as i32]);
    Ok(Outcome { rows, score, winner: s.winner })
}

/// polyapi-style createGame options with the learner (seat 0) as the human seat or not.
pub fn game_opts(seed: i64, players: usize, difficulty: &str, tribes: &[String], human: bool, mode: &str, map_size: i64, map_type: &str) -> Value {
    json!({"mapSize": map_size, "players": players, "mode": mode, "seed": seed,
           "humans": if human { json!([0]) } else { json!([]) },
           "mapType": map_type, "difficulty": difficulty, "clans": tribes})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_file_round_trip() {
        let dir = std::env::temp_dir().join(format!("rl-value-policy-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("p.tsv");
        std::fs::write(&f, "# {\"model\": \"greedy-full-probe-perf\", \"boost\": 2}\nturn\tcities\tincome\tunits\tlevels\ttechs\taction\tv\n3\t1\t4\t2\t2\t3\t4\t100.0\n").unwrap();
        let p = StrategicPolicy::load(f.to_str().unwrap()).unwrap();
        assert_eq!((p.model.as_str(), p.boost, p.table.len()), ("greedy-full-probe-perf", 2.0, 1));
        assert_eq!(p.action(&[3, 1, 4, 2, 2, 3]), Some(4));
        assert_eq!(p.action(&[3, 1, 4, 2, 2, 4]), Some(0)); // unknown state: strategic5's default, the bot
        assert_eq!((p.actions.id, p.features), ("strategic5", FeatureMask::ALL), "missing fields: the old defaults");
        assert_eq!(p.weights.len(), NA);
        assert_eq!(p.weights[4].full().ty[0], 2.0 * p.weights[0].full().ty[0]);
        std::fs::write(&f, "turn\tcities\tincome\tunits\tlevels\ttechs\taction\n3\t1\t4\t2\t2\t3\t4\n").unwrap();
        assert!(StrategicPolicy::load(f.to_str().unwrap()).unwrap_err().contains("no base model"));
        std::fs::write(&f, "# {\"model\": \"greedy-full-probe-perf\", \"boost\": 2}\n3\t1\t4\t2\t2\t3\t9\n").unwrap();
        assert!(StrategicPolicy::load(f.to_str().unwrap()).unwrap_err().contains("out of range"));
        // spend3 on four features: the table keys have 0 in the dropped columns; unknown states play the base bot
        std::fs::write(
            &f,
            "# {\"model\": \"greedy-full-probe-perf\", \"boost\": 2, \"actions\": \"spend3\", \"features\": [\"cities\", \"income\", \"units\", \"techs\"]}\n0\t1\t4\t2\t0\t3\t2\n",
        )
        .unwrap();
        let p = StrategicPolicy::load(f.to_str().unwrap()).unwrap();
        assert_eq!((p.actions.id, p.features.names()), ("spend3", vec!["cities", "income", "units", "techs"]));
        assert_eq!(p.action(&[17, 1, 4, 2, 9, 3]), Some(2), "turn and levels are ignored");
        assert_eq!(p.action(&[17, 1, 4, 2, 9, 4]), None, "unknown: the base bot");
        assert_eq!(p.weights.len(), 3);
        assert_eq!(p.weights[2].full().ty[0], 2.0 * p.base.full().ty[0]);
        assert_eq!(p.weights[1].full().ty[12], 2.0 * p.base.full().ty[12]);
        assert_eq!(p.weights[0].full().ty[13], 2.0 * p.base.full().ty[13]);
        std::fs::write(&f, "# {\"model\": \"greedy-full-probe-perf\", \"boost\": 2, \"actions\": \"spend3\"}\n0\t1\t4\t2\t0\t3\t3\n").unwrap();
        assert!(StrategicPolicy::load(f.to_str().unwrap()).unwrap_err().contains("out of range for spend3"));
        assert!(FeatureMask::from_names(&["cities", "gold"]).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn spend4_is_the_bot_plus_spend3() {
        let base = model_weights("greedy-full-probe-perf-r15").unwrap();
        let (w4, w3) = (SPEND4.weights(&base, 2.0), SPEND3.weights(&base, 2.0));
        assert_eq!(w4[0], base, "action 0 is the base bot unchanged");
        assert_eq!(&w4[1..], &w3[..], "actions 1-3 are spend3's");
        assert_eq!((SPEND4.default, ActionSet::by_id(Some("spend4")).unwrap().len()), (Some(0), 4));
    }

    #[test]
    fn econ5_levels_and_level_policy_files() {
        let base = model_weights("greedy-full-probe-perf-r15").unwrap();
        let w = ECON5.weights(&base, 2.0);
        assert_eq!(w[3], base, "x1 is the base bot unchanged");
        assert_eq!(w[1].ty[13], base.ty[13] * 0.5);
        assert_eq!((ECON5.step(3, 0), ECON5.step(0, 4), ECON5.step(4, 4), ECON5.step(2, 1)), (2, 1, 4, 1));
        let dir = std::env::temp_dir().join(format!("rl-level-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("p.tsv");
        std::fs::write(&f, "# {\"model\": \"greedy-full-probe-perf-r15\", \"boost\": 1, \"actions\": \"econ5\", \"levelKey\": {\"incomeBucket\": 3}}\n0\t3\t1\t0\t0\t0\t2\n1\t2\t1\t0\t0\t0\t1\n").unwrap();
        let p = StrategicPolicy::load(f.to_str().unwrap()).unwrap();
        assert_eq!(p.level, Some(3));
        let mut pick = p.picker();
        // income 4 -> bucket 1: x1 -> x0.75 -> x0.5; income 9 -> bucket 3: no entry, keep x0.5
        assert_eq!([pick(&[0, 1, 4, 1, 1, 1]), pick(&[1, 1, 5, 1, 1, 1]), pick(&[2, 1, 9, 1, 1, 1])], [Some(2), Some(1), Some(1)]);
        // a levelKey only with a level set
        std::fs::write(&f, "# {\"model\": \"greedy-full-probe-perf-r15\", \"boost\": 2, \"actions\": \"spend4\", \"levelKey\": {\"incomeBucket\": 0}}\n").unwrap();
        assert!(StrategicPolicy::load(f.to_str().unwrap()).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn army5_and_research5_levels() {
        let base = model_weights("greedy-full-probe-perf-r15").unwrap();
        for set in [&ARMY5, &RESEARCH5] {
            let w = set.weights(&base, 2.0);
            assert_eq!(w[2], base, "{}: x1 is the base bot unchanged", set.id);
            assert!(set.is_level() && set.default == Some(2) && ActionSet::by_id(Some(set.id)).unwrap() == set);
        }
        let a = ARMY5.weights(&base, 2.0);
        assert_eq!((a[4].ty[12], a[4].ty[2], a[4].ty[13]), (base.ty[12] * 2.0, base.ty[2] * 2.0, base.ty[13]));
        let r = RESEARCH5.weights(&base, 2.0);
        assert_eq!((r[0].ty[0], r[0].ty[12]), (base.ty[0] * 0.5, base.ty[12]));
    }

    #[test]
    fn simple_greedy_bot_levels_scale_its_build_weights() {
        // experiment 41: the simple bot (kind "greedy") as the learner's bot
        let base = model_bot("greedy-hill-v4").unwrap();
        let BotWeights::Greedy(g) = &base else { panic!("greedy-hill-v4 is a simple greedy model") };
        let w = ECON5_SYM.weights(&base, 1.0);
        assert_eq!(w[2], base, "x1 is the base bot bit for bit");
        let BotWeights::Greedy(h) = &w[4] else { unreachable!() };
        assert_eq!((h.grow_base, h.grow_per_pop, h.other_build), (g.grow_base * 2.0, g.grow_per_pop * 2.0, g.other_build * 2.0));
        assert_eq!((h.research, h.train, h.rich_at), (g.research, g.train, g.rich_at), "only the build weights move");
        let BotWeights::Greedy(r) = &RESEARCH5.weights(&base, 1.0)[0] else { unreachable!() };
        assert_eq!((r.research, r.grow_base), (g.research * 0.5, g.grow_base));
        // greedy-v1 stores {}: the default weights, as polyapi plays it
        assert_eq!(model_bot("greedy-v1").unwrap(), BotWeights::Greedy(GreedyWeights::default_weights()));
        assert!(model_bot("random-v1").is_err());
    }

    #[test]
    fn econ7_fine_scales_the_build_weight_and_keeps_x1_exact() {
        let base = polycore::bot_full::default_full_weights();
        let ws = ECON7_FINE.weights(&base, 1.0);
        assert_eq!(ws.len(), 7);
        assert_eq!(ws[3], base, "x1 is the base bot bit for bit");
        for (i, w) in ws.iter().enumerate() {
            assert_eq!(w.ty[13].to_bits(), (base.ty[13] * FINE7_SCALE[i]).to_bits());
            assert_eq!(w.ty[0].to_bits(), base.ty[0].to_bits(), "research untouched");
        }
        assert_eq!(ECON7_FINE.step(6, 0), 5);
        assert_eq!(ECON7_FINE.step(0, 6), 1);
        assert_eq!(ECON7_FINE.step(6, ECON7_FINE.walk(6, 2)), 6, "the walk stays inside the set");
    }

    #[test]
    fn econ_research25_is_both_levels_at_once() {
        let base = model_weights("greedy-full-probe-perf-r15").unwrap();
        let set = &ECON_RESEARCH25;
        assert!(set.is_level() && set.len() == 25 && ActionSet::by_id(Some(set.id)).unwrap() == set);
        let w = set.weights(&base, 2.0);
        assert_eq!(w[set.default.unwrap()], base, "(x1, x1) is the base bot unchanged");
        let (we, wr) = (ECON5.weights(&base, 2.0), RESEARCH5.weights(&base, 2.0));
        for e in 0..5 {
            for r in 0..5 {
                let mut x = we[e].clone();
                x.ty[0] = wr[r].ty[0];
                assert_eq!(w[e * 5 + r], x, "level {}", set.names[e * 5 + r]);
                assert_eq!(set.factors(e * 5 + r), vec![ECON5.scale.unwrap()[e], RESEARCH5.scale.unwrap()[r]]);
            }
        }
        assert_eq!(set.names[1 * 5 + 3], "e0.5 r1.33");
        // each part moves one step at most: (x1, x1) wanting (x0.25, x2) gets (x0.75, x1.33)
        assert_eq!(set.step(17, 4), 2 * 5 + 3);
        assert_eq!((set.step(0, 24), set.step(24, 0), set.step(12, 12)), (6, 18, 12));
        // the walk stays on the grid and moves each part by one step at most
        for prev in 0..25 {
            for h in 0..9u64 {
                let n = set.step(prev, set.walk(prev, h));
                assert!(n < 25 && (n / 5).abs_diff(prev / 5) <= 1 && (n % 5).abs_diff(prev % 5) <= 1);
            }
        }
        // the symmetric pair (experiment 36): the same encoding around (x1, x1) = 12
        let sym = &ECON_RESEARCH_SYM25;
        assert!(sym.is_level() && sym.len() == 25 && ActionSet::by_id(Some(sym.id)).unwrap() == sym);
        assert_eq!(sym.weights(&base, 2.0)[12], base, "(x1, x1) is the base bot unchanged");
        for l in 0..25 {
            assert_eq!(sym.factors(l), vec![SYM5_SCALE[l / 5], SYM5_SCALE[l % 5]], "{}", sym.names[l]);
            assert_eq!(sym.names[l], format!("e{} r{}", SYM5_NAMES[l / 5].trim_start_matches('x'), SYM5_NAMES[l % 5].trim_start_matches('x')));
        }
        let w = ECON5_SYM.weights(&base, 2.0);
        assert_eq!((w[4].ty[13], w[0].ty[13], w[4].ty[0]), (base.ty[13] * 2.0, base.ty[13] * 0.5, base.ty[0]));
        // a single set's walk is unchanged (experiments 29-31's data)
        assert_eq!((ECON5.walk(3, 0), ECON5.walk(3, 1), ECON5.walk(3, 2), ECON5.walk(0, 0)), (2, 3, 4, 0));
    }
}
