//! Moteur dense CPU : tore L x H, 1 bit par cellule, AVX2, blocage temporel, multi-thread.
//!
//! Chaque tuile (avec son halo) est copiée dans un tampon tenant en L2, avancée de T générations,
//! puis son centre est écrit dans la grille d'arrivée. Dans le tampon, une ligne est coupée en
//! 4 bandes, une par voie AVX2 : le décalage horizontal devient un simple décalage 64 bits.
//!
//! Longues durées : la grille d'arrivée contient encore l'état d'il y a deux passes. Si une tuile
//! et ses voisines ont le même état S(p) = S(p-2), alors S(p+1) = S(p-1), déjà en place : la tuile
//! est sautée, sans copie. Toute période divisant 2T (48, ou jusqu'à 120 sur un tore bas) est donc gratuite.
use crate::simd::{add3, life};
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::{Barrier, Mutex, RwLock};

// Un tampon a N vecteurs, soit 4 N mots de 64 bits, par ligne, dont un mot de halo de chaque côté :
// T <= 64. N est petit quand presque tout est stable : moins de travail par objet mobile.
const N_BUSY: usize = 16;
const N_CALM: usize = 4;
const fn words(n: usize) -> usize {
    4 * n - 2
}
const T_WAVE: usize = 24; // générations par passe, tuiles avec halo vertical

/// Générations par passe quand une tuile couvre toute la hauteur h du tore (au plus 64, le halo).
/// 2T doit contenir les périodes courantes et, si possible, 2h : le tour du tore par un vaisseau
/// vertical de vitesse c/2, que rien d'autre n'arrête jamais.
fn cyclic_pass(h: usize) -> usize {
    [60, 48, 36].into_iter().find(|t| t % h == 0).unwrap_or(60)
}
const BH: usize = 384; // lignes utiles par tuile, grille agitée
const BH_CALM: usize = 96; // idem quand presque tout est stable : moins de travail par objet mobile
const FUSE: usize = 8; // générations enchaînées ligne à ligne, tient en L1
const CYCLIC_MAX: usize = 384; // hauteur au-dessous de laquelle la tuile couvre tout le tore

type Row<const N: usize> = [__m256i; N];
type Sums<const N: usize> = [(__m256i, __m256i); N];

pub struct Grid {
    pub w: usize,
    pub h: usize,
    pub wpr: usize,
    pub cells: Vec<u64>,
}

impl Grid {
    pub fn new(w: usize, h: usize) -> Grid {
        assert!(w > 0 && w % 64 == 0, "largeur : multiple de 64 requis");
        assert!(h > 0);
        let wpr = w / 64;
        Grid { w, h, wpr, cells: vec![0; wpr * h] }
    }
    pub fn set(&mut self, x: i64, y: i64) {
        let x = x.rem_euclid(self.w as i64) as usize;
        let y = y.rem_euclid(self.h as i64) as usize;
        self.cells[y * self.wpr + x / 64] |= 1 << (x % 64);
    }
    pub fn get(&self, x: i64, y: i64) -> bool {
        let x = x.rem_euclid(self.w as i64) as usize;
        let y = y.rem_euclid(self.h as i64) as usize;
        self.cells[y * self.wpr + x / 64] >> (x % 64) & 1 == 1
    }
    /// Remplissage aléatoire, densité 3/8 environ.
    pub fn randomize(&mut self, seed: u64, threads: usize) {
        let n = self.cells.len().div_ceil(threads);
        std::thread::scope(|s| {
            for (i, c) in self.cells.chunks_mut(n).enumerate() {
                s.spawn(move || {
                    let mut r = crate::Rng(seed ^ (i as u64 + 1).wrapping_mul(0xA24BAED4963EE407));
                    for v in c {
                        let (a, b, d) = (r.next(), r.next(), r.next());
                        *v = a & (b | d);
                    }
                });
            }
        });
    }
    pub fn population(&self) -> u64 {
        let count = |c: &[u64]| c.iter().map(|c| c.count_ones() as u64).sum::<u64>();
        if self.cells.len() < 1 << 20 {
            return count(&self.cells);
        }
        std::thread::scope(|s| {
            let parts: Vec<_> = self.cells.chunks(self.cells.len().div_ceil(16)).map(|c| s.spawn(move || count(c))).collect();
            parts.into_iter().map(|p| p.join().unwrap()).sum()
        })
    }

    pub fn step(&mut self, gens: u64, threads: usize) {
        let t = if self.h <= CYCLIC_MAX { cyclic_pass(self.h) } else { T_WAVE };
        self.step_with::<N_BUSY>(gens, threads, t, None);
    }

    /// Hauteur des tuiles.
    fn tile_height(&self, calm: bool) -> usize {
        match (self.h <= CYCLIC_MAX, calm) {
            (true, _) => self.h,
            (_, true) => BH_CALM,
            _ => BH,
        }
    }

    /// GPU tant que la grille est agitée, puis CPU sur les seules zones encore actives.
    /// `gpu` : carte déjà ouverte pour cette taille de grille.
    pub fn step_auto(&mut self, gens: u64, threads: usize, mut gpu: crate::gpu::Gpu) -> Result<String, String> {
        gpu.write(self)?;
        // Passe CPU = multiple de la période (2 passes) que le GPU sait déjà reconnaître.
        let pair = 2 * gpu.pass();
        let t = if pair == 60 && self.h <= CYCLIC_MAX { 60 } else if self.h <= CYCLIC_MAX { 48 } else { 24 };
        let (done, active) = gpu.settle(gens, t as u64)?;
        gpu.read(self)?;
        let Some(flags) = active else {
            return Ok(format!("GPU {done} générations"));
        };
        let (gx, gy) = gpu.tile_size(); // en mots de 64 bits, en lignes
        drop(gpu);
        let (u, bh) = (words(N_CALM), self.tile_height(true));
        let nx = self.wpr.div_ceil(u);
        let gnx = self.wpr.div_ceil(gx);
        // Pour chaque tuile CPU, bits de Tile::run : quels bords une tuile GPU active recouvre.
        let mut dirty = vec![0u8; nx * self.h.div_ceil(bh)];
        for (i, _) in flags.iter().enumerate().filter(|f| *f.1 != 0) {
            let (x, y) = (i % gnx * gx, i / gnx * gy);
            let (xe, ye) = ((x + gx).min(self.wpr), (y + gy).min(self.h));
            for ty in y / bh..ye.div_ceil(bh) {
                let (y0, y1) = (ty * bh, (ty * bh + bh).min(self.h));
                for tx in x / u..xe.div_ceil(u) {
                    let (x0, x1) = (tx * u, (tx * u + u).min(self.wpr));
                    let short = y1 - y0 < bh;
                    dirty[ty * nx + tx] |= 1
                        | (x <= x0) as u8 * 2
                        | (xe >= x1) as u8 * 4
                        | (short || y < y0 + T_WAVE) as u8 * 8
                        | (short || ye + T_WAVE > y1) as u8 * 16;
                }
            }
        }
        let start = (0..dirty.len() as u32).map(|i| (i, dirty[i as usize])).filter(|d| d.1 != 0).collect();
        self.step_with::<N_CALM>(gens - done, threads, t, Some(start));
        Ok(format!("GPU {done} générations, puis CPU {}", gens - done))
    }

    /// `active` : tuiles (et bords) ayant changé sur une période divisant t ; toutes si absent.
    fn step_with<const N: usize>(&mut self, gens: u64, threads: usize, t: usize, active: Option<Vec<(u32, u8)>>) {
        if gens == 0 {
            return;
        }
        // Avec `active`, l'état des autres zones dans t générations est l'état présent : elles ne
        // sont copiées dans l'autre grille que si le calcul s'en approche (Plan::ready).
        let mut other: Vec<u64> = vec![0; self.cells.len()];
        let (w, h, bh) = (self.wpr, self.h, self.tile_height(active.is_some()));
        let cyclic = h <= CYCLIC_MAX;
        let u = words(N);
        let tiles_x = w.div_ceil(u);
        let tiles = tiles_x * h.div_ceil(bh);
        let (full, rest) = (gens / t as u64, (gens % t as u64) as usize);
        let ptrs = [Ptr(self.cells.as_mut_ptr()), Ptr(other.as_mut_ptr())];
        let next = AtomicUsize::new(0);
        let barrier = Barrier::new(threads);
        let changed = Mutex::new(Vec::new());
        let cold = active.is_none();
        assert!(cold || rest == 0 && full & 1 == 0);
        let mut plan = Plan {
            p: 0,
            full,
            todo: Vec::new(),
            mark: vec![0; tiles],
            geo: Geo { w, h, bh, u, tiles_x, cyclic },
            state: ptrs[0].0,
            other: ptrs[1].0,
            ready: vec![cold; tiles],
            late: None,
            owner: vec![0; tiles],
            comps: Vec::new(),
            touched: Vec::new(),
            slot: vec![0; tiles],
            snap: Vec::new(),
            start: 0,
            len: 0,
            round: 0,
            retry: 2,
        };
        match active {
            None => plan.todo.extend(0..tiles as u32),
            Some(a) => {
                // Copies de départ réparties entre threads : surtout des pages mémoire neuves.
                plan.late = Some(Vec::new());
                plan.spread(&a, &mut |_, _| 0);
                let list = plan.late.take().unwrap();
                let plan = &plan;
                std::thread::scope(|s| {
                    for c in list.chunks(list.len().div_ceil(threads).max(1)) {
                        s.spawn(move || c.iter().for_each(|&k| plan.copy(k)));
                    }
                });
            }
        }
        // Lu par tous, modifié par le seul meneur entre deux barrières.
        let plan = RwLock::new(plan);
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    let mut buf = Tile::<N>::new(if cyclic { h } else { bh + 2 * T_WAVE }, bh);
                    let ptrs = &ptrs;
                    let mut run = |i: u32, p: u64, t: usize| {
                        let i = i as usize;
                        let (src, dst) = (ptrs[(p & 1) as usize].0, ptrs[(p & 1) as usize ^ 1].0);
                        // SAFETY: chaque tuile écrit une zone disjointe de dst ; src n'est que lu.
                        let c = unsafe { buf.run(src, dst, w, h, i % tiles_x * u, i / tiles_x * bh, t, cyclic) };
                        // Avant la première passe à froid, dst ne contient rien de valable.
                        if cold && p == 0 { 31 } else { c }
                    };
                    let mut mine = Vec::new();
                    loop {
                        {
                            let plan = plan.read().unwrap();
                            if plan.p >= full {
                                break;
                            }
                            let n = plan.todo.len();
                            let batch = (n / (threads * 32)).max(1);
                            loop {
                                let i = next.fetch_add(batch, Relaxed);
                                if i >= n {
                                    break;
                                }
                                mine.extend(plan.todo[i..(i + batch).min(n)].iter().map(|&j| (j, run(j, plan.p, t))).filter(|c| c.1 != 0));
                            }
                        }
                        changed.lock().unwrap().append(&mut mine);
                        if barrier.wait().is_leader() {
                            next.store(0, Relaxed);
                            let mut plan = plan.write().unwrap();
                            let mut c = std::mem::take(&mut *changed.lock().unwrap());
                            plan.advance(&c, &mut |i, p| run(i, p, t));
                            // Presque plus rien à faire : inutile de réveiller les autres.
                            while plan.p < full && plan.todo.len() <= 8 {
                                c.clear();
                                c.extend(plan.todo.iter().map(|&j| (j, run(j, plan.p, t))).filter(|c| c.1 != 0));
                                plan.advance(&c, &mut |i, p| run(i, p, t));
                            }
                        }
                        barrier.wait();
                    }
                    // Les îlots retirés rattrapent la date finale, chacun sur un thread.
                    barrier.wait();
                    let plan = plan.read().unwrap();
                    loop {
                        let i = next.fetch_add(1, Relaxed);
                        let Some(c) = plan.comps.get(i) else { break };
                        c.replay(full, &mut |i, p| run(i, p, t));
                    }
                    if barrier.wait().is_leader() {
                        next.store(0, Relaxed);
                    }
                    barrier.wait();
                    if rest > 0 {
                        loop {
                            let i = next.fetch_add(1, Relaxed);
                            if i >= tiles {
                                break;
                            }
                            run(i as u32, full, rest);
                        }
                    }
                });
            }
        });
        if (full + (rest > 0) as u64) & 1 == 1 {
            self.cells = other;
        }
    }
}

#[derive(Clone, Copy)]
struct Geo {
    w: usize,
    h: usize,
    bh: usize,
    u: usize, // mots utiles par tuile
    tiles_x: usize,
    cyclic: bool,
}

impl Geo {
    /// La tuile et toutes celles que touche son halo (relation symétrique).
    #[inline]
    fn around(&self, i: u32, mut f: impl FnMut(u32)) {
        let (n, h, bh) = (self.tiles_x, self.h, self.bh);
        let (tx, ty) = (i as usize % n, i as usize / n);
        // Lignes extrêmes du halo : la dernière rangée de tuiles peut être plus basse que T.
        let (y, e) = (ty * bh, (ty * bh + bh).min(h));
        let far = h * T_WAVE;
        let ys = [y, y + far - 1, y + far - T_WAVE, e, e + T_WAVE - 1];
        for y in &ys[..if self.cyclic { 1 } else { 5 }] {
            for x in [tx, (tx + 1) % n, (tx + n - 1) % n] {
                f((y % h / bh * n + x) as u32);
            }
        }
    }
    /// La tuile et les voisines dont le bord commun a changé (bits de Tile::run).
    #[inline]
    fn reach(&self, i: u32, bits: u8, mut f: impl FnMut(u32)) {
        let (n, h, bh) = (self.tiles_x, self.h, self.bh);
        let (tx, ty) = (i as usize % n, i as usize / n);
        let far = h * T_WAVE;
        let (y, e) = (ty * bh, (ty * bh + bh).min(h));
        let mut row = |y: usize| {
            let r = y % h / bh * n;
            f((r + tx) as u32);
            if bits & 2 != 0 {
                f((r + (tx + n - 1) % n) as u32);
            }
            if bits & 4 != 0 {
                f((r + (tx + 1) % n) as u32);
            }
        };
        row(y);
        if !self.cyclic && bits & 8 != 0 {
            row(y + far - 1);
            row(y + far - T_WAVE);
        }
        if !self.cyclic && bits & 16 != 0 {
            row(e);
            row(e + T_WAVE - 1);
        }
    }
    /// Lignes de mots de la tuile : (début, longueur).
    fn rows(&self, i: u32) -> impl Iterator<Item = (usize, usize)> + '_ {
        let (x, y) = (i as usize % self.tiles_x * self.u, i as usize / self.tiles_x * self.bh);
        (y..(y + self.bh).min(self.h)).map(move |y| (y * self.w + x, self.u.min(self.w - x)))
    }
}

/// Îlot périodique retiré du calcul : à la passe `at`, il avait l'état de la passe `at - len`.
struct Comp {
    tiles: Vec<u32>,
    at: u64,
    len: u64,
}

impl Comp {
    /// Amène l'îlot à la passe p. `len` est pair, donc chaque état retombe dans la bonne grille.
    fn replay(&self, p: u64, run: &mut dyn FnMut(u32, u64) -> u8) {
        for q in 0..(p - self.at) % self.len {
            for &t in &self.tiles {
                run(t, self.at + q);
            }
        }
    }
}

/// Passe en cours, tuiles à y recalculer, recherche des îlots périodiques.
///
/// Une époque part d'une passe paire `start` et dure `len` passes (pair). Chaque tuile recalculée
/// y est photographiée dans son état de `start` avant sa première modification. À la fin, un groupe
/// connexe de tuiles touchées revenu à sa photo, entouré de tuiles intactes, est périodique : il est
/// retiré. Dès qu'une tuile voisine doit être recalculée, il est ramené à la date courante et réveillé.
struct Plan {
    p: u64,
    full: u64,
    todo: Vec<u32>,
    mark: Vec<u64>,
    geo: Geo,
    state: *mut u64, // grille des passes paires
    other: *mut u64, // grille des passes impaires
    ready: Vec<bool>, // tuile valable dans `other`
    late: Option<Vec<u32>>, // copies différées
    owner: Vec<u32>,   // îlot retiré possédant la tuile, + 1
    comps: Vec<Comp>,
    touched: Vec<(u32, bool)>, // tuile, photo inutilisable
    slot: Vec<u32>,            // rang dans touched, + 1
    snap: Vec<u64>,
    start: u64,
    len: u64, // 0 : pas d'époque en cours
    round: usize,
    retry: u64,
}
unsafe impl Send for Plan {}
unsafe impl Sync for Plan {}

/// Îlots retirés et réveillés depuis le lancement, pour la vérification.
pub static RETIRED: AtomicUsize = AtomicUsize::new(0);
pub static WOKEN: AtomicUsize = AtomicUsize::new(0);

const SNAP_MAX: usize = 1 << 26; // 512 Mio de photos

impl Plan {
    fn advance(&mut self, changed: &[(u32, u8)], run: &mut dyn FnMut(u32, u64) -> u8) {
        self.p += 1;
        self.todo.clear();
        if self.p >= self.full {
            return;
        }
        if self.len > 0 && self.p == self.start + self.len {
            self.retire();
            self.begin(changed.len());
        } else if self.len == 0 && self.p >= self.retry && self.p & 1 == 0 {
            self.begin(changed.len());
        }
        self.spread(changed, run);
        if self.todo.is_empty() {
            // Aucun écart sur deux passes hors îlots : saut d'un nombre pair de passes.
            self.p += (self.full - self.p) & !1;
        }
    }

    /// Prépare la passe p : tuiles changées et leurs voisines.
    fn spread(&mut self, changed: &[(u32, u8)], run: &mut dyn FnMut(u32, u64) -> u8) {
        let geo = self.geo;
        for &(i, bits) in changed {
            if self.owner[i as usize] == 0 {
                geo.reach(i, bits, |j| self.add(j, run));
            }
        }
        self.todo.sort_unstable(); // accès mémoire dans l'ordre
    }

    fn add(&mut self, j: u32, run: &mut dyn FnMut(u32, u64) -> u8) {
        if self.mark[j as usize] == self.p + 1 {
            return;
        }
        self.mark[j as usize] = self.p + 1;
        self.todo.push(j);
        self.touch(j, false);
        self.prepare(j);
        if self.comps.is_empty() {
            return;
        }
        let geo = self.geo;
        geo.around(j, |k| {
            let o = self.owner[k as usize];
            if o != 0 {
                self.wake(o as usize - 1, run);
            }
        });
    }

    /// Copie dans la seconde grille la tuile et son halo, s'ils n'y sont pas encore.
    fn prepare(&mut self, j: u32) {
        let geo = self.geo;
        geo.around(j, |k| {
            if !std::mem::replace(&mut self.ready[k as usize], true) {
                match &mut self.late {
                    Some(l) => l.push(k),
                    None => self.copy(k),
                }
            }
        });
    }

    fn copy(&self, k: u32) {
        for (at, n) in self.geo.rows(k) {
            // SAFETY: tuile jamais calculée, copiée une seule fois, pendant la préparation.
            unsafe { std::ptr::copy_nonoverlapping(self.state.add(at), self.other.add(at), n) }
        }
    }

    fn wake(&mut self, id: usize, run: &mut dyn FnMut(u32, u64) -> u8) {
        WOKEN.fetch_add(1, Relaxed);
        let c = self.comps.swap_remove(id);
        for &t in &c.tiles {
            self.owner[t as usize] = 0;
        }
        if let Some(m) = self.comps.get(id) {
            for &t in &m.tiles {
                self.owner[t as usize] = id as u32 + 1;
            }
        }
        c.replay(self.p, run);
        for &t in &c.tiles {
            self.touch(t, true); // l'état de `start` n'est plus connu
            self.add(t, run);
        }
    }

    fn touch(&mut self, j: u32, spoiled: bool) {
        if self.len == 0 {
            return;
        }
        let s = self.slot[j as usize] as usize;
        if s > 0 {
            self.touched[s - 1].1 |= spoiled;
            return;
        }
        self.touched.push((j, spoiled));
        self.slot[j as usize] = self.touched.len() as u32;
        for (at, n) in self.geo.rows(j) {
            // SAFETY: aucun thread n'écrit pendant que le meneur prépare la passe.
            self.snap.extend_from_slice(unsafe { std::slice::from_raw_parts(self.state.add(at), n) });
        }
        if self.snap.len() > SNAP_MAX {
            self.end();
            self.retry = self.p + 64;
        }
    }

    fn begin(&mut self, active: usize) {
        if active * self.geo.u * self.geo.bh > SNAP_MAX / 16 {
            self.retry = self.p + 2;
            return;
        }
        // Durées à nombreux diviseurs, puis doublées.
        self.len = [8, 16, 48, 240, 1680, 5040].get(self.round).copied().unwrap_or_else(|| 5040 << (self.round - 5).min(20));
        self.round += 1;
        self.start = self.p;
    }

    fn end(&mut self) {
        for (t, _) in self.touched.drain(..) {
            self.slot[t as usize] = 0;
        }
        self.snap.clear();
        self.len = 0;
    }

    fn retire(&mut self) {
        // Une tuile est-elle revenue à sa photo ?
        let mut same = Vec::with_capacity(self.touched.len());
        let mut at = 0;
        for &(t, spoiled) in &self.touched {
            let mut ok = !spoiled;
            for (r, n) in self.geo.rows(t) {
                ok = ok && unsafe { std::slice::from_raw_parts(self.state.add(r), n) } == &self.snap[at..at + n];
                at += n;
            }
            same.push(ok);
        }
        let geo = self.geo;
        let mut seen = vec![false; same.len()];
        for i in 0..same.len() {
            if seen[i] {
                continue;
            }
            seen[i] = true;
            let (mut tiles, mut ok, mut k) = (vec![self.touched[i].0], true, 0);
            while k < tiles.len() {
                ok &= same[self.slot[tiles[k] as usize] as usize - 1];
                geo.around(tiles[k], |j| {
                    let s = self.slot[j as usize] as usize;
                    if s > 0 && !seen[s - 1] {
                        seen[s - 1] = true;
                        tiles.push(j);
                    }
                });
                k += 1;
            }
            if ok {
                RETIRED.fetch_add(1, Relaxed);
                for &t in &tiles {
                    self.owner[t as usize] = self.comps.len() as u32 + 1;
                }
                self.comps.push(Comp { tiles, at: self.p, len: self.len });
            }
        }
        self.end();
    }
}

struct Ptr(*mut u64);
unsafe impl Sync for Ptr {}
unsafe impl Send for Ptr {}

struct Tile<const N: usize> {
    rows: Vec<Row<N>>,
    sums: Vec<[Sums<N>; 2]>,
    bh: usize,
}

impl<const N: usize> Tile<N> {
    fn new(r: usize, bh: usize) -> Self {
        let z = unsafe { std::mem::zeroed::<__m256i>() };
        Tile { rows: vec![[z; N]; r], sums: vec![[[(z, z); N]; 2]; FUSE], bh }
    }

    /// Rend ce qui a changé par rapport à deux passes plus tôt : 1 quelque chose, 2/4 le mot de
    /// gauche/droite, 8/16 les T_WAVE lignes du haut/bas.
    #[target_feature(enable = "avx2")]
    unsafe fn run(&mut self, src: *const u64, dst: *mut u64, w: usize, h: usize, x0: usize, y0: usize, t: usize, cyclic: bool) -> u8 {
        let halo = if cyclic { 0 } else { t };
        let useful = if cyclic { h } else { self.bh.min(h - y0) };
        let r = useful + 2 * halo;
        let fast = x0 >= 1 && x0 - 1 + 4 * N <= w;
        for y in 0..r {
            let gy = if cyclic { y } else { (y0 + y + h * T_WAVE - halo) % h };
            let s = src.add(gy * w);
            let d = self.rows.as_mut_ptr().add(y) as *mut u64;
            if fast {
                let s = s.add(x0 - 1);
                for i in (0..N).step_by(4) {
                    // Transposition 4x4 : bandes contigues -> voies.
                    let l = |k: usize| _mm256_loadu_si256(s.add(k * N + i) as *const __m256i);
                    let m = transpose([l(0), l(1), l(2), l(3)]);
                    for k in 0..4 {
                        _mm256_store_si256((d as *mut __m256i).add(i + k), m[k]);
                    }
                }
            } else {
                for i in 0..4 * N {
                    *d.add(i % N * 4 + i / N) = *s.add((x0 + i + w * 2 - 1) % w);
                }
            }
        }
        if cyclic {
            for _ in 0..t {
                self.gen_cyclic(h);
            }
        } else {
            let mut g = 0;
            while g < t {
                let k = FUSE.min(t - g);
                self.wave(r, g, k);
                g += k;
            }
        }
        let n = words(N).min(w - x0);
        let (mut first, mut last, mut top, mut bottom, mut all) = (0, 0, 0, 0, 0);
        for y in 0..useful {
            let s = self.rows.as_ptr().add(y + halo) as *const u64;
            let at = (y0 + y) * w + x0;
            let d = dst.add(at);
            let mut diff = 0;
            for i in 1..=n {
                let v = *s.add(i % N * 4 + i / N);
                let c = v ^ *d.add(i - 1);
                diff |= c;
                if i == 1 {
                    first |= c;
                }
                if i == n {
                    last |= c;
                }
                *d.add(i - 1) = v;
            }
            all |= diff;
            if y < T_WAVE {
                top |= diff;
            }
            if y + T_WAVE >= useful {
                bottom |= diff;
            }
        }
        if useful < self.bh {
            (top, bottom) = (all, all); // rangée incomplète
        }
        [all, first, last, top, bottom].iter().rev().fold(0, |b, &d| b << 1 | (d != 0) as u8)
    }

    /// k générations enchaînées en vague ; au rang g seules les lignes [g, r-1-g] sont exactes.
    #[target_feature(enable = "avx2")]
    unsafe fn wave(&mut self, r: usize, g: usize, k: usize) {
        let rows = self.rows.as_mut_ptr();
        for y in g..r - g {
            for t in 0..k {
                if y < g + 2 * t {
                    break;
                }
                let f = y - t;
                if f > r - 1 - g - t {
                    continue;
                }
                let fed = f - (g + t);
                let [s0, s1] = &mut self.sums[t];
                let (a, b) = if fed & 1 == 0 { (s0, s1) } else { (s1, s0) };
                if fed < 2 {
                    sums(&*rows.add(f), a);
                } else {
                    feed(&mut *rows.add(f - 1), &*rows.add(f), a, b);
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn gen_cyclic(&mut self, h: usize) {
        let mut first = self.sums[1][0];
        sums(&self.rows[0], &mut first);
        let [a, b] = &mut self.sums[0];
        let (mut a, mut b) = (a, b);
        sums(&self.rows[h - 1], a);
        *b = first;
        let rows = self.rows.as_mut_ptr();
        for y in 0..h - 1 {
            feed(&mut *rows.add(y), &*rows.add(y + 1), a, b);
            std::mem::swap(&mut a, &mut b);
        }
        let last = &mut self.rows[h - 1];
        for i in 0..N {
            last[i] = life(a[i], b[i], first[i], last[i]);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn transpose(m: [__m256i; 4]) -> [__m256i; 4] {
    let a = _mm256_unpacklo_epi64(m[0], m[1]);
    let b = _mm256_unpackhi_epi64(m[0], m[1]);
    let c = _mm256_unpacklo_epi64(m[2], m[3]);
    let d = _mm256_unpackhi_epi64(m[2], m[3]);
    [
        _mm256_permute2x128_si256::<0x20>(a, c),
        _mm256_permute2x128_si256::<0x20>(b, d),
        _mm256_permute2x128_si256::<0x31>(a, c),
        _mm256_permute2x128_si256::<0x31>(b, d),
    ]
}

#[inline]
#[target_feature(enable = "avx2")]
fn hsum(p: __m256i, c: __m256i, n: __m256i) -> (__m256i, __m256i) {
    add3(
        _mm256_or_si256(_mm256_slli_epi64::<1>(c), _mm256_srli_epi64::<63>(p)),
        c,
        _mm256_or_si256(_mm256_srli_epi64::<1>(c), _mm256_slli_epi64::<63>(n)),
    )
}

#[inline]
#[target_feature(enable = "avx2")]
fn sums<const N: usize>(row: &Row<N>, out: &mut Sums<N>) {
    let mut p = _mm256_permute4x64_epi64::<0b10_01_00_00>(row[N - 1]);
    let mut c = row[0];
    for i in 0..N {
        let n = if i + 1 < N { row[i + 1] } else { _mm256_permute4x64_epi64::<0b11_11_10_01>(row[0]) };
        out[i] = hsum(p, c, n);
        p = c;
        c = n;
    }
}

/// Avance `cur` sur place ; a = sommes de la ligne du dessus, b = de `cur`. a reçoit celles de `next`.
#[inline]
#[target_feature(enable = "avx2")]
fn feed<const N: usize>(cur: &mut Row<N>, next: &Row<N>, a: &mut Sums<N>, b: &Sums<N>) {
    let mut p = _mm256_permute4x64_epi64::<0b10_01_00_00>(next[N - 1]);
    let mut c = next[0];
    for i in 0..N {
        let n = if i + 1 < N { next[i + 1] } else { _mm256_permute4x64_epi64::<0b11_11_10_01>(next[0]) };
        let s = hsum(p, c, n);
        cur[i] = life(a[i], b[i], s, cur[i]);
        a[i] = s;
        p = c;
        c = n;
    }
}
