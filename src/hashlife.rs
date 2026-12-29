//! HashLife parallèle sur plan infini.
//!
//! - feuilles 16x16 internées ; cas de base 64x64 -> 32x32 (jusqu'à 16 générations) en AVX2 ;
//! - table à adressage ouvert sans verrou : [empreinte 32 bits | indice 32 bits] ;
//! - parallélisme par mémo partagé : tous les threads descendent depuis la racine et reportent
//!   les noeuds qu'un autre est en train de calculer ;
//! - mémoire pleine : la descente s'interrompt en notant ses noeuds vivants, la table grandit ou
//!   le ramasse-miettes passe, puis la descente reprend grâce aux résultats déjà mémorisés.
use crate::simd::{add3, life};
use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::arch::x86_64::*;
use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::time::Instant;

type Id = NonZeroU32;
const LEAF: u8 = 4; // 16x16
const BASE: u8 = 6; // 64x64
const MAX_LEVEL: u8 = 120;
const CHUNK: usize = 512;
const BUSY: u32 = 1;

#[repr(C, align(32))]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Leaf([u16; 16]);

#[repr(C, align(32))]
struct Node {
    kid: [u32; 4], // no, ne, so, se
    next: AtomicU64, // [pas (log2) << 32 | indice du résultat]
    level: u8,
}

struct Arena<T> {
    ptr: *mut T,
    max: usize,
}
unsafe impl<T> Sync for Arena<T> {}
unsafe impl<T> Send for Arena<T> {}
impl<T> Arena<T> {
    fn new(max: usize) -> Self {
        // SAFETY: tous les types utilisés sont valides à zéro ; pages engagées à la demande.
        unsafe {
            let l = Layout::array::<T>(max).unwrap();
            let ptr = alloc_zeroed(l) as *mut T;
            if ptr.is_null() {
                handle_alloc_error(l)
            }
            Arena { ptr, max }
        }
    }
    #[inline(always)]
    fn at(&self, i: usize) -> *mut T {
        debug_assert!(i < self.max);
        unsafe { self.ptr.add(i) }
    }
}
impl<T> Drop for Arena<T> {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr as *mut u8, Layout::array::<T>(self.max).unwrap()) }
    }
}

/// Ensemble interné : stockage + table de hachage.
struct Pool<T> {
    data: Arena<T>,
    table: Arena<AtomicU64>,
    mask: usize,
    cap: usize,
    cursor: AtomicUsize,
    used: Vec<u64>, // occupation au dernier ramasse-miettes
}

#[inline(always)]
fn mum(a: u64, b: u64) -> u64 {
    let r = a as u128 * b as u128;
    r as u64 ^ (r >> 64) as u64
}

trait Item: Copy {
    fn hash(&self) -> u64;
    /// # Safety
    /// `p` doit désigner un élément publié.
    unsafe fn same(&self, p: *const Self::Slot) -> bool;
    unsafe fn put(&self, p: *mut Self::Slot);
    unsafe fn load(p: *const Self::Slot) -> Self;
    type Slot;
}
impl Item for Leaf {
    type Slot = Leaf;
    #[inline(always)]
    fn hash(&self) -> u64 {
        let q: [u64; 4] = unsafe { std::mem::transmute(self.0) };
        let a = mum(q[0] ^ 0x9E3779B97F4A7C15, q[1] ^ 0xE7037ED1A0B428DB);
        let b = mum(q[2] ^ 0x8EBC6AF09C88C6E3, q[3] ^ 0x589965CC75374CC3);
        mum(a ^ 0x1D8E4E27C47D124F, b.rotate_left(23) ^ 0xA0761D6478BD642F)
    }
    #[inline(always)]
    unsafe fn same(&self, p: *const Leaf) -> bool {
        *self == *p
    }
    #[inline(always)]
    unsafe fn put(&self, p: *mut Leaf) {
        *p = *self
    }
    unsafe fn load(p: *const Leaf) -> Leaf {
        *p
    }
}
#[derive(Clone, Copy)]
struct Key([u32; 4], u8);
impl Item for Key {
    type Slot = Node;
    #[inline(always)]
    fn hash(&self) -> u64 {
        let k = &self.0;
        let a = k[0] as u64 | (k[1] as u64) << 32;
        let b = k[2] as u64 | (k[3] as u64) << 32;
        mum(mum(a ^ 0x9E3779B97F4A7C15, b ^ 0xE7037ED1A0B428DB) ^ self.1 as u64, 0x8EBC6AF09C88C6E3)
    }
    #[inline(always)]
    unsafe fn same(&self, p: *const Node) -> bool {
        (*p).kid == self.0 && (*p).level == self.1
    }
    #[inline(always)]
    unsafe fn put(&self, p: *mut Node) {
        p.write(Node { kid: self.0, next: AtomicU64::new(0), level: self.1 })
    }
    unsafe fn load(p: *const Node) -> Key {
        Key((*p).kid, (*p).level)
    }
}

impl<T> Pool<T> {
    fn new(max: usize) -> Self {
        let max = max.next_power_of_two().clamp(1 << 16, 1 << 31);
        let cap = max.min(1 << 18);
        Pool {
            data: Arena::new(max),
            table: Arena::new(cap * 2),
            mask: cap * 2 - 1,
            cap,
            cursor: AtomicUsize::new(0),
            used: Vec::new(),
        }
    }
    #[inline(always)]
    fn prefetch(&self, h: u64) {
        unsafe { _mm_prefetch::<_MM_HINT_T0>(self.table.at(h as usize & self.mask) as *const i8) }
    }
    #[inline(always)]
    fn intern<K: Item<Slot = T>>(&self, k: K, h: u64, free: &mut Free) -> Option<Id> {
        let tag = h >> 32 << 32;
        let mut i = h as usize & self.mask;
        unsafe {
            loop {
                let slot = &*self.table.at(i);
                let mut e = slot.load(Acquire);
                if e == 0 {
                    let id = free.peek(self)?;
                    k.put(self.data.at(id as usize));
                    match slot.compare_exchange(0, tag | id as u64, Release, Acquire) {
                        Ok(_) => {
                            free.pop();
                            return Id::new(id);
                        }
                        Err(x) => e = x,
                    }
                }
                if e >> 32 << 32 == tag && k.same(self.data.at(e as u32 as usize)) {
                    return Id::new(e as u32);
                }
                i = (i + 1) & self.mask;
            }
        }
    }
    /// Reconstruit la table avec `cap` éléments au plus, en ne gardant que ceux que `keep` accepte.
    fn rebuild<K: Item<Slot = T>>(&mut self, cap: usize, keep: impl Fn(u32) -> bool) {
        let old = std::mem::replace(&mut self.table, Arena::new(cap * 2));
        let n = self.mask + 1;
        self.mask = cap * 2 - 1;
        self.cap = cap;
        for i in 0..n {
            unsafe {
                let e = (*old.at(i)).load(Relaxed);
                if e != 0 && keep(e as u32) {
                    let mut j = K::load(self.data.at(e as u32 as usize)).hash() as usize & self.mask;
                    while (*self.table.at(j)).load(Relaxed) != 0 {
                        j = (j + 1) & self.mask;
                    }
                    (*self.table.at(j)).store(e, Relaxed);
                }
            }
        }
    }
}

/// Réserve d'indices libres propre à un thread.
#[derive(Default)]
struct Free {
    at: usize,
    end: usize,
}
impl Free {
    #[inline(always)]
    fn peek<T>(&mut self, p: &Pool<T>) -> Option<u32> {
        loop {
            while self.at < self.end {
                if p.used.get(self.at / 64).is_none_or(|w| w >> (self.at % 64) & 1 == 0) {
                    return Some(self.at as u32);
                }
                self.at += 1;
            }
            let s = p.cursor.fetch_add(CHUNK, Relaxed);
            if s >= p.cap {
                p.cursor.fetch_sub(CHUNK, Relaxed);
                return None;
            }
            self.at = s.max(2); // 0 = absent, 1 = BUSY
            self.end = s + CHUNK;
        }
    }
    #[inline(always)]
    fn pop(&mut self) {
        self.at += 1;
    }
}

#[derive(Default)]
struct Worker {
    nodes: Free,
    leaves: Free,
    /// (niveau, indice) encore utiles lors d'une interruption.
    live: Vec<(u8, u32)>,
    turn: usize,
}

struct Mem {
    nodes: Pool<Node>,
    leaves: Pool<Leaf>,
    stop: AtomicU32, // 1 = mémoire pleine, 2 = résultat trouvé
    k: u8,           // un pas = 2^k générations
    shared: bool,
}

impl Mem {
    #[inline(always)]
    fn node(&self, id: u32) -> &Node {
        unsafe { &*self.nodes.data.at(id as usize) }
    }
    #[inline(always)]
    fn leaf(&self, id: u32) -> &Leaf {
        unsafe { &*self.leaves.data.at(id as usize) }
    }
    #[inline(always)]
    fn make(&self, w: &mut Worker, level: u8, kid: [u32; 4]) -> Option<Id> {
        let k = Key(kid, level);
        self.nodes.intern(k, k.hash(), &mut w.nodes)
    }
    #[inline(always)]
    fn make_leaf(&self, w: &mut Worker, l: Leaf) -> Option<Id> {
        self.leaves.intern(l, l.hash(), &mut w.leaves)
    }
    /// Quatre noeuds consécutifs d'une grille de côté `s`, aux positions données.
    #[inline(always)]
    fn make_many<const M: usize>(&self, w: &mut Worker, level: u8, g: &[u32], s: usize, at: [usize; M]) -> Option<[u32; M]> {
        let keys = at.map(|p| Key([g[p], g[p + 1], g[p + s], g[p + s + 1]], level));
        let h = keys.map(|k| {
            let h = k.hash();
            self.nodes.prefetch(h);
            h
        });
        let mut out = [0; M];
        for i in 0..M {
            out[i] = self.nodes.intern(keys[i], h[i], &mut w.nodes)?.get();
        }
        Some(out)
    }
    /// Petits-enfants rangés en grille 4x4.
    #[inline(always)]
    fn grid4(&self, kid: &[u32; 4]) -> [u32; 16] {
        let mut g = [0; 16];
        for q in 0..4 {
            let k = &self.node(kid[q]).kid;
            let o = (q & 2) * 4 + (q & 1) * 2;
            g[o] = k[0];
            g[o + 1] = k[1];
            g[o + 4] = k[2];
            g[o + 5] = k[3];
        }
        g
    }

    /// Centre (moitié de côté) avancé de 2^min(n-2, k) générations.
    fn advance(&self, w: &mut Worker, id: u32) -> Option<Id> {
        let n = self.node(id);
        let step = (n.level - 2).min(self.k);
        let tag = (step as u64) << 32;
        let r = n.next.load(Acquire);
        if r >> 32 == step as u64 && r as u32 > BUSY {
            return Id::new(r as u32);
        }
        if self.stop.load(Relaxed) != 0 {
            return None;
        }
        let res = if n.level == BASE {
            self.base(w, n, 1 << step)?
        } else {
            if self.shared {
                n.next.store(tag | BUSY as u64, Relaxed);
            }
            match self.recurse(w, n, step) {
                Some(r) => r,
                None => {
                    w.live.push((n.level, id));
                    return None;
                }
            }
        };
        n.next.store(tag | res.get() as u64, Release);
        Some(res)
    }

    /// Avance plusieurs noeuds, ceux déjà en cours ailleurs passant en dernier.
    #[inline(always)]
    fn advance_all<const M: usize>(&self, w: &mut Worker, level: u8, ids: [u32; M]) -> Option<[u32; M]> {
        let mut out = [0; M];
        let ok = (|| {
            if self.shared && level > BASE {
                let turn = w.turn;
                for pass in 0..2 {
                    for j in 0..M {
                        let j = (j + turn) % M;
                        if out[j] == 0 {
                            let busy = self.node(ids[j]).next.load(Relaxed) as u32 == BUSY;
                            if pass == 1 || !busy {
                                out[j] = self.advance(w, ids[j])?.get();
                            }
                        }
                    }
                }
            } else {
                for i in 0..M {
                    if let Some(&id) = ids.get(i + 1) {
                        unsafe { _mm_prefetch::<_MM_HINT_T0>(self.nodes.data.at(id as usize) as *const i8) }
                    }
                    out[i] = self.advance(w, ids[i])?.get();
                }
            }
            Some(())
        })();
        if ok.is_none() {
            w.live.extend(ids.iter().map(|&i| (level, i)));
            return None;
        }
        Some(out)
    }

    fn recurse(&self, w: &mut Worker, n: &Node, step: u8) -> Option<Id> {
        let l = n.level;
        let g = self.grid4(&n.kid);
        const NINE: [usize; 9] = [0, 1, 2, 4, 5, 6, 8, 9, 10];
        const FOUR: [usize; 4] = [0, 1, 3, 4];
        // Pas plein : deux étages d'avance. Pas réduit : recentrage puis un seul étage.
        let mid = if step == l - 2 {
            let nine = self.make_many(w, l - 1, &g, 4, NINE)?;
            self.advance_all(w, l - 1, nine)?
        } else {
            let mut g8 = [0u32; 64];
            for y in 0..4 {
                for x in 0..4 {
                    let k = &self.node(g[y * 4 + x]).kid;
                    let o = y * 16 + x * 2;
                    g8[o] = k[0];
                    g8[o + 1] = k[1];
                    g8[o + 8] = k[2];
                    g8[o + 9] = k[3];
                }
            }
            self.make_many(w, l - 2, &g8, 8, [9, 11, 13, 25, 27, 29, 41, 43, 45])?
        };
        let four = match self.make_many(w, l - 1, &mid, 3, FOUR) {
            Some(f) => f,
            None => {
                w.live.extend(mid.iter().map(|&i| (l - 2, i)));
                return None;
            }
        };
        let r = self.advance_all(w, l - 1, four)?;
        let res = self.make(w, l - 1, r);
        if res.is_none() {
            w.live.extend(four.iter().map(|&i| (l - 1, i)));
        }
        res
    }

    #[inline(always)]
    fn base(&self, w: &mut Worker, n: &Node, gens: usize) -> Option<Id> {
        let g = self.grid4(&n.kid);
        let out = unsafe { base64(&g.map(|i| self.leaves.data.at(i as usize) as *const Leaf), gens) };
        let h = out.map(|l| {
            let h = l.hash();
            self.leaves.prefetch(h);
            h
        });
        let mut r = [0; 4];
        for i in 0..4 {
            r[i] = self.leaves.intern(out[i], h[i], &mut w.leaves)?.get();
        }
        self.make(w, BASE - 1, r)
    }
}

/// 64x64 -> 32x32 central après `gens` <= 16 générations.
#[target_feature(enable = "avx2")]
unsafe fn base64(leaves: &[*const Leaf; 16], gens: usize) -> [Leaf; 4] {
    let mut v = [_mm256_setzero_si256(); 16];
    for b in 0..4 {
        let l = |i: usize| _mm256_load_si256(leaves[b * 4 + i] as *const __m256i);
        let (a, c) = (l(0), l(1));
        let (d, e) = (l(2), l(3));
        let (p, q) = (_mm256_unpacklo_epi16(a, c), _mm256_unpackhi_epi16(a, c));
        let (r, s) = (_mm256_unpacklo_epi16(d, e), _mm256_unpackhi_epi16(d, e));
        let x0 = _mm256_unpacklo_epi32(p, r);
        let x1 = _mm256_unpackhi_epi32(p, r);
        let x2 = _mm256_unpacklo_epi32(q, s);
        let x3 = _mm256_unpackhi_epi32(q, s);
        v[b * 4] = _mm256_permute2x128_si256::<0x20>(x0, x1);
        v[b * 4 + 1] = _mm256_permute2x128_si256::<0x20>(x2, x3);
        v[b * 4 + 2] = _mm256_permute2x128_si256::<0x31>(x0, x1);
        v[b * 4 + 3] = _mm256_permute2x128_si256::<0x31>(x2, x3);
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    fn sums(c: __m256i) -> (__m256i, __m256i) {
        add3(_mm256_slli_epi64::<1>(c), c, _mm256_srli_epi64::<1>(c))
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    fn up(p: __m256i, c: __m256i) -> __m256i {
        _mm256_alignr_epi8::<8>(c, _mm256_permute2x128_si256::<0x21>(p, c))
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    fn down(c: __m256i, n: __m256i) -> __m256i {
        _mm256_alignr_epi8::<8>(_mm256_permute2x128_si256::<0x21>(c, n), c)
    }
    let zero = _mm256_setzero_si256();
    for g in 0..gens {
        // Lignes exactes après cette génération, utiles au centre 16..48.
        let need = 16 - (gens - 1 - g);
        let (lo, hi) = (need / 4, (63 - need) / 4);
        let mut p = if lo > 0 { sums(v[lo - 1]) } else { (zero, zero) };
        let mut c = sums(v[lo]);
        for i in lo..=hi {
            let n = if i < 15 { sums(v[i + 1]) } else { (zero, zero) };
            v[i] = life((up(p.0, c.0), up(p.1, c.1)), c, (down(c.0, n.0), down(c.1, n.1)), v[i]);
            p = c;
            c = n;
        }
    }
    let rows: [u64; 64] = std::mem::transmute(v);
    let mut out = [Leaf([0; 16]); 4];
    for r in 0..16 {
        out[0].0[r] = (rows[16 + r] >> 16) as u16;
        out[1].0[r] = (rows[16 + r] >> 32) as u16;
        out[2].0[r] = (rows[32 + r] >> 16) as u16;
        out[3].0[r] = (rows[32 + r] >> 32) as u16;
    }
    out
}

pub struct Universe {
    mem: Mem,
    workers: Vec<Worker>,
    empty: Vec<u32>, // indice du carré vide de chaque niveau
    root: u32,
    level: u8,
    helpers: bool,
    pub generation: u128,
    pub collections: u32,
}

pub type Tiles = HashMap<(i64, i64), [u16; 16]>;

impl Universe {
    /// `gib` : mémoire maximale approximative.
    pub fn new(tiles: &Tiles, gib: f64, threads: usize) -> Universe {
        // Par élément : 32 octets + 2 cases de table de 8 octets, dans deux réserves égales.
        let max = (gib * (1u64 << 30) as f64 / 96.0) as usize;
        let max = max.next_power_of_two() >> usize::from(!max.is_power_of_two());
        let mem = Mem { nodes: Pool::new(max), leaves: Pool::new(max), stop: AtomicU32::new(0), k: 0, shared: false };
        let mut u = Universe {
            mem,
            workers: (0..threads.max(1)).map(|i| Worker { turn: i * 5, ..Default::default() }).collect(),
            empty: vec![0; LEAF as usize],
            root: 0,
            level: 0,
            helpers: false,
            generation: 0,
            collections: 0,
        };
        let e = u.make_leaf(Leaf([0; 16]));
        u.empty.push(e);
        for l in LEAF + 1..=MAX_LEVEL {
            let c = u.empty[l as usize - 1];
            let n = u.make(l, [c; 4]);
            u.empty.push(n);
        }
        // Construction de bas en haut ; origine au centre de la racine.
        let mut layer: HashMap<(i64, i64), u32> = HashMap::new();
        let ext = tiles.keys().map(|&(x, y)| x.max(-x - 1).max(y).max(-y - 1)).max().unwrap_or(0) as u64;
        let top = (LEAF + 1 + (64 - ext.leading_zeros()) as u8).max(BASE + 1);
        for (&p, t) in tiles {
            let id = u.make_leaf(Leaf(*t));
            layer.insert(p, id);
        }
        // À chaque niveau, coordonnées en unités de carré ; les deux moitiés (<0, >=0) restent séparées.
        for l in LEAF + 1..top {
            let mut up: HashMap<(i64, i64), [u32; 4]> = HashMap::new();
            let e = u.empty[l as usize - 1];
            for ((x, y), id) in layer {
                up.entry((x >> 1, y >> 1)).or_insert([e; 4])[((y & 1) * 2 + (x & 1)) as usize] = id;
            }
            layer = up.into_iter().map(|(p, k)| (p, u.make(l, k))).collect();
        }
        let e = u.empty[top as usize - 1];
        let q = |x, y| layer.get(&(x, y)).copied().unwrap_or(e);
        let k = [q(-1, -1), q(0, -1), q(-1, 0), q(0, 0)];
        u.root = u.make(top, k);
        u.level = top;
        u
    }

    fn roots(&self) -> Vec<(u8, u32)> {
        let mut r = vec![(self.level, self.root)];
        r.extend(self.empty.iter().enumerate().skip(LEAF as usize).map(|(l, &i)| (l as u8, i)));
        r
    }
    fn make(&mut self, level: u8, kid: [u32; 4]) -> u32 {
        loop {
            if let Some(i) = self.mem.make(&mut self.workers[0], level, kid) {
                return i.get();
            }
            assert!(self.grow(), "mémoire insuffisante : augmenter --mem");
        }
    }
    fn make_leaf(&mut self, l: Leaf) -> u32 {
        loop {
            if let Some(i) = self.mem.make_leaf(&mut self.workers[0], l) {
                return i.get();
            }
            assert!(self.grow(), "mémoire insuffisante : augmenter --mem");
        }
    }

    /// Agrandit les réserves pleines. Faux si l'une d'elles est déjà au maximum.
    fn grow(&mut self) -> bool {
        let m = &mut self.mem;
        let (n, l) = (m.nodes.cursor.load(Relaxed) + CHUNK > m.nodes.cap, m.leaves.cursor.load(Relaxed) + CHUNK > m.leaves.cap);
        if n && m.nodes.cap == m.nodes.data.max || l && m.leaves.cap == m.leaves.data.max {
            return false;
        }
        if n {
            let c = (m.nodes.cap * 4).min(m.nodes.data.max);
            m.nodes.rebuild::<Key>(c, |_| true);
        }
        if l {
            let c = (m.leaves.cap * 4).min(m.leaves.data.max);
            m.leaves.rebuild::<Leaf>(c, |_| true);
        }
        true
    }

    /// Ramasse-miettes : garde l'arbre des racines, puis les résultats mémorisés tant que la place suffit.
    fn collect(&mut self, roots: &[(u8, u32)]) {
        self.collections += 1;
        let m = &mut self.mem;
        let mut nm = vec![0u64; m.nodes.data.max / 64];
        let mut lm = vec![0u64; m.leaves.data.max / 64];
        let (mut nc, mut lc) = (0, 0);
        let mut order: Vec<u32> = Vec::new();
        let mut stack: Vec<(u8, u32)> = roots.to_vec();
        let mut at = 0;
        loop {
            while let Some((l, i)) = stack.pop() {
                let (bm, c) = if l == LEAF { (&mut lm, &mut lc) } else { (&mut nm, &mut nc) };
                let (w, b) = (i as usize / 64, 1u64 << (i % 64));
                if bm[w] & b != 0 {
                    continue;
                }
                bm[w] |= b;
                *c += 1;
                if l > LEAF {
                    order.push(i);
                    stack.extend(m.node(i).kid.iter().map(|&k| (l - 1, k)));
                }
            }
            if at == order.len() || nc > m.nodes.cap / 2 || lc > m.leaves.cap / 2 {
                break;
            }
            let n = m.node(order[at]);
            at += 1;
            let r = n.next.load(Relaxed) as u32;
            if r > BUSY {
                stack.push((n.level - 1, r));
            }
        }
        for &i in &order {
            let n = m.node(i);
            let r = n.next.load(Relaxed) as u32;
            // Le résultat d'un noeud est de niveau >= 5, donc toujours dans la réserve des noeuds.
            if r <= BUSY || nm[r as usize / 64] >> (r % 64) & 1 == 0 {
                n.next.store(0, Relaxed);
            }
        }
        let (nc, lc) = (m.nodes.cap, m.leaves.cap);
        m.nodes.rebuild::<Key>(nc, |i| nm[i as usize / 64] >> (i % 64) & 1 == 1);
        m.leaves.rebuild::<Leaf>(lc, |i| lm[i as usize / 64] >> (i % 64) & 1 == 1);
        m.nodes.used = nm;
        m.leaves.used = lm;
        m.nodes.cursor.store(0, Relaxed);
        m.leaves.cursor.store(0, Relaxed);
        for w in &mut self.workers {
            w.nodes = Free::default();
            w.leaves = Free::default();
        }
    }

    fn is_empty(&self, level: u8, id: u32) -> bool {
        self.empty[level as usize] == id
    }

    fn pad(&mut self) {
        let k = self.mem.node(self.root).kid;
        let e = self.empty[self.level as usize - 1];
        let l = self.level;
        assert!(l < MAX_LEVEL, "univers trop grand");
        let q = [
            self.make(l, [e, e, e, k[0]]),
            self.make(l, [e, e, k[1], e]),
            self.make(l, [e, k[2], e, e]),
            self.make(l, [k[3], e, e, e]),
        ];
        self.level = l + 1;
        self.root = self.make(l + 1, q);
    }

    /// Vrai si tout est dans le carré central de moitié de côté ; renvoie ses 4 morceaux.
    fn centre(&self) -> Option<[u32; 4]> {
        let g = self.mem.grid4(&self.mem.node(self.root).kid);
        let ok = (0..16).all(|i| [5, 6, 9, 10].contains(&i) || self.is_empty(self.level - 2, g[i]));
        ok.then_some([g[5], g[6], g[9], g[10]])
    }

    /// Avance de 2^k générations.
    fn step_pow2(&mut self, k: u8) {
        while self.level > BASE + 1 {
            let Some(c) = self.centre() else { break };
            self.level -= 1;
            self.root = self.make(self.level, c);
        }
        // Motif dans le quart central et croissance <= S/8 : rien ne sort du résultat.
        self.pad();
        self.pad();
        while self.level < k + 3 {
            self.pad();
        }
        self.mem.k = k;
        let mut collected = false;
        loop {
            self.mem.stop.store(0, Relaxed);
            self.mem.shared = self.helpers && self.workers.len() > 1;
            let t = Instant::now();
            let (mem, root) = (&self.mem, self.root);
            let mut res = None;
            let (first, others) = self.workers.split_first_mut().unwrap();
            if mem.shared {
                res = std::thread::scope(|s| {
                    let run = |w: &mut Worker| {
                        let r = mem.advance(w, root);
                        if r.is_some() {
                            mem.stop.store(2, Relaxed);
                        } else {
                            let _ = mem.stop.compare_exchange(0, 1, Relaxed, Relaxed);
                        }
                        r
                    };
                    let hs: Vec<_> = others
                        .iter_mut()
                        .map(|w| std::thread::Builder::new().stack_size(8 << 20).spawn_scoped(s, move || run(w)).unwrap())
                        .collect();
                    let mut r = run(first);
                    for h in hs {
                        r = r.or(h.join().unwrap());
                    }
                    r
                });
            } else {
                res = res.or(mem.advance(first, root));
            }
            self.helpers = t.elapsed().as_micros() > 3000;
            let mut live = self.roots();
            for w in &mut self.workers {
                live.append(&mut w.live);
            }
            if let Some(r) = res {
                self.root = r.get();
                self.level -= 1;
                self.generation += 1 << k;
                return;
            }
            self.helpers = true;
            if self.grow() {
                continue;
            }
            if !collected {
                self.collect(&live);
                collected = true;
                continue;
            }
            // Même après nettoyage, pas trop ambitieux : le couper en deux.
            let roots = self.roots();
            self.collect(&roots);
            assert!(k > 0, "mémoire insuffisante : augmenter --mem");
            self.step_pow2(k - 1);
            self.step_pow2(k - 1);
            return;
        }
    }

    pub fn step(&mut self, gens: u128) {
        for k in 0..MAX_LEVEL - 3 {
            if gens >> k & 1 == 1 {
                self.step_pow2(k);
            }
        }
    }

    pub fn population(&self) -> u128 {
        fn go(m: &Mem, l: u8, i: u32, memo: &mut HashMap<u32, u128>) -> u128 {
            if l == LEAF {
                return m.leaf(i).0.iter().map(|r| r.count_ones() as u128).sum();
            }
            if let Some(&p) = memo.get(&i) {
                return p;
            }
            let p = m.node(i).kid.iter().map(|&k| go(m, l - 1, k, memo)).sum();
            memo.insert(i, p);
            p
        }
        go(&self.mem, self.level, self.root, &mut HashMap::new())
    }

    /// Feuilles non vides touchant le rectangle [x0,x1) x [y0,y1), avec leur coin.
    pub fn visit(&self, r: [i128; 4], f: &mut impl FnMut(i128, i128, &[u16; 16])) {
        let half = 1i128 << (self.level - 1);
        self.walk(self.level, self.root, -half, -half, &r, f)
    }
    fn walk(&self, l: u8, i: u32, x: i128, y: i128, r: &[i128; 4], f: &mut impl FnMut(i128, i128, &[u16; 16])) {
        let s = 1i128 << l;
        if self.is_empty(l, i) || x >= r[2] || y >= r[3] || x + s <= r[0] || y + s <= r[1] {
            return;
        }
        if l == LEAF {
            return f(x, y, &self.mem.leaf(i).0);
        }
        for (q, &k) in self.mem.node(i).kid.iter().enumerate() {
            self.walk(l - 1, k, x + (q as i128 & 1) * s / 2, y + (q as i128 >> 1) * s / 2, r, f);
        }
    }

    /// Boîte englobante [x0,y0,x1,y1) ; None si vide. Coût : ne suit que les bords.
    pub fn bounds(&self) -> Option<[i128; 4]> {
        type Memo = HashMap<u32, [i128; 4]>;
        fn go(u: &Universe, l: u8, i: u32, memo: &mut Memo) -> Option<[i128; 4]> {
            if u.is_empty(l, i) {
                return None;
            }
            let mut b = [i128::MAX, i128::MAX, i128::MIN, i128::MIN];
            let mut add = |c: [i128; 4], dx, dy| {
                b = [b[0].min(c[0] + dx), b[1].min(c[1] + dy), b[2].max(c[2] + dx), b[3].max(c[3] + dy)]
            };
            if l == LEAF {
                for (y, &r) in u.mem.leaf(i).0.iter().enumerate().filter(|r| *r.1 != 0) {
                    let y = y as i128;
                    add([r.trailing_zeros() as i128, y, 16 - r.leading_zeros() as i128, y + 1], 0, 0);
                }
                return Some(b);
            }
            if let Some(b) = memo.get(&i) {
                return Some(*b);
            }
            for (q, &k) in u.mem.node(i).kid.iter().enumerate() {
                if let Some(c) = go(u, l - 1, k, memo) {
                    add(c, (q as i128 & 1) << (l - 1), (q as i128 >> 1) << (l - 1));
                }
            }
            memo.insert(i, b);
            Some(b)
        }
        let h = 1i128 << (self.level - 1);
        go(self, self.level, self.root, &mut HashMap::new()).map(|b| b.map(|v| v - h))
    }

    pub fn stats(&self) -> String {
        let m = &self.mem;
        format!(
            "{} noeuds / {} feuilles réservés, {} nettoyage(s)",
            m.nodes.cursor.load(Relaxed),
            m.leaves.cursor.load(Relaxed),
            self.collections
        )
    }
}
