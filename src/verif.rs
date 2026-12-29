//! Vérification croisée de tous les moteurs contre une version naïve.
use std::sync::atomic::Ordering::Relaxed;

use crate::{dense::Grid, gpu::Gpu, hashlife::Universe, parse_rle, to_tiles, Rng};

fn naive(g: &Grid, gens: u64) -> Grid {
    let (w, h) = (g.w, g.h);
    let mut a: Vec<u8> = (0..w * h).map(|i| g.get((i % w) as i64, (i / w) as i64) as u8).collect();
    for _ in 0..gens {
        a = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let mut n = 0;
                for dy in [h - 1, 0, 1] {
                    for dx in [w - 1, 0, 1] {
                        n += a[(y + dy) % h * w + (x + dx) % w];
                    }
                }
                (n == 3 || n == 4 && a[i] == 1) as u8
            })
            .collect();
    }
    let mut r = Grid::new(w, h);
    for i in (0..w * h).filter(|&i| a[i] == 1) {
        r.set((i % w) as i64, (i / w) as i64);
    }
    r
}

fn same(name: &str, a: &Grid, b: &Grid) {
    if a.cells != b.cells {
        let i = a.cells.iter().zip(&b.cells).position(|(a, b)| a != b).unwrap();
        crate::die(&format!("ÉCHEC {name} : {}x{}, mot {} ligne {}", a.w, a.h, i % a.wpr, i / a.wpr));
    }
}

const PENTOMINO: &str = "b2o$2o$bo!";
const ACORN: &str = "bo$3bo$2o2b3o!";
const GUN: &str = "24bo$22bobo$12b2o6b2o12b2o$11bo3bo4b2o12b2o$2o8bo5bo3b2o$2o8bo3bob2o4bobo$10bo5bo7bo$11bo3bo$12b2o!";
const GLIDER: &str = "bo$2bo$3o!";

pub fn all(threads: usize, gpu: bool) {
    let mut n = 0;
    for (w, h) in [(64, 1), (64, 2), (64, 3), (128, 7), (256, 16), (1024, 32), (4032, 64), (3968, 5), (8192, 20), (4096, 128), (640, 385), (4160, 450), (128, 900)] {
        for gens in [1, 2, 7, 31, 32, 33, 70] {
            if w * h * gens > 60_000_000 {
                continue;
            }
            let mut g = Grid::new(w, h);
            g.randomize((w * h + gens) as u64, 1);
            let want = naive(&g, gens as u64);
            let mut c = Grid::new(w, h);
            c.cells.clone_from(&g.cells);
            c.step(gens as u64, threads);
            same("CPU", &c, &want);
            n += 1;
            if gpu {
                let mut e = Gpu::new(&mut g).unwrap_or_else(|e| crate::die(&e));
                e.step(gens as u64).unwrap_or_else(|e| crate::die(&e));
                e.read(&mut c).unwrap_or_else(|e| crate::die(&e));
                same("GPU", &c, &want);
                n += 1;
            }
        }
    }
    // Longues durées : les sauts de tuiles stabilisées ne doivent rien changer.
    for (w, h) in [(64, 16), (4096, 16), (8192, 32), (640, 390), (4160, 400), (256, 900)] {
        for gens in [900usize, 3_001, 20_011] {
            if w * h * gens > 5_500_000_000 {
                continue;
            }
            let mut g = Grid::new(w, h);
            g.randomize((w * h) as u64, 1);
            let start = g.cells.clone();
            // Référence sans saut : appels d'une seule passe.
            let mut left = gens as u64;
            while left > 0 {
                let t = left.min(23);
                g.step(t, 1);
                left -= t;
            }
            let mut c = Grid::new(w, h);
            c.cells.clone_from(&start);
            c.step(gens as u64, threads);
            same("CPU longue durée", &c, &g);
            n += 1;
            if gpu {
                c.cells.clone_from(&start);
                let mut e = Gpu::new(&mut c).unwrap_or_else(|e| crate::die(&e));
                e.step(gens as u64).unwrap_or_else(|e| crate::die(&e));
                e.read(&mut c).unwrap_or_else(|e| crate::die(&e));
                same("GPU longue durée", &c, &g);
                c.cells.clone_from(&start);
                c.step_auto(gens as u64, threads, Gpu::open(w, h).unwrap_or_else(|e| crate::die(&e))).unwrap_or_else(|e| crate::die(&e));
                same("auto longue durée", &c, &g);
                n += 1;
            }
        }
    }
    println!("dense : {n} comparaisons identiques à la référence");

    // Îlots périodiques : vaisseaux tournant sans fin verticalement, percutés plus tard par d'autres.
    use crate::dense::{RETIRED, WOKEN};
    let (r0, w0) = (RETIRED.load(Relaxed), WOKEN.load(Relaxed));
    let mut hit = 0;
    for (h, gens) in [(40i64, 40_017u64), (56, 40_000), (400, 36_011)] {
        for shift in 0..if h < 100 { 4 } else { 2 } {
            let mut g = Grid::new(128_000, h as usize);
            let lwss = parse_rle("bobo$o$o$o2bo$3o!").unwrap();
            for x in [17_000, 57_000, 90_000] {
                lwss.iter().for_each(|&(a, b)| g.set(x + a, b + x % 7));
            }
            for (x, y) in [(500, 3), (40_000, 20)] {
                parse_rle("o2bo$4bo$o3bo$b4o!").unwrap().iter().for_each(|&(a, b)| g.set(x + a, y + b + shift * 3));
            }
            let start = g.cells.clone();
            let mut left = gens;
            while left > 0 {
                let t = left.min(23);
                g.step(t, threads);
                left -= t;
            }
            hit += (![45, 60].contains(&g.population())) as u32;
            let mut c = Grid::new(128_000, h as usize);
            c.cells.clone_from(&start);
            c.step(gens, threads);
            same("îlots CPU", &c, &g);
            if gpu {
                c.cells.clone_from(&start);
                c.step_auto(gens, threads, Gpu::open(128_000, h as usize).unwrap_or_else(|e| crate::die(&e))).unwrap_or_else(|e| crate::die(&e));
                same("îlots auto", &c, &g);
            }
        }
    }
    let (r1, w1) = (RETIRED.load(Relaxed) - r0, WOKEN.load(Relaxed) - w0);
    assert!(r1 > 0 && w1 > 0 && hit > 0, "îlots non exercés : {r1} {w1} {hit}");
    println!("îlots périodiques : {r1} retraits, {w1} réveils, {hit} collisions, identique au calcul complet");

    // HashLife sur plan infini contre un tore assez grand pour ne jamais se refermer.
    let mut r = Rng(42);
    let mut n = 0;
    for (size, mem) in [(3i64, 0.1), (20, 0.1), (100, 0.1), (300, 0.1), (300, 0.012)] {
        for gens in [1u64, 2, 3, 8, 13, 16, 64, 100, 255, 512, 777] {
            let cells: Vec<_> = (0..size * size)
                .filter(|_| r.next() % 8 < 3)
                .map(|i| (i % size - 37, i / size - size / 2))
                .collect();
            let side = (size + 2 * gens as i64 + 64) as usize / 64 * 64 + 64;
            let mut g = Grid::new(side, side);
            cells.iter().for_each(|&(x, y)| g.set(x, y));
            g.step(gens, threads);
            for th in [1, threads] {
                let mut u = Universe::new(&to_tiles(&cells), mem, th);
                // En plusieurs pas : exerce le changement de pas et la reprise.
                u.step((gens / 3) as u128);
                u.step((gens - gens / 3) as u128);
                let mut c = Grid::new(side, side);
                u.visit([i128::MIN, i128::MIN, i128::MAX, i128::MAX], &mut |x, y, l| {
                    for i in (0..256).filter(|i| l[i / 16] >> (i % 16) & 1 == 1) {
                        c.set(x as i64 + (i % 16) as i64, y as i64 + (i / 16) as i64);
                    }
                });
                same("HashLife", &c, &g);
                assert_eq!(u.population(), g.population() as u128);
                n += 1;
            }
        }
    }
    println!("HashLife : {n} comparaisons identiques");

    // Mémoire minuscule : nettoyages et reprises forcés, résultat inchangé.
    let cells: Vec<_> = (0..1_000_000i64).filter(|_| r.next() % 8 < 3).map(|i| (i % 1000, i / 1000)).collect();
    let run = |mem, th| {
        let mut u = Universe::new(&to_tiles(&cells), mem, th);
        u.step(1500);
        (u.population(), u.bounds(), u.collections)
    };
    let (big, small, multi) = (run(1.0, threads), run(0.005, 1), run(0.005, threads));
    assert!((big.0, big.1) == (small.0, small.1) && (big.0, big.1) == (multi.0, multi.1), "ÉCHEC nettoyage");
    assert!(small.2 > 0 && multi.2 > 0, "nettoyage non exercé");
    println!("nettoyage mémoire : {} et {} passages, résultat identique", small.2, multi.2);

    let known = |rle: &str, gens: u128, pop: u128| {
        let mut u = Universe::new(&to_tiles(&parse_rle(rle).unwrap()), 0.2, threads);
        u.step(gens);
        assert_eq!(u.population(), pop, "ÉCHEC motif connu, génération {gens}");
    };
    known(PENTOMINO, 1103, 116);
    known(ACORN, 5206, 633);
    known(GUN, 30 * (1 << 40), 36 + 5 * (1 << 40));
    let mut u = Universe::new(&to_tiles(&parse_rle(GLIDER).unwrap()), 0.1, threads);
    u.step(4_000_000_000);
    assert_eq!(u.bounds(), Some([1_000_000_000, 1_000_000_000, 1_000_000_003, 1_000_000_003]));
    println!("motifs connus : pentomino R, gland, canon de Gosper, planeur à 1 milliard de cellules");
    println!("TOUT EST BON");
}
