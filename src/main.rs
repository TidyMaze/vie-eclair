mod dense;
mod gpu;
mod hashlife;
mod simd;
mod verif;

use dense::Grid;
use hashlife::{Tiles, Universe};
use std::time::Instant;

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let z = (self.0 ^ self.0 >> 30).wrapping_mul(0xBF58476D1CE4E5B9);
        let z = (z ^ z >> 27).wrapping_mul(0x94D049BB133111EB);
        z ^ z >> 31
    }
}

pub fn die(m: &str) -> ! {
    eprintln!("erreur : {m}");
    std::process::exit(1)
}

/// Cellules vivantes d'un fichier RLE, coin supérieur gauche en (0,0).
pub fn parse_rle(s: &str) -> Result<Vec<(i64, i64)>, String> {
    let (mut out, mut x, mut y, mut n) = (vec![], 0i64, 0i64, 0i64);
    for line in s.lines().map(str::trim).filter(|l| !l.starts_with('#')) {
        if line.starts_with('x') {
            if let Some(r) = line.split("rule").nth(1) {
                let r = r.trim_start_matches([' ', '=']).split([',', ':']).next().unwrap().trim().to_uppercase();
                if !["B3/S23", "23/3", "LIFE"].contains(&r.as_str()) {
                    return Err(format!("règle {r} non prise en charge (B3/S23 seulement)"));
                }
            }
            continue;
        }
        for c in line.chars() {
            let k = n.max(1);
            match c {
                '0'..='9' => {
                    n = n * 10 + c as i64 - 48;
                    continue;
                }
                'b' | '.' => x += k,
                'o' | 'A' => {
                    out.extend((x..x + k).map(|x| (x, y)));
                    x += k
                }
                '$' => {
                    y += k;
                    x = 0
                }
                '!' => return Ok(out),
                c if c.is_whitespace() => continue,
                c => return Err(format!("caractère RLE inattendu : {c}")),
            }
            n = 0;
        }
    }
    Ok(out)
}

pub fn to_tiles(cells: &[(i64, i64)]) -> Tiles {
    let mut t = Tiles::new();
    for &(x, y) in cells {
        t.entry((x >> 4, y >> 4)).or_insert([0; 16])[(y & 15) as usize] |= 1 << (x & 15);
    }
    t
}

fn write_rle(path: &str, mut rows: Vec<(i128, i128)>) {
    rows.sort_unstable_by_key(|&(x, y)| (y, x));
    let x0 = rows.iter().map(|c| c.0).min().unwrap_or(0);
    let x1 = rows.iter().map(|c| c.0).max().unwrap_or(0);
    let (y0, y1) = (rows.first().map_or(0, |c| c.1), rows.last().map_or(0, |c| c.1));
    let mut s = format!("#C coin : {x0} {y0}\nx = {}, y = {}, rule = B3/S23\n", x1 - x0 + 1, y1 - y0 + 1);
    let mut line = 0;
    let mut put = |n: i128, c: char| {
        if n > 0 {
            let t = if n > 1 { format!("{n}{c}") } else { c.to_string() };
            if line + t.len() > 70 {
                s.push('\n');
                line = 0;
            }
            line += t.len();
            s.push_str(&t);
        }
    };
    let (mut x, mut y, mut i) = (x0, y0, 0);
    while i < rows.len() {
        let (cx, cy) = rows[i];
        if cy != y {
            put(cy - y, '$');
            y = cy;
            x = x0;
        }
        let mut n = 1;
        while i + n < rows.len() && rows[i + n] == (cx + n as i128, cy) {
            n += 1;
        }
        put(cx - x, 'b');
        put(n as i128, 'o');
        x = cx + n as i128;
        i += n;
    }
    put(1, '!');
    s.push('\n');
    std::fs::write(path, s).unwrap_or_else(|e| die(&format!("{path} : {e}")));
}

/// Nombre avec suffixes : 1e9, 2^40, 10_000.
fn num(s: &str) -> u128 {
    let s = s.replace('_', "");
    let r = if let Some((a, b)) = s.split_once('^') {
        a.parse::<u128>().ok().zip(b.parse().ok()).and_then(|(a, b)| a.checked_pow(b))
    } else if let Some((a, b)) = s.split_once('e') {
        a.parse::<u128>().ok().zip(b.parse().ok()).and_then(|(a, b)| 10u128.checked_pow(b)?.checked_mul(a))
    } else {
        s.parse().ok()
    };
    r.unwrap_or_else(|| die(&format!("nombre invalide : {s}")))
}

const HELP: &str = "vie-eclair : jeu de la vie (B3/S23)

  vie-eclair run MOTIF.rle [--gens N] [--mem GIO] [--out F.rle] [--view X,Y]
      plan infini, HashLife parallèle ; N accepte 1000, 1e9, 2^40
  vie-eclair dense --width L --height H --gens N [--engine auto|cpu|gpu] [--in MOTIF.rle] [--seed S] [--out F.rle]
      auto (défaut) : GPU pendant la phase agitée puis CPU, le plus rapide sur de longues durées
      tore L x H (L multiple de 64, jusqu'à la mémoire disponible) ; aléatoire sans --in
  vie-eclair test [--gpu]
      vérification contre une version naïve
Options : --threads N, --low (priorité basse)";

struct Args(Vec<String>);
impl Args {
    fn get(&self, k: &str) -> Option<&str> {
        let i = self.0.iter().position(|a| a == k)?;
        Some(self.0.get(i + 1).unwrap_or_else(|| die(&format!("valeur manquante après {k}"))))
    }
    fn num(&self, k: &str, d: u128) -> u128 {
        self.get(k).map_or(d, num)
    }
    fn has(&self, k: &str) -> bool {
        self.0.iter().any(|a| a == k)
    }
}

fn load(path: &str) -> Vec<(i64, i64)> {
    let s = std::fs::read_to_string(path).unwrap_or_else(|e| die(&format!("{path} : {e}")));
    parse_rle(&s).unwrap_or_else(|e| die(&e))
}

#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentProcess() -> isize;
    fn SetPriorityClass(h: isize, c: u32) -> i32;
    fn QueryProcessCycleTime(h: isize, c: *mut u64) -> i32;
}
pub fn cycles() -> u64 {
    let mut c = 0;
    unsafe { QueryProcessCycleTime(GetCurrentProcess(), &mut c) };
    c
}

fn main() {
    if !is_x86_feature_detected!("avx2") {
        die("processeur sans AVX2");
    }
    let a = Args(std::env::args().skip(1).collect());
    if a.has("--low") {
        unsafe { SetPriorityClass(GetCurrentProcess(), 0x4000) };
    }
    let threads = a.num("--threads", std::thread::available_parallelism().map_or(1, |n| n.get()) as u128).max(1) as usize;
    match a.0.first().map(String::as_str) {
        Some("run") => run(&a, threads),
        Some("dense") => dense_cmd(&a, threads),
        Some("test") => verif::all(threads, a.has("--gpu")),
        _ => println!("{HELP}"),
    }
}

fn run(a: &Args, threads: usize) {
    let cells = load(a.0.get(1).unwrap_or_else(|| die("motif manquant")));
    let mem = a.get("--mem").map_or(2.0, |m| m.parse().unwrap_or_else(|_| die("--mem invalide")));
    let gens = a.num("--gens", 1000);
    if gens >> 100 != 0 {
        die("--gens : 2^100 au plus");
    }
    let mut u = Universe::new(&to_tiles(&cells), mem, threads);
    let (t, c) = (Instant::now(), cycles());
    u.step(gens);
    let (d, c) = (t.elapsed(), cycles() - c);
    println!("génération   {}", u.generation);
    println!("population   {}", u.population());
    match u.bounds() {
        Some(b) => println!("étendue      {} x {}, coin ({}, {})", b[2] - b[0], b[3] - b[1], b[0], b[1]),
        None => println!("étendue      vide"),
    }
    println!("temps        {:.6} s  ({:.3e} générations/s)", d.as_secs_f64(), gens as f64 / d.as_secs_f64());
    println!("cycles CPU   {:.3e}", c as f64);
    println!("mémoire      {}", u.stats());
    if let Some(v) = a.get("--view") {
        let p: Vec<i128> = v.split(',').map(|v| v.parse().unwrap_or_else(|_| die("--view X,Y"))).collect();
        let [x, y] = p[..] else { die("--view X,Y") };
        let mut s = vec![vec!['.'; 78]; 24];
        u.visit([x, y, x + 78, y + 24], &mut |lx, ly, l| {
            for i in 0..256 {
                let (cx, cy) = (lx + i % 16 - x, ly + i / 16 - y);
                if l[i as usize / 16] >> (i % 16) & 1 == 1 && (0..78).contains(&cx) && (0..24).contains(&cy) {
                    s[cy as usize][cx as usize] = 'O';
                }
            }
        });
        for l in s {
            println!("{}", l.into_iter().collect::<String>());
        }
    }
    if let Some(o) = a.get("--out") {
        if u.population() > 100_000_000 {
            die("--out : plus de 100 millions de cellules vivantes");
        }
        let mut v = vec![];
        u.visit([i128::MIN, i128::MIN, i128::MAX, i128::MAX], &mut |x, y, l| {
            v.extend((0..256).filter(|i| l[*i as usize / 16] >> (i % 16) & 1 == 1).map(|i| (x + i % 16, y + i / 16)))
        });
        write_rle(o, v);
    }
}

fn dense_cmd(a: &Args, threads: usize) {
    let (w, h) = (a.num("--width", 1_000_000_000), a.num("--height", 16));
    let gens = a.num("--gens", 32) as u64;
    if w == 0 || h == 0 || w % 64 != 0 {
        die("--width : multiple de 64 non nul ; --height : non nul");
    }
    if w / 64 * h > 1 << 34 {
        die("grille trop grande pour le moteur dense (HashLife : commande run)");
    }
    // Le pilote GPU met plus d'une demi-seconde à s'ouvrir : le faire pendant la création de la grille.
    let auto = a.get("--engine").unwrap_or("auto") == "auto";
    let gpu = auto.then(|| std::thread::spawn(move || gpu::Gpu::open(w as usize, h as usize)));
    let mut g = Grid::new(w as usize, h as usize);
    match a.get("--in") {
        Some(p) => load(p).into_iter().for_each(|(x, y)| g.set(x, y)),
        None => g.randomize(a.num("--seed", 1) as u64, threads),
    }
    println!("grille       {w} x {h} (tore), population {}", g.population());
    let (d, c);
    match a.get("--engine").unwrap_or("auto") {
        "cpu" => {
            let (t, k) = (Instant::now(), cycles());
            g.step(gens, threads);
            d = t.elapsed();
            c = Some(cycles() - k);
        }
        "auto" => {
            let t = Instant::now();
            match gpu.unwrap().join().unwrap().and_then(|e| g.step_auto(gens, threads, e)) {
                Ok(s) => println!("répartition  {s}"),
                Err(e) => {
                    // step_auto n'a pas modifié la grille si le GPU est absent ou trop petit.
                    println!("GPU          indisponible ({e}), CPU seul");
                    g.step(gens, threads);
                }
            }
            d = t.elapsed();
            c = None;
        }
        "gpu" => {
            let mut e = gpu::Gpu::new(&g).unwrap_or_else(|e| die(&e));
            println!("GPU          {}", e.name);
            e.step(1).unwrap_or_else(|e| die(&e)); // chauffe comprise dans le total de générations
            let t = Instant::now();
            e.step(gens.max(1) - 1).unwrap_or_else(|e| die(&e));
            d = t.elapsed();
            c = None;
            e.read(&mut g).unwrap_or_else(|e| die(&e));
        }
        e => die(&format!("moteur inconnu : {e}")),
    }
    let timed = if a.get("--engine") != Some("gpu") { gens } else { gens.max(1) - 1 };
    let work = (w * h) as f64 * timed as f64;
    println!("population   {} après {gens} générations", g.population());
    println!("temps        {:.4} s", d.as_secs_f64());
    println!("débit        {:.3e} cellules/s", work / d.as_secs_f64());
    if let Some(c) = c {
        println!("par cycle    {:.1} cellules/cycle/thread (temps CPU réellement obtenu)", work / c as f64);
    }
    if let Some(o) = a.get("--out") {
        if g.population() > 100_000_000 {
            die("--out : plus de 100 millions de cellules vivantes");
        }
        let mut v = vec![];
        for (i, &c) in g.cells.iter().enumerate().filter(|c| *c.1 != 0) {
            let (x, y) = ((i % g.wpr * 64) as i128, (i / g.wpr) as i128);
            v.extend((0..64).filter(|b| c >> b & 1 == 1).map(|b| (x + b, y)));
        }
        write_rle(o, v);
    }
}
