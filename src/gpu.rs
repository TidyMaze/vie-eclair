//! Moteur dense GPU, OpenCL chargé dynamiquement (aucune dépendance).
use crate::dense::Grid;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr::{null, null_mut};

type P = *mut c_void;
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(n: *const c_char) -> P;
    fn GetProcAddress(m: P, n: *const c_char) -> P;
}

macro_rules! cl_api {
    ($($name:ident: fn($($t:ty),*) -> $r:ty;)*) => {
        #[allow(non_snake_case)]
        struct Api { $($name: unsafe extern "system" fn($($t),*) -> $r,)* }
        impl Api {
            fn load() -> Result<Api, String> {
                unsafe {
                    let m = LoadLibraryA(c"OpenCL.dll".as_ptr());
                    if m.is_null() { return Err("OpenCL.dll introuvable".into()); }
                    Ok(Api { $($name: {
                        let p = GetProcAddress(m, concat!(stringify!($name), "\0").as_ptr() as *const c_char);
                        if p.is_null() { return Err(concat!(stringify!($name), " absent").into()); }
                        std::mem::transmute::<P, unsafe extern "system" fn($($t),*) -> $r>(p)
                    },)* })
                }
            }
        }
    };
}
cl_api! {
    clGetPlatformIDs: fn(u32, *mut P, *mut u32) -> i32;
    clGetDeviceIDs: fn(P, u64, u32, *mut P, *mut u32) -> i32;
    clGetDeviceInfo: fn(P, u32, usize, P, *mut usize) -> i32;
    clCreateContext: fn(*const isize, u32, *const P, P, P, *mut i32) -> P;
    clCreateCommandQueue: fn(P, P, u64, *mut i32) -> P;
    clCreateProgramWithSource: fn(P, u32, *const *const c_char, *const usize, *mut i32) -> P;
    clCreateProgramWithBinary: fn(P, u32, *const P, *const usize, *const *const u8, *mut i32, *mut i32) -> P;
    clGetProgramInfo: fn(P, u32, usize, P, *mut usize) -> i32;
    clBuildProgram: fn(P, u32, *const P, *const c_char, P, P) -> i32;
    clGetProgramBuildInfo: fn(P, P, u32, usize, P, *mut usize) -> i32;
    clCreateKernel: fn(P, *const c_char, *mut i32) -> P;
    clSetKernelArg: fn(P, u32, usize, *const c_void) -> i32;
    clCreateBuffer: fn(P, u64, usize, P, *mut i32) -> P;
    clEnqueueNDRangeKernel: fn(P, P, u32, *const usize, *const usize, *const usize, u32, *const P, *mut P) -> i32;
    clEnqueueReadBuffer: fn(P, P, u32, usize, usize, P, u32, *const P, *mut P) -> i32;
    clEnqueueWriteBuffer: fn(P, P, u32, usize, usize, *const c_void, u32, *const P, *mut P) -> i32;
    clFinish: fn(P) -> i32;
    clEnqueueFillBuffer: fn(P, P, *const c_void, usize, usize, usize, u32, *const P, *mut P) -> i32;
    clFlush: fn(P) -> i32;
    clWaitForEvents: fn(u32, *const P) -> i32;
    clReleaseEvent: fn(P) -> i32;
    clReleaseMemObject: fn(P) -> i32;
    clReleaseKernel: fn(P) -> i32;
    clReleaseProgram: fn(P) -> i32;
    clReleaseCommandQueue: fn(P) -> i32;
    clReleaseContext: fn(P) -> i32;
}

/// Un pavage de la grille et le noyau compilé pour lui.
struct Tiling {
    prog: P,
    ker: P,
    pick: P,
    list: P,
    changed: [P; 2],
    tw: usize,   // mots de 32 bits par tuile, halo compris
    rows: usize, // lignes utiles
    tiles_x: usize,
    tiles: usize,
    group: usize,
}

// SAFETY: les objets OpenCL peuvent changer de thread ; un seul les utilise à la fois.
unsafe impl Send for Gpu {}

pub struct Gpu {
    cl: Api,
    ctx: P,
    q: P,
    buf: [P; 2],
    w: usize,
    h: usize,
    t: u64,
    /// Du plus large (rendement maximal) au plus fin (moins de travail quand l'activité est éparse).
    tilings: Vec<Tiling>,
    cur: usize,
    pub name: String,
}

fn ok(e: i32, what: &str) -> Result<(), String> {
    if e == 0 { Ok(()) } else { Err(format!("OpenCL {what} : erreur {e}")) }
}

impl Gpu {
    pub fn new(g: &Grid) -> Result<Gpu, String> {
        let gpu = Gpu::open(g.w, g.h)?;
        gpu.write(g)?;
        Ok(gpu)
    }

    /// Ouvre la carte et prépare les noyaux pour un tore w x h.
    pub fn open(w: usize, h: usize) -> Result<Gpu, String> {
        let cl = Api::load()?;
        // Le tore entier tient dans une tuile si sa hauteur est une puissance de 2 entre 16 et 128.
        let cyclic = h.is_power_of_two() && (16..=128).contains(&h);
        let halo = if cyclic { 0 } else { 12 };
        // Les périodes divisant 60 (ou 24 avec halo) sont sautées, voir dense.rs.
        let t = if cyclic { 30 } else { halo as u64 };
        let w = w / 32;
        unsafe {
            let (mut plats, mut n) = ([null_mut(); 8], 0);
            ok((cl.clGetPlatformIDs)(8, plats.as_mut_ptr(), &mut n), "plateformes")?;
            let mut dev = null_mut();
            for p in &plats[..n.min(8) as usize] {
                if (cl.clGetDeviceIDs)(*p, 4, 1, &mut dev, null_mut()) == 0 {
                    break;
                }
            }
            if dev.is_null() {
                return Err("aucun GPU OpenCL".into());
            }
            let mut name = [0u8; 256];
            (cl.clGetDeviceInfo)(dev, 0x102B, 255, name.as_mut_ptr() as P, null_mut());
            let name = CStr::from_ptr(name.as_ptr() as _).to_string_lossy().into_owned();
            let mut e = 0;
            let ctx = (cl.clCreateContext)(null(), 1, &dev, null_mut(), null_mut(), &mut e);
            ok(e, "contexte")?;
            let q = (cl.clCreateCommandQueue)(ctx, dev, 0, &mut e);
            ok(e, "file")?;
            let bytes = w * h * 4;
            let mut buf = [null_mut(); 2];
            for b in &mut buf {
                *b = (cl.clCreateBuffer)(ctx, 1, bytes, null_mut(), &mut e);
                ok(e, "mémoire vidéo")?;
            }
            let mut gpu = Gpu { cl, ctx, q, buf, w, h, t, tilings: Vec::new(), cur: 0, name };
            for (tw, r) in if cyclic { [(32, h), (16, h), (8, h)] } else { [(32, 128), (16, 64), (8, 64)] } {
                let k = gpu.tiling(dev, tw, r, halo)?;
                gpu.tilings.push(k);
            }
            Ok(gpu)
        }
    }

    pub fn write(&self, g: &Grid) -> Result<(), String> {
        unsafe {
            // Envoi par morceaux : une seule écriture de plusieurs Gio est refusée par certains pilotes.
            for (i, c) in g.cells.chunks(1 << 25).enumerate() {
                ok((self.cl.clEnqueueWriteBuffer)(self.q, self.buf[0], 1, i << 28, c.len() * 8, c.as_ptr() as _, 0, null(), null_mut()), "envoi")?;
            }
        }
        Ok(())
    }

    unsafe fn tiling(&self, dev: P, tw: usize, r: usize, halo: usize) -> Result<Tiling, String> {
        let cl = &self.cl;
        let nb = r / 16;
        let k = (32 / (tw * nb)).max(1); // au moins 32 éléments : une vague entière du GPU
        let opts = format!("-cl-std=CL2.0 -DTW={tw} -DR={r} -DNB={nb} -DK={k} -DHALO={halo}");
        let text = include_str!("kernel.cl");
        // Noyau compilé gardé en cache, propre à la source, aux options et au pilote.
        let mut ver = [0u8; 128];
        (cl.clGetDeviceInfo)(dev, 0x102D, 127, ver.as_mut_ptr() as P, null_mut());
        let mut key = DefaultHasher::new();
        (text, &opts, &self.name, ver).hash(&mut key);
        let path = std::env::temp_dir().join(format!("vie-eclair-{:016x}.bin", key.finish()));
        let copts = CString::new(opts).unwrap();
        let mut e = 0;
        let mut prog = null_mut();
        if let Ok(bin) = std::fs::read(&path) {
            prog = (cl.clCreateProgramWithBinary)(self.ctx, 1, &dev, &bin.len(), &bin.as_ptr(), null_mut(), &mut e);
            if e != 0 || (cl.clBuildProgram)(prog, 1, &dev, copts.as_ptr(), null_mut(), null_mut()) != 0 {
                prog = null_mut(); // cache illisible : recompiler
            }
        }
        if prog.is_null() {
            let src = CString::new(text).unwrap();
            prog = (cl.clCreateProgramWithSource)(self.ctx, 1, &src.as_ptr(), null(), &mut e);
            ok(e, "programme")?;
            if (cl.clBuildProgram)(prog, 1, &dev, copts.as_ptr(), null_mut(), null_mut()) != 0 {
                let mut log = vec![0u8; 16384];
                (cl.clGetProgramBuildInfo)(prog, dev, 0x1183, log.len() - 1, log.as_mut_ptr() as P, null_mut());
                return Err(CStr::from_ptr(log.as_ptr() as _).to_string_lossy().into_owned());
            }
            let mut n = 0usize;
            (cl.clGetProgramInfo)(prog, 0x1165, 8, &mut n as *mut usize as P, null_mut());
            let mut bin = vec![0u8; n];
            let mut ptr = bin.as_mut_ptr();
            if n > 0 && (cl.clGetProgramInfo)(prog, 0x1166, 8, &mut ptr as *mut *mut u8 as P, null_mut()) == 0 {
                // Écriture puis renommage : un autre lancement ne lit jamais un fichier partiel.
                let tmp = path.with_extension(format!("{}", std::process::id()));
                let _ = std::fs::write(&tmp, &bin).and_then(|_| std::fs::rename(&tmp, &path));
            }
        }
        let ker = (cl.clCreateKernel)(prog, c"life".as_ptr(), &mut e);
        ok(e, "noyau")?;
        let pick = (cl.clCreateKernel)(prog, c"pick".as_ptr(), &mut e);
        ok(e, "noyau")?;
        let rows = r - 2 * halo;
        let tiles_x = self.w.div_ceil(tw - 2);
        let tiles = tiles_x * self.h.div_ceil(rows);
        let mut changed = [null_mut(); 2];
        for b in &mut changed {
            *b = (cl.clCreateBuffer)(self.ctx, 1, tiles * 4, null_mut(), &mut e);
            ok(e, "mémoire vidéo")?;
        }
        let list = (cl.clCreateBuffer)(self.ctx, 1, (tiles + 2) * 4, null_mut(), &mut e);
        ok(e, "mémoire vidéo")?;
        Ok(Tiling { prog, ker, pick, list, changed, tw, rows, tiles_x, tiles, group: tw * nb * k })
    }

    fn flags(&self) -> Result<Vec<u32>, String> {
        let k = &self.tilings[self.cur];
        let mut f = vec![0u32; k.tiles];
        unsafe {
            ok((self.cl.clEnqueueReadBuffer)(self.q, k.changed[0], 1, 0, k.tiles * 4, f.as_mut_ptr() as _, 0, null(), null_mut()), "lecture")?;
        }
        Ok(f)
    }

    fn flags_later(&self) -> Result<Pending, String> {
        let k = &self.tilings[self.cur];
        let mut data = vec![0u32; k.tiles];
        let mut event = null_mut();
        unsafe {
            ok((self.cl.clEnqueueReadBuffer)(self.q, k.changed[0], 0, 0, k.tiles * 4, data.as_mut_ptr() as _, 0, null(), &mut event), "lecture")?;
            (self.cl.clFlush)(self.q);
            Ok(Pending { data, event, wait: self.cl.clWaitForEvents, release: self.cl.clReleaseEvent })
        }
    }

    /// Passe au pavage suivant, plus fin, en y reportant les tuiles actives.
    fn refine(&mut self, flags: &[u32]) -> Result<(), String> {
        let (a, b) = (&self.tilings[self.cur], &self.tilings[self.cur + 1]);
        let (aw, bw) = (a.tw - 2, b.tw - 2);
        let mut fine = vec![0u32; b.tiles];
        for (i, f) in fine.iter_mut().enumerate() {
            let (x, y) = (i % b.tiles_x * bw, i / b.tiles_x * b.rows);
            for ty in y / a.rows..=((y + b.rows).min(self.h) - 1) / a.rows {
                for tx in x / aw..=((x + bw).min(self.w) - 1) / aw {
                    if flags[ty * a.tiles_x + tx] != 0 {
                        *f = 31;
                    }
                }
            }
        }
        unsafe {
            ok((self.cl.clEnqueueWriteBuffer)(self.q, b.changed[0], 1, 0, b.tiles * 4, fine.as_ptr() as _, 0, null(), null_mut()), "envoi")?;
        }
        self.cur += 1;
        Ok(())
    }

    pub fn step(&mut self, gens: u64) -> Result<(), String> {
        self.passes(gens, false, false)?;
        unsafe { ok((self.cl.clFinish)(self.q), "attente") }
    }

    /// Met les passes en file sans attendre.
    /// `busy` : tout est actif, inutile de comparer avant la dernière passe.
    /// `warm` : la passe précédente était complète, ses indicateurs de changement sont valables.
    fn passes(&mut self, mut gens: u64, warm: bool, busy: bool) -> Result<(), String> {
        unsafe {
            let mut pass = 0u64;
            while gens > 0 {
                let t = gens.min(self.t) as u32;
                gens -= t as u64;
                let k = &self.tilings[self.cur];
                let force = (pass == 0 && !warm || (t as u64) < self.t || busy && gens > 0) as u32;
                for (n, i, b) in [(k.ker, 0, &self.buf[0]), (k.ker, 1, &self.buf[1]), (k.ker, 6, &k.list), (k.ker, 7, &k.changed[1]),
                    (k.pick, 0, &k.changed[0]), (k.pick, 1, &k.changed[1]), (k.pick, 2, &k.list)] {
                    ok((self.cl.clSetKernelArg)(n, i, 8, b as *const P as _), "argument")?;
                }
                for (n, i, v) in [(k.ker, 2, self.w as u32), (k.ker, 3, self.h as u32), (k.ker, 4, k.tiles_x as u32), (k.ker, 5, t), (k.ker, 8, force),
                    (k.pick, 3, self.h as u32), (k.pick, 4, k.tiles_x as u32), (k.pick, 5, force)] {
                    ok((self.cl.clSetKernelArg)(n, i, 4, &v as *const u32 as _), "argument")?;
                }
                ok((self.cl.clEnqueueFillBuffer)(self.q, k.list, &0u32 as *const u32 as _, 4, 0, 8, 0, null(), null_mut()), "liste")?;
                ok((self.cl.clEnqueueNDRangeKernel)(self.q, k.pick, 1, null(), &k.tiles, null(), 0, null(), null_mut()), "liste")?;
                // Assez de groupes pour remplir n'importe quelle carte ; chacun traite plusieurs tuiles.
                ok((self.cl.clEnqueueNDRangeKernel)(self.q, k.ker, 1, null(), &(k.tiles.min(4096) * k.group), &k.group, 0, null(), null_mut()), "calcul")?;
                (self.cl.clFlush)(self.q);
                self.buf.swap(0, 1);
                self.tilings[self.cur].changed.swap(0, 1);
                pass += 1;
                // Aucun écart sur deux passes : saut d'un nombre pair de passes complètes.
                if pass % 256 == 0 && gens > 2 * self.t {
                    if self.flags()?.iter().all(|&f| f == 0) {
                        gens %= 2 * self.t;
                    }
                }
            }
            Ok(())
        }
    }

    /// Générations par passe complète.
    pub fn pass(&self) -> u64 {
        self.t
    }
    /// Taille utile d'une tuile : (mots de 64 bits, lignes).
    pub fn tile_size(&self) -> (usize, usize) {
        let k = &self.tilings[self.cur];
        (k.tw / 2 - 1, k.rows)
    }

    /// Avance jusqu'à ce que peu de tuiles restent actives, ou jusqu'au bout.
    /// Rend les générations faites et, s'il en reste (multiple de `unit`), les tuiles ayant changé
    /// sur les deux dernières passes.
    pub fn settle(&mut self, gens: u64, unit: u64) -> Result<(u64, Option<Vec<u32>>), String> {
        // Nombre pair de passes CPU restantes : le résultat finit dans la grille principale.
        let mut done = gens % (2 * unit);
        self.step(done)?;
        let block = 2 * unit * if self.t == 30 { 1 } else { 2 };
        let mut before = f64::MAX;
        let mut round = 0;
        let mut busy = true;
        // Lecture en cours, en retard d'un bloc : la file du GPU ne se vide jamais, sinon un autre
        // programme prend la main à chaque contrôle.
        let mut late: Option<Pending> = None;
        while done < gens {
            let n = block.min(gens - done);
            self.passes(n, done > gens % (2 * unit), busy)?;
            done += n;
            if done < gens {
                let Some(seen) = late.replace(self.flags_later()?) else { continue };
                let flags = seen.wait()?;
                round += 1;
                let active = flags.iter().filter(|&&f| f != 0).count() as f64 / flags.len() as f64;
                let split = [if self.t == 30 { 0.97 } else { 0.99 }, 0.35, 0.0][self.cur];
                if active < split {
                    drop(late.take());
                    let flags = self.flags()?;
                    self.refine(&flags)?;
                    continue;
                }
                // Peu d'activité, ou activité faible qui ne baisse plus. Seuils mesurés.
                let few = if self.t == 30 { 1.0 / 256.0 } else { 1.0 / 4096.0 };
                busy = self.cur == 0 && active > 0.9999;
                let check = round % 16 == 0;
                if active <= few || check && active <= 1.0 / 32.0 && active > before * 0.95 {
                    drop(late.take());
                    return Ok((done, Some(self.flags()?)));
                }
                if check {
                    before = active;
                }
            }
        }
        Ok((done, None))
    }

    pub fn read(&self, g: &mut Grid) -> Result<(), String> {
        for (i, c) in g.cells.chunks_mut(1 << 25).enumerate() {
            unsafe {
                ok((self.cl.clEnqueueReadBuffer)(self.q, self.buf[0], 1, i << 28, c.len() * 8, c.as_mut_ptr() as _, 0, null(), null_mut()), "lecture")?;
            }
        }
        Ok(())
    }
}

/// Lecture asynchrone ; le tampon ne peut être ni lu ni libéré avant la fin du transfert.
struct Pending {
    data: Vec<u32>,
    event: P,
    wait: unsafe extern "system" fn(u32, *const P) -> i32,
    release: unsafe extern "system" fn(P) -> i32,
}
impl Pending {
    fn wait(mut self) -> Result<Vec<u32>, String> {
        ok(unsafe { (self.wait)(1, &self.event) }, "attente")?;
        Ok(std::mem::take(&mut self.data))
    }
}
impl Drop for Pending {
    fn drop(&mut self) {
        unsafe {
            (self.wait)(1, &self.event);
            (self.release)(self.event);
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            (self.cl.clReleaseMemObject)(self.buf[0]);
            (self.cl.clReleaseMemObject)(self.buf[1]);
            for k in &self.tilings {
                (self.cl.clReleaseMemObject)(k.changed[0]);
                (self.cl.clReleaseMemObject)(k.changed[1]);
                (self.cl.clReleaseMemObject)(k.list);
                (self.cl.clReleaseKernel)(k.pick);
                (self.cl.clReleaseKernel)(k.ker);
                (self.cl.clReleaseProgram)(k.prog);
            }
            (self.cl.clReleaseCommandQueue)(self.q);
            (self.cl.clReleaseContext)(self.ctx);
        }
    }
}
