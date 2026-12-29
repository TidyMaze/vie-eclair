// Tuile de 32 mots x R lignes en mémoire locale, T générations par passe.
// Chaque work-item garde en registres une colonne de BR lignes d'un mot.
#define BR (R / NB)
#define MAJ(a, b, c) bitselect((a), (c), (a) ^ (b))

// Total t0 + 2 * (k1 + u0 + 2 * u1) des 9 cellules ; vivante si total 3, ou total 4 et déjà vivante.
#define RULE(me, s0, s1) { \
        uint t0 = x0 ^ (s0), k1 = bitselect(b0, (s0), x0); \
        uint u0 = x1 ^ (s1), u1 = bitselect(b1, (s1), x1); \
        me = ((me) | t0) & (u1 ^ (t0 | k1)) & ~(t0 ^ u0 ^ k1); }

// Liste des tuiles à recalculer : list[0] leur nombre, list[1] la prochaine à prendre, puis les numéros.
// Une tuile dont les alentours sont identiques à il y a deux passes est omise : dst est déjà bon.
__kernel void pick(__global const uint *restrict was, __global uint *restrict now,
                   __global uint *restrict list, uint h, uint tiles_x, uint force) {
    const uint tile = get_global_id(0), ty = tile / tiles_x * (R - 2 * HALO);
    if (!force) {
        const uint bh = R - 2 * HALO, cx = tile % tiles_x, cy = tile / tiles_x;
        const uint xl = (cx ? cx : tiles_x) - 1, xr = cx + 1 < tiles_x ? cx + 1 : 0;
// Bits de `was` : 1 changement, 2/4 dans le mot de gauche/droite, 8/16 dans les HALO lignes du haut/bas.
// Une voisine ne compte que si le bord qui nous touche a changé.
#define HAS(k, x, m) ((was[(k) * tiles_x + (x)] & (m)) == (m))
        uint any = was[tile] | HAS(cy, xl, 4) | HAS(cy, xr, 2);
#if HALO
        const uint e = min(ty + bh, h);
        // Deux rangées par côté : la dernière peut être plus basse que HALO.
        const uint u1 = (ty + h - 1) % h / bh, u2 = (ty + h - HALO) % h / bh;
        const uint v1 = e % h / bh, v2 = (e + HALO - 1) % h / bh;
#define SIDE(k, m) (HAS(k, cx, m) | HAS(k, xl, (m) | 4) | HAS(k, xr, (m) | 2))
        any |= SIDE(u1, 16) | SIDE(u2, 16) | SIDE(v1, 8) | SIDE(v2, 8);
#endif
        if (!any) {
            now[tile] = 0;
            return;
        }
    }
    list[2 + atomic_inc(&list[0])] = tile;
}

// Chaque groupe prend des tuiles dans la liste jusqu'à l'épuiser.
// Il en mène K de front quand elles sont petites, pour remplir une vague de 32 éléments.
__attribute__((reqd_work_group_size(TW * NB * K, 1, 1)))
__kernel void life(__global const uint *restrict src, __global uint *restrict dst,
                   uint w, uint h, uint tiles_x, uint gens,
                   __global uint *restrict list, __global uint *restrict now, uint force) {
    __local uint lds[2][R][TW * K];
    const uint sub = get_local_id(0) / (TW * NB), id = get_local_id(0) % (TW * NB), o = sub * TW, col = id % TW, band = id / TW, top = band * BR;
    for (;;) {
    if (id == 0) lds[0][0][o] = atomic_inc(&list[1]);
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint rank = lds[0][0][o], count = list[0];
    uint least = rank;
    for (uint k = 0; k < K; k++) least = min(least, lds[0][0][k * TW]);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (least >= count) break;
    const bool idle = rank >= count; // plus de tuile pour lui, mais il suit les barrières
    const uint tile = idle ? 0 : list[2 + rank];
    const uint tx = tile % tiles_x * (TW - 2), ty = tile / tiles_x * (R - 2 * HALO);
    const uint gx = (tx + col + w * 2 - 1) % w;
    const uint cl_ = o + ((col - 1) & (TW - 1)), cr = o + ((col + 1) & (TW - 1));
    uint b[BR];
    // Un seul modulo, puis une adresse qui avance ligne à ligne en bouclant.
    uint line = (ty + top + h * HALO - HALO) % h, at = line * w + gx;
    __attribute__((opencl_unroll_hint(BR)))
    for (uint r = 0; r < BR; r++) {
        b[r] = src[at];
        line++;
        at += w;
        if (line == h) { line = 0; at = gx; }
        lds[0][top + r][o + col] = b[r];
    }
    for (uint g = 0; g < gens; g++) {
        barrier(CLK_LOCAL_MEM_FENCE);
        __local uint(*L)[TW * K] = lds[g & 1], (*M)[TW * K] = lds[~g & 1];
        uint a0, a1, b0, b1, c0, c1;
#define SUM(row, c, s0, s1) { \
            uint l = L[row][cl_], r_ = L[row][cr], m = (c); \
            l = (m << 1) | (l >> 31); r_ = (m >> 1) | (r_ << 31); \
            s0 = l ^ m ^ r_; s1 = MAJ(l, m, r_); }
        uint up = (top - 1) & (R - 1), dn = (top + BR) & (R - 1);
        SUM(up, L[up][o + col], a0, a1)
        SUM(top, b[0], b0, b1)
        __attribute__((opencl_unroll_hint(BR)))
        for (uint r = 0; r < BR; r += 2) {
            // Deux lignes à la fois : leurs sommes communes b + c ne sont calculées qu'une fois.
            uint d0, d1;
            SUM(top + r + 1, b[r + 1], c0, c1)
            if (r + 2 < BR) SUM(top + r + 2, b[r + 2], d0, d1)
            else SUM(dn, L[dn][o + col], d0, d1)
            const uint x0 = b0 ^ c0, x1 = b1 ^ c1;
            RULE(b[r], a0, a1)
            RULE(b[r + 1], d0, d1)
            M[top + r][o + col] = b[r];
            M[top + r + 1][o + col] = b[r + 1];
            a0 = c0; a1 = c1; b0 = d0; b1 = d1;
        }
    }
    uint diff = 0;
    if (!idle && col >= 1 && col <= TW - 2 && tx + col - 1 < w) {
        __attribute__((opencl_unroll_hint(BR)))
        for (uint r = 0; r < BR; r++) {
            uint y = top + r;
            if (y >= HALO && y < R - HALO && ty + y - HALO < h) {
                __global uint *d = dst + (ty + y - HALO) * w + tx + col - 1;
                if (!force && (b[r] ^ *d)) {
                    diff |= 1;
#if HALO
                    if (y < 2 * HALO) diff |= 8;
                    if (y >= R - 2 * HALO) diff |= 16;
#endif
                }
                *d = b[r];
            }
        }
    }
    // La mémoire locale est pleine (32 Kio) : le tampon d'échange sert aussi à la réduction.
    __local uint *changed = &lds[0][0][o];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (id == 0) *changed = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (diff) {
        if (col == 1) diff |= 2;
        if (col == TW - 2 || tx + col == w) diff |= 4;
#if HALO
        if (ty + R - 2 * HALO > h) diff |= 24; // rangée incomplète
#endif
        atomic_or(changed, diff);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (id == 0 && !idle) now[tile] = *changed | (force ? 31 : 0);
    }
}
