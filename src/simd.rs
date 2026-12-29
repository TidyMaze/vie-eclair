//! Briques AVX2 communes : addition de bits en parallèle, règle B3/S23.
use std::arch::x86_64::*;

/// Somme de trois bits : (poids 1, poids 2).
#[inline]
#[target_feature(enable = "avx2")]
pub fn add3(a: __m256i, b: __m256i, c: __m256i) -> (__m256i, __m256i) {
    let x = _mm256_xor_si256(a, b);
    (
        _mm256_xor_si256(x, c),
        _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(x, c)),
    )
}

/// Nouvel état depuis les sommes horizontales des trois lignes (cellule centrale comprise).
/// Vivante si total == 3, ou si vivante et total == 4.
#[inline]
#[target_feature(enable = "avx2")]
pub fn life(
    a: (__m256i, __m256i),
    b: (__m256i, __m256i),
    c: (__m256i, __m256i),
    me: __m256i,
) -> __m256i {
    let (t0, c1) = add3(a.0, b.0, c.0);
    let (u0, u1) = add3(a.1, b.1, c.1);
    // Total = t0 + 2 * (c1 + u0 + 2 * u1), donc 3 ou 4 si et seulement si :
    // parité de (t0, u0, c1) paire et u1 != (t0 | c1).
    let odd = _mm256_xor_si256(_mm256_xor_si256(t0, u0), c1);
    let r = _mm256_xor_si256(u1, _mm256_or_si256(t0, c1));
    _mm256_andnot_si256(odd, _mm256_and_si256(r, _mm256_or_si256(me, t0)))
}
