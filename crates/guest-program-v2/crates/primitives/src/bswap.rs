//! Big-endian 64-bit words, the byte order of EVM memory, code, keys and hashes.
//!
//! RV64IM has no byte-reverse instruction, and LLVM expands `u64::swap_bytes` there into one
//! shift, mask and OR per byte, about 23 instructions a word. With the `masked-bswap` feature a
//! swap is three stages instead, each moving halves of the stage's width past each other: the
//! two 32-bit halves, then the 16-bit halves of each, then the bytes of each, 13 instructions a
//! word. The two masks pass through an empty `asm!` first, so LLVM neither recognizes the stages
//! as a byte swap (and expands them back) nor folds the masks into the stages; a function
//! materializes each mask once, however many words it swaps.

/// `x` with its bytes reversed.
#[inline(always)]
pub fn swap64(x: u64) -> u64 {
    #[cfg(all(feature = "bswap-call", target_arch = "riscv64"))]
    {
        swap64_call(x)
    }
    #[cfg(all(
        feature = "masked-bswap",
        not(all(feature = "bswap-call", target_arch = "riscv64"))
    ))]
    {
        swap64_masked(
            x,
            opaque(0x00ff_00ff_00ff_00ff),
            opaque(0x0000_ffff_0000_ffff),
        )
    }
    #[cfg(not(any(
        feature = "masked-bswap",
        all(feature = "bswap-call", target_arch = "riscv64")
    )))]
    {
        x.swap_bytes()
    }
}

/// LambdaVM's byte-swap call (`ECALL -24`): `a0` in, `a0` out with its bytes reversed. The call
/// reads and writes no memory and no other register.
#[cfg(all(feature = "bswap-call", target_arch = "riscv64"))]
#[inline(always)]
fn swap64_call(x: u64) -> u64 {
    const BSWAP64_CALL: u64 = (-24i64) as u64;
    let mut value = x;
    // SAFETY: the call writes `a0` alone and touches no memory.
    unsafe {
        core::arch::asm!(
            "ecall",
            inout("a0") value,
            in("a7") BSWAP64_CALL,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    value
}

/// The big-endian word in `bytes`.
#[inline(always)]
pub fn from_be(bytes: [u8; 8]) -> u64 {
    swap64(u64::from_le_bytes(bytes))
}

/// `value`'s big-endian bytes.
#[inline(always)]
pub fn to_be(value: u64) -> [u8; 8] {
    swap64(value).to_le_bytes()
}

/// [`from_be`] for a limb of an EVM word in memory or calldata, which is often zero (lengths,
/// offsets, small integers and addresses leave most of a 256-bit word's four limbs zero). With
/// the `zero-limb-skip` feature a zero limb is returned as it is, its own reversal: one branch
/// instead of the swap's 13 instructions.
#[inline(always)]
pub fn from_be_sparse(bytes: [u8; 8]) -> u64 {
    let raw = u64::from_le_bytes(bytes);
    #[cfg(feature = "zero-limb-skip")]
    if raw == 0 {
        return 0;
    }
    swap64(raw)
}

/// [`to_be`] for a limb of an EVM word, as [`from_be_sparse`].
#[inline(always)]
pub fn to_be_sparse(value: u64) -> [u8; 8] {
    #[cfg(feature = "zero-limb-skip")]
    if value == 0 {
        return [0; 8];
    }
    swap64(value).to_le_bytes()
}

/// The three-stage swap over the byte mask `m8` and the 16-bit mask `m16`.
#[inline(always)]
#[cfg_attr(not(feature = "masked-bswap"), allow(dead_code))]
fn swap64_masked(x: u64, m8: u64, m16: u64) -> u64 {
    let x = x.rotate_left(32);
    let x = ((x & m16) << 16) | ((x >> 16) & m16);
    ((x & m8) << 8) | ((x >> 8) & m8)
}

/// `value`, which the compiler can no longer see as a constant.
#[inline(always)]
#[cfg_attr(not(feature = "masked-bswap"), allow(dead_code))]
fn opaque(#[allow(unused_mut)] mut value: u64) -> u64 {
    #[cfg(target_arch = "riscv64")]
    // SAFETY: an empty template; it only claims to read and write the register.
    unsafe {
        core::arch::asm!(
            "/* {0} */",
            inout(reg) value,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::U256;

    #[test]
    fn masked_swap_is_swap_bytes() {
        let mut x = 0x0123_4567_89ab_cdefu64;
        let random = core::iter::from_fn(|| {
            x = x.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(0x7f);
            Some(x)
        });
        let edges = [0, u64::MAX, 0x55aa_55aa_55aa_55aa, 0xaa55_aa55_aa55_aa55];
        for x in edges
            .into_iter()
            .chain((0..8).map(|byte| 0xff << (8 * byte)))
            .chain(random.take(1000))
        {
            assert_eq!(
                swap64_masked(x, 0x00ff_00ff_00ff_00ff, 0x0000_ffff_0000_ffff),
                x.swap_bytes()
            );
            assert_eq!(swap64(x), x.swap_bytes());
            assert_eq!(from_be(x.to_be_bytes()), x);
            assert_eq!(to_be(x), x.to_be_bytes());
            assert_eq!(from_be_sparse(x.to_be_bytes()), x);
            assert_eq!(to_be_sparse(x), x.to_be_bytes());
        }
    }

    #[test]
    fn u256_big_endian_conversion_matches_the_standard_byte_order() {
        let check = |bytes: [u8; 32]| {
            let word = U256(core::array::from_fn(|limb| {
                let start = 8 * (3 - limb);
                u64::from_be_bytes(bytes[start..start + 8].try_into().unwrap())
            }));
            assert_eq!(U256::from_be_bytes(&bytes), word, "{bytes:02x?}");
            assert_eq!(word.to_be_bytes(), bytes, "{word:?}");
        };
        check([0; 32]);
        check([0xff; 32]);
        for (even, odd) in [(0x55, 0xaa), (0xaa, 0x55)] {
            check(core::array::from_fn(|i| [even, odd][i % 2]));
        }
        for position in 0..32 {
            let mut bytes = [0; 32];
            bytes[position] = 0xff;
            check(bytes);
        }

        let mut state = 0xd1b5_4a32_d192_ed03u64;
        for _ in 0..1000 {
            check(core::array::from_fn(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 56) as u8
            }));
        }
    }
}
