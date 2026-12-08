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
    #[cfg(feature = "masked-bswap")]
    {
        swap64_masked(
            x,
            opaque(0x00ff_00ff_00ff_00ff),
            opaque(0x0000_ffff_0000_ffff),
        )
    }
    #[cfg(not(feature = "masked-bswap"))]
    {
        x.swap_bytes()
    }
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

    #[test]
    fn masked_swap_is_swap_bytes() {
        let mut x = 0x0123_4567_89ab_cdefu64;
        for _ in 0..1000 {
            assert_eq!(
                swap64_masked(x, 0x00ff_00ff_00ff_00ff, 0x0000_ffff_0000_ffff),
                x.swap_bytes()
            );
            assert_eq!(swap64(x), x.swap_bytes());
            assert_eq!(from_be(x.to_be_bytes()), x);
            assert_eq!(to_be(x), x.to_be_bytes());
            x = x.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(0x7f);
        }
    }
}
