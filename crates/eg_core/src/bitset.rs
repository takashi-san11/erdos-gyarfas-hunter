//! Fixed-width 256-bit set for zero-allocation graph operations up to n = 256 vertices.

/// Stack-allocated 256-bit bitset backed by `[u64; 4]`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct BitSet256(pub [u64; 4]);

impl BitSet256 {
    /// Returns an empty bitset.
    #[inline(always)]
    pub const fn empty() -> Self {
        Self([0; 4])
    }

    /// Returns a bitset containing only vertex `v` (`0 <= v < 256`).
    #[inline(always)]
    pub const fn singleton(v: usize) -> Self {
        let mut words = [0u64; 4];
        words[v >> 6] = 1u64 << (v & 63);
        Self(words)
    }

    /// Sets bit `v`.
    #[inline(always)]
    pub fn set(&mut self, v: usize) {
        debug_assert!(v < 256);
        // SAFETY: callers maintain v < 256 => (v >> 6) < 4.
        unsafe {
            *self.0.get_unchecked_mut(v >> 6) |= 1u64 << (v & 63);
        }
    }

    /// Returns a copy of `self` with bit `v` set.
    #[inline(always)]
    pub fn with_set(mut self, v: usize) -> Self {
        self.set(v);
        self
    }

    /// Clears bit `v`.
    #[inline(always)]
    pub fn clear(&mut self, v: usize) {
        debug_assert!(v < 256);
        unsafe {
            *self.0.get_unchecked_mut(v >> 6) &= !(1u64 << (v & 63));
        }
    }

    /// Returns `true` iff bit `v` is set.
    #[inline(always)]
    pub fn contains(&self, v: usize) -> bool {
        debug_assert!(v < 256);
        unsafe { (*self.0.get_unchecked(v >> 6) & (1u64 << (v & 63))) != 0 }
    }

    /// Returns `true` iff `self` and `other` share at least one set bit.
    #[inline(always)]
    pub fn intersects(&self, other: &Self) -> bool {
        ((self.0[0] & other.0[0])
            | (self.0[1] & other.0[1])
            | (self.0[2] & other.0[2])
            | (self.0[3] & other.0[3]))
            != 0
    }

    /// Returns the bitwise union (`self | other`).
    #[inline(always)]
    pub fn union(&self, other: &Self) -> Self {
        Self([
            self.0[0] | other.0[0],
            self.0[1] | other.0[1],
            self.0[2] | other.0[2],
            self.0[3] | other.0[3],
        ])
    }

    /// Returns the bitwise intersection (`self & other`).
    #[inline(always)]
    pub fn intersection(&self, other: &Self) -> Self {
        Self([
            self.0[0] & other.0[0],
            self.0[1] & other.0[1],
            self.0[2] & other.0[2],
            self.0[3] & other.0[3],
        ])
    }

    /// Returns the bitwise difference (`self & !other`).
    #[inline(always)]
    pub fn difference(&self, other: &Self) -> Self {
        Self([
            self.0[0] & !other.0[0],
            self.0[1] & !other.0[1],
            self.0[2] & !other.0[2],
            self.0[3] & !other.0[3],
        ])
    }

    /// Returns the number of set bits.
    #[inline(always)]
    pub fn count_ones(&self) -> u32 {
        self.0[0].count_ones()
            + self.0[1].count_ones()
            + self.0[2].count_ones()
            + self.0[3].count_ones()
    }

    /// Returns `true` iff no bits are set.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bitset_basic_ops() {
        let mut a = BitSet256::empty();
        assert!(a.is_empty());
        assert_eq!(a.count_ones(), 0);

        for &v in &[0usize, 1, 63, 64, 127, 128, 191, 192, 255] {
            a.set(v);
            assert!(a.contains(v));
        }
        assert_eq!(a.count_ones(), 9);
        assert!(!a.is_empty());

        a.clear(64);
        assert!(!a.contains(64));
        assert_eq!(a.count_ones(), 8);

        let mut b = BitSet256::empty();
        b.set(64);
        b.set(200);
        assert!(!a.intersects(&b));

        b.set(255);
        assert!(a.intersects(&b));

        let u = a.union(&b);
        assert_eq!(u.count_ones(), 10);
        assert!(u.contains(200));
        assert!(u.contains(64));
        assert!(u.contains(255));

        let inter = a.intersection(&b);
        assert_eq!(inter.count_ones(), 1);
        assert!(inter.contains(255));
    }
}
