use core::{
    num::NonZeroUsize,
    ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign},
    slice,
};

use num_traits::{ConstOne, ConstZero, Float, NumAssignOps, NumOps};
use wide::{f32x8, f64x4, i16x16, i32x8, i64x4, u16x16, u32x8, u64x4};

pub trait SimdNumeric: Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> {
    const ZERO: Self;
    const ONE: Self;
    const LANES: NonZeroUsize;

    type Element;

    fn splat(v: Self::Element) -> Self;

    fn as_slice(&self) -> &[Self::Element];

    fn as_mut_slice(&mut self) -> &mut [Self::Element];

    fn mul_add(self, m: Self, a: Self) -> Self {
        self.mul_add(m, a)
    }

    fn reduce_add(self) -> Self::Element;
}

pub trait SimdFloat: SimdNumeric + Neg {
    fn cos(self) -> Self;
}

macro_rules! wide_float_numeric_impl {
   ( $( $elm:ty : $simdt:ty : $lanes:expr),* ) => {
        $(
        impl SimdNumeric for $simdt {
            const ZERO: Self = <$simdt>::ZERO;
            const ONE: Self = <$simdt>::ONE;
            const LANES: NonZeroUsize = NonZeroUsize::new($lanes).unwrap();
            type Element = $elm;

            #[inline(always)]
            fn mul_add(self, m: Self, a: Self) -> Self {
                self.mul_add(m, a)
            }

            #[inline(always)]
            fn splat(v: Self::Element) -> Self {
                Self::splat(v)
            }

            #[inline(always)]
            fn as_slice(&self) -> &[$elm] {
                self.as_array_ref()
            }

            #[inline(always)]
            fn as_mut_slice(&mut self) -> &mut [$elm] {
                self.as_array_mut()
            }

            #[inline(always)]
            fn reduce_add(self) -> Self::Element {
                let arr = self .to_array();
                let mut sum = arr[0];
                for i in 1..$lanes {
                    sum += arr[i]
                }
                sum
            }
        }
        )*
    };
}

wide_float_numeric_impl![
    f64 : f64x4 : 4,
    f32 : f32x8 : 8
];

macro_rules! wide_int_numeric_impl {
     ( $( $elm:ty : $simdt:ty : $lanes:expr),* ) => {
        $(
        impl SimdNumeric for $simdt {
            const ZERO: Self = <$simdt>::ZERO;
            const ONE: Self = <$simdt>::ONE;
            const LANES: NonZeroUsize = NonZeroUsize::new($lanes).unwrap();
            type Element = $elm;

            #[inline(always)]
            fn mul_add(self, m: Self, a: Self) -> Self {
                self * m + a
            }

            #[inline(always)]
            fn splat(v: Self::Element) -> Self {
                Self::splat(v)
            }

            #[inline(always)]
            fn as_slice(&self) -> &[$elm] {
                self.as_array_ref()
            }

            #[inline(always)]
            fn as_mut_slice(&mut self) -> &mut [$elm] {
                self.as_array_mut()
            }

            #[inline(always)]
            fn reduce_add(self) -> Self::Element {
                let arr = self .to_array();
                let mut sum = arr[0];
                for i in 1..$lanes {
                    sum += arr[i]
                }
                sum
            }
        }
        )*
    };
}

wide_int_numeric_impl![
    i16: i16x16 : 16,
    i32: i32x8: 8,
    i64: i64x4: 4,
    u16: u16x16: 16,
    u32: u32x8: 8,
    u64: u64x4: 4
];

pub trait SimdAble: Copy + NumOps + NumAssignOps + ConstZero + ConstOne {
    type SimdT: SimdNumeric<Element = Self>;
}

macro_rules! wide_simd_able_impl {
     ( $( $elm:ty : $simdt:ty),* ) => {
        $(
        impl SimdAble for $elm {
           type SimdT = $simdt;
        }
        )*
    };
}

wide_simd_able_impl![
    f32 : f32x8,
    f64 : f64x4,
    i16: i16x16,
    i32: i32x8,
    i64: i64x4,
    u16: u16x16,
    u32: u32x8,
    u64: u64x4
];

pub(crate) fn fine_coarse_fold<
    I: Iterator,
    FA,
    FF: FnMut(usize, &mut FA, I::Item),
    CA,
    CF: FnMut(NonZeroUsize, &mut CA, &mut FA),
>(
    iter: I,
    chunk_size: NonZeroUsize,
    mut fine_aggregrate: FA,
    mut fine_fold: FF,
    mut coarse_aggregate: CA,
    mut coarse_fold: CF,
) -> CA {
    let mut i = 0;
    for item in iter {
        fine_fold(i, &mut fine_aggregrate, item);

        if i == chunk_size.get() - 1 {
            coarse_fold(i, &mut coarse_aggregate, &mut fine_aggregrate);
            i = 0;
        } else {
            i += 1;
        }
    }

    if let Some(i) = NonZeroUsize::new(i) {
        coarse_fold(i, &mut coarse_aggregate, &mut fine_aggregrate);
    }

    coarse_aggregate
}
