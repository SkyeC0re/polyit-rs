use core::{
    ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Sub, SubAssign},
    slice,
};

use wide::{f32x8, f64x4, i16x16, i32x8, i64x4, u16x16, u32x8, u64x4};

pub trait SimdNumeric: Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> {
    const ZERO: Self;
    const ONE: Self;

    fn mul_add(self, m: Self, a: Self) -> Self {
        self.mul_add(m, a)
    }
}

pub trait Numeric:
    SimdNumeric
    + AddAssign
    + SubAssign
    + MulAssign
    + Div<Output = Self>
    + DivAssign
    + PartialEq
    + PartialOrd
{
}

impl<T> Numeric for T where
    T: SimdNumeric
        + AddAssign
        + SubAssign
        + MulAssign
        + Div<Output = Self>
        + DivAssign
        + PartialEq
        + PartialOrd
{
}

macro_rules! float_numeric_impl {
    ($($t:ty),*) => {
        $(
        impl SimdNumeric for $t {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;

            #[inline(always)]
            fn mul_add(self, m: Self, a: Self) -> Self {
                self.mul_add(m, a)
            }
        }
        )*
    };
}

float_numeric_impl!(f32, f64);

macro_rules! int_numeric_impl {
       ($($t:ty),*) => {
        $(
        impl SimdNumeric for $t {
            const ZERO: Self = 0;
            const ONE: Self = 1;

            #[inline(always)]
            fn mul_add(self, m: Self, a: Self) -> Self {
              self * m + a
            }
        }
        )*
    };
}

int_numeric_impl!(i16, i32, i64, u16, u32, u64);

macro_rules! wide_float_numeric_impl {
    ($($t:ty),*) => {
        $(
        impl SimdNumeric for $t {
            const ZERO: Self = <$t>::ZERO;
            const ONE: Self = <$t>::ONE;

            #[inline(always)]
            fn mul_add(self, m: Self, a: Self) -> Self {
                self.mul_add(m, a)
            }
        }
        )*
    };
}

wide_float_numeric_impl!(f32x8, f64x4);

macro_rules! wide_int_numeric_impl {
       ($($t:ty),*) => {
        $(
        impl SimdNumeric for $t {
            const ZERO: Self = <$t>::ZERO;
            const ONE: Self = <$t>::ONE;

            #[inline(always)]
            fn mul_add(self, m: Self, a: Self) -> Self {
              self * m + a
            }
        }
        )*
    };
}

wide_int_numeric_impl!(i16x16, i32x8, i64x4, u16x16, u32x8, u64x4);

pub trait Simd: SimdNumeric {
    const LANES: usize;
    type Element: Numeric;

    fn splat(v: Self::Element) -> Self;

    fn as_slice(&self) -> &[Self::Element];

    fn as_mut_slice(&mut self) -> &mut [Self::Element];

    fn reduce_add(self) -> Self::Element;
}

macro_rules! primitive_simd_impl {
    ($($t:ty),*) => {
        $(
        impl Simd for $t {
            const LANES: usize = 1;
            type Element = Self;

            #[inline(always)]
            fn splat(v: Self::Element) -> Self {
                v
            }

            #[inline(always)]
            fn as_slice(&self) -> &[$t] {
                unsafe { slice::from_raw_parts(self, 1) }
            }
            #[inline(always)]
            fn as_mut_slice(&mut self) -> &mut [$t] {
                unsafe { slice::from_raw_parts_mut(self, 1) }
            }

            #[inline(always)]
            fn reduce_add(self) -> Self {
               self
            }
        }
        )*
    };
}

primitive_simd_impl!(f32, f64, i16, i32, i64, u16, u32, u64);

macro_rules! wide_simd_impl {
     ( $( $elm:ty : $simdt:ty : $lanes:expr),* ) => {
        $(
        impl Simd for $simdt {
            const LANES: usize = $lanes;
            type Element = $elm;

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

wide_simd_impl![
    f64 : f64x4 : 4,
    f32 : f32x8 : 8,
    i16: i16x16 : 16,
    i32: i32x8: 8,
    i64: i64x4: 4,
    u16: u16x16: 16,
    u32: u32x8: 8,
    u64: u64x4: 4
];

pub trait SimdAble: Numeric + Simd<Element = Self> {
    type SimdT: Simd<Element = Self>;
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
