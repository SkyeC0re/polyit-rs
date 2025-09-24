//! # poly_it
//! A no-std library for manipulating polynomials with slice support and minimal allocation (or no allocation).
//!
//! At the end of the day the classical representation method for the polynomial is
//! its coefficients and this library leverages this by means of slices.
//! Take this example case:
//! ```
//! extern crate poly_it;
//! use poly_it::Polynomial;
//!
//! pub fn main() {
//!     let p1 = Polynomial::new(vec![1, 2, 3]);
//!     let p2 = Polynomial::new(vec![3, 2, 1]);
//!     let arr = [1, 2];
//!     let vec = vec![1, 2, 3];
//!
//!     assert_eq!(
//!         format!("{}", p2 - &p1),
//!         "2 + -2x^2"
//!     );
//!
//!     assert_eq!(
//!         format!("{}", p1.clone() + arr.as_slice()),
//!         "2 + 4x + 3x^2"
//!     );
//!
//!     assert_eq!(
//!         format!("{}", p1 * vec.as_slice()),
//!         "1 + 4x + 10x^2 + 12x^3 + 9x^4"
//!     );
//! }
//! ```
//!
//! This example illustrates several things:
//! 1. Binary operations with slices.
//! 2. Using operations with owned or referenced polynomials.
//! 3. That `+ -` is possibly heretical.
//!
//! As to the third point, this has to do with future proofing in cases where the underlying numerical type
//! might not have ordering, but for the second point, see below for a quick summary as to the how and the why.
//!
//! ## Minimal Allocation
//!
//! This crate attempts to minimize allocations by reusing the underlying allocated space of the polynomials when an
//! owned [Polynomial](struct@Polynomial) is passed to a unary or binary operation. If more than one owned polynomial is passed,
//! as would be the case with:
//! ```ignore
//! let x = Polynomial::new(vec![1, 2, 3]) * Polynomial::new(vec![3, 2, 1]);
//! ```
//! the polynomial whose data vector has the highest capacity will be selected. If a new allocation is desired, use
//! references.
//!
//! ## Stack Storage
//!
//! By default this crate has the `alloc` feature enabled and sets the default storage mechanism for [`Polynomial`](struct@Polynomial)
//! to `Vec`. It is however possible to have array backing for a polynomial with the `tinyvec` feature:
//! ```ignore
//! extern crate poly_it;
//! use poly_it::{Polynomial, storage::tinyvec::ArrayVec};
//!
//!
//! pub fn main() {
//!     let p1 = Polynomial::new(ArrayVec::from([1, 2, 3]));
//! }
//!```
//!
//! ## Polynomial Division
//!
//! Polynomial division is defined similar to polynomial long division, in the sense that for two polynomials $A$ and $B$, $A / B$
//! produces a quotient $Q$ and a remainder $R$ such that:
//! $$
//! A \approx BQ + R
//! $$
//! up to the precision of the underlying numeric type (integer types can be seen as infinitely precise as their results
//! conform to their mathematical closures i.e. 5 + 6 is exactly 11 and no precision loss occurs).
//!
//! A notable consequence of this is that $R$ may be of the same degree as $A$, even if $B$ has a degree greater than 0.
//! As an example case, consider the division $(-10x + 1) / (7x + 2)$ for the 32 bit integer type.
//! This will produce $Q = -1$ and $R = -3x + 3$.
#![no_std]
#![warn(bad_style)]
#![warn(missing_docs)]
#![warn(trivial_casts)]
#![warn(trivial_numeric_casts)]
#![warn(unused)]
#![warn(unused_extern_crates)]
#![warn(unused_import_braces)]
#![warn(unused_qualifications)]
#![warn(unused_results)]

pub mod simd;
pub mod storage;

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::fmt::{Debug, Display};
use core::iter::repeat;
use core::marker::PhantomData;
use core::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub};
use core::{fmt, mem};
use num_traits::ops::mul_add;
use num_traits::{Float, FloatConst, FromPrimitive, One, Zero};
use simba::simd::SimdValue;
use simba::simd::{PrimitiveSimdValue, SimdComplexField};
use wide::f64x4;

pub use num_traits;
use storage::{Storage, StorageProvider};

use crate::simd::{Numeric, Simd, SimdAble, SimdNumeric};

/// A polynomial.
#[cfg(feature = "alloc")]
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Polynomial<T, S: Storage<T> = Vec<T>> {
    data: S,
    _type: PhantomData<T>,
}

/// A polynomial.
#[cfg(not(feature = "alloc"))]
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Polynomial<T, S: Storage<T>> {
    data: S,
    _type: PhantomData<T>,
}

impl<T, S> Debug for Polynomial<T, S>
where
    T: Debug,
    S: Storage<T>,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Polynomial")
            .field("data", &self.data.as_slice())
            .finish()
    }
}

impl<T, S1, S2> PartialEq<Polynomial<T, S2>> for Polynomial<T, S1>
where
    T: PartialEq + Zero,
    S1: Storage<T>,
    S2: Storage<T>,
{
    fn eq(&self, other: &Polynomial<T, S2>) -> bool {
        let mut short = self.coeffs();
        let mut long = other.coeffs();

        if short.len() > long.len() {
            mem::swap(&mut short, &mut long);
        }
        let zero = T::zero();
        short
            .into_iter()
            .chain(repeat(&zero))
            .zip(long.into_iter())
            .all(|(a, b)| a == b)
    }
}

impl<T: SimdAble, S: Storage<T>> Polynomial<T, S> {
    /// Creates a new `Polynomial` from a storage of coefficients and automatically
    /// trims all trailing zeroes from the data.
    ///
    /// # Examples
    ///
    /// ```
    /// use poly_it::Polynomial;
    /// let poly = Polynomial::new(vec![1., 2., 3., 0.]);
    /// assert_eq!("1.00 + 2.00x + 3.00x^2", format!("{:.2}", poly));
    /// ```
    #[inline(always)]
    pub fn new(data: S) -> Self {
        let mut p = Self {
            data,
            _type: PhantomData,
        };
        p.trim();
        p
    }
    /// Creates a new `Polynomial` from a storage of coefficients.
    ///
    /// # Examples
    ///
    /// ```
    /// use poly_it::Polynomial;
    /// let poly = Polynomial::new_no_trim(vec![1, 2, 3, 0]);
    /// assert_eq!("Polynomial { data: [1, 2, 3, 0] }", format!("{:?}", poly));
    /// ```
    #[inline(always)]
    pub fn new_no_trim(data: S) -> Self {
        Self {
            data,
            _type: PhantomData,
        }
    }

    /// Trims all trailing zeros from the polynomial's coefficients.
    /// # Examples
    ///
    /// ```
    /// use poly_it::Polynomial;
    /// let mut poly = Polynomial::new(vec![1, 0, -1]) + Polynomial::new(vec![0, 0, 1]);
    /// poly.trim();
    /// assert_eq!(poly.coeffs(), &[1]);
    /// ```
    #[inline(always)]
    pub fn trim(&mut self) {
        while let Some(true) = self.data.as_slice().last().map(|v| *v == T::ZERO) {
            let _ = self.data.pop();
        }
    }
}

impl<T, S: Storage<T>> Polynomial<T, S> {
    /// Get an immutable reference to the polynomial's coefficients.
    #[inline(always)]
    pub fn coeffs(&self) -> &[T] {
        self.data.as_slice()
    }

    /// Get a mutable reference to the polynomial's coefficients.
    #[inline(always)]
    pub fn coeffs_mut(&mut self) -> &mut [T] {
        self.data.as_mut_slice()
    }
}

impl<T, S> Display for Polynomial<T, S>
where
    T: Display + Zero,
    S: Storage<T>,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut previous_nonzero_term = false;
        for (i, ci) in self.data.as_slice().into_iter().enumerate() {
            if ci.is_zero() {
                continue;
            }
            if i == 0 {
                ci.fmt(f)?;
            } else {
                if previous_nonzero_term {
                    f.write_str(" + ")?;
                }
                ci.fmt(f)?;
                f.write_str("x")?;
                if i > 1 {
                    f.write_fmt(format_args!("^{}", i))?;
                }
            }
            previous_nonzero_term = true;
        }
        if !previous_nonzero_term {
            T::zero().fmt(f)?;
        }

        Ok(())
    }
}

impl<T, S> Polynomial<T, S>
where
    T: Zero + One + Mul<T, Output = T> + Clone,
    S: Storage<T> + Clone,
{
    /// Computes the derivative in place.
    pub fn deriv_mut(&mut self) {
        let data = self.data.as_mut_slice();
        let mut i = 1;
        let mut carry = T::zero();
        while i < data.len() {
            carry = carry + T::one();
            // Safety: `i` is larger than 1 and smaller than the amount of coefficients.
            unsafe {
                *data.get_unchecked_mut(i - 1) = carry.clone() * data.get_unchecked(i).clone();
            }
            i += 1;
        }

        let _ = self.data.pop();
    }

    /// Computes the derivate.
    #[inline]
    pub fn deriv(&self) -> Self {
        let mut ret = self.clone();
        ret.deriv_mut();
        ret
    }
}

impl<T, S> Polynomial<T, S>
where
    T: Zero + One + Div<T, Output = T> + Clone,
    S: Storage<T> + Clone,
{
    /// Computes the antiderivative at $C = 0$ in place.
    pub fn antideriv_mut(&mut self) {
        if self.data.len() == 0 {
            return;
        }
        self.data.push(T::zero());
        let data = self.data.as_mut_slice();

        let mut i = 1;
        let mut carry = T::zero();
        let mut c_im1 = T::zero();
        // Safety: `self` contains at least one coefficient.
        mem::swap(&mut c_im1, unsafe { data.get_unchecked_mut(0) });
        while i < data.len() {
            carry = carry + T::one();
            // Safety: `i` never exceeds the number of coefficients in `self`.
            let c_i_prime = unsafe { data.get_unchecked_mut(i) };

            mem::swap(&mut c_im1, c_i_prime);
            *c_i_prime = c_i_prime.clone() / carry.clone();

            i += 1;
        }
    }

    /// Computes the antiderivative at $C = 0$.
    #[inline]
    pub fn antideriv(&self) -> Self {
        let mut ret = self.clone();
        ret.antideriv_mut();
        ret
    }
}

impl<S> Polynomial<f64, S>
where
    S: Storage<f64> + Clone,
{
    /// Adapted from [least_squares_fit](fn@Polynomial::least_squares_fit) to allow for non-uniform fitting weights.
    /// Generates the polynomial $P(x)$ of highest degree smaller than or equal to degree `deg`
    /// that uniquely fits a number of points `N` in a least squares sense which minimizes:
    /// $$\sum_{i=1}^N w_i \left[P(x_i) - y_i\right]^2$$
    /// when $W = \sum_{i=1}^N w_i$ is positive. If $W$ is negative it will instead maximize the above value.
    /// No solution exists if $W = 0$.
    ///
    /// Returns `None` if not even a constant polynomial fit is possible (i.e. if $\sum_{i=1}^N w_i = 0$).
    ///
    /// # Warning
    ///
    /// Although this function does not explicitly prohibit integer types from being used, doing so is discouraged as
    /// the likelyhood of incorrect results are high.
    ///
    /// # Examples
    ///
    /// ```
    /// use poly_it::Polynomial;
    /// // Noisy second degree polynomial data weighted inversly by its deviation
    /// let xyws: Vec<(f64, f64, f64)> = (0..100).map(|x| {
    ///     let xf = x as f64;
    ///     return (xf, 1. + 2. * xf + 3. * xf * xf + xf.sin(), 1.0 - xf.sin().abs())
    /// }).collect();
    /// let poly = Polynomial::<f64>::least_squares_fit_weighted(
    ///     2,
    ///     xyws.iter().copied()
    ///     ).unwrap();
    /// println!("{:.3}", poly);
    /// ```
    pub fn least_squares_fit_weighted_f64(
        mut deg: usize,
        samples: impl Iterator<Item = (f64, f64, f64)> + Clone,
    ) -> Option<Self> {
        let mut xv = f64x4::ZERO;
        let mut yv = f64x4::ZERO;
        let mut wv = f64x4::ZERO;

        let (mut d_0, gamma_0, mut b_0, data_len) = {
            let mut d_0 = f64x4::ZERO;
            let mut gamma_0 = f64x4::ZERO;
            let mut b_0 = f64x4::ZERO;
            let mut data_len = 0;
            let mut i = 0;

            for (xi, yi, wi) in samples.clone() {
                unsafe {
                    *xv.as_array_mut().get_unchecked_mut(i) = xi;
                    *yv.as_array_mut().get_unchecked_mut(i) = yi;
                    *wv.as_array_mut().get_unchecked_mut(i) = wi;
                }

                data_len += 1;
                i += 1;
                if i == 4 {
                    d_0 = f64x4::mul_add(wv, yv, d_0);
                    gamma_0 += &wv;
                    b_0 = f64x4::mul_add(wv, xv, b_0);
                    xv = f64x4::ZERO;
                    yv = f64x4::ZERO;
                    wv = f64x4::ZERO;
                    i = 0;
                };
            }

            if i != 0 {
                d_0 = f64x4::mul_add(wv, yv, d_0);
                gamma_0 += &wv;
                b_0 = f64x4::mul_add(wv, xv, b_0);
                xv = f64x4::ZERO;
                yv = f64x4::ZERO;
                wv = f64x4::ZERO;
            }

            (
                d_0.to_array().iter().sum::<f64>(),
                gamma_0.to_array().iter().sum::<f64>(),
                b_0.to_array().iter().sum::<f64>(),
                data_len,
            )
        };

        if gamma_0.is_zero() {
            return None;
        }
        // Impossible for `data_len` to be zero at this stage.
        deg = deg.min(data_len - 1);

        b_0 = b_0 / gamma_0.clone();
        d_0 = d_0 / gamma_0.clone();

        let mut p_data = S::Provider::new().storage_with_capacity(deg + 1);

        if deg == 0 {
            p_data.push(d_0);
            return Some(Polynomial::new(p_data));
        }

        for _ in 0..(deg + 1) {
            p_data.push(0.0);
        }
        let mut p_km1 = p_data.clone();
        let mut p_km1 = p_km1.as_mut_slice();
        let mut p_k = p_data.clone();
        let mut p_k = p_k.as_mut_slice();
        let p_data_slice = p_data.as_mut_slice();
        p_data_slice[0] = d_0;
        // Safety: `p_data` has `deg + 1` elements.
        *unsafe { p_k.get_unchecked_mut(0) } = 1.0;

        let mut gamma_k = gamma_0;
        let mut b_k = b_0;
        let mut minus_c_k = 0.0;
        let mut kp1 = 1;

        loop {
            // Overwrite $p_{k-1}$ with $p_{k+1}$
            for i in 0..kp1 {
                // Safety: `kp1 <= deg + 1`.
                let p_km1i = unsafe { p_km1.get_unchecked_mut(i) };
                *p_km1i = minus_c_k.clone() * p_km1i.clone()
                    - b_k.clone() * unsafe { p_k.get_unchecked(i) }.clone();
            }

            for im1 in 0..kp1 {
                // Safety: `kp1 <= deg`.
                let p_km1i = unsafe { p_km1.get_unchecked_mut(im1 + 1) };
                *p_km1i = p_km1i.clone() + unsafe { p_k.get_unchecked(im1) }.clone();
            }

            let (mut d_kp1, gamma_kp1, mut b_kp1) =
                samples
                    .clone()
                    .fold((0.0, 0.0, 0.0), |mut acc, (xi, yi, wi)| {
                        // Safety: `kp1 <= deg`.
                        let px = eval_slice_horner(
                            unsafe { p_km1.get_unchecked(0..(kp1 + 1)) },
                            xi.clone(),
                        );
                        let wipx = wi * px.clone();
                        acc.0 = acc.0 + yi * wipx.clone();

                        let wipxpx = wipx * px;
                        acc.1 = acc.1 + wipxpx.clone();
                        acc.2 = acc.2 + xi * wipxpx;

                        acc
                    });

            if gamma_kp1.is_zero() {
                break;
            }

            d_kp1 = d_kp1 / gamma_kp1.clone();

            for i in 0..(kp1 + 1) {
                // Safety: `kp1 <= deg`.
                let pi = unsafe { p_data_slice.get_unchecked_mut(i) };
                *pi = pi.clone() + d_kp1.clone() * unsafe { p_km1.get_unchecked(i) }.clone();
            }

            if kp1 == deg {
                break;
            }

            // Delay the remaining work left for $b_{k+1}$ until it is certain to be needed.
            b_kp1 = b_kp1 / gamma_kp1.clone();

            kp1 += 1;
            b_k = b_kp1;
            minus_c_k = -(gamma_kp1.clone() / gamma_k);
            gamma_k = gamma_kp1;

            // Reorient the offsets
            mem::swap(&mut p_k, &mut p_km1);
        }
        let mut p = Polynomial::new(p_data);
        p.trim();
        Some(p)
    }
}

impl<T, S> Polynomial<T, S>
where
    T: SimdAble + Neg<Output = T>,
    S: Storage<T> + Clone,
{
    /// Generates a polynomial $P(x)$ of highest degree smaller than of equal to degree `deg` that fits a number of points `N`
    /// in a least squares sense which minimizes:
    /// $$\sum_{i=1}^N\left[P(x_i) - y_i\right]^2$$
    ///
    /// Returns `None` if not even a constant polynomial fit is possible (i.e. if the iterator is empty).
    ///
    /// # Warning
    ///
    /// Although this function does not explicitly prohibit integer types from being used, doing so is discouraged as
    /// the likelyhood of incorrect results are high.
    ///
    /// Based on:
    /// [P. A. Gorry, General least-squares smoothing and differentiation by the convolution (Savitzky-Golay) method, Anal. Chem., vol. 62, no. 6, pp. 570-573, Mar. 1990.](https://pubs.acs.org/doi/10.1021/ac00205a007)
    ///
    /// # Examples
    ///
    /// ```
    /// use poly_it::Polynomial;
    /// // Noisy second degree polynomial data
    /// let xys: Vec<(f64, f64)> = (0..100).into_iter().map(|x| {
    ///     let xf = x as f64;
    ///     (xf, 1. + 2. * xf + 3. * xf * xf + xf.sin())
    /// }).collect();
    /// let poly = Polynomial::<f64>::least_squares_fit(
    ///     2,
    ///     xys.iter().copied()
    ///  ).unwrap();
    /// println!("{:.3}", poly);
    /// ```
    #[inline(always)]
    pub fn least_squares_fit(
        deg: usize,
        samples: impl Iterator<Item = (T, T)> + Clone,
    ) -> Option<Self> {
        Self::least_squares_fit_weighted(deg, samples.map(|(x, y)| (x, y, T::ONE)))
    }

    /// Adapted from [least_squares_fit](fn@Polynomial::least_squares_fit) to allow for non-uniform fitting weights.
    /// Generates the polynomial $P(x)$ of highest degree smaller than or equal to degree `deg`
    /// that uniquely fits a number of points `N` in a least squares sense which minimizes:
    /// $$\sum_{i=1}^N w_i \left[P(x_i) - y_i\right]^2$$
    /// when $W = \sum_{i=1}^N w_i$ is positive. If $W$ is negative it will instead maximize the above value.
    /// No solution exists if $W = 0$.
    ///
    /// Returns `None` if not even a constant polynomial fit is possible (i.e. if $\sum_{i=1}^N w_i = 0$).
    ///
    /// # Warning
    ///
    /// Although this function does not explicitly prohibit integer types from being used, doing so is discouraged as
    /// the likelyhood of incorrect results are high.
    ///
    /// # Examples
    ///
    /// ```
    /// use poly_it::Polynomial;
    /// // Noisy second degree polynomial data weighted inversly by its deviation
    /// let xyws: Vec<(f64, f64, f64)> = (0..100).map(|x| {
    ///     let xf = x as f64;
    ///     return (xf, 1. + 2. * xf + 3. * xf * xf + xf.sin(), 1.0 - xf.sin().abs())
    /// }).collect();
    /// let poly = Polynomial::<f64>::least_squares_fit_weighted(
    ///     2,
    ///     xyws.iter().copied()
    ///     ).unwrap();
    /// println!("{:.3}", poly);
    /// ```
    pub fn least_squares_fit_weighted(
        mut deg: usize,
        samples: impl Iterator<Item = (T, T, T)> + Clone,
    ) -> Option<Self> {
        let (mut d_0, gamma_0, mut b_0, data_len) = {
            let mut xv = T::SimdT::ZERO;
            let mut yv = T::SimdT::ZERO;
            let mut wv = T::SimdT::ZERO;

            let mut d_0 = T::SimdT::ZERO;
            let mut gamma_0 = T::SimdT::ZERO;
            let mut b_0 = T::SimdT::ZERO;
            let mut data_len = 0;
            let mut i = 0;

            for (xi, yi, wi) in samples.clone() {
                unsafe {
                    *xv.as_mut_slice().get_unchecked_mut(i) = xi;
                    *yv.as_mut_slice().get_unchecked_mut(i) = yi;
                    *wv.as_mut_slice().get_unchecked_mut(i) = wi;
                }

                i += 1;
                if i == <T::SimdT as Simd>::LANES {
                    d_0 = T::SimdT::mul_add(wv, yv, d_0);
                    gamma_0 = gamma_0 + wv;
                    b_0 = T::SimdT::mul_add(wv, xv, b_0);
                    xv = T::SimdT::ZERO;
                    yv = T::SimdT::ZERO;
                    wv = T::SimdT::ZERO;

                    data_len += <T::SimdT as Simd>::LANES;
                    i = 0;
                }
            }

            if i != 0 {
                d_0 = T::SimdT::mul_add(wv, yv, d_0);
                gamma_0 = gamma_0 + wv;
                b_0 = T::SimdT::mul_add(wv, xv, b_0);
                data_len += i;
            }

            (
                d_0.as_slice().iter().copied().fold(T::ZERO, Add::add),
                gamma_0.as_slice().iter().copied().fold(T::ZERO, Add::add),
                b_0.as_slice().iter().copied().fold(T::ZERO, Add::add),
                data_len,
            )
        };

        if gamma_0 == T::ZERO {
            return None;
        }
        // Impossible for `data_len` to be zero at this stage.
        deg = deg.min(data_len - 1);

        b_0 = b_0 / gamma_0.clone();
        d_0 = d_0 / gamma_0.clone();

        let mut p_data = S::Provider::new().storage_with_capacity(deg + 1);

        if deg == 0 {
            p_data.push(d_0);
            return Some(Polynomial::new(p_data));
        }

        for _ in 0..(deg + 1) {
            p_data.push(T::ZERO);
        }
        let mut p_km1 = p_data.clone();
        let mut p_km1 = p_km1.as_mut_slice();
        let mut p_k = p_data.clone();
        let mut p_k = p_k.as_mut_slice();
        let p_data_slice = p_data.as_mut_slice();
        p_data_slice[0] = d_0;
        // Safety: `p_data` has `deg + 1` elements.
        *unsafe { p_k.get_unchecked_mut(0) } = T::ONE;

        let mut gamma_k = gamma_0;
        let mut b_k = b_0;
        let mut minus_c_k = T::ZERO;
        let mut kp1 = 1;

        loop {
            // Overwrite $p_{k-1}$ with $p_{k+1}$
            for i in 0..kp1 {
                // Safety: `kp1 <= deg + 1`.
                let p_km1i = unsafe { p_km1.get_unchecked_mut(i) };
                *p_km1i = minus_c_k.clone() * p_km1i.clone()
                    - b_k.clone() * unsafe { p_k.get_unchecked(i) }.clone();
            }

            for im1 in 0..kp1 {
                // Safety: `kp1 <= deg`.
                let p_km1i = unsafe { p_km1.get_unchecked_mut(im1 + 1) };
                *p_km1i = p_km1i.clone() + unsafe { p_k.get_unchecked(im1) }.clone();
            }

            let (mut d_kp1, gamma_kp1, mut b_kp1) = {
                let mut xv = T::SimdT::ZERO;
                let mut yv = T::SimdT::ZERO;
                let mut wv = T::SimdT::ZERO;

                let mut i = 0;
                let mut d_kp1 = T::SimdT::ZERO;
                let mut gamma_kp1 = T::SimdT::ZERO;
                let mut b_kp1 = T::SimdT::ZERO;

                for (xi, yi, wi) in samples.clone() {
                    unsafe {
                        *xv.as_mut_slice().get_unchecked_mut(i) = xi;
                        *yv.as_mut_slice().get_unchecked_mut(i) = yi;
                        *wv.as_mut_slice().get_unchecked_mut(i) = wi;
                    }

                    i += 1;
                    if i == <T::SimdT as Simd>::LANES {
                        let pv =
                            eval_slice_horner(unsafe { p_km1.get_unchecked(0..(kp1 + 1)) }, xv);
                        let mut wvpv = wv * pv;
                        d_kp1 = T::SimdT::mul_add(wvpv, yv, d_kp1);
                        wvpv = wvpv * pv;
                        gamma_kp1 = gamma_kp1 + wvpv;
                        b_kp1 = T::SimdT::mul_add(wvpv, xv, b_kp1);

                        xv = T::SimdT::ZERO;
                        yv = T::SimdT::ZERO;
                        wv = T::SimdT::ZERO;

                        i = 0;
                    }
                }

                if i != 0 {
                    let pv = eval_slice_horner(unsafe { p_km1.get_unchecked(0..(kp1 + 1)) }, xv);
                    let mut wvpv = wv * pv;
                    d_kp1 = T::SimdT::mul_add(wvpv, yv, d_kp1);
                    wvpv = wvpv * pv;
                    gamma_kp1 = gamma_kp1 + wvpv;
                    b_kp1 = T::SimdT::mul_add(wvpv, xv, b_kp1);
                }

                (
                    d_kp1.as_slice().iter().copied().fold(T::ZERO, Add::add),
                    gamma_kp1.as_slice().iter().copied().fold(T::ZERO, Add::add),
                    b_kp1.as_slice().iter().copied().fold(T::ZERO, Add::add),
                )
            };

            if gamma_kp1 == T::ZERO {
                break;
            }

            d_kp1 = d_kp1 / gamma_kp1.clone();

            for i in 0..(kp1 + 1) {
                // Safety: `kp1 <= deg`.
                let pi = unsafe { p_data_slice.get_unchecked_mut(i) };
                *pi = pi.clone() + d_kp1.clone() * unsafe { p_km1.get_unchecked(i) }.clone();
            }

            if kp1 == deg {
                break;
            }

            // Delay the remaining work left for $b_{k+1}$ until it is certain to be needed.
            b_kp1 = b_kp1 / gamma_kp1.clone();

            kp1 += 1;
            b_k = b_kp1;
            minus_c_k = -(gamma_kp1.clone() / gamma_k);
            gamma_k = gamma_kp1;

            // Reorient the offsets
            mem::swap(&mut p_k, &mut p_km1);
        }
        let mut p = Polynomial::new(p_data);
        p.trim();
        Some(p)
    }
}

impl<T, S> Polynomial<T, S>
where
    T: SimdAble + Neg<Output = T>,
    S: Storage<T> + Clone,
{
    /// Creates the [Lagrange polynomial] that fits a number of points.
    ///
    /// [Lagrange polynomial]: https://en.wikipedia.org/wiki/Lagrange_polynomial
    ///
    /// Returns `None` if any two x-coordinates are the same.
    ///
    /// # Warning
    ///
    /// Although this function does not explicitly prohibit integer types from being used, doing so is discouraged as
    /// the likelyhood of incorrect results are high.
    ///
    /// # Examples
    ///
    /// ```
    /// use poly_it::Polynomial;
    /// let poly = Polynomial::<f64>::lagrange(
    ///     [1., 2., 3.].iter()
    ///     .copied()
    ///     .zip([10., 40., 90.].iter().copied())
    /// ).unwrap();
    /// assert_eq!("10.0x^2", format!("{:.1}",poly));
    /// ```
    pub fn lagrange(samples: impl Iterator<Item = (T, T)> + Clone) -> Option<Self> {
        let mut provider = S::Provider::new();
        let mut res = Polynomial::new(provider.new_storage());
        let mut li = Polynomial::new(provider.new_storage());
        for (i, (x, y)) in samples.clone().enumerate() {
            li.data.clear();
            li.data.push(T::ONE);
            let mut denom = T::ONE;
            for (j, (x2, _)) in samples.clone().enumerate() {
                if i != j {
                    li = li * [-x2, T::ONE].as_slice();
                    let diff = x.clone() - x2.clone();
                    if diff == T::ZERO {
                        return None;
                    }
                    denom = denom * diff;
                }
            }
            let scalar = y.clone() / denom;
            li = li * [scalar].as_slice();
            res = res + &li;
        }
        res.trim();
        Some(res)
    }
}

impl<T, S> Polynomial<T, S>
where
    T: SimdAble + FloatConst + Float + Neg<Output = T> + FromPrimitive,
    S: Storage<T>,
    S::Provider: StorageProvider<(T, T)> + StorageProvider<T>,
{
    /// [Chebyshev approximation] fits a function $f(x)$ over to a polynomial by taking $n-1$
    /// samples of $f$ on some interval $[a, b]$.
    ///
    /// [Chebyshev approximation]: https://en.wikipedia.org/wiki/Approximation_theory#Chebyshev_approximation
    ///
    /// This attempts to minimize the maximum error.
    ///
    /// Returns `None` if $n < 1$ or if the Gauss–Chebyshev zeros collapse in $[a, b]$ due to
    /// floating point inaccuracies.
    ///
    /// # Examples
    ///
    /// ```
    /// use poly_it::Polynomial;
    /// use std::f64::consts::PI;
    /// let p = Polynomial::<f64>::chebyshev(&f64::sin, 7, PI/4., -PI/4.).unwrap();
    /// assert!((p.eval(0.) - (0.0_f64).sin()).abs() < 0.0001);
    /// assert!((p.eval(0.1) - (0.1_f64).sin()).abs() < 0.0001);
    /// assert!((p.eval(-0.1) - (-0.1_f64).sin()).abs() < 0.0001);
    /// ```
    #[inline]
    pub fn chebyshev<F: Fn(T) -> T>(f: &F, n: usize, a: T, b: T) -> Option<Self> {
        if n < 1 {
            return None;
        }

        let mut samples = <S::Provider as StorageProvider<(T, T)>>::storage_with_capacity(
            &mut <S::Provider as StorageProvider<(T, T)>>::new(),
            n,
        );

        let pi_over_n = T::PI() / T::from(n)?;
        let two = T::one() + T::one();
        let mut k_phalf = T::one() / two;
        let x_avg = (b + a) * k_phalf;
        let x_half_delta = (b - a).abs() * k_phalf;

        for _k in 0..n {
            let x = x_avg - x_half_delta * T::cos(k_phalf * pi_over_n);
            samples.push((x, f(x)));
            k_phalf = k_phalf + T::one();
        }

        Polynomial::lagrange(samples.as_slice().into_iter().copied())
    }
}

#[inline]
fn eval_slice_horner<ST: Simd>(slice: &[ST::Element], x: ST) -> ST {
    let mut result = ST::ZERO;
    for ci in slice.into_iter().rev().copied() {
        result = ST::mul_add(result, x, ST::splat(ci));
    }

    result
}

impl<T, S> Polynomial<T, S>
where
    T: Simd<Element = T>,
    S: Storage<T>,
{
    /// Evaluates the polynomial at a point.
    ///
    /// # Examples
    ///
    /// ```
    /// use poly_it::Polynomial;
    /// let poly = Polynomial::new(vec![1, 2, 3]);
    /// assert_eq!(1, poly.eval(0));
    /// assert_eq!(6, poly.eval(1));
    /// assert_eq!(17, poly.eval(2));
    /// ```
    #[inline(always)]
    pub fn eval(&self, x: T) -> T {
        eval_slice_horner(self.data.as_slice(), x)
    }
}

impl<T, S> Neg for Polynomial<T, S>
where
    T: Neg<Output = T> + Clone,
    S: Storage<T>,
{
    type Output = Polynomial<T, S>;

    #[inline]
    fn neg(mut self) -> Self::Output {
        self.data
            .as_mut_slice()
            .into_iter()
            .for_each(|c| *c = -c.clone());
        self
    }
}

impl<'a, T, S> Neg for &'a Polynomial<T, S>
where
    T: Neg<Output = T> + Zero + Clone,
    S: Storage<T>,
{
    type Output = Polynomial<T, S>;

    #[inline]
    fn neg(self) -> Self::Output {
        -self.clone()
    }
}

macro_rules! forward_ref_slice_binop {
    (impl $imp:ident, $method:ident) => {
        impl<'a, T, S> $imp<&'a [T]> for &'a Polynomial<T, S>
        where
            T: SimdAble,
            S: Storage<T>,
        {
            type Output = Polynomial<T, S>;

            #[inline(always)]
            fn $method(self, other: &[T]) -> Self::Output {
                $imp::$method(self.clone(), other)
            }
        }
    };
}

macro_rules! forward_slice_ref_binop {
    (impl $imp:ident, $method:ident) => {
        impl<'a, T, S> $imp<&'a Polynomial<T, S>> for &'a [T]
        where
            T: SimdAble,
            S: Storage<T>,
        {
            type Output = Polynomial<T, S>;

            #[inline(always)]
            fn $method(self, other: &'a Polynomial<T, S>) -> Self::Output {
                $imp::$method(self, other.clone())
            }
        }
    };
}

macro_rules! forward_val_val_binop {
    (impl $imp:ident, $method:ident) => {
        impl<T, S> $imp<Polynomial<T, S>> for Polynomial<T, S>
        where
            T: SimdAble,
            S: Storage<T>,
        {
            type Output = Polynomial<T, S>;

            #[inline(always)]
            fn $method(self, other: Polynomial<T, S>) -> Self::Output {
                if self.data.capacity() >= other.data.capacity() {
                    $imp::$method(self, other.data.as_slice())
                } else {
                    $imp::$method(self.data.as_slice(), other)
                }
            }
        }
    };
}

macro_rules! forward_ref_val_binop {
    (impl $imp:ident, $method:ident) => {
        impl<'a, T, S> $imp<Polynomial<T, S>> for &'a Polynomial<T, S>
        where
            T: SimdAble,
            S: Storage<T>,
        {
            type Output = Polynomial<T, S>;

            #[inline(always)]
            fn $method(self, other: Polynomial<T, S>) -> Self::Output {
                $imp::$method(self.data.as_slice(), other)
            }
        }
    };
}

macro_rules! forward_val_ref_binop {
    (impl $imp:ident, $method:ident) => {
        impl<'a, T, S> $imp<&'a Polynomial<T, S>> for Polynomial<T, S>
        where
            T: SimdAble,
            S: Storage<T>,
        {
            type Output = Polynomial<T, S>;

            #[inline(always)]
            fn $method(self, other: &'a Polynomial<T, S>) -> Self::Output {
                $imp::$method(self, other.data.as_slice())
            }
        }
    };
}

macro_rules! forward_ref_ref_binop {
    (impl $imp:ident, $method:ident) => {
        impl<'a, 'b, T, S> $imp<&'b Polynomial<T, S>> for &'a Polynomial<T, S>
        where
            T: SimdAble,
            S: Storage<T>,
        {
            type Output = Polynomial<T, S>;

            #[inline(always)]
            fn $method(self, other: &'b Polynomial<T, S>) -> Self::Output {
                if self.data.len() >= other.data.len() {
                    $imp::$method(self, other.data.as_slice())
                } else {
                    $imp::$method(self.data.as_slice(), other)
                }
            }
        }
    };
}

macro_rules! forward_iter_all_binop {
    (impl $imp:ident, $method:ident) => {
        forward_ref_slice_binop!(impl $imp, $method);
        forward_slice_ref_binop!(impl $imp, $method);
        forward_val_val_binop!(impl $imp, $method);
        forward_ref_val_binop!(impl $imp, $method);
        forward_val_ref_binop!(impl $imp, $method);
        forward_ref_ref_binop!(impl $imp, $method);
    };
}

forward_iter_all_binop!(impl Add, add);
forward_iter_all_binop!(impl Sub, sub);
forward_iter_all_binop!(impl Mul, mul);

impl<T, S> Add<&[T]> for Polynomial<T, S>
where
    T: SimdAble,
    S: Storage<T>,
{
    type Output = Polynomial<T, S>;

    fn add(mut self, other: &[T]) -> Self::Output {
        let p_data = &mut self.data;
        for (pi, si) in p_data
            .as_mut_slice()
            .into_iter()
            .zip(other.into_iter().cloned())
        {
            *pi = pi.clone() + si;
        }
        if other.len() > p_data.len() {
            // Safety: `other` has at least as many coefficients as `self`.
            for si in unsafe { other.get_unchecked(p_data.len()..) }
                .into_iter()
                .cloned()
            {
                p_data.push(si);
            }
        }
        self.trim();
        self
    }
}

impl<T, S> Add<Polynomial<T, S>> for &[T]
where
    T: SimdAble,
    S: Storage<T>,
{
    type Output = Polynomial<T, S>;
    #[inline(always)]
    fn add(self, other: Polynomial<T, S>) -> Self::Output {
        other + self
    }
}

impl<T, S> Sub<&[T]> for Polynomial<T, S>
where
    T: SimdAble,
    S: Storage<T>,
{
    type Output = Polynomial<T, S>;

    fn sub(mut self, other: &[T]) -> Self::Output {
        let p_data = &mut self.data;
        for (pi, si) in p_data
            .as_mut_slice()
            .into_iter()
            .zip(other.into_iter().cloned())
        {
            *pi = pi.clone() - si;
        }
        if other.len() > p_data.len() {
            // Safety: `other` has at least as many coefficients as `self`.
            for si in unsafe { other.get_unchecked(p_data.len()..) }
                .into_iter()
                .cloned()
            {
                p_data.push(T::ZERO - si);
            }
        }
        self.trim();
        self
    }
}

impl<T, S> Sub<Polynomial<T, S>> for &[T]
where
    T: SimdAble,
    S: Storage<T>,
{
    type Output = Polynomial<T, S>;

    fn sub(self, mut other: Polynomial<T, S>) -> Self::Output {
        let p_data = &mut other.data;
        for (pi, si) in p_data
            .as_mut_slice()
            .into_iter()
            .zip(self.into_iter().cloned())
        {
            *pi = si - pi.clone();
        }
        if self.len() > p_data.len() {
            // Safety: `self` has at least as many coefficients as `other`.
            for si in unsafe { self.get_unchecked(p_data.len()..) }
                .into_iter()
                .cloned()
            {
                p_data.push(si);
            }
        } else {
            // Safety: `other` has at least as many coefficients as `self`.
            for pi in unsafe { p_data.as_mut_slice().get_unchecked_mut(self.len()..) } {
                *pi = T::ZERO - pi.clone();
            }
        }
        other.trim();
        other
    }
}

impl<T, S> Mul<&[T]> for Polynomial<T, S>
where
    T: SimdAble,
    S: Storage<T>,
{
    type Output = Polynomial<T, S>;

    fn mul(mut self, other: &[T]) -> Self::Output {
        let data_slice = self.data.as_mut_slice();
        let mut ai = match data_slice.last() {
            Some(v) => v.clone(),
            None => return self,
        };
        let last_index = data_slice.len() - 1;
        let b0 = match other.get(0) {
            Some(v) => v.clone(),
            None => {
                self.data.clear();
                return self;
            }
        };

        // Safety: `other` is not empty.
        let other = unsafe { other.get_unchecked(1..) };

        // Safety: `data_slice` is not empty.
        *unsafe { data_slice.get_unchecked_mut(last_index) } = ai.clone() * b0.clone();
        other
            .into_iter()
            .cloned()
            .for_each(|bj| self.data.push(ai.clone() * bj));

        let data_slice = self.data.as_mut_slice();
        for i in (0..last_index).rev() {
            // Safety: `last_index` is strictly smaller than the number of coefficients in `self`.
            unsafe {
                ai = data_slice.get_unchecked(i).clone();
                *data_slice.get_unchecked_mut(i) = ai.clone() * b0.clone();
                data_slice
                    .get_unchecked_mut((i + 1)..)
                    .iter_mut()
                    .zip(other.into_iter().cloned())
                    .for_each(|(v, bj)| *v = v.clone() + ai.clone() * bj.clone());
            }
        }
        self.trim();
        self
    }
}

impl<T, S> Mul<Polynomial<T, S>> for &[T]
where
    T: SimdAble,
    S: Storage<T>,
{
    type Output = Polynomial<T, S>;
    #[inline]
    fn mul(self, other: Polynomial<T, S>) -> Self::Output {
        other * self
    }
}

impl<T, S> Div<&[T]> for Polynomial<T, S>
where
    T: SimdAble,
    S: Storage<T>,
{
    type Output = (Polynomial<T, S>, Polynomial<T, S>);

    fn div(mut self, other: &[T]) -> Self::Output {
        self.trim();

        let rem_data = self.coeffs_mut();

        let mut cutoff = other.len();
        for elem in other.into_iter().rev() {
            if *elem != T::ZERO {
                break;
            }
            cutoff -= 1;
        }

        // Safety: `cutoff` does not exceed the number of elements in `other`.
        let div_data = unsafe { other.get_unchecked(..cutoff) };
        let main_divisor = match div_data.last().filter(|_| div_data.len() <= rem_data.len()) {
            Some(v) => v.clone(),
            None => return (Polynomial::new(S::Provider::new().new_storage()), self),
        };
        let dd_lm1 = div_data.len() - 1;
        let mut ret = Polynomial::new(
            S::Provider::new().storage_with_capacity((rem_data.len() - div_data.len()) + 1),
        );

        for i in (dd_lm1..rem_data.len()).rev() {
            // Safety: `other` has at least one non-zero element and `self` has at least as many elements as `other`.
            let val = unsafe { rem_data.get_unchecked(i).clone() } / main_divisor.clone();
            for (r, d) in unsafe { rem_data.get_unchecked_mut((i - dd_lm1)..=i) }
                .iter_mut()
                .zip(div_data.iter())
            {
                *r = r.clone() - val.clone() * d.clone()
            }
            ret.data.push(val);
        }
        ret.coeffs_mut().reverse();

        ret.trim();
        self.trim();

        (ret, self)
    }
}

impl<T, S> Div<Polynomial<T, S>> for &[T]
where
    T: SimdAble,
    S: Storage<T>,
{
    type Output = (Polynomial<T, S>, Polynomial<T, S>);

    #[inline]
    fn div(self, other: Polynomial<T, S>) -> Self::Output {
        let mut owned_data = S::Provider::new().storage_with_capacity(self.len());
        for elem in self {
            owned_data.push(elem.clone());
        }

        Polynomial::new(owned_data) / other.coeffs()
    }
}

impl<T, S1, S2> Div<Polynomial<T, S2>> for Polynomial<T, S1>
where
    T: SimdAble,
    S1: Storage<T>,
    S2: Storage<T>,
{
    type Output = (Polynomial<T, S1>, Polynomial<T, S1>);

    #[inline(always)]
    fn div(self, other: Polynomial<T, S2>) -> Self::Output {
        self / other.coeffs()
    }
}

impl<T, S1, S2> Div<Polynomial<T, S2>> for &Polynomial<T, S1>
where
    T: SimdAble,
    S1: Storage<T>,
    S2: Storage<T>,
{
    type Output = (Polynomial<T, S2>, Polynomial<T, S2>);

    #[inline(always)]
    fn div(self, other: Polynomial<T, S2>) -> Self::Output {
        self.coeffs() / other
    }
}

impl<T, S1, S2> Div<&Polynomial<T, S2>> for Polynomial<T, S1>
where
    T: SimdAble,
    S1: Storage<T>,
    S2: Storage<T>,
{
    type Output = (Polynomial<T, S1>, Polynomial<T, S1>);

    #[inline(always)]
    fn div(self, other: &Polynomial<T, S2>) -> Self::Output {
        self / other.coeffs()
    }
}

impl<T, S1, S2> Div<&Polynomial<T, S2>> for &Polynomial<T, S1>
where
    T: SimdAble,
    S1: Storage<T>,
    S2: Storage<T>,
{
    type Output = (Polynomial<T, S1>, Polynomial<T, S1>);

    #[inline(always)]
    fn div(self, other: &Polynomial<T, S2>) -> Self::Output {
        self.clone() / other.coeffs()
    }
}

impl<T, S> Div<&[T]> for &Polynomial<T, S>
where
    T: SimdAble,
    S: Storage<T>,
{
    type Output = (Polynomial<T, S>, Polynomial<T, S>);

    #[inline(always)]
    fn div(self, other: &[T]) -> Self::Output {
        self.clone() / other
    }
}

impl<T, S> Div<&Polynomial<T, S>> for &[T]
where
    T: SimdAble,
    S: Storage<T>,
{
    type Output = (Polynomial<T, S>, Polynomial<T, S>);

    #[inline(always)]
    fn div(self, other: &Polynomial<T, S>) -> Self::Output {
        self / other.clone()
    }
}
