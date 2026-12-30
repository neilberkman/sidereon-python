//! Reading numpy arrays of any memory layout.
//!
//! The views and slices of the `numpy` crate count in whole elements and need aligned
//! data. numpy has arrays without either: in a packed structured array the elements of a
//! field are, say, 12 bytes apart, and `np.frombuffer` can start at any byte. A view of
//! such a field would read other places than its elements. So `clippy.toml` refuses the
//! methods of the crate, and the package reads with [`ReadArray`].

use std::borrow::Cow;
use std::mem::size_of;

use numpy::ndarray::{Array, CowArray, Dimension, IntoDimension, Ix1};
use numpy::{
    Element, NotContiguousError, PyArray, PyArrayMethods, PyReadonlyArray, PyUntypedArrayMethods,
};
use pyo3::Bound;

/// Whether the elements are aligned and lie whole elements apart.
pub(crate) fn has_whole_steps<T: Element, D: Dimension>(array: &Bound<'_, PyArray<T, D>>) -> bool {
    array.data().is_aligned()
        && array
            .shape()
            .iter()
            .zip(array.strides())
            .all(|(&length, &stride)| length < 2 || stride % size_of::<T>() as isize == 0)
}

/// Copy the elements, each from its own distance in bytes.
fn copy<T: Element + Copy, D: Dimension>(array: &PyReadonlyArray<'_, T, D>) -> Array<T, D> {
    let first = array.data().cast::<u8>().cast_const();
    let strides = array.strides();
    Array::from_shape_fn(array.dims(), |index| {
        let index = index.into_dimension();
        let steps = index.slice().iter().zip(strides);
        let distance: isize = steps.map(|(&i, &stride)| i as isize * stride).sum();
        // SAFETY: `index` is inside the shape, numpy keeps the element at this distance
        // inside the buffer, and the borrow rules out a write by other Rust code. The read
        // needs no alignment.
        unsafe { first.offset(distance).cast::<T>().read_unaligned() }
    })
}

pub(crate) trait ReadArray<T: Element + Copy, D: Dimension> {
    /// The array: a view where its layout allows one, otherwise a copy.
    fn read_array(&self) -> CowArray<'_, T, D>;
}

impl<T: Element + Copy, D: Dimension> ReadArray<T, D> for PyReadonlyArray<'_, T, D> {
    #[allow(clippy::disallowed_methods)]
    fn read_array(&self) -> CowArray<'_, T, D> {
        if has_whole_steps(self) {
            self.as_array().into()
        } else {
            copy(self).into()
        }
    }
}

pub(crate) trait ReadSlice<T: Element + Copy> {
    /// The elements of a contiguous array, copied where the data is not aligned.
    fn read_slice(&self) -> Result<Cow<'_, [T]>, NotContiguousError>;
}

impl<T: Element + Copy> ReadSlice<T> for PyReadonlyArray<'_, T, Ix1> {
    #[allow(clippy::disallowed_methods)]
    fn read_slice(&self) -> Result<Cow<'_, [T]>, NotContiguousError> {
        if self.is_contiguous() && !self.data().is_aligned() {
            Ok(Cow::Owned(copy(self).to_vec()))
        } else {
            self.as_slice().map(Cow::Borrowed)
        }
    }
}
