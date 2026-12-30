//! Reading numpy arrays of any memory layout.
//!
//! The views and slices of the `numpy` crate count in whole elements and need aligned
//! data. numpy has arrays without either: in a packed structured array the elements of a
//! field are, say, 12 bytes apart, and `np.frombuffer` can start at any byte. A view of
//! such a field would read other places than its elements. So `clippy.toml` refuses the
//! methods of the crate, and the package reads with [`ReadArray`] and [`ReadSlice`].
//!
//! Both copy an array that they cannot view, so a function checks the shape first, with
//! `shape()`, `dims()` or `len()` of the array.

use std::borrow::Cow;
use std::mem::size_of;

use numpy::ndarray::{Array, CowArray, Dimension, IntoDimension, Ix1};
use numpy::{
    Element, PyArray, PyArrayMethods, PyReadonlyArray, PyReadonlyArray1, PyUntypedArrayMethods,
};
use pyo3::Bound;

/// The numbers of the arrays that the package takes. Every pattern of their bytes is a
/// value, which is not so for `bool`; [`read_mask`] reads a mask.
pub(crate) trait Number: Element + Copy {}

impl Number for f64 {}
impl Number for i64 {}
impl Number for i8 {}

/// Whether the elements are aligned and lie whole elements apart.
pub(crate) fn has_whole_steps<T: Element, D: Dimension>(array: &Bound<'_, PyArray<T, D>>) -> bool {
    // The distance along an axis of one element is not used. Along an empty axis the crate
    // uses a negative one.
    array.data().is_aligned()
        && array
            .shape()
            .iter()
            .zip(array.strides())
            .all(|(&length, &stride)| length == 1 || stride % size_of::<T>() as isize == 0)
}

/// Read each element at its own distance in bytes. `read` gets the address of an element,
/// which can be unaligned.
fn read_each<T: Element, V, D: Dimension>(
    array: &PyReadonlyArray<'_, T, D>,
    read: impl Fn(*const u8) -> V,
) -> Array<V, D> {
    let first = array.data().cast::<u8>().cast_const();
    let strides = array.strides();
    Array::from_shape_fn(array.dims(), |index| {
        let index = index.into_dimension();
        let steps = index.slice().iter().zip(strides);
        let distance: isize = steps.map(|(&i, &stride)| i as isize * stride).sum();
        // SAFETY: `index` is inside the shape, and numpy keeps the element at this distance
        // inside the buffer.
        read(unsafe { first.offset(distance) })
    })
}

fn copy<T: Number, D: Dimension>(array: &PyReadonlyArray<'_, T, D>) -> Array<T, D> {
    // SAFETY: the address is that of an element, any bytes are a number, and the borrow
    // rules out a write by other Rust code. The read needs no alignment.
    read_each(array, |element| unsafe {
        element.cast::<T>().read_unaligned()
    })
}

/// A copy of a mask. As in numpy, every byte but 0 is true.
pub(crate) fn read_mask<D: Dimension>(mask: &PyReadonlyArray<'_, bool, D>) -> Array<bool, D> {
    // SAFETY: the address is that of an element, which has one byte.
    read_each(mask, |element| unsafe { *element } != 0)
}

pub(crate) trait ReadArray<T: Number, D: Dimension> {
    /// The array: a view where its layout allows one, otherwise a copy.
    fn read_array(&self) -> CowArray<'_, T, D>;
}

impl<T: Number, D: Dimension> ReadArray<T, D> for PyReadonlyArray<'_, T, D> {
    #[allow(clippy::disallowed_methods)]
    fn read_array(&self) -> CowArray<'_, T, D> {
        if has_whole_steps(self) {
            self.as_array().into()
        } else {
            copy(self).into()
        }
    }
}

pub(crate) trait ReadSlice<T: Number> {
    /// The elements in order: in place where they are contiguous and aligned, otherwise a
    /// copy.
    fn read_slice(&self) -> Cow<'_, [T]>;
}

impl<T: Number> ReadSlice<T> for PyReadonlyArray<'_, T, Ix1> {
    #[allow(clippy::disallowed_methods)]
    fn read_slice(&self) -> Cow<'_, [T]> {
        if self.data().is_aligned() {
            if let Ok(slice) = self.as_slice() {
                return Cow::Borrowed(slice);
            }
        }
        Cow::Owned(copy(self).into_iter().collect())
    }
}

/// A copy of the elements that ends the borrow of the array.
///
/// For a call that runs Python code or releases the GIL: the borrow does not keep Python
/// from writing to the array, and an array that is resized during its borrow aborts the
/// process.
pub(crate) fn owned<T: Number>(array: PyReadonlyArray1<'_, T>) -> Vec<T> {
    array.read_slice().into_owned()
}
