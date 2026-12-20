use anyhow::{Result, bail};
use itertools::{Either, Itertools};
use ndarray::{Array1, Array2, IxDyn, Slice, SliceInfo, SliceInfoElem};
use serde_json::Value;
use smallvec::{SmallVec, smallvec};
use std::iter::{Copied, Rev, StepBy};
use std::ops::{Index, IndexMut, Range, RangeFrom, RangeFull, RangeTo};

/// A structure that represents a shape, internally represented as a small vector.
///
/// # Examples
/// ```
/// use anndata::data::Shape;
///
/// let shape = Shape::from(vec![3, 4, 5]);
/// assert_eq!(shape.ndim(), 3);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape(SmallVec<[usize; 3]>);

impl Shape {
    /// Returns the number of dimensions in the shape.
    #[must_use]
    pub fn ndim(&self) -> usize {
        self.0.len()
    }
}

impl From<Shape> for Value {
    fn from(val: Shape) -> Self {
        Value::Array(val.0.into_iter().map(Into::into).collect())
    }
}

impl std::fmt::Display for Shape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let joined = self
            .0
            .as_slice()
            .iter()
            .map(ToString::to_string)
            .join(" x ");
        write!(f, "{joined}")
    }
}

impl AsRef<[usize]> for Shape {
    /// Provides a reference to the underlying shape data as a slice of `usize`.
    fn as_ref(&self) -> &[usize] {
        &self.0
    }
}

impl AsMut<[usize]> for Shape {
    /// Provides a mutable reference to the underlying shape data as a slice of `usize`.
    fn as_mut(&mut self) -> &mut [usize] {
        &mut self.0
    }
}

impl Index<usize> for Shape {
    type Output = usize;

    fn index(&self, index: usize) -> &Self::Output {
        &self.0[index]
    }
}

impl IndexMut<usize> for Shape {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.0[index]
    }
}

impl From<Vec<usize>> for Shape {
    fn from(shape: Vec<usize>) -> Self {
        Self(SmallVec::from_vec(shape))
    }
}

impl From<(usize, usize)> for Shape {
    fn from(shape: (usize, usize)) -> Self {
        Self(smallvec![shape.0, shape.1])
    }
}

impl From<&[usize]> for Shape {
    fn from(shape: &[usize]) -> Self {
        Self(SmallVec::from_slice(shape))
    }
}

impl From<usize> for Shape {
    fn from(shape: usize) -> Self {
        Self(smallvec![shape])
    }
}

impl FromIterator<usize> for Shape {
    fn from_iter<T: IntoIterator<Item = usize>>(iter: T) -> Self {
        Self(SmallVec::from_iter(iter))
    }
}

/// A structure that represents a multidimensional selection, used for reading and writing to a container.
#[derive(Debug, PartialEq, Eq, Clone)]
pub struct SelectInfo(pub Vec<SelectInfoElem>);

impl AsRef<[SelectInfoElem]> for SelectInfo {
    fn as_ref(&self) -> &[SelectInfoElem] {
        &self.0
    }
}

impl FromIterator<SelectInfoElem> for SelectInfo {
    /// Constructs `SelectInfo` from an iterator of `SelectInfoElem`.
    fn from_iter<T: IntoIterator<Item = SelectInfoElem>>(iter: T) -> Self {
        Self(iter.into_iter().collect())
    }
}

impl FromIterator<Slice> for SelectInfo {
    /// Constructs `SelectInfo` from an iterator of slices.
    fn from_iter<T: IntoIterator<Item = Slice>>(iter: T) -> Self {
        Self(iter.into_iter().map(SelectInfoElem::Slice).collect())
    }
}

impl<'a> FromIterator<&'a Slice> for SelectInfo {
    fn from_iter<T: IntoIterator<Item = &'a Slice>>(iter: T) -> Self {
        Self(
            iter.into_iter()
                .map(|x| SelectInfoElem::Slice(*x))
                .collect(),
        )
    }
}

impl TryInto<SliceInfo<Vec<SliceInfoElem>, IxDyn, IxDyn>> for SelectInfo {
    type Error = anyhow::Error;

    /// Attempts to convert `SelectInfo` into a `SliceInfo` object. Returns an error if conversion fails.
    fn try_into(self) -> Result<SliceInfo<Vec<SliceInfoElem>, IxDyn, IxDyn>> {
        let elems: Result<Vec<_>> = self
            .0
            .into_iter()
            .map(|e| match e {
                SelectInfoElem::Slice(s) => Ok(SliceInfoElem::from(s)),
                SelectInfoElem::Index(_) => bail!("Cannot convert SelectInfo to SliceInfo"),
            })
            .collect();
        let slice = SliceInfo::try_from(elems?)?;
        Ok(slice)
    }
}

impl SelectInfo {
    /// Creates a new `SelectInfo` with a specified number of full slices.
    ///
    /// # Parameters
    /// - `n`: The number of full slices to include.
    ///
    /// # Returns
    /// `SelectInfo` with `n` full slices.
    #[must_use]
    pub fn full_slice(n: usize) -> Self {
        Self(vec![SelectInfoElem::Slice(SLICE_FULL); n])
    }
}

/// Enum representing different types of selection elements for indexing and slicing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectInfoElem {
    Index(Vec<usize>),
    Slice(Slice),
}

impl FromIterator<usize> for SelectInfoElem {
    fn from_iter<T: IntoIterator<Item = usize>>(iter: T) -> Self {
        Self::Index(iter.into_iter().collect())
    }
}

impl From<Slice> for SelectInfoElem {
    fn from(x: Slice) -> Self {
        Self::Slice(x)
    }
}

impl From<usize> for SelectInfoElem {
    fn from(x: usize) -> Self {
        Self::Index(vec![x])
    }
}

impl From<&[usize]> for SelectInfoElem {
    fn from(x: &[usize]) -> Self {
        Self::Index(x.to_vec())
    }
}

impl From<Vec<usize>> for SelectInfoElem {
    fn from(x: Vec<usize>) -> Self {
        Self::Index(x)
    }
}

impl From<&Vec<usize>> for SelectInfoElem {
    fn from(x: &Vec<usize>) -> Self {
        x.as_slice().into()
    }
}

impl From<Array1<usize>> for SelectInfoElem {
    fn from(x: Array1<usize>) -> Self {
        Self::Index(x.to_vec())
    }
}

impl From<&Array1<usize>> for SelectInfoElem {
    fn from(x: &Array1<usize>) -> Self {
        Self::Index(x.to_vec())
    }
}

impl From<Range<usize>> for SelectInfoElem {
    fn from(x: Range<usize>) -> Self {
        Self::Slice(x.into())
    }
}

impl From<Range<isize>> for SelectInfoElem {
    fn from(x: Range<isize>) -> Self {
        Self::Slice(x.into())
    }
}

impl From<Range<i32>> for SelectInfoElem {
    fn from(x: Range<i32>) -> Self {
        Self::Slice(x.into())
    }
}

impl From<RangeFull> for SelectInfoElem {
    fn from(x: RangeFull) -> Self {
        Self::Slice(x.into())
    }
}

impl From<RangeFrom<usize>> for SelectInfoElem {
    fn from(x: RangeFrom<usize>) -> Self {
        Self::Slice(x.into())
    }
}

impl From<RangeFrom<isize>> for SelectInfoElem {
    fn from(x: RangeFrom<isize>) -> Self {
        Self::Slice(x.into())
    }
}

impl From<RangeFrom<i32>> for SelectInfoElem {
    fn from(x: RangeFrom<i32>) -> Self {
        Self::Slice(x.into())
    }
}

impl From<RangeTo<usize>> for SelectInfoElem {
    fn from(x: RangeTo<usize>) -> Self {
        Self::Slice(x.into())
    }
}

impl From<RangeTo<isize>> for SelectInfoElem {
    fn from(x: RangeTo<isize>) -> Self {
        Self::Slice(x.into())
    }
}

impl From<RangeTo<i32>> for SelectInfoElem {
    fn from(x: RangeTo<i32>) -> Self {
        Self::Slice(x.into())
    }
}

impl AsRef<SelectInfoElem> for SelectInfoElem {
    fn as_ref(&self) -> &SelectInfoElem {
        self
    }
}

impl SelectInfoElem {
    /// Check that the selection lies within `0..bound`.
    ///
    /// # Errors
    ///
    /// Returns an error if an index, or the end of a slice, exceeds `bound`.
    pub fn bound_check(&self, bound: usize) -> Result<()> {
        match self {
            SelectInfoElem::Index(index) => index.iter().try_for_each(|i| {
                if *i >= bound {
                    bail!("index out of bounds: {i} >= {bound}")
                }
                Ok(())
            }),
            SelectInfoElem::Slice(slice) => slice.end.map_or(Ok(()), |end| {
                if usize::try_from(end).is_ok_and(|end| end > bound) {
                    bail!("slice end out of bounds: {end} >= {bound}")
                }
                Ok(())
            }),
        }
    }

    #[must_use]
    pub fn is_index(&self) -> bool {
        matches!(self, SelectInfoElem::Index(_))
    }

    #[must_use]
    pub fn is_slice(&self) -> bool {
        matches!(self, SelectInfoElem::Slice(_))
    }

    #[must_use]
    pub fn empty() -> Self {
        SelectInfoElem::Index(Vec::new())
    }

    #[must_use]
    pub fn full() -> Self {
        SelectInfoElem::Slice(Slice {
            start: 0,
            end: None,
            step: 1,
        })
    }

    pub(crate) fn set_axis<'a>(
        &'a self,
        axis: usize,
        ndim: usize,
        fill: &'a Self,
    ) -> SmallVec<[&'a Self; 3]> {
        let mut slice = smallvec![fill; ndim];
        slice[axis] = self;
        slice
    }

    #[must_use]
    pub fn is_full(&self) -> bool {
        matches!(
            self,
            SelectInfoElem::Slice(Slice {
                start: 0,
                end: None,
                step: 1
            })
        )
    }
}

/// `SelectInfoBounds` represents bounds-aware selection information.
/// It includes an input shape and a list of selection elements with bound information for each axis.
///
/// # Example
/// ```
/// use anndata::data::{Shape, SelectInfoElem, SelectInfoBounds};
/// use ndarray::Slice;
///
/// let shape = Shape::from(vec![5, 10]);
/// let select = SelectInfoBounds::new(&[SelectInfoElem::Slice(Slice { start: 0, end: Some(5), step: 1 })], &shape)?;
/// assert_eq!(select.in_shape(), shape);
/// # anyhow::Ok(())
/// ```
#[derive(Debug, Clone)]
pub struct SelectInfoBounds<'a> {
    input_shape: Shape,
    select: Vec<SelectInfoElemBounds<'a>>,
}

impl<'a> AsRef<[SelectInfoElemBounds<'a>]> for SelectInfoBounds<'a> {
    /// Provides a reference to the selection elements with bounds.
    fn as_ref(&self) -> &[SelectInfoElemBounds<'a>] {
        &self.select
    }
}

impl TryInto<SliceInfo<Vec<SliceInfoElem>, IxDyn, IxDyn>> for SelectInfoBounds<'_> {
    type Error = anyhow::Error;

    /// Attempts to convert `SelectInfoBounds` into a `SliceInfo`, retaining the bounded selection elements.
    fn try_into(self) -> Result<SliceInfo<Vec<SliceInfoElem>, IxDyn, IxDyn>> {
        let elems: Result<Vec<_>> = self
            .select
            .into_iter()
            .map(|e| match e {
                SelectInfoElemBounds::Slice(s) => Ok(s.into()),
                SelectInfoElemBounds::Index(_) => bail!("Cannot convert SelectInfo to SliceInfo"),
            })
            .collect();
        let slice = SliceInfo::try_from(elems?)?;
        Ok(slice)
    }
}

impl<'a> SelectInfoBounds<'a> {
    /// Constructs a new `SelectInfoBounds` with a given selection and shape.
    /// Fails if the selection has more axes than the shape, or an index is out of bounds.
    ///
    /// # Parameters
    /// - `select`: Reference to a selection, which may include indices and slices.
    /// - `shape`: Shape of the container being indexed.
    ///
    /// # Errors
    ///
    /// Returns an error if there are more selected axes than `shape` has, or a selection on an axis is out of bounds.
    pub fn new<S, E>(select: &'a S, shape: &Shape) -> Result<Self>
    where
        S: AsRef<[E]>,
        E: AsRef<SelectInfoElem> + 'a,
    {
        let select = select.as_ref();
        if select.len() > shape.ndim() {
            bail!(
                "cannot select {} axes from an array with {} axes",
                select.len(),
                shape.ndim()
            );
        }
        // Missing trailing axes are fully selected
        let full = shape.as_ref().iter().skip(select.len()).map(|&dim| {
            SelectInfoElemBounds::Slice(SliceBounds {
                start: 0,
                end: dim,
                step: 1,
            })
        });
        let res: Vec<_> = select
            .iter()
            .zip(shape.as_ref())
            .map(|(sel, dim)| SelectInfoElemBounds::new(sel.as_ref(), *dim))
            .process_results(|x| x.chain(full).collect())?;
        Ok(Self {
            input_shape: shape.clone(),
            select: res,
        })
    }

    /// Returns the input shape.
    #[must_use]
    pub fn in_shape(&self) -> Shape {
        self.input_shape.clone()
    }

    /// Calculates and returns the output shape based on the selection bounds.
    #[must_use]
    pub fn out_shape(&self) -> Shape {
        Shape::from(
            self.select
                .iter()
                .map(SelectInfoElemBounds::len)
                .collect::<Vec<_>>(),
        )
    }

    /// Returns the total number of elements in the output shape.
    #[must_use]
    pub fn out_size(&self) -> usize {
        self.out_shape().as_ref().iter().product()
    }

    /// Returns the number of dimensions in the selection.
    #[must_use]
    pub fn ndim(&self) -> usize {
        self.select.len()
    }

    // Convert to a new slice that contains only the unique indices. A mapping for
    // getting back the original indices is also returned.
    /*
    pub fn to_unique(&self) -> (Self, Self) {
        let out_shape = self.out_shape();
        let (unique, mapping): (Vec<_>, Vec<_>) = self.select.iter().zip(out_shape.as_ref())
            .map(|(sel, dim)| match sel {
                SelectInfoElemBounds::Index(x) => {
                    let (unique, mapping) = unique_indices(x, *dim);
                    (unique.into(), mapping.into())
            }
            SelectInfoElemBounds::Slice(x) => todo!(),
        }).unzip();
        todo!()
    }
    */

    /// Attempts to convert the selection into indices. Fail if elements are all slices.
    ///
    /// # Returns
    /// An optional `Array2` of indices if conversion is possible.
    #[must_use]
    pub fn try_into_indices(&self) -> Option<Array2<usize>> {
        if self
            .select
            .iter()
            .all(|e| matches!(e, SelectInfoElemBounds::Slice(_)))
        {
            return None;
        }

        let shape = self.out_shape();
        let ncols = self.ndim();
        let nrows = self.out_size();

        let mut result: Array2<usize> = Array2::zeros((nrows, ncols));

        for (c, (select, mut column)) in self.select.iter().zip(result.columns_mut()).enumerate() {
            let n_repeat = shape.as_ref()[(c + 1)..].iter().product();
            let values = select.to_vec();
            let values = values
                .iter()
                .flat_map(|&x| std::iter::repeat_n(x, n_repeat))
                .cycle();
            for (r, v) in column.iter_mut().zip(values) {
                *r = v;
            }
        }
        Some(result)
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = &SelectInfoElemBounds<'a>> + '_ {
        self.select.iter()
    }
}

/// Enum representing selection elements with bounds awareness.
#[derive(Debug, Clone)]
pub enum SelectInfoElemBounds<'a> {
    Index(&'a [usize]),
    Slice(SliceBounds),
}

impl<'a> SelectInfoElemBounds<'a> {
    /// Creates a new bound-aware selection element from a selection element and an axis bound.
    /// Fails if an index is out of bounds. Slices are clamped to the bound, like in Python.
    ///
    /// # Errors
    ///
    /// Returns an error if an index is out of bounds, or a slice has a step of zero.
    pub fn new<S: AsRef<SelectInfoElem>>(select: &'a S, bound: usize) -> Result<Self> {
        Ok(match select.as_ref() {
            SelectInfoElem::Index(idx) => {
                if let Some(i) = idx.iter().find(|&&i| i >= bound) {
                    bail!("index out of bounds: {i} >= {bound}");
                }
                Self::Index(idx.as_slice())
            }
            SelectInfoElem::Slice(slice) if slice.step == 0 => bail!("slice step cannot be zero"),
            SelectInfoElem::Slice(slice) => Self::Slice(SliceBounds::new(slice, bound)),
        })
    }

    /// Returns the length of the selection element.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Index(idx) => idx.len(),
            Self::Slice(slice) => slice.len(),
        }
    }

    /// Returns whether the selection element is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Retrieves the index at the specified position.
    #[must_use]
    pub fn index(&self, i: usize) -> usize {
        match self {
            Self::Index(idx) => idx[i],
            Self::Slice(slice) => slice.index(i),
        }
    }

    /// Checks whether the selected indices are strictly increasing.
    ///
    /// Callers use this to skip re-sorting output that is already ordered.
    #[must_use]
    pub fn is_monotonic(&self) -> bool {
        match self {
            Self::Index(idx) => idx.windows(2).all(|w| w[0] < w[1]),
            Self::Slice(slice) => slice.step > 0,
        }
    }

    /// Checks if the selection element represents a full slice of the axis.
    #[must_use]
    pub fn is_full(&self, bound: usize) -> bool {
        match self {
            Self::Slice(slice) => slice.start == 0 && slice.end == bound && slice.step == 1,
            Self::Index(indices) => {
                indices.len() == bound && indices.iter().enumerate().all(|(i, &x)| x == i)
            }
        }
    }

    /// Converts the selection element into a vector of indices.
    #[must_use]
    pub fn to_vec(&self) -> Vec<usize> {
        self.iter().collect()
    }

    /// Returns an iterator over the indices represented by the selection element.
    #[must_use]
    pub fn iter(&self) -> SelectInfoElemBoundsIter<'a> {
        match self {
            Self::Index(idx) => Either::Left(idx.iter().copied()),
            &Self::Slice(SliceBounds { start, end, step }) => Either::Right(if step > 0 {
                Either::Left((start..end).step_by(step.unsigned_abs()))
            } else {
                // ndarray's semantics: a negative step counts back from `end - 1`
                Either::Right((start..end).rev().step_by(step.unsigned_abs()))
            }),
        }
    }
}

// TODO: once naming anonymous types is stable, replace this
/// Iterator over the indices of a [`SelectInfoElemBounds`].
pub type SelectInfoElemBoundsIter<'a> = Either<
    Copied<std::slice::Iter<'a, usize>>,
    Either<StepBy<Range<usize>>, StepBy<Rev<Range<usize>>>>,
>;

impl<'a> IntoIterator for &SelectInfoElemBounds<'a> {
    type Item = usize;
    type IntoIter = SelectInfoElemBoundsIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// `SliceBounds` represents bounds-aware slicing information, holding the start, end, and step values.
#[derive(Debug, Copy, Clone)]
pub struct SliceBounds {
    pub start: usize,
    pub end: usize,
    pub step: isize,
}

impl From<SliceBounds> for SliceInfoElem {
    /// Converts `SliceBounds` into a `SliceInfoElem`.
    fn from(val: SliceBounds) -> Self {
        Slice {
            start: val.start.cast_signed(),
            end: Some(val.end.cast_signed()),
            step: val.step,
        }
        .into()
    }
}

impl SliceBounds {
    /// Constructs a new `SliceBounds` from a `Slice` and an axis bound.
    pub(crate) fn new(slice: &Slice, bound: usize) -> Self {
        fn convert(x: isize, d: usize) -> usize {
            usize::try_from(x).unwrap_or_else(|_| {
                // Like Python, negative indices before the start clamp to 0.
                d.saturating_add_signed(x)
            })
        }

        let start = convert(slice.start, bound).min(bound);
        let end = slice
            .end
            .map_or(bound, |x| convert(x, bound))
            .clamp(start, bound);
        Self {
            start,
            end,
            step: slice.step,
        }
    }

    pub(crate) fn len(&self) -> usize {
        (self.end - self.start).div_ceil(self.step.unsigned_abs())
    }

    pub(crate) fn index(&self, i: usize) -> usize {
        if let Ok(step) = usize::try_from(self.step) {
            self.start + i * step
        } else {
            self.end
                .checked_sub(1 + i * self.step.unsigned_abs())
                .expect("index is within the slice length")
        }
    }
}

/// Constant for a full slice, covering all indices from 0 to the bound.
pub const SLICE_FULL: Slice = Slice {
    start: 0,
    end: None,
    step: 1,
};

/// find unique indices and return the mapping
///
/// Example:
///
/// ```ignore
/// let (unique_idx, mapping) = unique_indices_sorted(ori_idx, upper_bound);
/// assert_eq!(ori_idx, mapping.iter().map(|x| unique_idx[*x]).collect::<Vec<usize>>())
/// ```
#[cfg_attr(not(test), expect(dead_code, reason = "only used in tests for now"))]
fn unique_indices_sorted(indices: &[usize], upper_bound: usize) -> (Vec<usize>, Vec<usize>) {
    let mut mask = vec![upper_bound; upper_bound];
    // Set the mask for the present indices
    for i in indices {
        mask[*i] = *i;
    }
    let unique = mask
        .iter()
        .filter(|x| **x != upper_bound)
        .copied()
        .collect();

    // Find the new order
    mask.iter_mut().fold(0, |acc, x| {
        if *x == upper_bound {
            acc
        } else {
            *x = acc;
            acc + 1
        }
    });

    // Get the mapping
    let mapping = indices.iter().map(|x| mask[*x]).collect();
    (unique, mapping)
}

/// Slice argument constructor.
///
/// `s![]` takes a list of ranges/slices/indices/new-axes, separated by comma,
/// with optional step sizes that are separated from the range by a semicolon.
///
/// # Example
///
/// # Negative `step`
///
/// The behavior of negative `step` arguments is most easily understood with
/// slicing as a two-step process:
///
/// 1. First, perform a slice with *range*.
///
/// 2. If `step` is positive, start with the front of the slice; if `step` is
///    negative, start with the back of the slice. Then, add `step` until
///    reaching the other end of the slice (inclusive).
///
/// An equivalent way to think about step 2 is, "If `step` is negative, reverse
/// the slice. Start at the front of the (possibly reversed) slice, and add
/// `step.abs()` until reaching the back of the slice (inclusive)."
///
/// For example,
///
/// ```
/// # use anndata::s;
/// #
/// # fn main() {
/// println!("{:?}", s![1..3 , ..]);
/// println!("{:?}", s![vec![1, 10, 3], ..]);
/// # }
/// ```
#[macro_export]
macro_rules! s{
    ( $( $x:expr ),* ) => {
        $crate::data::SelectInfo(vec![$($crate::data::SelectInfoElem::from($x)),*])
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn test_indices(input: Vec<u16>) {
            let max = (*input.iter().max().unwrap_or(&0) as usize) + 1;
            let indices = input.into_iter().map(|x| x as usize).collect::<Vec<_>>();
            let sorted_expected = indices.iter().copied().unique().sorted().collect::<Vec<_>>();
            let (sorted, mapping) = unique_indices_sorted(indices.as_slice(), max);
            assert_eq!(sorted, sorted_expected);
            assert_eq!(indices, mapping.iter().map(|x| sorted[*x]).collect::<Vec<_>>());
        }

        #[test]
        fn test_slice_iter(start in -20isize..20, end in proptest::option::of(-20isize..20), step in (-5isize..5).prop_filter("nonzero", |s| *s != 0), bound in 0usize..15) {
            let sel = SelectInfoElem::Slice(Slice { start, end, step });
            let b = SelectInfoElemBounds::new(&sel, bound).unwrap();
            let it = b.iter();
            prop_assert_eq!(it.len(), b.len());
            prop_assert_eq!(it.collect::<Vec<_>>(), (0..b.len()).map(|i| b.index(i)).collect::<Vec<_>>());
        }
    }

    #[test]
    fn test_basic() {
        assert_eq!(
            unique_indices_sorted(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 11),
            (
                vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            ),
        );
    }
}
