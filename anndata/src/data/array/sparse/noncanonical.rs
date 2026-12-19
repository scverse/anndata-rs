use std::collections::HashMap;

use crate::backend::*;
use crate::data::utils::to_usize;
use crate::data::{
    SelectInfoBounds, SelectInfoElemBounds,
    array::utils::{coo_to_unsorted_cs, cs_major_minor_index},
    data_traits::*,
    slice::{SelectInfoElem, Shape},
};
use crate::macros::arith;

use crate::data::data_traits::peek_scalar_type;
use anyhow::{Context, Result, bail, ensure};
use itertools::Itertools;
use ndarray::{ArrayD, Ix1};
use num::ToPrimitive;
use sprs::{CsMatI, TriMatI};

use super::DynSparseMatrix;
use super::sprs::{read_indices, read_indices_slice};

#[derive(Debug, Clone, PartialEq)]
pub enum DynCsrNonCanonical<I = u64> {
    I8(CsrNonCanonical<i8, I>),
    I16(CsrNonCanonical<i16, I>),
    I32(CsrNonCanonical<i32, I>),
    I64(CsrNonCanonical<i64, I>),
    U8(CsrNonCanonical<u8, I>),
    U16(CsrNonCanonical<u16, I>),
    U32(CsrNonCanonical<u32, I>),
    U64(CsrNonCanonical<u64, I>),
    F32(CsrNonCanonical<f32, I>),
    F64(CsrNonCanonical<f64, I>),
    Bool(CsrNonCanonical<bool, I>),
    String(CsrNonCanonical<String, I>),
}

impl<I: sprs::SpIndex + BackendData + num::FromPrimitive + num::Integer> DynCsrNonCanonical<I> {
    /// Convert into a canonical sparse matrix.
    ///
    /// # Errors
    ///
    /// Returns the unchanged matrix as `Err` if it is not in canonical form (e.g. unsorted or duplicate column indices).
    pub fn canonicalize(self) -> Result<DynSparseMatrix<I>, Self> {
        macro_rules! fun {
            ($variant:ident, $data:expr) => {
                $data
                    .canonicalize()
                    .map(DynSparseMatrix::$variant)
                    .map_err(Into::into)
            };
        }
        crate::macros::dyn_map!(self, DynCsrNonCanonical, fun)
    }
}

impl<I: sprs::SpIndex + BackendData + num::FromPrimitive + num::Integer> TryFrom<DynSparseMatrix<I>>
    for DynCsrNonCanonical<I>
{
    type Error = anyhow::Error;
    fn try_from(value: DynSparseMatrix<I>) -> Result<Self> {
        ensure!(
            value.is_csr(),
            "cannot convert a CSC matrix to DynCsrNonCanonical"
        );
        macro_rules! fun {
            ($variant:ident, $mat:expr) => {
                DynCsrNonCanonical::$variant($mat.into())
            };
        }
        Ok(crate::macros::dyn_map!(value, DynSparseMatrix, fun))
    }
}

macro_rules! impl_noncanonicalcsr_traits {
    ($($from_type:ty, $to_type:ident),*) => {
        $(
            impl<I: sprs::SpIndex + BackendData + num::FromPrimitive> From<CsrNonCanonical<$from_type, I>> for DynCsrNonCanonical<I> {
                fn from(data: CsrNonCanonical<$from_type, I>) -> Self {
                    DynCsrNonCanonical::$to_type(data)
                }
            }
            impl<I: sprs::SpIndex + BackendData + num::FromPrimitive> TryFrom<DynCsrNonCanonical<I>> for CsrNonCanonical<$from_type, I> {
                type Error = anyhow::Error;
                fn try_from(data: DynCsrNonCanonical<I>) -> Result<Self> {
                    if let DynCsrNonCanonical::$to_type(data) = data {
                        Ok(data)
                    } else {
                        bail!("cannot convert {:?} to CsrNonCanonical<{}>", data.data_type(), stringify!($from_type));
                    }
                }
            }
        )*
    };
}

impl_noncanonicalcsr_traits!(
    i8, I8, i16, I16, i32, I32, i64, I64, u8, U8, u16, U16, u32, U32, u64, U64, f32, F32, f64, F64,
    bool, Bool, String, String
);

impl<I: sprs::SpIndex + BackendData + num::FromPrimitive> Element for DynCsrNonCanonical<I> {
    fn data_type(&self) -> DataType {
        crate::macros::dyn_map_fun!(self, DynCsrNonCanonical, data_type)
    }

    fn metadata(&self) -> MetaData {
        crate::macros::dyn_map_fun!(self, DynCsrNonCanonical, metadata)
    }
}

impl<I: sprs::SpIndex + BackendData + num::FromPrimitive> Writable for DynCsrNonCanonical<I> {
    fn write<B: Backend, G: GroupOp<B>>(
        &self,
        location: &G,
        name: &str,
    ) -> Result<DataContainer<B>> {
        crate::macros::dyn_map_fun!(self, DynCsrNonCanonical, write, location, name)
    }
}

impl<I: sprs::SpIndex + BackendData + num::FromPrimitive + num::Integer> Readable
    for DynCsrNonCanonical<I>
{
    fn read<B: Backend>(container: &DataContainer<B>) -> Result<Self> {
        match container {
            DataContainer::Group(group) => {
                macro_rules! fun {
                    ($variant:ident) => {
                        CsrNonCanonical::<$variant, I>::read(container).map(Into::into)
                    };
                }
                crate::macros::dyn_match!(group.open_dataset("data")?.dtype()?, ScalarType, fun)
            }
            _ => bail!("cannot read csr matrix from non-group container"),
        }
    }
}

impl<I: sprs::SpIndex + BackendData + num::FromPrimitive> HasShape for DynCsrNonCanonical<I> {
    fn shape(&self) -> Shape {
        crate::macros::dyn_map_fun!(self, DynCsrNonCanonical, shape)
    }
}

impl<I: sprs::SpIndex + BackendData + num::FromPrimitive + num::Integer> Selectable
    for DynCsrNonCanonical<I>
{
    fn select(&self, info: &SelectInfoBounds) -> Self {
        crate::macros::dyn_sparse_map!(self, DynCsrNonCanonical, select, info)
    }
}

impl<I: sprs::SpIndex + BackendData + num::FromPrimitive> Stackable for DynCsrNonCanonical<I> {
    fn vstack<I2: Iterator<Item = Self>>(iter: I2) -> Result<Self> {
        let mut iter = iter.peekable();
        let dtype = peek_scalar_type(&mut iter)?;
        macro_rules! fun {
            ($ty:ty) => {
                iter.map(TryInto::try_into)
                    .process_results(|x| CsrNonCanonical::<$ty, I>::vstack(x))?
                    .map(Into::into)
            };
        }
        crate::macros::dyn_match!(dtype, ScalarType, fun)
    }
}

impl<I: sprs::SpIndex + BackendData + num::FromPrimitive + num::Integer> ReadableArray
    for DynCsrNonCanonical<I>
{
    fn get_shape<B: Backend>(container: &DataContainer<B>) -> Result<Shape> {
        Ok(container
            .as_group()?
            .get_attr::<Vec<usize>>("shape")?
            .into())
    }

    fn read_select<B, S>(container: &DataContainer<B>, info: &[S]) -> Result<Self>
    where
        B: Backend,
        S: AsRef<SelectInfoElem>,
    {
        if let DataType::CsrMatrix { dtype: ty, .. } = container.encoding_type()? {
            macro_rules! fun {
                ($variant:ident) => {
                    CsrNonCanonical::<$variant, I>::read_select(container, info).map(Into::into)
                };
            }
            crate::macros::dyn_match!(ty, ScalarType, fun)
        } else {
            bail!("the container does not contain a csr matrix");
        }
    }
}

impl<I: sprs::SpIndex + BackendData + num::FromPrimitive> WritableArray for DynCsrNonCanonical<I> {}

impl<I: sprs::SpIndex + BackendData + num::FromPrimitive + num::Integer> ArrayArithmetic
    for DynCsrNonCanonical<I>
{
    fn sum(&self) -> f64 {
        crate::macros::dyn_map!(self, DynCsrNonCanonical, arith, panic, sum)
    }

    fn sum_axis(&self, axis: usize) -> Result<ArrayD<f64>> {
        crate::macros::dyn_map!(self, DynCsrNonCanonical, arith, bail, sum_axis, axis)
    }

    fn min(&self) -> f64 {
        crate::macros::dyn_map!(self, DynCsrNonCanonical, arith, panic, min)
    }

    fn max(&self) -> f64 {
        crate::macros::dyn_map!(self, DynCsrNonCanonical, arith, panic, max)
    }
}

/// Compressed sparse row matrix with potentially duplicate column indices.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrNonCanonical<N, I = u64> {
    offsets: Vec<u64>,
    indices: Vec<I>,
    values: Vec<N>,
    num_rows: usize,
    num_cols: usize,
}

impl<N, I: sprs::SpIndex> CsrNonCanonical<N, I> {
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.num_rows
    }

    #[must_use]
    pub fn ncols(&self) -> usize {
        self.num_cols
    }

    #[must_use]
    pub fn row_offsets(&self) -> &[u64] {
        &self.offsets
    }

    #[must_use]
    pub fn col_indices(&self) -> &[I] {
        &self.indices
    }

    #[must_use]
    pub fn values(&self) -> &[N] {
        &self.values
    }

    #[must_use]
    pub fn csr_data(&self) -> (&[u64], &[I], &[N]) {
        (&self.offsets, &self.indices, &self.values)
    }

    #[must_use]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    #[must_use]
    pub fn disassemble(self) -> (Vec<u64>, Vec<I>, Vec<N>) {
        (self.offsets, self.indices, self.values)
    }

    /// Checks the structure like [`CsMatI::try_new`] does, but allows unsorted or duplicate column indices.
    ///
    /// # Errors
    ///
    /// Returns an error if the structure is invalid in a way other than unsorted or duplicate column indices.
    pub fn from_csr_data(
        num_rows: usize,
        num_cols: usize,
        row_offsets: Vec<u64>,
        col_indices: Vec<I>,
        data: Vec<N>,
    ) -> Result<Self>
    where
        I: num::Integer,
    {
        Self::new_unchecked(num_rows, num_cols, row_offsets, col_indices, data).validated()
    }

    /// The caller ensures what [`validated`](Self::validated) checks.
    fn new_unchecked(
        num_rows: usize,
        num_cols: usize,
        offsets: Vec<u64>,
        indices: Vec<I>,
        values: Vec<N>,
    ) -> Self {
        Self {
            offsets,
            indices,
            values,
            num_rows,
            num_cols,
        }
    }

    /// Reject anything but the unsorted or duplicate indices a non-canonical CSR may have.
    fn validated(self) -> Result<Self>
    where
        I: num::Integer,
    {
        use crate::data::utils::{FormatError, check_format};
        ensure!(
            self.indices.len() == self.values.len(),
            "cannot read csr matrix: indices and data have different lengths",
        );
        match check_format(self.num_rows, self.num_cols, &self.offsets, &self.indices) {
            Ok(()) | Err(FormatError::DuplicateEntry | FormatError::NonmonotonicMinorIndices) => {
                Ok(self)
            }
            Err(e) => bail!("cannot read csr matrix: {e:?}"),
        }
    }

    /// Convert into a canonical CSR matrix.
    ///
    /// # Errors
    ///
    /// Returns the unchanged matrix as `Err` if it is not in canonical form (e.g. unsorted or duplicate column indices).
    pub fn canonicalize(self) -> Result<CsMatI<N, I, u64>, Self>
    where
        I: num::Integer,
    {
        let nrows = self.nrows();
        let ncols = self.ncols();
        if crate::data::utils::check_format(nrows, ncols, self.row_offsets(), self.col_indices())
            .is_ok()
        {
            Ok(CsMatI::new(
                (nrows, ncols),
                self.offsets,
                self.indices,
                self.values,
            ))
        } else {
            Err(self)
        }
    }
}

impl<N: Clone, Ix: sprs::SpIndex> From<CsMatI<N, Ix, u64>> for CsrNonCanonical<N, Ix> {
    fn from(csr: CsMatI<N, Ix, u64>) -> Self {
        assert!(csr.is_csr());
        let num_rows = csr.rows();
        let num_cols = csr.cols();
        let (offsets, indices, data) = csr.into_raw_storage();
        Self::new_unchecked(num_rows, num_cols, offsets, indices, data)
    }
}

impl<N: Clone, Ix: sprs::SpIndex> From<&TriMatI<N, Ix>> for CsrNonCanonical<N, Ix> {
    fn from(coo: &TriMatI<N, Ix>) -> Self {
        let nnz = coo.nnz();
        let mut offsets = vec![0_u64; coo.rows() + 1];
        let mut indices = vec![Ix::from_usize(0); nnz];
        let mut data = coo.data().to_vec();
        let rows: Vec<usize> = coo.row_inds().iter().map(|x| x.index()).collect();
        coo_to_unsorted_cs(
            &mut offsets,
            &mut indices,
            &mut data,
            coo.rows(),
            &rows,
            coo.col_inds(),
            coo.data(),
        );
        Self::new_unchecked(coo.rows(), coo.cols(), offsets, indices, data)
    }
}

impl<N: BackendData, I: sprs::SpIndex + BackendData> Element for CsrNonCanonical<N, I> {
    fn data_type(&self) -> DataType {
        DataType::CsrMatrix {
            dtype: N::DTYPE,
            index_dtype: I::DTYPE,
        }
    }

    fn metadata(&self) -> MetaData {
        let mut metadata = HashMap::new();
        metadata.insert(
            "shape".to_string(),
            vec![self.num_rows, self.num_cols].into(),
        );
        MetaData::new("csr_matrix", "0.1.0", Some(metadata))
    }
}

impl<N: BackendData, I: sprs::SpIndex + BackendData> Writable for CsrNonCanonical<N, I> {
    fn write<B: Backend, G: GroupOp<B>>(
        &self,
        location: &G,
        name: &str,
    ) -> Result<DataContainer<B>> {
        let mut group = location.new_group(name)?;
        self.metadata().save(&mut group)?;
        group.new_array_dataset(
            "data",
            self.values.as_slice().into(),
            get_default_write_config(),
        )?;
        super::sprs::write_indptr_indices::<B, _>(
            &group,
            &self.offsets,
            &self.indices,
            self.num_cols.max(self.offsets.len().saturating_sub(1)),
        )?;
        Ok(DataContainer::Group(group))
    }
}

impl<N: BackendData, I: sprs::SpIndex + BackendData + num::FromPrimitive + num::Integer> Readable
    for CsrNonCanonical<N, I>
{
    fn read<B: Backend>(container: &DataContainer<B>) -> Result<Self> {
        let group = container.as_group()?;
        let shape: Vec<u64> = group.get_attr("shape")?;
        let (data, (indptr, indices)) = rayon::join(
            || {
                group
                    .open_dataset("data")?
                    .read_array::<N, Ix1>()
                    .map(|x| x.into_raw_vec_and_offset().0)
            },
            || {
                rayon::join(
                    || read_indices::<B, _, u64>(&group.open_dataset("indptr")?),
                    || read_indices::<B, _, I>(&group.open_dataset("indices")?),
                )
            },
        );

        Self::from_csr_data(
            to_usize(shape[0]),
            to_usize(shape[1]),
            indptr?,
            indices?,
            data?,
        )
    }
}

impl<N: BackendData, I: sprs::SpIndex + BackendData + num::FromPrimitive + num::Integer>
    ReadableArray for CsrNonCanonical<N, I>
{
    fn get_shape<B: Backend>(container: &DataContainer<B>) -> Result<Shape> {
        Ok(container
            .as_group()?
            .get_attr::<Vec<usize>>("shape")?
            .into())
    }

    fn read_select<B, S>(container: &DataContainer<B>, info: &[S]) -> Result<Self>
    where
        B: Backend,
        S: AsRef<SelectInfoElem>,
    {
        let shape = Self::get_shape(container)?;
        let bounds = SelectInfoBounds::new(&info, &shape)?;
        if bounds
            .iter()
            .zip(shape.as_ref())
            .all(|(b, &n)| b.is_full(n))
        {
            return Self::read(container);
        }

        let data = if let SelectInfoElemBounds::Slice(s) = &bounds.as_ref()[0]
            && s.step == 1
        {
            let group = container.as_group()?;
            let indptr_slice = SelectInfoElem::from(s.start..s.end + 1);
            let mut indptr: Vec<u64> = read_indices_slice::<B, _, u64, _>(
                &group.open_dataset("indptr")?,
                &[indptr_slice],
            )?;
            let (&lo, &hi) = indptr.first().zip(indptr.last()).context("empty indptr")?;
            let slice = SelectInfoElem::from(to_usize(lo)..to_usize(hi));
            let (data, indices) = rayon::join(
                || {
                    group
                        .open_dataset("data")?
                        .read_array_slice::<N, _, Ix1>(&[&slice])
                        .map(|x| x.into_raw_vec_and_offset().0)
                },
                || read_indices_slice::<B, _, I, _>(&group.open_dataset("indices")?, &[&slice]),
            );
            for x in &mut indptr {
                *x -= lo;
            }
            Self::from_csr_data(indptr.len() - 1, shape[1], indptr, indices?, data?)?.select_axis(
                1,
                info.get(1).map_or(&SelectInfoElem::full(), AsRef::as_ref),
            )?
        } else {
            Self::read(container)?.try_select(info)?
        };
        Ok(data)
    }
}

impl<N: BackendData, I: sprs::SpIndex + BackendData> WritableArray for &CsrNonCanonical<N, I> {}
impl<N: BackendData, I: sprs::SpIndex + BackendData> WritableArray for CsrNonCanonical<N, I> {}

impl<N: Clone, I: sprs::SpIndex> HasShape for CsrNonCanonical<N, I> {
    fn shape(&self) -> Shape {
        vec![self.num_rows, self.num_cols].into()
    }
}

impl<N: ToPrimitive + Clone, I: sprs::SpIndex> ArrayArithmetic for CsrNonCanonical<N, I> {
    fn sum(&self) -> f64 {
        self.values
            .iter()
            .map(|x| x.to_f64().expect("primitive numbers always convert to f64"))
            .sum()
    }

    fn sum_axis(&self, axis: usize) -> Result<ArrayD<f64>> {
        if axis == 0 {
            let mut col_sums = vec![0.0; self.num_cols];
            for row in 0..self.num_rows {
                let start = to_usize(self.offsets[row]);
                let end = to_usize(self.offsets[row + 1]);
                for (&col, val) in self.indices[start..end]
                    .iter()
                    .zip(&self.values[start..end])
                {
                    let col_sum = col
                        .to_usize()
                        .and_then(|col| col_sums.get_mut(col))
                        .context("column index out of bounds")?;
                    *col_sum += val
                        .to_f64()
                        .expect("primitive numbers always convert to f64");
                }
            }
            Ok(ndarray::Array1::from_vec(col_sums).into_dyn())
        } else if axis == 1 {
            let row_sums: Vec<f64> = (0..self.num_rows)
                .map(|row| {
                    let start = to_usize(self.offsets[row]);
                    let end = to_usize(self.offsets[row + 1]);
                    self.values[start..end]
                        .iter()
                        .map(|x| x.to_f64().expect("primitive numbers always convert to f64"))
                        .sum()
                })
                .collect();
            Ok(ndarray::Array1::from_vec(row_sums).into_dyn())
        } else {
            bail!("Axis {axis} out of bounds for 2D matrix")
        }
    }

    fn min(&self) -> f64 {
        self.values
            .iter()
            .map(|x| x.to_f64().expect("primitive numbers always convert to f64"))
            .fold(f64::INFINITY, f64::min)
    }

    fn max(&self) -> f64 {
        self.values
            .iter()
            .map(|x| x.to_f64().expect("primitive numbers always convert to f64"))
            .fold(f64::NEG_INFINITY, f64::max)
    }
}

impl<N: Clone, I: sprs::SpIndex + num::Integer + num::FromPrimitive> Selectable
    for CsrNonCanonical<N, I>
{
    fn select(&self, info: &SelectInfoBounds) -> Self {
        let select = info;
        let major = select.as_ref()[0].to_vec();
        let minor = select.as_ref()[1].to_vec();
        let (indptr, indices, data) = cs_major_minor_index(
            major.iter().copied(),
            minor.iter().copied(),
            self.num_cols,
            &self.offsets,
            &self.indices,
            &self.values,
        );
        Self::new_unchecked(
            select.as_ref()[0].len(),
            select.as_ref()[1].len(),
            indptr,
            indices,
            data,
        )
    }
}

impl<N: Clone, I: sprs::SpIndex> Stackable for CsrNonCanonical<N, I> {
    fn vstack<I2: Iterator<Item = Self>>(iter: I2) -> Result<Self> {
        let mut iter = iter.peekable();
        let first = iter.peek().ok_or(anyhow::anyhow!("Empty iterator"))?;
        let num_cols = first.num_cols;

        let mut num_rows = 0;
        let mut total_nnz = 0;
        let mut matrices = Vec::new();

        for m in iter {
            if m.num_cols != num_cols {
                bail!("Cannot vstack matrices with different number of columns");
            }
            num_rows += m.num_rows;
            total_nnz += m.nnz();
            matrices.push(m);
        }

        let mut new_offsets = Vec::with_capacity(num_rows + 1);
        let mut new_indices = Vec::with_capacity(total_nnz);
        let mut new_values = Vec::with_capacity(total_nnz);

        new_offsets.push(0);
        let mut current_nnz: u64 = 0;

        for m in matrices {
            for &p in &m.offsets[1..] {
                new_offsets.push(current_nnz + p);
            }
            current_nnz += m.nnz() as u64;
            new_indices.extend_from_slice(&m.indices);
            new_values.extend_from_slice(&m.values);
        }

        Ok(Self::new_unchecked(
            num_rows,
            num_cols,
            new_offsets,
            new_indices,
            new_values,
        ))
    }
}

impl<N, I: sprs::SpIndex> From<&CsrNonCanonical<N, I>> for TriMatI<N, I>
where
    N: Clone,
{
    fn from(csr: &CsrNonCanonical<N, I>) -> Self {
        let mut coo = TriMatI::new((csr.num_rows, csr.num_cols));
        for row in 0..csr.num_rows {
            let start = to_usize(csr.offsets[row]);
            let end = to_usize(csr.offsets[row + 1]);
            for i in start..end {
                coo.add_triplet(
                    row,
                    // validated on construction
                    csr.indices[i].index_unchecked(),
                    csr.values[i].clone(),
                );
            }
        }
        coo
    }
}
