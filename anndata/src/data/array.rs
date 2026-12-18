mod chunks;
pub mod dataframe;
mod dense;
pub mod slice;
mod sparse;
pub mod utils;

pub use chunks::{ArrayChunk, MatrixBuilder};
pub use dataframe::DataFrameIndex;
pub use dense::{ArrayConvert, CategoricalArray, DynArray, DynCowArray, DynScalar};
pub use slice::{SelectInfo, SelectInfoBounds, SelectInfoElem, SelectInfoElemBounds, Shape};
pub use sparse::{CsrNonCanonical, DynCsrNonCanonical, DynIndSparseMatrix, DynSparseMatrix};
use sprs::{CsMatI, SpIndex};

use crate::backend::*;
use crate::data::{DataType, data_traits::*};

use anyhow::{Result, bail};
use itertools::Itertools;
use ndarray::{Array, ArrayD, RemoveAxis};
use polars::prelude::DataFrame;

#[derive(Debug, Clone, PartialEq)]
pub enum ArrayData {
    Array(DynArray),
    CsrMatrix(DynIndSparseMatrix),
    CsrNonCanonical(DynCsrNonCanonical),
    CscMatrix(DynIndSparseMatrix),
    DataFrame(DataFrame),
}

impl<T: Clone + Into<ArrayData>> From<&T> for ArrayData {
    fn from(data: &T) -> Self {
        data.clone().into()
    }
}

impl From<DataFrame> for ArrayData {
    fn from(data: DataFrame) -> Self {
        ArrayData::DataFrame(data)
    }
}

impl From<DynArray> for ArrayData {
    fn from(data: DynArray) -> Self {
        ArrayData::Array(data)
    }
}

impl From<DynCsrNonCanonical> for ArrayData {
    fn from(data: DynCsrNonCanonical) -> Self {
        ArrayData::CsrNonCanonical(data)
    }
}

impl From<DynIndSparseMatrix> for ArrayData {
    fn from(value: DynIndSparseMatrix) -> Self {
        if value.is_csr() {
            ArrayData::CsrMatrix(value)
        } else {
            ArrayData::CscMatrix(value)
        }
    }
}

impl TryFrom<ArrayData> for DynArray {
    type Error = anyhow::Error;
    fn try_from(value: ArrayData) -> Result<Self, Self::Error> {
        match value {
            ArrayData::Array(data) => Ok(data),
            _ => bail!("Cannot convert {:?} to DynArray", value.data_type()),
        }
    }
}

impl TryFrom<ArrayData> for DynCsrNonCanonical {
    type Error = anyhow::Error;
    fn try_from(value: ArrayData) -> Result<Self, Self::Error> {
        match value {
            ArrayData::CsrNonCanonical(data) => Ok(data),
            ArrayData::CsrMatrix(data) => DynSparseMatrix::<u64>::try_from(data)?.try_into(),
            _ => bail!(
                "Cannot convert {:?} to DynCsrNonCanonical",
                value.data_type()
            ),
        }
    }
}

impl<T> TryFrom<ArrayData> for CsrNonCanonical<T>
where
    CsrNonCanonical<T>: TryFrom<DynCsrNonCanonical, Error = anyhow::Error>,
{
    type Error = anyhow::Error;
    fn try_from(value: ArrayData) -> Result<Self, Self::Error> {
        DynCsrNonCanonical::try_from(value)?.try_into()
    }
}

impl TryFrom<ArrayData> for DynIndSparseMatrix {
    type Error = anyhow::Error;
    fn try_from(value: ArrayData) -> Result<Self, Self::Error> {
        match value {
            ArrayData::CsrMatrix(data) => Ok(data),
            ArrayData::CscMatrix(data) => Ok(data),
            _ => bail!(
                "Cannot convert {:?} to DynIndSparseMatrix",
                value.data_type()
            ),
        }
    }
}

impl TryFrom<ArrayData> for DataFrame {
    type Error = anyhow::Error;
    fn try_from(value: ArrayData) -> Result<Self, Self::Error> {
        match value {
            ArrayData::DataFrame(data) => Ok(data),
            _ => bail!("Cannot convert {:?} to DataFrame", value.data_type()),
        }
    }
}

impl<T, D> TryFrom<ArrayData> for Array<T, D>
where
    Array<T, D>: TryFrom<DynArray, Error = anyhow::Error>,
{
    type Error = anyhow::Error;
    fn try_from(value: ArrayData) -> Result<Self, Self::Error> {
        DynArray::try_from(value)?.try_into()
    }
}

impl<N, T> TryFrom<ArrayData> for CsMatI<N, T, u64>
where
    T: SpIndex + num::Integer + num::FromPrimitive,
    DynSparseMatrix<T>: TryFrom<DynIndSparseMatrix, Error = anyhow::Error>,
    CsMatI<N, T, u64>: TryFrom<DynSparseMatrix<T>, Error = anyhow::Error>,
{
    type Error = anyhow::Error;
    fn try_from(value: ArrayData) -> Result<Self, Self::Error> {
        DynSparseMatrix::<T>::try_from(DynIndSparseMatrix::try_from(value)?)?.try_into()
    }
}

impl<T, D> ArrayConvert<Array<T, D>> for ArrayData
where
    DynArray: ArrayConvert<Array<T, D>>,
{
    fn try_convert(self) -> Result<Array<T, D>> {
        DynArray::try_from(self)?.try_convert()
    }
}

macro_rules! impl_arraydata_traits {
    ($($ty:ty),*) => {
        $(
            impl<D: RemoveAxis> From<Array<$ty, D>> for ArrayData {
                fn from(data: Array<$ty, D>) -> Self {
                    ArrayData::Array(data.into())
                }
            }
            impl From<CsrNonCanonical<$ty>> for ArrayData {
                fn from(data: CsrNonCanonical<$ty>) -> Self {
                    ArrayData::CsrNonCanonical(data.into())
                }
            }
        )*
    };
}

impl<N, T> From<CsMatI<N, T, u64>> for ArrayData
where
    T: SpIndex + num::Integer + num::FromPrimitive,
    DynSparseMatrix<T>: From<CsMatI<N, T, u64>>,
    DynIndSparseMatrix: From<DynSparseMatrix<T>>,
{
    fn from(data: CsMatI<N, T, u64>) -> Self {
        DynIndSparseMatrix::from(DynSparseMatrix::from(data)).into()
    }
}

impl_arraydata_traits!(i8, i16, i32, i64, u8, u16, u32, u64, f32, f64, bool, String);

impl Readable for ArrayData {
    fn read<B: Backend>(container: &DataContainer<B>) -> Result<Self> {
        match container.encoding_type()? {
            DataType::Categorical | DataType::Array(_) => {
                DynArray::read(container).map(ArrayData::Array)
            }
            // fall back for CSR data that sprs rejects (e.g. duplicate indices)
            DataType::CsrMatrix { dtype, index_dtype } => {
                DynIndSparseMatrix::read_with_types(container, dtype, index_dtype)
                    .map(ArrayData::CsrMatrix)
                    .or_else(|_| {
                        DynCsrNonCanonical::read(container).map(ArrayData::CsrNonCanonical)
                    })
            }
            DataType::CscMatrix { dtype, index_dtype } => {
                DynIndSparseMatrix::read_with_types(container, dtype, index_dtype)
                    .map(ArrayData::CscMatrix)
            }
            DataType::DataFrame => DataFrame::read(container).map(ArrayData::DataFrame),
            ty => bail!("Cannot read type '{ty:?}' as matrix data"),
        }
    }
}

impl Element for ArrayData {
    fn data_type(&self) -> DataType {
        match self {
            ArrayData::Array(data) => data.data_type(),
            ArrayData::CsrMatrix(data) => data.data_type(),
            ArrayData::CsrNonCanonical(data) => data.data_type(),
            ArrayData::CscMatrix(data) => data.data_type(),
            ArrayData::DataFrame(data) => data.data_type(),
        }
    }

    fn metadata(&self) -> MetaData {
        match self {
            ArrayData::Array(data) => data.metadata(),
            ArrayData::CsrMatrix(data) => data.metadata(),
            ArrayData::CsrNonCanonical(data) => data.metadata(),
            ArrayData::CscMatrix(data) => data.metadata(),
            ArrayData::DataFrame(data) => data.metadata(),
        }
    }
}

impl Writable for ArrayData {
    fn write<B: Backend, G: GroupOp<B>>(
        &self,
        location: &G,
        name: &str,
    ) -> Result<DataContainer<B>> {
        match self {
            ArrayData::Array(data) => data.write(location, name),
            ArrayData::CsrMatrix(data) => data.write(location, name),
            ArrayData::CsrNonCanonical(data) => data.write(location, name),
            ArrayData::CscMatrix(data) => data.write(location, name),
            ArrayData::DataFrame(data) => data.write(location, name),
        }
    }
}

impl HasShape for ArrayData {
    fn shape(&self) -> Shape {
        match self {
            ArrayData::Array(data) => data.shape(),
            ArrayData::CsrMatrix(data) => data.shape(),
            ArrayData::CsrNonCanonical(data) => data.shape(),
            ArrayData::CscMatrix(data) => data.shape(),
            ArrayData::DataFrame(data) => HasShape::shape(data),
        }
    }
}

impl Indexable for ArrayData {
    fn get(&self, index: &[usize]) -> Option<DynScalar> {
        match self {
            ArrayData::Array(data) => data.get(index),
            ArrayData::CsrMatrix(data) => data.get(index),
            _ => todo!(),
        }
    }
}

impl Selectable for ArrayData {
    fn select<S>(&self, info: &[S]) -> Self
    where
        S: AsRef<SelectInfoElem>,
    {
        match self {
            ArrayData::Array(data) => data.select(info).into(),
            ArrayData::CsrMatrix(data) => data.select(info).into(),
            ArrayData::CsrNonCanonical(data) => data.select(info).into(),
            ArrayData::CscMatrix(data) => data.select(info).into(),
            ArrayData::DataFrame(data) => Selectable::select(data, info).into(),
        }
    }
}

impl Stackable for ArrayData {
    fn vstack<I: Iterator<Item = Self>>(iter: I) -> Result<Self> {
        let mut iter = iter.peekable();
        let Some(item) = iter.peek() else {
            bail!("Cannot stack empty iterator");
        };
        match item {
            ArrayData::Array(_) => iter
                .map(DynArray::try_from)
                .process_results(|x| DynArray::vstack(x))?
                .map(|x| x.into()),
            ArrayData::CsrMatrix(_) => {
                // Stack canonical matrices as such until a non-canonical one comes up.
                let head = DynIndSparseMatrix::vstack(
                    iter.peeking_take_while(|x| matches!(x, ArrayData::CsrMatrix(_)))
                        .filter_map(|x| match x {
                            ArrayData::CsrMatrix(x) => Some(x),
                            _ => None,
                        }),
                )?;
                if iter.peek().is_none() {
                    return Ok(head.into());
                }
                std::iter::once(head.into())
                    .chain(iter)
                    .map(DynCsrNonCanonical::try_from)
                    .process_results(|x| DynCsrNonCanonical::vstack(x))?
                    .map(|x| x.into())
            }
            ArrayData::CsrNonCanonical(_) => iter
                .map(DynCsrNonCanonical::try_from)
                .process_results(|x| DynCsrNonCanonical::vstack(x))?
                .map(|x| x.into()),
            ArrayData::CscMatrix(_) => iter
                .map(DynIndSparseMatrix::try_from)
                .process_results(|x| DynIndSparseMatrix::vstack(x))?
                .map(|x| x.into()),
            ArrayData::DataFrame(_) => iter
                .map(DataFrame::try_from)
                .process_results(|x| <DataFrame as Stackable>::vstack(x))?
                .map(|x| x.into()),
        }
    }
}

impl ArrayArithmetic for ArrayData {
    fn sum(&self) -> f64 {
        match self {
            ArrayData::Array(data) => ArrayArithmetic::sum(data),
            ArrayData::CsrMatrix(data) => ArrayArithmetic::sum(data),
            ArrayData::CsrNonCanonical(data) => ArrayArithmetic::sum(data),
            ArrayData::CscMatrix(data) => ArrayArithmetic::sum(data),
            ArrayData::DataFrame(_) => panic!("Cannot compute sum for DataFrame"),
        }
    }

    fn sum_axis(&self, axis: usize) -> Result<ArrayD<f64>> {
        match self {
            ArrayData::Array(data) => ArrayArithmetic::sum_axis(data, axis),
            ArrayData::CsrMatrix(data) => ArrayArithmetic::sum_axis(data, axis),
            ArrayData::CsrNonCanonical(data) => ArrayArithmetic::sum_axis(data, axis),
            ArrayData::CscMatrix(data) => ArrayArithmetic::sum_axis(data, axis),
            ArrayData::DataFrame(_) => bail!("Cannot compute sum for DataFrame"),
        }
    }

    fn min(&self) -> f64 {
        match self {
            ArrayData::Array(data) => ArrayArithmetic::min(data),
            ArrayData::CsrMatrix(data) => ArrayArithmetic::min(data),
            ArrayData::CsrNonCanonical(data) => ArrayArithmetic::min(data),
            ArrayData::CscMatrix(data) => ArrayArithmetic::min(data),
            ArrayData::DataFrame(_) => panic!("Cannot compute min for DataFrame"),
        }
    }

    fn max(&self) -> f64 {
        match self {
            ArrayData::Array(data) => ArrayArithmetic::max(data),
            ArrayData::CsrMatrix(data) => ArrayArithmetic::max(data),
            ArrayData::CsrNonCanonical(data) => ArrayArithmetic::max(data),
            ArrayData::CscMatrix(data) => ArrayArithmetic::max(data),
            ArrayData::DataFrame(_) => panic!("Cannot compute max for DataFrame"),
        }
    }
}

impl ReadableArray for ArrayData {
    fn get_shape<B: Backend>(container: &DataContainer<B>) -> Result<Shape> {
        match container.encoding_type()? {
            DataType::Categorical | DataType::Array(_) => DynArray::get_shape(container),
            DataType::CsrMatrix { .. } => DynIndSparseMatrix::get_shape(container),
            DataType::CscMatrix { .. } => DynIndSparseMatrix::get_shape(container),
            DataType::DataFrame => DataFrame::get_shape(container),
            ty => bail!("Cannot read shape information from type '{ty}'"),
        }
    }

    fn read_select<B, S>(container: &DataContainer<B>, info: &[S]) -> Result<Self>
    where
        B: Backend,
        S: AsRef<SelectInfoElem>,
    {
        match container.encoding_type()? {
            DataType::Categorical | DataType::Array(_) => {
                DynArray::read_select(container, info).map(ArrayData::Array)
            }
            // Like `read`: fall back for CSR data that sprs rejects
            DataType::CsrMatrix { .. } => DynIndSparseMatrix::read_select(container, info)
                .map(ArrayData::CsrMatrix)
                .or_else(|_| {
                    DynCsrNonCanonical::read_select(container, info).map(ArrayData::CsrNonCanonical)
                }),
            DataType::CscMatrix { .. } => {
                DynIndSparseMatrix::read_select(container, info).map(ArrayData::CscMatrix)
            }
            DataType::DataFrame => {
                DataFrame::read_select(container, info).map(ArrayData::DataFrame)
            }
            ty => bail!("Cannot read type '{ty:?}' as matrix data"),
        }
    }
}
impl WritableArray for ArrayData {}

impl WritableArray for &ArrayData {}

#[cfg(test)]
mod tests {
    use super::*;
    use sprs::CsMatI;

    #[test]
    fn test_dyn_ind_sparse_matrix_csr_csc_conversions() {
        let csr: CsMatI<f64, u32, u64> =
            CsMatI::new_csc((3, 3), vec![0, 1, 2, 3], vec![0, 1, 2], vec![1.0, 2.0, 3.0]);
        let data: ArrayData = csr.into();
        assert!(matches!(data, ArrayData::CscMatrix(_)));

        let csr2: CsMatI<f64, u32, u64> =
            CsMatI::new((3, 3), vec![0, 1, 2, 3], vec![0, 1, 2], vec![1.0, 2.0, 3.0]);
        let data2: ArrayData = csr2.into();
        assert!(matches!(data2, ArrayData::CsrMatrix(_)));
    }

    #[test]
    fn test_dyn_ind_sparse_matrix_try_from_arraydata() {
        let csr: CsMatI<f64, u32, u64> =
            CsMatI::new((3, 3), vec![0, 1, 2, 3], vec![0, 1, 2], vec![1.0, 2.0, 3.0]);
        let data: ArrayData = csr.clone().into();
        let extracted: CsMatI<f64, u32, u64> = CsMatI::try_from(data).unwrap();
        assert_eq!(csr.indptr(), extracted.indptr());
        assert_eq!(csr.indices(), extracted.indices());
        assert_eq!(csr.data(), extracted.data());
    }

    #[test]
    fn test_arraydata_stackable_vstack_sprs() {
        let csr1: CsMatI<f64, u32, u64> =
            CsMatI::new((2, 3), vec![0, 1, 2], vec![0, 1], vec![1.0, 2.0]);
        // a different index type, as when stacking files written by different tools
        let csr2: CsMatI<f64, i64, u64> = CsMatI::new((1, 3), vec![0, 1], vec![2], vec![3.0]);
        let d1: ArrayData = csr1.into();
        let d2: ArrayData = csr2.into();

        let stacked = ArrayData::vstack(vec![d1.clone(), d2].into_iter()).unwrap();

        if let ArrayData::CsrMatrix(DynIndSparseMatrix::U32(DynSparseMatrix::F64(m))) = stacked {
            assert_eq!(m.rows(), 3);
            assert_eq!(m.cols(), 3);
            assert_eq!(m.indptr().as_slice().unwrap(), &[0, 1, 2, 3]);
            assert_eq!(m.indices(), &[0, 1, 2]);
            assert_eq!(m.data(), &[1.0, 2.0, 3.0]);
        } else {
            panic!("Expected CsrMatrix of correct type");
        }

        // canonical and non-canonical (duplicate entry), in both orders
        let dup: ArrayData = DynCsrNonCanonical::from(CsrNonCanonical::from_csr_data(
            1,
            3,
            vec![0, 2],
            vec![1u64, 1],
            vec![4.0f64, 5.0],
        ))
        .into();
        for (items, indices) in [
            (vec![d1.clone(), dup.clone()], [0, 1, 1, 1]),
            (vec![dup, d1], [1, 1, 0, 1]),
        ] {
            let ArrayData::CsrNonCanonical(DynCsrNonCanonical::F64(m)) =
                ArrayData::vstack(items.into_iter()).unwrap()
            else {
                panic!("Expected CsrNonCanonical");
            };
            assert_eq!((m.nrows(), m.ncols()), (3, 3));
            assert_eq!(m.col_indices(), &indices);
        }
    }
}
