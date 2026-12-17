use crate::backend::{AttributeOp, Backend, BackendData, DataContainer, GroupOp, ScalarType};
use crate::data::{ArrayData, Element, array::DynArray, array::utils::ExtendableDataset};
use crate::{ArrayElem, Selectable};

use super::{CsrNonCanonical, DynCsrNonCanonical, DynIndSparseMatrix, DynSparseMatrix};
use crate::backend::get_default_write_config;
use anyhow::{Context, Result, bail};
use ndarray::{Array, Array1, ArrayD, ArrayView1, RemoveAxis};
use num::ToPrimitive;
use sprs::{CsMatI, SpIndex};

pub enum MatrixBuilder<B: Backend> {
    CsrMatrix(CsrMatrixBuilder<B>),
    Array(ArrayBuilder<B>),
}

impl<B: Backend> MatrixBuilder<B> {
    pub fn new_dense<G: GroupOp<B>>(location: &G, name: &str, dtype: ScalarType) -> Result<Self> {
        Ok(Self::Array(ArrayBuilder::new(location, name, dtype, 2)?))
    }

    pub fn new_sparse<G: GroupOp<B>>(location: &G, name: &str, dtype: ScalarType) -> Result<Self> {
        Ok(Self::CsrMatrix(CsrMatrixBuilder::new(
            location, name, dtype,
        )?))
    }

    pub fn add(&mut self, csr: ArrayData) -> Result<()> {
        match self {
            Self::CsrMatrix(builder) => builder.add(csr),
            Self::Array(builder) => builder.add(csr),
        }
    }

    pub fn finish(self) -> Result<ArrayElem<B>> {
        let container = match self {
            Self::CsrMatrix(builder) => builder.finish(),
            Self::Array(builder) => builder.finish(),
        }?;
        ArrayElem::try_from(container)
    }
}

pub struct CsrMatrixBuilder<B: Backend> {
    indices: ExtendableDataset<B, i64>,
    data: ArrayBuilder<B>,
    indptr: Vec<i64>,
    num_rows: usize,
    num_cols: Option<usize>,
    nnz: u64,
    group: B::Group,
}

impl<B: Backend> CsrMatrixBuilder<B> {
    fn new<G: GroupOp<B>>(location: &G, name: &str, dtype: ScalarType) -> Result<Self> {
        let mut group = location.new_group(name)?;
        group.new_attr("encoding-type", "csr_matrix")?;
        group.new_attr("encoding-version", "0.1.0")?;
        group.new_attr("h5sparse_format", "csr")?;

        let data = ArrayBuilder::new(&group, "data", dtype, 1)?;
        let indices: ExtendableDataset<B, i64> =
            ExtendableDataset::with_capacity(&group, "indices", 1000.into())?;

        Ok(Self {
            indices,
            data,
            indptr: Vec::new(),
            num_rows: 0,
            num_cols: None,
            nnz: 0,
            group,
        })
    }

    fn add(&mut self, csr: ArrayData) -> Result<()> {
        fn helper<B, T, V>(builder: &mut CsrMatrixBuilder<B>, mat: CsMatI<V, T, u64>) -> Result<()>
        where
            B: Backend,
            T: SpIndex + BackendData,
            V: BackendData + Clone,
            ArrayData: From<Array1<V>>,
        {
            let c = mat.cols();
            if builder.num_cols.is_none() {
                builder.num_cols = Some(c);
            }
            if builder.num_cols.unwrap() == c {
                builder.num_rows += mat.rows();
                let (indptr, indices, data) = mat.into_raw_storage();

                builder.indptr.extend(
                    indptr[..indptr.len() - 1]
                        .iter()
                        .map(|x| (x + builder.nnz).to_i64().unwrap()),
                );
                builder.nnz += *indptr.last().unwrap_or(&0);

                builder.data.add(Array::from_vec(data).into())?;
                builder.indices.extend(
                    0,
                    indices
                        .iter()
                        .map(|x| x.to_i64().unwrap())
                        .collect::<Array1<_>>()
                        .view(),
                )?;

                Ok(())
            } else {
                bail!("All matrices must have the same number of columns");
            }
        }

        let ArrayData::CsrMatrix(csr) = csr else {
            bail!("Expected CsrMatrix");
        };
        macro_rules! fun {
            ($variant:ident, $mat:expr) => {
                helper(self, $mat)
            };
        }
        macro_rules! fun_ind {
            ($variant:ident, $mat:expr) => {
                crate::macros::dyn_map!($mat, DynSparseMatrix, fun)
            };
        }
        crate::macros::dyn_index_map!(csr, DynIndSparseMatrix, fun_ind)
    }

    fn finish(mut self) -> Result<DataContainer<B>> {
        self.indices.finish()?;
        self.data.finish()?;
        self.indptr.push(self.nnz.to_i64().unwrap());
        self.group
            .new_array_dataset("indptr", self.indptr.into(), get_default_write_config())?;
        self.group.new_attr(
            "shape",
            [self.num_rows as u64, self.num_cols.unwrap_or(0) as u64].as_slice(),
        )?;
        Ok(DataContainer::Group(self.group))
    }
}

pub enum ArrayBuilder<B: Backend> {
    U8(ExtendableDataset<B, u8>),
    U16(ExtendableDataset<B, u16>),
    U32(ExtendableDataset<B, u32>),
    U64(ExtendableDataset<B, u64>),
    I8(ExtendableDataset<B, i8>),
    I16(ExtendableDataset<B, i16>),
    I32(ExtendableDataset<B, i32>),
    I64(ExtendableDataset<B, i64>),
    F32(ExtendableDataset<B, f32>),
    F64(ExtendableDataset<B, f64>),
    Bool(ExtendableDataset<B, bool>),
    String(ExtendableDataset<B, String>),
}

impl<B: Backend> ArrayBuilder<B> {
    fn new<G>(location: &G, name: &str, dtype: ScalarType, ndim: usize) -> Result<Self>
    where
        G: GroupOp<B>,
    {
        let chunk_size = vec![1000; ndim].into();
        macro_rules! fun {
            ($ty:ident) => {
                paste::paste! {
                    Self::[<$ty:camel>](ExtendableDataset::with_capacity(location, name, chunk_size)?)
                }
            };
        }
        Ok(crate::macros::dyn_match!(dtype, ScalarType, fun))
    }

    fn add(&mut self, array: ArrayData) -> Result<()> {
        macro_rules! fun {
            ($variant:ident, $data:expr) => {
                $data.extend(0, ArrayD::try_from(array)?.view())
            };
        }
        crate::macros::dyn_map!(self, Self, fun)
    }

    fn finish(self) -> Result<DataContainer<B>> {
        macro_rules! fun {
            (String, $data:expr) => {
                ($data.finish()?, "string-array")
            };
            ($variant:ident, $data:expr) => {
                ($data.finish()?, "array")
            };
        }
        let (dataset, encoding_type) = crate::macros::dyn_map!(self, Self, fun);
        let mut container = DataContainer::<B>::Dataset(dataset);
        container.new_attr("encoding-type", encoding_type)?;
        container.new_attr("encoding-version", "0.2.0")?;
        Ok(container)
    }
}

pub trait ArrayChunk: Selectable {
    fn write_by_chunk<B, G, I>(iter: I, location: &G, name: &str) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>;
}

impl ArrayChunk for ArrayData {
    fn write_by_chunk<B, G, I>(iter: I, location: &G, name: &str) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>,
    {
        let mut iter = iter.peekable();
        match iter.peek().context("input iterator is empty")? {
            ArrayData::Array(_) => {
                DynArray::write_by_chunk(iter.map(|x| x.try_into().unwrap()), location, name)
            }
            // shortcut: the first chunk picks the writer, so mixing canonical and
            // non-canonical CSR chunks panics. Upgrade if chunked reads of files with
            // duplicate indices need to be rewritten.
            ArrayData::CsrNonCanonical(_) => DynCsrNonCanonical::write_by_chunk(
                iter.map(|x| {
                    x.try_into()
                        .expect("cannot mix non-canonical and canonical CSR chunks")
                }),
                location,
                name,
            ),
            ArrayData::CsrMatrix(_) | ArrayData::CscMatrix(_) => {
                DynIndSparseMatrix::write_by_chunk(
                    iter.map(|x| {
                        x.try_into()
                            .expect("all sparse chunks must be canonical and of one layout")
                    }),
                    location,
                    name,
                )
            }
            ArrayData::DataFrame(_) => todo!(),
        }
    }
}

impl ArrayChunk for DynArray {
    fn write_by_chunk<B, G, I>(iter: I, location: &G, name: &str) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>,
    {
        let mut iter = iter.peekable();
        let dtype = iter
            .peek()
            .context("input iterator is empty")?
            .data_type()
            .scalar_type()
            .expect("Dyn* types always have a scalar type");
        macro_rules! fun {
            ($ty:ty) => {
                ArrayD::<$ty>::write_by_chunk(iter.map(|x| x.try_into().unwrap()), location, name)
            };
        }
        crate::macros::dyn_match!(dtype, ScalarType, fun)
    }
}

impl<D: RemoveAxis, T: BackendData> ArrayChunk for Array<T, D> {
    fn write_by_chunk<B, G, I>(iter: I, location: &G, name: &str) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>,
    {
        let mut iter = iter.peekable();
        let chunk_size = iter
            .peek()
            .unwrap()
            .shape()
            .iter()
            .map(|&x| x.min(1000))
            .collect();
        let mut data: ExtendableDataset<B, T> =
            ExtendableDataset::with_capacity(location, name, chunk_size)?;

        iter.try_for_each(|x| data.extend(0, x.view()))?;
        let dataset = data.finish()?;
        let encoding_type = if T::DTYPE == ScalarType::String {
            "string-array"
        } else {
            "array"
        };
        let mut container = DataContainer::<B>::Dataset(dataset);
        container.new_attr("encoding-type", encoding_type)?;
        container.new_attr("encoding-version", "0.2.0")?;
        Ok(container)
    }
}

impl ArrayChunk for DynCsrNonCanonical {
    fn write_by_chunk<B, G, I>(iter: I, location: &G, name: &str) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>,
    {
        let mut iter = iter.peekable();
        let dtype = iter
            .peek()
            .context("input iterator is empty")?
            .data_type()
            .scalar_type()
            .expect("Dyn* types always have a scalar type");
        macro_rules! fun {
            ($ty:ty) => {
                CsrNonCanonical::<$ty>::write_by_chunk(
                    iter.map(|x| x.try_into().unwrap()),
                    location,
                    name,
                )
            };
        }
        crate::macros::dyn_match!(dtype, ScalarType, fun)
    }
}

impl<T: BackendData> ArrayChunk for CsrNonCanonical<T> {
    fn write_by_chunk<B, G, I>(iter: I, location: &G, name: &str) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>,
    {
        let mut writer = CompressedWriter::new(location, name, true)?;
        for csr in iter {
            let (indptr, indices, data) = csr.csr_data();
            writer.add(csr.nrows(), csr.ncols(), indptr, indices, data)?;
        }
        writer.finish()
    }
}

impl ArrayChunk for DynIndSparseMatrix {
    fn write_by_chunk<B, G, I>(iter: I, location: &G, name: &str) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>,
    {
        let mut iter = iter.peekable();
        macro_rules! fun {
            ($variant:ident, $first:expr) => {
                DynSparseMatrix::write_by_chunk(
                    iter.map(|x| match x {
                        DynIndSparseMatrix::$variant(x) => x,
                        _ => panic!("all chunks must have the same index type"),
                    }),
                    location,
                    name,
                )
            };
        }
        let first = iter.peek().context("input iterator is empty")?;
        crate::macros::dyn_index_map!(first, DynIndSparseMatrix, fun)
    }
}

impl<T: BackendData + SpIndex + num::Integer + num::FromPrimitive> ArrayChunk
    for DynSparseMatrix<T>
{
    fn write_by_chunk<B, G, I>(iter: I, location: &G, name: &str) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>,
    {
        let mut iter = iter.peekable();
        let dtype = iter
            .peek()
            .context("input iterator is empty")?
            .data_type()
            .scalar_type()
            .expect("Dyn* types always have a scalar type");
        macro_rules! fun {
            ($ty:ty) => {
                CsMatI::<$ty, T, u64>::write_by_chunk(
                    iter.map(|x| x.try_into().unwrap()),
                    location,
                    name,
                )
            };
        }
        crate::macros::dyn_match!(dtype, ScalarType, fun)
    }
}

impl<N: BackendData + std::fmt::Debug, T: BackendData + SpIndex + num::Integer + num::FromPrimitive>
    ArrayChunk for CsMatI<N, T, u64>
{
    fn write_by_chunk<B, G, I>(iter: I, location: &G, name: &str) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>,
    {
        let mut iter = iter.peekable();
        // An empty iterator writes an empty CSR matrix.
        let is_csr = iter.peek().is_none_or(|m| m.is_csr());
        let mut writer = CompressedWriter::new(location, name, is_csr)?;
        for mat in iter {
            if mat.is_csr() != is_csr {
                bail!("All matrices must have the same layout for now!");
            }
            let (outer, inner) = if is_csr {
                (mat.rows(), mat.cols())
            } else {
                (mat.cols(), mat.rows())
            };
            let indptr = mat.indptr();
            writer.add(
                outer,
                inner,
                indptr.raw_storage(),
                mat.indices(),
                mat.data(),
            )?;
        }
        writer.finish()
    }
}

/// Writes CSR or CSC chunks stacked along the outer (compressed) axis.
struct CompressedWriter<B: Backend, N> {
    group: B::Group,
    is_csr: bool,
    // i64 like anndata, since nnz is only known at the end
    indptr: ExtendableDataset<B, i64>,
    indices: ExtendableDataset<B, i64>,
    data: ExtendableDataset<B, N>,
    num_outer: usize,
    num_inner: Option<usize>,
    nnz: u64,
    workspace: Vec<i64>,
}

impl<B: Backend, N: BackendData> CompressedWriter<B, N> {
    fn new<G: GroupOp<B>>(location: &G, name: &str, is_csr: bool) -> Result<Self> {
        let format = if is_csr { "csr" } else { "csc" };
        let mut group = location.new_group(name)?;
        group.new_attr("encoding-type", format!("{format}_matrix").as_str())?;
        group.new_attr("encoding-version", "0.1.0")?;
        group.new_attr("h5sparse_format", format)?;
        Ok(Self {
            indptr: ExtendableDataset::with_capacity(&group, "indptr", 1000.into())?,
            indices: ExtendableDataset::with_capacity(&group, "indices", 1000.into())?,
            data: ExtendableDataset::with_capacity(&group, "data", 1000.into())?,
            group,
            is_csr,
            num_outer: 0,
            num_inner: None,
            nnz: 0,
            workspace: Vec::new(),
        })
    }

    /// Append a chunk with `outer` lanes; its `indptr` must start at 0.
    fn add<T: SpIndex>(
        &mut self,
        outer: usize,
        inner: usize,
        indptr: &[u64],
        indices: &[T],
        data: &[N],
    ) -> Result<()> {
        if *self.num_inner.get_or_insert(inner) != inner {
            bail!(
                "All matrices must have the same number of {}",
                if self.is_csr { "columns" } else { "rows" }
            );
        }
        self.num_outer += outer;
        self.workspace.clear();
        self.workspace.extend(
            indptr[..indptr.len() - 1]
                .iter()
                .map(|&x| (x + self.nnz).to_i64().unwrap()),
        );
        self.indptr.extend(0, ArrayView1::from(&self.workspace))?;
        self.nnz += indptr.last().copied().unwrap_or(0);
        self.data.extend(0, ArrayView1::from(data))?;
        self.workspace.clear();
        self.workspace
            .extend(indices.iter().map(|x| x.index().to_i64().unwrap()));
        self.indices.extend(0, ArrayView1::from(&self.workspace))?;
        Ok(())
    }

    fn finish(mut self) -> Result<DataContainer<B>> {
        self.indptr
            .extend(0, ArrayView1::from(&[self.nnz.to_i64().unwrap()]))?;
        self.indptr.finish()?;
        self.indices.finish()?;
        self.data.finish()?;
        let (outer, inner) = (self.num_outer as u64, self.num_inner.unwrap_or(0) as u64);
        let shape = if self.is_csr {
            [outer, inner]
        } else {
            [inner, outer]
        };
        self.group.new_attr("shape", shape.as_slice())?;
        Ok(DataContainer::Group(self.group))
    }
}
