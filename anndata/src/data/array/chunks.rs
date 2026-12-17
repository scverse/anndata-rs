use crate::backend::{AttributeOp, Backend, BackendData, DataContainer, GroupOp, ScalarType};
use crate::data::SparseMatrixLayoutE;
use crate::data::{ArrayData, Element, array::DynArray, array::utils::ExtendableDataset};
use crate::{ArrayElem, Selectable};

use super::{CsrNonCanonical, DynCsrNonCanonical, DynIndSparseMatrix, DynSparseMatrix};
use crate::backend::get_default_write_config;
use anyhow::{Context, Result, bail};
use ndarray::{Array, Array1, ArrayD, ArrayView1, RemoveAxis};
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
    indptr: Vec<u64>,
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

                let ipt = mat.indptr();
                let indptr = ipt.as_slice().unwrap();
                let indices = mat.indices();
                let data = mat.data();

                indptr[..indptr.len() - 1].iter().for_each(|x| {
                    builder.indptr.push(*x + builder.nnz);
                });

                builder.nnz += *indptr.last().unwrap_or(&0);

                builder.data.add(Array::from_vec(data.to_vec()).into())?;

                builder.indices.extend(
                    0,
                    Array::from_vec(indices.iter().map(|&x| x.to_i64().unwrap()).collect()).view(),
                )?;

                Ok(())
            } else {
                bail!("All matrices must have the same number of columns");
            }
        }

        macro_rules! match_ind_sparse {
            ($mat:expr, $self:expr) => {
                match $mat {
                    DynIndSparseMatrix::I16(inner) => match_sparse!(inner, $self),
                    DynIndSparseMatrix::I32(inner) => match_sparse!(inner, $self),
                    DynIndSparseMatrix::I64(inner) => match_sparse!(inner, $self),
                    DynIndSparseMatrix::U16(inner) => match_sparse!(inner, $self),
                    DynIndSparseMatrix::U32(inner) => match_sparse!(inner, $self),
                    DynIndSparseMatrix::U64(inner) => match_sparse!(inner, $self),
                }
            };
        }

        macro_rules! match_sparse {
            ($mat:expr, $self:expr) => {
                match $mat {
                    DynSparseMatrix::I8(m) => helper($self, m),
                    DynSparseMatrix::I16(m) => helper($self, m),
                    DynSparseMatrix::I32(m) => helper($self, m),
                    DynSparseMatrix::I64(m) => helper($self, m),
                    DynSparseMatrix::U8(m) => helper($self, m),
                    DynSparseMatrix::U16(m) => helper($self, m),
                    DynSparseMatrix::U32(m) => helper($self, m),
                    DynSparseMatrix::U64(m) => helper($self, m),
                    DynSparseMatrix::F32(m) => helper($self, m),
                    DynSparseMatrix::F64(m) => helper($self, m),
                    DynSparseMatrix::Bool(m) => helper($self, m),
                    DynSparseMatrix::String(m) => helper($self, m),
                }
            };
        }

        match csr {
            ArrayData::CsrMatrix(mat) => match_ind_sparse!(mat, self),
            _ => bail!("Expected CsrMatrix"),
        }?;
        Ok(())
    }

    fn finish(mut self) -> Result<DataContainer<B>> {
        self.indices.finish()?;
        self.data.finish()?;
        self.indptr.push(self.nnz);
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
    fn write_by_chunk<B, G, I>(
        iter: I,
        location: &G,
        name: &str,
        format: Option<SparseMatrixLayoutE>,
    ) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>;
}

impl ArrayChunk for ArrayData {
    fn write_by_chunk<B, G, I>(
        iter: I,
        location: &G,
        name: &str,
        _format: Option<SparseMatrixLayoutE>,
    ) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>,
    {
        let mut iter = iter.peekable();
        match iter.peek().context("input iterator is empty")? {
            ArrayData::Array(_) => {
                DynArray::write_by_chunk(iter.map(|x| x.try_into().unwrap()), location, name, None)
            }
            ArrayData::CsrMatrix(_) | ArrayData::CsrNonCanonical(_) => {
                DynIndSparseMatrix::write_by_chunk(
                    iter.map(|x| x.try_into().unwrap()),
                    location,
                    name,
                    Some(SparseMatrixLayoutE::CSR),
                )
            }
            ArrayData::CscMatrix(_) => DynIndSparseMatrix::write_by_chunk(
                iter.map(|x| x.try_into().unwrap()),
                location,
                name,
                Some(SparseMatrixLayoutE::CSC),
            ),
            ArrayData::DataFrame(_) => todo!(),
        }
    }
}

impl ArrayChunk for DynArray {
    fn write_by_chunk<B, G, I>(
        iter: I,
        location: &G,
        name: &str,
        _format: Option<SparseMatrixLayoutE>,
    ) -> Result<DataContainer<B>>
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
                ArrayD::<$ty>::write_by_chunk(
                    iter.map(|x| x.try_into().unwrap()),
                    location,
                    name,
                    None,
                )
            };
        }
        crate::macros::dyn_match!(dtype, ScalarType, fun)
    }
}

impl<D: RemoveAxis, T: BackendData> ArrayChunk for Array<T, D> {
    fn write_by_chunk<B, G, I>(
        iter: I,
        location: &G,
        name: &str,
        _format: Option<SparseMatrixLayoutE>,
    ) -> Result<DataContainer<B>>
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
    fn write_by_chunk<B, G, I>(
        iter: I,
        location: &G,
        name: &str,
        _format: Option<SparseMatrixLayoutE>,
    ) -> Result<DataContainer<B>>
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
                    None,
                )
            };
        }
        crate::macros::dyn_match!(dtype, ScalarType, fun)
    }
}

impl<T: BackendData> ArrayChunk for CsrNonCanonical<T> {
    fn write_by_chunk<B, G, I>(
        mut iter: I,
        location: &G,
        name: &str,
        _format: Option<SparseMatrixLayoutE>,
    ) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>,
    {
        let mut group = location.new_group(name)?;
        group.new_attr("encoding-type", "csr_matrix")?;
        group.new_attr("encoding-version", "0.1.0")?;
        group.new_attr("h5sparse_format", "csr")?;

        let mut data: ExtendableDataset<B, T> =
            ExtendableDataset::with_capacity(&group, "data", 1000.into())?;
        let mut indices: ExtendableDataset<B, i64> =
            ExtendableDataset::with_capacity(&group, "indices", 1000.into())?;
        let mut indptr: Vec<i64> = Vec::new();
        let mut num_rows = 0;
        let mut num_cols: Option<usize> = None;
        let mut nnz = 0;

        iter.try_for_each(|csr| {
            let c = csr.ncols();
            if num_cols.is_none() {
                num_cols = Some(c);
            }
            if num_cols.unwrap() == c {
                num_rows += csr.nrows();
                let (indptr_, indices_, data_) = csr.csr_data();
                indptr_[..indptr_.len() - 1]
                    .iter()
                    .for_each(|x| indptr.push(i64::try_from(*x).unwrap() + nnz));
                nnz += *indptr_.last().unwrap_or(&0) as i64;
                data.extend(0, ArrayView1::from_shape(data_.len(), data_)?)?;
                indices.extend(
                    0,
                    ArrayView1::from_shape(indices_.len(), indices_)?
                        .mapv(|x| i64::try_from(x).unwrap())
                        .view(),
                )
            } else {
                bail!("All matrices must have the same number of columns");
            }
        })?;

        indices.finish()?;
        data.finish()?;
        indptr.push(nnz);
        group.new_array_dataset("indptr", indptr.into(), get_default_write_config())?;
        group.new_attr(
            "shape",
            [num_rows as u64, num_cols.unwrap_or(0) as u64].as_slice(),
        )?;
        Ok(DataContainer::Group(group))
    }
}

impl ArrayChunk for DynIndSparseMatrix {
    fn write_by_chunk<B, G, I>(
        iter: I,
        location: &G,
        name: &str,
        format: Option<SparseMatrixLayoutE>,
    ) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>,
    {
        let mut iter = iter.peekable();

        match iter.peek().context("Input iterator is empty")? {
            DynIndSparseMatrix::I16(_) => DynSparseMatrix::<i16>::write_by_chunk(
                iter.map(|x| x.try_into().unwrap()),
                location,
                name,
                format,
            ),
            DynIndSparseMatrix::I32(_) => DynSparseMatrix::<i32>::write_by_chunk(
                iter.map(|x| x.try_into().unwrap()),
                location,
                name,
                format,
            ),
            DynIndSparseMatrix::I64(_) => DynSparseMatrix::<i64>::write_by_chunk(
                iter.map(|x| x.try_into().unwrap()),
                location,
                name,
                format,
            ),
            DynIndSparseMatrix::U16(_) => DynSparseMatrix::<u16>::write_by_chunk(
                iter.map(|x| x.try_into().unwrap()),
                location,
                name,
                format,
            ),
            DynIndSparseMatrix::U32(_) => DynSparseMatrix::<u32>::write_by_chunk(
                iter.map(|x| x.try_into().unwrap()),
                location,
                name,
                format,
            ),
            DynIndSparseMatrix::U64(_) => DynSparseMatrix::<u64>::write_by_chunk(
                iter.map(|x| x.try_into().unwrap()),
                location,
                name,
                format,
            ),
        }
    }
}

impl<T: BackendData + SpIndex + num::Integer + num::FromPrimitive> ArrayChunk
    for DynSparseMatrix<T>
{
    fn write_by_chunk<B, G, I>(
        iter: I,
        location: &G,
        name: &str,
        format: Option<SparseMatrixLayoutE>,
    ) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>,
    {
        let mut iter = iter.peekable();

        macro_rules! write_sparse {
            ($type:ty) => {
                CsMatI::<$type, T, u64>::write_by_chunk(
                    iter.map(|x| x.try_into().unwrap()),
                    location,
                    name,
                    format,
                )
            };
        }

        match iter.peek().context("iterator is empty")? {
            DynSparseMatrix::I8(_) => write_sparse!(i8),
            DynSparseMatrix::I16(_) => write_sparse!(i16),
            DynSparseMatrix::I32(_) => write_sparse!(i32),
            DynSparseMatrix::I64(_) => write_sparse!(i64),
            DynSparseMatrix::U8(_) => write_sparse!(u8),
            DynSparseMatrix::U16(_) => write_sparse!(u16),
            DynSparseMatrix::U32(_) => write_sparse!(u32),
            DynSparseMatrix::U64(_) => write_sparse!(u64),
            DynSparseMatrix::F32(_) => write_sparse!(f32),
            DynSparseMatrix::F64(_) => write_sparse!(f64),
            DynSparseMatrix::Bool(_) => write_sparse!(bool),
            DynSparseMatrix::String(_) => write_sparse!(String),
        }
    }
}

impl<N: BackendData + std::fmt::Debug, T: BackendData + SpIndex + num::Integer + num::FromPrimitive>
    ArrayChunk for CsMatI<N, T, u64>
{
    fn write_by_chunk<B, G, I>(
        mut iter: I,
        location: &G,
        name: &str,
        format: Option<SparseMatrixLayoutE>,
    ) -> Result<DataContainer<B>>
    where
        I: Iterator<Item = Self>,
        B: Backend,
        G: GroupOp<B>,
    {
        let format = match format {
            Some(f) => f,
            None => bail!("Writing a sparse matrix requires passing a format type!"),
        };

        let (encoding, format) = match format {
            SparseMatrixLayoutE::CSR => ("csr_matrix", "csr"),
            SparseMatrixLayoutE::CSC => ("csc_matrix", "csc"),
            _ => {
                bail!("Writing a sparse matrix requires the type to be CSR or CSC, not {format:?}")
            }
        };

        let mut group = location.new_group(name)?;
        group.new_attr("encoding-type", encoding)?;
        group.new_attr("encoding-version", "0.1.0")?;
        group.new_attr("h5sparse_format", format)?;

        let mut indptr: ExtendableDataset<B, u64> =
            ExtendableDataset::with_capacity(&group, "indptr", 1000.into())?;
        let mut data: ExtendableDataset<B, N> =
            ExtendableDataset::with_capacity(&group, "data", 1000.into())?;
        let mut indices: ExtendableDataset<B, T> =
            ExtendableDataset::with_capacity(&group, "indices", 1000.into())?;

        let mut num_rows = 0;
        let mut num_cols: Option<usize> = None;
        let mut nnz = 0;

        let mut indptr_workspace: Vec<u64> = Vec::new();

        iter.try_for_each(|mat| {
            if format != if mat.is_csr() { "csr" } else { "csc" } {
                bail!("All matrices must have the same layout for now!");
            }

            if format == "csc" {
                let r = mat.rows();
                if num_rows == 0 {
                    num_rows = r;
                } else if num_rows != r {
                    bail!("All matrices must have the same number of rows");
                }

                let c = mat.cols();
                let prev_cols = num_cols.unwrap_or(0);
                num_cols = Some(prev_cols + c);

                let in_ptr_raw = mat.indptr();
                let (indptr_, indices_, data_) =
                    (in_ptr_raw.raw_storage(), mat.indices(), mat.data());

                indptr_workspace.clear();
                indptr_workspace.extend(indptr_[..indptr_.len() - 1].iter().map(|&x| x + nnz));
                indptr.extend(
                    0,
                    ArrayView1::from_shape(indptr_workspace.len(), &indptr_workspace)?,
                )?;

                nnz += *indptr_.last().unwrap_or(&0);

                data.extend(0, ArrayView1::from_shape(data_.len(), data_)?)?;

                indices.extend(0, ArrayView1::from_shape(indices_.len(), indices_)?)?;
            } else if format == "csr" {
                let c = mat.cols();
                if num_cols.is_none() {
                    num_cols = Some(c);
                }
                if num_cols.unwrap() == c {
                    num_rows += mat.rows();
                    let in_ptr_raw = mat.indptr();
                    let (indptr_, indices_, data_) =
                        (in_ptr_raw.raw_storage(), mat.indices(), mat.data());

                    indptr_workspace.clear();
                    indptr_workspace.extend(indptr_[..indptr_.len() - 1].iter().map(|&x| x + nnz));
                    indptr.extend(
                        0,
                        ArrayView1::from_shape(indptr_workspace.len(), &indptr_workspace)?,
                    )?;

                    nnz += *indptr_.last().unwrap_or(&0);

                    data.extend(0, ArrayView1::from_shape(data_.len(), data_)?)?;

                    indices.extend(0, ArrayView1::from_shape(indices_.len(), indices_)?)?;
                } else {
                    bail!("All matrices must have the same number of columns");
                }
            }
            Ok(())
        })?;

        // Write the final nnz value for indptr
        indptr_workspace.clear();
        indptr_workspace.push(nnz);
        indptr.extend(
            0,
            ArrayView1::from_shape(indptr_workspace.len(), &indptr_workspace)?,
        )?;
        indptr.finish()?;
        indices.finish()?;
        data.finish()?;

        group.new_attr(
            "shape",
            [num_rows as u64, num_cols.unwrap_or(0) as u64].as_slice(),
        )?;
        Ok(DataContainer::Group(group))
    }
}
