mod datatype;
use crate::data::{
    DynArray, SelectInfo, SelectInfoBounds, SelectInfoElem, SelectInfoElemBounds, Shape,
};
pub use datatype::{BackendData, DataType, ScalarType};

use anyhow::{Result, bail};
use core::fmt::{Debug, Formatter};
use ndarray::{Array, CowArray, Dimension, Ix0, IxDyn, arr0};
use serde::Deserialize;
pub use serde_json::Value;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// The error of [`GroupOp::open_group`] and [`GroupOp::open_dataset`],
/// telling a missing group or dataset apart from other failures.
#[derive(Debug)]
pub enum IoError {
    /// There is no group or dataset with this name.
    NotFound(String),
    /// It could not be opened for another reason.
    Other(anyhow::Error),
}

impl std::fmt::Display for IoError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFound(name) => write!(f, "no group or dataset named {name:?}"),
            Self::Other(e) => std::fmt::Display::fmt(e, f),
        }
    }
}

impl std::error::Error for IoError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::NotFound(_) => None,
            Self::Other(e) => e.source(),
        }
    }
}

impl From<anyhow::Error> for IoError {
    fn from(e: anyhow::Error) -> Self {
        Self::Other(e)
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Compression {
    Gzip(u8),
    Zst(u8),
}

#[derive(Debug, Clone)]
pub struct WriteConfig {
    pub compression: Option<Compression>,
    pub block_size: Option<Shape>,
}

impl Default for WriteConfig {
    fn default() -> Self {
        Self {
            compression: Some(Compression::Zst(5)),
            block_size: None,
        }
    }
}

impl WriteConfig {
    /// Fill in the block size and drop compression for tiny arrays, given the dataset's shape.
    pub(crate) fn for_shape(self, shape: &[usize]) -> Self {
        let block_size = self.block_size.unwrap_or_else(|| {
            if shape.len() == 1 {
                shape[0].min(16384).into()
            } else {
                shape.iter().map(|&x| x.min(128)).collect::<Vec<_>>().into()
            }
        });
        let compression = if shape.iter().product::<usize>() > 128 {
            self.compression
        } else {
            None
        };
        Self {
            compression,
            block_size: Some(block_size),
        }
    }
}

/// Rows of the first axis to convert at once when casting while reading or writing:
/// about a million elements, rounded up to whole storage blocks so each is accessed once.
/// Smaller pieces make the per-call overhead dominate.
pub(crate) fn cast_block_rows(block_shape: Option<Shape>, row_size: usize) -> usize {
    let rows = ((1 << 20) / row_size.max(1)).max(1);
    block_shape.map_or(rows, |b| rows.next_multiple_of(b[0].max(1)))
}

/// Split `range` into pieces aligned to blocks of `block` rows, so each block is accessed once.
pub(crate) fn block_ranges(
    range: std::ops::Range<usize>,
    block: usize,
) -> impl Iterator<Item = std::ops::Range<usize>> {
    let std::ops::Range { start, end } = range;
    (start / block * block..end)
        .step_by(block)
        .map(move |s| s.max(start)..(s + block).min(end))
        .filter(|r| !r.is_empty())
}

thread_local! {
    static DEFAULT_WRITE_CONFIG: RefCell<WriteConfig> = RefCell::new(WriteConfig::default());
}

/// Set the default write configuration for all subsequent write operations.
pub fn set_default_write_config(config: WriteConfig) {
    DEFAULT_WRITE_CONFIG.with(|c| *c.borrow_mut() = config);
}

/// Get the current default write configuration.
#[must_use]
pub fn get_default_write_config() -> WriteConfig {
    DEFAULT_WRITE_CONFIG.with(|c| c.borrow().clone())
}

pub trait Backend: 'static {
    /// The name of the backend.
    const NAME: &'static str;

    /// Data store
    type Store: StoreOp<Self> + GroupOp<Self> + Clone + Send + Sync;

    /// Groups work like directories and can contain groups or datasets.
    type Group: GroupOp<Self> + AttributeOp<Self> + Send + Sync;

    /// Datasets store multi-dimensional arrays.
    type Dataset: DatasetOp<Self> + AttributeOp<Self> + Send + Sync;

    /// Create a new file at the given path.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be created at `path`, e.g. it already exists or the location is not writable.
    fn new<P: AsRef<Path>>(path: P) -> Result<Self::Store>;

    /// Opens a file as read-only, file must exist.
    ///
    /// # Errors
    ///
    /// Returns an error if the file does not exist or cannot be opened.
    fn open<P: AsRef<Path>>(path: P) -> Result<Self::Store>;

    /// Opens a file as read/write, file must exist.
    ///
    /// # Errors
    ///
    /// Returns an error if the file does not exist or cannot be opened for writing.
    fn open_rw<P: AsRef<Path>>(path: P) -> Result<Self::Store>;
}

pub trait StoreOp<B: Backend + ?Sized> {
    /// Returns the file path.
    fn filename(&self) -> PathBuf;

    /// Close the file.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to close the file.
    fn close(self) -> Result<()>;
}

pub trait GroupOp<B: Backend + ?Sized> {
    /// List all groups and datasets in this group.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to list the group's children.
    fn list(&self) -> Result<Vec<String>>;

    /// Create a new group.
    ///
    /// # Errors
    ///
    /// Returns an error if the group cannot be created, e.g. `name` already exists.
    fn new_group(&self, name: &str) -> Result<B::Group>;

    /// Open an existing group.
    ///
    /// # Errors
    ///
    /// Returns [`IoError::NotFound`] if the group does not exist,
    /// or [`IoError::Other`] if it cannot be opened.
    fn open_group(&self, name: &str) -> Result<B::Group, IoError>;

    /// Create an empty dataset holding an array value.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataset cannot be created, e.g. `name` already exists.
    fn new_empty_dataset<T: BackendData>(
        &self,
        name: &str,
        shape: &Shape,
        config: WriteConfig,
    ) -> Result<B::Dataset>;
    /// Open an existing dataset.
    ///
    /// # Errors
    ///
    /// Returns [`IoError::NotFound`] if the dataset does not exist,
    /// or [`IoError::Other`] if it cannot be opened.
    fn open_dataset(&self, name: &str) -> Result<B::Dataset, IoError>;

    /// Delete a group or dataset.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to delete `name`.
    fn delete(&self, name: &str) -> Result<()>;

    /// Check if a group or dataset exists.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to check for `name`.
    fn exists(&self, name: &str) -> Result<bool>;

    /// Create a dataset named `name` and write `arr` to it.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataset cannot be created or the array cannot be written.
    fn new_array_dataset<D, Dim>(
        &self,
        name: &str,
        arr: CowArray<'_, D, Dim>,
        config: WriteConfig,
    ) -> Result<B::Dataset>
    where
        D: BackendData,
        Dim: Dimension,
    {
        let shape = arr.shape();
        let config = config.for_shape(shape);
        let dataset = self.new_empty_dataset::<D>(name, &shape.into(), config)?;
        dataset.write_array(arr)?;
        Ok(dataset)
    }

    /// Create a scalar dataset named `name` holding `data`.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataset cannot be created or the scalar cannot be written.
    fn new_scalar_dataset<D: BackendData>(&self, name: &str, data: &D) -> Result<B::Dataset> {
        self.new_array_dataset(name, arr0(data.clone()).into(), get_default_write_config())
    }
}

pub trait AttributeOp<B: Backend + ?Sized> {
    /// Returns the Root.
    ///
    /// # Errors
    ///
    /// Returns an error if the store cannot be obtained from the backend.
    fn store(&self) -> Result<B::Store>;

    /// Returns the path of the location relative to the file root.
    fn path(&self) -> PathBuf;

    /// Write a attribute at a given location.
    ///
    /// # Errors
    ///
    /// Returns an error if the attribute cannot be written.
    fn new_json_attr(&mut self, name: &str, value: &Value) -> Result<()>;

    /// Read the attribute `name` as a JSON value.
    ///
    /// # Errors
    ///
    /// Returns an error if the attribute does not exist or cannot be read.
    fn get_json_attr(&self, name: &str) -> Result<Value>;

    /// Read the attribute `name` and deserialize it into `T`.
    ///
    /// # Errors
    ///
    /// Returns an error if the attribute does not exist, cannot be read, or cannot be deserialized into `T`.
    fn get_attr<'de, T>(&self, name: &str) -> Result<T>
    where
        T: Deserialize<'de>,
    {
        let value = self.get_json_attr(name)?;
        T::deserialize(value).map_err(Into::into)
    }

    /// Write the attribute `name` from any value convertible to JSON.
    ///
    /// # Errors
    ///
    /// Returns an error if the attribute cannot be written.
    fn new_attr<T: Into<Value>>(&mut self, name: &str, value: T) -> Result<()> {
        self.new_json_attr(name, &value.into())
    }
}

pub trait DatasetOp<B: Backend + ?Sized> {
    // Required methods

    /// The scalar type of the stored elements.
    ///
    /// # Errors
    ///
    /// Returns an error if the dtype cannot be read from the backend.
    fn dtype(&self) -> Result<ScalarType>;
    fn shape(&self) -> Shape;
    /// Resize the dataset to `shape`.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataset cannot be resized to `shape`.
    fn reshape(&mut self, shape: &Shape) -> Result<()>;

    /// The shape of the blocks the dataset is stored in, each best written in one call.
    /// `None` if the whole dataset is best written in one call.
    fn write_block_shape(&self) -> Option<Shape> {
        None
    }

    /// Write `arr` into the part of the dataset given by `selection`.
    ///
    /// # Errors
    ///
    /// Returns an error if the selection is invalid for the dataset or the backend fails to write.
    fn write_array_slice<S, T, D>(&self, arr: CowArray<'_, T, D>, selection: &[S]) -> Result<()>
    where
        T: BackendData,
        S: AsRef<SelectInfoElem>,
        D: Dimension;

    /// Read the part of the dataset given by `selection`.
    ///
    /// # Errors
    ///
    /// Returns an error if the selection is invalid for the dataset or the backend fails to read.
    fn read_array_slice<T: BackendData, S, D>(&self, selection: &[S]) -> Result<Array<T, D>>
    where
        S: AsRef<SelectInfoElem>,
        D: Dimension;

    // Optional methods

    /// Read the part of the dataset given by `selection` with its stored dtype.
    ///
    /// # Errors
    ///
    /// Returns an error if the selection is invalid, the dtype cannot be determined, or the backend fails to read.
    fn read_dyn_array_slice<S>(&self, selection: &[S]) -> Result<DynArray>
    where
        S: AsRef<SelectInfoElem>,
    {
        macro_rules! fun {
            ($ty:ty) => {
                self.read_array_slice::<$ty, _, IxDyn>(selection)?.into()
            };
        }
        Ok(crate::macros::dyn_match!(self.dtype()?, ScalarType, fun))
    }

    /// Read the part of the dataset given by `selection`, converting to `T`.
    ///
    /// A contiguous range of the first axis is converted in pieces of whole storage blocks
    /// (Zarr shards, HDF5 chunks) of about a million elements,
    /// so the unconverted data is never all in memory.
    /// Other selections are converted at once.
    ///
    /// # Errors
    ///
    /// Returns an error if the selection is invalid, the backend fails to read, or the data cannot be converted to `T`.
    fn read_array_slice_cast<T, D, S>(&self, selection: &[S]) -> Result<Array<T, D>>
    where
        T: BackendData,
        D: Dimension,
        S: AsRef<SelectInfoElem>,
    {
        if self.dtype()? == T::DTYPE {
            return self.read_array_slice(selection);
        }
        let shape = self.shape();
        let bounds = SelectInfoBounds::new(&selection, &shape)?;
        let Some(SelectInfoElemBounds::Slice(first)) = bounds.iter().next().filter(|s| match s {
            SelectInfoElemBounds::Slice(s) => s.step == 1,
            SelectInfoElemBounds::Index(_) => false,
        }) else {
            // Scalars and index selections are converted at once:
            // in pieces, index selections would decompress the same blocks repeatedly.
            let arr = T::from_dyn_arr(self.read_dyn_array_slice(selection)?)?;
            return Ok(arr.into_dimensionality()?);
        };
        let out_shape = bounds.out_shape();
        let block = cast_block_rows(
            self.write_block_shape(),
            out_shape.as_ref()[1..].iter().product(),
        );
        let rest = selection.get(1..).unwrap_or_default();
        let mut data = Vec::with_capacity(bounds.out_size());
        for piece in block_ranges(first.start..first.end, block) {
            let piece = SelectInfoElem::from(piece);
            let sel: Vec<SelectInfoElem> = std::iter::once(piece)
                .chain(rest.iter().map(|s| s.as_ref().clone()))
                .collect();
            let arr = T::from_dyn_arr(self.read_dyn_array_slice(&sel)?)?;
            // iterating an `ArrayD` is slow, so move the buffer when it is in logical order
            if arr.is_standard_layout() {
                data.append(&mut arr.into_raw_vec_and_offset().0);
            } else {
                data.extend(arr);
            }
        }
        Ok(Array::from_shape_vec(out_shape.as_ref(), data)?.into_dimensionality()?)
    }

    /// Read the whole dataset.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the dataset or `D` does not match its dimensionality.
    fn read_array<T: BackendData, D>(&self) -> Result<Array<T, D>>
    where
        D: Dimension,
    {
        self.read_array_slice(SelectInfo::full_slice(self.shape().ndim()).as_ref())
    }

    /// Read the whole dataset with its stored dtype.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the dataset.
    fn read_dyn_array(&self) -> Result<DynArray> {
        self.read_dyn_array_slice(SelectInfo::full_slice(self.shape().ndim()).as_ref())
    }

    /// Read the whole dataset, converting to `T`.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the dataset or the data cannot be converted to `T`.
    fn read_array_cast<T, D>(&self) -> Result<Array<T, D>>
    where
        T: BackendData,
        D: Dimension,
    {
        self.read_array_slice_cast(SelectInfo::full_slice(self.shape().ndim()).as_ref())
    }

    /// Read the dataset as a scalar.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataset is not a scalar or the backend fails to read it.
    fn read_scalar<T: BackendData>(&self) -> Result<T> {
        self.read_array::<T, Ix0>().map(Array::into_scalar)
    }

    /// Write `arr` over the whole dataset.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to write the array.
    fn write_array<D, Dim>(&self, arr: CowArray<'_, D, Dim>) -> Result<()>
    where
        D: BackendData,
        Dim: Dimension,
    {
        let ndim = arr.ndim();
        self.write_array_slice(arr, SelectInfo::full_slice(ndim).as_ref())
    }
}

#[derive(Default)]
pub enum DataContainer<B: Backend> {
    Group(B::Group),
    Dataset(B::Dataset),
    #[default]
    Null,
}

impl<B: Backend> Debug for DataContainer<B> {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result<(), std::fmt::Error> {
        match self {
            DataContainer::Group(g) => write!(f, "Group({:?})", g.path()),
            DataContainer::Dataset(d) => write!(f, "Dataset({:?})", d.path()),
            DataContainer::Null => write!(f, "Null"),
        }
    }
}

impl<B: Backend> AttributeOp<B> for DataContainer<B> {
    fn store(&self) -> Result<B::Store> {
        match self {
            DataContainer::Group(g) => g.store(),
            DataContainer::Dataset(d) => d.store(),
            DataContainer::Null => bail!("Null container"),
        }
    }
    fn path(&self) -> PathBuf {
        match self {
            DataContainer::Group(g) => g.path(),
            DataContainer::Dataset(d) => d.path(),
            DataContainer::Null => PathBuf::new(),
        }
    }

    fn new_json_attr(&mut self, name: &str, value: &Value) -> Result<()> {
        match self {
            DataContainer::Group(g) => g.new_json_attr(name, value),
            DataContainer::Dataset(d) => d.new_json_attr(name, value),
            DataContainer::Null => bail!("Null container"),
        }
    }
    fn get_json_attr(&self, name: &str) -> Result<Value> {
        match self {
            DataContainer::Group(g) => g.get_json_attr(name),
            DataContainer::Dataset(d) => d.get_json_attr(name),
            DataContainer::Null => bail!("Null container"),
        }
    }
}

impl<B: Backend> DataContainer<B> {
    /// Open the group or dataset `name`.
    ///
    /// # Errors
    ///
    /// Returns [`IoError::NotFound`] if `name` does not exist in the group,
    /// or [`IoError::Other`] if it can be opened neither as a dataset nor as a group.
    pub fn open<G: GroupOp<B>>(group: &G, name: &str) -> Result<Self, IoError> {
        match group.open_dataset(name) {
            Ok(d) => Ok(DataContainer::Dataset(d)),
            Err(e1) => match group.open_group(name) {
                Ok(g) => Ok(DataContainer::Group(g)),
                Err(IoError::NotFound(_)) if matches!(e1, IoError::NotFound(_)) => {
                    Err(IoError::NotFound(name.to_owned()))
                }
                Err(e2) => Err(IoError::Other(anyhow::Error::from(e2).context(e1).context(
                    format!("Error opening group or dataset named '{name}' in group"),
                ))),
            },
        }
    }

    /// Delete the container from its store.
    ///
    /// # Errors
    ///
    /// Returns an error if the container is `Null` or the backend fails to delete it.
    pub fn delete(container: &DataContainer<B>) -> Result<()> {
        container
            .store()?
            .delete(&container.path().to_string_lossy())
    }

    /// The encoding type of the container.
    ///
    /// # Errors
    ///
    /// Returns an error if the container is `Null`, the encoding type is unsupported, or the backend fails to read the required attributes or datasets.
    pub fn encoding_type(&self) -> Result<DataType> {
        let enc = match self {
            DataContainer::Group(group) => group
                .get_attr("encoding-type")
                .unwrap_or("dict".to_string()),
            DataContainer::Dataset(dataset) => dataset
                .get_attr("encoding-type")
                .unwrap_or("numeric-scalar".to_string()),
            DataContainer::Null => bail!("Null container"),
        };
        let ty = match enc.as_str() {
            "string" => DataType::Scalar(ScalarType::String),
            "numeric-scalar" => DataType::Scalar(self.as_dataset()?.dtype()?),
            "categorical" => DataType::Categorical,
            "string-array" => DataType::Array(ScalarType::String),
            "array" => DataType::Array(self.as_dataset()?.dtype()?),
            "csc_matrix" => DataType::CscMatrix {
                dtype: self.as_group()?.open_dataset("data")?.dtype()?,
                index_dtype: self.as_group()?.open_dataset("indices")?.dtype()?,
            },
            "csr_matrix" => DataType::CsrMatrix {
                dtype: self.as_group()?.open_dataset("data")?.dtype()?,
                index_dtype: self.as_group()?.open_dataset("indices")?.dtype()?,
            },
            "dataframe" => DataType::DataFrame,
            "mapping" | "dict" => DataType::Mapping,
            "nullable-integer" | "nullable-boolean" => DataType::NullableArray,
            ty => bail!("the anndata file contains an unsupported encoding type: '{ty}'"),
        };
        Ok(ty)
    }

    /// The container as a group.
    ///
    /// # Errors
    ///
    /// Returns an error if the container is not a group.
    pub fn as_group(&self) -> Result<&B::Group> {
        match self {
            Self::Group(x) => Ok(x),
            _ => bail!("Expecting Group"),
        }
    }

    /// The container as a dataset.
    ///
    /// # Errors
    ///
    /// Returns an error if the container is not a dataset.
    pub fn as_dataset(&self) -> Result<&B::Dataset> {
        match self {
            Self::Dataset(x) => Ok(x),
            _ => bail!("Expecting Dataset"),
        }
    }
}

/// Open every child of `group` in parallel and convert it with `f`.
///
/// # Errors
///
/// Returns an error if the group cannot be listed or any child fails to open or convert.
pub fn read_containers<B: Backend, T: Send>(
    group: &B::Group,
    f: impl Fn(DataContainer<B>) -> Result<T> + Sync + Send,
) -> Result<HashMap<String, T>> {
    use rayon::prelude::*;
    group
        .list()?
        .into_par_iter()
        .map(|k| {
            let v = f(DataContainer::open(group, &k)?)?;
            Ok((k, v))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::block_ranges;

    #[test]
    fn test_block_ranges() {
        let r = |range, block| block_ranges(range, block).collect::<Vec<_>>();
        assert_eq!(r(5..14, 4), [5..8, 8..12, 12..14]);
        assert_eq!(r(0..8, 4), [0..4, 4..8]);
        assert_eq!(r(5..5, 4), [] as [std::ops::Range<usize>; 0]);
    }
}
