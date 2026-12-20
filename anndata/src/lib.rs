//! A high-performance, out-of-core implementation of the `AnnData` format.
//!
//! Supports HDF5 (`.h5ad`) and Zarr V3 stores, including Zarr stores on cloud storage.
//!
//! # Backend selection
//!
//! [`AnnData`] is generic over a [`Backend`]. Pick one for your file format:
//!
//! - **HDF5**: `anndata_hdf5::H5` (`.h5ad` files).
//! - **Zarr**: `anndata_zarr::Zarr` (Zarr V3 stores).
//!
//! # Opening files
//!
//! ```no_run
//! use anndata::{AnnData, AnnDataOp, Backend};
//! use anndata_hdf5::H5;
//! use anndata_zarr::Zarr;
//!
//! # fn main() -> anyhow::Result<()> {
//! let adata = AnnData::<H5>::open(H5::open("data.h5ad")?)?;
//! println!("Rows: {}, Cols: {}", adata.n_obs()?, adata.n_vars()?);
//!
//! // Zarr stores can be local paths or `s3://` / `http(s)://` URIs.
//! let local = AnnData::<Zarr>::open(Zarr::open("data.zarr")?)?;
//! let remote = AnnData::<Zarr>::open(Zarr::open("s3://bucket/data.zarr")?)?;
//! # Ok(())
//! # }
//! ```
//!
//! # Accessing data
//!
//! Data is loaded **lazily**: accessing a field returns a proxy object,
//! and data is only read when you call `.read()`.
//!
//! ```no_run
//! # use anndata::{AnnData, AnnDataOp, ArrayData, ArrayElemOp, AxisArraysOp, Backend};
//! # use anndata_hdf5::H5;
//! # fn main() -> anyhow::Result<()> {
//! # let adata = AnnData::<H5>::open(H5::open("data.h5ad")?)?;
//! let x: ArrayData = adata.x()?.read()?.unwrap();
//! let obs = adata.read_obs()?;
//! let pca: ArrayData = adata.obsm()?.get_item("X_pca")?.unwrap();
//! # Ok(())
//! # }
//! ```
//!
//! # Subsetting
//!
//! Subset in place, or write a subset to a new file:
//!
//! ```no_run
//! # use anndata::{AnnData, Backend};
//! # use anndata_hdf5::H5;
//! use anndata::data::SelectInfoElem;
//!
//! # fn main() -> anyhow::Result<()> {
//! # let adata = AnnData::<H5>::open(H5::open("data.h5ad")?)?;
//! // First 100 observations, all variables
//! let selection = [SelectInfoElem::from(0..100), SelectInfoElem::full()];
//! adata.write_select::<H5, _, _>(&selection, "subset.h5ad")?;
//! adata.subset(&selection)?;
//! # Ok(())
//! # }
//! ```
//!
//! # Lean extraction
//!
//! To hand data to other libraries without duplicating buffers,
//! move it out instead of copying it:
//!
//! - `take` reads data from disk or moves it out of the cache, leaving that field empty.
//! - `drain` extracts all elements of a collection (like `obsm` or `layers`) as owned values.
//! - With caching enabled, repeated `get`s are served from memory.
//!
//! ```no_run
//! # use anndata::{AnnData, AnnDataOp, ArrayData, ArrayElemOp, AxisArraysOp, Backend};
//! # use anndata_hdf5::H5;
//! # use std::collections::HashMap;
//! # fn main() -> anyhow::Result<()> {
//! # let adata = AnnData::<H5>::open(H5::open("data.h5ad")?)?;
//! let x: ArrayData = adata.take_x()?.unwrap();
//! let obsm: HashMap<String, ArrayData> = adata.obsm()?.drain()?.collect::<anyhow::Result<_>>()?;
//!
//! adata.layers()?.get("counts")?.unwrap().enable_cache();
//! # Ok(())
//! # }
//! ```
//!
//! # Parallel processing
//!
//! [`AnnDataSet`] lazily concatenates multiple files and reads them in parallel using Rayon.
//!
//! ```no_run
//! # use anndata::{AnnData, AnnDataOp, AnnDataSet, ArrayData, ArrayElemOp, Backend};
//! # use anndata_hdf5::H5;
//! # fn main() -> anyhow::Result<()> {
//! # let adata1 = AnnData::<H5>::open(H5::open("1.h5ad")?)?;
//! # let adata2 = AnnData::<H5>::open(H5::open("2.h5ad")?)?;
//! let dataset = AnnDataSet::<H5>::new(
//!     [("batch1", adata1), ("batch2", adata2)],
//!     "dataset.h5ads",
//!     "sample",
//!     false,
//! )?;
//! let x: Option<ArrayData> = dataset.x()?.read()?;
//! # Ok(())
//! # }
//! ```
//!
//! # Performance tips
//!
//! - **Monotonic selections**: Subsetting with strictly increasing indices
//!   (e.g. `0..100` or `[1, 5, 10]`) avoids sorting and extra allocations.
//! - **Sparse indices**: Sparse index pointers are `u64`,
//!   so datasets can have more than 2 billion non-zero elements.

mod anndata;
pub mod backend;
pub mod concat;
pub mod container;
pub mod data;
mod macros;
pub mod reader;
pub mod traits;

pub use crate::anndata::{AnnData, AnnDataSet, StackedAnnData};
pub use backend::Backend;
pub use container::{
    ArrayElem, AxisArrays, DataFrameElem, Elem, ElemCollection, StackedArrayElem,
    StackedAxisArrays, StackedDataFrame,
};
pub use data::{
    ArrayData, Data, HasShape, Readable, ReadableArray, Selectable, Writable, WritableArray,
};
pub use traits::{AnnDataOp, ArrayElemOp, AxisArraysOp, ElemCollectionOp, ElemOp};
