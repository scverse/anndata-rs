//! Pure-Rust HDF5 backend for anndata, built on [`rust_hdf5`].
//!
//! Unlike `anndata-hdf5` (libhdf5 via `hdf5-metno`), there is no library-wide
//! lock: each file has its own, and reads of one file share it.

use anndata::{
    backend::*,
    data::{DynArray, DynCowArray, SelectInfoElem, SelectInfoElemBounds, Shape},
};
use anyhow::{Context, Result, bail, ensure};
use ndarray::{Array, ArrayD, CowArray, Dimension, IxDyn};
use rust_hdf5::{
    BloscCompressor, BloscShuffle, DatatypeMessage, FilterPipeline, H5Attribute, H5Type, HBool,
    types::VarLenUnicode,
};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock, RwLockReadGuard};

//-----------------------------------------------------------------------------
// Types
//-----------------------------------------------------------------------------

pub struct RustH5;

/// A file handle. Groups and datasets keep clones, so the file is finalized
/// when the last handle goes away (or on [`StoreOp::close`] if it is the last).
#[derive(Clone)]
pub struct H5File(Arc<FileInner>);

struct FileInner {
    file: rust_hdf5::H5File,
    path: PathBuf,
}

pub struct H5Group {
    file: H5File,
    group: rust_hdf5::H5Group,
}

pub struct H5Dataset {
    file: H5File,
    path: String,
    /// Behind a lock only because N-D string datasets get replaced on reshape.
    ds: RwLock<rust_hdf5::H5Dataset>,
}

impl Backend for RustH5 {
    const NAME: &'static str = "rust-hdf5";

    type Store = H5File;
    type Group = H5Group;
    type Dataset = H5Dataset;

    fn new<P: AsRef<Path>>(path: P) -> Result<Self::Store> {
        H5File::wrap(rust_hdf5::H5File::create(&path)?, path)
    }

    fn open<P: AsRef<Path>>(path: P) -> Result<Self::Store> {
        H5File::wrap(rust_hdf5::H5File::open(&path)?, path)
    }

    fn open_rw<P: AsRef<Path>>(path: P) -> Result<Self::Store> {
        H5File::wrap(rust_hdf5::H5File::open_rw(&path)?, path)
    }
}

impl H5File {
    fn wrap<P: AsRef<Path>>(file: rust_hdf5::H5File, path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        Ok(Self(Arc::new(FileInner { file, path })))
    }

    fn root(&self) -> H5Group {
        H5Group {
            file: self.clone(),
            group: self.0.file.root_group(),
        }
    }
}

impl StoreOp<RustH5> for H5File {
    fn filename(&self) -> PathBuf {
        self.0.path.clone()
    }

    fn close(self) -> Result<()> {
        match Arc::try_unwrap(self.0) {
            Ok(inner) => Ok(inner.file.close()?),
            // Other handles are alive; the last one to drop finalizes the file.
            Err(inner) => Ok(inner.file.flush()?),
        }
    }
}

//-----------------------------------------------------------------------------
// Groups
//-----------------------------------------------------------------------------

fn child_path(parent: &str, name: &str) -> String {
    if name.starts_with('/') {
        // `DataContainer::delete` passes absolute paths to the store.
        name.to_string()
    } else if parent == "/" {
        format!("/{name}")
    } else {
        format!("{parent}/{name}")
    }
}

/// Default chunking (same as `GroupOp::new_array_dataset`), never 0 along an axis.
fn default_chunks(shape: &[usize]) -> Vec<usize> {
    if shape.len() == 1 {
        vec![shape[0].clamp(1, 16384)]
    } else {
        shape.iter().map(|&x| x.clamp(1, 128)).collect()
    }
}

/// Lossless: `usize` is at most 64 bits wide.
fn u64s(x: &[usize]) -> Vec<u64> {
    x.iter().map(|&x| x as u64).collect()
}

fn usizes(x: Vec<u64>) -> Result<Vec<usize>> {
    Ok(x.into_iter()
        .map(usize::try_from)
        .collect::<Result<_, _>>()?)
}

fn shape_of(ds: &rust_hdf5::H5Dataset) -> Result<Vec<usize>> {
    usizes(ds.shape()?)
}

impl H5Group {
    fn name(&self) -> &str {
        self.group.name()
    }

    fn new_empty_dataset_impl<T: BackendData>(
        &self,
        name: &str,
        shape: &Shape,
        config: WriteConfig,
    ) -> Result<H5Dataset> {
        let chunks = u64s(
            &config
                .block_size
                .filter(|b| b.as_ref().iter().all(|&x| x > 0))
                .map(|b| b.as_ref().to_vec())
                .unwrap_or_else(|| default_chunks(shape.as_ref())),
        );
        let shape = &u64s(shape.as_ref());

        fn create<E: H5Type>(
            g: &rust_hdf5::H5Group,
            name: &str,
            shape: &[u64],
            chunks: &[u64],
            compression: Option<Compression>,
        ) -> Result<rust_hdf5::H5Dataset> {
            let b = g.new_dataset::<E>().shape(shape);
            if shape.is_empty() {
                return Ok(b.scalar().create(name)?);
            }
            let b = b.chunk(chunks).resizable();
            Ok(match compression {
                None => b.create(name)?,
                Some(Compression::Gzip(l)) => b.deflate(l.into()).create(name)?,
                // blosc-zstd with byte shuffle, the filter `anndata-hdf5` writes.
                Some(Compression::Zst(l)) => b
                    .filter_pipeline(
                        FilterPipeline::blosc(BloscCompressor::Zstd, l.into(), BloscShuffle::Byte)
                            .with_context(|| format!("blosc level {l} is not in 0..=9"))?,
                    )
                    .create(name)?,
            })
        }

        let g = &self.group;
        let c = config.compression;
        let ds = match T::DTYPE {
            ScalarType::U8 => create::<u8>(g, name, shape, &chunks, c)?,
            ScalarType::U16 => create::<u16>(g, name, shape, &chunks, c)?,
            ScalarType::U32 => create::<u32>(g, name, shape, &chunks, c)?,
            ScalarType::U64 => create::<u64>(g, name, shape, &chunks, c)?,
            ScalarType::I8 => create::<i8>(g, name, shape, &chunks, c)?,
            ScalarType::I16 => create::<i16>(g, name, shape, &chunks, c)?,
            ScalarType::I32 => create::<i32>(g, name, shape, &chunks, c)?,
            ScalarType::I64 => create::<i64>(g, name, shape, &chunks, c)?,
            ScalarType::F32 => create::<f32>(g, name, shape, &chunks, c)?,
            ScalarType::F64 => create::<f64>(g, name, shape, &chunks, c)?,
            ScalarType::Bool => create::<HBool>(g, name, shape, &chunks, c)?,
            ScalarType::String if shape.len() != 1 => {
                // Not resizable: rewritten whole on reshape, see `H5Dataset::rewrite_strings`.
                let empty = vec![""; usize::try_from(shape.iter().product::<u64>())?];
                g.write_vlen_strings_nd(name, &empty, shape)?
            }
            ScalarType::String => {
                let pipeline = c.map(|_| FilterPipeline::deflate(3));
                let ds = g.create_appendable_vlen_dataset(name, chunks[0], pipeline)?;
                if shape[0] > 0 {
                    ds.set_extent(shape)?;
                }
                ds
            }
        };
        self.wrap_dataset(name, ds)
    }

    fn wrap_dataset(&self, name: &str, ds: rust_hdf5::H5Dataset) -> Result<H5Dataset> {
        Ok(H5Dataset {
            file: self.file.clone(),
            path: child_path(self.name(), name),
            ds: RwLock::new(ds),
        })
    }
}

impl GroupOp<RustH5> for H5Group {
    fn list(&self) -> Result<Vec<String>> {
        Ok(self.group.link_names()?)
    }

    fn new_group(&self, name: &str) -> Result<H5Group> {
        Ok(H5Group {
            file: self.file.clone(),
            group: self.group.create_group(name)?,
        })
    }

    fn open_group(&self, name: &str) -> Result<H5Group> {
        // Resolve from the root: anndata passes absolute paths, including "/" itself.
        let path = child_path(self.name(), name);
        let root = self.file.0.file.root_group();
        let group = match path.trim_matches('/') {
            "" => root,
            rel => root.group(rel)?,
        };
        Ok(H5Group {
            file: self.file.clone(),
            group,
        })
    }

    fn new_empty_dataset<T: BackendData>(
        &self,
        name: &str,
        shape: &Shape,
        config: WriteConfig,
    ) -> Result<H5Dataset> {
        self.new_empty_dataset_impl::<T>(name, shape, config)
    }

    fn open_dataset(&self, name: &str) -> Result<H5Dataset> {
        let path = child_path(self.name(), name);
        let ds = self.file.0.file.dataset(&path)?;
        Ok(H5Dataset {
            file: self.file.clone(),
            path,
            ds: RwLock::new(ds),
        })
    }

    fn delete(&self, name: &str) -> Result<()> {
        Ok(self
            .file
            .0
            .file
            .delete_link(&child_path(self.name(), name))?)
    }

    fn exists(&self, name: &str) -> Result<bool> {
        Ok(self.group.link_names()?.iter().any(|x| x == name))
    }

    fn new_array_dataset<'a, D, Dim>(
        &self,
        name: &str,
        arr: CowArray<'a, D, Dim>,
        config: WriteConfig,
    ) -> Result<H5Dataset>
    where
        D: BackendData,
        Dim: Dimension,
    {
        let compression = if arr.len() > 128 {
            config.compression
        } else {
            None
        };
        if D::DTYPE == ScalarType::String {
            let DynCowArray::String(arr) = D::into_dyn_arr(arr.into_dyn()) else {
                unreachable!()
            };
            // Strings in one call: cheaper than creating empty and patching.
            let arr = arr.as_standard_layout();
            let strs: Vec<&str> = arr.iter().map(String::as_str).collect();
            let ds = if arr.ndim() == 1 && !strs.is_empty() && compression.is_some() {
                let chunk = strs.len().min(16384) as u64;
                self.group.write_vlen_strings_compressed(
                    name,
                    &strs,
                    chunk,
                    FilterPipeline::deflate(3),
                )?
            } else {
                self.group
                    .write_vlen_strings_nd(name, &strs, &u64s(arr.shape()))?
            };
            return self.wrap_dataset(name, ds);
        }
        // Same as the trait default.
        let shape = arr.shape();
        let block_size = config.block_size.unwrap_or_else(|| {
            if shape.len() == 1 {
                shape[0].min(16384).into()
            } else {
                shape.iter().map(|&x| x.min(128)).collect()
            }
        });
        let new_config = WriteConfig {
            compression,
            block_size: Some(block_size),
        };
        let dataset = self.new_empty_dataset::<D>(name, &shape.into(), new_config)?;
        dataset.write_array(arr)?;
        Ok(dataset)
    }
}

impl GroupOp<RustH5> for H5File {
    fn list(&self) -> Result<Vec<String>> {
        self.root().list()
    }
    fn new_group(&self, name: &str) -> Result<H5Group> {
        self.root().new_group(name)
    }
    fn open_group(&self, name: &str) -> Result<H5Group> {
        self.root().open_group(name)
    }
    fn new_empty_dataset<T: BackendData>(
        &self,
        name: &str,
        shape: &Shape,
        config: WriteConfig,
    ) -> Result<H5Dataset> {
        self.root().new_empty_dataset::<T>(name, shape, config)
    }
    fn open_dataset(&self, name: &str) -> Result<H5Dataset> {
        self.root().open_dataset(name)
    }
    fn delete(&self, name: &str) -> Result<()> {
        self.root().delete(name)
    }
    fn exists(&self, name: &str) -> Result<bool> {
        self.root().exists(name)
    }
    fn new_array_dataset<'a, D, Dim>(
        &self,
        name: &str,
        arr: CowArray<'a, D, Dim>,
        config: WriteConfig,
    ) -> Result<H5Dataset>
    where
        D: BackendData,
        Dim: Dimension,
    {
        self.root().new_array_dataset(name, arr, config)
    }
}

//-----------------------------------------------------------------------------
// Datasets
//-----------------------------------------------------------------------------

/// Per-axis bounds of a selection, padding missing trailing axes with full slices.
fn bounds<'a, S: AsRef<SelectInfoElem>>(
    selection: &'a [S],
    full: &'a SelectInfoElem,
    shape: &[usize],
) -> Vec<SelectInfoElemBounds<'a>> {
    shape
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            let sel = selection.get(i).map_or(full, AsRef::as_ref);
            SelectInfoElemBounds::new(sel, n)
        })
        .collect()
}

/// `(starts, steps)` if every axis is a forward slice.
fn as_hyperslab(b: &[SelectInfoElemBounds]) -> Option<(Vec<usize>, Vec<usize>)> {
    b.iter()
        .map(|x| match x {
            SelectInfoElemBounds::Slice(s) if s.step > 0 => Some((s.start, s.step as usize)),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()
        .map(|v| v.into_iter().unzip())
}

/// Pick `b` out of `arr`, whose origin sits at `offset` in the dataset.
fn select_in_memory<T: Clone>(
    arr: &ArrayD<T>,
    b: &[SelectInfoElemBounds],
    offset: &[usize],
) -> ArrayD<T> {
    let shape: Vec<usize> = b.iter().map(|x| x.len()).collect();
    ArrayD::from_shape_fn(shape, |idx| {
        let src: Vec<usize> = (0..idx.ndim())
            .map(|i| b[i].index(idx[i]) - offset[i])
            .collect();
        arr[src.as_slice()].clone()
    })
}

/// Read the bounding box of `b` with `read_slice(starts, counts)`, then pick.
fn read_bbox<T: Clone>(
    b: &[SelectInfoElemBounds],
    read_slice: impl FnOnce(&[u64], &[u64]) -> rust_hdf5::Result<Vec<T>>,
) -> Result<ArrayD<T>> {
    let (lo, count): (Vec<usize>, Vec<usize>) = b
        .iter()
        .map(|x| {
            let (min, max) = x
                .iter()
                .fold((usize::MAX, 0), |(a, z), i| (a.min(i), z.max(i)));
            (min, max - min + 1)
        })
        .unzip();
    let boxed = ArrayD::from_shape_vec(count.clone(), read_slice(&u64s(&lo), &u64s(&count))?)?;
    Ok(select_in_memory(&boxed, b, &lo))
}

fn read_typed<T: H5Type + Clone>(
    ds: &rust_hdf5::H5Dataset,
    selection: &[impl AsRef<SelectInfoElem>],
) -> Result<ArrayD<T>> {
    let shape = shape_of(ds)?;
    if shape.is_empty() {
        return Ok(ArrayD::from_shape_vec(IxDyn(&[]), ds.read_raw::<T>()?)?);
    }
    let full = SelectInfoElem::full();
    let b = bounds(selection, &full, &shape);
    let out_shape: Vec<usize> = b.iter().map(|x| x.len()).collect();
    if out_shape.contains(&0) {
        return Ok(ArrayD::from_shape_vec(out_shape, Vec::new())?);
    }
    if b.iter().zip(&shape).all(|(x, &n)| x.is_full(n)) {
        return Ok(ArrayD::from_shape_vec(out_shape, ds.read_raw::<T>()?)?);
    }
    if let Some((starts, steps)) = as_hyperslab(&b) {
        let (starts, counts) = (u64s(&starts), u64s(&out_shape));
        let data = if steps.iter().all(|&s| s == 1) {
            ds.read_slice::<T>(&starts, &counts)?
        } else {
            let block = vec![1; steps.len()];
            ds.read_hyperslab::<T>(&starts, &u64s(&steps), &counts, &block)?
        };
        return Ok(ArrayD::from_shape_vec(out_shape, data)?);
    }
    // Indices or reversed slices.
    read_bbox(&b, |lo, count| ds.read_slice::<T>(lo, count))
}

fn read_strings(
    ds: &rust_hdf5::H5Dataset,
    selection: &[impl AsRef<SelectInfoElem>],
) -> Result<ArrayD<String>> {
    let shape = shape_of(ds)?;
    if shape.is_empty() {
        return Ok(ArrayD::from_shape_vec(IxDyn(&[]), ds.read_strings()?)?);
    }
    let full = SelectInfoElem::full();
    let b = bounds(selection, &full, &shape);
    let out_shape: Vec<usize> = b.iter().map(|x| x.len()).collect();
    if out_shape.contains(&0) {
        return Ok(ArrayD::from_shape_vec(out_shape, Vec::new())?);
    }
    read_bbox(&b, |lo, count| ds.read_strings_slice(lo, count))
}

/// `(starts, counts)` for a write; only step-1 slices are supported.
fn write_region(
    selection: &[impl AsRef<SelectInfoElem>],
    shape: &[usize],
) -> Result<(Vec<usize>, Vec<usize>)> {
    let full = SelectInfoElem::full();
    bounds(selection, &full, shape)
        .iter()
        .map(|x| match x {
            SelectInfoElemBounds::Slice(s) if s.step == 1 => Ok((s.start, s.end - s.start)),
            _ => bail!("rust-hdf5 backend: writes support step-1 slices only"),
        })
        .collect::<Result<Vec<_>>>()
        .map(|v| v.into_iter().unzip())
}

fn write_typed<T: H5Type + Clone>(
    ds: &rust_hdf5::H5Dataset,
    arr: CowArray<'_, T, IxDyn>,
    selection: &[impl AsRef<SelectInfoElem>],
) -> Result<()> {
    let arr = arr.as_standard_layout();
    let data = arr.as_slice().context("standard layout is contiguous")?;
    let shape = shape_of(ds)?;
    if shape.is_empty() {
        return Ok(ds.write_raw(data)?);
    }
    let (starts, counts) = write_region(selection, &shape)?;
    ensure!(
        counts == arr.shape(),
        "selection shape {counts:?} does not match array shape {:?}",
        arr.shape()
    );
    if counts.contains(&0) {
        return Ok(());
    }
    Ok(ds.write_slice(&u64s(&starts), &u64s(&counts), data)?)
}

impl H5Dataset {
    fn ds(&self) -> RwLockReadGuard<'_, rust_hdf5::H5Dataset> {
        self.ds.read().unwrap()
    }

    /// rust-hdf5 can only grow 1-D string datasets, so others are replaced whole.
    /// shortcut: O(size) per reshape, fine for the rare N-D string array; patch rust-hdf5 if it matters.
    fn rewrite_strings(&self, arr: ArrayD<String>) -> Result<()> {
        let mut ds = self.ds.write().unwrap();
        let file = &self.file.0.file;
        file.delete_dataset(self.path.trim_start_matches('/'))?;
        let (parent, name) = self
            .path
            .rsplit_once('/')
            .context("dataset path has no '/'")?;
        let root = file.root_group();
        let group = match parent.trim_matches('/') {
            "" => root,
            p => root.group(p)?,
        };
        let strs: Vec<&str> = arr.iter().map(String::as_str).collect();
        *ds = group.write_vlen_strings_nd(name, &strs, &u64s(arr.shape()))?;
        Ok(())
    }
}

impl DatasetOp<RustH5> for H5Dataset {
    fn dtype(&self) -> Result<ScalarType> {
        Ok(match self.ds().datatype()? {
            DatatypeMessage::FixedPoint { size, signed, .. } => match (size, signed) {
                (1, false) => ScalarType::U8,
                (2, false) => ScalarType::U16,
                (4, false) => ScalarType::U32,
                (8, false) => ScalarType::U64,
                (1, true) => ScalarType::I8,
                (2, true) => ScalarType::I16,
                (4, true) => ScalarType::I32,
                (8, true) => ScalarType::I64,
                _ => bail!("unsupported integer size {size}"),
            },
            DatatypeMessage::FloatingPoint { size: 4, .. } => ScalarType::F32,
            DatatypeMessage::FloatingPoint { size: 8, .. } => ScalarType::F64,
            // h5py stores bools as an enum {FALSE, TRUE} over int8.
            DatatypeMessage::Enum { .. } => ScalarType::Bool,
            DatatypeMessage::VarLenString { .. } | DatatypeMessage::FixedString { .. } => {
                ScalarType::String
            }
            ty => bail!("unsupported datatype {ty:?}"),
        })
    }

    fn shape(&self) -> Shape {
        shape_of(&self.ds()).expect("dataset has a shape").into()
    }

    fn reshape(&mut self, shape: &Shape) -> Result<()> {
        let old = shape_of(&self.ds())?;
        if old.len() != 1 && self.dtype()? == ScalarType::String {
            let all = read_strings(&self.ds(), &[] as &[SelectInfoElem])?;
            let new = ArrayD::from_shape_fn(shape.as_ref(), |idx| {
                let idx = idx.slice();
                let inside = idx.iter().zip(&old).all(|(i, n)| i < n);
                if inside {
                    all[idx].clone()
                } else {
                    String::new()
                }
            });
            return self.rewrite_strings(new);
        }
        Ok(self.ds().set_extent(&u64s(shape.as_ref()))?)
    }

    fn read_array_slice<T: BackendData, S, D>(&self, selection: &[S]) -> Result<Array<T, D>>
    where
        S: AsRef<SelectInfoElem>,
        D: Dimension,
    {
        let ds = &*self.ds();
        let arr: DynArray = match T::DTYPE {
            ScalarType::U8 => read_typed::<u8>(ds, selection)?.into(),
            ScalarType::U16 => read_typed::<u16>(ds, selection)?.into(),
            ScalarType::U32 => read_typed::<u32>(ds, selection)?.into(),
            ScalarType::U64 => read_typed::<u64>(ds, selection)?.into(),
            ScalarType::I8 => read_typed::<i8>(ds, selection)?.into(),
            ScalarType::I16 => read_typed::<i16>(ds, selection)?.into(),
            ScalarType::I32 => read_typed::<i32>(ds, selection)?.into(),
            ScalarType::I64 => read_typed::<i64>(ds, selection)?.into(),
            ScalarType::F32 => read_typed::<f32>(ds, selection)?.into(),
            ScalarType::F64 => read_typed::<f64>(ds, selection)?.into(),
            ScalarType::Bool => read_typed::<HBool>(ds, selection)?.mapv(bool::from).into(),
            ScalarType::String => read_strings(ds, selection)?.into(),
        };
        Ok(T::from_dyn_arr(arr)?.into_dimensionality::<D>()?)
    }

    fn write_array_slice<S, T, D>(&self, arr: CowArray<'_, T, D>, selection: &[S]) -> Result<()>
    where
        T: BackendData,
        S: AsRef<SelectInfoElem>,
        D: Dimension,
    {
        let ds = &*self.ds();
        match T::into_dyn_arr(arr.into_dyn()) {
            DynCowArray::U8(x) => write_typed(ds, x, selection),
            DynCowArray::U16(x) => write_typed(ds, x, selection),
            DynCowArray::U32(x) => write_typed(ds, x, selection),
            DynCowArray::U64(x) => write_typed(ds, x, selection),
            DynCowArray::I8(x) => write_typed(ds, x, selection),
            DynCowArray::I16(x) => write_typed(ds, x, selection),
            DynCowArray::I32(x) => write_typed(ds, x, selection),
            DynCowArray::I64(x) => write_typed(ds, x, selection),
            DynCowArray::F32(x) => write_typed(ds, x, selection),
            DynCowArray::F64(x) => write_typed(ds, x, selection),
            DynCowArray::Bool(x) => write_typed(ds, x.mapv(HBool::from).into(), selection),
            DynCowArray::String(x) => {
                let (starts, counts) = write_region(selection, &shape_of(ds)?)?;
                ensure!(counts == x.shape(), "selection does not match array shape");
                if counts.contains(&0) {
                    return Ok(());
                }
                let strs: Vec<&str> = x.iter().map(String::as_str).collect();
                Ok(ds.write_vlen_strings_slice_nd(&u64s(&starts), &u64s(&counts), &strs)?)
            }
        }
    }
}

//-----------------------------------------------------------------------------
// Attributes
//-----------------------------------------------------------------------------

/// What groups and datasets have in common for attributes; rust-hdf5 spells
/// the two differently.
trait AttrLoc {
    fn attr(&self, name: &str) -> rust_hdf5::Result<H5Attribute>;
    fn set_string(&self, name: &str, value: &str) -> rust_hdf5::Result<()>;
    fn set_strings(&self, name: &str, values: &[&str], shape: &[u64]) -> rust_hdf5::Result<()>;
    fn set_num<T: H5Type>(&self, name: &str, value: &T) -> rust_hdf5::Result<()>;
    fn set_nums<T: H5Type>(&self, name: &str, values: &[T], shape: &[u64])
    -> rust_hdf5::Result<()>;
}

impl AttrLoc for rust_hdf5::H5Group {
    fn attr(&self, name: &str) -> rust_hdf5::Result<H5Attribute> {
        self.attr(name)
    }
    fn set_string(&self, name: &str, value: &str) -> rust_hdf5::Result<()> {
        self.set_attr_string(name, value)
    }
    fn set_strings(&self, name: &str, v: &[&str], shape: &[u64]) -> rust_hdf5::Result<()> {
        self.set_attr_string_array_nd(name, v, shape)
    }
    fn set_num<T: H5Type>(&self, name: &str, value: &T) -> rust_hdf5::Result<()> {
        self.set_attr_numeric(name, value)
    }
    fn set_nums<T: H5Type>(&self, name: &str, v: &[T], shape: &[u64]) -> rust_hdf5::Result<()> {
        self.set_attr_array_numeric_nd(name, v, shape)
    }
}

impl AttrLoc for rust_hdf5::H5Dataset {
    fn attr(&self, name: &str) -> rust_hdf5::Result<H5Attribute> {
        self.attr(name)
    }
    fn set_string(&self, name: &str, value: &str) -> rust_hdf5::Result<()> {
        self.new_attr::<VarLenUnicode>()
            .shape(())
            .create(name)?
            .write_string(value)
    }
    fn set_strings(&self, name: &str, v: &[&str], shape: &[u64]) -> rust_hdf5::Result<()> {
        self.new_attr::<VarLenUnicode>()
            .shape(shape)
            .create(name)?
            .write_string_array(v)
    }
    fn set_num<T: H5Type>(&self, name: &str, value: &T) -> rust_hdf5::Result<()> {
        self.new_attr::<T>()
            .shape(())
            .create(name)?
            .write_numeric(value)
    }
    fn set_nums<T: H5Type>(&self, name: &str, v: &[T], shape: &[u64]) -> rust_hdf5::Result<()> {
        self.new_attr::<T>()
            .shape(shape)
            .create(name)?
            .write_array(v)
    }
}

fn write_json_attr(loc: &impl AttrLoc, name: &str, value: &Value) -> Result<()> {
    match value {
        Value::Null => {}
        Value::Bool(b) => loc.set_num(name, &HBool::from(*b))?,
        Value::Number(n) => {
            if let Some(i) = n.as_u64() {
                loc.set_num(name, &i)?
            } else if let Some(i) = n.as_i64() {
                loc.set_num(name, &i)?
            } else {
                loc.set_num(name, &n.as_f64().context("number is not u64, i64 or f64")?)?
            }
        }
        Value::String(s) => loc.set_string(name, s)?,
        Value::Array(_) => {
            if let Some(a) = json_to_ndarray(value, Value::as_i64)? {
                loc.set_nums(name, a.as_slice().unwrap(), &u64s(a.shape()))?
            } else if let Some(a) = json_to_ndarray(value, Value::as_f64)? {
                loc.set_nums(name, a.as_slice().unwrap(), &u64s(a.shape()))?
            } else if let Some(a) = json_to_ndarray(value, Value::as_str)? {
                loc.set_strings(name, a.as_slice().unwrap(), &u64s(a.shape()))?
            } else {
                bail!("array attribute '{name}' is not all i64, f64 or string")
            }
        }
        Value::Object(_) => bail!("attributes of object type are not supported"),
    }
    Ok(())
}

fn read_json_attr(loc: &impl AttrLoc, name: &str) -> Result<Value> {
    let attr = loc.attr(name)?;
    let shape = attr.shape()?;
    let values: Vec<Value> = match attr.datatype()? {
        DatatypeMessage::VarLenString { .. } | DatatypeMessage::FixedString { .. } => {
            attr.read_strings()?.into_iter().map(Value::from).collect()
        }
        DatatypeMessage::Enum { .. } => attr
            .read_raw()?
            .into_iter()
            .map(|b| Value::from(b != 0))
            .collect(),
        DatatypeMessage::FixedPoint { signed: false, .. } => attr
            .read_numeric_as::<u64>()?
            .into_iter()
            .map(Value::from)
            .collect(),
        DatatypeMessage::FixedPoint { signed: true, .. } => attr
            .read_numeric_as::<i64>()?
            .into_iter()
            .map(Value::from)
            .collect(),
        DatatypeMessage::FloatingPoint { .. } => attr
            .read_numeric_as::<f64>()?
            .into_iter()
            .map(Value::from)
            .collect(),
        ty => bail!("unsupported attribute type {ty:?}"),
    };
    if shape.is_empty() {
        values
            .into_iter()
            .next()
            .context("scalar attribute without value")
    } else {
        Ok(ndarray_to_json(&ArrayD::from_shape_vec(
            usizes(shape)?,
            values,
        )?))
    }
}

impl AttributeOp<RustH5> for H5Group {
    fn store(&self) -> Result<H5File> {
        Ok(self.file.clone())
    }
    fn path(&self) -> PathBuf {
        self.group.name().into()
    }
    fn new_json_attr(&mut self, name: &str, value: &Value) -> Result<()> {
        write_json_attr(&self.group, name, value)
    }
    fn get_json_attr(&self, name: &str) -> Result<Value> {
        read_json_attr(&self.group, name)
    }
}

impl AttributeOp<RustH5> for H5Dataset {
    fn store(&self) -> Result<H5File> {
        Ok(self.file.clone())
    }
    fn path(&self) -> PathBuf {
        self.path.clone().into()
    }
    fn new_json_attr(&mut self, name: &str, value: &Value) -> Result<()> {
        write_json_attr(&*self.ds(), name, value)
    }
    fn get_json_attr(&self, name: &str) -> Result<Value> {
        read_json_attr(&*self.ds(), name)
    }
}

fn json_to_ndarray<'a, T>(
    json: &'a Value,
    f: impl Fn(&'a Value) -> Option<T>,
) -> Result<Option<ArrayD<T>>> {
    fn flatten<'a, T>(
        v: &'a Value,
        f: &impl Fn(&'a Value) -> Option<T>,
        out: &mut Vec<T>,
    ) -> Option<()> {
        match v {
            Value::Array(arr) => arr.iter().try_for_each(|x| flatten(x, f, out)),
            v => {
                out.push(f(v)?);
                Some(())
            }
        }
    }
    let mut shape = Vec::new();
    let mut cur = json;
    while let Value::Array(arr) = cur {
        shape.push(arr.len());
        let Some(first) = arr.first() else { break };
        cur = first;
    }
    let mut flat = Vec::new();
    Ok(match flatten(json, &f, &mut flat) {
        Some(()) => Some(ArrayD::from_shape_vec(shape, flat)?),
        None => None,
    })
}

fn ndarray_to_json(arr: &ArrayD<Value>) -> Value {
    if arr.ndim() == 1 {
        Value::Array(arr.iter().cloned().collect())
    } else {
        Value::Array(
            arr.outer_iter()
                .map(|sub| ndarray_to_json(&sub.to_owned()))
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anndata::s;
    use ndarray::{Array1, Array2, Axis, Ix1, Ix2, Slice, concatenate};

    fn tmp() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("temp.h5");
        (dir, path)
    }

    #[test]
    fn test_basic() -> Result<()> {
        let (_dir, path) = tmp();
        let file = RustH5::new(&path)?;
        let group = file.new_group("group")?;
        let subgroup = group.new_group("subgroup")?;
        assert_eq!(
            AttributeOp::path(&subgroup),
            PathBuf::from("/group/subgroup")
        );

        // `DataContainer::delete` passes absolute paths, `overwrite` opens "/".
        group.new_array_dataset(
            "data",
            Array1::<u8>::zeros(3).view().into(),
            Default::default(),
        )?;
        assert_eq!(file.open_group("/")?.list()?, ["group"]);
        file.delete("/group")?;
        assert!(!file.exists("group")?);

        // Replace a dataset twice, as `subset` does with X.
        let arr = Array1::<u8>::zeros(3);
        for _ in 0..3 {
            file.new_array_dataset("X", arr.view().into(), Default::default())?;
            assert_eq!(file.open_dataset("X")?.read_array::<u8, Ix1>()?, arr);
            file.delete("/X")?;
        }
        Ok(())
    }

    #[test]
    fn test_write_empty() -> Result<()> {
        let (_dir, path) = tmp();
        let file = RustH5::new(&path)?;
        let group = file.new_group("group")?;
        let empty = Array1::<u8>::from_vec(Vec::new());
        let dataset = group.new_array_dataset("test", empty.view().into(), Default::default())?;
        assert_eq!(empty, dataset.read_array::<u8, Ix1>()?);
        Ok(())
    }

    #[test]
    fn test_write_slice() -> Result<()> {
        let (_dir, path) = tmp();
        let file = RustH5::new(&path)?;
        let mut dataset =
            file.new_empty_dataset::<i32>("test", &[20, 50].as_slice().into(), Default::default())?;
        let arr = Array2::from_shape_fn((20, 50), |(i, j)| (i * 50 + j) as i32);

        dataset.write_array_slice(arr.view().into(), s![.., ..].as_ref())?;
        dataset.write_array_slice(arr.view().into(), s![.., ..].as_ref())?;
        assert!(
            dataset
                .write_array_slice(arr.view().into(), s![20..40, ..].as_ref())
                .is_err()
        );
        dataset.reshape(&[40, 50].as_slice().into())?;
        dataset.write_array_slice(arr.view().into(), s![20..40, ..].as_ref())?;
        let merged = concatenate(Axis(0), &[arr.view(), arr.view()])?;
        assert_eq!(merged, dataset.read_array::<i32, Ix2>()?);

        // Strided, reversed and fancy reads.
        let sl = |start, end, step| SelectInfoElem::Slice(Slice::new(start, end, step));
        let got: Array2<i32> =
            dataset.read_array_slice(&[sl(1, Some(30), 3), sl(5, Some(9), 1)])?;
        assert_eq!(got, merged.slice(ndarray::s![1..30;3, 5..9]));
        let got: Array2<i32> = dataset.read_array_slice(&[sl(0, None, -1), sl(2, Some(4), 1)])?;
        assert_eq!(got, merged.slice(ndarray::s![..;-1, 2..4]));
        let idx = SelectInfoElem::from(vec![7, 3, 3, 30]);
        let got: Array2<i32> = dataset.read_array_slice(&[idx, SelectInfoElem::full()])?;
        assert_eq!(got, merged.select(Axis(0), &[7, 3, 3, 30]));

        dataset.reshape(&[20, 50].as_slice().into())?;
        assert_eq!(arr, dataset.read_array::<i32, Ix2>()?);
        Ok(())
    }
}
