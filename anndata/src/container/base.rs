use crate::{
    backend::{AttributeOp, Backend, DataContainer, DataType, GroupOp},
    data::index::VecVecIndex,
    data::*,
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use indexmap::set::IndexSet;
use itertools::Itertools;
use num::integer::div_rem;
use parking_lot::{MappedMutexGuard, Mutex, MutexGuard};
use polars::{
    datatypes::PlSmallStr,
    frame::DataFrame,
    lazy::frame::IntoLazy,
    prelude::{Column, IntoColumn, UnionArgs, concat},
};
use rayon::iter::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};
use smallvec::SmallVec;
use std::{
    collections::HashMap,
    ops::{Deref, DerefMut},
    sync::Arc,
};

/// Slot stores an optional object wrapped by Arc and Mutex.
/// Encapsulating an object inside a slot allows us to drop the object from all references.
#[derive(Debug)]
pub struct Slot<T>(pub(crate) Arc<Mutex<Option<T>>>);

impl<T> Clone for Slot<T> {
    fn clone(&self) -> Self {
        Slot(self.0.clone())
    }
}

impl<T> std::fmt::Display for Slot<T>
where
    T: std::fmt::Display,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.lock().as_ref() {
            None => write!(f, "Empty or closed slot"),
            Some(x) => write!(f, "{x}"),
        }
    }
}

impl<T> Slot<T> {
    /// Create a slot from data.
    pub fn new(x: T) -> Self {
        Slot(Arc::new(Mutex::new(Some(x))))
    }

    /// Create an empty slot.
    pub fn none() -> Self {
        Slot(Arc::new(Mutex::new(None)))
    }

    #[must_use]
    pub fn is_none(&self) -> bool {
        self.0.lock().is_none()
    }

    /// Get a locked reference to the inner Option data.
    pub fn lock(&self) -> MutexGuard<'_, Option<T>> {
        self.0.lock()
    }

    /// Get a locked reference to the inner data. Fails if the slot is empty.
    ///
    /// # Errors
    ///
    /// Returns an error if the slot is empty.
    pub fn inner(&self) -> Result<Inner<'_, T>> {
        MutexGuard::try_map(self.0.lock(), Option::as_mut)
            .map_err(|_| anyhow!("accessing an empty slot"))
    }

    /// Insert data to the slot, and return the old data.
    pub fn insert(&self, data: T) -> Option<T> {
        self.0.lock().deref_mut().replace(data)
    }

    /// Extract the data from the slot. The slot becomes empty after this operation.
    #[must_use]
    pub fn extract(&self) -> Option<T> {
        self.0.lock().deref_mut().take()
    }

    /// Remove the data from the slot.
    pub fn drop(&self) {
        let _ = self.extract();
    }

    /// Swap the data between two slots.
    pub fn swap(&self, other: &Self) {
        let mut self_lock = self.0.lock();
        let mut other_lock = other.0.lock();
        std::mem::swap(&mut *self_lock, &mut *other_lock);
    }
}

/// Locked inner data of a non-empty slot.
pub type Inner<'a, T> = MappedMutexGuard<'a, T>;

#[derive(Debug)]
pub struct InnerDataFrameElem<B: Backend> {
    element: Option<DataFrame>,
    container: DataContainer<B>,
    column_names: IndexSet<String>,
    pub index: DataFrameIndex,
}

impl<B: Backend> InnerDataFrameElem<B> {
    /// Create the element by writing `df` to `name` in `location`, together with its index.
    ///
    /// # Errors
    ///
    /// Returns an error if the index and the dataframe have different lengths, or the backend fails to write the dataframe or the index.
    pub fn new<G: GroupOp<B>>(
        location: &G,
        name: &str,
        index: Option<DataFrameIndex>,
        df: &DataFrame,
    ) -> Result<Self> {
        let index = index.unwrap_or(df.height().into());
        ensure!(
            df.height() == 0 || index.len() == df.height(),
            "cannot create dataframe element as lengths of index and dataframe differ"
        );
        let mut container = df.write(location, name)?;
        index.overwrite(&mut container)?;

        let column_names = df
            .get_column_names()
            .into_iter()
            .map(PlSmallStr::to_string)
            .collect();
        Ok(Self {
            element: None,
            container,
            column_names,
            index,
        })
    }
}

impl<B: Backend> std::fmt::Display for InnerDataFrameElem<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Dataframe element")
    }
}

impl<B: Backend> InnerDataFrameElem<B> {
    pub fn width(&self) -> usize {
        self.column_names.len()
    }

    pub fn height(&self) -> usize {
        self.index.len()
    }

    /// Get a column by name, reading the dataframe if needed.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataframe cannot be read, or has no column called `name`.
    pub fn column(&mut self, name: &str) -> Result<&Column> {
        self.data().and_then(|x| Ok(x.column(name)?))
    }

    pub fn get_column_names(&self) -> &IndexSet<String> {
        &self.column_names
    }

    /// Set a column with a Series.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataframe cannot be read, or the new column does not fit (e.g. its length differs), or the backend fails to write it.
    //TODO: this is not efficient. We should be able to replace a column without reading the whole dataframe.
    pub fn set_column<C: IntoColumn>(&mut self, name: &str, new_col: C) -> Result<()> {
        let mut column = new_col.into_column();
        column.rename(name.into());

        let mut df = self.data()?.clone();
        df.with_column(column)?;
        self.save(df)
    }

    /// Replace the index.
    ///
    /// # Errors
    ///
    /// Returns an error if the new index has a different length, or the backend fails to write it.
    pub fn set_index(&mut self, index: DataFrameIndex) -> Result<()> {
        ensure!(
            self.index.len() == index.len(),
            "cannot change the index as the lengths differ"
        );
        self.index = index;
        self.index.overwrite(&mut self.container)?;
        Ok(())
    }

    /// Get the dataframe, reading it from the backend if it is not cached.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the dataframe.
    pub fn data(&mut self) -> Result<&DataFrame> {
        let df = match self.element.take() {
            Some(df) => df,
            None => DataFrame::read(&self.container)?,
        };
        Ok(self.element.insert(df))
    }

    /// Select rows and columns of the dataframe.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataframe cannot be read, or the selection is invalid (e.g. out of bounds).
    pub fn select<S>(&mut self, selection: &[S]) -> Result<DataFrame>
    where
        S: AsRef<SelectInfoElem>,
    {
        Selectable::try_select(self.data()?, selection)
    }

    /// Select along one axis of the dataframe.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataframe cannot be read, `axis` is out of bounds, or the selection is invalid.
    pub fn select_axis<S>(&mut self, axis: usize, selection: S) -> Result<DataFrame>
    where
        S: AsRef<SelectInfoElem>,
    {
        Selectable::select_axis(self.data()?, axis, selection)
    }

    /// Replace the stored dataframe with `data`.
    ///
    /// # Errors
    ///
    /// Returns an error if the number of rows differs from the index length, or the backend fails to write the dataframe.
    pub fn save(&mut self, data: DataFrame) -> Result<()> {
        let num_recs = data.height();
        ensure!(
            num_recs == 0 || self.index.len() == num_recs,
            "cannot update dataframe as lengths differ"
        );
        let new = data.overwrite(std::mem::take(&mut self.container))?;
        let _ = std::mem::replace(&mut self.container, new);
        self.column_names = data
            .get_column_names()
            .into_iter()
            .map(PlSmallStr::to_string)
            .collect();
        if self.element.is_some() {
            self.element = Some(data);
        }
        Ok(())
    }

    /// inplace subsetting the `DataFrameElem`.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataframe cannot be read, the selection is invalid, or the backend fails to write the result.
    pub fn subset<S>(&mut self, selection: &[S]) -> Result<()>
    where
        S: AsRef<SelectInfoElem>,
    {
        // Select before touching the index: reading the dataframe takes its
        // first dimension shape from the index stored in the container,
        // so we need to select the dataframe before we change the index so the selection is valid.
        let df = self.select(selection)?;
        if let Some(rows) = selection.first() {
            self.index = self.index.select(rows.as_ref())?;
        }
        self.index.overwrite(&mut self.container)?;
        self.save(df)
    }

    /// Inplace subsetting along one axis of the `DataFrameElem`.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataframe cannot be read, the selection is invalid, or the backend fails to write the result.
    pub fn subset_axis<S>(&mut self, axis: usize, selection: S) -> Result<()>
    where
        S: AsRef<SelectInfoElem>,
    {
        let full = SelectInfoElem::full();
        let slice = selection.as_ref().set_axis(axis, 2, &full);
        self.subset(slice.as_slice())
    }
}

pub type DataFrameElem<B> = Slot<InnerDataFrameElem<B>>;

impl<B: Backend> TryFrom<DataContainer<B>> for DataFrameElem<B> {
    type Error = anyhow::Error;

    fn try_from(container: DataContainer<B>) -> Result<Self> {
        match container.encoding_type()? {
            DataType::DataFrame => {
                //let grp = container.as_group()?;
                let index = DataFrameIndex::read(&container)?;
                let column_names = container
                    .get_attr::<Vec<String>>("column-order")?
                    .into_iter()
                    .collect();
                let df = InnerDataFrameElem {
                    element: None,
                    container,
                    column_names,
                    index,
                };
                Ok(Slot::new(df))
            }
            ty => bail!("Expecting a dataframe but found: '{ty}'"),
        }
    }
}

impl<B: Backend> DataFrameElem<B> {
    /// Delete and Remove the data from the element.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to delete the stored data.
    pub fn clear(&self) -> Result<()> {
        if let Some(elem) = self.extract() {
            DataContainer::delete(&elem.container)?;
        }
        Ok(())
    }
}

/// Container holding general data types.
#[derive(Debug)]
pub struct InnerElem<B: Backend> {
    dtype: DataType,
    cache_enabled: bool,
    container: DataContainer<B>,
    element: Option<Data>,
}

impl<B: Backend> std::fmt::Display for InnerElem<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} element, cache_enabled: {}, cached: {}",
            self.dtype,
            if self.cache_enabled { "yes" } else { "no" },
            if self.element.is_some() { "yes" } else { "no" },
        )
    }
}

impl<B: Backend> InnerElem<B> {
    pub fn dtype(&self) -> DataType {
        self.dtype
    }

    pub fn enable_cache(&mut self) {
        self.cache_enabled = true;
    }

    pub fn disable_cache(&mut self) {
        if self.element.is_some() {
            self.element = None;
        }
        self.cache_enabled = false;
    }

    pub fn data(&mut self) -> Result<Data> {
        if let Some(data) = self.element.as_ref() {
            Ok(data.clone())
        } else {
            let data = Data::read(&self.container)?;
            if self.cache_enabled {
                self.element = Some(data.clone());
            }
            Ok(data)
        }
    }

    pub(crate) fn save(&mut self, data: Data) -> Result<()> {
        let new = data.overwrite(std::mem::take(&mut self.container))?;
        let _ = std::mem::replace(&mut self.container, new);
        self.dtype = data.data_type();
        if self.element.is_some() {
            self.element = Some(data);
        }
        Ok(())
    }
}

pub type Elem<B> = Slot<InnerElem<B>>;

impl<B: Backend> TryFrom<DataContainer<B>> for Elem<B> {
    type Error = anyhow::Error;

    fn try_from(container: DataContainer<B>) -> Result<Self> {
        let dtype = container.encoding_type()?;
        let elem = InnerElem {
            dtype,
            cache_enabled: false,
            element: None,
            container,
        };
        Ok(Slot::new(elem))
    }
}

impl<B: Backend> Elem<B> {
    /// Delete and Remove the data from the element.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to delete the stored data.
    pub fn clear(&self) -> Result<()> {
        if let Some(elem) = self.extract() {
            DataContainer::delete(&elem.container)?;
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct InnerArrayElem<B: Backend> {
    dtype: DataType,
    shape: Shape,
    cache_enabled: bool,
    container: DataContainer<B>,
    element: Option<ArrayData>,
}

impl<B: Backend> std::fmt::Display for InnerArrayElem<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} element, cache_enabled: {}, cached: {}",
            self.dtype,
            if self.cache_enabled { "yes" } else { "no" },
            if self.element.is_some() { "yes" } else { "no" },
        )
    }
}

impl<B: Backend> InnerArrayElem<B> {
    pub fn dtype(&self) -> DataType {
        self.dtype
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn is_cached(&self) -> bool {
        self.element.is_some()
    }

    pub fn enable_cache(&mut self) {
        self.cache_enabled = true;
    }

    pub fn disable_cache(&mut self) {
        if self.element.is_some() {
            self.element = None;
        }
        self.cache_enabled = false;
    }

    pub fn data(&mut self) -> Result<ArrayData> {
        if let Some(data) = self.element.as_ref() {
            Ok(data.clone())
        } else {
            let data = ArrayData::read(&self.container)?;
            if self.cache_enabled {
                self.element = Some(data.clone());
            }
            Ok(data)
        }
    }

    pub fn take(&mut self) -> Result<ArrayData> {
        match self.element.take() {
            Some(data) => Ok(data),
            None => ArrayData::read(&self.container),
        }
    }

    pub(crate) fn save(&mut self, data: ArrayData) -> Result<()> {
        let new = data.overwrite(std::mem::take(&mut self.container))?;
        let _ = std::mem::replace(&mut self.container, new);
        self.dtype = data.data_type();
        self.shape = data.shape();
        if self.element.is_some() {
            self.element = Some(data);
        }
        Ok(())
    }

    /// Set the index of a dataframe element. Other data types are left untouched,
    /// as they do not carry an index.
    pub fn set_index(&mut self, index: &DataFrameIndex) -> Result<()> {
        if let DataType::DataFrame = self.dtype {
            ensure!(
                index.len() == self.shape[0],
                "cannot set index as the lengths differ"
            );
            index.overwrite(&mut self.container)?;
        }
        Ok(())
    }

    pub fn select<S>(&mut self, selection: &[S]) -> Result<ArrayData>
    where
        S: AsRef<SelectInfoElem>,
    {
        let ndim = self.shape().ndim();
        if selection.iter().take(ndim).all(|x| x.as_ref().is_full()) {
            self.data()
        } else {
            match self.element.as_ref() {
                Some(data) => data.try_select(selection),
                None => ArrayData::read_select(&self.container, selection),
            }
        }
    }

    pub fn select_axis<S>(&mut self, axis: usize, selection: S) -> Result<ArrayData>
    where
        S: AsRef<SelectInfoElem>,
    {
        let full = SelectInfoElem::full();
        let slice = selection
            .as_ref()
            .set_axis(axis, self.shape().ndim(), &full);
        self.select(slice.as_slice())
    }

    /// Like [`select`](Self::select), but converts to `D` while reading from the backend.
    /// Doesn't fill the cache, as it holds the stored types.
    pub fn select_as<D, S>(&mut self, selection: &[S]) -> Result<D>
    where
        D: ReadableArray,
        ArrayData: ArrayConvert<D>,
        S: AsRef<SelectInfoElem>,
    {
        let ndim = self.shape().ndim();
        let full = selection.iter().take(ndim).all(|x| x.as_ref().is_full());
        match (self.element.as_ref(), full) {
            (Some(data), true) => data.clone().try_convert(),
            (Some(data), false) => data.try_select(selection)?.try_convert(),
            (None, true) => D::read(&self.container),
            (None, false) => D::read_select(&self.container, selection),
        }
    }

    pub fn select_axis_as<D, S>(&mut self, axis: usize, selection: S) -> Result<D>
    where
        D: ReadableArray,
        ArrayData: ArrayConvert<D>,
        S: AsRef<SelectInfoElem>,
    {
        let full = SelectInfoElem::full();
        let slice = selection
            .as_ref()
            .set_axis(axis, self.shape().ndim(), &full);
        self.select_as(slice.as_slice())
    }

    pub(crate) fn subset<S>(&mut self, selection: &[S]) -> Result<()>
    where
        S: AsRef<SelectInfoElem>,
    {
        let data = match self.element.as_ref() {
            Some(data) => data.try_select(selection)?,
            None => ArrayData::read_select(&self.container, selection)?,
        };

        self.shape = data.shape();
        let new = data.overwrite(std::mem::take(&mut self.container))?;
        let _ = std::mem::replace(&mut self.container, new);
        if self.element.is_some() {
            self.element = Some(data);
        }
        Ok(())
    }

    pub(crate) fn subset_axis<S>(&mut self, axis: usize, selection: S) -> Result<()>
    where
        S: AsRef<SelectInfoElem>,
    {
        let full = SelectInfoElem::full();
        let slice = selection
            .as_ref()
            .set_axis(axis, self.shape().ndim(), &full);
        self.subset(slice.as_slice())
    }
}

pub type ArrayElem<B> = Slot<InnerArrayElem<B>>;

/// Container holding matrix data types.
impl<B: Backend> TryFrom<DataContainer<B>> for ArrayElem<B> {
    type Error = anyhow::Error;

    fn try_from(container: DataContainer<B>) -> Result<Self> {
        let dtype = container.encoding_type()?;
        let elem = InnerArrayElem {
            dtype,
            shape: ArrayData::get_shape(&container)?,
            cache_enabled: false,
            element: None,
            container,
        };
        Ok(Slot::new(elem))
    }
}

impl<B: Backend> ArrayElem<B> {
    /// Delete and Remove the data from the element.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to delete the stored data.
    pub fn clear(&self) -> Result<()> {
        if let Some(elem) = self.extract() {
            DataContainer::delete(&elem.container)?;
        }
        Ok(())
    }

    /// Iterate over the array in chunks of `chunk_size` items.
    ///
    /// # Errors
    ///
    /// Returns an error if the slot is empty.
    pub fn chunked<D>(&self, chunk_size: usize) -> Result<ChunkedArrayElem<B, D>>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        ChunkedArrayElem::new(self.clone(), chunk_size)
    }

    /// Like [`chunked`](Self::chunked), but converts each chunk to `D` while reading it.
    ///
    /// # Errors
    ///
    /// Returns an error if the slot is empty.
    pub fn chunked_as<D>(&self, chunk_size: usize) -> Result<ChunkedArrayElem<B, D>>
    where
        D: ReadableArray,
        ArrayData: ArrayConvert<D>,
    {
        ChunkedArrayElem::with_reader(self.clone(), chunk_size, |x, range| {
            x.select_axis_as(0, SelectInfoElem::from(range))
        })
    }
}

/// Horizontal concatenated dataframe elements.
pub struct StackedDataFrame<B: Backend> {
    column_names: IndexSet<String>,
    elems: Arc<Vec<DataFrameElem<B>>>,
    index: VecVecIndex,
}

impl<B: Backend> Clone for StackedDataFrame<B> {
    fn clone(&self) -> Self {
        Self {
            column_names: self.column_names.clone(),
            elems: self.elems.clone(),
            index: self.index.clone(),
        }
    }
}

impl<B: Backend> std::fmt::Display for StackedDataFrame<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "stacked dataframe with columns: '{}'",
            self.column_names.iter().join("', '")
        )
    }
}

impl<B: Backend> StackedDataFrame<B> {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.elems.iter().all(Slot::is_none)
    }

    #[must_use]
    pub fn width(&self) -> usize {
        self.column_names.len()
    }

    #[must_use]
    pub fn height(&self) -> usize {
        self.index.len()
    }

    /// Stack dataframe elements vertically.
    ///
    /// # Errors
    ///
    /// Returns an error if the slots are neither all empty nor all full, or an element cannot be accessed.
    pub fn new(elems: Vec<DataFrameElem<B>>) -> Result<Self> {
        let index = elems
            .iter()
            .map(|x| x.lock().as_ref().map_or(0, InnerDataFrameElem::height))
            .collect();
        if elems.iter().all(Slot::is_none) {
            Ok(Self {
                column_names: IndexSet::new(),
                elems: Arc::new(elems),
                index,
            })
        } else if elems.iter().all(|x| !x.is_none()) {
            let column_names = elems
                .iter()
                .map(|x| x.inner().map(|x| x.get_column_names().clone()))
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .reduce(|shared_keys, next_keys| {
                    shared_keys
                        .intersection(&next_keys)
                        .map(ToOwned::to_owned)
                        .collect()
                })
                .unwrap_or(IndexSet::new());
            Ok(Self {
                column_names,
                elems: Arc::new(elems),
                index,
            })
        } else {
            bail!("slots must be either all empty or all full");
        }
    }

    #[must_use]
    pub fn get_column_names(&self) -> &IndexSet<String> {
        &self.column_names
    }

    /// Read and stack the dataframes, restricted to the shared columns.
    ///
    /// # Errors
    ///
    /// Returns an error if an element is empty, the backend fails to read a dataframe, or the dataframes cannot be stacked.
    pub fn data(&self) -> Result<DataFrame> {
        let columns = self.column_names.iter().map(String::as_str);
        self.elems
            .iter()
            .map(|elem| anyhow::Ok(elem.inner()?.data()?.select(columns.clone())?))
            .process_results(|dfs| <DataFrame as Stackable>::vstack(dfs))?
    }

    /// Select rows and columns of the stacked dataframe.
    ///
    /// # Errors
    ///
    /// Returns an error if an element is empty, the backend fails to read a dataframe, or the selection is invalid.
    pub fn select<S>(&self, selection: &[S]) -> Result<DataFrame>
    where
        S: AsRef<SelectInfoElem>,
    {
        let (indices, mapping) = self.index.split_select(selection[0].as_ref());
        let dfs = self
            .elems
            .iter()
            .enumerate()
            .filter_map(|(i, el)| {
                indices.get(&i).and_then(|idx| {
                    let select: SmallVec<[_; 3]> = std::iter::once(idx)
                        .chain(selection[1..].iter().map(AsRef::as_ref))
                        .collect();
                    el.lock()
                        .as_mut()
                        .map(|x| x.select(select.as_slice()).map(IntoLazy::lazy))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let df = concat(
            &dfs,
            UnionArgs {
                parallel: true,
                rechunk: true,
                ..Default::default()
            },
        )?
        .collect()?;
        if let Some(m) = mapping {
            let select: SmallVec<[SelectInfoElem; 3]> = std::iter::once(m.into())
                .chain(std::iter::repeat_n(
                    (..).into(),
                    selection.as_ref().len() - 1,
                ))
                .collect();
            Selectable::try_select(&df, select.as_slice())
        } else {
            Ok(df)
        }
    }

    /// Get a column by name from the stacked dataframe.
    ///
    /// # Errors
    ///
    /// Returns an error if `name` is not a shared column, or the dataframes cannot be read.
    // TODO: this is not efficient, we should use the index to select the columns
    pub fn column(&self, name: &str) -> Result<Column> {
        if self.column_names.contains(name) {
            Ok(self.data()?.column(name)?.clone())
        } else {
            bail!("key is not present");
        }
    }
}

/// Vertically stacked array elements: never empty, and none of the slots are empty.
pub struct InnerStackedArrayElem<B: Backend> {
    dtype: DataType,
    pub(crate) shape: Shape,
    pub(crate) elems: SmallVec<[ArrayElem<B>; 96]>,
    index: VecVecIndex,
}

impl<B: Backend> std::fmt::Display for InnerStackedArrayElem<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} stacked elements ({}) with {}",
            self.shape,
            self.elems.len(),
            self.dtype,
        )
    }
}

/// Per-element selections of the first axis, the mapping to restore their order,
/// and the selection of the other axes.
type SplitSelection<'a, S> = (HashMap<usize, SelectInfoElem>, Option<Vec<usize>>, &'a [S]);

impl<B: Backend> InnerStackedArrayElem<B> {
    pub fn dtype(&self) -> DataType {
        self.dtype
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn data<D>(&self) -> Result<D>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        self.elems
            .iter()
            .map(|x| x.inner()?.data())
            .process_results(|x| Stackable::vstack(x))??
            .try_into()
            .map_err(Into::into)
    }

    pub fn par_data<D>(&self) -> Result<D>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        let arrays: Vec<_> = self
            .elems
            .par_iter()
            .map(|x| x.inner()?.data())
            .collect::<Result<_>>()?;
        Stackable::vstack(arrays.into_iter())?
            .try_into()
            .map_err(Into::into)
    }

    pub fn select_axis<D, S>(&self, axis: usize, selection: S) -> Result<D>
    where
        D: TryFrom<ArrayData>,
        S: AsRef<SelectInfoElem>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        let full = SelectInfoElem::full();
        let slice = selection.as_ref().set_axis(axis, self.shape.ndim(), &full);
        self.select(slice.as_slice())
    }

    /// Split `selection` into the selection of the first axis and that of the others,
    /// after checking it against the shape.
    fn split_selection<'a, S: AsRef<SelectInfoElem>>(
        &self,
        selection: &'a [S],
    ) -> Result<SplitSelection<'a, S>> {
        SelectInfoBounds::new(&selection, &self.shape)?;
        let full = SelectInfoElem::full();
        let first = selection.first().map_or(&full, AsRef::as_ref);
        let (indices, mapping) = self.index.split_select(first);
        Ok((indices, mapping, selection.get(1..).unwrap_or_default()))
    }

    /// Undo the reordering done by [`VecVecIndex::split_select`].
    fn restore_order<D>(array: ArrayData, mapping: Option<Vec<usize>>) -> Result<D>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        let array = match mapping {
            Some(m) => array.select_axis(0, SelectInfoElem::from(reverse_mapping(m)))?,
            None => array,
        };
        array.try_into().map_err(Into::into)
    }

    pub fn select<D, S>(&self, selection: &[S]) -> Result<D>
    where
        D: TryFrom<ArrayData>,
        S: AsRef<SelectInfoElem>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        self.select_with(selection, |el, select| el.select(select))
    }

    /// Like [`select`](Self::select), but converts each element to `D` while reading it.
    pub fn select_as<D, S>(&self, selection: &[S]) -> Result<D>
    where
        D: ReadableArray + Into<ArrayData> + TryFrom<ArrayData>,
        ArrayData: ArrayConvert<D>,
        S: AsRef<SelectInfoElem>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        self.select_with(selection, |el, select| {
            Ok(el.select_as::<D, _>(select)?.into())
        })
    }

    pub fn select_axis_as<D, S>(&self, axis: usize, selection: S) -> Result<D>
    where
        D: ReadableArray + Into<ArrayData> + TryFrom<ArrayData>,
        ArrayData: ArrayConvert<D>,
        S: AsRef<SelectInfoElem>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        let full = SelectInfoElem::full();
        let slice = selection.as_ref().set_axis(axis, self.shape.ndim(), &full);
        self.select_as(slice.as_slice())
    }

    /// Select from every element with `read`, then stack the results in the selected order.
    fn select_with<D, S>(
        &self,
        selection: &[S],
        read: impl Fn(&mut InnerArrayElem<B>, &[&SelectInfoElem]) -> Result<ArrayData>,
    ) -> Result<D>
    where
        D: TryFrom<ArrayData>,
        S: AsRef<SelectInfoElem>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        let (indices, mapping, rest) = self.split_selection(selection)?;
        let empty = SelectInfoElem::empty();
        // Select from every element, even with an empty selection, so the result keeps its type.
        let array: ArrayData = self
            .elems
            .iter()
            .enumerate()
            .map(|(i, el)| {
                let select: SmallVec<[_; 3]> = std::iter::once(indices.get(&i).unwrap_or(&empty))
                    .chain(rest.iter().map(AsRef::as_ref))
                    .collect();
                read(&mut *el.inner()?, select.as_slice())
            })
            .process_results(|x| Stackable::vstack(x))??;
        Self::restore_order(array, mapping)
    }

    pub fn par_select<D, S>(&self, selection: &[S]) -> Result<D>
    where
        D: Into<ArrayData> + TryFrom<ArrayData> + ReadableArray + Clone,
        S: AsRef<SelectInfoElem> + Sync,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        let (indices, mapping, rest) = self.split_selection(selection)?;
        let arrays: Vec<ArrayData> = self
            .elems
            .par_iter()
            .enumerate()
            .flat_map(|(i, el)| {
                indices.get(&i).map(|idx| {
                    let select: SmallVec<[_; 3]> = std::iter::once(idx)
                        .chain(rest.iter().map(AsRef::as_ref))
                        .collect();
                    el.inner()?.select(select.as_slice())
                })
            })
            .collect::<Result<_>>()?;
        Self::restore_order(Stackable::vstack(arrays.into_iter())?, mapping)
    }

    /// Activate the cache for all elements.
    pub fn enable_cache(&self) {
        for el in &self.elems {
            if let Some(x) = el.lock().as_mut() {
                x.enable_cache();
            }
        }
    }

    /// Deactivate the cache for all elements.
    pub fn disable_cache(&self) {
        for el in &self.elems {
            if let Some(x) = el.lock().as_mut() {
                x.disable_cache();
            }
        }
    }
}

pub struct StackedArrayElem<B: Backend>(pub(crate) Arc<InnerStackedArrayElem<B>>);

impl<B: Backend> Clone for StackedArrayElem<B> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<B: Backend> std::fmt::Display for StackedArrayElem<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.deref().fmt(f)
    }
}

impl<B: Backend> Deref for StackedArrayElem<B> {
    type Target = InnerStackedArrayElem<B>;
    fn deref(&self) -> &InnerStackedArrayElem<B> {
        &self.0
    }
}

impl<B: Backend> StackedArrayElem<B> {
    /// Stack elements, which must be present and agree in dtype and in all axes but the first.
    pub(crate) fn new(elems: SmallVec<[ArrayElem<B>; 96]>) -> Result<Self> {
        let (dtype, mut shape) = {
            let first = elems
                .first()
                .context("cannot stack zero elements")?
                .inner()?;
            (first.dtype(), first.shape().clone())
        };
        ensure!(shape.ndim() > 0, "cannot stack 0-dimensional arrays");
        let index: VecVecIndex = elems
            .iter()
            .map(|x| {
                let x = x.inner()?;
                ensure!(x.dtype() == dtype, "all elements must have the same dtype");
                ensure!(
                    x.shape().ndim() == shape.ndim()
                        && x.shape().as_ref()[1..] == shape.as_ref()[1..],
                    "all elements must have the same shape except for the first axis"
                );
                Ok(x.shape()[0])
            })
            .collect::<Result<_>>()?;
        shape[0] = index.len();
        Ok(Self(Arc::new(InnerStackedArrayElem {
            dtype,
            shape,
            elems,
            index,
        })))
    }

    /// Like [`new`](Self::new), but `None` if no element is present. Fails if only some are.
    pub(crate) fn new_optional(
        elems: impl IntoIterator<Item = ArrayElem<B>>,
    ) -> Result<Option<Self>> {
        let (present, missing): (SmallVec<[_; 96]>, SmallVec<[_; 96]>) =
            elems.into_iter().partition(|x| !x.is_none());
        match (present.is_empty(), missing.is_empty()) {
            (true, _) => Ok(None),
            (false, true) => Self::new(present).map(Some),
            (false, false) => {
                bail!("elements must be present in all or none of the stacked objects")
            }
        }
    }

    /// Iterate over the stacked arrays in chunks of `chunk_size` items.
    ///
    /// # Errors
    ///
    /// Returns an error if an element is empty.
    pub fn chunked<D>(&self, chunk_size: usize) -> Result<StackedChunkedArrayElem<B, D>>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        StackedChunkedArrayElem::new(self.elems.iter().map(|x| x.chunked(chunk_size)))
    }

    /// Like [`chunked`](Self::chunked), but converts each chunk to `D` while reading it.
    ///
    /// # Errors
    ///
    /// Returns an error if an element is empty.
    pub fn chunked_as<D>(&self, chunk_size: usize) -> Result<StackedChunkedArrayElem<B, D>>
    where
        D: ReadableArray,
        ArrayData: ArrayConvert<D>,
    {
        StackedChunkedArrayElem::new(self.elems.iter().map(|x| x.chunked_as(chunk_size)))
    }
}

/// Chunked Arrays
pub struct ChunkedArrayElem<B: Backend, D> {
    /// The underlying array element.
    elem: ArrayElem<B>,
    /// The chunk size.
    chunk_size: usize,
    num_items: usize,
    current_position: usize,
    /// Reads the rows in the range from the element.
    read: fn(&mut InnerArrayElem<B>, std::ops::Range<usize>) -> Result<D>,
}

impl<B: Backend, D> ChunkedArrayElem<B, D> {
    /// Create a chunked view of `elem` with chunks of `chunk_size` items.
    ///
    /// # Errors
    ///
    /// Returns an error if the slot is empty.
    pub fn new(elem: ArrayElem<B>, chunk_size: usize) -> Result<Self>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        Self::with_reader(elem, chunk_size, |x, range| {
            x.select_axis(0, SelectInfoElem::from(range))?
                .try_into()
                .map_err(Into::into)
        })
    }

    fn with_reader(
        elem: ArrayElem<B>,
        chunk_size: usize,
        read: fn(&mut InnerArrayElem<B>, std::ops::Range<usize>) -> Result<D>,
    ) -> Result<Self> {
        let num_items = elem.inner()?.shape()[0];
        Ok(Self {
            elem,
            chunk_size,
            num_items,
            current_position: 0,
            read,
        })
    }
}

impl<B: Backend, D> Iterator for ChunkedArrayElem<B, D> {
    type Item = Result<(D, usize, usize)>;

    fn next(&mut self) -> Option<Self::Item> {
        let (i, j) = if self.current_position < self.num_items {
            let i = self.current_position;
            (i, std::cmp::min(self.num_items, i + self.chunk_size))
        } else if self.current_position == 0 {
            // return an empty array
            (0, 0)
        } else {
            return None;
        };
        self.current_position = j.max(1);
        let data = self
            .elem
            .inner()
            .and_then(|mut x| (self.read)(&mut x, i..j));
        Some(data.map(|x| (x, i, j)))
    }
}

impl<B: Backend, D> ExactSizeIterator for ChunkedArrayElem<B, D> {
    fn len(&self) -> usize {
        let (n, remain) = div_rem(self.num_items, self.chunk_size);
        if remain == 0 { n } else { n + 1 }
    }
}

pub struct StackedChunkedArrayElem<B: Backend, D> {
    arrays: SmallVec<[ChunkedArrayElem<B, D>; 96]>,
    current_position: usize,
    current_array: usize,
}

impl<B: Backend, D> StackedChunkedArrayElem<B, D> {
    pub(crate) fn new(
        arrays: impl Iterator<Item = Result<ChunkedArrayElem<B, D>>>,
    ) -> Result<Self> {
        Ok(Self {
            arrays: arrays.collect::<Result<_>>()?,
            current_position: 0,
            current_array: 0,
        })
    }
}

impl<B: Backend, D> Iterator for StackedChunkedArrayElem<B, D> {
    type Item = Result<(D, usize, usize)>;

    fn next(&mut self) -> Option<Self::Item> {
        let mat = self.arrays.get_mut(self.current_array)?;
        match mat.next() {
            Some(Ok((data, start, stop))) => {
                let new_start = self.current_position;
                let new_stop = new_start + stop - start;
                self.current_position = new_stop;
                Some(Ok((data, new_start, new_stop)))
            }
            Some(Err(e)) => Some(Err(e)),
            None => {
                self.current_array += 1;
                self.next()
            }
        }
    }
}

impl<B: Backend, D> ExactSizeIterator for StackedChunkedArrayElem<B, D> {
    fn len(&self) -> usize {
        self.arrays.iter().map(ExactSizeIterator::len).sum()
    }
}

fn reverse_mapping(mapping: Vec<usize>) -> Vec<usize> {
    let mut res = vec![0; mapping.len()];
    for (i, x) in mapping.into_iter().enumerate() {
        res[x] = i;
    }
    res
}
