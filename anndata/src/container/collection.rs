use crate::{
    backend::{AttributeOp, Backend, DataContainer, GroupOp, read_containers},
    container::base::{ArrayElem, Elem, Inner, Slot, StackedArrayElem},
    data::*,
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use itertools::Itertools;
use log::warn;
use parking_lot::{Mutex, MutexGuard};
use smallvec::{SmallVec, smallvec};
use std::{
    collections::{HashMap, HashSet},
    fmt::Display,
    ops::{Deref, DerefMut},
    sync::Arc,
};

pub struct InnerElemCollection<B: Backend> {
    container: B::Group,
    data: HashMap<String, Elem<B>>,
}

impl<B: Backend> std::fmt::Debug for InnerElemCollection<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, f)
    }
}

impl<B: Backend> Deref for InnerElemCollection<B> {
    type Target = HashMap<String, Elem<B>>;

    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<B: Backend> DerefMut for InnerElemCollection<B> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.data
    }
}

impl<B: Backend> std::fmt::Display for InnerElemCollection<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let keys = self
            .keys()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        write!(f, "Dict with keys: {keys}")
    }
}

impl<B: Backend> InnerElemCollection<B> {
    pub fn add_data(&mut self, key: &str, data: Data) -> Result<()> {
        match self.get_mut(key) {
            None => {
                let container = data.write(&self.container, key)?;
                self.insert(key.to_string(), container.try_into()?);
            }
            Some(elem) => elem.inner()?.save(data)?,
        }
        Ok(())
    }

    pub fn remove_data(&mut self, key: &str) -> Result<()> {
        self.remove(key).map(|x| x.clear()).transpose()?;
        Ok(())
    }
}

/// Creates a collection's group in the file, so a missing one is only written on the first `add`.
pub(crate) type Init<T> = Arc<dyn Fn() -> Result<T> + Send + Sync>;

/// A collection that can be empty and know how to create its group.
pub(crate) trait LazyCollection: Sized {
    fn empty() -> Self;
    fn with_init(self, init: Init<Self>) -> Self;
}

pub struct ElemCollection<B: Backend> {
    slot: Slot<InnerElemCollection<B>>,
    /// Shared by all clones, so closing the file stops every one from re-creating the group.
    init: Slot<Init<Self>>,
}

impl<B: Backend> std::fmt::Debug for ElemCollection<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.slot, f)
    }
}

impl<B: Backend> Clone for ElemCollection<B> {
    fn clone(&self) -> Self {
        Self {
            slot: self.slot.clone(),
            init: self.init.clone(),
        }
    }
}

impl<B: Backend> Display for ElemCollection<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.slot.fmt(f)
    }
}

impl<B: Backend> LazyCollection for ElemCollection<B> {
    fn empty() -> Self {
        Self::empty()
    }
    fn with_init(self, init: Init<Self>) -> Self {
        self.init.insert(init);
        self
    }
}

impl<B: Backend> ElemCollection<B> {
    /// Lock the collection for reading. `None` if it is empty (not created, deleted or closed).
    pub fn lock(&self) -> parking_lot::MutexGuard<'_, Option<InnerElemCollection<B>>> {
        self.slot.lock()
    }

    #[must_use]
    pub fn is_none(&self) -> bool {
        self.slot.is_none()
    }

    /// Drop the collection and its elements from all references, without deleting anything,
    /// and stop it from creating its group again (used when closing the file).
    pub fn drop(&self) {
        if let Some(x) = self.lock().as_ref() {
            x.values().for_each(Slot::drop);
        }
        self.slot.drop();
        self.init.drop();
    }

    #[must_use]
    pub fn empty() -> Self {
        Self {
            slot: Slot::none(),
            init: Slot::none(),
        }
    }

    /// Like [`Slot::inner`], but first creates the group if it is missing.
    pub(crate) fn inner_or_init(&self) -> Result<Inner<'_, InnerElemCollection<B>>> {
        let mut slot = self.slot.lock();
        if slot.is_none()
            && let Some(init) = self.init.lock().clone()
        {
            *slot = init()?.slot.extract();
        }
        MutexGuard::try_map(slot, Option::as_mut).map_err(|_| anyhow!("the collection is closed"))
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lock().as_ref().is_none_or(|x| x.data.is_empty())
    }

    /// Open the collection stored in `container`, reading all its elements.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the group or one of its elements.
    pub fn new(container: B::Group) -> Result<Self> {
        let data = read_containers(&container, Elem::try_from)?;
        let collection = InnerElemCollection { container, data };
        Ok(Self {
            slot: Slot::new(collection),
            init: Slot::none(),
        })
    }

    /// Delete the collection from the backend and drop it.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to delete the group.
    pub fn clear(&self) -> Result<()> {
        self.slot
            .lock()
            .as_ref()
            .map(|x| {
                let g = &x.container;
                g.store()?.delete(&g.path().to_string_lossy())
            })
            .transpose()?;
        self.slot.drop();
        Ok(())
    }
}

#[derive(Debug, Copy, Clone, PartialEq)]
pub enum Axis {
    Row,       // Can perform row-wise operations.
    RowColumn, // Can perform row-wise and/or column-wise operations.
    Pairwise,  // Operations are carried out on both rows and columns at the same time.
}

/// Nullable dimension. None means that the dimension is not set.
/// Dimension can be set only once. Once set, it cannot be changed.
/// Dim is wrapped in Arc<Mutex<>> to allow sharing between multiple `AxisArrays`
/// and other anndata structures.
/// Dim is used to ensure that the shapes of arrays added to `AnnData` are consistent.
#[derive(Debug, Clone)]
pub struct Dim(Arc<Mutex<Option<usize>>>);

impl Dim {
    #[must_use]
    pub fn empty() -> Self {
        Self(Arc::new(Mutex::new(None)))
    }

    #[must_use]
    pub fn new(n: usize) -> Self {
        Self(Arc::new(Mutex::new(Some(n))))
    }

    #[must_use]
    pub fn lock(&self) -> DimLock<'_> {
        DimLock(self.0.lock())
    }

    pub fn try_lock(&self) -> Option<DimLock<'_>> {
        self.0.try_lock().map(DimLock)
    }

    #[must_use]
    pub fn get(&self) -> usize {
        self.lock().get()
    }

    /// Set the dimension to `n`.
    ///
    /// # Errors
    ///
    /// Returns an error if the dimension is already set to a different value.
    pub fn try_set(&self, n: usize) -> Result<()> {
        self.lock().try_set(n)
    }
}

impl Display for Dim {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self.lock().0 {
            None => write!(f, "None"),
            Some(n) => write!(f, "{n}"),
        }
    }
}

/// A lock guard for Dim.
pub struct DimLock<'a>(MutexGuard<'a, Option<usize>>);

impl DimLock<'_> {
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }

    pub fn get(&self) -> usize {
        self.0.unwrap_or(0)
    }

    pub fn try_set(&mut self, n: usize) -> Result<()> {
        if let Some(old) = *self.0
            && old != n
        {
            bail!("dimension cannot be changed from {old} to {n}");
        }
        *self.0 = Some(n);
        Ok(())
    }

    pub(crate) fn set(&mut self, n: usize) {
        *self.0 = Some(n);
    }
}

pub enum IndexedAxis {
    Obs,
    Var,
}

impl IndexedAxis {
    fn as_str(&self) -> &'static str {
        match self {
            IndexedAxis::Obs => "obs",
            IndexedAxis::Var => "var",
        }
    }
}

pub struct InnerAxisArrays<B: Backend> {
    axis: Axis,
    container: B::Group,
    dim1: Option<Dim>, // If dim1 is None, mutating AxisArrays is not allowed.
    dim2: Option<Dim>, // If dim2 is None, mutating RowColumn AxisArrays is not allowed.
    indexed_axis: Option<IndexedAxis>, // Root dataframe ("obs"/"var") holding the names of the first axis, if needed (obsm/varm, but not obsp/varp)
    data: HashMap<String, ArrayElem<B>>,
}

impl<B: Backend> std::fmt::Debug for InnerAxisArrays<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, f)
    }
}

impl<B: Backend> Deref for InnerAxisArrays<B> {
    type Target = HashMap<String, ArrayElem<B>>;

    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<B: Backend> DerefMut for InnerAxisArrays<B> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.data
    }
}

impl<B: Backend> std::fmt::Display for InnerAxisArrays<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ty = match self.axis {
            Axis::Row => "row",
            Axis::RowColumn => "row/column",
            Axis::Pairwise => "pairwise",
        };
        let keys = self
            .keys()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        write!(f, "AxisArrays ({ty}) with keys: {keys}")
    }
}

impl<B: Backend> InnerAxisArrays<B> {
    /// Return the length of the first dimension.
    pub fn size(&self) -> usize {
        if let Some(dim) = &self.dim1 {
            dim.get()
        } else {
            self.data
                .values()
                .next()
                .map_or(0, |x| x.inner().map_or(0, |x| x.shape()[0]))
        }
    }

    fn dim1(&self) -> Result<&Dim> {
        self.dim1
            .as_ref()
            .context("cannot modify AxisArrays without a first dimension")
    }

    fn dim2(&self) -> Result<&Dim> {
        self.dim2
            .as_ref()
            .context("cannot modify AxisArrays without a second dimension")
    }

    /// Names along the first axis, i.e. the index dataframes stored here must have.
    fn axis_names(&self) -> Result<Option<DataFrameIndex>> {
        let Some(indexed_axis) = &self.indexed_axis else {
            return Ok(None);
        };
        let store = self.container.store()?;
        let obs_or_var = indexed_axis.as_str();
        if !store.exists(obs_or_var)? {
            return Ok(None);
        }
        let index = DataFrameIndex::read(&DataContainer::<B>::open(&store, obs_or_var)?)?;
        Ok((!index.is_empty()).then_some(index))
    }

    /// Re-index the dataframes stored here with the current axis names.
    pub(crate) fn update_index(&mut self) -> Result<()> {
        if let Some(index) = self.axis_names()? {
            self.data
                .values()
                .try_for_each(|x| x.inner()?.set_index(&index))?;
        }
        Ok(())
    }

    pub fn add_data<D: Into<ArrayData>>(&mut self, key: &str, data: D) -> Result<()> {
        // Check if the data is compatible with the current size
        let data = data.into();
        let shape = data.shape();
        let is_df = matches!(data, ArrayData::DataFrame(_));
        match self.axis {
            Axis::Row => {
                self.dim1()?.try_set(shape[0])?;
            }
            Axis::RowColumn => {
                self.dim1()?.try_set(shape[0])?;
                self.dim2()?.try_set(shape[1])?;
            }
            Axis::Pairwise => {
                ensure!(
                    shape[0] == shape[1],
                    "expecting a square array, but receive a {shape:?} array"
                );
                self.dim1()?.try_set(shape[0])?;
            }
        }

        match self.get_mut(key) {
            None => {
                let container = data.write(&self.container, key)?;
                let elem = container.try_into()?;
                self.insert(key.to_string(), elem);
            }
            Some(elem) => elem.inner()?.save(data)?,
        }

        // A polars dataframe carries no index, so stamp the axis names onto the
        // one that was just written.
        if is_df && let Some(index) = self.axis_names()? {
            self.data[key].inner()?.set_index(&index)?;
        }
        Ok(())
    }

    pub fn add_data_from_iter<I, D>(&mut self, key: &str, data: I) -> Result<()>
    where
        I: Iterator<Item = D>,
        D: ArrayChunk,
    {
        if let Some(elem) = self.get(key) {
            elem.clear()?;
        }
        let elem = ArrayChunk::write_by_chunk(data, &self.container, key)
            .with_context(|| format!("failed to write data to AxisArrays with key: '{key}'"))?;
        let elem = ArrayElem::try_from(elem)?;

        let shape = { elem.inner()?.shape().clone() };
        match self.axis {
            Axis::Row => {
                if let Err(e) = self.dim1().and_then(|d| d.try_set(shape[0])) {
                    elem.clear()?;
                    bail!(e)
                }
                self.insert(key.to_string(), elem);
                Ok(())
            }
            Axis::RowColumn => {
                if let Err(e) = self
                    .dim1()
                    .and_then(|d| d.try_set(shape[0]))
                    .and(self.dim2().and_then(|d| d.try_set(shape[1])))
                {
                    elem.clear()?;
                    bail!(e)
                }
                self.insert(key.to_string(), elem);
                Ok(())
            }
            Axis::Pairwise => {
                if shape[0] != shape[1] {
                    elem.clear()?;
                    bail!("expecting a square array, but receive a {shape:?} array")
                } else if let Err(e) = self.dim1().and_then(|d| d.try_set(shape[0])) {
                    elem.clear()?;
                    bail!(e)
                }
                self.insert(key.to_string(), elem);
                Ok(())
            }
        }
    }

    pub fn remove_data(&mut self, key: &str) -> Result<()> {
        self.remove(key).map(|x| x.clear()).transpose()?;
        Ok(())
    }

    pub(crate) fn subset(&mut self, selection: &[&SelectInfoElem]) -> Result<()> {
        match self.axis {
            Axis::Row => {
                if selection.len() != 1 {
                    bail!("selection dimension must be 1 for row AxisArrays");
                }
                self.values()
                    .try_for_each(|x| x.inner()?.subset_axis(0, selection[0]))?;

                // We use try_lock here to avoid deadlock in case dim1 is shared with other structures.
                if let Some(mut lock) = self.dim1()?.try_lock() {
                    lock.set(SelectInfoElemBounds::new(selection[0], lock.get())?.len());
                }
            }
            Axis::RowColumn => {
                if selection.len() != 2 {
                    bail!("selection dimension must be 2 for row/column AxisArrays");
                }
                self.values()
                    .try_for_each(|x| x.inner()?.subset(selection))?;
                if let Some(mut lock) = self.dim1()?.try_lock() {
                    lock.set(SelectInfoElemBounds::new(selection[0], lock.get())?.len());
                }
                if let Some(mut lock) = self.dim2()?.try_lock() {
                    lock.set(SelectInfoElemBounds::new(selection[1], lock.get())?.len());
                }
            }
            Axis::Pairwise => {
                if selection.len() != 1 {
                    bail!("selection dimension must be 1 for pairwise AxisArrays");
                }
                self.values().try_for_each(|x| {
                    let full = SelectInfoElem::full();
                    let mut slice: SmallVec<[_; 3]> = smallvec![&full; x.inner()?.shape().ndim()];
                    slice[0] = selection[0];
                    slice[1] = selection[0];
                    x.inner()?.subset(slice.as_slice())
                })?;
                if let Some(mut lock) = self.dim1()?.try_lock() {
                    lock.set(SelectInfoElemBounds::new(selection[0], lock.get())?.len());
                }
            }
        }
        self.update_index()
    }
}

pub struct AxisArrays<B: Backend> {
    slot: Slot<InnerAxisArrays<B>>,
    /// Shared by all clones, so closing the file stops every one from re-creating the group.
    init: Slot<Init<Self>>,
}

impl<B: Backend> std::fmt::Debug for AxisArrays<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.slot, f)
    }
}

impl<B: Backend> std::fmt::Display for AxisArrays<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.slot)
    }
}

impl<B: Backend> Clone for AxisArrays<B> {
    fn clone(&self) -> Self {
        Self {
            slot: self.slot.clone(),
            init: self.init.clone(),
        }
    }
}

impl<B: Backend> LazyCollection for AxisArrays<B> {
    fn empty() -> Self {
        Self::empty()
    }
    fn with_init(self, init: Init<Self>) -> Self {
        self.init.insert(init);
        self
    }
}

impl<B: Backend> AxisArrays<B> {
    /// Lock the collection for reading. `None` if it is empty (not created, deleted or closed).
    pub fn lock(&self) -> parking_lot::MutexGuard<'_, Option<InnerAxisArrays<B>>> {
        self.slot.lock()
    }

    #[must_use]
    pub fn is_none(&self) -> bool {
        self.slot.is_none()
    }

    /// Drop the collection and its elements from all references, without deleting anything,
    /// and stop it from creating its group again (used when closing the file).
    pub fn drop(&self) {
        if let Some(x) = self.lock().as_ref() {
            x.values().for_each(Slot::drop);
        }
        self.slot.drop();
        self.init.drop();
    }

    #[must_use]
    pub fn empty() -> Self {
        Self {
            slot: Slot::none(),
            init: Slot::none(),
        }
    }

    /// Like [`Slot::inner`], but first creates the group if it is missing.
    pub(crate) fn inner_or_init(&self) -> Result<Inner<'_, InnerAxisArrays<B>>> {
        let mut slot = self.slot.lock();
        if slot.is_none()
            && let Some(init) = self.init.lock().clone()
        {
            *slot = init()?.slot.extract();
        }
        MutexGuard::try_map(slot, Option::as_mut).map_err(|_| anyhow!("the collection is closed"))
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lock().as_ref().is_none_or(|x| x.data.is_empty())
    }

    /// Open the axis arrays stored in `group`.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the arrays, or their shapes are inconsistent with each other or with `dim1`/`dim2`.
    pub fn new(
        group: B::Group,
        axis: Axis,
        dim1: Option<&Dim>,
        dim2: Option<&Dim>,
        indexed_axis: Option<IndexedAxis>,
    ) -> Result<Self> {
        let data = read_containers(&group, ArrayElem::try_from)?;

        // Get shapes of arrays
        let shapes = data
            .values()
            .map(|v| anyhow::Ok(v.inner()?.shape().clone()))
            .collect::<Result<Vec<_>>>()?;

        // Check if shapes of arrays conform to axis
        ensure!(
            shapes.iter().map(|x| x[0]).all_equal(),
            "the size of the 1st dimension of arrays must be equal"
        );
        if let Axis::Pairwise = axis {
            ensure!(
                shapes.iter().all(|x| x[0] == x[1]),
                "the size of the 1st and 2nd dimension of arrays must be equal"
            );
        }
        if let Axis::RowColumn = axis {
            ensure!(
                shapes.iter().map(|x| x[1]).all_equal(),
                "the size of the 2nd dimension of arrays must be equal"
            );
        }

        if let Some(s) = shapes.first() {
            if let Some(d) = dim1 {
                d.try_set(s[0])?;
            }
            if let Axis::RowColumn = axis
                && let Some(d) = dim2
            {
                d.try_set(s[1])?;
            }
        }

        let arrays = InnerAxisArrays {
            container: group,
            dim1: dim1.cloned(),
            dim2: dim2.cloned(),
            indexed_axis,
            axis,
            data,
        };
        Ok(Self {
            slot: Slot::new(arrays),
            init: Slot::none(),
        })
    }

    /// Delete the arrays from the backend and drop them.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to delete the group.
    pub fn clear(&self) -> Result<()> {
        self.slot
            .lock()
            .as_ref()
            .map(|x| {
                let g = &x.container;
                g.store()?.delete(&g.path().to_string_lossy())
            })
            .transpose()?;
        self.slot.drop();
        Ok(())
    }
}

/// Stacked axis arrays, providing Read-only access to the data.
pub struct StackedAxisArrays<B: Backend> {
    axis: Axis,
    pub(crate) data: Arc<HashMap<String, StackedArrayElem<B>>>,
}

impl<B: Backend> Clone for StackedAxisArrays<B> {
    fn clone(&self) -> Self {
        Self {
            axis: self.axis,
            data: self.data.clone(),
        }
    }
}

impl<B: Backend> Deref for StackedAxisArrays<B> {
    type Target = HashMap<String, StackedArrayElem<B>>;

    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<B: Backend> std::fmt::Display for StackedAxisArrays<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ty = match self.axis {
            Axis::Row => "row",
            Axis::RowColumn => "row/column",
            Axis::Pairwise => "pairwise",
        };
        let keys = self
            .data
            .keys()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        write!(f, "Stacked AxisArrays ({ty}) with keys: {keys}")
    }
}

impl<B: Backend> StackedAxisArrays<B> {
    #[must_use]
    pub fn empty(axis: Axis) -> Self {
        Self {
            axis,
            data: Arc::new(HashMap::new()),
        }
    }

    pub(crate) fn new(axis: Axis, arrays: &[AxisArrays<B>]) -> Result<Self> {
        if arrays.iter().any(AxisArrays::is_none) {
            return Ok(Self::empty(axis));
        }

        for x in arrays {
            ensure!(
                x.lock().as_ref().is_some_and(|x| x.axis == axis),
                "Axis mismatch"
            );
        }

        let shared_keys: HashSet<String> = arrays
            .iter()
            .map(|x| {
                x.lock()
                    .as_ref()
                    .map_or_else(HashSet::new, |x| x.keys().cloned().collect())
            })
            .reduce(|a, b| a.intersection(&b).cloned().collect())
            .unwrap_or_default();

        let mut ignore_keys = Vec::new();
        let data = shared_keys
            .into_iter()
            .filter_map(|k| {
                let elems = arrays
                    .iter()
                    .map(|x| x.lock().as_ref()?.get(&k).cloned())
                    .collect::<Option<_>>();
                if let Some(Ok(arr)) = elems.map(StackedArrayElem::new) {
                    Some((k, arr))
                } else {
                    ignore_keys.push(k);
                    None
                }
            })
            .collect::<HashMap<_, _>>();
        if !ignore_keys.is_empty() {
            warn!(
                "Unable to create stacked arrays for these keys: {}",
                ignore_keys.join(",")
            );
        }
        Ok(Self {
            axis,
            data: Arc::new(data),
        })
    }

    #[must_use]
    pub fn contains_key(&self, key: &str) -> bool {
        self.data.contains_key(key)
    }
}
