mod dataset;
pub(crate) mod elem_io;

pub use dataset::{AnnDataSet, StackedAnnData};
use elem_io::{new_mapping, open_layers, open_obsm, open_obsp, open_varm, open_varp};

use crate::{
    ArrayElemOp, AxisArraysOp, ElemCollectionOp,
    backend::{Backend, DataContainer, GroupOp, StoreOp},
    container::{
        ArrayElem, AxisArrays, DataFrameElem, Dim, ElemCollection, InnerDataFrameElem, Slot,
    },
    data::{ArrayData, Data, SelectInfoElem, SelectInfoElemBounds, Selectable},
    traits::AnnDataOp,
};

use anyhow::{Result, bail, ensure};
use itertools::Itertools;
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
};

/// Represents an annotated data object backed by a specified backend.
pub struct AnnData<B: Backend> {
    /// The file storage backend.
    pub(crate) file: B::Store,
    /// Number of observations (rows).
    pub(crate) n_obs: Dim,
    /// Number of variables (columns).
    pub(crate) n_vars: Dim,
    /// Data matrix.
    pub(crate) x: ArrayElem<B>,
    /// Observations metadata.
    pub(crate) obs: DataFrameElem<B>,
    /// Observation multi-dimensional annotation.
    pub(crate) obsm: AxisArrays<B>,
    /// Observation pairwise annotation.
    pub(crate) obsp: AxisArrays<B>,
    /// Variables metadata.
    pub(crate) var: DataFrameElem<B>,
    /// Variable multi-dimensional annotation.
    pub(crate) varm: AxisArrays<B>,
    /// Variable pairwise annotation.
    pub(crate) varp: AxisArrays<B>,
    /// Unstructured annotation.
    pub(crate) uns: ElemCollection<B>,
    /// Layers of data.
    pub(crate) layers: AxisArrays<B>,
}

impl<B: Backend> std::fmt::Debug for AnnData<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, f)
    }
}

impl<B: Backend> std::fmt::Display for AnnData<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "AnnData object with n_obs × n_vars = {} × {} backed at '{}'",
            self.n_obs.get(),
            self.n_vars.get(),
            self.filename().display()
        )?;
        if let Some(obs) = self
            .obs
            .lock()
            .as_ref()
            .map(InnerDataFrameElem::get_column_names)
            && !obs.is_empty()
        {
            write!(f, "\n    obs: '{}'", obs.into_iter().join("', '"))?;
        }
        if let Some(var) = self
            .var
            .lock()
            .as_ref()
            .map(InnerDataFrameElem::get_column_names)
            && !var.is_empty()
        {
            write!(f, "\n    var: '{}'", var.into_iter().join("', '"))?;
        }
        if let Some(keys) = self.uns.lock().as_ref().map(|x| x.keys().join("', '"))
            && !keys.is_empty()
        {
            write!(f, "\n    uns: '{keys}'")?;
        }
        if let Some(keys) = self.obsm.lock().as_ref().map(|x| x.keys().join("', '"))
            && !keys.is_empty()
        {
            write!(f, "\n    obsm: '{keys}'")?;
        }
        if let Some(keys) = self.obsp.lock().as_ref().map(|x| x.keys().join("', '"))
            && !keys.is_empty()
        {
            write!(f, "\n    obsp: '{keys}'")?;
        }
        if let Some(keys) = self.varm.lock().as_ref().map(|x| x.keys().join("', '"))
            && !keys.is_empty()
        {
            write!(f, "\n    varm: '{keys}'")?;
        }
        if let Some(keys) = self.varp.lock().as_ref().map(|x| x.keys().join("', '"))
            && !keys.is_empty()
        {
            write!(f, "\n    varp: '{keys}'")?;
        }
        if let Some(keys) = self.layers.lock().as_ref().map(|x| x.keys().join("', '"))
            && !keys.is_empty()
        {
            write!(f, "\n    layers: '{keys}'")?;
        }
        Ok(())
    }
}

impl<B: Backend> AnnData<B> {
    /// Get the data matrix.
    pub fn get_x(&self) -> &ArrayElem<B> {
        &self.x
    }

    /// Get the observations metadata.
    pub fn get_obs(&self) -> &DataFrameElem<B> {
        &self.obs
    }

    /// Get the variables metadata.
    pub fn get_var(&self) -> &DataFrameElem<B> {
        &self.var
    }

    /// Open an existing `AnnData` store.
    ///
    /// # Errors
    ///
    /// Returns an error if the store cannot be read, e.g. a field is malformed or the shapes of fields disagree.
    pub fn open(file: B::Store) -> Result<Self> {
        let n_obs = Dim::empty();
        let n_vars = Dim::empty();

        // Read X
        let x = if file.exists("X")? {
            let x = ArrayElem::try_from(DataContainer::open(&file, "X")?)?;
            let shape = x.inner()?.shape().clone();
            ensure!(shape.ndim() >= 2, "X must have at least 2 dimensions");
            n_obs.try_set(shape[0])?;
            n_vars.try_set(shape[1])?;
            x
        } else {
            Slot::none()
        };

        // Read obs
        let obs = if file.exists("obs")? {
            let obs = DataFrameElem::try_from(DataContainer::open(&file, "obs")?)?;
            n_obs.try_set(obs.inner()?.height())?;
            obs
        } else {
            Slot::none()
        };

        // Read var
        let var = if file.exists("var")? {
            let var = DataFrameElem::try_from(DataContainer::open(&file, "var")?)?;
            n_vars.try_set(var.inner()?.height())?;
            var
        } else {
            Slot::none()
        };

        let obsm = match file.open_group("obsm").or(new_mapping(&file, "obsm")) {
            Ok(group) => open_obsm(group, Some(&n_obs))?,
            _ => AxisArrays::empty(),
        };

        let obsp = match file.open_group("obsp").or(new_mapping(&file, "obsp")) {
            Ok(group) => open_obsp(group, Some(&n_obs))?,
            _ => AxisArrays::empty(),
        };

        let varm = match file.open_group("varm").or(new_mapping(&file, "varm")) {
            Ok(group) => open_varm(group, Some(&n_vars))?,
            _ => AxisArrays::empty(),
        };

        let varp = match file.open_group("varp").or(new_mapping(&file, "varp")) {
            Ok(group) => open_varp(group, Some(&n_vars))?,
            _ => AxisArrays::empty(),
        };

        let uns = match file.open_group("uns").or(new_mapping(&file, "uns")) {
            Ok(group) => ElemCollection::new(group)?,
            _ => ElemCollection::empty(),
        };

        let layers = match file.open_group("layers").or(new_mapping(&file, "layers")) {
            Ok(group) => open_layers(group, Some(&n_obs), Some(&n_vars))?,
            _ => AxisArrays::empty(),
        };

        Ok(Self {
            file,
            n_obs,
            n_vars,
            x,
            obs,
            obsm,
            obsp,
            var,
            varm,
            varp,
            uns,
            layers,
        })
    }

    /// Create a new `AnnData` file.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be created or its groups cannot be initialized.
    pub fn new<P: AsRef<Path>>(filename: P) -> Result<Self> {
        let file = B::new(filename)?;
        let n_obs = Dim::empty();
        let n_vars = Dim::empty();
        Ok(Self {
            x: Slot::none(),
            obs: Slot::none(),
            var: Slot::none(),
            obsm: open_obsm(new_mapping(&file, "obsm")?, Some(&n_obs))?,
            obsp: open_obsp(new_mapping(&file, "obsp")?, Some(&n_obs))?,
            varm: open_varm(new_mapping(&file, "varm")?, Some(&n_vars))?,
            varp: open_varp(new_mapping(&file, "varp")?, Some(&n_vars))?,
            uns: ElemCollection::new(new_mapping(&file, "uns")?)?,
            layers: open_layers(new_mapping(&file, "layers")?, Some(&n_obs), Some(&n_vars))?,
            file,
            n_obs,
            n_vars,
        })
    }

    /// Write the AnnData object to a new file.
    ///
    /// # Arguments
    ///
    /// * `filename` - The path to the output file.
    /// * `partial` - If Some, writes only the specified fields. If None, writes all fields.
    ///   This can be useful for saving space when only a subset of the data is needed.
    ///   Possible fields are: "X", "obs", "var", "obsm", "obsp", "varm", "varp", "uns", "layers".
    /// * `chunk_size` - If None, writes the entire data matrix at once. Otherwise,
    ///   writes the data matrix in chunks of the specified size.
    ///   This can be useful for saving large datasets that do not fit into memory.
    ///
    /// # Errors
    ///
    /// Returns an error if the output file cannot be created or a field cannot be read or written.
    pub fn write<O: Backend, P: AsRef<Path>>(
        &self,
        filename: P,
        partial: Option<HashSet<String>>,
        chunk_size: Option<usize>,
    ) -> Result<()> {
        let saved_fields = match partial {
            Some(set) => set,
            None => [
                "X", "obs", "var", "obsm", "obsp", "varm", "varp", "uns", "layers",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
        };

        let adata = AnnData::<O>::new(filename)?;

        adata.set_n_obs(self.n_obs()?)?;
        adata.set_n_vars(self.n_vars()?)?;

        if !self.get_obs().is_none() && saved_fields.contains("obs") {
            adata.set_obs_names(self.obs_names()?)?;
            adata.set_obs(self.read_obs()?)?;
        }
        if !self.get_var().is_none() && saved_fields.contains("var") {
            adata.set_var_names(self.var_names()?)?;
            adata.set_var(self.read_var()?)?;
        }

        if saved_fields.contains("X") {
            if let Some(chunk_size) = chunk_size {
                if let Some(chunks) = self.x.iter::<ArrayData>(chunk_size)? {
                    chunks
                        .map_ok(|x| x.0)
                        .process_results(|iter| adata.set_x_from_iter(iter))??;
                }
            } else if let Some(x) = self.x.read::<ArrayData>()? {
                adata.set_x(x)?;
            }
        }

        if saved_fields.contains("obsm") {
            self.obsm()?
                .iter_item::<ArrayData>()?
                .process_results(|it| adata.set_obsm(it))??;
        }
        if saved_fields.contains("obsp") {
            self.obsp()?
                .iter_item::<ArrayData>()?
                .process_results(|it| adata.set_obsp(it))??;
        }
        if saved_fields.contains("varm") {
            self.varm()?
                .iter_item::<ArrayData>()?
                .process_results(|it| adata.set_varm(it))??;
        }
        if saved_fields.contains("varp") {
            self.varp()?
                .iter_item::<ArrayData>()?
                .process_results(|it| adata.set_varp(it))??;
        }
        if saved_fields.contains("uns") {
            self.uns()?
                .iter_item::<Data>()?
                .process_results(|it| adata.set_uns(it))??;
        }
        if saved_fields.contains("layers") {
            self.layers()?
                .iter_item::<ArrayData>()?
                .process_results(|it| adata.set_layers(it))??;
        }

        adata.close()
    }

    /// Write a subset of the `AnnData` object to a new file.
    ///
    /// # Errors
    ///
    /// Returns an error if the selection has fewer than two axes or is out of bounds, or a field cannot be read or written.
    pub fn write_select<O, S, P>(&self, selection: S, filename: P) -> Result<()>
    where
        O: Backend,
        S: AsRef<[SelectInfoElem]>,
        P: AsRef<Path>,
    {
        // Extra axes beyond obs/var are passed through to N-D X and layers below.
        let [obs_idx, var_idx, ..] = selection.as_ref() else {
            bail!("write_select needs at least an obs and a var selection");
        };
        let full = SelectInfoElem::full();
        let n_obs = SelectInfoElemBounds::new(&obs_idx, self.n_obs()?)?.len();
        let n_vars = SelectInfoElemBounds::new(&var_idx, self.n_vars()?)?.len();
        let adata = AnnData::<O>::new(filename)?;
        adata.set_n_obs(n_obs)?;
        adata.set_n_vars(n_vars)?;

        if !self.get_obs().is_none() {
            adata.set_obs_names(self.obs_names()?.select(obs_idx)?)?;
            let obs = Selectable::select_axis(&self.read_obs()?, 0, obs_idx)?;
            adata.set_obs(obs)?;
        }
        if !self.get_var().is_none() {
            adata.set_var_names(self.var_names()?.select(var_idx)?)?;
            let var = Selectable::select_axis(&self.read_var()?, 0, var_idx)?;
            adata.set_var(var)?;
        }

        if let Some(x) = self.x.slice::<ArrayData, _>(&selection)? {
            adata.set_x(x)?;
        }

        self.obsm()?
            .iter_item_slice::<ArrayData, _>([obs_idx.clone(), full.clone()])?
            .process_results(|it| adata.set_obsm(it))??;
        self.obsp()?
            .iter_item_slice::<ArrayData, _>([obs_idx.clone(), obs_idx.clone()])?
            .process_results(|it| adata.set_obsp(it))??;
        self.varm()?
            .iter_item_slice::<ArrayData, _>([var_idx.clone(), full])?
            .process_results(|it| adata.set_varm(it))??;
        self.varp()?
            .iter_item_slice::<ArrayData, _>([var_idx.clone(), var_idx.clone()])?
            .process_results(|it| adata.set_varp(it))??;
        self.uns()?
            .iter_item::<Data>()?
            .process_results(|it| adata.set_uns(it))??;
        self.layers()?
            .iter_item_slice::<ArrayData, _>(&selection)?
            .process_results(|it| adata.set_layers(it))??;

        adata.close()
    }

    /// Get the filename of the `AnnData` file.
    pub fn filename(&self) -> PathBuf {
        self.file.filename()
    }

    /// Close the `AnnData` object and release all resources.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to close the file.
    pub fn close(self) -> Result<()> {
        macro_rules! close {
            ($($name:ident),*) => {
                $(
                self.$name.lock().as_ref().map(|x| x.values().for_each(|x| x.drop()));
                self.$name.drop();
                )*
            };
        }
        self.x.drop();
        self.obs.drop();
        self.var.drop();
        close!(obsm, obsp, varm, varp, uns);
        self.file.close()
    }

    /// Subset the `AnnData` object based on a selection.
    ///
    /// # Errors
    ///
    /// Returns an error if the selection is not 2D or is out of bounds, or a field cannot be subset.
    pub fn subset<S>(&self, selection: S) -> Result<()>
    where
        S: AsRef<[SelectInfoElem]>,
    {
        let mut obs_lock = self.n_obs.lock();
        let mut vars_lock = self.n_vars.lock();
        let slice = selection.as_ref();
        ensure!(
            slice.len() == 2,
            format!("subset only supports 2D selections, got {}", slice.len())
        );
        let obs_ix = &slice[0];
        let var_ix = &slice[1];
        // Check the selection before modifying anything
        let new_n_obs = (!obs_lock.is_empty())
            .then(|| anyhow::Ok(SelectInfoElemBounds::new(obs_ix, obs_lock.get())?.len()))
            .transpose()?;
        let new_n_vars = (!vars_lock.is_empty())
            .then(|| anyhow::Ok(SelectInfoElemBounds::new(var_ix, vars_lock.get())?.len()))
            .transpose()?;

        self.x
            .lock()
            .as_mut()
            .map(|x| x.subset(slice))
            .transpose()?;

        self.obs
            .lock()
            .as_mut()
            .map(|x| x.subset_axis(0, obs_ix))
            .transpose()?;
        self.obsm
            .lock()
            .as_mut()
            .map(|obsm| obsm.subset(&[obs_ix]))
            .transpose()?;
        self.obsp
            .lock()
            .as_mut()
            .map(|obsp| obsp.subset(&[obs_ix]))
            .transpose()?;

        self.var
            .lock()
            .as_mut()
            .map(|x| x.subset_axis(0, var_ix))
            .transpose()?;
        self.varm
            .lock()
            .as_mut()
            .map(|varm| varm.subset(&[var_ix]))
            .transpose()?;
        self.varp
            .lock()
            .as_mut()
            .map(|varp| varp.subset(&[var_ix]))
            .transpose()?;

        self.layers
            .lock()
            .as_mut()
            .map(|layers| layers.subset(&[obs_ix, var_ix]))
            .transpose()?;

        if let Some(n) = new_n_obs {
            obs_lock.set(n);
        }
        if let Some(n) = new_n_vars {
            vars_lock.set(n);
        }

        Ok(())
    }
}
