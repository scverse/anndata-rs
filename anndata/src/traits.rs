use std::{collections::HashMap, path::Path};

use crate::{
    AnnData, AnnDataSet, ArrayElem, AxisArrays, Backend, Elem, ElemCollection, StackedArrayElem,
    StackedAxisArrays,
    anndata::elem_io::{new_mapping, open_layers, open_obsm, open_obsp, open_varm, open_varp},
    backend::DataType,
    container::{ChunkedArrayElem, InnerDataFrameElem, StackedChunkedArrayElem},
    data::*,
};

use anyhow::{Context, Result, bail, ensure};
use itertools::Itertools as _;
use polars::prelude::DataFrame;
use smallvec::SmallVec;
use std::ops::Deref;

/// Trait defining operations on an `AnnData` container.
pub trait AnnDataOp {
    type X: ArrayElemOp;
    type AxisArraysRef<'a>: AxisArraysOp
    where
        Self: 'a;
    type ElemCollectionRef<'a>: ElemCollectionOp
    where
        Self: 'a;

    /// Returns the 'X' element.
    ///
    /// # Errors
    ///
    /// Returns an error if the element cannot be opened or the backend fails to read it.
    fn x(&self) -> Result<Self::X>;

    /// Sets the 'X' element from an iterator.
    /// Note: The original data will be lost if an error occurs during the writing.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to write the data, or if the chunks are inconsistent with each other.
    fn set_x_from_iter<I, D>(&self, iter: I) -> Result<()>
    where
        I: Iterator<Item = D>,
        D: ArrayChunk + Into<ArrayData>;

    /// Sets the 'X' element.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to write the data.
    fn set_x<D: Into<ArrayData>>(&self, data: D) -> Result<()>;

    /// Deletes the 'X' element.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to delete the element.
    fn del_x(&self) -> Result<()>;

    /// Returns the number of observations (rows).
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the number of observations.
    fn n_obs(&self) -> Result<usize>;
    /// Returns the number of variables (columns).
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the number of variables.
    fn n_vars(&self) -> Result<usize>;

    /// Sets the number of observations.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to write the new number of observations.
    fn set_n_obs(&self, n: usize) -> Result<()>;
    /// Sets the number of variables.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to write the new number of variables.
    fn set_n_vars(&self, n: usize) -> Result<()>;

    /// Returns the names of observations.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the observation names.
    fn obs_names(&self) -> Result<DataFrameIndex>;
    /// Returns the names of variables.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the variable names.
    fn var_names(&self) -> Result<DataFrameIndex>;

    /// Changes the names of observations.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to write the index, or if its length does not match the number of observations.
    fn set_obs_names(&self, index: DataFrameIndex) -> Result<()>;
    /// Changes the names of variables.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to write the index, or if its length does not match the number of variables.
    fn set_var_names(&self, index: DataFrameIndex) -> Result<()>;

    /// Returns the indices of specified observations.
    ///
    /// # Errors
    ///
    /// Returns an error if the names cannot be read from the backend or if any of `names` is not an observation name.
    fn obs_ix<'a, I: IntoIterator<Item = &'a str>>(&self, names: I) -> Result<Vec<usize>>;
    /// Returns the indices of specified variables.
    ///
    /// # Errors
    ///
    /// Returns an error if the names cannot be read from the backend or if any of `names` is not a variable name.
    fn var_ix<'a, I: IntoIterator<Item = &'a str>>(&self, names: I) -> Result<Vec<usize>>;

    /// Reads the observation annotations.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the observation annotations.
    fn read_obs(&self) -> Result<DataFrame>;
    /// Reads the variable annotations.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the variable annotations.
    fn read_var(&self) -> Result<DataFrame>;

    /// Takes the 'X' element, moving it out of the anndata object.
    ///
    /// # Errors
    ///
    /// Returns an error if the element cannot be read or converted to `D`.
    fn take_x<D>(&self) -> Result<Option<D>>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        self.x()?.take()
    }

    /// Changes the observation annotations.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to write the data, or if the number of rows does not match the number of observations.
    fn set_obs(&self, obs: DataFrame) -> Result<()>;

    /// Changes the variable annotations.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to write the data, or if the number of rows does not match the number of variables.
    fn set_var(&self, var: DataFrame) -> Result<()>;

    /// Deletes the observation annotations.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to delete the observation annotations.
    fn del_obs(&self) -> Result<()>;

    /// Deletes the variable annotations.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to delete the variable annotations.
    fn del_var(&self) -> Result<()>;

    /// Returns a reference to the unstructured data.
    ///
    /// # Errors
    ///
    /// Returns an error if the unstructured data cannot be opened.
    fn uns(&self) -> Result<Self::ElemCollectionRef<'_>>;
    /// Returns a reference to the observation matrix.
    ///
    /// # Errors
    ///
    /// Returns an error if the observation matrix cannot be opened.
    fn obsm(&self) -> Result<Self::AxisArraysRef<'_>>;
    /// Returns a reference to the observation pairwise data.
    ///
    /// # Errors
    ///
    /// Returns an error if the observation pairwise data cannot be opened.
    fn obsp(&self) -> Result<Self::AxisArraysRef<'_>>;
    /// Returns a reference to the variable matrix.
    ///
    /// # Errors
    ///
    /// Returns an error if the variable matrix cannot be opened.
    fn varm(&self) -> Result<Self::AxisArraysRef<'_>>;
    /// Returns a reference to the variable pairwise data.
    ///
    /// # Errors
    ///
    /// Returns an error if the variable pairwise data cannot be opened.
    fn varp(&self) -> Result<Self::AxisArraysRef<'_>>;
    /// Returns a reference to the layers.
    ///
    /// # Errors
    ///
    /// Returns an error if the layers cannot be opened.
    fn layers(&self) -> Result<Self::AxisArraysRef<'_>>;

    /// Sets the unstructured data.
    ///
    /// # Errors
    ///
    /// Returns an error if the existing data cannot be deleted or if adding any item fails.
    fn set_uns<I, D>(&self, data: I) -> Result<()>
    where
        I: IntoIterator<Item = (String, D)>,
        D: Into<Data>,
    {
        self.del_uns()?;
        let uns = self.uns()?;
        data.into_iter().try_for_each(|(k, v)| uns.add(&k, v))
    }

    /// Sets the observation matrix.
    ///
    /// # Errors
    ///
    /// Returns an error if the existing data cannot be deleted or if adding any item fails.
    fn set_obsm<I, D>(&self, data: I) -> Result<()>
    where
        I: IntoIterator<Item = (String, D)>,
        D: Into<ArrayData>,
    {
        self.del_obsm()?;
        let obsm = self.obsm()?;
        data.into_iter().try_for_each(|(k, v)| obsm.add(&k, v))
    }

    /// Sets the observation pairwise data.
    ///
    /// # Errors
    ///
    /// Returns an error if the existing data cannot be deleted or if adding any item fails.
    fn set_obsp<I, D>(&self, data: I) -> Result<()>
    where
        I: IntoIterator<Item = (String, D)>,
        D: Into<ArrayData>,
    {
        self.del_obsp()?;
        let obsp = self.obsp()?;
        data.into_iter().try_for_each(|(k, v)| obsp.add(&k, v))
    }
    /// Sets the variable matrix.
    ///
    /// # Errors
    ///
    /// Returns an error if the existing data cannot be deleted or if adding any item fails.
    fn set_varm<I, D>(&self, data: I) -> Result<()>
    where
        I: IntoIterator<Item = (String, D)>,
        D: Into<ArrayData>,
    {
        self.del_varm()?;
        let varm = self.varm()?;
        data.into_iter().try_for_each(|(k, v)| varm.add(&k, v))
    }
    /// Sets the variable pairwise data.
    ///
    /// # Errors
    ///
    /// Returns an error if the existing data cannot be deleted or if adding any item fails.
    fn set_varp<I, D>(&self, data: I) -> Result<()>
    where
        I: IntoIterator<Item = (String, D)>,
        D: Into<ArrayData>,
    {
        self.del_varp()?;
        let varp = self.varp()?;
        data.into_iter().try_for_each(|(k, v)| varp.add(&k, v))
    }
    /// Sets the layers.
    ///
    /// # Errors
    ///
    /// Returns an error if the existing data cannot be deleted or if adding any item fails.
    fn set_layers<I, D>(&self, data: I) -> Result<()>
    where
        I: IntoIterator<Item = (String, D)>,
        D: Into<ArrayData>,
    {
        self.del_layers()?;
        let layers = self.layers()?;
        data.into_iter().try_for_each(|(k, v)| layers.add(&k, v))
    }

    /// Deletes the unstructured data.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to delete the unstructured data.
    fn del_uns(&self) -> Result<()>;
    /// Deletes the observation matrix.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to delete the observation matrix.
    fn del_obsm(&self) -> Result<()>;
    /// Deletes the observation pairwise data.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to delete the observation pairwise data.
    fn del_obsp(&self) -> Result<()>;
    /// Deletes the variable matrix.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to delete the variable matrix.
    fn del_varm(&self) -> Result<()>;
    /// Deletes the variable pairwise data.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to delete the variable pairwise data.
    fn del_varp(&self) -> Result<()>;
    /// Deletes the layers.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to delete the layers.
    fn del_layers(&self) -> Result<()>;

    /// Split the `AnnDataSet` object into multiple `AnnData` objects based on grouping keys.
    /// The length of the grouping keys must match the number of observations.
    ///
    /// # Arguments:
    /// * `keys` - A slice of grouping keys. If key is None, the corresponding observation will not be included in any split `AnnData`.
    /// * `out_dir` - The output directory to save the split `AnnData` files.
    ///
    /// # Returns:
    /// A `HashMap` mapping each unique key to its corresponding `AnnData` object.
    ///
    /// # Errors
    ///
    /// Returns an error if the length of `keys` does not match the number of observations, or if creating the output directory or any of the split files fails.
    fn split_obs_by<B: Backend, P: AsRef<Path>>(
        &self,
        keys: &[Option<String>],
        out_dir: P,
    ) -> Result<HashMap<String, AnnData<B>>> {
        let n_vars = self.n_vars()?;
        ensure!(
            keys.len() == self.n_obs()?,
            "Length of grouping keys must match number of observations"
        );

        let mut indices = HashMap::new();
        keys.iter().enumerate().for_each(|(i, key)| {
            if let Some(key) = key {
                indices.entry(key).or_insert(Vec::new()).push(i);
            }
        });

        // Create anndata files
        std::fs::create_dir_all(&out_dir)?;
        let adatas: Vec<_> = indices
            .into_iter()
            .map(|(key, idx)| {
                let path = out_dir.as_ref().join(format!("{key}.h5ad"));
                let adata = AnnData::<B>::new(&path)?;
                adata.set_n_obs(idx.len())?;
                adata.set_n_vars(n_vars)?;
                anyhow::Ok((key, adata, idx))
            })
            .try_collect()?;
        // The group of each observation, as a position in `adatas`
        let mut groups = vec![None; keys.len()];
        for (g, (_, _, idx)) in adatas.iter().enumerate() {
            for &i in idx {
                groups[i] = Some(g);
            }
        }

        // Copy obs and var
        {
            let obs_names = self.obs_names()?;
            let var_names = self.var_names()?;
            let var = self.read_var()?;
            let obs = self.read_obs()?;
            for (_, adata, idx) in &adatas {
                let idx = SelectInfoElem::from(idx);
                if !obs_names.is_empty() {
                    adata.set_obs_names(obs_names.select(&idx)?)?;
                }
                if !var_names.is_empty() {
                    adata.set_var_names(var_names.clone())?;
                }
                adata.set_var(var.clone())?;
                adata.set_obs(Selectable::select_axis(&obs, 0, idx)?)?;
            }
        }

        // Copy X
        let x = self.x()?;
        if let (Some(dtype), Some(chunks)) = (x.dtype(), x.chunks::<ArrayData>(10000)?) {
            // One builder per group, in the order of `adatas`
            let mut x_builders: Vec<_> = match dtype {
                DataType::Array(t) => adatas
                    .iter()
                    .map(|(_, adata, _)| MatrixBuilder::new_dense(&adata.file, "X", t))
                    .try_collect()?,
                DataType::CsrMatrix { dtype: t, .. } => adatas
                    .iter()
                    .map(|(_, adata, _)| MatrixBuilder::new_sparse(&adata.file, "X", t))
                    .try_collect()?,
                _ => anyhow::bail!("Unsupported data type for X"),
            };

            for chunk in chunks {
                let (chunk, start, end) = chunk?;
                let mut rows = vec![Vec::new(); adatas.len()];
                for (i, g) in groups[start..end].iter().enumerate() {
                    if let Some(g) = g {
                        rows[*g].push(i);
                    }
                }
                for (builder, rows) in x_builders.iter_mut().zip(rows) {
                    if !rows.is_empty() {
                        builder.add(chunk.select_axis(0, SelectInfoElem::from(&rows))?)?;
                    }
                }
            }

            for ((_, adata, _), builder) in adatas.iter().zip(x_builders) {
                adata.x.swap(&builder.finish()?);
            }
        }

        Ok(adatas
            .into_iter()
            .map(|(key, adata, _)| (key.clone(), adata))
            .collect())
    }
}

impl<T: AnnDataOp> AnnDataOp for &T {
    type X = T::X;
    type AxisArraysRef<'a>
        = T::AxisArraysRef<'a>
    where
        Self: 'a;
    type ElemCollectionRef<'a>
        = T::ElemCollectionRef<'a>
    where
        Self: 'a;

    fn x(&self) -> Result<Self::X> {
        (*self).x()
    }

    fn set_x_from_iter<I, D>(&self, iter: I) -> Result<()>
    where
        I: Iterator<Item = D>,
        D: ArrayChunk + Into<ArrayData>,
    {
        (*self).set_x_from_iter(iter)
    }

    fn set_x<D: Into<ArrayData>>(&self, data: D) -> Result<()> {
        (*self).set_x(data)
    }

    fn del_x(&self) -> Result<()> {
        (*self).del_x()
    }

    fn n_obs(&self) -> Result<usize> {
        (*self).n_obs()
    }

    fn n_vars(&self) -> Result<usize> {
        (*self).n_vars()
    }

    fn set_n_obs(&self, n: usize) -> Result<()> {
        (*self).set_n_obs(n)
    }

    fn set_n_vars(&self, n: usize) -> Result<()> {
        (*self).set_n_vars(n)
    }

    fn obs_names(&self) -> Result<DataFrameIndex> {
        (*self).obs_names()
    }

    fn var_names(&self) -> Result<DataFrameIndex> {
        (*self).var_names()
    }

    fn set_obs_names(&self, index: DataFrameIndex) -> Result<()> {
        (*self).set_obs_names(index)
    }

    fn set_var_names(&self, index: DataFrameIndex) -> Result<()> {
        (*self).set_var_names(index)
    }

    fn obs_ix<'a, I: IntoIterator<Item = &'a str>>(&self, names: I) -> Result<Vec<usize>> {
        (*self).obs_ix(names)
    }

    fn var_ix<'a, I: IntoIterator<Item = &'a str>>(&self, names: I) -> Result<Vec<usize>> {
        (*self).var_ix(names)
    }

    fn read_obs(&self) -> Result<DataFrame> {
        (*self).read_obs()
    }

    fn read_var(&self) -> Result<DataFrame> {
        (*self).read_var()
    }

    fn set_obs(&self, obs: DataFrame) -> Result<()> {
        (*self).set_obs(obs)
    }

    fn set_var(&self, var: DataFrame) -> Result<()> {
        (*self).set_var(var)
    }

    fn del_obs(&self) -> Result<()> {
        (*self).del_obs()
    }

    fn del_var(&self) -> Result<()> {
        (*self).del_var()
    }

    fn uns(&self) -> Result<Self::ElemCollectionRef<'_>> {
        (*self).uns()
    }

    fn obsm(&self) -> Result<Self::AxisArraysRef<'_>> {
        (*self).obsm()
    }

    fn obsp(&self) -> Result<Self::AxisArraysRef<'_>> {
        (*self).obsp()
    }

    fn varm(&self) -> Result<Self::AxisArraysRef<'_>> {
        (*self).varm()
    }

    fn varp(&self) -> Result<Self::AxisArraysRef<'_>> {
        (*self).varp()
    }

    fn layers(&self) -> Result<Self::AxisArraysRef<'_>> {
        (*self).layers()
    }

    fn set_uns<I, D>(&self, data: I) -> Result<()>
    where
        I: IntoIterator<Item = (String, D)>,
        D: Into<Data>,
    {
        (*self).set_uns(data)
    }

    fn set_obsm<I, D>(&self, data: I) -> Result<()>
    where
        I: IntoIterator<Item = (String, D)>,
        D: Into<ArrayData>,
    {
        (*self).set_obsm(data)
    }

    fn set_obsp<I, D>(&self, data: I) -> Result<()>
    where
        I: IntoIterator<Item = (String, D)>,
        D: Into<ArrayData>,
    {
        (*self).set_obsp(data)
    }

    fn set_varm<I, D>(&self, data: I) -> Result<()>
    where
        I: IntoIterator<Item = (String, D)>,
        D: Into<ArrayData>,
    {
        (*self).set_varm(data)
    }

    fn set_varp<I, D>(&self, data: I) -> Result<()>
    where
        I: IntoIterator<Item = (String, D)>,
        D: Into<ArrayData>,
    {
        (*self).set_varp(data)
    }

    fn del_uns(&self) -> Result<()> {
        (*self).del_uns()
    }

    fn del_obsm(&self) -> Result<()> {
        (*self).del_obsm()
    }

    fn del_obsp(&self) -> Result<()> {
        (*self).del_obsp()
    }

    fn del_varm(&self) -> Result<()> {
        (*self).del_varm()
    }

    fn del_varp(&self) -> Result<()> {
        (*self).del_varp()
    }

    fn del_layers(&self) -> Result<()> {
        (*self).del_layers()
    }

    fn set_layers<I, D>(&self, data: I) -> Result<()>
    where
        I: IntoIterator<Item = (String, D)>,
        D: Into<ArrayData>,
    {
        (*self).set_layers(data)
    }
}

impl<B: Backend> AnnDataOp for AnnData<B> {
    type X = ArrayElem<B>;
    type AxisArraysRef<'a> = &'a AxisArrays<B>;
    type ElemCollectionRef<'a> = &'a ElemCollection<B>;

    fn x(&self) -> Result<Self::X> {
        Ok(self.x.clone())
    }

    fn set_x_from_iter<I: Iterator<Item = D>, D: ArrayChunk>(&self, iter: I) -> Result<()> {
        let mut obs_lock = self.n_obs.lock();
        let mut vars_lock = self.n_vars.lock();
        self.del_x()?;
        let new_elem = ArrayElem::try_from(ArrayChunk::write_by_chunk(iter, &self.file, "X")?)?;
        let shape = new_elem.inner()?.shape().clone();

        match obs_lock.try_set(shape[0]).and(vars_lock.try_set(shape[1])) {
            Ok(()) => {
                self.x.swap(&new_elem);
                Ok(())
            }
            Err(e) => {
                new_elem.clear()?;
                Err(e)
            }
        }
    }

    fn set_x<D: Into<ArrayData>>(&self, data: D) -> Result<()> {
        let data = data.into();
        let shape = data.shape();
        ensure!(
            shape.ndim() >= 2,
            "X must be a N dimensional array, where N >= 2"
        );
        self.n_obs.try_set(shape[0])?;
        self.n_vars.try_set(shape[1])?;

        if self.x.is_none() {
            let new_elem = ArrayElem::try_from(data.write(&self.file, "X")?)?;
            self.x.swap(&new_elem);
        } else {
            self.x.inner()?.save(data)?;
        }
        Ok(())
    }

    fn del_x(&self) -> Result<()> {
        self.x.clear()
    }

    fn n_obs(&self) -> Result<usize> {
        Ok(self.n_obs.get())
    }
    fn n_vars(&self) -> Result<usize> {
        Ok(self.n_vars.get())
    }

    fn set_n_obs(&self, n: usize) -> Result<()> {
        let mut n_obs = self.n_obs.lock();
        if let Err(e) = n_obs.try_set(n) {
            if self.x.is_none()
                && self.obs.is_none()
                && self.obsm()?.is_empty()
                && self.obsp()?.is_empty()
                && self.layers()?.is_empty()
            {
                n_obs.set(n);
            } else {
                return Err(e);
            }
        }
        Ok(())
    }
    fn set_n_vars(&self, n: usize) -> Result<()> {
        let mut n_vars = self.n_vars.lock();
        if let Err(e) = n_vars.try_set(n) {
            if self.x.is_none()
                && self.var.is_none()
                && self.varm()?.is_empty()
                && self.varp()?.is_empty()
                && self.layers()?.is_empty()
            {
                n_vars.set(n);
            } else {
                return Err(e);
            }
        }
        Ok(())
    }

    fn obs_names(&self) -> Result<DataFrameIndex> {
        Ok(self
            .obs
            .lock()
            .as_ref()
            .map_or(DataFrameIndex::empty(), |obs| obs.index.clone()))
    }

    fn var_names(&self) -> Result<DataFrameIndex> {
        Ok(self
            .var
            .lock()
            .as_ref()
            .map_or(DataFrameIndex::empty(), |var| var.index.clone()))
    }

    fn set_obs_names(&self, index: DataFrameIndex) -> Result<()> {
        self.n_obs.try_set(index.len())?;
        if self.obs.is_none() {
            let df = InnerDataFrameElem::new(&self.file, "obs", Some(index), &DataFrame::empty())?;
            self.obs.insert(df);
        } else {
            self.obs.inner()?.set_index(index)?;
        }
        // Dataframes in obsm are indexed by the obs names.
        self.obsm
            .lock()
            .as_mut()
            .map(super::container::collection::InnerAxisArrays::update_index)
            .transpose()?;
        Ok(())
    }

    fn set_var_names(&self, index: DataFrameIndex) -> Result<()> {
        self.n_vars.try_set(index.len())?;
        if self.var.is_none() {
            let df = InnerDataFrameElem::new(&self.file, "var", Some(index), &DataFrame::empty())?;
            self.var.insert(df);
        } else {
            self.var.inner()?.set_index(index)?;
        }
        self.varm
            .lock()
            .as_mut()
            .map(super::container::collection::InnerAxisArrays::update_index)
            .transpose()?;
        Ok(())
    }

    fn obs_ix<'a, I: IntoIterator<Item = &'a str>>(&self, names: I) -> Result<Vec<usize>> {
        let inner = self.obs.inner()?;
        names
            .into_iter()
            .map(|i| {
                inner
                    .index
                    .get_index(i)
                    .context(format!("'{i}' does not exist in obs_names"))
            })
            .collect()
    }

    fn var_ix<'a, I: IntoIterator<Item = &'a str>>(&self, names: I) -> Result<Vec<usize>> {
        let inner = self.var.inner()?;
        names
            .into_iter()
            .map(|i| {
                inner
                    .index
                    .get_index(i)
                    .context(format!("'{i}' does not exist in obs_names"))
            })
            .collect()
    }

    fn read_obs(&self) -> Result<DataFrame> {
        self.get_obs()
            .lock()
            .as_mut()
            .map_or(Ok(DataFrame::empty()), |x| x.data().cloned())
    }
    fn read_var(&self) -> Result<DataFrame> {
        self.get_var()
            .lock()
            .as_mut()
            .map_or(Ok(DataFrame::empty()), |x| x.data().cloned())
    }

    fn set_obs(&self, obs: DataFrame) -> Result<()> {
        let nrows = obs.height();
        if nrows != 0 || obs.width() != 0 {
            self.n_obs.try_set(nrows)?;
            if self.obs.is_none() {
                self.obs
                    .insert(InnerDataFrameElem::new(&self.file, "obs", None, &obs)?);
            } else {
                self.obs.inner()?.save(obs)?;
            }
        }
        Ok(())
    }

    fn set_var(&self, var: DataFrame) -> Result<()> {
        let nrows = var.height();
        if nrows != 0 || var.width() != 0 {
            self.n_vars.try_set(nrows)?;
            if self.var.is_none() {
                self.var
                    .insert(InnerDataFrameElem::new(&self.file, "var", None, &var)?);
            } else {
                self.var.inner()?.save(var)?;
            }
        }
        Ok(())
    }

    fn del_obs(&self) -> Result<()> {
        self.get_obs().clear()
    }

    fn del_var(&self) -> Result<()> {
        self.get_var().clear()
    }

    fn uns(&self) -> Result<Self::ElemCollectionRef<'_>> {
        if self.uns.is_none() {
            let elems = new_mapping(&self.file, "uns").and_then(ElemCollection::new);
            if let Ok(uns) = elems {
                self.uns.swap(&uns);
            }
        }
        Ok(&self.uns)
    }
    fn obsm(&self) -> Result<Self::AxisArraysRef<'_>> {
        if self.obsm.is_none() {
            let arrays =
                new_mapping(&self.file, "obsm").and_then(|g| open_obsm(g, Some(&self.n_obs)));
            if let Ok(obsm) = arrays {
                self.obsm.swap(&obsm);
            }
        }
        Ok(&self.obsm)
    }
    fn obsp(&self) -> Result<Self::AxisArraysRef<'_>> {
        if self.obsp.is_none() {
            let arrays =
                new_mapping(&self.file, "obsp").and_then(|g| open_obsp(g, Some(&self.n_obs)));
            if let Ok(obsp) = arrays {
                self.obsp.swap(&obsp);
            }
        }
        Ok(&self.obsp)
    }
    fn varm(&self) -> Result<Self::AxisArraysRef<'_>> {
        if self.varm.is_none() {
            let arrays =
                new_mapping(&self.file, "varm").and_then(|g| open_varm(g, Some(&self.n_vars)));
            if let Ok(varm) = arrays {
                self.varm.swap(&varm);
            }
        }
        Ok(&self.varm)
    }
    fn varp(&self) -> Result<Self::AxisArraysRef<'_>> {
        if self.varp.is_none() {
            let arrays =
                new_mapping(&self.file, "varp").and_then(|g| open_varp(g, Some(&self.n_vars)));
            if let Ok(varp) = arrays {
                self.varp.swap(&varp);
            }
        }
        Ok(&self.varp)
    }
    fn layers(&self) -> Result<Self::AxisArraysRef<'_>> {
        if self.layers.is_none() {
            let arrays = new_mapping(&self.file, "layers")
                .and_then(|g| open_layers(g, Some(&self.n_obs), Some(&self.n_vars)));
            if let Ok(layers) = arrays {
                self.layers.swap(&layers);
            }
        }
        Ok(&self.layers)
    }

    fn del_uns(&self) -> Result<()> {
        self.uns.clear()
    }
    fn del_obsm(&self) -> Result<()> {
        self.obsm.clear()
    }
    fn del_obsp(&self) -> Result<()> {
        self.obsp.clear()
    }
    fn del_varm(&self) -> Result<()> {
        self.varm.clear()
    }
    fn del_varp(&self) -> Result<()> {
        self.varp.clear()
    }
    fn del_layers(&self) -> Result<()> {
        self.layers.clear()
    }
}

impl<B: Backend> AnnDataOp for AnnDataSet<B> {
    type X = Option<StackedArrayElem<B>>;
    type AxisArraysRef<'a> = &'a AxisArrays<B>;
    type ElemCollectionRef<'a> = &'a ElemCollection<B>;

    fn x(&self) -> Result<Self::X> {
        Ok(self.anndatas.inner()?.x.clone())
    }

    fn set_x_from_iter<I: Iterator<Item = D>, D: ArrayChunk>(&self, _iter: I) -> Result<()> {
        bail!("cannot set X in AnnDataSet")
    }

    fn set_x<D: Into<ArrayData>>(&self, _: D) -> Result<()> {
        bail!("cannot set X in AnnDataSet")
    }

    fn del_x(&self) -> Result<()> {
        bail!("cannot delete X in AnnDataSet")
    }

    fn n_obs(&self) -> Result<usize> {
        Ok(self.anndatas.inner()?.n_obs)
    }
    fn n_vars(&self) -> Result<usize> {
        Ok(self.anndatas.inner()?.n_vars)
    }
    fn set_n_obs(&self, n: usize) -> Result<()> {
        self.annotation.set_n_obs(n)
    }
    fn set_n_vars(&self, n: usize) -> Result<()> {
        self.annotation.set_n_vars(n)
    }

    fn obs_ix<'a, I: IntoIterator<Item = &'a str>>(&self, names: I) -> Result<Vec<usize>> {
        self.annotation.obs_ix(names)
    }
    fn var_ix<'a, I: IntoIterator<Item = &'a str>>(&self, names: I) -> Result<Vec<usize>> {
        self.annotation.var_ix(names)
    }
    fn obs_names(&self) -> Result<DataFrameIndex> {
        self.annotation.obs_names()
    }
    fn var_names(&self) -> Result<DataFrameIndex> {
        self.annotation.var_names()
    }
    fn set_obs_names(&self, index: DataFrameIndex) -> Result<()> {
        self.annotation.set_obs_names(index)
    }
    fn set_var_names(&self, index: DataFrameIndex) -> Result<()> {
        self.annotation.set_var_names(index)
    }

    fn read_obs(&self) -> Result<DataFrame> {
        self.annotation.read_obs()
    }
    fn read_var(&self) -> Result<DataFrame> {
        self.annotation.read_var()
    }
    fn set_obs(&self, obs: DataFrame) -> Result<()> {
        self.annotation.set_obs(obs)
    }
    fn set_var(&self, var: DataFrame) -> Result<()> {
        self.annotation.set_var(var)
    }
    fn del_obs(&self) -> Result<()> {
        self.annotation.del_obs()
    }
    fn del_var(&self) -> Result<()> {
        self.annotation.del_var()
    }

    fn uns(&self) -> Result<Self::ElemCollectionRef<'_>> {
        self.annotation.uns()
    }
    fn obsm(&self) -> Result<Self::AxisArraysRef<'_>> {
        self.annotation.obsm()
    }
    fn obsp(&self) -> Result<Self::AxisArraysRef<'_>> {
        self.annotation.obsp()
    }
    fn varm(&self) -> Result<Self::AxisArraysRef<'_>> {
        self.annotation.varm()
    }
    fn varp(&self) -> Result<Self::AxisArraysRef<'_>> {
        self.annotation.varp()
    }
    fn layers(&self) -> Result<Self::AxisArraysRef<'_>> {
        self.annotation.layers()
    }

    fn set_uns<I, D>(&self, data: I) -> Result<()>
    where
        I: IntoIterator<Item = (String, D)>,
        D: Into<Data>,
    {
        self.annotation.set_uns(data)
    }

    fn set_obsm<I, D>(&self, data: I) -> Result<()>
    where
        I: IntoIterator<Item = (String, D)>,
        D: Into<ArrayData>,
    {
        self.annotation.set_obsm(data)
    }

    fn set_obsp<I, D>(&self, data: I) -> Result<()>
    where
        I: IntoIterator<Item = (String, D)>,
        D: Into<ArrayData>,
    {
        self.annotation.set_obsp(data)
    }

    fn set_varm<I, D>(&self, data: I) -> Result<()>
    where
        I: IntoIterator<Item = (String, D)>,
        D: Into<ArrayData>,
    {
        self.annotation.set_varm(data)
    }

    fn set_varp<I, D>(&self, data: I) -> Result<()>
    where
        I: IntoIterator<Item = (String, D)>,
        D: Into<ArrayData>,
    {
        self.annotation.set_varp(data)
    }

    fn del_uns(&self) -> Result<()> {
        self.annotation.del_uns()
    }
    fn del_obsm(&self) -> Result<()> {
        self.annotation.del_obsm()
    }
    fn del_obsp(&self) -> Result<()> {
        self.annotation.del_obsp()
    }
    fn del_varm(&self) -> Result<()> {
        self.annotation.del_varm()
    }
    fn del_varp(&self) -> Result<()> {
        self.annotation.del_varp()
    }
    fn del_layers(&self) -> Result<()> {
        self.annotation.del_layers()
    }
}

/// Handle to one element of a collection that hasn’t been read yet.
pub trait ElemOp {
    /// Reads the element. Fails only when reading or converting fails.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the element fails or its data cannot be converted to `D`.
    fn read<D>(&self) -> Result<D>
    where
        D: TryFrom<Data>,
        <D as TryFrom<Data>>::Error: Into<anyhow::Error>;
}

impl<B: Backend> ElemOp for Elem<B> {
    fn read<D>(&self) -> Result<D>
    where
        D: TryFrom<Data>,
        <D as TryFrom<Data>>::Error: Into<anyhow::Error>,
    {
        self.inner()?.data()?.try_into().map_err(Into::into)
    }
}

/// Trait for operations on element collections.
pub trait ElemCollectionOp {
    type Elem: ElemOp;

    /// Names and element handles, without reading data. Returns a snapshot,
    /// so the collection can be modified while iterating over it.
    ///
    /// # Errors
    ///
    /// Returns an error if the collection cannot be opened.
    fn elems(&self) -> Result<impl Iterator<Item = (String, Self::Elem)>>;

    /// Adds an item to the collection.
    ///
    /// # Errors
    ///
    /// Returns an error if the collection cannot be opened or the backend fails to write the item.
    fn add<D: Into<Data>>(&self, key: &str, data: D) -> Result<()>;

    /// Removes an item from the collection by key.
    ///
    /// # Errors
    ///
    /// Returns an error if the collection cannot be opened or the backend fails to remove the item.
    fn remove(&self, key: &str) -> Result<()>;

    /// Returns the keys of the collection.
    ///
    /// # Errors
    ///
    /// Returns an error if the collection cannot be opened.
    fn keys(&self) -> Result<Vec<String>> {
        Ok(self.elems()?.map(|(k, _)| k).collect())
    }

    /// Gets an element handle by key, without reading the data.
    /// Override if the collection can look keys up directly.
    ///
    /// # Errors
    ///
    /// Returns an error if the collection cannot be opened.
    fn get(&self, key: &str) -> Result<Option<Self::Elem>> {
        Ok(self.elems()?.find_map(|(k, e)| (k == key).then_some(e)))
    }

    /// Gets an item from the collection by key.
    /// Returns `Ok(None)` if the key is not found, and `Err` if reading fails
    /// or the data can't be converted to `D`.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the element fails or its data cannot be converted to `D`.
    fn get_item<D>(&self, key: &str) -> Result<Option<D>>
    where
        D: TryFrom<Data>,
        <D as TryFrom<Data>>::Error: Into<anyhow::Error>,
    {
        self.get(key)?
            .map(|e| e.read())
            .transpose()
            .with_context(|| format!("key: {key}"))
    }

    /// Iterates over the items, reading each one.
    ///
    /// # Errors
    ///
    /// Returns an error if the collection cannot be opened; each yielded item is an `Err` if reading it or converting it to `D` fails.
    fn iter_item<D>(&self) -> Result<impl Iterator<Item = Result<(String, D)>>>
    where
        D: TryFrom<Data>,
        <D as TryFrom<Data>>::Error: Into<anyhow::Error>,
    {
        Ok(self.elems()?.map(|(k, e)| Ok((k, e.read()?))))
    }

    /// Iterates over the items, removing each one after reading it.
    ///
    /// # Errors
    ///
    /// Returns an error if the collection cannot be opened; each yielded item is an `Err` if reading, converting or removing it fails.
    fn drain<D>(&self) -> Result<impl Iterator<Item = Result<(String, D)>>>
    where
        D: TryFrom<Data>,
        <D as TryFrom<Data>>::Error: Into<anyhow::Error>,
    {
        // fine because `elems` is a snapshot
        Ok(self.iter_item()?.map(|item| {
            let (key, data) = item?;
            self.remove(&key)?;
            Ok((key, data))
        }))
    }
}

impl<B: Backend> ElemCollectionOp for &ElemCollection<B> {
    type Elem = Elem<B>;

    fn elems(&self) -> Result<impl Iterator<Item = (String, Self::Elem)>> {
        let elems: Vec<_> = self.lock().as_ref().map_or_else(Vec::new, |x| {
            x.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
        });
        Ok(elems.into_iter())
    }

    fn add<D: Into<Data>>(&self, key: &str, data: D) -> Result<()> {
        self.inner()?.add_data(key, data.into())
    }

    fn remove(&self, key: &str) -> Result<()> {
        self.inner()?.remove_data(key)
    }

    fn get(&self, key: &str) -> Result<Option<Self::Elem>> {
        Ok(self.lock().as_ref().and_then(|x| x.get(key).cloned()))
    }
}

/// Trait for accessing arrays with multiple axes.
pub trait AxisArraysOp {
    type ArrayElem: ArrayElemOp;

    /// Names and element handles, without reading data. Returns a snapshot,
    /// so the collection can be modified while iterating over it.
    ///
    /// # Errors
    ///
    /// Returns an error if the collection cannot be opened.
    fn elems(&self) -> Result<impl Iterator<Item = (String, Self::ArrayElem)>>;

    /// Adds array data by key.
    ///
    /// # Errors
    ///
    /// Returns an error if the collection cannot be opened or the backend fails to write the data.
    fn add<D: Into<ArrayData>>(&self, key: &str, data: D) -> Result<()>;

    /// Adds array data from an iterator by key.
    ///
    /// # Errors
    ///
    /// Returns an error if the collection cannot be opened or the backend fails to write the data.
    fn add_iter<I, D>(&self, key: &str, data: I) -> Result<()>
    where
        I: Iterator<Item = D>,
        D: ArrayChunk + Into<ArrayData>;

    /// Removes data by key.
    ///
    /// # Errors
    ///
    /// Returns an error if the collection cannot be opened or the backend fails to remove the data.
    fn remove(&self, key: &str) -> Result<()>;

    /// Returns the keys of the axis arrays.
    ///
    /// # Errors
    ///
    /// Returns an error if the collection cannot be opened.
    fn keys(&self) -> Result<Vec<String>> {
        Ok(self.elems()?.map(|(k, _)| k).collect())
    }

    /// Gets an `ArrayElem` object by key, without reading the data.
    /// Override if the collection can look keys up directly.
    ///
    /// # Errors
    ///
    /// Returns an error if the collection cannot be opened.
    fn get(&self, key: &str) -> Result<Option<Self::ArrayElem>> {
        Ok(self.elems()?.find_map(|(k, e)| (k == key).then_some(e)))
    }

    /// Gets the array data by key. `None` for a missing key or an empty element.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the element fails or its data cannot be converted to `D`.
    fn get_item<D>(&self, key: &str) -> Result<Option<D>>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        Ok(self
            .get(key)?
            .map(|e| e.read())
            .transpose()
            .with_context(|| format!("key: {key}"))?
            .flatten())
    }

    /// Gets a slice of the array data by key. `None` for a missing key or an empty element.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the slice fails or its data cannot be converted to `D`.
    fn get_item_slice<D, S>(&self, key: &str, slice: S) -> Result<Option<D>>
    where
        D: TryFrom<ArrayData>,
        S: AsRef<[SelectInfoElem]>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        Ok(self
            .get(key)?
            .map(|e| e.slice(slice))
            .transpose()
            .with_context(|| format!("key: {key}"))?
            .flatten())
    }

    /// Iterates over the array data. Empty elements are skipped.
    ///
    /// # Errors
    ///
    /// Returns an error if the collection cannot be opened; each yielded item is an `Err` if reading it or converting it to `D` fails.
    fn iter_item<D>(&self) -> Result<impl Iterator<Item = Result<(String, D)>>>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        Ok(self
            .elems()?
            .filter_map(|(k, e)| e.read().transpose().map(|d| d.map(|d| (k, d)))))
    }

    /// Iterates over slices of the array data. Empty elements are skipped.
    ///
    /// # Errors
    ///
    /// Returns an error if the collection cannot be opened; each yielded item is an `Err` if reading the slice or converting it to `D` fails.
    fn iter_item_slice<'a, D, S>(
        &'a self,
        slice: S,
    ) -> Result<impl Iterator<Item = Result<(String, D)>> + 'a>
    where
        D: TryFrom<ArrayData> + 'a,
        S: AsRef<[SelectInfoElem]> + 'a,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        Ok(self.elems()?.filter_map(move |(k, e)| {
            e.slice(slice.as_ref())
                .transpose()
                .map(|d| d.map(|d| (k, d)))
        }))
    }

    /// Iterates over the array data, removing each element after reading it. Empty elements are skipped.
    ///
    /// # Errors
    ///
    /// Returns an error if the collection cannot be opened; each yielded item is an `Err` if reading, converting or removing it fails.
    fn drain<D>(&self) -> Result<impl Iterator<Item = Result<(String, D)>>>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        // fine because `elems` is a snapshot
        Ok(self.iter_item()?.map(|item| {
            let (key, data) = item?;
            self.remove(&key)?;
            Ok((key, data))
        }))
    }

    /// Iterates over slices of the array data, removing each element after reading it. Empty elements are skipped.
    ///
    /// # Errors
    ///
    /// Returns an error if the collection cannot be opened; each yielded item is an `Err` if reading the slice, converting it or removing the element fails.
    fn drain_slice<'a, D, S>(
        &'a self,
        slice: S,
    ) -> Result<impl Iterator<Item = Result<(String, D)>> + 'a>
    where
        D: TryFrom<ArrayData> + 'a,
        S: AsRef<[SelectInfoElem]> + 'a,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        // fine because `elems` is a snapshot
        Ok(self.iter_item_slice(slice)?.map(|item| {
            let (key, data) = item?;
            self.remove(&key)?;
            Ok((key, data))
        }))
    }

    /// Returns an iterator over chunks of the data. `None` for a missing key or an empty element.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the element fails or its data cannot be converted to `D`.
    fn get_item_iter<D>(
        &self,
        key: &str,
        chunk_size: usize,
    ) -> Result<Option<<Self::ArrayElem as ArrayElemOp>::ArrayIter<D>>>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        Ok(self
            .get(key)?
            .map(|e| e.chunks(chunk_size))
            .transpose()
            .with_context(|| format!("key: {key}"))?
            .flatten())
    }
}

impl<B: Backend> AxisArraysOp for &AxisArrays<B> {
    type ArrayElem = ArrayElem<B>;

    fn elems(&self) -> Result<impl Iterator<Item = (String, Self::ArrayElem)>> {
        let elems: Vec<_> = self.lock().as_ref().map_or_else(Vec::new, |x| {
            x.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
        });
        Ok(elems.into_iter())
    }

    fn get(&self, key: &str) -> Result<Option<Self::ArrayElem>> {
        Ok(self.lock().as_ref().and_then(|x| x.get(key).cloned()))
    }

    fn add<D: Into<ArrayData>>(&self, key: &str, data: D) -> Result<()> {
        self.inner()?.add_data(key, data)
    }

    fn add_iter<I, D>(&self, key: &str, data: I) -> Result<()>
    where
        I: Iterator<Item = D>,
        D: ArrayChunk,
    {
        self.inner()?.add_data_from_iter(key, data)
    }

    fn remove(&self, key: &str) -> Result<()> {
        self.inner()?.remove_data(key)
    }
}

impl<B: Backend> AxisArraysOp for &StackedAxisArrays<B> {
    type ArrayElem = StackedArrayElem<B>;

    fn elems(&self) -> Result<impl Iterator<Item = (String, Self::ArrayElem)>> {
        let elems: Vec<_> = self
            .data
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        Ok(elems.into_iter())
    }

    fn get(&self, key: &str) -> Result<Option<Self::ArrayElem>> {
        Ok(self.data.get(key).cloned())
    }

    fn add<D: Into<ArrayData>>(&self, _key: &str, _data: D) -> Result<()> {
        bail!("adding data to stacked AxisArrays is not supported yet")
    }

    fn add_iter<I, D>(&self, _key: &str, _data: I) -> Result<()>
    where
        I: Iterator<Item = D>,
        D: ArrayChunk,
    {
        bail!("adding data to stacked AxisArrays is not supported yet")
    }

    fn remove(&self, _key: &str) -> Result<()> {
        bail!("removing data from stacked AxisArrays is not supported yet")
    }
}

/// Trait for operations on array elements.
pub trait ArrayElemOp {
    type ArrayIter<D>: ExactSizeIterator<Item = Result<(D, usize, usize)>>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>;

    /// Returns whether the element contains no data.
    fn is_none(&self) -> bool;

    /// Returns whether the data is currently cached in memory.
    fn is_cached(&self) -> bool;

    /// Enables caching of the array data.
    fn enable_cache(&self);

    /// Disables caching of the array data.
    fn disable_cache(&self);

    /// Return the data type of the array.
    fn dtype(&self) -> Option<DataType>;

    /// Returns the shape of the array.
    fn shape(&self) -> Option<Shape>;

    /// Reads the array data. `None` for an empty element.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the data or it cannot be converted to `D`.
    fn read<D>(&self) -> Result<Option<D>>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>;

    /// Takes the array data, moving it out of the cache if present.
    /// Defaults to [`read`](Self::read) for elements without a cache.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the data or it cannot be converted to `D`.
    fn take<D>(&self) -> Result<Option<D>>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        self.read()
    }

    /// Gets a slice of the array data.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the slice, `slice` is invalid for the array, or the data cannot be converted to `D`.
    fn slice<D, S>(&self, slice: S) -> Result<Option<D>>
    where
        D: TryFrom<ArrayData>,
        S: AsRef<[SelectInfoElem]>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>;

    /// Gets a slice of the data along an axis.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the slice, `slice` is invalid for the array, or the data cannot be converted to `D`.
    fn slice_axis<D, S>(&self, axis: usize, slice: S) -> Result<Option<D>>
    where
        D: TryFrom<ArrayData>,
        S: AsRef<SelectInfoElem>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        self.shape()
            .and_then(|shape| {
                let full = SelectInfoElem::full();
                let slice: SmallVec<[SelectInfoElem; 3]> = slice
                    .as_ref()
                    .set_axis(axis, shape.ndim(), &full)
                    .into_iter()
                    .cloned()
                    .collect();
                self.slice(slice.as_slice()).transpose()
            })
            .transpose()
    }

    /// Returns an iterator over chunks of the data. `None` for an empty element.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the data or it cannot be converted to `D`.
    fn chunks<D>(&self, chunk_size: usize) -> Result<Option<Self::ArrayIter<D>>>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>;

    /// Like [`read`](Self::read), but converts the values and the sparse index type,
    /// e.g. to read an `i32`-indexed integer matrix as `CsMatI<f64, u64, u64>`.
    ///
    /// Stored elements are converted while reading, one storage block (Zarr shard, HDF5 chunk) at a time,
    /// so the unconverted data is never all in memory.
    /// The default implementation reads the data first and converts it afterwards.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the data or it cannot be converted to `D`.
    fn read_as<D>(&self) -> Result<Option<D>>
    where
        D: ReadableArray + Into<ArrayData> + TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
        ArrayData: ArrayConvert<D>,
    {
        self.read::<ArrayData>()?
            .map(ArrayConvert::try_convert)
            .transpose()
    }

    /// Like [`slice_axis`](Self::slice_axis), but converts like [`read_as`](Self::read_as).
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the slice, `slice` is invalid for the array, or the data cannot be converted to `D`.
    fn slice_axis_as<D, S>(&self, axis: usize, slice: S) -> Result<Option<D>>
    where
        D: ReadableArray + Into<ArrayData> + TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
        ArrayData: ArrayConvert<D>,
        S: AsRef<SelectInfoElem>,
    {
        self.slice_axis::<ArrayData, _>(axis, slice)?
            .map(ArrayConvert::try_convert)
            .transpose()
    }

    /// Like [`chunks`](Self::chunks), but converts like [`read_as`](Self::read_as).
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the data. Conversion errors are returned per chunk.
    fn chunks_as<D>(
        &self,
        chunk_size: usize,
    ) -> Result<Option<impl ExactSizeIterator<Item = Result<(D, usize, usize)>> + use<Self, D>>>
    where
        D: ReadableArray + Into<ArrayData> + TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
        ArrayData: ArrayConvert<D>,
    {
        Ok(self.chunks::<ArrayData>(chunk_size)?.map(|chunks| {
            chunks.map(|chunk| {
                let (data, start, end) = chunk?;
                Ok((data.try_convert()?, start, end))
            })
        }))
    }
}

impl<B: Backend> ArrayElemOp for ArrayElem<B> {
    type ArrayIter<D>
        = ChunkedArrayElem<B, D>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>;

    fn is_none(&self) -> bool {
        self.lock().is_none()
    }

    fn is_cached(&self) -> bool {
        self.lock()
            .as_ref()
            .is_some_and(super::container::base::InnerArrayElem::is_cached)
    }

    fn enable_cache(&self) {
        if let Some(elem) = self.lock().as_mut() {
            elem.enable_cache();
        }
    }

    fn disable_cache(&self) {
        if let Some(elem) = self.lock().as_mut() {
            elem.disable_cache();
        }
    }

    fn dtype(&self) -> Option<DataType> {
        self.lock()
            .as_ref()
            .map(super::container::base::InnerArrayElem::dtype)
    }

    fn shape(&self) -> Option<Shape> {
        self.lock().as_ref().map(|x| x.shape().clone())
    }

    fn read<D>(&self) -> Result<Option<D>>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        self.lock()
            .as_mut()
            .map(|elem| elem.data()?.try_into().map_err(Into::into))
            .transpose()
    }

    fn take<D>(&self) -> Result<Option<D>>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        self.lock()
            .as_mut()
            .map(|elem| elem.take()?.try_into().map_err(Into::into))
            .transpose()
    }

    fn slice<D, S>(&self, slice: S) -> Result<Option<D>>
    where
        D: TryFrom<ArrayData>,
        S: AsRef<[SelectInfoElem]>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        self.lock()
            .as_mut()
            .map(|elem| elem.select(slice.as_ref())?.try_into().map_err(Into::into))
            .transpose()
    }

    fn chunks<D>(&self, chunk_size: usize) -> Result<Option<Self::ArrayIter<D>>>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        if self.is_none() {
            return Ok(None);
        }
        self.chunked(chunk_size).map(Some)
    }

    fn read_as<D>(&self) -> Result<Option<D>>
    where
        D: ReadableArray + Into<ArrayData> + TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
        ArrayData: ArrayConvert<D>,
    {
        self.lock()
            .as_mut()
            .map(|elem| elem.select_as(&[] as &[SelectInfoElem]))
            .transpose()
    }

    fn slice_axis_as<D, S>(&self, axis: usize, slice: S) -> Result<Option<D>>
    where
        D: ReadableArray + Into<ArrayData> + TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
        ArrayData: ArrayConvert<D>,
        S: AsRef<SelectInfoElem>,
    {
        self.lock()
            .as_mut()
            .map(|elem| elem.select_axis_as(axis, slice))
            .transpose()
    }

    fn chunks_as<D>(
        &self,
        chunk_size: usize,
    ) -> Result<Option<impl ExactSizeIterator<Item = Result<(D, usize, usize)>> + use<B, D>>>
    where
        D: ReadableArray + Into<ArrayData> + TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
        ArrayData: ArrayConvert<D>,
    {
        if self.is_none() {
            return Ok(None);
        }
        self.chunked_as(chunk_size).map(Some)
    }
}

impl<B: Backend> ArrayElemOp for StackedArrayElem<B> {
    type ArrayIter<D>
        = StackedChunkedArrayElem<B, D>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>;

    fn is_none(&self) -> bool {
        false
    }

    fn is_cached(&self) -> bool {
        false
    }

    fn enable_cache(&self) {}
    fn disable_cache(&self) {}

    fn dtype(&self) -> Option<DataType> {
        Some(self.deref().dtype())
    }

    fn shape(&self) -> Option<Shape> {
        Some(self.deref().shape().clone())
    }

    fn read<D>(&self) -> Result<Option<D>>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        self.data().map(Some)
    }

    fn slice<D, S>(&self, slice: S) -> Result<Option<D>>
    where
        D: TryFrom<ArrayData>,
        S: AsRef<[SelectInfoElem]>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        self.select(slice.as_ref()).map(Some)
    }

    fn chunks<D>(&self, chunk_size: usize) -> Result<Option<Self::ArrayIter<D>>>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        self.chunked(chunk_size).map(Some)
    }

    fn read_as<D>(&self) -> Result<Option<D>>
    where
        D: ReadableArray + Into<ArrayData> + TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
        ArrayData: ArrayConvert<D>,
    {
        self.select_as(&[] as &[SelectInfoElem]).map(Some)
    }

    fn slice_axis_as<D, S>(&self, axis: usize, slice: S) -> Result<Option<D>>
    where
        D: ReadableArray + Into<ArrayData> + TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
        ArrayData: ArrayConvert<D>,
        S: AsRef<SelectInfoElem>,
    {
        self.select_axis_as(axis, slice).map(Some)
    }

    fn chunks_as<D>(
        &self,
        chunk_size: usize,
    ) -> Result<Option<impl ExactSizeIterator<Item = Result<(D, usize, usize)>> + use<B, D>>>
    where
        D: ReadableArray + Into<ArrayData> + TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
        ArrayData: ArrayConvert<D>,
    {
        self.chunked_as(chunk_size).map(Some)
    }
}

/// An optional element, e.g. the `X` of an [`AnnDataSet`] whose files have none.
impl<T: ArrayElemOp> ArrayElemOp for Option<T> {
    type ArrayIter<D>
        = T::ArrayIter<D>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>;

    fn is_none(&self) -> bool {
        self.as_ref().is_none_or(T::is_none)
    }

    fn is_cached(&self) -> bool {
        self.as_ref().is_some_and(T::is_cached)
    }

    fn enable_cache(&self) {
        if let Some(x) = self {
            x.enable_cache();
        }
    }

    fn disable_cache(&self) {
        if let Some(x) = self {
            x.disable_cache();
        }
    }

    fn dtype(&self) -> Option<DataType> {
        self.as_ref()?.dtype()
    }

    fn shape(&self) -> Option<Shape> {
        self.as_ref()?.shape()
    }

    fn read<D>(&self) -> Result<Option<D>>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        self.as_ref().map_or(Ok(None), ArrayElemOp::read)
    }

    fn take<D>(&self) -> Result<Option<D>>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        self.as_ref().map_or(Ok(None), ArrayElemOp::take)
    }

    fn slice<D, S>(&self, slice: S) -> Result<Option<D>>
    where
        D: TryFrom<ArrayData>,
        S: AsRef<[SelectInfoElem]>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        self.as_ref().map_or(Ok(None), |x| x.slice(slice))
    }

    fn chunks<D>(&self, chunk_size: usize) -> Result<Option<Self::ArrayIter<D>>>
    where
        D: TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
    {
        self.as_ref().map_or(Ok(None), |x| x.chunks(chunk_size))
    }

    fn read_as<D>(&self) -> Result<Option<D>>
    where
        D: ReadableArray + Into<ArrayData> + TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
        ArrayData: ArrayConvert<D>,
    {
        self.as_ref().map_or(Ok(None), ArrayElemOp::read_as)
    }

    fn slice_axis_as<D, S>(&self, axis: usize, slice: S) -> Result<Option<D>>
    where
        D: ReadableArray + Into<ArrayData> + TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
        ArrayData: ArrayConvert<D>,
        S: AsRef<SelectInfoElem>,
    {
        self.as_ref()
            .map_or(Ok(None), |x| x.slice_axis_as(axis, slice))
    }

    fn chunks_as<D>(
        &self,
        chunk_size: usize,
    ) -> Result<Option<impl ExactSizeIterator<Item = Result<(D, usize, usize)>> + use<T, D>>>
    where
        D: ReadableArray + Into<ArrayData> + TryFrom<ArrayData>,
        <D as TryFrom<ArrayData>>::Error: Into<anyhow::Error>,
        ArrayData: ArrayConvert<D>,
    {
        self.as_ref().map_or(Ok(None), |x| x.chunks_as(chunk_size))
    }
}
