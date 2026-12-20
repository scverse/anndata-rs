use std::collections::HashMap;

use crate::backend::{AttributeOp, Backend, DataContainer, DataType, GroupOp};
use crate::data::{
    array::DynScalar,
    array::slice::{SelectInfoBounds, SelectInfoElem, Shape},
};

use anyhow::{Context, Result, bail, ensure};
use ndarray::ArrayD;
use serde_json::Value;

pub(crate) const MAPPING_ENCODING: MetaData = MetaData {
    encoding_type: "dict",
    version: "0.1.0",
    metadata: None,
};

pub struct MetaData {
    encoding_type: &'static str,
    version: &'static str,
    metadata: Option<HashMap<String, Value>>,
}

impl MetaData {
    pub(crate) fn new(
        encoding_type: &'static str,
        version: &'static str,
        metadata: Option<HashMap<String, Value>>,
    ) -> Self {
        Self {
            encoding_type,
            version,
            metadata,
        }
    }

    pub(crate) fn save<B: Backend, A: AttributeOp<B>>(self, loc: &mut A) -> Result<()> {
        loc.new_attr("encoding-type", self.encoding_type)?;
        loc.new_attr("encoding-version", self.version)?;
        if let Some(metadata) = self.metadata {
            for (key, value) in metadata {
                loc.new_attr(&key, value)?;
            }
        }
        Ok(())
    }
}

pub trait Element {
    fn data_type(&self) -> DataType;

    fn metadata(&self) -> MetaData;
}

/// Peek at the first item's scalar type, to dispatch on it.
pub(crate) fn peek_scalar_type<T: Element>(
    iter: &mut std::iter::Peekable<impl Iterator<Item = T>>,
) -> Result<crate::backend::ScalarType> {
    iter.peek()
        .context("input iterator is empty")?
        .data_type()
        .scalar_type()
        .context("expected array data with a scalar type")
}

impl<T> Element for &T
where
    T: Element,
{
    fn data_type(&self) -> DataType {
        (*self).data_type()
    }

    fn metadata(&self) -> MetaData {
        (*self).metadata()
    }
}

/// Read data from a backend
pub trait Readable: Element {
    /// Read the data from `container`.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the data, or the stored data is not valid for this type.
    fn read<B: Backend>(container: &DataContainer<B>) -> Result<Self>
    where
        Self: Sized;
}

/// Write data to a backend
pub trait Writable: Element {
    /// Write the data as `name` in `location`.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to write the data.
    fn write<B: Backend, G: GroupOp<B>>(
        &self,
        location: &G,
        name: &str,
    ) -> Result<DataContainer<B>>;

    /// Overwrite the data in the container. The default implementation deletes the
    /// container and creates a new one. The data is then written to the new container.
    /// Specialized implementations may choose to overwrite the data in place.
    ///
    /// # Errors
    ///
    /// Returns an error if the container is the root group, its path is not valid UTF-8, or the backend fails to delete or write.
    fn overwrite<B: Backend>(&self, container: DataContainer<B>) -> Result<DataContainer<B>> {
        let file = container.store()?;
        let path = container.path();
        let (Some(parent), Some(name)) = (path.parent(), path.file_name()) else {
            bail!("cannot overwrite the root group");
        };
        let group = file.open_group(parent.to_str().context("non-UTF-8 path")?)?;
        let name = name.to_str().context("non-UTF-8 path")?;
        group.delete(name)?;
        self.write(&group, name)
    }
}

impl<T> Writable for &T
where
    T: Writable,
{
    fn write<B: Backend, G: GroupOp<B>>(
        &self,
        location: &G,
        name: &str,
    ) -> Result<DataContainer<B>> {
        (*self).write(location, name)
    }
}

//-----------------------------------------------------------------------------
// Traits for arrays
//-----------------------------------------------------------------------------

/// Anything that has a shape.
pub trait HasShape {
    fn shape(&self) -> Shape;
}

impl<T> HasShape for &T
where
    T: HasShape,
{
    fn shape(&self) -> Shape {
        (*self).shape()
    }
}

/// Anything that can be indexed.
pub trait Indexable: HasShape {
    fn get(&self, index: &[usize]) -> Option<DynScalar>;
}

pub trait Selectable: HasShape {
    /// Selects `info`, which [`SelectInfoBounds::new`] checked against `self.shape()`.
    #[must_use]
    fn select(&self, info: &SelectInfoBounds) -> Self;

    /// Checks `info` against `self.shape()`, then selects it.
    ///
    /// # Errors
    ///
    /// Returns an error if the selection is invalid for the shape (e.g. out of bounds).
    fn try_select<S>(&self, info: &[S]) -> Result<Self>
    where
        S: AsRef<SelectInfoElem>,
        Self: Sized,
    {
        Ok(self.select(&SelectInfoBounds::new(&info, &self.shape())?))
    }

    /// Select `slice` along `axis`, keeping the other axes whole.
    ///
    /// # Errors
    ///
    /// Returns an error if `axis` is out of bounds, or the selection is invalid.
    fn select_axis<S>(&self, axis: usize, slice: S) -> Result<Self>
    where
        S: AsRef<SelectInfoElem>,
        Self: Sized,
    {
        let shape = self.shape();
        ensure!(
            axis < shape.ndim(),
            "axis {axis} out of bounds for an array with {} axes",
            shape.ndim()
        );
        let full = SelectInfoElem::full();
        let selection = slice.as_ref().set_axis(axis, shape.ndim(), &full);
        self.try_select(selection.as_slice())
    }
}

pub trait Stackable: HasShape {
    /// Stack the items vertically.
    ///
    /// # Errors
    ///
    /// Returns an error if the items cannot be stacked (e.g. differing shapes).
    fn vstack<I: Iterator<Item = Self>>(iter: I) -> Result<Self>
    where
        Self: Sized;
}

pub trait ReadableArray: Readable {
    /// Get the shape of the stored array without reading its data.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the shape.
    fn get_shape<B: Backend>(container: &DataContainer<B>) -> Result<Shape>;

    /// Read the part of the stored array given by `info`.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the data, or the selection is invalid.
    fn read_select<B, S>(container: &DataContainer<B>, info: &[S]) -> Result<Self>
    where
        B: Backend,
        S: AsRef<SelectInfoElem>,
        Self: Sized;

    /// Read `slice` along `axis`, keeping the other axes whole.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the data, or the selection is invalid.
    fn read_axis<B, S>(container: &DataContainer<B>, axis: usize, slice: S) -> Result<Self>
    where
        B: Backend,
        S: AsRef<SelectInfoElem>,
        Self: Sized,
    {
        let ndim = Self::get_shape(container)?.ndim();
        let full = SelectInfoElem::full();
        let selection = slice.as_ref().set_axis(axis, ndim, &full);
        Self::read_select(container, selection.as_slice())
    }
}

pub trait WritableArray: Writable {}

/// Trait for common array arithmetic operations
/// Supports operations like sum, mean, min, and max
pub trait ArrayArithmetic: HasShape {
    /// Compute the sum of all elements in the array
    fn sum(&self) -> f64;

    /// Compute the mean of all elements in the array
    #[expect(clippy::cast_precision_loss, reason = "lossy only above 2^53 elements")]
    fn mean(&self) -> f64 {
        let total_elements: usize = self.shape().as_ref().iter().product();
        if total_elements == 0 {
            0.0
        } else {
            self.sum() / total_elements as f64
        }
    }

    /// Compute the sum along a specific axis
    /// Returns a vector of sums for each slice along that axis
    ///
    /// # Errors
    ///
    /// Returns an error if `axis` is out of bounds.
    fn sum_axis(&self, axis: usize) -> Result<ArrayD<f64>>;

    /// Compute the mean along a specific axis
    /// Returns a vector of means for each slice along that axis
    ///
    /// # Errors
    ///
    /// Returns an error if `axis` is out of bounds.
    #[expect(clippy::cast_precision_loss, reason = "lossy only above 2^53 elements")]
    fn mean_axis(&self, axis: usize) -> Result<ArrayD<f64>> {
        let mut sum_result = self.sum_axis(axis)?;
        let axis_size = self.shape()[axis];
        if axis_size == 0 {
            sum_result.fill(0.0);
        } else {
            sum_result.mapv_inplace(|x| x / axis_size as f64);
        }
        Ok(sum_result)
    }

    /// Compute the minimum value in the array
    fn min(&self) -> f64;

    /// Compute the maximum value in the array
    fn max(&self) -> f64;
}
