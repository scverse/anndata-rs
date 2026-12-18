mod dynamic;

pub use dynamic::{ArrayConvert, DynArray, DynCowArray, DynScalar};
use num::NumCast;

use crate::{
    backend::*,
    data::{
        data_traits::*,
        slice::{SelectInfoElem, SelectInfoElemBounds, Shape},
    },
};

use crate::backend::get_default_write_config;
use anyhow::{Context, Result, anyhow};
use ndarray::{Array, Array1, ArrayD, ArrayView, Axis, Dimension, RemoveAxis, SliceInfoElem};
use polars::series::Series;
use std::collections::HashMap;
use std::ops::Index;

impl<'a, T: BackendData, D> Element for ArrayView<'a, T, D> {
    fn metadata(&self) -> MetaData {
        let encoding_type = match T::DTYPE {
            ScalarType::String => "string-array",
            _ => "array",
        };
        MetaData::new(encoding_type, "0.2.0", None)
    }

    fn data_type(&self) -> DataType {
        DataType::Array(T::DTYPE)
    }
}

impl<'a, T: BackendData, D: Dimension> Writable for ArrayView<'a, T, D> {
    fn write<B: Backend, G: GroupOp<B>>(
        &self,
        location: &G,
        name: &str,
    ) -> Result<DataContainer<B>> {
        let dataset = location.new_array_dataset(name, self.into(), get_default_write_config())?;
        let mut container = DataContainer::<B>::Dataset(dataset);
        self.metadata().save(&mut container)?;
        Ok(container)
    }
}

impl<'a, T, D: Dimension> HasShape for ArrayView<'a, T, D> {
    fn shape(&self) -> Shape {
        self.shape().to_vec().into()
    }
}

impl<T: BackendData, D> Element for Array<T, D> {
    fn metadata(&self) -> MetaData {
        let encoding_type = match T::DTYPE {
            ScalarType::String => "string-array",
            _ => "array",
        };
        MetaData::new(encoding_type, "0.2.0", None)
    }

    fn data_type(&self) -> DataType {
        DataType::Array(T::DTYPE)
    }
}

impl<T: BackendData, D: Dimension> Writable for Array<T, D> {
    fn write<B: Backend, G: GroupOp<B>>(
        &self,
        location: &G,
        name: &str,
    ) -> Result<DataContainer<B>> {
        self.view().write(location, name)
    }
}

impl<T, D: Dimension> HasShape for Array<T, D> {
    fn shape(&self) -> Shape {
        self.shape().to_vec().into()
    }
}

impl<T: BackendData, D: Dimension> Indexable for Array<T, D> {
    fn get(&self, index: &[usize]) -> Option<DynScalar> {
        self.view().into_dyn().get(index).map(|x| x.as_dyn())
    }
}

impl<T: Clone, D: Dimension> Selectable for Array<T, D> {
    fn select<S>(&self, info: &[S]) -> Self
    where
        S: AsRef<SelectInfoElem>,
    {
        let arr = self.view().into_dyn();
        let slices = info
            .as_ref()
            .iter()
            .map(|x| match x.as_ref() {
                SelectInfoElem::Slice(slice) => Some(SliceInfoElem::from(*slice)),
                _ => None,
            })
            .collect::<Option<Vec<_>>>();
        if let Some(slices) = slices {
            arr.slice(slices.as_slice()).into_owned()
        } else {
            let shape = self.shape();
            let select: Vec<_> = info
                .as_ref()
                .iter()
                .zip(shape)
                .map(|(x, n)| SelectInfoElemBounds::new(x.as_ref(), *n))
                .collect();
            let new_shape = select.iter().map(|x| x.len()).collect::<Vec<_>>();
            ArrayD::from_shape_fn(new_shape, |idx| {
                let new_idx: Vec<_> = (0..idx.ndim()).map(|i| select[i].index(idx[i])).collect();
                arr.index(new_idx.as_slice()).clone()
            })
        }
        .into_dimensionality::<D>()
        .expect("selection keeps the number of dimensions")
    }
}

impl<T: Clone, D: RemoveAxis> Stackable for Array<T, D> {
    fn vstack<I: Iterator<Item = Self>>(iter: I) -> Result<Self> {
        let mut iter = iter;
        let mut this = iter.next().context("Cannot vstack empty iterator")?;
        for other in iter {
            this.append(Axis(0), other.view())?;
        }
        Ok(this)
    }
}

impl<T: BackendData, D: Dimension> Readable for Array<T, D> {
    fn read<B: Backend>(container: &DataContainer<B>) -> Result<Self> {
        container.as_dataset()?.read_array::<T, D>()
    }
}

impl<T: BackendData, D: Dimension> ReadableArray for Array<T, D> {
    fn get_shape<B: Backend>(container: &DataContainer<B>) -> Result<Shape> {
        Ok(container.as_dataset()?.shape())
    }

    fn read_select<B, S>(container: &DataContainer<B>, info: &[S]) -> Result<Self>
    where
        B: Backend,
        S: AsRef<SelectInfoElem>,
    {
        container.as_dataset()?.read_array_slice(info)
    }
}

impl<T: BackendData, D: Dimension> WritableArray for Array<T, D> {}
impl<T: BackendData, D: Dimension> WritableArray for &Array<T, D> {}
impl<'a, T: BackendData, D: Dimension> WritableArray for ArrayView<'a, T, D> {}

/// CategoricalArrays store discrete values.
/// These arrays encode the values as small width integers (codes), which map to
/// the original label set (categories). Each entry in the codes array is the
/// zero-based index of the encoded value in the categories array.
#[derive(Debug, Clone, PartialEq)]
pub struct CategoricalArray {
    pub codes: ArrayD<Option<u32>>,
    pub categories: Array1<String>,
}

impl TryInto<Series> for CategoricalArray {
    type Error = anyhow::Error;

    fn try_into(self) -> Result<Series, Self::Error> {
        if self.codes.shape().len() != 1 {
            return Err(anyhow!("Can only convert 1D CategoricalArray to Series"));
        }
        let series = self
            .codes
            .into_iter()
            .map(|x| {
                x.and_then(|idx| ndarray::ArrayRef::get(&self.categories, idx as usize).cloned())
            })
            .collect();
        Ok(series)
    }
}

impl<'a> FromIterator<Option<&'a str>> for CategoricalArray {
    fn from_iter<T>(iter: T) -> Self
    where
        T: IntoIterator<Item = Option<&'a str>>,
    {
        let mut str_to_id = HashMap::new();
        let mut counter = 0;
        let codes: Array1<Option<u32>> = iter
            .into_iter()
            .map(|x| {
                let str = x?.to_string();
                let idx = match str_to_id.get(&str) {
                    Some(v) => *v,
                    None => {
                        let v = counter;
                        str_to_id.insert(str, v);
                        counter += 1;
                        v
                    }
                };
                Some(idx)
            })
            .collect();
        let mut categories = str_to_id.drain().collect::<Vec<_>>();
        categories.sort_by_key(|x| x.1);
        CategoricalArray {
            codes: codes.into_dyn(),
            categories: categories.into_iter().map(|x| x.0).collect(),
        }
    }
}

impl Element for CategoricalArray {
    fn metadata(&self) -> MetaData {
        let mut metadata = HashMap::new();
        metadata.insert("ordered".to_string(), false.into());
        MetaData::new("categorical", "0.2.0", Some(metadata))
    }

    fn data_type(&self) -> DataType {
        DataType::Categorical
    }
}

impl Writable for CategoricalArray {
    fn write<B: Backend, G: GroupOp<B>>(
        &self,
        location: &G,
        name: &str,
    ) -> Result<DataContainer<B>> {
        let mut group = location.new_group(name)?;
        self.metadata().save(&mut group)?;

        self.codes
            .map(|x| x.map_or(-1, |x| x as i32))
            .write(&group, "codes")?;
        self.categories.view().write(&group, "categories")?;

        Ok(DataContainer::Group(group))
    }
}

impl HasShape for CategoricalArray {
    fn shape(&self) -> Shape {
        self.codes.shape().to_vec().into()
    }
}

impl Indexable for CategoricalArray {
    fn get(&self, index: &[usize]) -> Option<DynScalar> {
        let code = *self.codes.get(index)?;
        Some(self.categories[code? as usize].clone().into())
    }
}

impl Selectable for CategoricalArray {
    fn select<S>(&self, info: &[S]) -> Self
    where
        S: AsRef<SelectInfoElem>,
    {
        CategoricalArray {
            codes: Selectable::select(&self.codes, info),
            categories: self.categories.clone(),
        }
    }
}

impl WritableArray for CategoricalArray {}

impl Readable for CategoricalArray {
    fn read<B: Backend>(container: &DataContainer<B>) -> Result<Self> {
        let group = container.as_group()?;
        let codes: ArrayD<i32> = group.open_dataset("codes")?.read_array_cast()?;
        let codes = codes.mapv(|x| if x < 0 { None } else { Some(x as u32) });
        let categories = group.open_dataset("categories")?.read_array()?;
        Ok(CategoricalArray { codes, categories })
    }
}

impl ReadableArray for CategoricalArray {
    fn get_shape<B: Backend>(container: &DataContainer<B>) -> Result<Shape> {
        let group = container.as_group()?;
        let codes = group.open_dataset("codes")?.shape();
        Ok(codes)
    }

    fn read_select<B, S>(container: &DataContainer<B>, info: &[S]) -> Result<Self>
    where
        B: Backend,
        S: AsRef<SelectInfoElem>,
    {
        let group = container.as_group()?;
        let codes: ArrayD<i32> = group.open_dataset("codes")?.read_array_slice(info)?;
        let codes = codes.mapv(|x| if x < 0 { None } else { Some(x as u32) });
        let categories = group.open_dataset("categories")?.read_array()?;
        Ok(CategoricalArray { codes, categories })
    }
}

impl<T: BackendData + num::ToPrimitive + Clone, D: Dimension + RemoveAxis> ArrayArithmetic
    for Array<T, D>
{
    fn sum(&self) -> f64 {
        self.iter()
            .map(|x| {
                <f64 as NumCast>::from(x.clone()).expect("primitive numbers always convert to f64")
            })
            .sum()
    }

    fn sum_axis(&self, axis: usize) -> Result<ArrayD<f64>> {
        if axis >= self.ndim() {
            anyhow::bail!(
                "axis {} out of bounds for array of dimension {}",
                axis,
                self.ndim()
            );
        }
        let arr = self.map(|x| {
            <f64 as NumCast>::from(x.clone()).expect("primitive numbers always convert to f64")
        });
        Ok(Array::sum_axis(&arr, axis)?.into_dyn())
    }

    fn min(&self) -> f64 {
        self.iter()
            .map(|x| {
                <f64 as NumCast>::from(x.clone()).expect("primitive numbers always convert to f64")
            })
            .fold(f64::INFINITY, f64::min)
    }

    fn max(&self) -> f64 {
        self.iter()
            .map(|x| {
                <f64 as NumCast>::from(x.clone()).expect("primitive numbers always convert to f64")
            })
            .fold(f64::NEG_INFINITY, f64::max)
    }
}
