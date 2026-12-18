/// Calls `$inner_macro!(type, Variant $(, arg)*)` for the scalar type in `$scalar`.
/// The inner macro is a name in scope at the call site, or a `[path]`.
macro_rules! dyn_match_new {
    ($scalar:expr, $enum:ident, [$($inner_macro:tt)*] $(, $arg:tt)*) => {
        match $scalar {
            $enum::I8 => $($inner_macro)*!(i8, I8 $(, $arg)*),
            $enum::I16 => $($inner_macro)*!(i16, I16 $(, $arg)*),
            $enum::I32 => $($inner_macro)*!(i32, I32 $(, $arg)*),
            $enum::I64 => $($inner_macro)*!(i64, I64 $(, $arg)*),
            $enum::U8 => $($inner_macro)*!(u8, U8 $(, $arg)*),
            $enum::U16 => $($inner_macro)*!(u16, U16 $(, $arg)*),
            $enum::U32 => $($inner_macro)*!(u32, U32 $(, $arg)*),
            $enum::U64 => $($inner_macro)*!(u64, U64 $(, $arg)*),
            $enum::F32 => $($inner_macro)*!(f32, F32 $(, $arg)*),
            $enum::F64 => $($inner_macro)*!(f64, F64 $(, $arg)*),
            $enum::Bool => $($inner_macro)*!(bool, Bool $(, $arg)*),
            $enum::String => $($inner_macro)*!(String, String $(, $arg)*),
        }
    };
    ($scalar:expr, $enum:ident, $inner_macro:ident $(, $arg:tt)*) => {
        $crate::macros::dyn_match_new!($scalar, $enum, [$inner_macro] $(, $arg)*)
    };
}

/// Like `dyn_match_new!`, but the inner macro only gets the type.
macro_rules! dyn_match {
    ($scalar:expr, $enum:ident, $inner_macro:ident) => {
        $crate::macros::dyn_match_new!($scalar, $enum, [$crate::macros::type_only], $inner_macro)
    };
}

/// Inner macro for `dyn_match!`.
macro_rules! type_only {
    ($ty:ident, $variant:ident, $inner_macro:ident) => {
        $inner_macro!($ty)
    };
}

/// Calls `$inner_macro!(Variant, value $(, arg)*)` for each variant of `$enum`.
/// The inner macro is a name in scope at the call site, or a `[path]`.
macro_rules! dyn_map {
    ($scalar:expr, $enum:ident, [$($inner_macro:tt)*] $(, $arg:tt)*) => {
        match $scalar {
            $enum::I8(_val) => $($inner_macro)*!(I8, _val $(, $arg)*),
            $enum::I16(_val) => $($inner_macro)*!(I16, _val $(, $arg)*),
            $enum::I32(_val) => $($inner_macro)*!(I32, _val $(, $arg)*),
            $enum::I64(_val) => $($inner_macro)*!(I64, _val $(, $arg)*),
            $enum::U8(_val) => $($inner_macro)*!(U8, _val $(, $arg)*),
            $enum::U16(_val) => $($inner_macro)*!(U16, _val $(, $arg)*),
            $enum::U32(_val) => $($inner_macro)*!(U32, _val $(, $arg)*),
            $enum::U64(_val) => $($inner_macro)*!(U64, _val $(, $arg)*),
            $enum::F32(_val) => $($inner_macro)*!(F32, _val $(, $arg)*),
            $enum::F64(_val) => $($inner_macro)*!(F64, _val $(, $arg)*),
            $enum::Bool(_val) => $($inner_macro)*!(Bool, _val $(, $arg)*),
            $enum::String(_val) => $($inner_macro)*!(String, _val $(, $arg)*),
        }
    };
    ($scalar:expr, $enum:ident, $inner_macro:ident $(, $arg:tt)*) => {
        $crate::macros::dyn_map!($scalar, $enum, [$inner_macro] $(, $arg)*)
    };
}

/// `dyn_map!` over the index-type variants of `DynIndSparseMatrix`.
macro_rules! dyn_index_map {
    ($scalar:expr, $enum:ident, [$($inner_macro:tt)*] $(, $arg:tt)*) => {
        match $scalar {
            $enum::I16(_val) => $($inner_macro)*!(I16, _val $(, $arg)*),
            $enum::I32(_val) => $($inner_macro)*!(I32, _val $(, $arg)*),
            $enum::I64(_val) => $($inner_macro)*!(I64, _val $(, $arg)*),
            $enum::U16(_val) => $($inner_macro)*!(U16, _val $(, $arg)*),
            $enum::U32(_val) => $($inner_macro)*!(U32, _val $(, $arg)*),
            $enum::U64(_val) => $($inner_macro)*!(U64, _val $(, $arg)*),
        }
    };
    ($scalar:expr, $enum:ident, $inner_macro:ident $(, $arg:tt)*) => {
        $crate::macros::dyn_index_map!($scalar, $enum, [$inner_macro] $(, $arg)*)
    };
}

macro_rules! dyn_index_match {
    ($scalar:expr, $enum:ident, $inner_macro:ident) => {
        match $scalar {
            // sprs has no 8-bit index types, so these are read widened
            $enum::I8 | $enum::I16 => $inner_macro!(i16, I16),
            $enum::I32 => $inner_macro!(i32, I32),
            $enum::I64 => $inner_macro!(i64, I64),
            $enum::U8 | $enum::U16 => $inner_macro!(u16, U16),
            $enum::U32 => $inner_macro!(u32, U32),
            $enum::U64 => $inner_macro!(u64, U64),
            $enum::String | $enum::Bool | $enum::F32 | $enum::F64 => {
                bail!("This is not a valid index type for a sparse matrix")
            }
        }
    };
}

/// Inner macro for `dyn_map!` calling an `ArrayArithmetic` method,
/// or `$fail!` (`panic` or `bail`) for non-numeric variants.
/// Usage: `dyn_map!(self, DynArray, arith, bail, sum_axis, axis)`
macro_rules! arith {
    (Bool, $val:expr, $fail:ident, $method:ident $(, $arg:expr)*) => {
        $fail!("Cannot compute {} for {}", stringify!($method), $val.data_type())
    };
    (String, $val:expr, $fail:ident, $method:ident $(, $arg:expr)*) => {
        $fail!("Cannot compute {} for {}", stringify!($method), $val.data_type())
    };
    ($variant:ident, $val:expr, $fail:ident, $method:ident $(, $arg:expr)*) => {
        ArrayArithmetic::$method($val $(, $arg)*)
    };
}

/// Inner macro: `value.method(args)`.
macro_rules! call {
    ($variant:ident, $val:expr, $fun:ident $(, $arg:expr)*) => {
        $val.$fun($($arg),*)
    };
}

/// Inner macro: `Enum::Variant(value.method(args))`.
macro_rules! rewrap {
    ($variant:ident, $val:expr, $enum:ident, $fun:ident $(, $arg:expr)*) => {
        $enum::$variant($val.$fun($($arg),*))
    };
}

/// `value.method(args)` on the value in any variant.
macro_rules! dyn_map_fun {
    ($scalar:expr, $enum:ident, $fun:ident $(, $arg:expr)*) => {
        $crate::macros::dyn_map!($scalar, $enum, [$crate::macros::call], $fun $(, $arg)*)
    };
}

/// `value.method(args)` on the value in any variant, wrapped in the same variant.
macro_rules! dyn_sparse_map {
    ($scalar:expr, $enum:ident, $fun:ident $(, $arg:expr)*) => {
        $crate::macros::dyn_map!($scalar, $enum, [$crate::macros::rewrap], $enum, $fun $(, $arg)*)
    };
}

macro_rules! dyn_index_map_fun {
    ($scalar:expr, $enum:ident, $fun:ident $(, $arg:expr)*) => {
        $crate::macros::dyn_index_map!($scalar, $enum, [$crate::macros::call], $fun $(, $arg)*)
    };
}

macro_rules! dyn_index_sparse_map {
    ($scalar:expr, $enum:ident, $fun:ident $(, $arg:expr)*) => {
        $crate::macros::dyn_index_map!(
            $scalar, $enum, [$crate::macros::rewrap], $enum, $fun $(, $arg)*
        )
    };
}

pub(crate) use {
    arith, call, dyn_index_map, dyn_index_map_fun, dyn_index_match, dyn_index_sparse_map, dyn_map,
    dyn_map_fun, dyn_match, dyn_match_new, dyn_sparse_map, rewrap, type_only,
};
