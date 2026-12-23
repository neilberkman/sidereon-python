//! Defaults of selector classes, taken from the engine.

/// Implement `Default` for a selector class: the member that stands for the
/// engine's value. The members must be all members of the class.
macro_rules! engine_default {
    ($class:ident: $engine:ty = $value:expr, [$($member:ident),+ $(,)?]) => {
        impl Default for $class {
            fn default() -> Self {
                let value: $engine = $value;
                [$(Self::$member),+]
                    .into_iter()
                    .find(|member| <$engine>::from(*member) == value)
                    .expect(concat!(stringify!($class), " has a member for the engine default"))
            }
        }
    };
}
pub(crate) use engine_default;
