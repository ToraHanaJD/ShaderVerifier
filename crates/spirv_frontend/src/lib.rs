#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::unreachable
    )
)]
pub mod error;
pub mod lower;
pub mod module;
pub mod sourcemap;

pub use error::SpirvError;
pub use lower::{lower_spirv_to_core_ir, SpirvLowerOptions};
pub use module::{
    SpirvConst, SpirvDecoInfo, SpirvEntryPoint, SpirvModuleView, SpirvType, SpirvVarInfo,
};
pub use sourcemap::{MacroMapIndex, SourceMapResolver};
