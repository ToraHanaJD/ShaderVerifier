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
pub mod bitcode;
pub mod container;
pub mod error;
pub mod lower;
mod requirements;
pub mod validator;

pub use bitcode::{
    DxilBlock, DxilEntrySigLayout, DxilFunction, DxilInst, DxilModule, DxilOp, DxilResourceBinding,
    LlvmConst, LlvmType, LlvmValue, MdNode,
};
pub use container::{parse_dxil_container, DxilContainer, DxilSigElement};
pub use error::DxilError;
pub use lower::{lower_dxil_to_core_ir, DxilLowerOptions};
pub use validator::{
    current_thread_validator_pid, reset_current_thread_validator_worker,
    validate_with_external_dxil_dll, validate_with_toolchain, DxilValidationReceipt,
    PINNED_WIN_KITS_DXIL_SHA256,
};
