use crate::compare::{ReadbackComparisonSpec, ReadbackMismatch};
use crate::error::ReadbackError;
use crate::protocol::{ReadbackMode, SentinelDiff};
use serde::{Deserialize, Serialize};
use sv_ir::canonical_json::sha256_canonical_json;

pub const GPU_READBACK_RECEIPT_SCHEMA: &str = "gpu_readback_receipt.v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ReadbackVerdict {
    Tested,
    Violation,
    ToolError,
    NotExecuted,
}

impl ReadbackVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tested => "TESTED",
            Self::Violation => "VIOLATION",
            Self::ToolError => "TOOL_ERROR",
            Self::NotExecuted => "NOT_EXECUTED",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadbackBindings {
    pub dispatch: [u32; 3],
    pub width: u32,
    pub height: u32,
    pub requested_output_bytes: u32,
    pub require_hw_gpu: bool,
    pub allow_warp: bool,
    pub old_vs_sha256: Option<String>,
    pub new_vs_sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuReadbackReceiptBody {
    pub bindings: ReadbackBindings,
    pub schema_version: String,
    pub mode: ReadbackMode,
    pub verdict: ReadbackVerdict,
    pub adapter_luid: Option<String>,
    pub adapter_name: String,
    pub vendor_id: String,
    pub device_id: String,
    pub driver_version: String,
    pub device_kind: String,
    pub helper_sha256: String,
    pub old_shader_sha256: String,
    pub new_shader_sha256: String,
    pub input_sha256: Option<String>,
    pub cbv_sha256: Option<String>,
    pub sentinel_pass1_hex: String,
    pub sentinel_pass2_hex: String,
    pub depth_sentinel_pass1: Option<f32>,
    pub depth_sentinel_pass2: Option<f32>,
    pub old_run1_sha256: Option<String>,
    pub old_run2_sha256: Option<String>,
    pub new_run1_sha256: Option<String>,
    pub new_run2_sha256: Option<String>,
    pub dual_sentinel_passed: bool,
    pub old_sentinel_diff: Option<SentinelDiff>,
    pub new_sentinel_diff: Option<SentinelDiff>,
    pub output_bytes: u32,
    pub comparison: ReadbackComparisonSpec,
    pub compared_words: usize,
    pub mismatch_count: usize,
    pub max_abs_diff: f64,
    pub first_mismatch: Option<ReadbackMismatch>,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "serde_json::Value")]
pub struct GpuReadbackReceipt {
    #[serde(flatten)]
    pub body: GpuReadbackReceiptBody,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<u64>,
    pub receipt_sha256: String,
}

impl TryFrom<serde_json::Value> for GpuReadbackReceipt {
    type Error = String;

    fn try_from(mut raw: serde_json::Value) -> Result<Self, Self::Error> {
        let fields = raw.as_object_mut().ok_or("receipt must be an object")?;
        let digest = fields
            .remove("receipt_sha256")
            .and_then(|v| v.as_str().map(str::to_owned))
            .ok_or("missing receipt_sha256")?;
        if sha256_canonical_json(&raw).map_err(|e| e.to_string())? != digest {
            return Err("GPU receipt digest mismatch".into());
        }
        let elapsed_ms = raw
            .get("elapsed_ms")
            .map(|v| v.as_u64().ok_or("invalid elapsed_ms"))
            .transpose()?;
        let body = serde_json::from_value(raw).map_err(|e| e.to_string())?;
        let receipt = Self {
            body,
            elapsed_ms,
            receipt_sha256: digest,
        };
        if !receipt.verify_digest().map_err(|e| e.to_string())? {
            return Err("unrecognized or missing GPU receipt fields".into());
        }
        Ok(receipt)
    }
}

impl GpuReadbackReceipt {
    pub fn seal(
        body: GpuReadbackReceiptBody,
        elapsed_ms: Option<u64>,
        deterministic: bool,
    ) -> Result<Self, ReadbackError> {
        let elapsed_ms = if deterministic { None } else { elapsed_ms };
        let receipt_sha256 = Self::digest(&body, elapsed_ms)?;
        Ok(Self {
            body,
            elapsed_ms,
            receipt_sha256,
        })
    }

    fn digest(
        body: &GpuReadbackReceiptBody,
        elapsed_ms: Option<u64>,
    ) -> Result<String, ReadbackError> {
        #[derive(Serialize)]
        struct Fields<'a> {
            #[serde(flatten)]
            body: &'a GpuReadbackReceiptBody,
            #[serde(skip_serializing_if = "Option::is_none")]
            elapsed_ms: Option<u64>,
        }
        Ok(sha256_canonical_json(&Fields { body, elapsed_ms })?)
    }

    pub fn verify_digest(&self) -> Result<bool, ReadbackError> {
        let recomputed = Self::digest(&self.body, self.elapsed_ms)?;
        Ok(recomputed == self.receipt_sha256)
    }
}
