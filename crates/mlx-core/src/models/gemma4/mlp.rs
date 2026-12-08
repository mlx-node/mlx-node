use crate::array::MxArray;
use crate::models::quantized_linear::QuantizedLinear;
use crate::nn::{Activations, Linear};
use mlx_sys as sys;
use napi::bindgen_prelude::*;

/// Gemma4 MLP with GeGLU activation.
///
/// output = down_proj(geglu(gate_proj(x), up_proj(x)))
///
/// Uses a compiled (fused) `geglu` kernel matching Python's
/// `@partial(mx.compile, shapeless=True) def geglu(gate, x): return nn.gelu_approx(gate) * x`
pub struct GemmaMLP {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl GemmaMLP {
    pub fn new(hidden_size: u32, intermediate_size: u32) -> Result<Self> {
        let gate_proj = Linear::new(hidden_size, intermediate_size, Some(false))?;
        let up_proj = Linear::new(hidden_size, intermediate_size, Some(false))?;
        let down_proj = Linear::new(intermediate_size, hidden_size, Some(false))?;

        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    /// Forward pass: down(geglu(gate(x), up(x)))
    /// Uses compiled fused geglu kernel (gelu_approx(gate) * up → single Metal dispatch).
    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let gate = self.gate_proj.forward(x)?;
        let up = self.up_proj.forward(x)?;
        // Fused geglu: gelu_approx(gate) * up in one compiled kernel
        let handle = unsafe { sys::mlx_geglu(gate.handle.0, up.handle.0) };
        let gated = MxArray::from_handle(handle, "geglu")?;
        self.down_proj.forward(&gated)
    }

    // Weight setters

    pub fn set_gate_proj_weight(&mut self, weight: &MxArray) -> Result<()> {
        self.gate_proj.set_weight(weight)
    }

    pub fn set_up_proj_weight(&mut self, weight: &MxArray) -> Result<()> {
        self.up_proj.set_weight(weight)
    }

    pub fn set_down_proj_weight(&mut self, weight: &MxArray) -> Result<()> {
        self.down_proj.set_weight(weight)
    }

    // Weight getters (cheap handle clones). Production use: the DSpark
    // draft's post-load weight-materialization pass
    // (`DsparkDraftModel::collect_weight_arrays`); also used by tests.
    pub(crate) fn gate_proj_weight(&self) -> MxArray {
        self.gate_proj.get_weight()
    }
    pub(crate) fn up_proj_weight(&self) -> MxArray {
        self.up_proj.get_weight()
    }
    pub(crate) fn down_proj_weight(&self) -> MxArray {
        self.down_proj.get_weight()
    }
}

/// Gemma4 MLP variant: standard (GeGLU) or quantized.
#[allow(clippy::large_enum_variant)]
pub enum Gemma4MLPVariant {
    Standard(GemmaMLP),
    Quantized {
        gate_proj: QuantizedLinear,
        up_proj: QuantizedLinear,
        down_proj: QuantizedLinear,
    },
}

impl Gemma4MLPVariant {
    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        match self {
            Gemma4MLPVariant::Standard(mlp) => mlp.forward(x),
            Gemma4MLPVariant::Quantized {
                gate_proj,
                up_proj,
                down_proj,
            } => {
                let gate = gate_proj.forward(x)?;
                let up = up_proj.forward(x)?;
                let activated = Activations::gelu(&gate)?;
                let gated = activated.mul(&up)?;
                down_proj.forward(&gated)
            }
        }
    }

    pub fn set_gate_proj_weight(&mut self, w: &MxArray) -> Result<()> {
        match self {
            Gemma4MLPVariant::Standard(mlp) => mlp.set_gate_proj_weight(w),
            Gemma4MLPVariant::Quantized { .. } => {
                Err(Error::from_reason("Cannot set weight on quantized MLP"))
            }
        }
    }

    pub fn set_up_proj_weight(&mut self, w: &MxArray) -> Result<()> {
        match self {
            Gemma4MLPVariant::Standard(mlp) => mlp.set_up_proj_weight(w),
            Gemma4MLPVariant::Quantized { .. } => {
                Err(Error::from_reason("Cannot set weight on quantized MLP"))
            }
        }
    }

    pub fn set_down_proj_weight(&mut self, w: &MxArray) -> Result<()> {
        match self {
            Gemma4MLPVariant::Standard(mlp) => mlp.set_down_proj_weight(w),
            Gemma4MLPVariant::Quantized { .. } => {
                Err(Error::from_reason("Cannot set weight on quantized MLP"))
            }
        }
    }
}
