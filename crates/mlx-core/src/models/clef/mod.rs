//! CLEF decisions run on a dedicated model thread for either Qwen backbone.
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod encoding;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod encoding;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod head;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod head;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod tokenizer;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod tokenizer;
use crate::models::qwen3_5::{
    model::{Qwen3_5Model, Qwen35FamilyCommand},
    persistence,
};
use crate::models::qwen4_exp::clef as clef2;
use napi::{Error, Result};
use napi_derive::napi;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

#[napi]
pub struct ClefCancellation {
    pub(crate) flag: Arc<AtomicBool>,
}
#[napi]
impl ClefCancellation {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
        }
    }
    #[napi]
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Release);
    }
}
impl Default for ClefCancellation {
    fn default() -> Self {
        Self::new()
    }
}

/// Native implementation; use the typed ClefModel exported by @mlx-node/lm.
#[napi]
pub struct ClefModel {
    backbone: Backbone,
}

enum Backbone {
    Dense(Box<Qwen3_5Model>),
    Qwen4(crate::model_thread::ModelThread<clef2::Decide>),
}
#[napi]
impl ClefModel {
    #[napi]
    pub async fn load(path: String) -> Result<Self> {
        if clef2::is_checkpoint(std::path::Path::new(&path))? {
            return Ok(Self {
                backbone: Backbone::Qwen4(clef2::load(path).await?),
            });
        }
        let source = crate::engine::checkpoint_source::CheckpointSource::resolve(
            std::path::Path::new(&path),
            crate::utils::gguf::NativeGgufFamily::Clef,
        )
        .await?;
        match persistence::load_clef_with_source(&source).await {
            Ok(backbone) => Ok(Self {
                backbone: Backbone::Dense(Box::new(backbone)),
            }),
            Err(error) => {
                source.release_lease();
                Err(error)
            }
        }
    }
    /// Await release of model-thread resources without blocking the JS thread.
    #[napi]
    pub async fn dispose(&self) -> Result<()> {
        match &self.backbone {
            Backbone::Qwen4(thread) => thread.dispose().await,
            Backbone::Dense(model) => model.dispose().await,
        }
    }

    /// Receives raw JSON to retain HTTP object ordering and number spelling.
    #[napi]
    pub async fn decide_json(
        &self,
        request: String,
        cancellation: Option<&ClefCancellation>,
    ) -> Result<String> {
        let mib = if matches!(self.backbone, Backbone::Qwen4(_)) {
            16
        } else {
            10
        };
        if request.len() > mib * 1024 * 1024 {
            return Err(encoding::invalid(format!("request exceeds {mib} MiB")));
        }
        let request = serde_json::from_str::<encoding::Request>(&request)
            .map_err(|e| encoding::invalid(e.to_string()))?;
        let cancelled = cancellation.map(|c| c.flag.clone()).unwrap_or_default();
        let backbone = match &self.backbone {
            Backbone::Qwen4(thread) => {
                return crate::model_thread::send_and_await(thread, |reply| clef2::Decide {
                    request,
                    cancelled,
                    reply,
                })
                .await;
            }
            Backbone::Dense(backbone) => backbone,
        };
        crate::model_thread::send_and_await(&backbone.thread, |reply| {
            Qwen35FamilyCommand::DecideClef {
                request,
                cancelled,
                reply,
            }
        })
        .await
    }
}

pub(crate) fn check_cancel(flag: &AtomicBool) -> Result<()> {
    if flag.load(Ordering::Acquire) {
        Err(Error::from_reason("CLEF inference cancelled"))
    } else {
        Ok(())
    }
}
