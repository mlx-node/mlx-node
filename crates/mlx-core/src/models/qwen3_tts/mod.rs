//! Native Qwen3-TTS inference, voice conditioning and streaming audio decoding.
#[cfg(not(feature = "test-hooks"))]
mod codec;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod codec;

#[cfg(not(feature = "test-hooks"))]
mod conditioning;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod conditioning;

#[cfg(not(feature = "test-hooks"))]
mod config;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod config;

#[cfg(not(feature = "test-hooks"))]
mod encoder;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod encoder;

#[cfg(not(feature = "test-hooks"))]
mod model;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod model;

#[cfg(not(feature = "test-hooks"))]
mod prefix;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod prefix;

#[cfg(not(feature = "test-hooks"))]
mod runtime;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod runtime;

#[cfg(not(feature = "test-hooks"))]
mod speaker;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod speaker;

#[cfg(not(feature = "test-hooks"))]
mod tokenizer;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod tokenizer;

#[cfg(not(feature = "test-hooks"))]
mod transformer;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod transformer;

#[cfg(not(feature = "test-hooks"))]
mod voices;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod voices;

#[cfg(not(feature = "test-hooks"))]
mod weights;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod weights;

#[cfg(not(feature = "test-hooks"))]
fn check_cancelled(cancelled: &std::sync::atomic::AtomicBool) -> napi::Result<()> {
    check_cancelled_impl(cancelled)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn check_cancelled(cancelled: &std::sync::atomic::AtomicBool) -> napi::Result<()> {
    check_cancelled_impl(cancelled)
}

fn check_cancelled_impl(cancelled: &std::sync::atomic::AtomicBool) -> napi::Result<()> {
    if cancelled.load(std::sync::atomic::Ordering::Acquire) {
        Err(napi::Error::from_reason("TTS cancelled"))
    } else {
        Ok(())
    }
}
