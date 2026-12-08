mod coalesce_tests;
mod dual_lane_session_start_tests;
#[cfg(target_os = "macos")]
mod lane_wave_tests;
#[cfg(target_os = "macos")]
mod part_page_restore_tests;
#[cfg(target_os = "macos")]
mod pass_tests;
#[cfg(target_os = "macos")]
mod progress_tests;
#[cfg(target_os = "macos")]
mod restore_tests;
mod scheduled_context_tests;
#[cfg(target_os = "macos")]
mod speculative;
pub(crate) mod tests;
