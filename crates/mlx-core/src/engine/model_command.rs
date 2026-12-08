//! One command envelope for every chat model thread.
//!
//! Chat and scheduler telemetry have one representation and dispatch path.
//! Families define only their additional operations. Inference-only families
//! use `ModelCommand` directly, with an uninhabited extension type.

use std::convert::Infallible;

use crate::engine::SchedulerStatsJs;
use crate::engine::backend::ChatBackend;
use crate::engine::cmd::{
    ChatCmd, FromTrainCmd, TrainCmd, handle_chat_cmd, handle_chat_cmd_with_prerendered,
};
use crate::engine::prerender::PrerenderedPrompt;
use crate::model_thread::ResponseTx;

pub enum ModelCommand<C = Infallible> {
    Chat(Box<ChatCmd>),
    PrerenderedChat {
        cmd: Box<ChatCmd>,
        prerendered: Box<PrerenderedPrompt>,
    },
    SchedulerStats {
        reply: ResponseTx<SchedulerStatsJs>,
    },
    /// The memory monitor's wake (Splash `MemoryControl::run`): the model
    /// thread runs its control pass. It never queues behind work.
    MemoryControl,
    Family(C),
}

/// Executes a family's additional operation on its owning model thread.
/// These commands are ordered barriers in the shared scheduler.
pub trait FamilyCommand<B>: Send + 'static {
    fn execute(self, backend: &mut B);
}

impl<B> FamilyCommand<B> for Infallible {
    fn execute(self, _backend: &mut B) {
        match self {}
    }
}

impl<C> ModelCommand<C> {
    pub fn from_chat(command: ChatCmd) -> Self {
        Self::Chat(Box::new(command))
    }

    pub(crate) fn from_chat_with_prerendered(
        command: ChatCmd,
        prerendered: Option<Box<PrerenderedPrompt>>,
    ) -> Self {
        match prerendered {
            Some(prerendered) => Self::PrerenderedChat {
                cmd: Box::new(command),
                prerendered,
            },
            None => Self::Chat(Box::new(command)),
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn as_chat(&self) -> Option<&ChatCmd> {
        self.as_chat_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn as_chat(&self) -> Option<&ChatCmd> {
        self.as_chat_inner()
    }

    fn as_chat_inner(&self) -> Option<&ChatCmd> {
        match self {
            Self::Chat(chat) | Self::PrerenderedChat { cmd: chat, .. } => Some(chat),
            _ => None,
        }
    }

    pub(crate) fn into_chat(self) -> Result<ChatCmd, Self> {
        match self {
            Self::Chat(chat) | Self::PrerenderedChat { cmd: chat, .. } => Ok(*chat),
            other => Err(other),
        }
    }

    pub(crate) fn into_chat_with_prerendered(
        self,
    ) -> Result<(ChatCmd, Option<Box<PrerenderedPrompt>>), Self> {
        match self {
            Self::Chat(chat) => Ok((*chat, None)),
            Self::PrerenderedChat { cmd, prerendered } => Ok((*cmd, Some(prerendered))),
            other => Err(other),
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn scheduler_stats(reply: ResponseTx<SchedulerStatsJs>) -> Self {
        Self::SchedulerStats { reply }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn scheduler_stats(reply: ResponseTx<SchedulerStatsJs>) -> Self {
        Self::SchedulerStats { reply }
    }

    pub(crate) fn into_scheduler_stats(self) -> Result<ResponseTx<SchedulerStatsJs>, Self> {
        match self {
            Self::SchedulerStats { reply } => Ok(reply),
            other => Err(other),
        }
    }
}

impl<C> From<C> for ModelCommand<C> {
    fn from(command: C) -> Self {
        Self::Family(command)
    }
}

impl<C: FromTrainCmd> FromTrainCmd for ModelCommand<C> {
    fn from_train(command: TrainCmd) -> Self {
        Self::Family(C::from_train(command))
    }
}

/// The memory monitor wakes `model`'s thread through a weak handle on its
/// command channel, so the waker never keeps the thread alive.
pub(crate) fn register_memory_waker<C: Send + 'static>(
    model: u64,
    sender: &tokio::sync::mpsc::UnboundedSender<ModelCommand<C>>,
) {
    let weak = sender.downgrade();
    crate::engine::governor::monitor::register_waker(
        model,
        Box::new(move || {
            weak.upgrade()
                .is_some_and(|sender| sender.send(ModelCommand::MemoryControl).is_ok())
        }),
    );
}

/// Shared dispatch for a thread without an active hybrid scheduler, including
/// random-weight checkpoint creation. The scheduler supplies its live telemetry
/// and owner-aware chat hook before reaching this fallback.
pub(crate) fn handle_model_command<B, C>(backend: &mut B, command: ModelCommand<C>)
where
    B: ChatBackend,
    C: FamilyCommand<B>,
{
    match command {
        ModelCommand::Chat(chat) => handle_chat_cmd(backend, *chat),
        ModelCommand::PrerenderedChat { cmd, prerendered } => {
            handle_chat_cmd_with_prerendered(backend, *cmd, Some(prerendered))
        }
        ModelCommand::SchedulerStats { reply } => {
            let _ = reply.send(Ok(
                crate::engine::scheduler::SchedulerStats::default().to_js()
            ));
        }
        ModelCommand::MemoryControl => {}
        ModelCommand::Family(command) => command.execute(backend),
    }
}
