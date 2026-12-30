#nullable enable

using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using LegatoCore.Engine;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoDesk;

namespace LegatoWin.Panel;

public enum PanelNoticeKind
{
    Selection,
    Picture,
    File,
}

/// <summary>
/// Something the person must know in place of an answer (selection, picture OCR, or dropped file problem).
/// Ported 1:1 from LegatoMac/Panel/Model/PanelAnswer.swift.
/// </summary>
public sealed record PanelNotice(
    PanelNoticeKind Kind,
    SelectionProblem? Selection = null,
    PictureProblemKind? Picture = null)
{
    public static PanelNotice FromSelection(SelectionProblem problem) =>
        new(PanelNoticeKind.Selection, Selection: problem);

    public static PanelNotice FromPicture(PictureProblemKind problem) =>
        new(PanelNoticeKind.Picture, Picture: problem);

    public static PanelNotice File() =>
        new(PanelNoticeKind.File);

    public bool IsNothingSelected =>
        Kind == PanelNoticeKind.Selection && Selection?.Kind == SelectionProblemKind.NothingSelected;
}

/// <summary>
/// The answer of one model (either the primary model or a compared model).
/// Ported 1:1 from LegatoMac/Panel/Model/PanelAnswer.swift.
/// </summary>
public sealed class PanelAnswer : IDisposable
{
    public const string MainId = "main";

    /// <summary>A previous answer text as it appeared on screen, kept dimmed until new tokens stream in.</summary>
    public sealed record Seen(string Text, string? Language);

    private readonly CancellationTokenSource _lifetimeCts = new();
    private CancellationTokenSource? _namingCts;
    private string? _language;
    private bool _showsChanges;

    /// <summary>Null for the primary settings model; non-null for a compared model.</summary>
    public EnginePick? Pick { get; }

    public ActionRun Run { get; }

    /// <summary>Who received the text. Persists even if the person switches settings for future runs.</summary>
    public AnswerSource? Source { get; private set; }

    /// <summary>True while a local/remote Portato engine is starting and Legato auto-retries every 3s.</summary>
    public bool IsStarting { get; private set; }

    /// <summary>True after the user explicitly stopped this answer so auto-retry ceases.</summary>
    public bool IsStopped { get; private set; }

    /// <summary>Diff view toggle: shows removed/added words instead of only the rewritten text.</summary>
    public bool ShowsChanges
    {
        get => _showsChanges;
        set
        {
            if (_showsChanges == value) return;
            _showsChanges = value;
            NotifyChanged();
        }
    }

    /// <summary>Dimmed preview of the previous answer to the same text while new tokens are arriving.</summary>
    public Seen? OldAnswer { get; private set; }

    public event Action? StateChanged;

    public PanelAnswer(EnginePick? pick, IWritingEngine engine)
    {
        Pick = pick;
        Run = new ActionRun(engine);
        Run.StateChanged += NotifyChanged;
    }

    public string Id => Pick?.Id ?? MainId;

    /// <summary>Partial output can be copied when stopped by the user, but never after an error.</summary>
    public bool CanCopy => !Run.IsWorking && Run.Problem is null && !string.IsNullOrEmpty(Run.Answer);

    public bool CanReplace => Run.Phase.Kind == ActionRunPhaseKind.Done && Run.Action?.Result == ActionResult.Replace;

    /// <summary>Null when a problem occurred or nothing was ever shown.</summary>
    public Seen? SeenNow
    {
        get
        {
            if (Run.Problem is not null) return null;
            return string.IsNullOrEmpty(Run.Answer) ? OldAnswer : new Seen(Run.Answer, _language);
        }
    }

    public void Stand(Seen? oldAnswer, string? language)
    {
        OldAnswer = oldAnswer;
        _language = language;
        NotifyChanged();
    }

    /// <summary>
    /// Captures who receives this run's text. For Portato, polls briefly for the resolved loaded model name
    /// because Portato may load the model on demand.
    /// </summary>
    public void See(IWritingEngine engine, bool isCheck = false)
    {
        CancelNaming();
        Source = engine.SourceOf(Pick, isCheck);
        NotifyChanged();

        if (Source is not { Provider: Provider.Portato } initial)
            return;

        var cts = CancellationTokenSource.CreateLinkedTokenSource(_lifetimeCts.Token);
        _namingCts = cts;
        _ = Task.Run(async () =>
        {
            try
            {
                while (!cts.IsCancellationRequested)
                {
                    await Task.Delay(TimeSpan.FromMilliseconds(350), cts.Token).ConfigureAwait(false);
                    AnswerSource? next = engine.SourceOf(Pick, isCheck);
                    if (cts.IsCancellationRequested || next is null ||
                        next.Provider != Provider.Portato || next.Computer != initial.Computer)
                    {
                        return;
                    }

                    bool isNew = next != Source;
                    if (isNew)
                    {
                        Source = next;
                        NotifyChanged();
                    }

                    if (isNew && !string.IsNullOrEmpty(next.Model) && Run.Phase.Kind == ActionRunPhaseKind.Done)
                    {
                        return;
                    }
                }
            }
            catch (OperationCanceledException)
            {
            }
        });
    }

    /// <summary>Freezes the source attribution 5s after completion so later model swaps do not relabel this answer.</summary>
    public void KeepSource()
    {
        CancellationTokenSource? naming = _namingCts;
        if (naming is null) return;

        _ = Task.Run(async () =>
        {
            try
            {
                await Task.Delay(TimeSpan.FromSeconds(5), _lifetimeCts.Token).ConfigureAwait(false);
                naming.Cancel();
            }
            catch (OperationCanceledException)
            {
            }
        });
    }

    public void WaitForStart()
    {
        if (IsStarting) return;
        IsStarting = true;
        NotifyChanged();
    }

    public void GiveUpStart(bool isStopped = false)
    {
        if (!IsStarting && IsStopped == isStopped) return;
        IsStarting = false;
        IsStopped = isStopped;
        NotifyChanged();
    }

    /// <summary>Stops the active run or cancels pending engine-start auto-retries.</summary>
    public void Stop()
    {
        Run.Stop();
        GiveUpStart(isStopped: true);
    }

    /// <summary>Waits until the active <see cref="ActionRun"/> transitions out of <see cref="ActionRunPhaseKind.Working"/>.</summary>
    public async Task<ActionRunPhase> WaitForEndAsync(IWritingEngine engine, CancellationToken ct = default)
    {
        IsStopped = false;
        See(engine, isCheck: false);

        if (Run.Phase.Kind != ActionRunPhaseKind.Working)
        {
            return FinalizePhase(Run.Phase);
        }

        var tcs = new TaskCompletionSource<ActionRunPhase>(TaskCreationOptions.RunContinuationsAsynchronously);

        void OnChanged()
        {
            if (Run.Phase.Kind != ActionRunPhaseKind.Working)
            {
                tcs.TrySetResult(Run.Phase);
            }
        }

        using var linked = CancellationTokenSource.CreateLinkedTokenSource(ct, _lifetimeCts.Token);
        using CancellationTokenRegistration reg = linked.Token.Register(() => tcs.TrySetCanceled(linked.Token));

        Run.StateChanged += OnChanged;
        try
        {
            // Re-check after subscribing to prevent race condition.
            if (Run.Phase.Kind != ActionRunPhaseKind.Working)
            {
                tcs.TrySetResult(Run.Phase);
            }

            ActionRunPhase phase = await tcs.Task.ConfigureAwait(false);
            return FinalizePhase(phase);
        }
        catch (OperationCanceledException)
        {
            return ActionRunPhase.Idle;
        }
        finally
        {
            Run.StateChanged -= OnChanged;
        }
    }

    private ActionRunPhase FinalizePhase(ActionRunPhase phase)
    {
        bool starting = phase.Kind == ActionRunPhaseKind.Failed &&
                        phase.Problem?.Kind == WritingProblemKind.EngineStarting;
        if (IsStarting != starting)
        {
            IsStarting = starting;
            NotifyChanged();
        }
        KeepSource();
        return phase;
    }

    private void CancelNaming()
    {
        if (_namingCts is not null)
        {
            _namingCts.Cancel();
            _namingCts.Dispose();
            _namingCts = null;
        }
    }

    private void NotifyChanged() => StateChanged?.Invoke();

    public void Dispose()
    {
        Run.StateChanged -= NotifyChanged;
        CancelNaming();
        _lifetimeCts.Cancel();
        _lifetimeCts.Dispose();
        Run.Dispose();
    }
}

/// <summary>
/// One source text and all cached answers/checks produced for it across actions and language pairs.
/// Ported 1:1 from LegatoMac/Panel/Model/PanelAnswer.swift PanelWork.
/// </summary>
public sealed class PanelWork
{
    public sealed record Question(ActionChoice Choice, string? From, string? To);

    public sealed class Answers
    {
        public PanelAnswer Main { get; }
        public CheckRun? Check { get; set; }
        public List<PanelAnswer> Others { get; set; } = new();

        public Answers(PanelAnswer main)
        {
            Main = main;
        }

        public bool IsWorking =>
            Main.Run.IsWorking ||
            Check?.IsWorking == true ||
            Others.Any(a => a.Run.IsWorking);

        public bool IsAnswered =>
            Check is not null
                ? Check.IsComplete
                : Main.Run.Phase.Kind == ActionRunPhaseKind.Done;

        public void Stop()
        {
            Main.Run.Stop();
            foreach (PanelAnswer other in Others)
            {
                other.Run.Stop();
            }
            Check?.Stop();
        }
    }

    private readonly Dictionary<Question, Answers> _known = new();
    private Answers? _before;

    public DeskText Origin { get; }
    public string Text { get; }
    public bool Compares { get; set; }
    public Question CurrentQuestion { get; private set; }

    public PanelWork(DeskText origin, string text, bool compares, Question question)
    {
        Origin = origin;
        Text = text;
        Compares = compares;
        CurrentQuestion = question;
    }

    /// <summary>Null until <see cref="CurrentQuestion"/> has been started.</summary>
    public Answers? CurrentAnswers => _known.TryGetValue(CurrentQuestion, out Answers? answers) ? answers : null;

    /// <summary>True when no model has been queried for this text yet.</summary>
    public bool IsUnsent => _known.Count == 0;

    /// <summary>Problem of the current question, if any.</summary>
    public WritingProblem? Problem => CurrentAnswers is { } a ? (a.Check?.Problem ?? a.Main.Run.Problem) : null;

    public void Show(Question question)
    {
        _before = CurrentAnswers ?? _before;
        CurrentQuestion = question;
    }

    /// <summary>Returns the last visible answer from the same model (suppressed across Check transitions).</summary>
    public PanelAnswer.Seen? Before(PanelAnswer answer)
    {
        if (_before is null || _before.Check is not null) return null;
        if (_before.Main.Id == answer.Id) return _before.Main.SeenNow;
        return _before.Others.FirstOrDefault(o => o.Id == answer.Id)?.SeenNow;
    }

    /// <summary>Creates a fresh <see cref="Answers"/> slot for <see cref="CurrentQuestion"/>.</summary>
    public Answers Begin(IWritingEngine engine, bool keeps)
    {
        var fresh = new Answers(new PanelAnswer(null, engine));
        Answers? previous = CurrentAnswers;
        _before = previous ?? _before;

        if (keeps && previous is not null)
        {
            fresh.Others = previous.Others
                .Where(a => a.Run.Phase.Kind == ActionRunPhaseKind.Done)
                .ToList();
        }

        _known[CurrentQuestion] = fresh;
        return fresh;
    }

    /// <summary>Summary answer for the Recent list (empty when failed or when Check has not finished/found edits).</summary>
    public string ShownAnswer
    {
        get
        {
            if (CurrentAnswers is not { } answers) return string.Empty;
            if (answers.Check is { } check)
                return check.IsComplete || check.Corrections.Count > 0 ? check.Corrected : string.Empty;
            return answers.Main.Run.Problem is null ? answers.Main.Run.Answer : string.Empty;
        }
    }

    /// <summary>True when the text exists only inside Legato (typed, OCR'd, or edited here).</summary>
    public bool IsOnlyHere =>
        Origin.Way is DeskTextWay.Typed or DeskTextWay.Picture ||
        !string.Equals(Text, Origin.Text, StringComparison.Ordinal);
}
