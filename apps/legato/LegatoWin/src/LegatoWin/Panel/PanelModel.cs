#nullable enable

using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using LegatoCore.Engine;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoCore.Store;
using LegatoCore.Text;
using LegatoDesk;
using Microsoft.UI.Dispatching;
using Windows.ApplicationModel.DataTransfer;

namespace LegatoWin.Panel;

public enum PanelPageKind
{
    Work,
    Recent,
}

public enum PanelChangeKind
{
    Text,
    Model,
    Stopped,
}

public enum PanelStartKind
{
    Empty,
    Text,
    Picture,
    Unsent,
    Notice,
}

/// <summary>What the panel opens with.</summary>
public sealed record PanelStart(
    PanelStartKind Kind,
    SelectionProblem? EmptyHint = null,
    DeskText? GivenText = null,
    string? ChoiceId = null,
    ScreenCaptureResult? Capture = null,
    PanelNotice? Notice = null)
{
    public static PanelStart Empty(SelectionProblem? hint = null) =>
        new(PanelStartKind.Empty, EmptyHint: hint);

    public static PanelStart FromText(DeskText text, string? choiceId = null) =>
        new(PanelStartKind.Text, GivenText: text, ChoiceId: choiceId);

    public static PanelStart FromPicture(ScreenCaptureResult capture) =>
        new(PanelStartKind.Picture, Capture: capture);

    public static PanelStart Unsent(DeskText text) =>
        new(PanelStartKind.Unsent, GivenText: text);

    public static PanelStart FromNotice(PanelNotice notice) =>
        new(PanelStartKind.Notice, Notice: notice);
}

/// <summary>What the voice is reading or last read.</summary>
public sealed record PanelSpeech(string Id, string Text, string? Language);

/// <summary>
/// Full panel state machine: text, draft preservation, 20-item in-memory recent history,
/// OCR/file reading, action &amp; check execution, 3s auto-retry on EngineStarting,
/// multi-model Compare orchestration, translation languages, copy/replace, TTS, and text size.
/// Ported 1:1 from LegatoMac/Panel/Model/PanelModel.swift.
/// </summary>
public sealed class PanelModel : IDisposable
{
    public const string SourceId = "source";
    public const int MostRecent = 20;
    public const int MinTextSizeStep = -3;
    public const int MaxTextSizeStep = 6;

    private static readonly double[] TextSizePoints = [12, 13, 14, 15, 16, 18, 20, 22, 24, 27];

    private readonly IScreenText _pictures;
    private readonly DispatcherQueue? _dispatcher;
    private readonly List<PanelWork> _recent = new();

    private string _text = string.Empty;
    private bool _isTextOpen = true;
    private PanelPageKind _page = PanelPageKind.Work;
    private bool _isPinned;
    private string? _pickedId;
    private DeskText? _origin;
    private string _draft = string.Empty;
    private bool _isOpen;
    private CancellationTokenSource? _readingCts;
    private CancellationTokenSource? _copyMarkCts;
    private readonly HashSet<PanelAnswer> _subscribedAnswers = new();
    private readonly HashSet<CheckRun> _subscribedChecks = new();

    public SettingsStore Store { get; }
    public IWritingEngine Engine { get; }
    public IVoiceController Voice { get; }

    /// <summary>Replaces text in the originating app; wired by <see cref="PanelController"/>.</summary>
    public Action<DeskText, string>? OnReplace { get; set; }

    /// <summary>Triggers the fullscreen screen OCR overlay.</summary>
    public Action? OnReadScreen { get; set; }

    /// <summary>Re-reads the foreground app selection (e.g. after re-enabling an excluded app).</summary>
    public Action? OnReadAgain { get; set; }

    /// <summary>Clipboard copy hook (defaults to WinRT Clipboard).</summary>
    public Action<string> Copies { get; set; } = CopyToClipboard;

    /// <summary>Delay before re-querying a starting Portato engine.</summary>
    public TimeSpan RetryPause { get; set; } = TimeSpan.FromSeconds(3);

    public string Text
    {
        get => _text;
        set
        {
            if (string.Equals(_text, value, StringComparison.Ordinal)) return;
            _text = value;
            OnTextChanged();
            NotifyChanged();
        }
    }

    public string? Detected { get; private set; }
    public string? From { get; private set; }
    public string? To { get; private set; }

    public bool IsTextOpen
    {
        get => _isTextOpen;
        set
        {
            if (_isTextOpen == value) return;
            _isTextOpen = value;
            NotifyChanged();
        }
    }

    public PanelPageKind Page
    {
        get => _page;
        set
        {
            if (_page == value) return;
            _page = value;
            NotifyChanged();
        }
    }

    public bool IsPinned
    {
        get => _isPinned;
        set
        {
            if (_isPinned == value) return;
            _isPinned = value;
            NotifyChanged();
        }
    }

    public PanelWork? Work { get; private set; }
    public DeskText? Origin => _origin;
    public IReadOnlyList<PanelWork> Recent => _recent;
    public PanelNotice? Notice { get; private set; }
    public bool IsReading { get; private set; }
    public ReplaceOutcome? Outcome { get; private set; }
    public string? CopiedId { get; private set; }
    public PanelSpeech? Speech { get; private set; }

    public event Action? StateChanged;

    public PanelModel(
        SettingsStore store,
        IWritingEngine engine,
        IScreenText pictures,
        IVoiceController voice,
        DispatcherQueue? dispatcher = null)
    {
        Store = store;
        Engine = engine;
        _pictures = pictures;
        Voice = voice;
        _dispatcher = dispatcher ?? DispatcherQueue.GetForCurrentThread();

        Store.Changed += OnStoreChanged;
        Voice.Changed += OnVoiceChanged;
    }

    // -------------------------------------------------------------------------
    // Open / Close
    // -------------------------------------------------------------------------

    /// <summary>Opens the panel with <paramref name="start"/>. When <paramref name="keeps"/> is true, preserves action and target language.</summary>
    public void Open(PanelStart start, bool keeps = false)
    {
        Close();
        _isOpen = true;
        From = null;
        if (!keeps)
        {
            _pickedId = null;
            To = null;
        }

        switch (start.Kind)
        {
            case PanelStartKind.Empty:
                _origin = null;
                Work = null;
                _text = _draft;
                OnTextChanged();
                _isTextOpen = true;
                Notice = start.EmptyHint is not null ? PanelNotice.FromSelection(start.EmptyHint) : null;
                break;

            case PanelStartKind.Text when start.GivenText is { } given:
                if (!string.IsNullOrEmpty(start.ChoiceId)) _pickedId = start.ChoiceId;
                TakeDeskText(given);
                return;

            case PanelStartKind.Notice:
                _origin = null;
                Work = null;
                _text = string.Empty;
                Detected = null;
                Notice = start.Notice;
                break;

            case PanelStartKind.Picture when start.Capture is { } capture:
                ReadAsync(async ct =>
                {
                    try
                    {
                        string ocr = await _pictures.RecognizeAsync(capture, ct).ConfigureAwait(false);
                        return (MakeSyntheticDeskText(ocr, DeskTextWay.Picture), null);
                    }
                    catch (PictureProblemException pex)
                    {
                        return (null, PanelNotice.FromPicture(pex.Kind));
                    }
                    catch (OperationCanceledException)
                    {
                        throw;
                    }
                    catch
                    {
                        return (null, PanelNotice.FromPicture(PictureProblemKind.Failed));
                    }
                });
                return;

            case PanelStartKind.Unsent when start.GivenText is { } unsent:
                _origin = unsent;
                Work = null;
                _text = unsent.Text;
                OnTextChanged();
                _isTextOpen = true;
                break;
        }

        NotifyChanged();
    }

    private void TakeDeskText(DeskText given)
    {
        _origin = given;
        Work = null;
        _text = given.Text;
        OnTextChanged();

        // If target language matches detected language of the new text, clear the sticky override.
        if (To is not null && Detected is not null &&
            LanguageChoices.Known(To) == LanguageChoices.Known(Detected))
        {
            To = null;
        }

        _isTextOpen = false;
        Start();
    }

    public void Close()
    {
        KeepDraft();
        if (_isOpen)
        {
            if (Work is { } work && IsLost(work))
            {
                Remember(work);
            }

            if (IsChanged && !IsBlank && _origin is { } origin && Choice is { } choice)
            {
                Remember(new PanelWork(
                    origin,
                    _text,
                    Store.Settings.Desk.Compares,
                    BuildQuestion(choice)));
            }
        }

        _isOpen = false;
        CancelReading();
        IsReading = false;
        Work?.CurrentAnswers?.Stop();
        Silence();
        Notice = null;
        Outcome = null;
        CopiedId = null;
        _page = PanelPageKind.Work;
        NotifyChanged();
    }

    private void KeepDraft()
    {
        if (_isOpen && !IsReading && _origin is null &&
            (Notice is null || Notice.IsNothingSelected))
        {
            _draft = Work?.Text == _text ? string.Empty : _text;
        }
    }

    private static bool IsLost(PanelWork work)
    {
        if (work.CurrentAnswers is not { } answers || answers.IsAnswered) return false;
        return work.IsOnlyHere || (work.Problem is { } p && (p.IsFixedInApp() || p.IsOnThisDevice));
    }

    // -------------------------------------------------------------------------
    // Text & Pasted / Dropped Input
    // -------------------------------------------------------------------------

    public bool IsBlank => string.IsNullOrWhiteSpace(_text);
    public bool IsTooLong => _text.Length > DeskLimits.Characters;
    public bool IsChanged => Work?.Text != _text;
    public bool CanStart => !IsBlank && !IsTooLong && !IsReading;

    private void OnTextChanged()
    {
        Outcome = null;
        if (!IsBlank && Notice?.IsNothingSelected == true)
        {
            Notice = null;
        }

        string sample = _text.Length > 2000 ? _text[..2000] : _text;
        Detected = Languages.Detect(sample);
    }

    public void ForgetText()
    {
        Work?.CurrentAnswers?.Stop();
        Silence();
        _origin = null;
        Work = null;
        _text = string.Empty;
        Detected = null;
        Notice = null;
        From = null;
        To = null;
        _isTextOpen = true;
        NotifyChanged();
    }

    public async Task<bool> TakeClipboardAsync()
    {
        GivenText? given = await GivenText.FromClipboardAsync();
        if (given is null) return false;
        Take(given);
        return true;
    }

    public void Take(GivenText given)
    {
        switch (given.Kind)
        {
            case GivenTextKind.Text when given.Text is { } text:
                if (text.Length > DeskLimits.Characters)
                {
                    Open(PanelStart.FromNotice(PanelNotice.FromSelection(SelectionProblem.TooLong())), keeps: true);
                }
                else
                {
                    Open(PanelStart.FromText(MakeSyntheticDeskText(text, DeskTextWay.Typed)), keeps: true);
                }
                break;

            case GivenTextKind.ScreenCapture when given.Capture is { } capture:
                Open(PanelStart.FromPicture(capture), keeps: true);
                break;

            case GivenTextKind.PictureBytes when given.ImageBytes is { } bytes:
                Close();
                _isOpen = true;
                ReadAsync(async ct =>
                {
                    try
                    {
                        string ocr = await _pictures.RecognizeEncodedImageAsync(bytes, ct).ConfigureAwait(false);
                        return (MakeSyntheticDeskText(ocr, DeskTextWay.Picture), null);
                    }
                    catch (PictureProblemException pex)
                    {
                        return (null, PanelNotice.FromPicture(pex.Kind));
                    }
                    catch (OperationCanceledException)
                    {
                        throw;
                    }
                    catch
                    {
                        return (null, PanelNotice.FromPicture(PictureProblemKind.Failed));
                    }
                });
                break;

            case GivenTextKind.File when given.FilePath is { } path:
                Close();
                _isOpen = true;
                ReadAsync(async ct =>
                {
                    var (text, way, notice) = await GivenFile.ReadAsync(path, _pictures, ct).ConfigureAwait(false);
                    if (notice is not null) return (null, notice);
                    return (MakeSyntheticDeskText(text ?? string.Empty, way), null);
                });
                break;
        }
    }

    private void ReadAsync(Func<CancellationToken, Task<(DeskText? Text, PanelNotice? Notice)>> reader)
    {
        CancelReading();
        _origin = null;
        Work = null;
        _text = string.Empty;
        Detected = null;
        Notice = null;
        IsReading = true;
        NotifyChanged();

        var cts = new CancellationTokenSource();
        _readingCts = cts;

        _ = Task.Run(async () =>
        {
            try
            {
                var (given, notice) = await reader(cts.Token).ConfigureAwait(false);
                if (cts.IsCancellationRequested) return;

                RunOnUi(() =>
                {
                    if (cts.IsCancellationRequested) return;
                    IsReading = false;
                    if (notice is not null)
                    {
                        Notice = notice;
                        NotifyChanged();
                    }
                    else if (given is not null && given.Text.Length > DeskLimits.Characters)
                    {
                        Notice = PanelNotice.FromSelection(SelectionProblem.TooLong());
                        NotifyChanged();
                    }
                    else if (given is not null)
                    {
                        TakeDeskText(given);
                    }
                    else
                    {
                        Notice = PanelNotice.File();
                        NotifyChanged();
                    }
                });
            }
            catch (OperationCanceledException)
            {
            }
        });
    }

    private void CancelReading()
    {
        if (_readingCts is not null)
        {
            _readingCts.Cancel();
            _readingCts.Dispose();
            _readingCts = null;
        }
    }

    // -------------------------------------------------------------------------
    // Actions & Execution
    // -------------------------------------------------------------------------

    public IReadOnlyList<ActionChoice> Choices => ActionChoice.All(Store.Settings);

    public ActionChoice? Choice
    {
        get
        {
            IReadOnlyList<ActionChoice> all = Choices;
            if (_pickedId is not null)
            {
                ActionChoice? match = all.FirstOrDefault(c => c.Id == _pickedId);
                if (match is not null) return match;
            }
            return all.FirstOrDefault();
        }
    }

    public void Pick(ActionChoice choice)
    {
        _pickedId = choice.Id;
        _page = PanelPageKind.Work;
        if (CanStart)
        {
            Start();
        }
        else
        {
            NotifyChanged();
        }
    }

    public void Start(bool isNew = false)
    {
        if (!CanStart || Choice is not { } choice) return;

        PanelWork.Question question = BuildQuestion(choice);
        _page = PanelPageKind.Work;

        if (!isNew && !IsChanged && IsWorking && Work?.CurrentQuestion == question)
        {
            NotifyChanged();
            return;
        }

        Silence();
        Work?.CurrentAnswers?.Stop();
        Notice = null;
        Outcome = null;

        if (Work is not null && Work.Text == _text)
        {
            Work.Show(question);
        }
        else
        {
            Work = new PanelWork(
                _origin ?? MakeSyntheticDeskText(_text, DeskTextWay.Typed),
                _text,
                Store.Settings.Desk.Compares,
                question);
        }

        if (Work is { } activeWork)
        {
            if (!isNew && activeWork.CurrentAnswers?.IsAnswered == true)
            {
                Compare();
                NotifyChanged();
                return;
            }

            Ask(activeWork, isNew);
        }

        NotifyChanged();
    }

    private PanelWork.Question BuildQuestion(ActionChoice choice) =>
        new(choice, choice.TakesLanguage ? From : null, choice.TakesLanguage ? Target : null);

    private void Ask(PanelWork work, bool isNew)
    {
        PanelWork.Answers answers = work.Begin(Engine, keeps: !isNew);
        SubscribeAnswer(answers.Main);
        foreach (PanelAnswer other in answers.Others)
        {
            SubscribeAnswer(other);
        }

        if (work.CurrentQuestion.Choice.IsCheck)
        {
            var check = new CheckRun(Engine);
            SubscribeCheck(check);
            answers.Check = check;
            answers.Main.See(Engine, isCheck: true);
            _ = check.StartAsync(work.Text);
            FollowCheck(check, answers.Main, work);
        }
        else if (work.CurrentQuestion.Choice.Action is { } action)
        {
            BeginAnswer(answers.Main, action, work);
            Compare();
        }
    }

    private void BeginAnswer(PanelAnswer answer, WritingAction action, PanelWork work)
    {
        SubscribeAnswer(answer);
        answer.Stand(answer.SeenNow ?? work.Before(answer), AnswerLanguage);
        var options = new RunOptions(
            From: work.CurrentQuestion.From,
            To: work.CurrentQuestion.To,
            By: answer.Pick,
            IsFromPicture: work.Origin.Way == DeskTextWay.Picture);

        _ = answer.Run.StartAsync(action, work.Text, options);
        FollowAnswer(answer, work);
    }

    private void FollowAnswer(PanelAnswer answer, PanelWork work)
    {
        _ = Task.Run(async () =>
        {
            ActionRunPhase phase = await answer.WaitForEndAsync(Engine).ConfigureAwait(false);
            if (phase.Kind == ActionRunPhaseKind.Done)
            {
                RunOnUi(() =>
                {
                    Remember(work);
                    NotifyChanged();
                });
            }
            else if (phase.Kind == ActionRunPhaseKind.Failed &&
                     phase.Problem?.Kind == WritingProblemKind.EngineStarting)
            {
                do
                {
                    await Task.Delay(RetryPause).ConfigureAwait(false);
                }
                while (IsStartingAnswer(answer) && IsChanged);

                RunOnUi(() => RetryStart(answer));
            }
        });
    }

    private void FollowCheck(CheckRun check, PanelAnswer answer, PanelWork work)
    {
        _ = Task.Run(async () =>
        {
            while (true)
            {
                await WaitForCheckIdleAsync(check).ConfigureAwait(false);

                if (check.Problem?.Kind != WritingProblemKind.EngineStarting || answer.IsStopped)
                {
                    break;
                }

                await RunOnUiAsync(() =>
                {
                    answer.WaitForStart();
                    return true;
                }, fallback: false).ConfigureAwait(false);

                bool keepWaiting;
                do
                {
                    await Task.Delay(RetryPause).ConfigureAwait(false);
                    keepWaiting = await RunOnUiAsync(
                        () => answer.IsStarting && IsShown(answer) && IsChanged,
                        fallback: false).ConfigureAwait(false);
                }
                while (keepWaiting);

                bool canRetry = await RunOnUiAsync(() =>
                {
                    bool allowed = answer.IsStarting && IsShown(answer) && ChangeSince(answer) is null;
                    if (allowed)
                    {
                        _ = check.StartAsync(work.Text);
                    }
                    return allowed;
                }, fallback: false).ConfigureAwait(false);

                if (!canRetry) break;
            }

            RunOnUi(() =>
            {
                if (answer.IsStarting) answer.GiveUpStart();
                answer.KeepSource();
                if (check.IsComplete) Remember(work);
                NotifyChanged();
            });
        });
    }

    private static async Task WaitForCheckIdleAsync(CheckRun check)
    {
        if (!check.IsWorking) return;
        var tcs = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        void Handler()
        {
            if (!check.IsWorking) tcs.TrySetResult();
        }
        check.StateChanged += Handler;
        try
        {
            if (!check.IsWorking) tcs.TrySetResult();
            await tcs.Task.ConfigureAwait(false);
        }
        finally
        {
            check.StateChanged -= Handler;
        }
    }

    private bool IsStartingAnswer(PanelAnswer answer) =>
        answer.IsStarting &&
        answer.Run.Phase.Kind == ActionRunPhaseKind.Failed &&
        answer.Run.Phase.Problem?.Kind == WritingProblemKind.EngineStarting &&
        IsShown(answer);

    private void RetryStart(PanelAnswer answer)
    {
        if (!IsStartingAnswer(answer)) return;
        if (ChangeSince(answer) is null)
            Retry(answer);
        else
            answer.GiveUpStart();
    }

    public PanelChangeKind? ChangeSince(PanelAnswer answer)
    {
        if (IsChanged) return PanelChangeKind.Text;
        if (answer.IsStopped) return PanelChangeKind.Stopped;

        AnswerSource? now = Engine.SourceOf(answer.Pick);
        bool isSame = now?.Provider == answer.Source?.Provider && now?.Computer == answer.Source?.Computer;
        bool stillCompared = answer.Pick is null || Compared.Contains(answer.Pick);
        return isSame && stillCompared ? null : PanelChangeKind.Model;
    }

    private IEnumerable<PanelAnswer> ShownAnswers
    {
        get
        {
            if (!_isOpen || Work?.CurrentAnswers is not { } answers) yield break;
            yield return answers.Main;
            if (Compares)
            {
                foreach (PanelAnswer other in answers.Others)
                {
                    yield return other;
                }
            }
        }
    }

    private bool IsShown(PanelAnswer answer) => ShownAnswers.Any(a => ReferenceEquals(a, answer));

    public void Again(PanelAnswer answer)
    {
        if (IsChanged)
        {
            Start();
            return;
        }

        if (answer.Run.Problem?.Kind == WritingProblemKind.NeedsConsent)
        {
            foreach (PanelAnswer other in ShownAnswers.ToList())
            {
                if (!ReferenceEquals(other, answer) && other.Run.Problem == answer.Run.Problem)
                {
                    Retry(other);
                }
            }
        }

        Retry(answer);
    }

    private void Retry(PanelAnswer answer)
    {
        if (Work is not { } work || !IsShown(answer)) return;
        if (Speech?.Id == answer.Id) Silence();
        Outcome = null;
        answer.Stand(answer.SeenNow, AnswerLanguage);
        _ = answer.Run.AgainAsync();
        FollowAnswer(answer, work);
        NotifyChanged();
    }

    public void Again()
    {
        if (Work?.CurrentAnswers is not { } answers || IsChanged)
        {
            Start();
            return;
        }

        if (answers.Check is not null)
            Start(isNew: true);
        else
            Again(answers.Main);
    }

    public void Stop()
    {
        Work?.CurrentAnswers?.Stop();
        foreach (PanelAnswer answer in ShownAnswers)
        {
            answer.GiveUpStart(isStopped: true);
        }
        NotifyChanged();
    }

    public bool IsWorking => Work?.CurrentAnswers?.IsWorking == true;

    // -------------------------------------------------------------------------
    // Compare
    // -------------------------------------------------------------------------

    public bool Compares => Work?.Compares == true;

    public IReadOnlyList<EnginePick> Compared
    {
        get
        {
            AnswerSource? main = Engine.SourceOf(null);
            if (main is null) return [];

            bool hasComputer = main.Provider == Provider.Portato;
            var list = new List<EnginePick>();
            foreach (EnginePick pick in Store.Settings.Desk.ComparesWith.Take(3))
            {
                if (pick.Provider != Provider.Portato)
                {
                    if (Engine.SourceOf(pick) != main) list.Add(pick);
                }
                else if (!hasComputer)
                {
                    hasComputer = true;
                    list.Add(pick);
                }
            }
            return list;
        }
    }

    public void ToggleCompare()
    {
        if (Work is not { } work || IsChanged) return;
        work.Compares = !work.Compares;
        if (work.Compares)
        {
            Compare();
        }
        else if (work.CurrentAnswers is { } answers)
        {
            foreach (PanelAnswer other in answers.Others)
            {
                other.Run.Stop();
            }
        }
        NotifyChanged();
    }

    private void Compare()
    {
        if (!Compares || Work is not { } work || work.CurrentAnswers is not { } answers ||
            work.CurrentQuestion.Choice.Action is not { } action)
        {
            return;
        }

        IReadOnlyList<EnginePick> picks = Compared;
        answers.Others = picks.Select(pick =>
            answers.Others.FirstOrDefault(a => a.Pick == pick) ?? new PanelAnswer(pick, Engine)).ToList();

        foreach (PanelAnswer answer in answers.Others)
        {
            SubscribeAnswer(answer);
            if (answer.Run.Phase.Kind is ActionRunPhaseKind.Idle or ActionRunPhaseKind.Stopped || answer.IsStarting)
            {
                BeginAnswer(answer, action, work);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Languages
    // -------------------------------------------------------------------------

    public string Target =>
        To ?? Languages.Target(string.Empty, from: From ?? Detected, settings: Store.Settings);

    public void PickFrom(string? tag)
    {
        if (tag is not null && tag == Target)
        {
            To = From ?? Detected;
        }
        From = tag;
        UseLanguage(tag);
    }

    public void PickTo(string tag)
    {
        if (tag == From)
        {
            From = Target;
        }
        To = tag;
        UseLanguage(tag);
    }

    private void UseLanguage(string? tag)
    {
        if (!string.IsNullOrEmpty(tag))
        {
            Store.Update(s =>
            {
                var updated = s.Desk.RecentLanguages
                    .Where(t => t != tag)
                    .Prepend(tag)
                    .Take(6)
                    .ToList();
                return s with { Desk = s.Desk with { RecentLanguages = updated } };
            });
        }

        if (Work is not null && CanStart)
        {
            Start();
        }
        else
        {
            NotifyChanged();
        }
    }

    public bool CanSwap => !IsWorking && (From ?? Detected) is not null;

    public void Swap()
    {
        if (!CanSwap || (From ?? Detected) is not { } source) return;
        string oldTarget = Target;
        PanelAnswer? mainAnswer = IsChanged ? null : Work?.CurrentAnswers?.Main;

        if (mainAnswer is not null && mainAnswer.Run.Phase.Kind == ActionRunPhaseKind.Done)
        {
            _text = mainAnswer.Run.Answer;
            OnTextChanged();
        }

        From = oldTarget;
        To = source;

        if (CanStart && Work is not null)
        {
            Start();
        }
        else
        {
            NotifyChanged();
        }
    }

    // -------------------------------------------------------------------------
    // Copy & Replace
    // -------------------------------------------------------------------------

    public string? Copyable
    {
        get
        {
            if (Work?.CurrentAnswers is not { } answers || IsChanged) return null;
            if (answers.Check is { } check)
                return check.IsComplete || check.Corrections.Count > 0 ? check.Corrected : null;
            return answers.Main.CanCopy ? answers.Main.Run.Answer : null;
        }
    }

    public void Copy()
    {
        if (Copyable is { } text) Copy(text, PanelAnswer.MainId);
    }

    public void Copy(string text, string id)
    {
        Copies(text);
        CopiedId = id;
        NotifyChanged();

        _copyMarkCts?.Cancel();
        _copyMarkCts?.Dispose();
        var cts = new CancellationTokenSource();
        _copyMarkCts = cts;

        _ = Task.Run(async () =>
        {
            try
            {
                await Task.Delay(TimeSpan.FromMilliseconds(1600), cts.Token).ConfigureAwait(false);
                if (!cts.IsCancellationRequested)
                {
                    RunOnUi(() =>
                    {
                        if (!cts.IsCancellationRequested && CopiedId == id)
                        {
                            CopiedId = null;
                            NotifyChanged();
                        }
                    });
                }
            }
            catch (OperationCanceledException)
            {
            }
        });
    }

    public bool HasPlace =>
        Work?.Origin.IsEditable == true && Work.CurrentQuestion.Choice.IsReplacement;

    public bool LacksClipboard =>
        Work?.Origin.LacksClipboard == true && Work.CurrentQuestion.Choice.IsReplacement;

    public string? Replacement
    {
        get
        {
            if (!HasPlace || IsChanged || Work?.CurrentAnswers is not { } answers) return null;
            if (answers.Check is { } check)
                return check.IsComplete && check.Corrections.Count > 0 ? check.Corrected : null;
            return answers.Main.CanReplace ? answers.Main.Run.Answer : null;
        }
    }

    public void Replace()
    {
        if (Replacement is { } answer) Replace(answer);
    }

    public void Replace(string answer)
    {
        if (Work is not { } work || !HasPlace) return;
        Silence();
        Outcome = null;
        NotifyChanged();
        OnReplace?.Invoke(work.Origin, answer);
    }

    public void Replaced(DeskText text, ReplaceOutcome outcome)
    {
        if (Work is not null &&
            (ReferenceEquals(Work.Origin, text) ||
             (Work.Origin.SelectionId is not null && Work.Origin.SelectionId == text.SelectionId)))
        {
            Outcome = outcome;
            NotifyChanged();
        }
    }

    // -------------------------------------------------------------------------
    // Recent Texts (in-memory, up to 20)
    // -------------------------------------------------------------------------

    private void Remember(PanelWork work)
    {
        _recent.RemoveAll(w => ReferenceEquals(w, work));
        _recent.Insert(0, work);
        if (_recent.Count > MostRecent)
        {
            _recent.RemoveRange(MostRecent, _recent.Count - MostRecent);
        }
    }

    public void Show(PanelWork old)
    {
        Close();
        _isOpen = true;
        _origin = old.Origin;
        _text = old.Text;
        OnTextChanged();
        _pickedId = old.CurrentQuestion.Choice.Id;
        From = old.CurrentQuestion.From;
        To = null;
        if (old.CurrentQuestion.To != Target)
        {
            To = old.CurrentQuestion.To;
        }

        _isTextOpen = old.IsUnsent;
        if (old.IsUnsent)
        {
            _recent.RemoveAll(w => ReferenceEquals(w, old));
            Work = null;
            NotifyChanged();
            return;
        }

        Work = old;
        if (old.CurrentAnswers is { } answers)
        {
            SubscribeAnswer(answers.Main);
            foreach (PanelAnswer other in answers.Others) SubscribeAnswer(other);
            if (answers.Check is { } check) SubscribeCheck(check);
        }

        if (old.CurrentAnswers?.IsAnswered != true)
        {
            Start();
            return;
        }

        foreach (PanelAnswer answer in ShownAnswers)
        {
            if (answer.IsStarting) RetryStart(answer);
        }

        NotifyChanged();
    }

    public void ForgetRecent()
    {
        _recent.Clear();
        _page = PanelPageKind.Work;
        NotifyChanged();
    }

    // -------------------------------------------------------------------------
    // Voice / TTS
    // -------------------------------------------------------------------------

    public void Speak(string text, string? language, string id)
    {
        Speech = new PanelSpeech(id, text, language);
        Voice.Speak(text, language, id);
        NotifyChanged();
    }

    public void SpeakText() => Speak(_text, From ?? Detected, SourceId);

    public void Speak(PanelAnswer answer) => Speak(answer.Run.Answer, AnswerLanguage, answer.Id);

    public void SpeakWithSystem()
    {
        if (ResolveCurrentSpeech() is not { } s) return;
        Voice.Speak(s.Text, s.Language, s.Id, VoiceSource.System);
        NotifyChanged();
    }

    public void SpeakAgain()
    {
        if (ResolveCurrentSpeech() is not { } s) return;
        Voice.Speak(s.Text, s.Language, s.Id);
        NotifyChanged();
    }

    private PanelSpeech? ResolveCurrentSpeech()
    {
        if (Speech?.Id == SourceId)
        {
            Speech = new PanelSpeech(SourceId, _text, From ?? Detected);
        }
        return Speech;
    }

    public void Silence()
    {
        if (Speech is not null)
        {
            Voice.Stop();
            Speech = null;
            NotifyChanged();
        }
    }

    public VoiceProblem? ProblemOfVoice(string id) =>
        Speech?.Id == id ? Voice.LastError : null;

    public string? AnswerLanguage
    {
        get
        {
            if (Work?.CurrentQuestion is not { } q) return null;
            if (q.Choice.IsTranslation) return q.To;
            return q.Choice.IsReplacement ? Detected : null;
        }
    }

    // -------------------------------------------------------------------------
    // Text Size (-3..6 -> 12..27pt, default 15pt)
    // -------------------------------------------------------------------------

    public double TextSize => PointsOf(Store.Settings.Desk.TextSize);

    public static double PointsOf(int step)
    {
        int clamped = Math.Clamp(step, MinTextSizeStep, MaxTextSizeStep);
        return TextSizePoints[clamped - MinTextSizeStep];
    }

    public void Resize(int? delta)
    {
        int next = delta.HasValue ? Store.Settings.Desk.TextSize + delta.Value : 0;
        int clamped = Math.Clamp(next, MinTextSizeStep, MaxTextSizeStep);
        Store.Update(s => s with { Desk = s.Desk with { TextSize = clamped } });
    }

    // -------------------------------------------------------------------------
    // Subscriptions & Helpers
    // -------------------------------------------------------------------------

    private void SubscribeAnswer(PanelAnswer answer)
    {
        if (_subscribedAnswers.Add(answer))
        {
            answer.StateChanged += OnChildChanged;
        }
    }

    private void SubscribeCheck(CheckRun check)
    {
        if (_subscribedChecks.Add(check))
        {
            check.StateChanged += OnChildChanged;
        }
    }

    private void OnChildChanged() => RunOnUi(NotifyChanged);
    private void OnStoreChanged(WritingSettings _) => RunOnUi(NotifyChanged);
    private void OnVoiceChanged(VoiceEvent _) => RunOnUi(NotifyChanged);

    private void NotifyChanged() => StateChanged?.Invoke();

    private void RunOnUi(Action action)
    {
        if (_dispatcher is not null && !_dispatcher.HasThreadAccess)
            _dispatcher.TryEnqueue(() => action());
        else
            action();
    }

    private Task<T> RunOnUiAsync<T>(Func<T> func, T fallback = default!)
    {
        if (_dispatcher is null || _dispatcher.HasThreadAccess)
        {
            return Task.FromResult(func());
        }

        var tcs = new TaskCompletionSource<T>(TaskCreationOptions.RunContinuationsAsynchronously);
        bool enqueued = _dispatcher.TryEnqueue(() =>
        {
            try
            {
                tcs.TrySetResult(func());
            }
            catch (Exception ex)
            {
                tcs.TrySetException(ex);
            }
        });
        if (!enqueued)
        {
            tcs.TrySetResult(fallback);
        }
        return tcs.Task;
    }

    public static DeskText MakeSyntheticDeskText(string text, DeskTextWay way = DeskTextWay.Typed) =>
        new(
            Text: text,
            Source: new SourceApp(string.Empty, string.Empty, string.Empty, 0, 0),
            SelectionRect: null,
            Pointer: new PointF(0, 0),
            IsEditable: false,
            IsWeb: false,
            NeedsCompletion: false,
            SelectionId: Guid.NewGuid().ToString("N"),
            LacksClipboard: false,
            Way: way);

    private static void CopyToClipboard(string text)
    {
        try
        {
            var pkg = new DataPackage();
            pkg.SetText(text);
            Clipboard.SetContent(pkg);
            Clipboard.Flush();
        }
        catch
        {
            // Ignore clipboard contention cleanly.
        }
    }

    public void Dispose()
    {
        Store.Changed -= OnStoreChanged;
        Voice.Changed -= OnVoiceChanged;
        foreach (PanelAnswer a in _subscribedAnswers) a.StateChanged -= OnChildChanged;
        foreach (CheckRun c in _subscribedChecks) c.StateChanged -= OnChildChanged;
        _subscribedAnswers.Clear();
        _subscribedChecks.Clear();
        CancelReading();
        _copyMarkCts?.Cancel();
        _copyMarkCts?.Dispose();
        _copyMarkCts = null;
    }
}
