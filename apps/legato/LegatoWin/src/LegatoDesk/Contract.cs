using LegatoCore.Check;
using LegatoCore.Model;
using LegatoCore.Store;

namespace LegatoDesk;

public static class DeskLimits
{
    public const int Characters = 20_000;
}

public enum DeskTextWay
{
    Selection,
    Copied,
    Service,
    Picture,
    Typed
}

/// <summary>An application window on Windows that text came from.</summary>
public sealed record SourceApp(
    string Id,
    string Name,
    string ExecutablePath,
    int ProcessId,
    nint WindowHandle)
{
    public static SourceApp Preview { get; } = new(
        Id: "letters.exe",
        Name: "Letters",
        ExecutablePath: @"C:\Program Files\Letters\Letters.exe",
        ProcessId: 0,
        WindowHandle: 0);
}

/// <summary>Text captured from another app, along with geometry and editing metadata.</summary>
public sealed record DeskText(
    string Text,
    SourceApp Source,
    RectF? SelectionRect,
    PointF Pointer,
    bool IsEditable,
    bool IsWeb,
    bool NeedsCompletion,
    string? SelectionId,
    bool LacksClipboard = false,
    DeskTextWay Way = DeskTextWay.Selection,
    nint MonitorHandle = 0)
{
    public static DeskText Preview { get; } = new(
        Text: "Bring a warm coat, because the wind is strong on the upper deck.",
        Source: SourceApp.Preview,
        SelectionRect: new RectF(420, 520, 380, 20),
        Pointer: new PointF(610, 530),
        IsEditable: true,
        IsWeb: false,
        NeedsCompletion: false,
        SelectionId: "preview-1",
        LacksClipboard: false,
        Way: DeskTextWay.Selection);
}

public sealed record SelectionProblem(SelectionProblemKind Kind, SourceApp? Source = null)
{
    public static SelectionProblem NoAccess(SourceApp? source = null) => new(SelectionProblemKind.NoAccess, source);
    public static SelectionProblem Excluded(SourceApp source) => new(SelectionProblemKind.Excluded, source);
    public static SelectionProblem Secure() => new(SelectionProblemKind.Secure);
    public static SelectionProblem NothingSelected() => new(SelectionProblemKind.NothingSelected);
    public static SelectionProblem TooLong() => new(SelectionProblemKind.TooLong);
    public static SelectionProblem NoAnswer(SourceApp? source = null) => new(SelectionProblemKind.NoAnswer, source);
    public static SelectionProblem ClipboardNotSaved() => new(SelectionProblemKind.ClipboardNotSaved);

    public SelectionProblemException ToException() => new(this);
}

public sealed class SelectionProblemException : Exception
{
    public SelectionProblem Problem { get; }

    public SelectionProblemException(SelectionProblem problem)
        : base(problem.Kind.ToString())
    {
        Problem = problem;
    }
}

public sealed class ShortcutProblemException : Exception
{
    public ShortcutProblem Problem { get; }

    public ShortcutProblemException(ShortcutProblem problem)
        : base(problem.Kind.ToString())
    {
        Problem = problem;
    }
}

public enum PictureProblemKind
{
    NoAccess,
    NoText,
    NotAPicture,
    Failed
}

public sealed class PictureProblemException : Exception
{
    public PictureProblemKind Kind { get; }

    public PictureProblemException(PictureProblemKind kind, string? message = null)
        : base(message ?? kind.ToString())
    {
        Kind = kind;
    }
}

/// <summary>Physical & logical bounds of an active Windows display monitor.</summary>
public sealed record MonitorInfo(
    nint Handle,
    string DeviceName,
    RectF Bounds,
    RectF WorkArea,
    double DpiScale,
    bool IsPrimary);

/// <summary>Captured physical-pixel image of a Windows monitor or cropped region.</summary>
public sealed record ScreenCaptureResult(
    byte[] BgraPixels,
    int Width,
    int Height,
    RectF MonitorBounds,
    double DpiScale,
    nint MonitorHandle);

public enum VoiceState
{
    Idle,
    Loading,
    Speaking
}

public enum VoiceProblemKind
{
    Model,
    NoVoice
}

public sealed record VoiceProblem(
    VoiceProblemKind Kind,
    WritingProblem? WritingProblem = null,
    string? LanguageTag = null)
{
    public static VoiceProblem Model(WritingProblem problem) => new(VoiceProblemKind.Model, WritingProblem: problem);
    public static VoiceProblem NoVoice(string languageTag) => new(VoiceProblemKind.NoVoice, LanguageTag: languageTag);
}

public sealed record VoiceEvent(
    VoiceState State,
    string? UtteranceId = null,
    TextRange? WordRange = null,
    VoiceProblem? Error = null);

public sealed record SystemVoiceInfo(
    string Id,
    string Name,
    string LanguageTag,
    bool IsNeural);

public sealed record SystemVoiceChoice(
    IReadOnlyList<SystemVoiceInfo> Voices,
    SystemVoiceInfo? Standard);

public sealed record AppIcon(
    byte[] BgraPixels,
    byte[] PngBytes,
    int Width,
    int Height);

public sealed record InstalledAppInfo(
    string Id,
    string Name,
    string ExecutablePath,
    bool IsRunning,
    byte[]? IconPng = null);

public enum PortatoState
{
    Missing,
    Closed,
    EngineOff,
    Ready
}

public sealed record PortatoStatus(
    PortatoState State,
    string? RemoteName = null,
    string? ExecutablePath = null)
{
    public static PortatoStatus Missing() => new(PortatoState.Missing);
    public static PortatoStatus Closed(string? executablePath = null) => new(PortatoState.Closed, ExecutablePath: executablePath);
    public static PortatoStatus EngineOff(string? executablePath = null) => new(PortatoState.EngineOff, ExecutablePath: executablePath);
    public static PortatoStatus Ready(string? remoteName = null, string? executablePath = null) =>
        new(PortatoState.Ready, RemoteName: remoteName, ExecutablePath: executablePath);
}

public enum StartupState
{
    Off,
    On,
    DisabledByUser
}

// ---------------------------------------------------------------------------
// Platform Service Interfaces
// ---------------------------------------------------------------------------

public interface ISelectionSource
{
    /// <summary>Snapshot of normalized executable IDs (e.g. "keepass.exe") where Legato does not read or replace text.</summary>
    IReadOnlySet<string> Excluded { get; }

    /// <summary>Atomically replaces the excluded executable ID set.</summary>
    void SetExcluded(IEnumerable<string> ids);

    /// <summary>Thread-safely checks whether <paramref name="id"/> is excluded.</summary>
    bool IsExcluded(string? id);

    /// <summary>Optional callback telling the selection layer when Legato's own window owns keyboard focus.</summary>
    Func<bool>? IsOwnWindowFocused { get; set; }

    /// <summary>Optional callback to hide Legato's floating panel before focusing a target app to paste.</summary>
    Func<Task>? PrepareTargetFocusAsync { get; set; }

    /// <summary>Reads the selection of the foreground application.</summary>
    Task<DeskText> ReadAsync(bool isAsked, CancellationToken cancellationToken = default);

    /// <summary>Completes a passive web selection via safe Ctrl+C with clipboard backup/restore.</summary>
    Task<DeskText> CompleteAsync(DeskText text, CancellationToken cancellationToken = default);

    /// <summary>Replaces <paramref name="target"/> in its originating app with <paramref name="replacement"/>.</summary>
    Task<ReplaceOutcome> ReplaceAsync(DeskText target, string replacement, CancellationToken cancellationToken = default);

    /// <summary>Enriches a copied/service text with its current UIA frame and editability if still selected.</summary>
    Task<DeskText> PlaceAsync(DeskText text, CancellationToken cancellationToken = default);

    /// <summary>Gets metadata for the current foreground application window.</summary>
    SourceApp? GetForegroundApp();

    /// <summary>Records a user-initiated copy for fallback reading within the 120s TTL.</summary>
    void RecordUserCopy(SourceApp app, uint clipboardSequence, string? text = null);

    /// <summary>Atomically writes <paramref name="text"/> to the clipboard only if its sequence number still matches <paramref name="expectedSequence"/>.</summary>
    bool TryWriteTextIfUnchanged(string text, uint expectedSequence);
}

public interface IShortcutKeys : IDisposable
{
    event Action<ShortcutName>? HotkeyPressed;

    /// <summary>Registers or clears a global hotkey. Returns null on success, or a <see cref="ShortcutProblem"/> on conflict/error.</summary>
    ShortcutProblem? Set(KeyShortcut? keys, ShortcutName name, Action? action = null);

    /// <summary>Temporarily unregisters active hotkeys while the user is recording a new shortcut.</summary>
    void Suppress(bool suppressed);

    void ClearAll();
}

public interface IScreenText
{
    IReadOnlyList<MonitorInfo> GetMonitors();
    Task<IReadOnlyList<ScreenCaptureResult>> CaptureAllDisplaysAsync(CancellationToken cancellationToken = default);
    Task<ScreenCaptureResult?> CaptureDisplayAsync(nint monitorHandle, CancellationToken cancellationToken = default);
    ScreenCaptureResult Crop(ScreenCaptureResult source, RectF region);
    Task<string> RecognizeAsync(ScreenCaptureResult capture, CancellationToken cancellationToken = default);
    Task<string> RecognizeFileAsync(string filePath, CancellationToken cancellationToken = default);
    Task<string> RecognizeEncodedImageAsync(byte[] imageBytes, CancellationToken cancellationToken = default);
}

public interface IVoiceController : IDisposable
{
    VoiceState State { get; }
    string? SpeakingId { get; }
    TextRange? CurrentWord { get; }
    VoiceProblem? LastError { get; }

    event Action<VoiceEvent>? Changed;

    void Speak(string text, string? language, string utteranceId, VoiceSource? sourceOverride = null);
    void Stop();

    Task<IReadOnlyList<SystemVoiceInfo>> GetSystemVoicesAsync(CancellationToken cancellationToken = default);
    Task<IReadOnlyDictionary<string, SystemVoiceChoice>> GetVoiceChoicesAsync(
        IEnumerable<string> languageTags,
        CancellationToken cancellationToken = default);
}

public interface IStartupService
{
    bool StartedAtLogin { get; }
    StartupState GetState();
    bool SetEnabled(bool enabled);
    void OpenStartupSettings();
}

public interface IAppListService
{
    Task<IReadOnlyList<InstalledAppInfo>> GetRunningAppsAsync(CancellationToken cancellationToken = default);
    Task<IReadOnlyList<InstalledAppInfo>> GetInstalledAppsAsync(CancellationToken cancellationToken = default);
    Task<IReadOnlyList<InstalledAppInfo>> GetAllAppsAsync(CancellationToken cancellationToken = default);
    Task<AppIcon?> ExtractIconAsync(string executablePath, int size = 32, CancellationToken cancellationToken = default);
}

public interface IPortatoLauncher
{
    PortatoStatus GetStatus();
    string? FindExecutable();
    bool IsRunning();
    bool Launch(bool activate = false);
}

public interface ISelectionWatcher : IDisposable
{
    event Action<DeskText, long>? SelectionDetected;
    event Action? SelectionDismissed;

    bool IsWatching { get; }
    long ReadGeneration { get; }
    void Start(ISelectionSource selectionSource);
    void Stop();
    void CancelPendingRead();
    bool TryAcceptRead(long generation, DeskText text);

    IReadOnlyList<MonitorInfo> GetMonitors();
    MonitorInfo? MonitorAt(PointF point);
}

public interface IDoubleCopyWatcher : IDisposable
{
    event Action<DeskText>? DoubleCopyDetected;

    bool IsEnabled { get; set; }
    void Start();
    void Stop();
}

/// <summary>Bundle of all Windows platform services consumed by the WinUI 3 shell.</summary>
public sealed class DeskParts : IDisposable
{
    public ISelectionSource Selection { get; }
    public IShortcutKeys Shortcuts { get; }
    public IScreenText ScreenText { get; }
    public IVoiceController Voice { get; }
    public IStartupService Startup { get; }
    public IAppListService AppList { get; }
    public IPortatoLauncher Portato { get; }
    public ISelectionWatcher SelectionWatcher { get; }
    public IDoubleCopyWatcher DoubleCopyWatcher { get; }
    public ISecretVault Secrets { get; }
    public ISpellChecker SpellChecker { get; }

    public DeskParts(
        ISelectionSource selection,
        IShortcutKeys shortcuts,
        IScreenText screenText,
        IVoiceController voice,
        IStartupService startup,
        IAppListService appList,
        IPortatoLauncher portato,
        ISelectionWatcher selectionWatcher,
        IDoubleCopyWatcher doubleCopyWatcher,
        ISecretVault secrets,
        ISpellChecker spellChecker)
    {
        Selection = selection;
        Shortcuts = shortcuts;
        ScreenText = screenText;
        Voice = voice;
        Startup = startup;
        AppList = appList;
        Portato = portato;
        SelectionWatcher = selectionWatcher;
        DoubleCopyWatcher = doubleCopyWatcher;
        Secrets = secrets;
        SpellChecker = spellChecker;
    }

    public void Dispose()
    {
        SelectionWatcher.Dispose();
        DoubleCopyWatcher.Dispose();
        Shortcuts.Dispose();
        Voice.Dispose();
        if (Selection is IDisposable disposableSelection) disposableSelection.Dispose();
        if (SpellChecker is IDisposable disposableSpell) disposableSpell.Dispose();
    }
}

// ---------------------------------------------------------------------------
// Preview / Testing Fakes
// ---------------------------------------------------------------------------

public static class PreviewDeskParts
{
    public static DeskParts Create()
    {
        var selection = new PreviewSelectionSource();
        var shortcuts = new PreviewShortcutKeys();
        var screen = new PreviewScreenText();
        var voice = new PreviewVoiceController();
        var startup = new PreviewStartupService();
        var apps = new PreviewAppListService();
        var portato = new PreviewPortatoLauncher();
        var watcher = new PreviewSelectionWatcher();
        var doubleCopy = new PreviewDoubleCopyWatcher();
        var secrets = new MemorySecretVault();
        var spell = NoSpellChecker.Instance;

        return new DeskParts(
            selection, shortcuts, screen, voice, startup, apps, portato, watcher, doubleCopy, secrets, spell);
    }
}

public sealed class PreviewSelectionSource : ISelectionSource
{
    private HashSet<string> _excluded = new(StringComparer.OrdinalIgnoreCase);

    public IReadOnlySet<string> Excluded => Volatile.Read(ref _excluded);
    public Func<bool>? IsOwnWindowFocused { get; set; }
    public Func<Task>? PrepareTargetFocusAsync { get; set; }

    public DeskText Answer { get; set; } = DeskText.Preview;
    public SelectionProblem? ReadProblem { get; set; }
    public ReplaceOutcome ReplaceResult { get; set; } = ReplaceOutcome.Replaced;
    public bool WriteTextIfUnchangedResult { get; set; } = true;

    public void SetExcluded(IEnumerable<string> ids)
    {
        ArgumentNullException.ThrowIfNull(ids);
        var next = new HashSet<string>(ids, StringComparer.OrdinalIgnoreCase);
        Interlocked.Exchange(ref _excluded, next);
    }

    public bool IsExcluded(string? id) =>
        !string.IsNullOrEmpty(id) && Volatile.Read(ref _excluded).Contains(id);

    public Task<DeskText> ReadAsync(bool isAsked, CancellationToken cancellationToken = default)
    {
        if (ReadProblem is not null) throw ReadProblem.ToException();
        return Task.FromResult(Answer);
    }

    public Task<DeskText> CompleteAsync(DeskText text, CancellationToken cancellationToken = default) =>
        Task.FromResult(text with { NeedsCompletion = false });

    public Task<ReplaceOutcome> ReplaceAsync(DeskText target, string replacement, CancellationToken cancellationToken = default) =>
        Task.FromResult(ReplaceResult);

    public Task<DeskText> PlaceAsync(DeskText text, CancellationToken cancellationToken = default) =>
        Task.FromResult(text);

    public SourceApp? GetForegroundApp() => Answer.Source;

    public void RecordUserCopy(SourceApp app, uint clipboardSequence, string? text = null) { }

    public bool TryWriteTextIfUnchanged(string text, uint expectedSequence) => WriteTextIfUnchangedResult;
}

public sealed class PreviewShortcutKeys : IShortcutKeys
{
    public event Action<ShortcutName>? HotkeyPressed;
    public ShortcutProblem? Problem { get; set; }
    public bool IsSuppressed { get; private set; }

    public ShortcutProblem? Set(KeyShortcut? keys, ShortcutName name, Action? action = null) =>
        keys is not null ? Problem : null;

    public void Suppress(bool suppressed) => IsSuppressed = suppressed;
    public void ClearAll() { }
    public void SimulatePress(ShortcutName name) => HotkeyPressed?.Invoke(name);
    public void Dispose() { }
}

public sealed class PreviewScreenText : IScreenText
{
    public string RecognizedText { get; set; } = "Mind the step\nThe upper deck closes at 21:00";

    public IReadOnlyList<MonitorInfo> GetMonitors() =>
    [
        new MonitorInfo(1, @"\\.\DISPLAY1", new RectF(0, 0, 1920, 1080), new RectF(0, 0, 1920, 1040), 1.0, true)
    ];

    public Task<IReadOnlyList<ScreenCaptureResult>> CaptureAllDisplaysAsync(CancellationToken cancellationToken = default)
    {
        var w = 320;
        var h = 180;
        var buf = new byte[w * h * 4];
        for (var i = 0; i < buf.Length; i += 4)
        {
            buf[i] = 224;
            buf[i + 1] = 214;
            buf[i + 2] = 199;
            buf[i + 3] = 255;
        }
        IReadOnlyList<ScreenCaptureResult> result =
        [
            new ScreenCaptureResult(buf, w, h, new RectF(0, 0, 1920, 1080), 1.0, 1)
        ];
        return Task.FromResult(result);
    }

    public async Task<ScreenCaptureResult?> CaptureDisplayAsync(nint monitorHandle, CancellationToken cancellationToken = default) =>
        (await CaptureAllDisplaysAsync(cancellationToken)).FirstOrDefault();

    public ScreenCaptureResult Crop(ScreenCaptureResult source, RectF region) => source;

    public Task<string> RecognizeAsync(ScreenCaptureResult capture, CancellationToken cancellationToken = default) =>
        Task.FromResult(RecognizedText);

    public Task<string> RecognizeFileAsync(string filePath, CancellationToken cancellationToken = default) =>
        Task.FromResult(RecognizedText);

    public Task<string> RecognizeEncodedImageAsync(byte[] imageBytes, CancellationToken cancellationToken = default) =>
        Task.FromResult(RecognizedText);
}

public sealed class PreviewVoiceController : IVoiceController
{
    private CancellationTokenSource? _cts;

    public VoiceState State { get; private set; } = VoiceState.Idle;
    public string? SpeakingId { get; private set; }
    public TextRange? CurrentWord { get; private set; }
    public VoiceProblem? LastError { get; set; }
    public TimeSpan WordPace { get; set; } = TimeSpan.FromMilliseconds(280);

    public event Action<VoiceEvent>? Changed;

    public void Speak(string text, string? language, string utteranceId, VoiceSource? sourceOverride = null)
    {
        var same = SpeakingId == utteranceId;
        Stop();
        if (same || string.IsNullOrWhiteSpace(text)) return;
        if (LastError is not null && sourceOverride is null)
        {
            Changed?.Invoke(new VoiceEvent(VoiceState.Idle, utteranceId, null, LastError));
            return;
        }
        LastError = null;
        SpeakingId = utteranceId;
        State = VoiceState.Loading;
        Changed?.Invoke(new VoiceEvent(State, utteranceId));

        var cts = new CancellationTokenSource();
        _cts = cts;
        _ = RunPreviewAsync(text, utteranceId, cts.Token);
    }

    private async Task RunPreviewAsync(string text, string utteranceId, CancellationToken ct)
    {
        try
        {
            await Task.Delay(WordPace, ct);
            var pos = 0;
            while (pos < text.Length && !ct.IsCancellationRequested)
            {
                while (pos < text.Length && char.IsWhiteSpace(text[pos])) pos++;
                if (pos >= text.Length) break;
                var start = pos;
                while (pos < text.Length && !char.IsWhiteSpace(text[pos])) pos++;
                State = VoiceState.Speaking;
                CurrentWord = new TextRange(start, pos - start);
                Changed?.Invoke(new VoiceEvent(State, utteranceId, CurrentWord));
                await Task.Delay(WordPace, ct);
            }
            if (!ct.IsCancellationRequested) Stop();
        }
        catch (OperationCanceledException)
        {
        }
    }

    public void Stop()
    {
        _cts?.Cancel();
        _cts?.Dispose();
        _cts = null;
        if (State == VoiceState.Idle && SpeakingId is null && CurrentWord is null) return;
        State = VoiceState.Idle;
        SpeakingId = null;
        CurrentWord = null;
        Changed?.Invoke(new VoiceEvent(VoiceState.Idle));
    }

    public Task<IReadOnlyList<SystemVoiceInfo>> GetSystemVoicesAsync(CancellationToken cancellationToken = default)
    {
        IReadOnlyList<SystemVoiceInfo> voices =
        [
            new SystemVoiceInfo("preview-en-us", "Microsoft Aria (Preview)", "en-US", true),
            new SystemVoiceInfo("preview-en-gb", "Microsoft Sonia (Preview)", "en-GB", true)
        ];
        return Task.FromResult(voices);
    }

    public async Task<IReadOnlyDictionary<string, SystemVoiceChoice>> GetVoiceChoicesAsync(
        IEnumerable<string> languageTags,
        CancellationToken cancellationToken = default)
    {
        var voices = await GetSystemVoicesAsync(cancellationToken);
        var map = new Dictionary<string, SystemVoiceChoice>(StringComparer.OrdinalIgnoreCase);
        foreach (var tag in languageTags)
            map[tag] = new SystemVoiceChoice(voices, voices.FirstOrDefault());
        return map;
    }

    public void Dispose() => Stop();
}

public sealed class PreviewStartupService : IStartupService
{
    private bool _enabled;
    public bool StartedAtLogin => false;
    public StartupState GetState() => _enabled ? StartupState.On : StartupState.Off;
    public bool SetEnabled(bool enabled) { _enabled = enabled; return true; }
    public void OpenStartupSettings() { }
}

public sealed class PreviewAppListService : IAppListService
{
    private static readonly InstalledAppInfo[] SampleApps =
    [
        new("notepad.exe", "Notepad", @"C:\Windows\System32\notepad.exe", true),
        new("msedge.exe", "Microsoft Edge", @"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", true),
        new("code.exe", "Visual Studio Code", @"C:\Users\User\AppData\Local\Programs\Microsoft VS Code\Code.exe", false)
    ];

    public Task<IReadOnlyList<InstalledAppInfo>> GetRunningAppsAsync(CancellationToken cancellationToken = default) =>
        Task.FromResult<IReadOnlyList<InstalledAppInfo>>(SampleApps.Where(a => a.IsRunning).ToArray());

    public Task<IReadOnlyList<InstalledAppInfo>> GetInstalledAppsAsync(CancellationToken cancellationToken = default) =>
        Task.FromResult<IReadOnlyList<InstalledAppInfo>>(SampleApps);

    public Task<IReadOnlyList<InstalledAppInfo>> GetAllAppsAsync(CancellationToken cancellationToken = default) =>
        Task.FromResult<IReadOnlyList<InstalledAppInfo>>(SampleApps);

    public Task<AppIcon?> ExtractIconAsync(string executablePath, int size = 32, CancellationToken cancellationToken = default) =>
        Task.FromResult<AppIcon?>(null);
}

public sealed class PreviewPortatoLauncher : IPortatoLauncher
{
    public PortatoStatus Status { get; set; } = PortatoStatus.Ready();
    public PortatoStatus GetStatus() => Status;
    public string? FindExecutable() => @"C:\Users\User\AppData\Local\Programs\Portato\Portato.exe";
    public bool IsRunning() => Status.State is PortatoState.Ready or PortatoState.EngineOff;
    public bool Launch(bool activate = false) => true;
}

public sealed class PreviewSelectionWatcher : ISelectionWatcher
{
    public event Action<DeskText, long>? SelectionDetected;
    public event Action? SelectionDismissed;
    public bool IsWatching { get; private set; }
    public long ReadGeneration => _generation;
    private long _generation;

    public void Start(ISelectionSource selectionSource) => IsWatching = true;
    public void Stop() => IsWatching = false;
    public void CancelPendingRead() => Interlocked.Increment(ref _generation);
    public bool TryAcceptRead(long generation, DeskText text) => IsWatching && _generation == generation;
    public void SimulateSelection(DeskText text) => SelectionDetected?.Invoke(text, _generation);
    public void SimulateDismiss() => SelectionDismissed?.Invoke();

    public IReadOnlyList<MonitorInfo> GetMonitors() =>
        [new MonitorInfo(1, @"\\.\DISPLAY1", new RectF(0, 0, 1920, 1080), new RectF(0, 0, 1920, 1040), 1.0, true)];

    public MonitorInfo? MonitorAt(PointF point) => GetMonitors()[0];
    public void Dispose() => Stop();
}

public sealed class PreviewDoubleCopyWatcher : IDoubleCopyWatcher
{
    public event Action<DeskText>? DoubleCopyDetected;
    public bool IsEnabled { get; set; }
    public void Start() { }
    public void Stop() { }
    public void SimulateDoubleCopy(DeskText text) => DoubleCopyDetected?.Invoke(text);
    public void Dispose() { }
}
