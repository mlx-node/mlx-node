using System.Diagnostics;
using System.Runtime.InteropServices;
using LegatoCore.Model;
using LegatoDesk.Native;

namespace LegatoDesk;

/// <summary>
/// Reads and replaces text selections across Windows applications using Windows UI Automation (UIA)
/// and safe <see cref="ClipboardGuard"/> + <see cref="KeyPress"/> fallback for Chromium/Electron/custom apps.
/// </summary>
public sealed class WinSelection : ISelectionSource, IDisposable
{
    private const int UiaTimeoutMs = 1500;
    private const int FocusWaitMs = 500;
    private static readonly TimeSpan LastCopyTtl = TimeSpan.FromSeconds(120);

    private static readonly HashSet<string> WebAppExecutableIds = new(StringComparer.OrdinalIgnoreCase)
    {
        "chrome.exe",
        "msedge.exe",
        "brave.exe",
        "firefox.exe",
        "opera.exe",
        "vivaldi.exe",
        "arc.exe",
        "waterfox.exe",
        "librewolf.exe",
        "zen.exe",
        "code.exe",
        "code - insiders.exe",
        "cursor.exe",
        "windsurf.exe",
        "electron.exe",
        "obsidian.exe",
        "slack.exe",
        "discord.exe",
        "notion.exe",
        "teams.exe",
        "ms-teams.exe",
        "spotify.exe",
        "whatsapp.exe",
        "linear.exe",
        "figma.exe",
        "postman.exe",
        "msedgewebview2.exe"
    };

    private static readonly HashSet<string> WebFrameworkIds = new(StringComparer.OrdinalIgnoreCase)
    {
        "Chrome",
        "Edge",
        "Gecko",
        "InternetExplorer"
    };

    private enum UiaReadStatus
    {
        Selection,
        Nothing,
        Secure,
        TooLong,
        Silent
    }

    private sealed record UiaSnapshot(
        UiaReadStatus Status,
        string Text = "",
        RectF? Bounds = null,
        nint MonitorHandle = 0,
        bool IsEditable = false,
        bool IsWeb = false,
        bool IsWholeValueField = false,
        int[]? RuntimeId = null,
        nint NativeWindowHandle = 0);

    private sealed record StoredOrigin(
        string SelectionId,
        SourceApp Source,
        string Text,
        bool IsEditable,
        bool IsWeb,
        bool IsWholeValueField,
        int[]? RuntimeId,
        bool IsWhole);

    private sealed record LastCopyRecord(
        SourceApp Source,
        uint ClipboardSequence,
        string? CachedText,
        DateTimeOffset RecordedAt);

    private readonly ClipboardGuard _clipboard;
    private readonly int _ownPid = Environment.ProcessId;
    private readonly object _originLock = new();
    private readonly List<StoredOrigin> _origins = [];
    private LastCopyRecord? _lastCopy;
    private HashSet<string> _excluded = new(StringComparer.OrdinalIgnoreCase);

    public IReadOnlySet<string> Excluded => Volatile.Read(ref _excluded);
    public Func<bool>? IsOwnWindowFocused { get; set; }
    public Func<Task>? PrepareTargetFocusAsync { get; set; }

    public WinSelection(ClipboardGuard clipboard)
    {
        _clipboard = clipboard;
    }

    public void SetExcluded(IEnumerable<string> ids)
    {
        ArgumentNullException.ThrowIfNull(ids);
        var next = new HashSet<string>(ids, StringComparer.OrdinalIgnoreCase);
        Interlocked.Exchange(ref _excluded, next);
    }

    public bool IsExcluded(string? id) =>
        !string.IsNullOrEmpty(id) && Volatile.Read(ref _excluded).Contains(id);

    public bool TryWriteTextIfUnchanged(string text, uint expectedSequence) =>
        _clipboard.TryWriteTextIfUnchanged(text, expectedSequence);

    public SourceApp? GetForegroundApp()
    {
        var hwnd = Win32.GetForegroundWindow();
        if (hwnd == 0) return null;

        _ = Win32.GetWindowThreadProcessId(hwnd, out var pid);
        if (pid == 0) return null;

        var exePath = Win32.GetProcessExecutablePath((int)pid) ?? "";
        var id = string.IsNullOrEmpty(exePath) ? $"pid-{pid}" : AppListService.NormalizeAppId(exePath);
        var name = string.IsNullOrEmpty(exePath)
            ? Win32.GetWindowTitle(hwnd)
            : AppListService.GetFriendlyAppName(exePath, Win32.GetWindowTitle(hwnd));

        return new SourceApp(id, string.IsNullOrWhiteSpace(name) ? id : name, exePath, (int)pid, hwnd);
    }

    public void RecordUserCopy(SourceApp app, uint clipboardSequence, string? text = null)
    {
        lock (_originLock)
        {
            _lastCopy = new LastCopyRecord(app, clipboardSequence, text, DateTimeOffset.UtcNow);
        }
    }

    // -----------------------------------------------------------------------
    // Read & Complete
    // -----------------------------------------------------------------------

    public async Task<DeskText> ReadAsync(bool isAsked, CancellationToken cancellationToken = default)
    {
        var app = GetForegroundApp() ?? throw SelectionProblem.NoAnswer().ToException();
        if (app.ProcessId == _ownPid)
            throw SelectionProblem.NothingSelected().ToException();
        if (IsExcluded(app.Id))
            throw SelectionProblem.Excluded(app).ToException();

        var pointer = GetPointer();
        var snapshot = await QueryUiaWithTimeoutAsync(app, cancellationToken).ConfigureAwait(false);

        switch (snapshot.Status)
        {
            case UiaReadStatus.Secure:
                throw SelectionProblem.Secure().ToException();

            case UiaReadStatus.TooLong:
                throw SelectionProblem.TooLong().ToException();

            case UiaReadStatus.Selection:
            {
                var selectionId = Guid.NewGuid().ToString("N");
                var isWeb = snapshot.IsWeb;
                // Passive watch returns UIA text for web apps and marks NeedsCompletion = true;
                // shortcut (isAsked = true) completes immediately via safe Ctrl+C to preserve line breaks.
                var deskText = new DeskText(
                    Text: snapshot.Text,
                    Source: app,
                    SelectionRect: snapshot.Bounds,
                    Pointer: pointer,
                    IsEditable: snapshot.IsEditable && !isWeb,
                    IsWeb: isWeb,
                    NeedsCompletion: isWeb,
                    SelectionId: selectionId,
                    MonitorHandle: snapshot.MonitorHandle);

                RememberOrigin(new StoredOrigin(
                    SelectionId: selectionId,
                    Source: app,
                    Text: snapshot.Text,
                    IsEditable: snapshot.IsEditable,
                    IsWeb: isWeb,
                    IsWholeValueField: snapshot.IsWholeValueField,
                    RuntimeId: snapshot.RuntimeId,
                    IsWhole: !isWeb));

                return isAsked && isWeb
                    ? await CompleteFromSnapshotAsync(deskText, snapshot, cancellationToken).ConfigureAwait(false)
                    : deskText;
            }

            case UiaReadStatus.Nothing:
            case UiaReadStatus.Silent:
            default:
            {
                if (!isAsked)
                    throw SelectionProblem.NothingSelected().ToException();

                var copied = await CopyFromAppAsync(app, expectedSelection: null, expectedRuntimeId: null, cancellationToken)
                    .ConfigureAwait(false);
                if (copied is not null)
                {
                    return new DeskText(
                        Text: copied,
                        Source: app,
                        SelectionRect: null,
                        Pointer: pointer,
                        IsEditable: false,
                        IsWeb: IsKnownWebApp(app),
                        NeedsCompletion: false,
                        SelectionId: null,
                        Way: DeskTextWay.Selection);
                }

                var fallback = await TryReadLastCopyAsync(app, pointer, cancellationToken).ConfigureAwait(false);
                if (fallback is not null)
                    return fallback;

                throw (snapshot.Status == UiaReadStatus.Silent
                    ? SelectionProblem.NoAnswer(app)
                    : SelectionProblem.NothingSelected()).ToException();
            }
        }
    }

    public async Task<DeskText> CompleteAsync(DeskText text, CancellationToken cancellationToken = default)
    {
        if (!text.NeedsCompletion || string.IsNullOrEmpty(text.SelectionId))
            return text;

        var origin = FindOrigin(text.SelectionId);
        if (origin is null || origin.IsWhole || IsExcluded(text.Source.Id))
            return text;

        var now = await QueryUiaWithTimeoutAsync(text.Source, cancellationToken).ConfigureAwait(false);
        if (now.Status != UiaReadStatus.Selection || !IsStillSameSelection(now, origin))
            return text;

        return await CompleteFromSnapshotAsync(text, now, cancellationToken).ConfigureAwait(false);
    }

    public async Task<DeskText> PlaceAsync(DeskText text, CancellationToken cancellationToken = default)
    {
        if (IsExcluded(text.Source.Id) || text.Source.ProcessId == _ownPid)
            return text;

        var now = await QueryUiaWithTimeoutAsync(text.Source, cancellationToken).ConfigureAwait(false);
        if (now.Status != UiaReadStatus.Selection || !ClipboardGuard.HasSameSigns(now.Text, text.Text))
            return text;

        var selectionId = text.SelectionId ?? Guid.NewGuid().ToString("N");
        var placed = text with
        {
            Text = now.IsWeb ? text.Text : now.Text,
            SelectionRect = now.Bounds ?? text.SelectionRect,
            IsEditable = now.IsEditable,
            IsWeb = now.IsWeb,
            NeedsCompletion = false,
            SelectionId = selectionId,
            MonitorHandle = now.MonitorHandle != 0 ? now.MonitorHandle : text.MonitorHandle
        };

        RememberOrigin(new StoredOrigin(
            SelectionId: selectionId,
            Source: text.Source,
            Text: now.Text,
            IsEditable: now.IsEditable,
            IsWeb: now.IsWeb,
            IsWholeValueField: now.IsWholeValueField,
            RuntimeId: now.RuntimeId,
            IsWhole: true));

        return placed;
    }

    private async Task<DeskText> CompleteFromSnapshotAsync(
        DeskText text,
        UiaSnapshot snapshot,
        CancellationToken ct)
    {
        string? copied;
        try
        {
            copied = await CopyFromAppAsync(text.Source, snapshot.Text, snapshot.RuntimeId, ct).ConfigureAwait(false);
        }
        catch (SelectionProblemException ex) when (ex.Problem.Kind == SelectionProblemKind.ClipboardNotSaved)
        {
            return text with { LacksClipboard = snapshot.IsEditable, NeedsCompletion = false };
        }

        if (copied is null)
            return text with { NeedsCompletion = false };

        var completed = text with
        {
            Text = copied,
            IsEditable = snapshot.IsEditable,
            NeedsCompletion = false
        };

        if (!string.IsNullOrEmpty(completed.SelectionId))
        {
            RememberOrigin(new StoredOrigin(
                SelectionId: completed.SelectionId,
                Source: text.Source,
                Text: snapshot.Text,
                IsEditable: snapshot.IsEditable,
                IsWeb: snapshot.IsWeb,
                IsWholeValueField: snapshot.IsWholeValueField,
                RuntimeId: snapshot.RuntimeId,
                IsWhole: true));
        }

        return completed;
    }

    private async Task<string?> CopyFromAppAsync(
        SourceApp app,
        string? expectedSelection,
        int[]? expectedRuntimeId,
        CancellationToken ct)
    {
        var result = await _clipboard.CopyAsync(
            isReady: async () =>
            {
                if (!IsAppReadyForInput(app)) return false;
                if (expectedSelection is not null)
                {
                    var check = await QueryUiaWithTimeoutAsync(app, ct).ConfigureAwait(false);
                    if (check.Status != UiaReadStatus.Selection
                        || check.Text != expectedSelection
                        || !RuntimeIdsEqual(check.RuntimeId, expectedRuntimeId))
                        return false;
                }
                return true;
            },
            sendCopy: KeyPress.SendCopy,
            expectedSelection: expectedSelection,
            ct: ct).ConfigureAwait(false);

        if (result.Outcome == ClipboardCopyOutcome.NotSaved)
            throw SelectionProblem.ClipboardNotSaved().ToException();

        if (result.Outcome != ClipboardCopyOutcome.Text || string.IsNullOrWhiteSpace(result.Text))
            return null;

        if (result.Text.Length > DeskLimits.Characters)
            throw SelectionProblem.TooLong().ToException();

        return result.Text;
    }

    private async Task<DeskText?> TryReadLastCopyAsync(SourceApp app, PointF pointer, CancellationToken ct)
    {
        LastCopyRecord? record;
        lock (_originLock) record = _lastCopy;

        if (record is null
            || record.Source.ProcessId != app.ProcessId
            || record.ClipboardSequence != ClipboardGuard.SequenceNumber
            || DateTimeOffset.UtcNow - record.RecordedAt > LastCopyTtl)
            return null;

        var text = record.CachedText ?? await _clipboard.ReadTextAsync(ct).ConfigureAwait(false);
        if (string.IsNullOrWhiteSpace(text) || text.Length > DeskLimits.Characters)
            return null;

        return new DeskText(
            Text: text,
            Source: app,
            SelectionRect: null,
            Pointer: pointer,
            IsEditable: false,
            IsWeb: false,
            NeedsCompletion: false,
            SelectionId: null,
            Way: DeskTextWay.Copied);
    }

    // -----------------------------------------------------------------------
    // Replace
    // -----------------------------------------------------------------------

    public async Task<ReplaceOutcome> ReplaceAsync(
        DeskText target,
        string replacement,
        CancellationToken cancellationToken = default)
    {
        if (!target.IsEditable || IsExcluded(target.Source.Id) || target.Source.ProcessId == _ownPid)
            return ReplaceOutcome.Refused;

        var newText = KeepingEdges(target.Text, replacement);
        if (newText == target.Text)
            return ReplaceOutcome.Replaced;

        var origin = !string.IsNullOrEmpty(target.SelectionId) ? FindOrigin(target.SelectionId) : null;
        if (origin is null)
            return ReplaceOutcome.Changed;

        // Try direct UIA ValuePattern ONLY when whole-field single-line non-web editable.
        if (!origin.IsWeb
            && origin.IsWholeValueField
            && !target.Text.Contains('\n')
            && !newText.Contains('\n'))
        {
            var direct = await TryDirectValueReplaceAsync(target.Source, origin, newText, cancellationToken)
                .ConfigureAwait(false);
            if (direct is not null)
                return direct.Value;
        }

        // Hide Legato panel and return focus cleanly to the target window.
        if (PrepareTargetFocusAsync is not null)
        {
            try { await PrepareTargetFocusAsync().ConfigureAwait(false); }
            catch { }
        }

        if (!await BringWindowToFrontAsync(target.Source, cancellationToken).ConfigureAwait(false))
            return ReplaceOutcome.Changed;

        // Wait up to FocusWaitMs for the target app to restore its focused selection.
        var deadline = Environment.TickCount64 + FocusWaitMs;
        UiaSnapshot? verified = null;
        while (true)
        {
            var snap = await QueryUiaWithTimeoutAsync(target.Source, cancellationToken).ConfigureAwait(false);
            if (snap.Status == UiaReadStatus.Selection && IsStillSameSelection(snap, origin))
            {
                if (!snap.IsEditable) return ReplaceOutcome.Refused;
                verified = snap;
                break;
            }
            if (snap.Status == UiaReadStatus.Secure) return ReplaceOutcome.Refused;
            if (snap.Status == UiaReadStatus.TooLong) return ReplaceOutcome.Changed;
            if (Environment.TickCount64 >= deadline) return ReplaceOutcome.Changed;

            await Task.Delay(25, cancellationToken).ConfigureAwait(false);
        }

        // Paste ONCE via ClipboardGuard (never retries paste!).
        var pasted = await _clipboard.PasteAsync(
            text: newText,
            isReady: async () =>
            {
                if (!IsAppReadyForInput(target.Source)) return false;
                var check = await QueryUiaWithTimeoutAsync(target.Source, cancellationToken).ConfigureAwait(false);
                return check.Status == UiaReadStatus.Selection && IsStillSameSelection(check, origin);
            },
            look: async () => await ReadbackPasteStateAsync(target.Source, verified, newText).ConfigureAwait(false),
            sendPaste: KeyPress.SendPaste,
            ct: cancellationToken).ConfigureAwait(false);

        return pasted switch
        {
            ClipboardPasteOutcome.Arrived => ReplaceOutcome.Replaced,
            ClipboardPasteOutcome.Sent => ReplaceOutcome.Pasted,
            ClipboardPasteOutcome.NotReady => ReplaceOutcome.Changed,
            ClipboardPasteOutcome.NotSaved => ReplaceOutcome.ClipboardNotSaved,
            _ => ReplaceOutcome.Pasted
        };
    }

    /// <summary>
    /// Preserves leading and trailing whitespace/line breaks from <paramref name="oldText"/> around <paramref name="newText"/>.
    /// Exact port of <c>FieldWriter.keepingEdges(of:in:)</c>.
    /// </summary>
    public static string KeepingEdges(string oldText, string newText)
    {
        var headLen = 0;
        while (headLen < oldText.Length && char.IsWhiteSpace(oldText[headLen])) headLen++;
        if (headLen >= oldText.Length) return newText;

        var tailStart = oldText.Length;
        while (tailStart > headLen && char.IsWhiteSpace(oldText[tailStart - 1])) tailStart--;

        var middle = newText.Trim();
        if (middle.Length == 0) return newText;

        return oldText[..headLen] + middle + oldText[tailStart..];
    }

    private async Task<ReplaceOutcome?> TryDirectValueReplaceAsync(
        SourceApp app,
        StoredOrigin origin,
        string newText,
        CancellationToken ct)
    {
        return await RunUiaWithTimeoutAsync<ReplaceOutcome?>(
            () =>
            {
                IUIAutomation? uia = null;
                IUIAutomationElement? focused = null;
                IUIAutomationValuePattern? valuePattern = null;
                try
                {
                    uia = (IUIAutomation)new CUIAutomationClass();
                    focused = uia.GetFocusedElement();
                    if (focused is null || focused.CurrentProcessId != app.ProcessId)
                        return null;
                    if (focused.CurrentIsPassword != 0)
                        return ReplaceOutcome.Refused;
                    if (!RuntimeIdsEqual(focused.GetRuntimeId(), origin.RuntimeId))
                        return null;

                    valuePattern = focused.GetCurrentPattern(UiaConstants.UIA_ValuePatternId) as IUIAutomationValuePattern;
                    if (valuePattern is null || valuePattern.CurrentIsReadOnly != 0)
                        return null;

                    var currentVal = valuePattern.CurrentValue ?? "";
                    if (NormalizeLineEndings(currentVal) != NormalizeLineEndings(origin.Text))
                        return null;

                    valuePattern.SetValue(newText);

                    // Verify readback.
                    for (var i = 0; i < 10; i++)
                    {
                        if (i > 0) Thread.Sleep(20);
                        var after = valuePattern.CurrentValue ?? "";
                        if (NormalizeLineEndings(after) == NormalizeLineEndings(newText))
                            return ReplaceOutcome.Replaced;
                    }
                    // If still old, fall back to paste.
                    return NormalizeLineEndings(valuePattern.CurrentValue ?? "") == NormalizeLineEndings(origin.Text)
                        ? null
                        : ReplaceOutcome.Pasted;
                }
                catch
                {
                    return null;
                }
                finally
                {
                    ComHelpers.SafeRelease(valuePattern);
                    ComHelpers.SafeRelease(focused);
                    ComHelpers.SafeRelease(uia);
                }
            },
            fallback: null,
            timeoutMs: UiaTimeoutMs,
            ct).ConfigureAwait(false);
    }

    private async Task<PasteReadbackState> ReadbackPasteStateAsync(
        SourceApp app,
        UiaSnapshot before,
        string newText)
    {
        return await RunUiaWithTimeoutAsync(
            () =>
            {
                IUIAutomation? uia = null;
                IUIAutomationElement? focused = null;
                IUIAutomationTextPattern? textPattern = null;
                IUIAutomationTextRangeArray? selArray = null;
                IUIAutomationTextRange? firstRange = null;
                IUIAutomationValuePattern? valuePattern = null;
                try
                {
                    uia = (IUIAutomation)new CUIAutomationClass();
                    focused = uia.GetFocusedElement();
                    if (focused is null || focused.CurrentProcessId != app.ProcessId)
                        return PasteReadbackState.Unknown;

                    // Check if old selection is still intact.
                    textPattern = focused.GetCurrentPattern(UiaConstants.UIA_TextPatternId) as IUIAutomationTextPattern;
                    if (textPattern is not null)
                    {
                        selArray = textPattern.GetSelection();
                        if (selArray is not null && selArray.Length > 0)
                        {
                            firstRange = selArray.GetElement(0);
                            var selText = firstRange?.GetText(DeskLimits.Characters + 1) ?? "";
                            if (selText == before.Text && RuntimeIdsEqual(focused.GetRuntimeId(), before.RuntimeId))
                                return PasteReadbackState.Old;
                        }

                        // Check if full document/field contains new text when small.
                        if (before.IsWholeValueField)
                        {
                            var docRange = textPattern.DocumentRange;
                            try
                            {
                                var docText = docRange?.GetText(DeskLimits.Characters + 1);
                                if (docText is not null && NormalizeLineEndings(docText) == NormalizeLineEndings(newText))
                                    return PasteReadbackState.New;
                            }
                            finally
                            {
                                ComHelpers.SafeRelease(docRange);
                            }
                        }
                    }

                    valuePattern = focused.GetCurrentPattern(UiaConstants.UIA_ValuePatternId) as IUIAutomationValuePattern;
                    if (valuePattern is not null)
                    {
                        var val = valuePattern.CurrentValue;
                        if (val is not null)
                        {
                            var normVal = NormalizeLineEndings(val);
                            var normNew = NormalizeLineEndings(newText);
                            if (normVal == normNew || (normNew.Length >= 8 && normVal.Contains(normNew, StringComparison.Ordinal)))
                                return PasteReadbackState.New;
                        }
                    }

                    return PasteReadbackState.Unknown;
                }
                catch
                {
                    return PasteReadbackState.Unknown;
                }
                finally
                {
                    ComHelpers.SafeRelease(valuePattern);
                    ComHelpers.SafeRelease(firstRange);
                    ComHelpers.SafeRelease(selArray);
                    ComHelpers.SafeRelease(textPattern);
                    ComHelpers.SafeRelease(focused);
                    ComHelpers.SafeRelease(uia);
                }
            },
            fallback: PasteReadbackState.Silent,
            timeoutMs: UiaTimeoutMs,
            CancellationToken.None).ConfigureAwait(false);
    }

    // -----------------------------------------------------------------------
    // UIA Query Engine (runs off UI thread with strict timeout)
    // -----------------------------------------------------------------------

    private Task<UiaSnapshot> QueryUiaWithTimeoutAsync(SourceApp app, CancellationToken ct) =>
        RunUiaWithTimeoutAsync(
            () => QueryUiaCore(app),
            fallback: new UiaSnapshot(UiaReadStatus.Silent),
            timeoutMs: UiaTimeoutMs,
            ct);

    private static UiaSnapshot QueryUiaCore(SourceApp app)
    {
        IUIAutomation? uia = null;
        IUIAutomationElement? focused = null;
        IUIAutomationTextPattern? textPattern = null;
        IUIAutomationTextRangeArray? ranges = null;
        IUIAutomationTextRange? firstRange = null;
        IUIAutomationValuePattern? valuePattern = null;

        try
        {
            uia = (IUIAutomation)new CUIAutomationClass();
            focused = uia.GetFocusedElement();
            if (focused is null)
                return new UiaSnapshot(UiaReadStatus.Nothing);

            if (focused.CurrentIsPassword != 0)
                return new UiaSnapshot(UiaReadStatus.Secure);

            var focusedPid = focused.CurrentProcessId;
            if (focusedPid != 0 && focusedPid != app.ProcessId)
                return new UiaSnapshot(UiaReadStatus.Nothing);

            var runtimeId = focused.GetRuntimeId();
            var controlType = focused.CurrentControlType;
            var frameworkId = focused.CurrentFrameworkId ?? "";
            var className = focused.CurrentClassName ?? "";
            var isEnabled = focused.CurrentIsEnabled != 0;
            var nativeHwnd = focused.CurrentNativeWindowHandle;

            var isWeb = IsKnownWebApp(app)
                || WebFrameworkIds.Contains(frameworkId)
                || className.Contains("Chrome_RenderWidgetHostHWND", StringComparison.OrdinalIgnoreCase)
                || className.Contains("MozillaCompositorWindowClass", StringComparison.OrdinalIgnoreCase);

            valuePattern = focused.GetCurrentPattern(UiaConstants.UIA_ValuePatternId) as IUIAutomationValuePattern;
            var valueEditable = valuePattern is not null && valuePattern.CurrentIsReadOnly == 0 && isEnabled;

            textPattern = focused.GetCurrentPattern(UiaConstants.UIA_TextPatternId) as IUIAutomationTextPattern;
            if (textPattern is not null)
            {
                ranges = textPattern.GetSelection();
                if (ranges is not null && ranges.Length > 0)
                {
                    firstRange = ranges.GetElement(0);
                    if (firstRange is not null)
                    {
                        var text = firstRange.GetText(DeskLimits.Characters + 1) ?? "";
                        if (text.Length > DeskLimits.Characters)
                            return new UiaSnapshot(UiaReadStatus.TooLong);

                        if (!string.IsNullOrWhiteSpace(text))
                        {
                            var (bounds, monitorHandle) = MergeBoundingRects(firstRange.GetBoundingRectangles());
                            var isEditable = DetermineTextEditable(firstRange, controlType, valueEditable, isEnabled);
                            var isWholeField = valuePattern is not null
                                && NormalizeLineEndings(valuePattern.CurrentValue ?? "") == NormalizeLineEndings(text);

                            return new UiaSnapshot(
                                Status: UiaReadStatus.Selection,
                                Text: text,
                                Bounds: bounds,
                                MonitorHandle: monitorHandle,
                                IsEditable: isEditable,
                                IsWeb: isWeb,
                                IsWholeValueField: isWholeField,
                                RuntimeId: runtimeId,
                                NativeWindowHandle: nativeHwnd);
                        }
                    }
                }
            }

            return new UiaSnapshot(UiaReadStatus.Nothing);
        }
        catch (COMException)
        {
            return new UiaSnapshot(UiaReadStatus.Silent);
        }
        catch
        {
            return new UiaSnapshot(UiaReadStatus.Nothing);
        }
        finally
        {
            ComHelpers.SafeRelease(valuePattern);
            ComHelpers.SafeRelease(firstRange);
            ComHelpers.SafeRelease(ranges);
            ComHelpers.SafeRelease(textPattern);
            ComHelpers.SafeRelease(focused);
            ComHelpers.SafeRelease(uia);
        }
    }

    private static bool DetermineTextEditable(
        IUIAutomationTextRange range,
        int controlType,
        bool valueEditable,
        bool isEnabled)
    {
        if (!isEnabled) return false;
        if (valueEditable) return true;

        try
        {
            var roAttr = range.GetAttributeValue(UiaConstants.UIA_IsReadOnlyAttributeId);
            if (roAttr is bool isReadOnly)
                return !isReadOnly;
        }
        catch
        {
            // Attribute not supported by this provider.
        }

        return controlType is UiaConstants.UIA_EditControlTypeId or UiaConstants.UIA_ComboBoxControlTypeId;
    }

    private static (RectF? Bounds, nint MonitorHandle) MergeBoundingRects(double[]? raw)
    {
        if (raw is null || raw.Length < 4) return (null, 0);

        var minX = double.MaxValue;
        var minY = double.MaxValue;
        var maxX = double.MinValue;
        var maxY = double.MinValue;
        var valid = false;

        for (var i = 0; i + 3 < raw.Length; i += 4)
        {
            var x = raw[i];
            var y = raw[i + 1];
            var w = raw[i + 2];
            var h = raw[i + 3];
            if (!double.IsFinite(x) || !double.IsFinite(y) || !double.IsFinite(w) || !double.IsFinite(h))
                continue;
            if (w <= 0 || h <= 0) continue;

            if (x < minX) minX = x;
            if (y < minY) minY = y;
            if (x + w > maxX) maxX = x + w;
            if (y + h > maxY) maxY = y + h;
            valid = true;
        }

        if (!valid) return (null, 0);
        var (dip, hMon) = ScreenCapture.PhysicalRectToDipWithMonitor(minX, minY, maxX - minX, maxY - minY);
        return (dip, hMon);
    }

    private static Task<T> RunUiaWithTimeoutAsync<T>(Func<T> work, T fallback, int timeoutMs, CancellationToken ct)
    {
        var tcs = new TaskCompletionSource<T>(TaskCreationOptions.RunContinuationsAsynchronously);

        var thread = new Thread(() =>
        {
            try
            {
                tcs.TrySetResult(work());
            }
            catch
            {
                tcs.TrySetResult(fallback);
            }
        })
        {
            IsBackground = true,
            Name = "LegatoDesk.UiaQuery"
        };
        // MTA is recommended by Microsoft for UI Automation clients to avoid cross-apartment deadlocks.
        thread.SetApartmentState(ApartmentState.MTA);
        thread.Start();

        _ = Task.Delay(timeoutMs, ct).ContinueWith(
            _ => tcs.TrySetResult(fallback),
            CancellationToken.None,
            TaskContinuationOptions.ExecuteSynchronously,
            TaskScheduler.Default);

        return tcs.Task;
    }

    // -----------------------------------------------------------------------
    // Focus & Origin Helpers
    // -----------------------------------------------------------------------

    private async Task<bool> BringWindowToFrontAsync(SourceApp app, CancellationToken ct)
    {
        if (IsAppReadyForInput(app)) return true;

        var hwnd = app.WindowHandle;
        if (hwnd == 0 || !Win32.IsWindow(hwnd))
            return false;

        if (Win32.IsIconic(hwnd))
            Win32.ShowWindow(hwnd, Win32.SW_RESTORE);

        Win32.AllowSetForegroundWindow(app.ProcessId);

        var fgHwnd = Win32.GetForegroundWindow();
        var fgTid = fgHwnd != 0 ? Win32.GetWindowThreadProcessId(fgHwnd, out _) : 0;
        var targetTid = Win32.GetWindowThreadProcessId(hwnd, out _);
        var myTid = Win32.GetCurrentThreadId();

        var attachedFg = false;
        var attachedTarget = false;
        try
        {
            if (fgTid != 0 && fgTid != myTid)
                attachedFg = Win32.AttachThreadInput(myTid, fgTid, true);
            if (targetTid != 0 && targetTid != myTid && targetTid != fgTid)
                attachedTarget = Win32.AttachThreadInput(myTid, targetTid, true);

            Win32.BringWindowToTop(hwnd);
            Win32.SetForegroundWindow(hwnd);
        }
        finally
        {
            if (attachedTarget) Win32.AttachThreadInput(myTid, targetTid, false);
            if (attachedFg) Win32.AttachThreadInput(myTid, fgTid, false);
        }

        var deadline = Environment.TickCount64 + FocusWaitMs;
        while (!IsAppReadyForInput(app))
        {
            if (Environment.TickCount64 >= deadline) return false;
            await Task.Delay(25, ct).ConfigureAwait(false);
        }
        return true;
    }

    private bool IsAppReadyForInput(SourceApp app)
    {
        if (IsOwnWindowFocused?.Invoke() == true) return false;
        var fg = GetForegroundApp();
        return fg is not null && fg.ProcessId == app.ProcessId;
    }

    private void RememberOrigin(StoredOrigin origin)
    {
        lock (_originLock)
        {
            _origins.RemoveAll(o => o.SelectionId == origin.SelectionId);
            _origins.Add(origin);
            if (_origins.Count > 32)
                _origins.RemoveAt(0);
        }
    }

    private StoredOrigin? FindOrigin(string selectionId)
    {
        lock (_originLock)
        {
            for (var i = _origins.Count - 1; i >= 0; i--)
            {
                if (_origins[i].SelectionId == selectionId)
                    return _origins[i];
            }
            return null;
        }
    }

    private static bool IsStillSameSelection(UiaSnapshot now, StoredOrigin origin) =>
        now.Text == origin.Text && RuntimeIdsEqual(now.RuntimeId, origin.RuntimeId);

    private static bool RuntimeIdsEqual(int[]? a, int[]? b)
    {
        if (a is null && b is null) return true;
        if (a is null || b is null || a.Length != b.Length) return false;
        for (var i = 0; i < a.Length; i++)
        {
            if (a[i] != b[i]) return false;
        }
        return true;
    }

    private static bool IsKnownWebApp(SourceApp app) =>
        WebAppExecutableIds.Contains(app.Id);

    private static string NormalizeLineEndings(string s) =>
        s.Replace("\r\n", "\n", StringComparison.Ordinal).Replace('\r', '\n');

    private static PointF GetPointer() => ScreenCapture.GetCursorPositionDip();

    public void Dispose()
    {
        lock (_originLock) _origins.Clear();
    }
}
