using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using LegatoCore.Model;
using LegatoDesk.Native;

namespace LegatoDesk;

/// <summary>
/// Tracks user <c>Ctrl+C</c> copies via a low-level keyboard hook and <c>WM_CLIPBOARDUPDATE</c> listener.
/// Records single copies into <see cref="ISelectionSource"/> for fallback reading (120s TTL), and detects
/// double <c>Ctrl+C</c> within 500ms (with ≥ 60ms gap and verified clipboard sequence change), firing
/// <see cref="DoubleCopyDetected"/> after a 350ms settle when <see cref="IsEnabled"/> is true.
/// </summary>
public sealed class DoubleCopyWatcher : IDoubleCopyWatcher
{
    private const long WindowMs = 500;
    private const long MinGapMs = 60;
    private const int SettleMs = 350;

    private readonly ClipboardGuard _clipboard;
    private readonly ISelectionSource _selection;
    private readonly Win32.WndProcDelegate _wndProcDelegate;
    private readonly Win32.LowLevelHookProc _kbHookDelegate;
    private readonly object _stateLock = new();
    private readonly object _updateLock = new();
    private readonly ConcurrentQueue<(uint Seq, long NowMs)> _pendingUpdates = new();

    private Thread? _thread;
    private uint _threadId;
    private bool _running;
    private bool _disposed;

    private int _drainingUpdates;
    private long _lastCtrlCKeyMs;
    private int _lastCtrlCPid;
    private long _firstCopyMs;
    private uint _lastObservedSeq;
    private int _lastClipboardUses;
    private CancellationTokenSource? _settleCts;

    public event Action<DeskText>? DoubleCopyDetected;

    public bool IsEnabled { get; set; }

    public DoubleCopyWatcher(ClipboardGuard clipboard, ISelectionSource selection)
    {
        _clipboard = clipboard;
        _selection = selection;
        _wndProcDelegate = WndProc;
        _kbHookDelegate = KeyboardHookProc;
    }

    public void Start()
    {
        lock (_stateLock)
        {
            if (_running || _disposed) return;

            lock (_updateLock)
            {
                while (_pendingUpdates.TryDequeue(out _)) { }
                _lastObservedSeq = ClipboardGuard.SequenceNumber;
                _lastClipboardUses = _clipboard.Uses;
                _firstCopyMs = 0;
            }
            Interlocked.Exchange(ref _lastCtrlCKeyMs, 0);
            Volatile.Write(ref _running, true);

            using var ready = new ManualResetEventSlim(false);
            uint startedTid = 0;

            var thread = new Thread(() => RunLoop(ready, tid => Volatile.Write(ref startedTid, tid)))
            {
                IsBackground = true,
                Name = "LegatoDesk.DoubleCopyWatcher"
            };
            thread.SetApartmentState(ApartmentState.STA);
            _thread = thread;
            thread.Start();

            ready.Wait(TimeSpan.FromSeconds(5));
            _threadId = Volatile.Read(ref startedTid);
        }
    }

    public void Stop()
    {
        uint tid;
        Thread? thread;
        lock (_stateLock)
        {
            if (!_running) return;
            Volatile.Write(ref _running, false);
            tid = _threadId;
            thread = _thread;
            _thread = null;
            _threadId = 0;
        }

        CancelSettle();
        while (_pendingUpdates.TryDequeue(out _)) { }
        if (tid != 0)
            Win32.PostThreadMessageW(tid, Win32.WM_QUIT, 0, 0);
        thread?.Join(TimeSpan.FromSeconds(2));
    }

    private void RunLoop(ManualResetEventSlim ready, Action<uint> onThreadId)
    {
        var className = $"LegatoDoubleCopy_{Guid.NewGuid():N}";
        var hInstance = Win32.GetModuleHandleW(null);
        nint hwnd = 0;
        nint kbHook = 0;
        ushort atom = 0;
        var readySignaled = false;

        try
        {
            var tid = Win32.GetCurrentThreadId();
            // Force Win32 message queue creation before signaling ready so PostThreadMessageW(WM_QUIT) is never dropped.
            _ = Win32.PeekMessageW(out _, 0, 0, 0, Win32.PM_NOREMOVE);

            var wc = new Win32.WNDCLASSEXW
            {
                cbSize = (uint)Marshal.SizeOf<Win32.WNDCLASSEXW>(),
                lpfnWndProc = Marshal.GetFunctionPointerForDelegate(_wndProcDelegate),
                hInstance = hInstance,
                lpszClassName = className
            };

            atom = Win32.RegisterClassExW(ref wc);
            if (atom != 0)
            {
                hwnd = Win32.CreateWindowExW(
                    0, className, "LegatoDoubleCopy", 0,
                    0, 0, 0, 0,
                    Win32.HWND_MESSAGE, 0, hInstance, 0);
            }

            if (hwnd != 0)
                Win32.AddClipboardFormatListener(hwnd);

            kbHook = Win32.SetWindowsHookExW(Win32.WH_KEYBOARD_LL, _kbHookDelegate, hInstance, 0);

            onThreadId(tid);
            readySignaled = true;
            try { ready.Set(); } catch (ObjectDisposedException) { }

            while (Win32.GetMessageW(out var msg, 0, 0, 0) > 0)
            {
                Win32.TranslateMessage(ref msg);
                Win32.DispatchMessageW(ref msg);
            }
        }
        finally
        {
            if (!readySignaled)
            {
                try { ready.Set(); } catch (ObjectDisposedException) { }
            }
            if (kbHook != 0)
                Win32.UnhookWindowsHookEx(kbHook);
            if (hwnd != 0)
            {
                Win32.RemoveClipboardFormatListener(hwnd);
                Win32.DestroyWindow(hwnd);
            }
            if (atom != 0)
                Win32.UnregisterClassW(className, hInstance);
        }
    }

    private nint KeyboardHookProc(int nCode, nuint wParam, nint lParam)
    {
        if (nCode >= 0 && (wParam == Win32.WM_KEYDOWN || wParam == Win32.WM_SYSKEYDOWN))
        {
            var kb = Marshal.PtrToStructure<Win32.KBDLLHOOKSTRUCT>(lParam);
            if (!KeyPress.IsSynthetic(kb.dwExtraInfo)
                && kb.vkCode == Win32.VK_C
                && Win32.IsKeyDown(Win32.VK_CONTROL)
                && !Win32.IsKeyDown(Win32.VK_MENU)
                && !Win32.IsKeyDown(Win32.VK_SHIFT)
                && !Win32.IsKeyDown(Win32.VK_LWIN)
                && !Win32.IsKeyDown(Win32.VK_RWIN))
            {
                var fgHwnd = Win32.GetForegroundWindow();
                uint fgPid = 0;
                if (fgHwnd != 0) _ = Win32.GetWindowThreadProcessId(fgHwnd, out fgPid);
                Volatile.Write(ref _lastCtrlCPid, (int)fgPid);
                var now = Environment.TickCount64;
                Interlocked.Exchange(ref _lastCtrlCKeyMs, now);
            }
        }
        return Win32.CallNextHookEx(0, nCode, wParam, lParam);
    }

    private nint WndProc(nint hWnd, uint msg, nuint wParam, nint lParam)
    {
        if (msg == Win32.WM_CLIPBOARDUPDATE)
        {
            var seq = ClipboardGuard.SequenceNumber;
            var now = Environment.TickCount64;
            _pendingUpdates.Enqueue((seq, now));
            if (Interlocked.CompareExchange(ref _drainingUpdates, 1, 0) == 0)
                Task.Run(DrainClipboardUpdates);
            return 0;
        }
        return Win32.DefWindowProcW(hWnd, msg, wParam, lParam);
    }

    private void DrainClipboardUpdates()
    {
        try
        {
            while (true)
            {
                lock (_updateLock)
                {
                    while (_pendingUpdates.TryDequeue(out var item))
                    {
                        if (!Volatile.Read(ref _running))
                            continue;
                        HandleClipboardUpdateLocked(item.Seq, item.NowMs);
                    }
                }

                Interlocked.Exchange(ref _drainingUpdates, 0);
                if (_pendingUpdates.IsEmpty || Interlocked.CompareExchange(ref _drainingUpdates, 1, 0) != 0)
                    return;
            }
        }
        catch
        {
            Interlocked.Exchange(ref _drainingUpdates, 0);
        }
    }

    private void HandleClipboardUpdateLocked(uint seq, long nowMs)
    {
        // Ignore Legato's own clipboard operations.
        var currentUses = _clipboard.Uses;
        if (_clipboard.IsTaken || currentUses != _lastClipboardUses)
        {
            _lastClipboardUses = currentUses;
            _lastObservedSeq = seq;
            _firstCopyMs = 0;
            return;
        }

        if (seq == _lastObservedSeq)
            return;
        _lastObservedSeq = seq;

        // Any newer clipboard change invalidates a pending delayed double-copy emit (even from an excluded app).
        CancelSettle();

        var app = _selection.GetForegroundApp();
        if (app is null
            || app.ProcessId == Environment.ProcessId
            || _selection.IsExcluded(app.Id)
            || (_selection.IsOwnWindowFocused?.Invoke() == true))
        {
            _firstCopyMs = 0;
            return;
        }

        // Only attribute clipboard updates to an explicit user Ctrl+C press in the same foreground process within SettleMs,
        // and reject updates whose clipboard owner belongs to an excluded or unresolvable process.
        var lastKeyMs = Interlocked.Read(ref _lastCtrlCKeyMs);
        var lastKeyPid = Volatile.Read(ref _lastCtrlCPid);
        if (lastKeyMs == 0 || nowMs - lastKeyMs > SettleMs || (lastKeyPid != 0 && lastKeyPid != app.ProcessId))
            return;

        var ownerHwnd = Win32.GetClipboardOwner();
        if (ownerHwnd != 0)
        {
            _ = Win32.GetWindowThreadProcessId(ownerHwnd, out var ownerPid);
            if (ownerPid != 0 && (int)ownerPid != app.ProcessId)
            {
                var ownerExe = Win32.GetProcessExecutablePath((int)ownerPid);
                if (string.IsNullOrEmpty(ownerExe) || _selection.IsExcluded(AppListService.NormalizeAppId(ownerExe)))
                {
                    _firstCopyMs = 0;
                    return;
                }
            }
        }

        // Record verified user Ctrl+C copy for the 120s fallback.
        _selection.RecordUserCopy(app, seq);

        var isDouble = false;
        if (_firstCopyMs == 0 || nowMs - _firstCopyMs > WindowMs)
        {
            _firstCopyMs = nowMs;
        }
        else if (nowMs - _firstCopyMs >= MinGapMs)
        {
            _firstCopyMs = 0;
            isDouble = true;
        }

        if (isDouble && IsEnabled)
            ScheduleDoubleCopyEmit(app, seq);
    }

    private void ScheduleDoubleCopyEmit(SourceApp app, uint seq)
    {
        var cts = new CancellationTokenSource();
        var prev = Interlocked.Exchange(ref _settleCts, cts);
        if (prev is not null)
        {
            try { prev.Cancel(); } catch { }
            prev.Dispose();
        }
        if (!Volatile.Read(ref _running))
        {
            CancelSettle();
            return;
        }
        var token = cts.Token;

        _ = Task.Run(async () =>
        {
            try
            {
                await Task.Delay(SettleMs, token).ConfigureAwait(false);
                if (token.IsCancellationRequested || !IsEnabled || _selection.IsExcluded(app.Id)) return;

                string? copied = null;
                uint seqAfterRender = seq;
                for (var attempt = 0; attempt < 8 && copied is null && !token.IsCancellationRequested; attempt++)
                {
                    if (ClipboardGuard.SequenceNumber != seq)
                        return;

                    var (text, seqBefore, seqAfter, opened) = await _clipboard.ReadTextAndSequenceAsync(token).ConfigureAwait(false);
                    if (opened)
                    {
                        // Accept delayed-render advance (seqAfter >= seqBefore) as long as we opened the triggering copy (seqBefore == seq).
                        if (seqBefore != seq)
                            return;
                        copied = text;
                        seqAfterRender = seqAfter;
                    }
                    if (copied is null)
                        await Task.Delay(20, token).ConfigureAwait(false);
                }

                if (token.IsCancellationRequested
                    || string.IsNullOrWhiteSpace(copied)
                    || ClipboardGuard.SequenceNumber != seqAfterRender
                    || _selection.IsExcluded(app.Id))
                    return;

                _selection.RecordUserCopy(app, seqAfterRender, copied);
                var ptr = GetPointer();
                var deskText = new DeskText(
                    Text: copied,
                    Source: app,
                    SelectionRect: null,
                    Pointer: ptr,
                    IsEditable: false,
                    IsWeb: false,
                    NeedsCompletion: false,
                    SelectionId: null,
                    LacksClipboard: false,
                    Way: DeskTextWay.Copied);

                DoubleCopyDetected?.Invoke(deskText);
            }
            catch (OperationCanceledException)
            {
            }
            catch
            {
                // Never crash background watcher on subscriber errors.
            }
        }, token);
    }

    private void CancelSettle()
    {
        var prev = Interlocked.Exchange(ref _settleCts, null);
        if (prev is not null)
        {
            try { prev.Cancel(); } catch { }
            prev.Dispose();
        }
    }

    private static PointF GetPointer() => ScreenCapture.GetCursorPositionDip();

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Stop();
    }
}
