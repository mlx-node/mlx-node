using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using LegatoCore.Model;
using LegatoDesk.Native;

namespace LegatoDesk;

/// <summary>
/// Watches global mouse and keyboard gestures via low-level Windows hooks (<c>WH_MOUSE_LL</c>,
/// <c>WH_KEYBOARD_LL</c>) and foreground window changes (<c>SetWinEventHook</c> <c>EVENT_SYSTEM_FOREGROUND</c>)
/// without ever blocking hook threads. Debounces selection reads (80ms pointer, 350ms keyboard) and emits
/// <see cref="SelectionDetected"/> and <see cref="SelectionDismissed"/>.
/// </summary>
public sealed class SelectionWatcher : ISelectionWatcher
{
    private const double MinDragDistancePx = 4.0;
    private const int PointerDebounceMs = 80;
    private const int KeyboardDebounceMs = 350;

    private readonly record struct SelectionKey(int ProcessId, string Text, RectF? Rect);

    private enum HookEventKind
    {
        LeftDown,
        LeftUp,
        OtherMouseDown,
        Scroll,
        KeySelects,
        KeyCopies,
        KeyTypes,
        ForegroundChanged
    }

    private readonly record struct HookEvent(HookEventKind Kind, int X, int Y, bool IsShift, long TimestampMs, bool IsOwnWindow = false);

    private readonly object _stateLock = new();
    private readonly object _turnLock = new();
    private readonly Win32.LowLevelHookProc _mouseHookDelegate;
    private readonly Win32.LowLevelHookProc _keyboardHookDelegate;
    private readonly Win32.WinEventProc _winEventDelegate;
    private readonly BlockingCollection<HookEvent> _eventQueue = new(boundedCapacity: 256);

    private ISelectionSource? _selectionSource;
    private Thread? _hookThread;
    private Thread? _workerThread;
    private CancellationTokenSource? _runCts;
    private uint _hookThreadId;

    private volatile bool _isWatching;
    private bool _disposed;

    // Gesture state (accessed only on worker / serialized via _stateLock)
    private bool _pointerIsDown;
    private PointF _downPoint;
    private bool _downWasShift;
    private long _lastUpMs;
    private PointF _lastUpPoint;
    private int _clickCount;

    private SelectionKey? _knownKey;
    private bool _isShown;
    private bool _pendingResetOnly;
    private long _turn;
    private long _suppressUntilTick;

    public event Action<DeskText, long>? SelectionDetected;
    public event Action? SelectionDismissed;

    public bool IsWatching => _isWatching;
    public long ReadGeneration
    {
        get
        {
            lock (_turnLock) return _turn;
        }
    }

    public SelectionWatcher()
    {
        _mouseHookDelegate = MouseHookProc;
        _keyboardHookDelegate = KeyboardHookProc;
        _winEventDelegate = WinEventCallback;
    }

    public void Start(ISelectionSource selectionSource)
    {
        lock (_stateLock)
        {
            if (_disposed) return;
            StopInternalLocked();

            _selectionSource = selectionSource;
            _isWatching = true;
            lock (_turnLock)
            {
                _knownKey = null;
                _isShown = false;
                _pendingResetOnly = false;
            }
            _pointerIsDown = false;
            _clickCount = 0;

            var runCts = new CancellationTokenSource();
            _runCts = runCts;

            _workerThread = new Thread(() => ProcessEventsLoop(runCts.Token))
            {
                IsBackground = true,
                Name = "LegatoDesk.SelectionWorker"
            };
            _workerThread.Start();

            using var ready = new ManualResetEventSlim(false);
            uint startedTid = 0;

            _hookThread = new Thread(() => HookMessageLoop(ready, tid => Volatile.Write(ref startedTid, tid)))
            {
                IsBackground = true,
                Name = "LegatoDesk.SelectionHooks"
            };
            _hookThread.SetApartmentState(ApartmentState.STA);
            _hookThread.Start();

            ready.Wait(TimeSpan.FromSeconds(5));
            _hookThreadId = Volatile.Read(ref startedTid);
        }
    }

    public void Stop()
    {
        lock (_stateLock)
            StopInternalLocked();
    }

    public void CancelPendingRead()
    {
        lock (_turnLock)
        {
            _suppressUntilTick = Math.Max(_suppressUntilTick, Environment.TickCount64 + 350);
            _turn++;
        }
    }

    public bool TryAcceptRead(long generation, DeskText text)
    {
        lock (_turnLock)
        {
            if (!_isWatching || _turn != generation || Environment.TickCount64 <= _suppressUntilTick)
            {
                return false;
            }
            _knownKey = new SelectionKey(text.Source.ProcessId, text.Text, text.SelectionRect);
            _isShown = true;
            return true;
        }
    }

    public IReadOnlyList<MonitorInfo> GetMonitors() => ScreenCapture.GetMonitors();

    public MonitorInfo? MonitorAt(PointF point) => ScreenCapture.MonitorAt(point);

    private void StopInternalLocked()
    {
        if (!_isWatching) return;
        _isWatching = false;
        lock (_turnLock)
        {
            _turn++;
            _isShown = false;
            _knownKey = null;
            _pendingResetOnly = false;
        }

        var tid = _hookThreadId;
        _hookThreadId = 0;
        var hThread = _hookThread;
        _hookThread = null;
        var wThread = _workerThread;
        _workerThread = null;
        var runCts = _runCts;
        _runCts = null;
        _selectionSource = null;

        if (runCts is not null)
        {
            try { runCts.Cancel(); } catch { }
        }

        if (tid != 0)
            Win32.PostThreadMessageW(tid, Win32.WM_QUIT, 0, 0);

        // Drain queue without blocking lock.
        while (_eventQueue.TryTake(out _)) { }

        hThread?.Join(TimeSpan.FromSeconds(2));
        wThread?.Join(TimeSpan.FromSeconds(2));

        // Dispose runCts ONLY AFTER wThread has exited so GetConsumingEnumerable(ct) never observes a disposed CTS.
        runCts?.Dispose();
    }

    private void HookMessageLoop(ManualResetEventSlim ready, Action<uint> onThreadId)
    {
        var hInstance = Win32.GetModuleHandleW(null);
        nint mouseHook = 0;
        nint keyboardHook = 0;
        nint winEventHook = 0;
        var readySignaled = false;

        try
        {
            var tid = Win32.GetCurrentThreadId();
            // Force Win32 message queue creation before signaling ready so PostThreadMessageW(WM_QUIT) is never dropped.
            _ = Win32.PeekMessageW(out _, 0, 0, 0, Win32.PM_NOREMOVE);

            mouseHook = Win32.SetWindowsHookExW(Win32.WH_MOUSE_LL, _mouseHookDelegate, hInstance, 0);
            keyboardHook = Win32.SetWindowsHookExW(Win32.WH_KEYBOARD_LL, _keyboardHookDelegate, hInstance, 0);
            winEventHook = Win32.SetWinEventHook(
                Win32.EVENT_SYSTEM_FOREGROUND,
                Win32.EVENT_SYSTEM_FOREGROUND,
                0,
                _winEventDelegate,
                0,
                0,
                Win32.WINEVENT_OUTOFCONTEXT | Win32.WINEVENT_SKIPOWNPROCESS);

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
            if (mouseHook != 0) Win32.UnhookWindowsHookEx(mouseHook);
            if (keyboardHook != 0) Win32.UnhookWindowsHookEx(keyboardHook);
            if (winEventHook != 0) Win32.UnhookWinEvent(winEventHook);
        }
    }

    private nint MouseHookProc(int nCode, nuint wParam, nint lParam)
    {
        if (nCode >= 0 && _isWatching)
        {
            var ms = Marshal.PtrToStructure<Win32.MSLLHOOKSTRUCT>(lParam);
            var now = Environment.TickCount64;
            switch ((uint)wParam)
            {
                case Win32.WM_LBUTTONDOWN:
                    TryEnqueue(new HookEvent(HookEventKind.LeftDown, ms.pt.X, ms.pt.Y, Win32.IsKeyDown(Win32.VK_SHIFT), now, IsPointInOwnProcess(ms.pt.X, ms.pt.Y)));
                    break;
                case Win32.WM_LBUTTONUP:
                    TryEnqueue(new HookEvent(HookEventKind.LeftUp, ms.pt.X, ms.pt.Y, Win32.IsKeyDown(Win32.VK_SHIFT), now));
                    break;
                case Win32.WM_RBUTTONDOWN:
                case Win32.WM_MBUTTONDOWN:
                    TryEnqueue(new HookEvent(HookEventKind.OtherMouseDown, ms.pt.X, ms.pt.Y, false, now, IsPointInOwnProcess(ms.pt.X, ms.pt.Y)));
                    break;
                case Win32.WM_MOUSEWHEEL:
                case Win32.WM_MOUSEHWHEEL:
                    TryEnqueue(new HookEvent(HookEventKind.Scroll, ms.pt.X, ms.pt.Y, false, now, IsPointInOwnProcess(ms.pt.X, ms.pt.Y)));
                    break;
            }
        }
        return Win32.CallNextHookEx(0, nCode, wParam, lParam);
    }

    private nint KeyboardHookProc(int nCode, nuint wParam, nint lParam)
    {
        if (nCode >= 0 && _isWatching && (wParam == Win32.WM_KEYDOWN || wParam == Win32.WM_SYSKEYDOWN))
        {
            var kb = Marshal.PtrToStructure<Win32.KBDLLHOOKSTRUCT>(lParam);
            if (!KeyPress.IsSynthetic(kb.dwExtraInfo) && !IsPureModifier(kb.vkCode))
            {
                var kind = ClassifyKey(kb.vkCode);
                TryEnqueue(new HookEvent(kind, 0, 0, false, Environment.TickCount64));
            }
        }
        return Win32.CallNextHookEx(0, nCode, wParam, lParam);
    }

    private void WinEventCallback(
        nint hWinEventHook, uint eventType, nint hwnd, int idObject, int idChild, uint dwEventThread, uint dwmsEventTime)
    {
        if (_isWatching && eventType == Win32.EVENT_SYSTEM_FOREGROUND)
            TryEnqueue(new HookEvent(HookEventKind.ForegroundChanged, 0, 0, false, Environment.TickCount64));
    }

    private void TryEnqueue(HookEvent ev)
    {
        try
        {
            // Never block the hook thread; drop oldest if saturated.
            if (!_eventQueue.TryAdd(ev))
            {
                _eventQueue.TryTake(out _);
                _eventQueue.TryAdd(ev);
            }
        }
        catch (ObjectDisposedException)
        {
            // Queue disposed during shutdown.
        }
        catch (InvalidOperationException)
        {
            // Queue completed during disposal.
        }
    }

    private void ProcessEventsLoop(CancellationToken ct)
    {
        try
        {
            foreach (var ev in _eventQueue.GetConsumingEnumerable(ct))
            {
                if (!_isWatching || ct.IsCancellationRequested) break;
                HandleEvent(ev);
            }
        }
        catch (OperationCanceledException)
        {
        }
        catch (ObjectDisposedException)
        {
        }
        catch (InvalidOperationException)
        {
        }
    }

    private void HandleEvent(HookEvent ev)
    {
        switch (ev.Kind)
        {
            case HookEventKind.LeftDown:
                // Never dismiss the Pill when the user clicks inside one of Legato's own windows (Pill, Menu, Panel).
                if (ev.IsOwnWindow)
                {
                    _pointerIsDown = false;
                    break;
                }
                _pointerIsDown = true;
                _downPoint = new PointF(ev.X, ev.Y);
                _downWasShift = ev.IsShift;
                EndActive();
                break;

            case HookEventKind.LeftUp:
                if (!_pointerIsDown) break;
                _pointerIsDown = false;
                bool suppressed;
                lock (_turnLock) suppressed = Environment.TickCount64 <= _suppressUntilTick;
                if (suppressed) break;

                var upPoint = new PointF(ev.X, ev.Y);
                var dragDist = double.Hypot(upPoint.X - _downPoint.X, upPoint.Y - _downPoint.Y);
                var dblClickTime = Math.Max(200u, Win32.GetDoubleClickTime());
                var sinceLastUp = ev.TimestampMs - _lastUpMs;
                var clickDrift = double.Hypot(upPoint.X - _lastUpPoint.X, upPoint.Y - _lastUpPoint.Y);

                if (sinceLastUp <= dblClickTime && clickDrift <= MinDragDistancePx)
                    _clickCount++;
                else
                    _clickCount = 1;

                _lastUpMs = ev.TimestampMs;
                _lastUpPoint = upPoint;

                var isSelectionGesture = _clickCount >= 2 || _downWasShift || dragDist >= MinDragDistancePx;
                if (isSelectionGesture)
                {
                    if (_clickCount >= 2)
                    {
                        lock (_turnLock) _knownKey = null;
                    }
                    ScheduleRead(PointerDebounceMs, resetKnownOnly: false);
                }
                else
                {
                    bool hasKnown;
                    lock (_turnLock) hasKnown = _knownKey is not null;
                    if (hasKnown)
                    {
                        // Plain click may have cleared the previous selection.
                        ScheduleRead(PointerDebounceMs, resetKnownOnly: true);
                    }
                }
                break;

            case HookEventKind.OtherMouseDown:
                if (!ev.IsOwnWindow)
                    EndActive();
                break;

            case HookEventKind.ForegroundChanged:
                EndActive();
                break;

            case HookEventKind.Scroll:
                if (!ev.IsOwnWindow)
                    EndActive();
                break;

            case HookEventKind.KeyCopies:
                // Keep pill visible on Ctrl+C.
                break;

            case HookEventKind.KeyTypes:
                EndActive();
                break;

            case HookEventKind.KeySelects:
                EndActive();
                ScheduleRead(KeyboardDebounceMs, resetKnownOnly: false);
                break;
        }
    }

    private void ScheduleRead(int delayMs, bool resetKnownOnly)
    {
        long mine;
        lock (_turnLock)
        {
            mine = ++_turn;
            _pendingResetOnly = resetKnownOnly;
        }
        var source = _selectionSource;
        if (source is null) return;

        bool IsCurrent()
        {
            lock (_turnLock)
                return _isWatching && _turn == mine && Environment.TickCount64 > _suppressUntilTick;
        }

        _ = Task.Run(async () =>
        {
            await Task.Delay(delayMs).ConfigureAwait(false);
            if (!IsCurrent()) return;

            DeskText? detected = null;
            try
            {
                detected = await source.ReadAsync(isAsked: false).ConfigureAwait(false);
            }
            catch
            {
                detected = null;
            }

            if (!IsCurrent()) return;

            if (resetKnownOnly)
            {
                lock (_turnLock)
                {
                    if (!_isWatching || _turn != mine) return;
                    _pendingResetOnly = false;
                    if (detected is null)
                    {
                        _knownKey = null;
                    }
                    else
                    {
                        var key = new SelectionKey(detected.Source.ProcessId, detected.Text, detected.SelectionRect);
                        if (_knownKey != key) _knownKey = null;
                    }
                }
                return;
            }

            if (detected is null)
            {
                lock (_turnLock)
                {
                    if (_isWatching && _turn == mine) _knownKey = null;
                }
                return;
            }

            var newKey = new SelectionKey(detected.Source.ProcessId, detected.Text, detected.SelectionRect);
            lock (_turnLock)
            {
                if (!_isWatching || _turn != mine || Environment.TickCount64 <= _suppressUntilTick || _knownKey == newKey)
                    return;
            }

            try { SelectionDetected?.Invoke(detected, mine); }
            catch { }
        });
    }

    private void EndActive()
    {
        bool shouldDismiss;
        lock (_turnLock)
        {
            _turn++;
            if (_pendingResetOnly)
            {
                _pendingResetOnly = false;
                _knownKey = null;
            }
            shouldDismiss = _isShown;
            _isShown = false;
        }
        if (shouldDismiss)
        {
            try { SelectionDismissed?.Invoke(); }
            catch { }
        }
    }

    private static bool IsPointInOwnProcess(int x, int y)
    {
        var hwnd = Win32.WindowFromPoint(new Win32.POINT { X = x, Y = y });
        if (hwnd == 0) return false;
        _ = Win32.GetWindowThreadProcessId(hwnd, out var pid);
        return pid == (uint)Environment.ProcessId;
    }

    private static bool IsPureModifier(uint vk) =>
        vk is Win32.VK_SHIFT or Win32.VK_LSHIFT or Win32.VK_RSHIFT
            or Win32.VK_CONTROL or Win32.VK_LCONTROL or Win32.VK_RCONTROL
            or Win32.VK_MENU or Win32.VK_LMENU or Win32.VK_RMENU
            or Win32.VK_LWIN or Win32.VK_RWIN;

    private static HookEventKind ClassifyKey(uint vk)
    {
        var shift = Win32.IsKeyDown(Win32.VK_SHIFT);
        var ctrl = Win32.IsKeyDown(Win32.VK_CONTROL);
        var alt = Win32.IsKeyDown(Win32.VK_MENU);

        if (shift && vk is Win32.VK_LEFT or Win32.VK_RIGHT or Win32.VK_UP or Win32.VK_DOWN
            or Win32.VK_HOME or Win32.VK_END or Win32.VK_PRIOR or Win32.VK_NEXT)
            return HookEventKind.KeySelects;

        if (ctrl && !alt && !shift && vk == Win32.VK_A)
            return HookEventKind.KeySelects;

        if (ctrl && !alt && !shift && vk == Win32.VK_C)
            return HookEventKind.KeyCopies;

        return HookEventKind.KeyTypes;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Stop();
        _eventQueue.CompleteAdding();
        _eventQueue.Dispose();
    }
}
