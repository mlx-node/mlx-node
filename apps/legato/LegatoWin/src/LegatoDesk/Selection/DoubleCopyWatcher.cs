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
    private readonly string _className = $"LegatoDoubleCopy_{Guid.NewGuid():N}";
    private readonly Win32.WndProcDelegate _wndProcDelegate;
    private readonly Win32.LowLevelHookProc _kbHookDelegate;
    private readonly object _stateLock = new();

    private Thread? _thread;
    private uint _threadId;
    private nint _hwnd;
    private nint _kbHook;
    private bool _running;
    private bool _disposed;

    private long _lastCtrlCKeyMs;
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
            _running = true;
            _lastObservedSeq = ClipboardGuard.SequenceNumber;
            _lastClipboardUses = _clipboard.Uses;
            _firstCopyMs = 0;
            _lastCtrlCKeyMs = 0;

            _thread = new Thread(RunLoop)
            {
                IsBackground = true,
                Name = "LegatoDesk.DoubleCopyWatcher"
            };
            _thread.SetApartmentState(ApartmentState.STA);
            _thread.Start();
        }
    }

    public void Stop()
    {
        uint tid;
        Thread? thread;
        lock (_stateLock)
        {
            if (!_running) return;
            _running = false;
            tid = _threadId;
            thread = _thread;
            _thread = null;
            _threadId = 0;
        }

        CancelSettle();
        if (tid != 0)
            Win32.PostThreadMessageW(tid, Win32.WM_QUIT, 0, 0);
        thread?.Join(TimeSpan.FromSeconds(2));
    }

    private void RunLoop()
    {
        _threadId = Win32.GetCurrentThreadId();
        var hInstance = Win32.GetModuleHandleW(null);

        var wc = new Win32.WNDCLASSEXW
        {
            cbSize = (uint)Marshal.SizeOf<Win32.WNDCLASSEXW>(),
            lpfnWndProc = Marshal.GetFunctionPointerForDelegate(_wndProcDelegate),
            hInstance = hInstance,
            lpszClassName = _className
        };

        var atom = Win32.RegisterClassExW(ref wc);
        if (atom != 0)
        {
            _hwnd = Win32.CreateWindowExW(
                0, _className, "LegatoDoubleCopy", 0,
                0, 0, 0, 0,
                Win32.HWND_MESSAGE, 0, hInstance, 0);
        }

        if (_hwnd != 0)
            Win32.AddClipboardFormatListener(_hwnd);

        _kbHook = Win32.SetWindowsHookExW(Win32.WH_KEYBOARD_LL, _kbHookDelegate, hInstance, 0);

        try
        {
            while (Win32.GetMessageW(out var msg, 0, 0, 0) > 0)
            {
                Win32.TranslateMessage(ref msg);
                Win32.DispatchMessageW(ref msg);
            }
        }
        finally
        {
            if (_kbHook != 0)
            {
                Win32.UnhookWindowsHookEx(_kbHook);
                _kbHook = 0;
            }
            if (_hwnd != 0)
            {
                Win32.RemoveClipboardFormatListener(_hwnd);
                Win32.DestroyWindow(_hwnd);
                _hwnd = 0;
            }
            Win32.UnregisterClassW(_className, hInstance);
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
                var now = Environment.TickCount64;
                Interlocked.Exchange(ref _lastCtrlCKeyMs, now);
            }
        }
        return Win32.CallNextHookEx(_kbHook, nCode, wParam, lParam);
    }

    private nint WndProc(nint hWnd, uint msg, nuint wParam, nint lParam)
    {
        if (msg == Win32.WM_CLIPBOARDUPDATE)
        {
            var seq = ClipboardGuard.SequenceNumber;
            var now = Environment.TickCount64;
            Task.Run(() => HandleClipboardUpdate(seq, now));
            return 0;
        }
        return Win32.DefWindowProcW(hWnd, msg, wParam, lParam);
    }

    private void HandleClipboardUpdate(uint seq, long nowMs)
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

        var app = _selection.GetForegroundApp();
        if (app is null
            || app.ProcessId == Environment.ProcessId
            || _selection.Excluded.Contains(app.Id)
            || (_selection.IsOwnWindowFocused?.Invoke() == true))
        {
            _firstCopyMs = 0;
            return;
        }

        // Always record user's latest copy for the 120s fallback.
        _selection.RecordUserCopy(app, seq);

        // Must correspond to a recent Ctrl+C press (within 350ms).
        var lastKeyMs = Interlocked.Read(ref _lastCtrlCKeyMs);
        if (lastKeyMs == 0 || nowMs - lastKeyMs > SettleMs)
            return;

        var isDouble = false;
        lock (_stateLock)
        {
            if (_firstCopyMs == 0 || nowMs - _firstCopyMs > WindowMs)
            {
                _firstCopyMs = nowMs;
            }
            else if (nowMs - _firstCopyMs >= MinGapMs)
            {
                _firstCopyMs = 0;
                isDouble = true;
            }
        }

        if (isDouble && IsEnabled)
            ScheduleDoubleCopyEmit(app, seq);
    }

    private void ScheduleDoubleCopyEmit(SourceApp app, uint seq)
    {
        CancelSettle();
        var cts = new CancellationTokenSource();
        _settleCts = cts;
        var token = cts.Token;

        _ = Task.Run(async () =>
        {
            try
            {
                await Task.Delay(SettleMs, token).ConfigureAwait(false);
                if (token.IsCancellationRequested || !IsEnabled) return;

                string? copied = null;
                for (var attempt = 0; attempt < 8 && copied is null && !token.IsCancellationRequested; attempt++)
                {
                    copied = await _clipboard.ReadTextAsync(token).ConfigureAwait(false);
                    if (copied is null)
                        await Task.Delay(20, token).ConfigureAwait(false);
                }

                if (token.IsCancellationRequested || string.IsNullOrWhiteSpace(copied))
                    return;

                _selection.RecordUserCopy(app, ClipboardGuard.SequenceNumber, copied);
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

    private static PointF GetPointer() =>
        Win32.GetCursorPos(out var pt) ? new PointF(pt.X, pt.Y) : new PointF(0, 0);

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Stop();
    }
}
