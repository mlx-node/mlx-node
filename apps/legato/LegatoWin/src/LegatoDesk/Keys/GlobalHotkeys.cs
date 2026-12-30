using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using LegatoCore.Model;
using LegatoDesk.Native;

namespace LegatoDesk;

/// <summary>
/// Registers system-wide global hotkeys using a dedicated Win32 message-only window (<c>HWND_MESSAGE</c>)
/// running on a background STA message loop thread. Supports conflict detection and temporary suppression
/// while the user is recording a new shortcut.
/// </summary>
public sealed class GlobalHotkeys : IShortcutKeys
{
    private const uint WM_EXECUTE_WORK = Win32.WM_APP + 1;
    private const uint AllowedModifierMask = Win32.MOD_ALT | Win32.MOD_CONTROL | Win32.MOD_SHIFT | Win32.MOD_WIN;
    private const uint RequiredModifierMask = Win32.MOD_ALT | Win32.MOD_CONTROL | Win32.MOD_WIN;

    private sealed class Binding
    {
        public required ShortcutName Name { get; init; }
        public required int Id { get; init; }
        public required KeyShortcut Keys { get; set; }
        public Action? Action { get; set; }
        public bool IsRegistered { get; set; }
    }

    private readonly object _stateLock = new();
    private readonly Dictionary<ShortcutName, Binding> _bindings = new();
    private readonly ConcurrentQueue<Action> _workQueue = new();
    private readonly ManualResetEventSlim _readyEvent = new(false);
    private readonly string _className = $"LegatoGlobalHotkeys_{Guid.NewGuid():N}";
    private readonly Win32.WndProcDelegate _wndProcDelegate;
    private readonly Thread _messageThread;

    private nint _hwnd;
    private uint _threadId;
    private bool _suppressed;
    private bool _disposed;

    public event Action<ShortcutName>? HotkeyPressed;

    public GlobalHotkeys()
    {
        _wndProcDelegate = WndProc;
        _messageThread = new Thread(MessageLoop)
        {
            IsBackground = true,
            Name = "LegatoDesk.GlobalHotkeys"
        };
        _messageThread.SetApartmentState(ApartmentState.STA);
        _messageThread.Start();
        _readyEvent.Wait(TimeSpan.FromSeconds(5));
    }

    public ShortcutProblem? Set(KeyShortcut? keys, ShortcutName name, Action? action = null)
    {
        if (_disposed) return ShortcutProblem.Failed();

        return InvokeOnMessageThread(() => SetOnMessageThread(keys, name, action));
    }

    public void Suppress(bool suppressed)
    {
        if (_disposed) return;

        InvokeOnMessageThread(() =>
        {
            if (_suppressed == suppressed) return true;
            _suppressed = suppressed;

            lock (_stateLock)
            {
                foreach (var binding in _bindings.Values)
                {
                    if (suppressed)
                    {
                        if (binding.IsRegistered && _hwnd != 0)
                        {
                            Win32.UnregisterHotKey(_hwnd, binding.Id);
                            binding.IsRegistered = false;
                        }
                    }
                    else
                    {
                        if (!binding.IsRegistered && _hwnd != 0)
                        {
                            var mods = (binding.Keys.Modifiers & AllowedModifierMask) | Win32.MOD_NOREPEAT;
                            binding.IsRegistered = Win32.RegisterHotKey(_hwnd, binding.Id, mods, binding.Keys.KeyCode);
                        }
                    }
                }
            }
            return true;
        });
    }

    public void ClearAll()
    {
        if (_disposed) return;

        InvokeOnMessageThread(() =>
        {
            lock (_stateLock)
            {
                foreach (var binding in _bindings.Values)
                {
                    if (binding.IsRegistered && _hwnd != 0)
                        Win32.UnregisterHotKey(_hwnd, binding.Id);
                }
                _bindings.Clear();
            }
            return true;
        });
    }

    private ShortcutProblem? SetOnMessageThread(KeyShortcut? keys, ShortcutName name, Action? action)
    {
        if (_hwnd == 0) return ShortcutProblem.Failed();

        if (keys is null)
        {
            lock (_stateLock)
            {
                if (_bindings.Remove(name, out var removed) && removed.IsRegistered)
                    Win32.UnregisterHotKey(_hwnd, removed.Id);
            }
            return null;
        }

        // Validate modifiers: non-function keys require Ctrl, Alt, or Win.
        var cleanModifiers = keys.Modifiers & AllowedModifierMask;
        if ((cleanModifiers & RequiredModifierMask) == 0 && !KeyPress.IsFunctionKey(keys.KeyCode))
            return ShortcutProblem.NeedsModifier();

        var normalized = new KeyShortcut(keys.KeyCode, cleanModifiers);

        Binding? previous;
        lock (_stateLock)
        {
            foreach (var (otherName, otherBinding) in _bindings)
            {
                if (otherName != name && otherBinding.Keys == normalized)
                    return ShortcutProblem.UsedByLegato(otherName);
            }
            _bindings.TryGetValue(name, out previous);
        }

        var id = HotkeyIdFor(name);

        // Temporarily unregister previous binding for this name so re-registering same/new keys works cleanly.
        var wasRegistered = previous?.IsRegistered == true;
        if (wasRegistered)
            Win32.UnregisterHotKey(_hwnd, id);

        var registered = false;
        if (!_suppressed)
        {
            registered = Win32.RegisterHotKey(_hwnd, id, cleanModifiers | Win32.MOD_NOREPEAT, normalized.KeyCode);
            if (!registered)
            {
                var err = Marshal.GetLastWin32Error();
                // Restore previous registration if possible.
                if (previous is not null && wasRegistered)
                {
                    var prevMods = (previous.Keys.Modifiers & AllowedModifierMask) | Win32.MOD_NOREPEAT;
                    previous.IsRegistered = Win32.RegisterHotKey(_hwnd, id, prevMods, previous.Keys.KeyCode);
                }
                return err == Win32.ERROR_HOTKEY_ALREADY_REGISTERED
                    ? ShortcutProblem.UsedBySystem()
                    : ShortcutProblem.Failed();
            }
        }

        lock (_stateLock)
        {
            _bindings[name] = new Binding
            {
                Name = name,
                Id = id,
                Keys = normalized,
                Action = action,
                IsRegistered = registered
            };
        }

        return null;
    }

    private static int HotkeyIdFor(ShortcutName name) => name switch
    {
        ShortcutName.Open => 1,
        ShortcutName.ScreenText => 2,
        _ => (int)name + 1
    };

    private T InvokeOnMessageThread<T>(Func<T> func)
    {
        var hwnd = Volatile.Read(ref _hwnd);
        if (Volatile.Read(ref _disposed) || hwnd == 0) return default!;
        if (Win32.GetCurrentThreadId() == Volatile.Read(ref _threadId))
            return func();

        var tcs = new TaskCompletionSource<T>(TaskCreationOptions.RunContinuationsAsynchronously);

        _workQueue.Enqueue(() =>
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

        if (!Win32.PostMessageW(hwnd, WM_EXECUTE_WORK, 0, 0))
            return default!;

        try
        {
            if (!tcs.Task.Wait(TimeSpan.FromSeconds(5)))
            {
                _ = tcs.Task.ContinueWith(
                    static t => _ = t.Exception,
                    CancellationToken.None,
                    TaskContinuationOptions.OnlyOnFaulted | TaskContinuationOptions.ExecuteSynchronously,
                    TaskScheduler.Default);
                return default!;
            }
        }
        catch (AggregateException)
        {
            return tcs.Task.GetAwaiter().GetResult();
        }

        return tcs.Task.GetAwaiter().GetResult();
    }

    private void MessageLoop()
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
                0, _className, "LegatoGlobalHotkeys", 0,
                0, 0, 0, 0,
                Win32.HWND_MESSAGE, 0, hInstance, 0);
        }

        try { _readyEvent.Set(); } catch (ObjectDisposedException) { }
        if (_hwnd == 0) return;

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
            lock (_stateLock)
            {
                foreach (var binding in _bindings.Values)
                {
                    if (binding.IsRegistered)
                        Win32.UnregisterHotKey(_hwnd, binding.Id);
                }
                _bindings.Clear();
            }

            if (_hwnd != 0)
            {
                Win32.DestroyWindow(_hwnd);
                _hwnd = 0;
            }
            Win32.UnregisterClassW(_className, hInstance);
        }
    }

    private nint WndProc(nint hWnd, uint msg, nuint wParam, nint lParam)
    {
        if (msg == WM_EXECUTE_WORK)
        {
            while (_workQueue.TryDequeue(out var work))
                work();
            return 0;
        }

        if (msg == Win32.WM_HOTKEY)
        {
            var id = (int)wParam;
            Binding? matched = null;
            lock (_stateLock)
            {
                foreach (var b in _bindings.Values)
                {
                    if (b.Id == id)
                    {
                        matched = b;
                        break;
                    }
                }
            }

            if (matched is not null && !_suppressed)
            {
                var name = matched.Name;
                var action = matched.Action;
                Task.Run(() =>
                {
                    try { action?.Invoke(); }
                    catch { }
                    try { HotkeyPressed?.Invoke(name); }
                    catch { }
                });
            }
            return 0;
        }

        return Win32.DefWindowProcW(hWnd, msg, wParam, lParam);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        if (_threadId != 0)
        {
            Win32.PostThreadMessageW(_threadId, Win32.WM_QUIT, 0, 0);
            _messageThread.Join(TimeSpan.FromSeconds(2));
        }

        _readyEvent.Dispose();
    }
}
