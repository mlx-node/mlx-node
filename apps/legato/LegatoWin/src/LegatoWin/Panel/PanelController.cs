#nullable enable

using System;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoDesk;
using LegatoWin.AppState;
using LegatoWin.Menu;
using LegatoWin.Pill;
using LegatoWin.Windows;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Input;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Input;
using Windows.System;
using Windows.UI.Core;

namespace LegatoWin.Panel;

public enum PanelPlaceKind
{
    Beside,
    Pill,
    Mark,
    Pointer,
    Middle,
}

/// <summary>Describes where the floating panel should open.</summary>
public sealed record PanelPlacement(
    PanelPlaceKind Kind,
    RectF? AnchorRect = null,
    PillPick? PillPick = null,
    RectF? SelectionRect = null)
{
    public static PanelPlacement Beside(RectF rect) => new(PanelPlaceKind.Beside, AnchorRect: rect);
    public static PanelPlacement FromPill(PillPick pick, RectF? selection = null) =>
        new(PanelPlaceKind.Pill, PillPick: pick, SelectionRect: selection);
    public static PanelPlacement Mark(RectF rect) => new(PanelPlaceKind.Mark, AnchorRect: rect);
    public static PanelPlacement Pointer() => new(PanelPlaceKind.Pointer);
    public static PanelPlacement Middle() => new(PanelPlaceKind.Middle);
}

/// <summary>
/// Manages the floating panel window across every entry point (pill morph, shortcut, tray icon, OCR, double-copy).
/// Preserves <see cref="Model"/> (recent history &amp; draft) across closes, handles outside-click dismissal
/// (when unpinned), keyboard shortcut dispatch via <see cref="PanelCommand"/>, drag re-anchoring,
/// and hide-during-Replace focus handoff.
/// Ported 1:1 from LegatoMac/Panel/PanelController.swift.
/// </summary>
public sealed class PanelController : IDisposable
{
    private const int WhMouseLl = 14;
    private const int WmLButtonDown = 0x0201;
    private const int WmRButtonDown = 0x0204;
    private const int WmLButtonUp = 0x0202;
    private const int WmRButtonUp = 0x0205;

    private readonly DeskModel _app;
    private readonly Microsoft.UI.Dispatching.DispatcherQueue? _dispatcher;
    private readonly PanelBounds _bounds = new();
    private readonly KeyEventHandler _previewKeyDownHandler;

    private DeskPanelWindow? _window;
    private PanelView? _view;
    private IntPtr _mouseHook;
    private LowLevelMouseProc? _mouseHookProc;
    private bool _outsidePressPending;
    private bool _isHiddenForReplace;
    private bool _disposed;

    public PanelModel Model { get; }

    /// <summary>Invoked when the panel closes (except when reopened directly from the tray mark).</summary>
    public Action? OnClose { get; set; }

    /// <summary>Invoked when the panel is dismissed by clicking outside the panel window.</summary>
    public Action? OnOutsideClickDismiss { get; set; }

    /// <summary>Optional hit-test returning true when a physical screen point lies inside the tray icon rect.</summary>
    public Func<int, int, bool>? IsPointOnTrayIcon { get; set; }

    /// <summary>True when the panel window is open and pinned.</summary>
    public bool IsPinned => _window is not null && Model.IsPinned;

    /// <summary>True while the panel window is currently open.</summary>
    public bool IsOpen => _window is not null;

    /// <summary>True when the panel window (or its open search menu) currently holds keyboard focus.</summary>
    public bool HasKeys => _window?.IsKeyWindow == true || MenuCenter.Shared.IsOpen;

    /// <summary>Native HWND of the active panel window, or <see cref="IntPtr.Zero"/>.</summary>
    public IntPtr Hwnd => _window?.Hwnd ?? IntPtr.Zero;

    public PanelController(DeskModel app, Microsoft.UI.Dispatching.DispatcherQueue? dispatcher = null)
    {
        _app = app;
        _dispatcher = dispatcher ?? Microsoft.UI.Dispatching.DispatcherQueue.GetForCurrentThread();
        _previewKeyDownHandler = OnPreviewKeyDown;

        Model = new PanelModel(app.Store, app.Engine, app.Desk.ScreenText, app.Desk.Voice, _dispatcher)
        {
            OnReplace = ReplaceInTargetApp,
        };

        // Wire platform selection callbacks so Replace cleanly hides the panel before restoring target focus.
        _app.Desk.Selection.PrepareTargetFocusAsync = PrepareForTargetFocusAsync;
    }

    /// <summary>
    /// Opens or updates the floating panel with <paramref name="start"/> at <paramref name="placement"/>.
    /// If already open and pinned, updates content in place without moving the window.
    /// </summary>
    public void Show(PanelStart start, PanelPlacement placement, bool takesKeys = true)
    {
        if (_disposed) return;

        if (IsPinned && _window is not null)
        {
            Model.Open(start, keeps: true);
            if (takesKeys)
                _window.FocusWindow();
            else
                _window.ShowNoActivate();
            return;
        }

        Close(notify: placement.Kind != PanelPlaceKind.Mark);
        _app.Engine.WarmUp();
        Model.Open(start);
        OpenWindow(placement, takesKeys);
    }

    /// <summary>Brings the panel window to front and gives it keyboard focus.</summary>
    public void Focus()
    {
        _window?.FocusWindow();
        if (Model.IsTextOpen)
        {
            _view?.SourceBox.FocusEditor();
        }
    }

    /// <summary>
    /// Releases keyboard focus back to the underlying app (closes if unpinned, or hides/re-shows no-activate if pinned).
    /// Returns false if the panel did not hold keys.
    /// </summary>
    public bool GiveUpKeys()
    {
        bool hadKeys = HasKeys;
        if (_window is { } win)
        {
            MenuCenter.Shared.CloseForWindow(win.Hwnd);
        }

        if (_window is null || !hadKeys) return false;

        if (!Model.IsPinned)
        {
            Close();
        }
        else
        {
            _window.HideImmediate();
            _window.ShowNoActivate();
            _bounds.HasKeys = false;
        }

        return true;
    }

    /// <summary>Closes the floating panel.</summary>
    public void Close() => Close(notify: true);

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Close(notify: false);
        Model.Dispose();
    }

    // -------------------------------------------------------------------------
    // Window Lifecycle & Placement
    // -------------------------------------------------------------------------

    private void OpenWindow(PanelPlacement placement, bool takesKeys)
    {
        PointF cursor = DeskPanelWindow.GetCursorPositionDip();
        var mouseRect = new RectF(cursor.X, cursor.Y, 0, 0);

        RectF? anchor = placement.Kind switch
        {
            PanelPlaceKind.Beside or PanelPlaceKind.Mark => placement.AnchorRect,
            PanelPlaceKind.Pill => placement.PillPick?.Frame,
            PanelPlaceKind.Pointer => mouseRect,
            _ => null,
        };

        // Prefer monitor resolved directly from the physical selection rect or pill window (handles spanning windows cleanly).
        IntPtr sourceMonitor = IntPtr.Zero;
        if (placement.Kind == PanelPlaceKind.Pill && placement.PillPick is { MonitorHandle: not 0 } pp)
        {
            sourceMonitor = pp.MonitorHandle;
        }
        else if (placement.Kind is PanelPlaceKind.Beside or PanelPlaceKind.Pill && Model.Origin is { } origin)
        {
            sourceMonitor = origin.MonitorHandle != 0
                ? origin.MonitorHandle
                : (origin.SelectionRect is null ? DeskPanelWindow.GetMonitorForWindow(origin.Source.WindowHandle) : IntPtr.Zero);
        }

        RectF rawWorkArea = DeskPanelWindow.GetWorkAreaDip(anchor, sourceMonitor);
        var area = new RectF(
            rawWorkArea.MinX + 8.0,
            rawWorkArea.MinY + 8.0,
            Math.Max(0, rawWorkArea.Width - 16.0),
            Math.Max(0, rawWorkArea.Height - 16.0));

        double totalWidth = PanelView.PanelWidth; // DWM draws the raised border outside client area
        PanelPlace place = placement.Kind switch
        {
            PanelPlaceKind.Beside when placement.AnchorRect is { } rect =>
                PanelPlace.Beside(rect, totalWidth, area),
            PanelPlaceKind.Pointer =>
                PanelPlace.Beside(mouseRect, totalWidth, area, gap: 14.0),
            PanelPlaceKind.Pill when placement.PillPick is { } pick =>
                PanelPlace.Over(pick.Frame, placement.SelectionRect, totalWidth, area),
            PanelPlaceKind.Mark when placement.AnchorRect is { } mark =>
                PanelPlace.Under(mark, totalWidth, area),
            _ =>
                PanelPlace.Middle(totalWidth, area),
        };

        _bounds.Edge = place.Edge;
        _bounds.Most = place.Most;
        _bounds.IsTarget = false;
        _bounds.HasKeys = takesKeys;

        var entrance = new PanelEntrance();
        var view = new PanelView(_app, Model, _bounds, entrance, Close);
        var window = new DeskPanelWindow(
            takesKeys: true,
            cornerRadius: PanelView.Radius,
            useGround: true,
            fitsHeight: false,
            content: view)
        {
            Title = "Legato",
            FixedEdge = place.Edge,
            IsDraggable = true,
            AnchorMonitor = sourceMonitor,
        };

        _window = window;
        _view = view;

        double initialHeight = view.MeasureDesiredHeight();
        RectF targetFrame = place.Frame(new SizeF(totalWidth, initialHeight));

        AttachWindowEvents(window, view);

        if (placement.Kind == PanelPlaceKind.Pill && placement.PillPick is { } pillPick)
        {
            entrance.Begin(pillPick);
            window.ShowGrow(
                fromFrame: pillPick.Frame,
                toFrame: targetFrame,
                activate: takesKeys,
                onStep: (moved, shown) => entrance.Go(moved, shown));
        }
        else
        {
            double anchorX = anchor?.MidX ?? targetFrame.MidX;
            double anchorY = anchor?.MidY ?? targetFrame.MinY;
            double normX = targetFrame.Width > 0
                ? Math.Clamp((anchorX - targetFrame.MinX) / targetFrame.Width, 0.0, 1.0)
                : 0.5;
            double normY = targetFrame.Height > 0
                ? Math.Clamp((anchorY - targetFrame.MinY) / targetFrame.Height, 0.0, 1.0)
                : 0.0;
            window.ShowOpen(targetFrame, new PointF(normX, normY), activate: takesKeys);
        }

        if (takesKeys)
        {
            window.FocusWindow();
            if (Model.IsTextOpen)
            {
                _dispatcher?.TryEnqueue(() => view.SourceBox.FocusEditor());
            }
        }
    }

    private void Close(bool notify)
    {
        DeskPanelWindow? window = _window;
        PanelView? view = _view;
        if (window is null) return;

        UninstallMouseHook();
        DetachWindowEvents(window, view);
        MenuCenter.Shared.CloseForWindow(window.Hwnd);

        _window = null;
        _view = null;
        _outsidePressPending = false;
        _isHiddenForReplace = false;

        bool hadKeys = window.IsKeyWindow;
        Model.Close();
        Model.IsPinned = false;

        // Close without fade when holding keys so the next keystroke goes straight to the underlying app.
        if (hadKeys)
        {
            window.HideImmediate();
            try { window.Close(); }
            catch { }
        }
        else
        {
            _ = window.LeaveAsync(() =>
            {
                try { window.Close(); }
                catch { }
            });
        }

        if (notify) OnClose?.Invoke();
    }

    private void AttachWindowEvents(DeskPanelWindow window, PanelView view)
    {
        view.WantedHeightChanged += OnViewWantedHeightChanged;
        window.RootElement.AddHandler(UIElement.PreviewKeyDownEvent, _previewKeyDownHandler, true);
        window.FrameDragged += OnWindowFrameDragged;
        window.ActivationChanged += OnWindowActivationChanged;
        window.Closed += OnWindowClosed;
        InstallMouseHook();
    }

    private void DetachWindowEvents(DeskPanelWindow window, PanelView? view)
    {
        if (view is not null)
        {
            view.WantedHeightChanged -= OnViewWantedHeightChanged;
        }
        window.RootElement.RemoveHandler(UIElement.PreviewKeyDownEvent, _previewKeyDownHandler);
        window.FrameDragged -= OnWindowFrameDragged;
        window.ActivationChanged -= OnWindowActivationChanged;
        window.Closed -= OnWindowClosed;
    }

    private void OnWindowClosed(object sender, WindowEventArgs args)
    {
        if (sender is not DeskPanelWindow window || !ReferenceEquals(_window, window)) return;

        PanelView? view = _view;
        UninstallMouseHook();
        DetachWindowEvents(window, view);
        MenuCenter.Shared.CloseForWindow(window.Hwnd);

        _window = null;
        _view = null;
        _outsidePressPending = false;
        _isHiddenForReplace = false;

        Model.IsPinned = false;
        Model.Close();
        OnClose?.Invoke();
    }

    private void OnViewWantedHeightChanged(double wantedHeight)
    {
        if (_window is not { } win || _isHiddenForReplace) return;
        RectF workArea = DeskPanelWindow.GetWorkAreaDipForWindow(win.Hwnd);
        win.FitHeight(wantedHeight, _bounds.Edge, workArea);
    }

    private void OnWindowFrameDragged(object? sender, RectF frame)
    {
        if (_window is not { } win || win.IsFitting) return;
        win.AnchorMonitor = IntPtr.Zero;
        RectF workArea = DeskPanelWindow.GetWorkAreaDipForWindow(win.Hwnd);
        PanelPlace moved = PanelPlace.Moved(frame, workArea);
        win.FixedEdge = moved.Edge;
        _bounds.Edge = moved.Edge;
        _bounds.Most = moved.Most;
    }

    private void OnWindowActivationChanged(object? sender, bool isActive)
    {
        _dispatcher?.TryEnqueue(() =>
        {
            if (_window is null) return;
            _bounds.HasKeys = isActive || HasKeys;
        });
    }

    // -------------------------------------------------------------------------
    // Keyboard Shortcut Dispatch (PanelKeys)
    // -------------------------------------------------------------------------

    private void OnPreviewKeyDown(object sender, KeyRoutedEventArgs e)
    {
        if (_window is null || _view is null) return;

        // If IME composition is active in the editor, let the IME handle Escape and keys first.
        if (_view.SourceBox.IsComposing) return;

        KeyModifiers held = GetHeldModifiers();
        PanelCommand? parsed = PanelCommand.Parse(e.Key, held);
        if (parsed is not { } command) return;

        if (MenuCenter.Shared.IsOpen)
        {
            // Escape closes only the open menu.
            if (command.Kind == PanelCommandKind.Close) return;
            MenuCenter.Shared.Close();
        }

        if (ExecuteCommand(command))
        {
            e.Handled = true;
        }
    }

    private bool ExecuteCommand(PanelCommand command)
    {
        if (_view is null) return false;

        switch (command.Kind)
        {
            case PanelCommandKind.Close:
                Close();
                return true;

            case PanelCommandKind.Copy:
                if (_view.SourceBox.HasEditorSelection)
                {
                    // Let TextBox handle standard copy of selected source text.
                    return false;
                }
                if (_view.TryCopyActiveTextSelection())
                {
                    // Clean partial/diff copy already handled.
                    return true;
                }
                Model.Copy();
                return true;

            case PanelCommandKind.Paste:
                if (_view.SourceBox.IsEditorFocused)
                {
                    // TextBox handles text paste and intercepts file/image paste via SourceBox.OnEditorPaste.
                    return false;
                }
                _ = Model.TakeClipboardAsync();
                return true;

            case PanelCommandKind.Replace:
                Model.Replace();
                return true;

            case PanelCommandKind.Again:
                Model.Again();
                return true;

            case PanelCommandKind.Stop:
                Model.Stop();
                return true;

            case PanelCommandKind.Larger:
                Model.Resize(+1);
                return true;

            case PanelCommandKind.Smaller:
                Model.Resize(-1);
                return true;

            case PanelCommandKind.NormalSize:
                Model.Resize(null);
                return true;

            case PanelCommandKind.Pick:
                if (command.PickIndex >= 0 && command.PickIndex < Model.Choices.Count)
                {
                    Model.Pick(Model.Choices[command.PickIndex]);
                }
                return true;

            default:
                return false;
        }
    }

    private static KeyModifiers GetHeldModifiers()
    {
        KeyModifiers mods = KeyModifiers.None;
        if (IsKeyDown(VirtualKey.Control)) mods |= KeyModifiers.Control;
        if (IsKeyDown(VirtualKey.Menu)) mods |= KeyModifiers.Alt;
        if (IsKeyDown(VirtualKey.Shift)) mods |= KeyModifiers.Shift;
        if (IsKeyDown(VirtualKey.LeftWindows) || IsKeyDown(VirtualKey.RightWindows)) mods |= KeyModifiers.Win;
        return mods;
    }

    private static bool IsKeyDown(VirtualKey key) =>
        (InputKeyboardSource.GetKeyStateForCurrentThread(key) & CoreVirtualKeyStates.Down) == CoreVirtualKeyStates.Down;

    // -------------------------------------------------------------------------
    // Replace Focus Handoff
    // -------------------------------------------------------------------------

    private Task PrepareForTargetFocusAsync()
    {
        if (_window is null) return Task.CompletedTask;

        var tcs = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        void HideOnUi()
        {
            if (_window is not null)
            {
                _isHiddenForReplace = true;
                _window.HideImmediate();
            }
            tcs.TrySetResult();
        }

        if (_dispatcher is not null && !_dispatcher.HasThreadAccess)
            _dispatcher.TryEnqueue(HideOnUi);
        else
            HideOnUi();

        return tcs.Task;
    }

    private void ReplaceInTargetApp(DeskText target, string answer)
    {
        DeskPanelWindow? activeWindow = _window;
        if (activeWindow is null) return;

        _isHiddenForReplace = true;
        activeWindow.HideImmediate();

        _ = Task.Run(async () =>
        {
            ReplaceOutcome outcome = await _app.Desk.Selection.ReplaceAsync(target, answer).ConfigureAwait(false);
            _dispatcher?.TryEnqueue(() =>
            {
                if (!ReferenceEquals(_window, activeWindow)) return;
                _isHiddenForReplace = false;

                if (outcome == ReplaceOutcome.Replaced && !Model.IsPinned)
                {
                    Close();
                    return;
                }

                Model.Replaced(target, outcome);
                activeWindow.ShowNoActivate();
                _bounds.HasKeys = false;
            });
        });
    }

    // -------------------------------------------------------------------------
    // Global Outside-Click Dismissal (WH_MOUSE_LL)
    // Waits for mouse-up so dragging files from another app onto the panel never dismisses it.
    // -------------------------------------------------------------------------

    private void InstallMouseHook()
    {
        if (_mouseHook != IntPtr.Zero) return;
        _mouseHookProc = MouseHookCallback;
        IntPtr hMod = GetModuleHandleW(null);
        _mouseHook = SetWindowsHookExW(WhMouseLl, _mouseHookProc, hMod, 0);
    }

    private void UninstallMouseHook()
    {
        if (_mouseHook != IntPtr.Zero)
        {
            UnhookWindowsHookEx(_mouseHook);
            _mouseHook = IntPtr.Zero;
        }
        _mouseHookProc = null;
    }

    private IntPtr MouseHookCallback(int nCode, IntPtr wParam, IntPtr lParam)
    {
        if (nCode >= 0 && _window is { } win && !_isHiddenForReplace && !Model.IsPinned)
        {
            int msg = wParam.ToInt32();
            if (msg is WmLButtonDown or WmRButtonDown)
            {
                if (!MenuCenter.Shared.OwnsRecentClick())
                {
                    MSLLHOOKSTRUCT info = Marshal.PtrToStructure<MSLLHOOKSTRUCT>(lParam);
                    if (!IsPhysicalPointInsideWindow(win.Hwnd, info.pt))
                    {
                        _outsidePressPending = true;
                    }
                }
            }
            else if (msg is WmLButtonUp or WmRButtonUp && _outsidePressPending)
            {
                _outsidePressPending = false;
                MSLLHOOKSTRUCT info = Marshal.PtrToStructure<MSLLHOOKSTRUCT>(lParam);
                if (!IsPhysicalPointInsideWindow(win.Hwnd, info.pt) && !MenuCenter.Shared.OwnsRecentClick())
                {
                    DeskPanelWindow captured = win;
                    POINT releasePt = info.pt;
                    _dispatcher?.TryEnqueue(() =>
                    {
                        if (ReferenceEquals(_window, captured) && !Model.IsPinned && !_isHiddenForReplace && !MenuCenter.Shared.OwnsRecentClick())
                        {
                            if (IsPointOnTrayIcon?.Invoke(releasePt.X, releasePt.Y) == true)
                            {
                                return;
                            }
                            OnOutsideClickDismiss?.Invoke();
                            Close();
                        }
                    });
                }
            }
        }

        return CallNextHookEx(_mouseHook, nCode, wParam, lParam);
    }

    private static bool IsPhysicalPointInsideWindow(IntPtr hwnd, POINT pt)
    {
        if (hwnd == IntPtr.Zero || !GetWindowRect(hwnd, out RECT rect)) return false;
        return pt.X >= rect.Left && pt.X <= rect.Right && pt.Y >= rect.Top && pt.Y <= rect.Bottom;
    }

    // -------------------------------------------------------------------------
    // P/Invoke declarations
    // -------------------------------------------------------------------------

    private delegate IntPtr LowLevelMouseProc(int nCode, IntPtr wParam, IntPtr lParam);

    [StructLayout(LayoutKind.Sequential)]
    private struct POINT
    {
        public int X;
        public int Y;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct RECT
    {
        public int Left;
        public int Top;
        public int Right;
        public int Bottom;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MSLLHOOKSTRUCT
    {
        public POINT pt;
        public uint mouseData;
        public uint flags;
        public uint time;
        public nuint dwExtraInfo;
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr GetModuleHandleW(string? lpModuleName);

    [DllImport("user32.dll", SetLastError = true)]
    private static extern IntPtr SetWindowsHookExW(int idHook, LowLevelMouseProc lpfn, IntPtr hMod, uint dwThreadId);

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool UnhookWindowsHookEx(IntPtr hhk);

    [DllImport("user32.dll")]
    private static extern IntPtr CallNextHookEx(IntPtr hhk, int nCode, IntPtr wParam, IntPtr lParam);

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetWindowRect(IntPtr hWnd, out RECT lpRect);
}
