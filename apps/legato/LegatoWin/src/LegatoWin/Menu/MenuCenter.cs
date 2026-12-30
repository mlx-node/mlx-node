#nullable enable

using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoWin.Windows;
using Microsoft.UI;
using Microsoft.UI.Input;
using Microsoft.UI.Windowing;
using DispatcherQueue = Microsoft.UI.Dispatching.DispatcherQueue;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Windows.Foundation;
using Windows.System;
using Windows.UI.Core;

namespace LegatoWin.Menu;

/// <summary>
/// Tracks the screen location and placement preferences of a <see cref="DeskMenu"/> or context menu trigger.
/// Ported 1:1 from LegatoMac/Menu/MenuAnchor.swift.
/// </summary>
public sealed class MenuAnchor
{
    private WeakReference<FrameworkElement>? _element;

    public FrameworkElement? Element
    {
        get => _element is not null && _element.TryGetTarget(out FrameworkElement? el) ? el : null;
        set => _element = value is not null ? new WeakReference<FrameworkElement>(value) : null;
    }

    /// <summary>When true, the menu's right edge aligns with the trigger's right edge.</summary>
    public bool IsFromRight { get; set; }

    /// <summary>True when the trigger is in a Right-to-Left flow layout.</summary>
    public bool IsRightToLeft { get; set; }

    /// <summary>Maximum menu height allowed by the trigger (376 for Field, Infinity otherwise).</summary>
    public double MostHeight { get; set; } = double.PositiveInfinity;

    /// <summary>Explicit screen DIP point for right-click context menus.</summary>
    public PointF? Spot { get; set; }

    /// <summary>Returns the Win32 HWND hosting the trigger element, or <see cref="IntPtr.Zero"/>.</summary>
    public IntPtr GetParentHwnd() => DeskPanelWindow.GetHwndForElement(Element);

    /// <summary>Returns the trigger's screen rectangle in DIPs (Y-down), or null if not mounted.</summary>
    public RectF? GetScreenFrameDip()
    {
        if (Spot is { } spot)
        {
            return new RectF(spot.X, spot.Y, 0, 0);
        }

        FrameworkElement? el = Element;
        if (el is null || el.XamlRoot?.Content is not UIElement root)
        {
            return null;
        }

        IntPtr hwnd = GetParentHwnd();
        if (hwnd == IntPtr.Zero) return null;

        try
        {
            GeneralTransform transform = el.TransformToVisual(root);
            Point topLeft = transform.TransformPoint(new Point(0, 0));

            var clientOrigin = new POINT { X = 0, Y = 0 };
            if (!ClientToScreen(hwnd, ref clientOrigin)) return null;

            double scale = DeskPanelWindow.GetWindowDpiScale(hwnd);
            double originDipX = clientOrigin.X / scale;
            double originDipY = clientOrigin.Y / scale;

            return new RectF(
                originDipX + topLeft.X,
                originDipY + topLeft.Y,
                el.ActualWidth,
                el.ActualHeight);
        }
        catch
        {
            return null;
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct POINT
    {
        public int X;
        public int Y;
    }

    [DllImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool ClientToScreen(IntPtr hWnd, ref POINT lpPoint);
}

/// <summary>
/// Singleton floating menu coordinator: owns one <see cref="DeskPanelWindow"/>, positions it via
/// <see cref="MenuPlace.Beside"/> with 4px gap clamped to the monitor work area, handles
/// press-drag-release, outside-click dismissal, and keyboard navigation into <see cref="MenuModel"/>.
/// Ported 1:1 from LegatoMac/Menu/MenuCenter.swift.
/// </summary>
public sealed class MenuCenter
{
    public static MenuCenter Shared { get; } = new();

    private const int WhMouseLl = 14;
    private const int WmLButtonDown = 0x0201;
    private const int WmRButtonDown = 0x0204;
    private const int WmMButtonDown = 0x0207;
    private const int WmMouseWheel = 0x020A;
    private const int WmMouseHWheel = 0x020E;

    private MenuAnchor? _owner;
    private DeskPanelWindow? _window;
    private MenuModel? _model;
    private MenuList? _list;
    private MenuRoom _room = new();
    private MenuKeyboard _keyboard;
    private IntPtr _parentHwnd;
    private DeskPanelWindow? _parentDeskWindow;
    private Window? _parentWindow;
    private UIElement? _parentRoot;
    private DispatcherQueue? _dispatcher;

    private IntPtr _mouseHook;
    private LowLevelMouseProc? _mouseHookProc;
    private long _closingClickTick;
    private MenuAnchor? _lastClosedOwner;
    private bool _menuWasActive;
    private bool _parentWasActive;

    private readonly KeyEventHandler _previewKeyDownHandler;

    /// <summary>The trigger anchor that owns the currently open menu, or null.</summary>
    public MenuAnchor? Owner => _owner;

    /// <summary>True while a floating desk menu is open.</summary>
    public bool IsOpen => _owner is not null;

    /// <summary>Optional app icon resolver forwarded to <see cref="MenuList"/> rows.</summary>
    public Func<string, ImageSource?>? AppIconResolver { get; set; }

    /// <summary>Raised whenever <see cref="Owner"/> changes (menu opens or closes).</summary>
    public event EventHandler<MenuAnchor?>? OwnerChanged;

    private MenuCenter()
    {
        _previewKeyDownHandler = OnPreviewKeyDown;
    }

    /// <summary>
    /// Returns true if a menu is currently open or just closed from an outside click within the last 250ms,
    /// so parent panels know the click belonged to the menu alone.
    /// </summary>
    public bool OwnsRecentClick(long windowMs = 250) =>
        IsOpen || (Environment.TickCount64 - _closingClickTick) <= windowMs;

    /// <summary>
    /// Returns true when the menu for <paramref name="anchor"/> was just dismissed by clicking on its trigger.
    /// Prevents a click on an already-open trigger from immediately reopening the menu.
    /// </summary>
    internal bool WasJustClosedOnTrigger(MenuAnchor anchor) =>
        ReferenceEquals(_lastClosedOwner, anchor) && (Environment.TickCount64 - _closingClickTick) <= 250;

    /// <summary>
    /// Opens a floating menu beside <paramref name="anchor"/>.
    /// </summary>
    public void Open(
        string title,
        IEnumerable<MenuGroup> groups,
        string? searchPrompt,
        string? looking,
        MenuAnchor anchor,
        bool isByKey,
        bool deferFocusUntilRelease = false)
    {
        Close();

        IntPtr parentHwnd = anchor.GetParentHwnd();
        if (parentHwnd == IntPtr.Zero || anchor.GetScreenFrameDip() is not { } trigger)
        {
            return;
        }

        _dispatcher = anchor.Element?.DispatcherQueue ?? DispatcherQueue.GetForCurrentThread();

        var model = new MenuModel(title, groups, searchPrompt, looking);
        if (isByKey) model.HighlightFirst();

        bool parentHasKeys = GetForegroundWindow() == parentHwnd;
        var keyboard = new MenuKeyboard(hasField: model.Prompt is not null, parentHasKeys: parentHasKeys);
        var room = new MenuRoom(anchor.MostHeight);

        var list = new MenuList(
            model,
            leastWidth: Math.Max(180.0, trigger.Width),
            room: room,
            pick: row => Pick(row),
            appIconResolver: AppIconResolver);

        if (anchor.IsRightToLeft)
        {
            list.FlowDirection = FlowDirection.RightToLeft;
        }

        var window = new DeskPanelWindow(
            takesKeys: keyboard.IsTaken,
            cornerRadius: MenuList.Radius,
            useGround: true,
            fitsHeight: false,
            content: list)
        {
            Title = title,
        };

        // Match parent theme if available.
        if (anchor.Element is { } anchorEl)
        {
            window.RootElement.RequestedTheme = anchorEl.ActualTheme;
        }

        _owner = anchor;
        _window = window;
        _model = model;
        _list = list;
        _room = room;
        _keyboard = keyboard;
        _parentHwnd = parentHwnd;
        _parentDeskWindow = DeskPanelWindow.FromHwnd(parentHwnd);
        _parentWindow = _parentDeskWindow is null ? DeskPanelWindow.FromWindowHwnd(parentHwnd) : null;
        _parentRoot = anchor.Element?.XamlRoot?.Content;
        _lastClosedOwner = null;
        _menuWasActive = false;
        _parentWasActive = parentHasKeys;

        MenuPlace? place = ComputePlace();
        if (place is not { } placed)
        {
            Close(givesBack: false);
            return;
        }

        window.FixedEdge = placed.Edge;
        list.PreferredSizeChanged += OnListPreferredSizeChanged;

        // Compute normalized anchor point (0..1, 0..1) inside the menu frame.
        double anchorX = anchor.IsFromRight ? trigger.MaxX : trigger.MinX;
        double anchorY = placed.Edge == VerticalEdge.Top ? trigger.MaxY : trigger.MinY;
        double normX = placed.Frame.Width > 0 ? Math.Clamp((anchorX - placed.Frame.MinX) / placed.Frame.Width, 0.0, 1.0) : 0.0;
        double normY = placed.Frame.Height > 0 ? Math.Clamp((anchorY - placed.Frame.MinY) / placed.Frame.Height, 0.0, 1.0) : 0.0;

        bool activateNow = keyboard.IsTaken && !deferFocusUntilRelease;
        AttachListeners(window);
        window.ShowOpen(placed.Frame, new PointF(normX, normY), activate: activateNow);

        if (activateNow)
        {
            window.FocusWindow();
            if (model.Prompt is not null)
            {
                list.FocusSearchField();
            }
        }

        OwnerChanged?.Invoke(this, _owner);
    }

    /// <summary>
    /// Completes focus handoff after a pointer click (without drag) on a trigger so press-drag-release
    /// never loses pointer capture while the mouse button is held down.
    /// </summary>
    public void FinishTriggerClick()
    {
        if (_window is null || _model is null || _list is null) return;
        if (_keyboard.IsTaken)
        {
            _window.FocusWindow();
            if (_model.Prompt is not null)
            {
                _list.FocusSearchField();
            }
        }
    }

    /// <summary>Appends asynchronously loaded rows to the open menu owned by <paramref name="anchor"/>.</summary>
    public void Add(IEnumerable<MenuGroup> groups, MenuAnchor anchor)
    {
        if (!ReferenceEquals(_owner, anchor) || _model is null || _list is null) return;
        _model.Add(groups);
        _list.RefreshRows();
        Follow();
    }

    /// <summary>Closes the currently open menu, optionally returning focus to its parent window.</summary>
    public void Close(bool givesBack = true) => CloseCore(givesBack, windowAlreadyClosed: false);

    private void CloseCore(bool givesBack, bool windowAlreadyClosed)
    {
        DeskPanelWindow? window = _window;
        if (window is null) return;

        DetachListeners(window);

        IntPtr parentHwnd = _parentHwnd;
        bool hadKeys = !windowAlreadyClosed && window.IsKeyWindow;
        bool shouldGiveBack = givesBack && hadKeys && _keyboard.GoesBackToParent && parentHwnd != IntPtr.Zero;

        _owner = null;
        _window = null;
        _model = null;
        _list = null;
        _parentHwnd = IntPtr.Zero;
        _parentDeskWindow = null;
        _parentWindow = null;
        _parentRoot = null;

        OwnerChanged?.Invoke(this, null);

        if (shouldGiveBack)
        {
            SetForegroundWindow(parentHwnd);
        }

        if (windowAlreadyClosed) return;

        // Without fade when it still holds keys so subsequent keystrokes go directly to the underlying app.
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
            }, goesBack: true);
        }
    }

    /// <summary>Closes the open menu if its trigger belongs to <paramref name="parentHwnd"/>.</summary>
    public void CloseForWindow(IntPtr parentHwnd)
    {
        if (parentHwnd != IntPtr.Zero && _parentHwnd == parentHwnd)
        {
            Close(givesBack: false);
        }
    }

    /// <summary>Press-drag-release: updates highlighted row while dragging over the open menu.</summary>
    public void Drag(PointF screenDipPoint)
    {
        if (_model is null || _list is null) return;
        MenuRow? row = RowAt(screenDipPoint);
        _model.Point(row?.Id);
        _list.SyncHighlight(scrollIntoView: false);
    }

    /// <summary>
    /// Press-drag-release: picks the row under the pointer on release, closes if released outside
    /// both menu and trigger, or keeps the menu open if released on the trigger.
    /// </summary>
    public void Drop(PointF screenDipPoint)
    {
        if (RowAt(screenDipPoint) is { } row)
        {
            Pick(row);
            return;
        }

        bool inMenu = _window?.DipFrame.Contains(screenDipPoint) == true;
        bool inTrigger = _owner?.GetScreenFrameDip()?.Contains(screenDipPoint) == true;
        if (!inMenu && !inTrigger)
        {
            Close();
        }
    }

    private void Pick(MenuRow row)
    {
        Close();
        row.Pick();
    }

    private MenuRow? RowAt(PointF screenDipPoint)
    {
        if (_window is null || _model is null) return null;
        RectF frame = _window.DipFrame;
        if (!frame.Contains(screenDipPoint)) return null;
        var local = new PointF(screenDipPoint.X - frame.MinX - 1.0, screenDipPoint.Y - frame.MinY - 1.0);
        return _model.RowAt(local);
    }

    private MenuPlace? ComputePlace()
    {
        if (_owner is null || _list is null || _owner.GetScreenFrameDip() is not { } trigger)
            return null;

        RectF rawArea = DeskPanelWindow.GetWorkAreaDip(trigger);
        // 8px inset from screen edges (matching MenuCenter.swift insetBy(dx: 8, dy: 8))
        var area = new RectF(
            rawArea.MinX + 8.0,
            rawArea.MinY + 8.0,
            Math.Max(0, rawArea.Width - 16.0),
            Math.Max(0, rawArea.Height - 16.0));

        _room.Most = _owner.MostHeight;
        SizeF wanted = _list.MeasureWantedSize();
        MenuPlace place = MenuPlace.Beside(trigger, wanted, area, isFromRight: _owner.IsFromRight);

        double maxRoom = Math.Min(_owner.MostHeight, place.Most(area));
        if (Math.Abs(_room.Most - maxRoom) > 0.5)
        {
            _room.Most = maxRoom;
            wanted = _list.MeasureWantedSize();
            place = MenuPlace.Beside(trigger, wanted, area, isFromRight: _owner.IsFromRight);
        }

        return place;
    }

    private void Follow()
    {
        if (_window is null) return;
        if (ComputePlace() is { } place)
        {
            _window.FixedEdge = place.Edge;
            _window.StandAt(place.Frame);
        }
    }

    private void OnListPreferredSizeChanged(object? sender, EventArgs e)
    {
        Follow();
    }

    // -------------------------------------------------------------------------
    // Event Listeners, Global Mouse Hook & Keyboard Routing
    // -------------------------------------------------------------------------

    private void AttachListeners(DeskPanelWindow window)
    {
        window.RootElement.AddHandler(UIElement.PreviewKeyDownEvent, _previewKeyDownHandler, true);
        window.ActivationChanged += OnMenuActivationChanged;
        window.Closed += OnMenuWindowClosed;

        if (_parentRoot is not null)
        {
            _parentRoot.AddHandler(UIElement.PreviewKeyDownEvent, _previewKeyDownHandler, true);
        }

        if (_parentDeskWindow is not null)
        {
            _parentDeskWindow.FrameMoved += OnParentFrameMoved;
            _parentDeskWindow.ActivationChanged += OnParentActivationChanged;
            _parentDeskWindow.Closed += OnParentClosed;
        }
        else if (_parentWindow is not null)
        {
            _parentWindow.Activated += OnParentWindowActivated;
            _parentWindow.Closed += OnParentClosed;
            _parentWindow.AppWindow.Changed += OnParentAppWindowChanged;
        }

        InstallMouseHook();
    }

    private void DetachListeners(DeskPanelWindow window)
    {
        UninstallMouseHook();

        window.RootElement.RemoveHandler(UIElement.PreviewKeyDownEvent, _previewKeyDownHandler);
        window.ActivationChanged -= OnMenuActivationChanged;
        window.Closed -= OnMenuWindowClosed;

        if (_list is not null)
        {
            _list.PreferredSizeChanged -= OnListPreferredSizeChanged;
        }

        if (_parentRoot is not null)
        {
            _parentRoot.RemoveHandler(UIElement.PreviewKeyDownEvent, _previewKeyDownHandler);
        }

        if (_parentDeskWindow is not null)
        {
            _parentDeskWindow.FrameMoved -= OnParentFrameMoved;
            _parentDeskWindow.ActivationChanged -= OnParentActivationChanged;
            _parentDeskWindow.Closed -= OnParentClosed;
        }
        else if (_parentWindow is not null)
        {
            _parentWindow.Activated -= OnParentWindowActivated;
            _parentWindow.Closed -= OnParentClosed;
            try { _parentWindow.AppWindow.Changed -= OnParentAppWindowChanged; }
            catch { }
        }
    }

    private void OnParentWindowActivated(object sender, Microsoft.UI.Xaml.WindowActivatedEventArgs args)
    {
        bool isActive = args.WindowActivationState != WindowActivationState.Deactivated;
        OnParentActivationChanged(sender, isActive);
    }

    private void OnParentAppWindowChanged(AppWindow sender, AppWindowChangedEventArgs args)
    {
        if (args.DidPositionChange || args.DidSizeChange)
        {
            Follow();
        }
    }

    private void OnMenuWindowClosed(object sender, WindowEventArgs args)
    {
        if (sender is DeskPanelWindow window && ReferenceEquals(_window, window))
        {
            CloseCore(givesBack: false, windowAlreadyClosed: true);
        }
    }

    private void OnParentFrameMoved(object? sender, RectF e) => Follow();

    private void OnParentClosed(object sender, WindowEventArgs args) => Close(givesBack: false);

    private void OnMenuActivationChanged(object? sender, bool isActive)
    {
        if (isActive)
        {
            _menuWasActive = true;
            return;
        }
        if (_menuWasActive)
        {
            _dispatcher?.TryEnqueue(CheckKeyWindowMoved);
        }
    }

    private void OnParentActivationChanged(object? sender, bool isActive)
    {
        if (isActive)
        {
            _parentWasActive = true;
            _dispatcher?.TryEnqueue(CheckKeyWindowMoved);
            return;
        }
        if (_parentWasActive)
        {
            _dispatcher?.TryEnqueue(CheckKeyWindowMoved);
        }
    }

    private void CheckKeyWindowMoved()
    {
        if (_window is null) return;
        IntPtr fg = GetForegroundWindow();
        MenuWindowKind? kind = fg == IntPtr.Zero
            ? null
            : fg == _window.Hwnd ? MenuWindowKind.Menu
            : fg == _parentHwnd ? MenuWindowKind.Parent
            : MenuWindowKind.Other;

        switch (_keyboard.Moved(kind))
        {
            case MenuKeyboardMove.Stays:
                break;
            case MenuKeyboardMove.TakesAgain:
                _window.FocusWindow();
                break;
            case MenuKeyboardMove.Ends:
                Close(givesBack: false);
                break;
        }
    }

    private void OnPreviewKeyDown(object sender, KeyRoutedEventArgs e)
    {
        if (_window is null || _model is null || _list is null) return;

        bool fromMenu = ReferenceEquals(sender, _window.RootElement);
        MenuWindowKind sourceKind = fromMenu ? MenuWindowKind.Menu : MenuWindowKind.Parent;
        if (!_keyboard.Hears(sourceKind)) return;

        bool inSearchField = _list.SearchBox is not null &&
                             _list.SearchBox.FocusState != FocusState.Unfocused;

        KeyModifiers held = GetHeldModifiers();
        int vk = (int)e.Key;

        // Ctrl+W / Esc closes cleanly.
        if ((held & KeyModifiers.Control) != 0 && e.Key == VirtualKey.W)
        {
            Close();
            e.Handled = true;
            return;
        }

        string letters = VirtualKeyToLetters(vk, held);
        MenuKey? mapped = MenuKey.FromVirtualKey(vk, letters, held);

        if (mapped is not { } key)
        {
            // Swallow non-command keys when not typing into search so controls behind the menu never trigger.
            if (!inSearchField && (_keyboard.IsTaken || (held & (KeyModifiers.Control | KeyModifiers.Alt | KeyModifiers.Win)) == 0))
            {
                e.Handled = true;
            }
            return;
        }

        switch (key.Kind)
        {
            case MenuKeyKind.Up:
                _model.Move(-1);
                _list.SyncHighlight(scrollIntoView: true);
                e.Handled = true;
                break;

            case MenuKeyKind.Down:
                _model.Move(1);
                _list.SyncHighlight(scrollIntoView: true);
                e.Handled = true;
                break;

            case MenuKeyKind.Top:
                if (inSearchField && !string.IsNullOrEmpty(_model.Query)) return;
                _model.MoveToEnd(VerticalEdge.Top);
                _list.SyncHighlight(scrollIntoView: true);
                e.Handled = true;
                break;

            case MenuKeyKind.Bottom:
                if (inSearchField && !string.IsNullOrEmpty(_model.Query)) return;
                _model.MoveToEnd(VerticalEdge.Bottom);
                _list.SyncHighlight(scrollIntoView: true);
                e.Handled = true;
                break;

            case MenuKeyKind.Pick:
                if (inSearchField && e.Key == VirtualKey.Space) return;
                if (_model.Row is { } row) Pick(row);
                e.Handled = true;
                break;

            case MenuKeyKind.Close:
                Close();
                e.Handled = true;
                break;

            case MenuKeyKind.Tab:
                e.Handled = true;
                break;

            case MenuKeyKind.Letters:
                if (inSearchField) return;
                if (!string.IsNullOrEmpty(key.Letters))
                {
                    double nowSeconds = Environment.TickCount64 / 1000.0;
                    _model.Find(key.Letters, nowSeconds);
                    _list.SyncHighlight(scrollIntoView: true);
                }
                e.Handled = true;
                break;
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

    private static string VirtualKeyToLetters(int vk, KeyModifiers held)
    {
        if ((held & (KeyModifiers.Control | KeyModifiers.Alt | KeyModifiers.Win)) != 0)
            return string.Empty;

        byte[] keyState = new byte[256];
        if ((held & KeyModifiers.Shift) != 0) keyState[0x10] = 0x80;

        var sb = new StringBuilder(4);
        int count = ToUnicode((uint)vk, 0, keyState, sb, sb.Capacity, 0);
        return count > 0 ? sb.ToString(0, count) : string.Empty;
    }

    // -------------------------------------------------------------------------
    // Global WH_MOUSE_LL Hook (Active Only While Menu Is Open)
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
        if (nCode >= 0 && _window is { } win)
        {
            int msg = wParam.ToInt32();
            if (msg is WmLButtonDown or WmRButtonDown or WmMButtonDown or WmMouseWheel or WmMouseHWheel)
            {
                MSLLHOOKSTRUCT info = Marshal.PtrToStructure<MSLLHOOKSTRUCT>(lParam);
                if (GetWindowRect(win.Hwnd, out RECT menuRect))
                {
                    bool insideMenu = info.pt.X >= menuRect.Left && info.pt.X <= menuRect.Right &&
                                      info.pt.Y >= menuRect.Top && info.pt.Y <= menuRect.Bottom;

                    if (!insideMenu)
                    {
                        _closingClickTick = Environment.TickCount64;
                        MenuAnchor? currentOwner = _owner;
                        bool isClick = msg is WmLButtonDown or WmRButtonDown or WmMButtonDown;

                        _dispatcher?.TryEnqueue(() =>
                        {
                            if (!IsOpen || !ReferenceEquals(_owner, currentOwner)) return;
                            if (isClick)
                            {
                                double scale = DeskPanelWindow.GetMonitorDpiScaleForPhysicalPoint(info.pt.X, info.pt.Y);
                                var ptDip = new PointF(info.pt.X / scale, info.pt.Y / scale);
                                if (currentOwner?.GetScreenFrameDip()?.Contains(ptDip) == true)
                                {
                                    _lastClosedOwner = currentOwner;
                                }
                            }
                            Close();
                        });
                    }
                }
            }
        }

        return CallNextHookEx(_mouseHook, nCode, wParam, lParam);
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

    [DllImport("user32.dll")]
    private static extern IntPtr GetForegroundWindow();

    [DllImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool SetForegroundWindow(IntPtr hWnd);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern int ToUnicode(
        uint wVirtKey, uint wScanCode, byte[] lpKeyState,
        [Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pwszBuff,
        int cchBuff, uint wFlags);
}
