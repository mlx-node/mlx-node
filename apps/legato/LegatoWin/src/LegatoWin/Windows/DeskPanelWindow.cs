#nullable enable

using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using LegatoCore.Model;
using LegatoWin.Design;
using Microsoft.UI;
using Microsoft.UI.Composition;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Windowing;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Controls.Primitives;
using Microsoft.UI.Xaml.Hosting;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Windows.Foundation;
using Windows.UI;
using WinRT.Interop;

namespace LegatoWin.Windows;

/// <summary>
/// Floating borderless WinUI 3 window for the Pill, Panel, Menu, and CopiedNote overlays.
/// Stays above every app without appearing in the taskbar or Alt-Tab, never steals focus when
/// <see cref="TakesKeys"/> is false, and mirrors LegatoMac's DeskPanel motion and geometry.
/// </summary>
public class DeskPanelWindow : Window
{
    private static readonly ConcurrentDictionary<IntPtr, WeakReference<DeskPanelWindow>> LiveWindows = new();
    private static readonly ConcurrentDictionary<IntPtr, WeakReference<Window>> RegisteredWindows = new();

    /// <summary>Registers any WinUI 3 Window so child DeskMenu popups can resolve its parent HWND reliably.</summary>
    public static void RegisterWindow(Window window)
    {
        IntPtr hwnd = WindowNative.GetWindowHandle(window);
        if (hwnd == IntPtr.Zero) return;
        RegisteredWindows[hwnd] = new WeakReference<Window>(window);
        window.Closed += (_, _) => RegisteredWindows.TryRemove(hwnd, out _);
    }

    /// <summary>Resolves the Win32 HWND hosting <paramref name="element"/> across DeskPanelWindow and standard Windows.</summary>
    public static IntPtr GetHwndForElement(FrameworkElement? element)
    {
        if (element is null) return IntPtr.Zero;

        if (element.XamlRoot?.ContentIslandEnvironment is { } env)
        {
            IntPtr fromIsland = Win32Interop.GetWindowFromWindowId(env.AppWindowId);
            if (fromIsland != IntPtr.Zero) return fromIsland;
        }

        XamlRoot? targetRoot = element.XamlRoot;
        if (targetRoot is null) return IntPtr.Zero;

        foreach (var kv in LiveWindows)
        {
            if (kv.Value.TryGetTarget(out DeskPanelWindow? desk) &&
                !desk._isClosed &&
                ReferenceEquals(desk._rootGrid.XamlRoot, targetRoot))
            {
                return kv.Key;
            }
        }

        foreach (var kv in RegisteredWindows)
        {
            if (kv.Value.TryGetTarget(out Window? win) &&
                ReferenceEquals(win.Content?.XamlRoot, targetRoot))
            {
                return kv.Key;
            }
        }

        return IntPtr.Zero;
    }

    private const int GwlExStyle = -20;
    private const nint WsExTransparent = 0x00000020;
    private const nint WsExToolWindow = 0x00000080;
    private const nint WsExTopMost = 0x00000008;
    private const nint WsExAppWindow = 0x00040000;
    private const nint WsExNoActivate = 0x08000000;

    private const uint SwpNoSize = 0x0001;
    private const uint SwpNoMove = 0x0002;
    private const uint SwpNoZOrder = 0x0004;
    private const uint SwpNoActivate = 0x0010;
    private const uint SwpFrameChanged = 0x0020;
    private const uint SwpShowWindow = 0x0040;
    private const uint SwpNoOwnerZOrder = 0x0200;

    private const int SwHide = 0;
    private const int SwShowNoActivate = 4;

    private const uint WmActivate = 0x0006;
    private const uint WmMouseActivate = 0x0021;
    private const uint WmNcDestroy = 0x0082;
    private const uint WmDpiChanged = 0x02E0;
    private const int MaNoActivate = 3;

    private const uint DwmwaUseImmersiveDarkMode = 20;
    private const uint DwmwaWindowCornerPreference = 33;
    private const uint DwmwaBorderColor = 34;
    private const uint DwmwcpDoNotRound = 1;
    private const uint DwmwcpRound = 2;

    private const uint MonitorDefaultToNearest = 2;
    private const int MdtEffectiveDpi = 0;

    private static readonly IntPtr HwndTopMost = new(-1);
    private const nuint SubclassId = 0x4C47544F; // 'LGTO'

    private readonly IntPtr _hwnd;
    private readonly AppWindow _appWindow;
    private readonly Grid _rootGrid;
    private readonly Border? _groundBorder;
    private readonly ContentPresenter _contentHost;
    private readonly FrameworkElement _surfaceVisualHost;
    private readonly SubclassProc _subclassProc;
    private readonly bool _fitsHeight;

    private bool _takesKeys;
    private bool _ignoresMouseEvents;
    private bool _isSubclassed;
    private bool _isClosed;
    private bool _isShown;
    private bool _isFitting;
    private double _cornerRadius;
    private RectF _targetFrame;

    // Grow morph state
    private CancellationTokenSource? _arrivalCts;
    private EventHandler<object>? _growRenderingHandler;
    private bool _isGrowing;

    // Background drag state
    private bool _isDraggingWindow;
    private POINT _dragStartCursor;
    private RECT _dragStartWindowRect;
    private uint _dragPointerId;

    /// <summary>The native Win32 window handle.</summary>
    public IntPtr Hwnd => _hwnd;

    /// <summary>The underlying <see cref="Microsoft.UI.Windowing.AppWindow"/>.</summary>
    public AppWindow DeskAppWindow => _appWindow;

    /// <summary>True when the window is currently visible on screen.</summary>
    public bool IsShown => _isShown && !_isClosed;

    /// <summary>True when this window currently holds keyboard focus (is foreground).</summary>
    public bool IsKeyWindow => !_isClosed && GetForegroundWindow() == _hwnd;

    /// <summary>True while the window is programmatically fitting or animating its frame.</summary>
    public bool IsFitting => _isFitting;

    /// <summary>The root element of the window (useful for theme and focus queries).</summary>
    public FrameworkElement RootElement => _rootGrid;

    /// <summary>Optional monitor handle pinned when placing this panel beside a specific source window.</summary>
    public IntPtr AnchorMonitor { get; set; }

    /// <summary>The edge that stays anchored when content height changes.</summary>
    public VerticalEdge FixedEdge { get; set; } = VerticalEdge.Top;

    /// <summary>Allows dragging empty background regions to reposition the window.</summary>
    public bool IsDraggable { get; set; }

    /// <summary>
    /// False for Pill / CopiedNote so the window never steals keyboard focus from the user's app.
    /// Dynamically toggles <c>WS_EX_NOACTIVATE</c> and <c>WM_MOUSEACTIVATE</c>.
    /// </summary>
    public bool TakesKeys
    {
        get => _takesKeys;
        set
        {
            if (_takesKeys == value) return;
            _takesKeys = value;
            ApplyExtendedStyles();
        }
    }

    /// <summary>When true, mouse events pass through the window (used during leave animations / handoff).</summary>
    public bool IgnoresMouseEvents
    {
        get => _ignoresMouseEvents;
        set
        {
            if (_ignoresMouseEvents == value) return;
            _ignoresMouseEvents = value;
            ApplyExtendedStyles();
        }
    }

    /// <summary>Corner radius of the raised ground border (e.g., 14 Pill, 16 Menu, 20 Panel).</summary>
    public double CornerRadius
    {
        get => _cornerRadius;
        set
        {
            _cornerRadius = Math.Max(0, value);
            if (_groundBorder is not null)
            {
                _groundBorder.CornerRadius = new CornerRadius(0);
            }
            ApplyDwmAttributes();
        }
    }

    /// <summary>The UIElement displayed inside the window's ground container.</summary>
    public UIElement? PanelContent
    {
        get => _contentHost.Content as UIElement;
        set => _contentHost.Content = value;
    }

    /// <summary>Current DPI scale factor for this window (1.0 at 96 DPI).</summary>
    public double DpiScale => GetWindowDpiScale(_hwnd);

    /// <summary>Current window frame in DIPs (Y-down screen coordinates).</summary>
    public RectF DipFrame
    {
        get
        {
            if (_isClosed || !GetWindowRect(_hwnd, out RECT rect))
            {
                return _targetFrame;
            }
            if (TryGetClientScreenRect(out RECT clientRect))
            {
                return PhysicalToDip(clientRect, GetMonitorDpiScaleForRect(clientRect));
            }
            return PhysicalToDip(rect, GetMonitorDpiScaleForRect(rect));
        }
    }

    /// <summary>Raised when the user drags the window background to a new DIP frame.</summary>
    public event EventHandler<RectF>? FrameDragged;

    /// <summary>Raised whenever the window's position or size changes.</summary>
    public event EventHandler<RectF>? FrameMoved;

    /// <summary>Raised when Win32 <c>WM_ACTIVATE</c> reports activation or deactivation.</summary>
    public event EventHandler<bool>? ActivationChanged;

    public DeskPanelWindow(
        bool takesKeys = true,
        double cornerRadius = ArcTheme.PanelRadius,
        bool useGround = true,
        bool fitsHeight = true,
        UIElement? content = null)
    {
        _takesKeys = takesKeys;
        _cornerRadius = Math.Max(0, cornerRadius);
        _fitsHeight = fitsHeight;

        _hwnd = WindowNative.GetWindowHandle(this);
        Microsoft.UI.WindowId windowId = Win32Interop.GetWindowIdFromWindow(_hwnd);
        _appWindow = AppWindow.GetFromWindowId(windowId);

        LiveWindows[_hwnd] = new WeakReference<DeskPanelWindow>(this);

        ConfigureAppWindow();
        ApplyExtendedStyles();

        _subclassProc = SubclassWindowProc;
        _isSubclassed = SetWindowSubclass(_hwnd, _subclassProc, SubclassId, 0);

        _contentHost = new ContentPresenter
        {
            Content = content,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Stretch,
        };

        _rootGrid = new Grid
        {
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Stretch,
            Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0)),
        };

        if (useGround)
        {
            // Native DWM (DWMWCP_ROUND + DWMWA_BORDER_COLOR) draws Windows 11's hardware rounded
            // corners and 1px raised border without leaving black corner triangles behind XAML clips.
            _groundBorder = new Border
            {
                CornerRadius = new CornerRadius(0),
                BorderThickness = new Thickness(0),
                HorizontalAlignment = HorizontalAlignment.Stretch,
                VerticalAlignment = VerticalAlignment.Stretch,
                Child = _contentHost,
            };
            _rootGrid.Children.Add(_groundBorder);
            _surfaceVisualHost = _groundBorder;
        }
        else
        {
            _rootGrid.Children.Add(_contentHost);
            _surfaceVisualHost = _contentHost;
        }

        ElementCompositionPreview.SetIsTranslationEnabled(_surfaceVisualHost, true);

        // Wire keyboard-only focus ring tracking automatically on the root visual.
        KeyboardFocusTracker.Shared.Attach(_rootGrid);

        _rootGrid.ActualThemeChanged += OnActualThemeChanged;
        _rootGrid.PointerPressed += OnRootPointerPressed;
        _rootGrid.PointerMoved += OnRootPointerMoved;
        _rootGrid.PointerReleased += OnRootPointerReleased;
        _rootGrid.PointerCaptureLost += OnRootPointerCaptureLost;

        if (_fitsHeight)
        {
            _contentHost.SizeChanged += OnContentSizeChanged;
        }

        Content = _rootGrid;

        _appWindow.Changed += OnAppWindowChanged;
        Closed += OnWindowClosed;

        ApplyThemeColors();
        ApplyDwmAttributes();
    }

    /// <summary>Looks up a registered ordinary WinUI 3 <see cref="Window"/> by its native HWND.</summary>
    public static Window? FromWindowHwnd(IntPtr hwnd)
    {
        if (hwnd != IntPtr.Zero &&
            RegisteredWindows.TryGetValue(hwnd, out WeakReference<Window>? weak) &&
            weak.TryGetTarget(out Window? window))
        {
            return window;
        }
        return null;
    }

    /// <summary>Looks up a live <see cref="DeskPanelWindow"/> by its native HWND.</summary>
    public static DeskPanelWindow? FromHwnd(IntPtr hwnd)
    {
        if (hwnd != IntPtr.Zero &&
            LiveWindows.TryGetValue(hwnd, out WeakReference<DeskPanelWindow>? weak) &&
            weak.TryGetTarget(out DeskPanelWindow? window) &&
            !window._isClosed)
        {
            return window;
        }
        return null;
    }

    /// <summary>Measures the desired DIP size of the window's content.</summary>
    public SizeF MeasureContent(double maxWidth = double.PositiveInfinity, double maxHeight = double.PositiveInfinity)
    {
        FrameworkElement target = (FrameworkElement?)_groundBorder ?? _contentHost;
        target.Measure(new Size(maxWidth, maxHeight));
        Size desired = target.DesiredSize;
        return new SizeF(Math.Ceiling(desired.Width), Math.Ceiling(desired.Height));
    }

    /// <summary>Positions and resizes the window in DIP screen coordinates without stealing focus.</summary>
    public void StandAt(RectF dipFrame)
    {
        if (_isClosed) return;
        _targetFrame = dipFrame;
        if (_isGrowing) return;
        MoveNative(dipFrame, show: false, activate: false);
    }

    /// <summary>
    /// Adjusts the window height while anchoring <paramref name="anchorEdge"/> (Top keeps MinY fixed;
    /// Bottom keeps MaxY fixed), clamped within <paramref name="screenWorkArea"/>.
    /// </summary>
    public void FitHeight(double dipHeight, VerticalEdge anchorEdge, RectF screenWorkArea)
    {
        if (_isClosed || dipHeight <= 0) return;
        RectF old = _isGrowing ? _targetFrame : DipFrame;
        if (old.Width <= 0 || Math.Abs(old.Height - dipHeight) < 0.5) return;

        double y = anchorEdge == VerticalEdge.Top ? old.MinY : old.MaxY - dipHeight;
        if (!screenWorkArea.IsEmpty && dipHeight <= screenWorkArea.Height)
        {
            double minY = Math.Min(screenWorkArea.MinY, old.MinY);
            double maxY = Math.Max(screenWorkArea.MaxY, old.MaxY) - dipHeight;
            y = Math.Clamp(y, minY, Math.Max(minY, maxY));
        }

        StandAt(new RectF(old.MinX, y, old.Width, dipHeight));
    }

    /// <summary>Brings the window to the front and gives it keyboard focus (when <see cref="TakesKeys"/> is true).</summary>
    public void FocusWindow()
    {
        if (_isClosed) return;
        if (!_takesKeys)
        {
            ShowNoActivate();
            return;
        }
        _appWindow.Show(activateWindow: true);
        SetForegroundWindow(_hwnd);
        _isShown = true;
    }

    /// <summary>Shows the window topmost without stealing keyboard focus.</summary>
    public void ShowNoActivate()
    {
        if (_isClosed) return;
        _appWindow.Show(activateWindow: false);
        ShowWindow(_hwnd, SwShowNoActivate);
        SetWindowPos(_hwnd, HwndTopMost, 0, 0, 0, 0, SwpNoMove | SwpNoSize | SwpNoActivate | SwpShowWindow | SwpNoOwnerZOrder);
        _isShown = true;
    }

    /// <summary>Hides the window immediately without animation.</summary>
    public void HideImmediate()
    {
        CancelArrival();
        if (_isClosed) return;
        _isShown = false;
        _appWindow.Hide();
        ShowWindow(_hwnd, SwHide);
    }

    /// <summary>
    /// Pill / CopiedNote arrival: 160ms fade-in + 4px upward rise (or 150ms crossfade under ReduceMotion).
    /// Never steals focus when <see cref="TakesKeys"/> is false.
    /// </summary>
    public void ShowRise(RectF frame)
    {
        if (_isClosed) return;
        CancelArrival();
        IgnoresMouseEvents = false;
        _targetFrame = frame;

        Visual visual = ElementCompositionPreview.GetElementVisual(_surfaceVisualHost);
        Compositor compositor = visual.Compositor;
        visual.StopAnimation("Opacity");
        visual.StopAnimation("Translation");
        visual.StopAnimation("Scale");
        visual.Scale = Vector3.One;
        visual.Opacity = 0f;

        MoveNative(frame, show: true, activate: false);

        bool reduce = ArcMotion.ReduceMotion;
        TimeSpan duration = reduce ? ArcMotion.Reduced : ArcMotion.Fast;

        var fade = compositor.CreateScalarKeyFrameAnimation();
        fade.InsertKeyFrame(0f, 0f);
        fade.InsertKeyFrame(1f, 1f, reduce ? compositor.CreateLinearEasingFunction() : ArcMotion.EaseStandard(compositor));
        fade.Duration = duration;
        visual.StartAnimation("Opacity", fade);

        if (reduce)
        {
            visual.Properties.InsertVector3("Translation", Vector3.Zero);
        }
        else
        {
            var rise = compositor.CreateVector3KeyFrameAnimation();
            rise.InsertKeyFrame(0f, new Vector3(0f, 4f, 0f));
            rise.InsertKeyFrame(1f, Vector3.Zero, ArcMotion.EaseStandard(compositor));
            rise.Duration = duration;
            visual.StartAnimation("Translation", rise);
        }
    }

    /// <summary>
    /// Panel / Menu arrival: 160ms fade-in + 5px directional slide + 0.97 -> 1.0 scale around
    /// <paramref name="anchorNormalized"/> (clamped to 0..1). Respects ReduceMotion.
    /// </summary>
    public void ShowOpen(RectF frame, PointF anchorNormalized, bool activate = false)
    {
        if (_isClosed) return;
        CancelArrival();
        IgnoresMouseEvents = false;
        _targetFrame = frame;

        Visual visual = ElementCompositionPreview.GetElementVisual(_surfaceVisualHost);
        Compositor compositor = visual.Compositor;
        visual.StopAnimation("Opacity");
        visual.StopAnimation("Translation");
        visual.StopAnimation("Scale");
        visual.Opacity = 0f;

        MoveNative(frame, show: true, activate: activate && _takesKeys);

        bool reduce = ArcMotion.ReduceMotion;
        TimeSpan duration = reduce ? ArcMotion.Reduced : ArcMotion.Fast;

        var fade = compositor.CreateScalarKeyFrameAnimation();
        fade.InsertKeyFrame(0f, 0f);
        fade.InsertKeyFrame(1f, 1f, reduce ? compositor.CreateLinearEasingFunction() : ArcMotion.EaseStandard(compositor));
        fade.Duration = duration;
        visual.StartAnimation("Opacity", fade);

        if (reduce)
        {
            visual.Properties.InsertVector3("Translation", Vector3.Zero);
            visual.Scale = Vector3.One;
            return;
        }

        float cx = (float)(Math.Clamp(anchorNormalized.X, 0.0, 1.0) * Math.Max(1.0, frame.Width));
        float cy = (float)(Math.Clamp(anchorNormalized.Y, 0.0, 1.0) * Math.Max(1.0, frame.Height));
        visual.CenterPoint = new Vector3(cx, cy, 0f);

        // Y-down: when anchored at Top (opening downward), start 5px higher (-5) and slide down to 0.
        // When anchored at Bottom (opening upward), start 5px lower (+5) and slide up to 0.
        float startY = FixedEdge == VerticalEdge.Top ? -5f : 5f;
        var slide = compositor.CreateVector3KeyFrameAnimation();
        slide.InsertKeyFrame(0f, new Vector3(0f, startY, 0f));
        slide.InsertKeyFrame(1f, Vector3.Zero, ArcMotion.EaseStandard(compositor));
        slide.Duration = duration;
        visual.StartAnimation("Translation", slide);

        var scale = compositor.CreateVector3KeyFrameAnimation();
        scale.InsertKeyFrame(0f, new Vector3(0.97f, 0.97f, 1f));
        scale.InsertKeyFrame(1f, Vector3.One, ArcMotion.EaseStandard(compositor));
        scale.Duration = duration;
        visual.StartAnimation("Scale", scale);
    }

    /// <summary>
    /// Pill -> Panel morph: smoothly interpolates the window frame from <paramref name="fromFrame"/>
    /// to <paramref name="toFrame"/> while revealing its content. Respects ReduceMotion.
    /// </summary>
    public void ShowGrow(RectF fromFrame, RectF toFrame, bool activate = true, Action<double, double>? onStep = null)
    {
        if (_isClosed) return;
        CancelArrival();
        IgnoresMouseEvents = false;
        _targetFrame = toFrame;

        Visual visual = ElementCompositionPreview.GetElementVisual(_surfaceVisualHost);
        Compositor compositor = visual.Compositor;
        visual.StopAnimation("Opacity");
        visual.StopAnimation("Translation");
        visual.StopAnimation("Scale");
        visual.Properties.InsertVector3("Translation", Vector3.Zero);
        visual.Scale = Vector3.One;

        if (ArcMotion.ReduceMotion || fromFrame.IsEmpty)
        {
            MoveNative(toFrame, show: true, activate: activate && _takesKeys);
            onStep?.Invoke(1.0, 1.0);

            var fade = compositor.CreateScalarKeyFrameAnimation();
            fade.InsertKeyFrame(0f, 0f);
            fade.InsertKeyFrame(1f, 1f, compositor.CreateLinearEasingFunction());
            fade.Duration = ArcMotion.Reduced;
            visual.StartAnimation("Opacity", fade);
            return;
        }

        _isGrowing = true;
        MoveNative(fromFrame, show: true, activate: activate && _takesKeys);
        onStep?.Invoke(0.0, 0.0);

        // Smooth content opacity reveal starting slightly after the morph begins.
        var reveal = compositor.CreateScalarKeyFrameAnimation();
        reveal.InsertKeyFrame(0f, 0.15f);
        reveal.InsertKeyFrame(1f, 1f, ArcMotion.EaseStandard(compositor));
        reveal.DelayTime = TimeSpan.FromMilliseconds(40);
        reveal.DelayBehavior = AnimationDelayBehavior.SetInitialValueBeforeDelay;
        reveal.Duration = ArcMotion.Fast;
        visual.StartAnimation("Opacity", reveal);

        var cts = new CancellationTokenSource();
        _arrivalCts = cts;
        var sw = Stopwatch.StartNew();
        const double totalSeconds = 0.28; // crisp critically-damped frame settle

        void FinishGrow()
        {
            if (!_isGrowing) return;
            _isGrowing = false;
            if (_growRenderingHandler is not null)
            {
                CompositionTarget.Rendering -= _growRenderingHandler;
                _growRenderingHandler = null;
            }
            if (!_isClosed && !cts.IsCancellationRequested)
            {
                MoveNative(_targetFrame, show: false, activate: false);
                onStep?.Invoke(1.0, 1.0);
            }
        }

        _growRenderingHandler = (_, _) =>
        {
            if (_isClosed || cts.IsCancellationRequested)
            {
                FinishGrow();
                return;
            }

            double t = sw.Elapsed.TotalSeconds;
            if (t >= totalSeconds)
            {
                FinishGrow();
                return;
            }

            double p = EaseOutCubicBezier(t / totalSeconds);
            double shown = EaseOutCubicBezier(Math.Clamp((t - 0.04) / 0.16, 0.0, 1.0));
            RectF now = new(
                Lerp(fromFrame.MinX, _targetFrame.MinX, p),
                Lerp(fromFrame.MinY, _targetFrame.MinY, p),
                Lerp(fromFrame.Width, _targetFrame.Width, p),
                Lerp(fromFrame.Height, _targetFrame.Height, p));

            MoveNative(now, show: false, activate: false);
            onStep?.Invoke(p, shown);
        };

        CompositionTarget.Rendering += _growRenderingHandler;

        // Safety fallback if display sleeps or rendering pauses.
        DispatcherQueue? dq = DispatcherQueue;
        _ = Task.Delay(TimeSpan.FromMilliseconds(500), cts.Token).ContinueWith(t =>
        {
            if (t.IsCanceled) return;
            dq?.TryEnqueue(FinishGrow);
        }, TaskScheduler.Default);
    }

    /// <summary>
    /// Fades out over 120ms (<see cref="ArcMotion.Instant"/>) and then hides the window.
    /// Pointer events are ignored immediately so no second click lands while leaving.
    /// </summary>
    public Task LeaveAsync(Action? onDone = null, bool goesBack = false)
    {
        CancelArrival();
        if (_isClosed || !_isShown)
        {
            HideImmediate();
            onDone?.Invoke();
            return Task.CompletedTask;
        }

        IgnoresMouseEvents = true;

        var tcs = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        int completed = 0;

        void Complete()
        {
            if (Interlocked.Exchange(ref completed, 1) != 0) return;
            if (!_isClosed)
            {
                HideImmediate();
                Visual v = ElementCompositionPreview.GetElementVisual(_surfaceVisualHost);
                v.StopAnimation("Opacity");
                v.StopAnimation("Translation");
                v.Opacity = 1f;
                v.Properties.InsertVector3("Translation", Vector3.Zero);
                IgnoresMouseEvents = false;
            }
            onDone?.Invoke();
            tcs.TrySetResult();
        }

        Visual visual = ElementCompositionPreview.GetElementVisual(_surfaceVisualHost);
        Compositor compositor = visual.Compositor;
        bool reduce = ArcMotion.ReduceMotion;
        TimeSpan duration = ArcMotion.Instant; // 120ms

        CompositionScopedBatch batch = compositor.CreateScopedBatch(CompositionBatchTypes.Animation);

        var fade = compositor.CreateScalarKeyFrameAnimation();
        fade.InsertKeyFrame(1f, 0f, reduce ? compositor.CreateLinearEasingFunction() : ArcMotion.EaseStandard(compositor));
        fade.Duration = duration;
        visual.StartAnimation("Opacity", fade);

        if (goesBack && !reduce)
        {
            float backY = FixedEdge == VerticalEdge.Top ? -2.5f : 2.5f;
            var slide = compositor.CreateVector3KeyFrameAnimation();
            slide.InsertKeyFrame(1f, new Vector3(0f, backY, 0f), ArcMotion.EaseStandard(compositor));
            slide.Duration = duration;
            visual.StartAnimation("Translation", slide);
        }

        DispatcherQueue? dq = DispatcherQueue;
        batch.Completed += (_, _) =>
        {
            if (dq is not null) dq.TryEnqueue(Complete);
            else Complete();
        };
        batch.End();

        // Safety fallback if compositor drops batch completion on an occluded window.
        _ = Task.Delay(TimeSpan.FromMilliseconds(260)).ContinueWith(_ =>
        {
            if (Volatile.Read(ref completed) == 0)
            {
                if (dq is not null) dq.TryEnqueue(Complete);
                else Complete();
            }
        }, TaskScheduler.Default);

        return tcs.Task;
    }

    // -------------------------------------------------------------------------
    // Monitor & DPI Coordinate Helpers (Y-down DIPs <-> Physical Pixels)
    // -------------------------------------------------------------------------

    /// <summary>Returns the work area (in DIPs) of the monitor containing <paramref name="anchorDip"/> (or <paramref name="preferredMonitor"/> when provided).</summary>
    public static RectF GetWorkAreaDip(RectF? anchorDip = null, IntPtr preferredMonitor = 0)
    {
        if (preferredMonitor != IntPtr.Zero)
        {
            return GetMonitorWorkAreaDip(preferredMonitor);
        }

        if (anchorDip is { } a)
        {
            return FindMonitorForDipRect(a).DipWork;
        }

        IntPtr hMon = MonitorFromPoint(new POINT { X = 0, Y = 0 }, MonitorDefaultToNearest);
        return GetMonitorWorkAreaDip(hMon);
    }

    /// <summary>Resolves the native monitor handle for a source window handle (or zero if invalid).</summary>
    public static IntPtr GetMonitorForWindow(IntPtr hwnd) =>
        hwnd != IntPtr.Zero ? MonitorFromWindow(hwnd, MonitorDefaultToNearest) : IntPtr.Zero;

    /// <summary>Returns the work area (in DIPs) of the monitor containing the specified HWND.</summary>
    public static RectF GetWorkAreaDipForWindow(IntPtr hwnd)
    {
        IntPtr hMon = MonitorFromWindow(hwnd, MonitorDefaultToNearest);
        return GetMonitorWorkAreaDip(hMon);
    }

    /// <summary>Returns the work area (in DIPs) of the monitor containing the physical screen point.</summary>
    public static RectF GetWorkAreaDipForPhysicalPoint(int physX, int physY)
    {
        IntPtr hMon = MonitorFromPoint(new POINT { X = physX, Y = physY }, MonitorDefaultToNearest);
        return GetMonitorWorkAreaDip(hMon);
    }

    /// <summary>Returns the current cursor position in DIPs.</summary>
    public static PointF GetCursorPositionDip()
    {
        if (!GetCursorPos(out POINT pt))
        {
            return new PointF(0, 0);
        }
        IntPtr hMon = MonitorFromPoint(pt, MonitorDefaultToNearest);
        double scale = GetMonitorDpiScale(hMon);
        return new PointF(pt.X / scale, pt.Y / scale);
    }

    /// <summary>Converts a physical pixel RECT to a DIP RectF using the specified scale.</summary>
    public static RectF PhysicalToDip(int left, int top, int right, int bottom, double scale)
    {
        double s = scale > 0 ? scale : 1.0;
        return new RectF(left / s, top / s, (right - left) / s, (bottom - top) / s);
    }

    /// <summary>Returns the DPI scale factor for an HWND.</summary>
    public static double GetWindowDpiScale(IntPtr hwnd)
    {
        if (hwnd == IntPtr.Zero) return 1.0;
        uint dpi = GetDpiForWindow(hwnd);
        return dpi > 0 ? dpi / 96.0 : 1.0;
    }

    /// <summary>Returns the DPI scale factor for the monitor at a physical pixel point.</summary>
    public static double GetMonitorDpiScaleForPhysicalPoint(int physX, int physY)
    {
        IntPtr hMon = MonitorFromPoint(new POINT { X = physX, Y = physY }, MonitorDefaultToNearest);
        return GetMonitorDpiScale(hMon);
    }

    private static RectF GetMonitorWorkAreaDip(IntPtr hMon)
    {
        var info = new MONITORINFO { cbSize = (uint)Marshal.SizeOf<MONITORINFO>() };
        if (hMon != IntPtr.Zero && GetMonitorInfoW(hMon, ref info))
        {
            double scale = GetMonitorDpiScale(hMon);
            return PhysicalToDip(info.rcWork, scale);
        }
        return new RectF(0, 0, 1920, 1040);
    }

    private static double GetMonitorDpiScale(IntPtr hMon)
    {
        if (hMon != IntPtr.Zero)
        {
            try
            {
                if (GetDpiForMonitor(hMon, MdtEffectiveDpi, out uint dpiX, out _) == 0 && dpiX > 0)
                {
                    return dpiX / 96.0;
                }
            }
            catch
            {
                // Fallback below.
            }
        }
        return 1.0;
    }

    private readonly record struct MonitorGeometry(
        IntPtr Handle,
        double Scale,
        RectF DipMonitor,
        RectF DipWork);

    private static List<MonitorGeometry> EnumerateMonitors()
    {
        var monitors = new List<MonitorGeometry>(4);
        MonitorEnumProc callback = (hMon, _, _, _) =>
        {
            var info = new MONITORINFO { cbSize = (uint)Marshal.SizeOf<MONITORINFO>() };
            if (GetMonitorInfoW(hMon, ref info))
            {
                double scale = GetMonitorDpiScale(hMon);
                monitors.Add(new MonitorGeometry(
                    hMon,
                    scale,
                    PhysicalToDip(info.rcMonitor, scale),
                    PhysicalToDip(info.rcWork, scale)));
            }
            return true;
        };

        EnumDisplayMonitors(IntPtr.Zero, IntPtr.Zero, callback, IntPtr.Zero);
        GC.KeepAlive(callback);
        return monitors;
    }

    /// <summary>
    /// Resolves which monitor owns <paramref name="dipRect"/> by comparing against each monitor's own
    /// consistent DIP rect (<c>PhysicalToDip(rcMonitor/rcWork, monScale)</c>), avoiding mixing primary-monitor
    /// scale with secondary-monitor coordinates.
    /// </summary>
    private static MonitorGeometry FindMonitorForDipRect(RectF dipRect, IntPtr preferredMonitor = default)
    {
        List<MonitorGeometry> monitors = EnumerateMonitors();
        if (monitors.Count == 0)
        {
            IntPtr fallbackMon = MonitorFromPoint(new POINT { X = 0, Y = 0 }, MonitorDefaultToNearest);
            double fallbackScale = GetMonitorDpiScale(fallbackMon);
            RectF fallbackWork = GetMonitorWorkAreaDip(fallbackMon);
            return new MonitorGeometry(fallbackMon, fallbackScale, fallbackWork, fallbackWork);
        }

        if (monitors.Count == 1)
        {
            return monitors[0];
        }

        var center = new PointF(dipRect.MidX, dipRect.MidY);
        var candidates = new List<MonitorGeometry>(monitors.Count);
        foreach (MonitorGeometry mon in monitors)
        {
            if (mon.DipWork.Contains(center) || mon.DipMonitor.Contains(center))
            {
                candidates.Add(mon);
            }
        }

        if (candidates.Count == 1)
        {
            return candidates[0];
        }

        IntPtr cursorMonitor = GetCursorPos(out POINT cursorPt)
            ? MonitorFromPoint(cursorPt, MonitorDefaultToNearest)
            : IntPtr.Zero;

        if (candidates.Count > 1)
        {
            // Mixed-DPI monitors can overlap in DIP space. Break ties by work-area containment/overlap,
            // then preferred window monitor, then cursor monitor, then closest work-area center.
            double bestOverlap = -1.0;
            var top = new List<MonitorGeometry>(candidates.Count);
            foreach (MonitorGeometry mon in candidates)
            {
                double overlap = dipRect.IsEmpty
                    ? (mon.DipWork.Contains(center) ? 1.0 : 0.0)
                    : (dipRect.Intersect(mon.DipWork) is { } inter ? inter.Width * inter.Height : 0.0);

                if (overlap > bestOverlap + 0.5)
                {
                    bestOverlap = overlap;
                    top.Clear();
                    top.Add(mon);
                }
                else if (Math.Abs(overlap - bestOverlap) <= 0.5)
                {
                    top.Add(mon);
                }
            }

            if (top.Count == 1) return top[0];

            if (preferredMonitor != IntPtr.Zero)
            {
                foreach (MonitorGeometry mon in top)
                {
                    if (mon.Handle == preferredMonitor) return mon;
                }
            }

            if (cursorMonitor != IntPtr.Zero)
            {
                foreach (MonitorGeometry mon in top)
                {
                    if (mon.Handle == cursorMonitor) return mon;
                }
            }

            MonitorGeometry closest = top[0];
            double closestDist = DistanceSquaredToPoint(center, new PointF(closest.DipWork.MidX, closest.DipWork.MidY));
            for (int i = 1; i < top.Count; i++)
            {
                double d = DistanceSquaredToPoint(center, new PointF(top[i].DipWork.MidX, top[i].DipWork.MidY));
                if (d < closestDist)
                {
                    closestDist = d;
                    closest = top[i];
                }
            }
            return closest;
        }

        // Point lies outside every monitor's DIP bounds: pick nearest monitor in DIP space.
        MonitorGeometry nearest = monitors[0];
        double bestDist = DistanceSquaredToRect(center, nearest.DipMonitor);
        for (int i = 1; i < monitors.Count; i++)
        {
            double d = DistanceSquaredToRect(center, monitors[i].DipMonitor);
            if (d < bestDist - 0.5 ||
                (Math.Abs(d - bestDist) <= 0.5 &&
                 ((preferredMonitor != IntPtr.Zero && monitors[i].Handle == preferredMonitor) ||
                  (cursorMonitor != IntPtr.Zero && monitors[i].Handle == cursorMonitor))))
            {
                bestDist = d;
                nearest = monitors[i];
            }
        }
        return nearest;
    }

    private static double DistanceSquaredToRect(PointF pt, RectF rect)
    {
        double dx = pt.X < rect.MinX ? rect.MinX - pt.X : pt.X > rect.MaxX ? pt.X - rect.MaxX : 0.0;
        double dy = pt.Y < rect.MinY ? rect.MinY - pt.Y : pt.Y > rect.MaxY ? pt.Y - rect.MaxY : 0.0;
        return dx * dx + dy * dy;
    }

    private static double DistanceSquaredToPoint(PointF a, PointF b)
    {
        double dx = a.X - b.X;
        double dy = a.Y - b.Y;
        return dx * dx + dy * dy;
    }

    private static double GetMonitorDpiScaleForRect(RECT rect)
    {
        IntPtr hMon = MonitorFromRect(ref rect, MonitorDefaultToNearest);
        return GetMonitorDpiScale(hMon);
    }

    private static RectF PhysicalToDip(RECT rect, double scale) =>
        PhysicalToDip(rect.Left, rect.Top, rect.Right, rect.Bottom, scale);

    // -------------------------------------------------------------------------
    // Window Configuration, DWM & Subclassing
    // -------------------------------------------------------------------------

    private void ConfigureAppWindow()
    {
        _appWindow.IsShownInSwitchers = false;

        if (_appWindow.Presenter is OverlappedPresenter presenter)
        {
            presenter.IsResizable = false;
            presenter.IsMaximizable = false;
            presenter.IsMinimizable = false;
            presenter.SetBorderAndTitleBar(hasBorder: true, hasTitleBar: false);
            presenter.IsAlwaysOnTop = true;
        }
    }

    private void ApplyExtendedStyles()
    {
        if (_isClosed || _hwnd == IntPtr.Zero) return;

        nint exStyle = GetWindowLongPtrW(_hwnd, GwlExStyle);
        exStyle |= WsExToolWindow | WsExTopMost;
        exStyle &= ~WsExAppWindow;

        if (_takesKeys)
            exStyle &= ~WsExNoActivate;
        else
            exStyle |= WsExNoActivate;

        if (_ignoresMouseEvents)
            exStyle |= WsExTransparent;
        else
            exStyle &= ~WsExTransparent;

        SetWindowLongPtrW(_hwnd, GwlExStyle, exStyle);
        SetWindowPos(_hwnd, IntPtr.Zero, 0, 0, 0, 0, SwpNoMove | SwpNoSize | SwpNoZOrder | SwpNoActivate | SwpFrameChanged);
    }

    private void ApplyDwmAttributes()
    {
        if (_isClosed || _hwnd == IntPtr.Zero) return;

        ElementTheme theme = _rootGrid.ActualTheme;
        uint darkMode = ArcTheme.IsDark(theme) ? 1u : 0u;
        _ = DwmSetWindowAttribute(_hwnd, DwmwaUseImmersiveDarkMode, ref darkMode, sizeof(uint));

        uint cornerPref = _cornerRadius > 0 ? DwmwcpRound : DwmwcpDoNotRound;
        _ = DwmSetWindowAttribute(_hwnd, DwmwaWindowCornerPreference, ref cornerPref, sizeof(uint));

        Color borderColor = ArcTheme.RaisedBorder(theme);
        uint colorRef = (uint)(borderColor.R | (borderColor.G << 8) | (borderColor.B << 16));
        _ = DwmSetWindowAttribute(_hwnd, DwmwaBorderColor, ref colorRef, sizeof(uint));
    }

    private void ApplyThemeColors()
    {
        if (_groundBorder is null) return;
        ElementTheme theme = _rootGrid.ActualTheme;
        var raised = ArcTheme.RaisedBrush(theme);
        _rootGrid.Background = raised;
        _groundBorder.Background = raised;
        _groundBorder.BorderBrush = ArcTheme.RaisedBorderBrush(theme);
    }

    private void OnActualThemeChanged(FrameworkElement sender, object args)
    {
        ApplyThemeColors();
        ApplyDwmAttributes();
    }

    private void MoveNative(RectF dipFrame, bool show, bool activate)
    {
        if (_isClosed || _hwnd == IntPtr.Zero) return;

        double targetScale;
        if (AnchorMonitor != IntPtr.Zero)
        {
            targetScale = GetMonitorDpiScale(AnchorMonitor);
        }
        else
        {
            IntPtr preferredMonitor = _isShown
                ? MonitorFromWindow(_hwnd, MonitorDefaultToNearest)
                : IntPtr.Zero;
            MonitorGeometry target = FindMonitorForDipRect(dipFrame, preferredMonitor);
            targetScale = target.Scale;
        }

        int cx = (int)Math.Round(dipFrame.MinX * targetScale);
        int cy = (int)Math.Round(dipFrame.MinY * targetScale);
        int cw = Math.Max(1, (int)Math.Round(dipFrame.Width * targetScale));
        int ch = Math.Max(1, (int)Math.Round(dipFrame.Height * targetScale));

        var (insetL, insetT, insetR, insetB) = GetNonClientInsets(targetScale);
        int x = cx - insetL;
        int y = cy - insetT;
        int w = cw + insetL + insetR;
        int h = ch + insetT + insetB;

        _isFitting = true;
        try
        {
            // Position and size BEFORE showing so the window never flashes at (0,0) or default size.
            uint preFlags = SwpNoActivate | SwpNoOwnerZOrder;
            SetWindowPos(_hwnd, HwndTopMost, x, y, w, h, preFlags);

            // Re-measure non-client insets after WM_NCCALCSIZE on first move or DPI transition so
            // the client area always matches dipFrame exactly without clipping the right/bottom edge.
            var (actualL, actualT, actualR, actualB) = GetNonClientInsets(targetScale);
            if (actualL != insetL || actualT != insetT || actualR != insetR || actualB != insetB)
            {
                SetWindowPos(
                    _hwnd,
                    HwndTopMost,
                    cx - actualL,
                    cy - actualT,
                    cw + actualL + actualR,
                    ch + actualT + actualB,
                    preFlags);
            }

            if (show && !_isShown)
            {
                _appWindow.Show(activateWindow: activate && _takesKeys);
                _isShown = true;
            }

            if (show)
            {
                uint showFlags = SwpNoMove | SwpNoSize | SwpNoOwnerZOrder | SwpShowWindow;
                if (!activate || !_takesKeys) showFlags |= SwpNoActivate;
                SetWindowPos(_hwnd, HwndTopMost, 0, 0, 0, 0, showFlags);

                if (activate && _takesKeys)
                {
                    SetForegroundWindow(_hwnd);
                }
            }
        }
        finally
        {
            _isFitting = false;
        }
    }

    private bool TryGetClientScreenRect(out RECT clientScreen)
    {
        clientScreen = default;
        if (!GetClientRect(_hwnd, out RECT cr) || cr.Right <= cr.Left || cr.Bottom <= cr.Top)
            return false;

        var origin = new POINT { X = cr.Left, Y = cr.Top };
        if (!ClientToScreen(_hwnd, ref origin))
            return false;

        clientScreen = new RECT
        {
            Left = origin.X,
            Top = origin.Y,
            Right = origin.X + (cr.Right - cr.Left),
            Bottom = origin.Y + (cr.Bottom - cr.Top),
        };
        return true;
    }

    private (int Left, int Top, int Right, int Bottom) GetNonClientInsets(double targetScale)
    {
        if (!GetWindowRect(_hwnd, out RECT wr) || !TryGetClientScreenRect(out RECT cr))
            return (0, 0, 0, 0);

        int rawL = Math.Max(0, cr.Left - wr.Left);
        int rawT = Math.Max(0, cr.Top - wr.Top);
        int rawR = Math.Max(0, wr.Right - cr.Right);
        int rawB = Math.Max(0, wr.Bottom - cr.Bottom);

        double curScale = GetWindowDpiScale(_hwnd);
        if (curScale > 0.01 && Math.Abs(targetScale - curScale) > 0.01)
        {
            double ratio = targetScale / curScale;
            rawL = (int)Math.Round(rawL * ratio);
            rawT = (int)Math.Round(rawT * ratio);
            rawR = (int)Math.Round(rawR * ratio);
            rawB = (int)Math.Round(rawB * ratio);
        }

        return (rawL, rawT, rawR, rawB);
    }

    private void CancelArrival()
    {
        _isGrowing = false;
        if (_growRenderingHandler is not null)
        {
            CompositionTarget.Rendering -= _growRenderingHandler;
            _growRenderingHandler = null;
        }
        if (_arrivalCts is not null)
        {
            _arrivalCts.Cancel();
            _arrivalCts.Dispose();
            _arrivalCts = null;
        }
    }

    private void OnContentSizeChanged(object sender, SizeChangedEventArgs e)
    {
        if (!_fitsHeight || !_isShown || _isClosed || _isDraggingWindow) return;
        double desiredHeight = Math.Ceiling(e.NewSize.Height);
        if (desiredHeight <= 0) return;

        RectF workArea = GetWorkAreaDipForWindow(_hwnd);
        FitHeight(desiredHeight, FixedEdge, workArea);
    }

    private void OnAppWindowChanged(AppWindow sender, AppWindowChangedEventArgs args)
    {
        if (_isClosed) return;
        if (args.DidPositionChange || args.DidSizeChange)
        {
            FrameMoved?.Invoke(this, DipFrame);
        }
    }

    // -------------------------------------------------------------------------
    // Background Dragging (IsDraggable)
    // -------------------------------------------------------------------------

    private void OnRootPointerPressed(object sender, PointerRoutedEventArgs e)
    {
        if (!IsDraggable || _isClosed) return;
        var pt = e.GetCurrentPoint(_rootGrid);
        if (!pt.Properties.IsLeftButtonPressed) return;
        if (IsInsideInteractiveControl(e.OriginalSource as DependencyObject)) return;

        if (!GetCursorPos(out _dragStartCursor) || !GetWindowRect(_hwnd, out _dragStartWindowRect))
            return;

        _isDraggingWindow = true;
        _dragPointerId = e.Pointer.PointerId;
        _rootGrid.CapturePointer(e.Pointer);
        e.Handled = true;
    }

    private void OnRootPointerMoved(object sender, PointerRoutedEventArgs e)
    {
        if (!_isDraggingWindow || e.Pointer.PointerId != _dragPointerId || _isClosed) return;
        if (!GetCursorPos(out POINT current)) return;

        int newX = _dragStartWindowRect.Left + (current.X - _dragStartCursor.X);
        int newY = _dragStartWindowRect.Top + (current.Y - _dragStartCursor.Y);

        SetWindowPos(_hwnd, HwndTopMost, newX, newY, 0, 0, SwpNoSize | SwpNoActivate | SwpNoOwnerZOrder);
        _targetFrame = DipFrame;
        FrameDragged?.Invoke(this, _targetFrame);
        e.Handled = true;
    }

    private void OnRootPointerReleased(object sender, PointerRoutedEventArgs e)
    {
        if (!_isDraggingWindow || e.Pointer.PointerId != _dragPointerId) return;
        EndDrag(e.Pointer);
        e.Handled = true;
    }

    private void OnRootPointerCaptureLost(object sender, PointerRoutedEventArgs e)
    {
        if (!_isDraggingWindow || e.Pointer.PointerId != _dragPointerId) return;
        EndDrag(e.Pointer);
    }

    private void EndDrag(Pointer pointer)
    {
        _isDraggingWindow = false;
        _rootGrid.ReleasePointerCapture(pointer);
        if (!_isClosed)
        {
            _targetFrame = DipFrame;
            FrameDragged?.Invoke(this, _targetFrame);
        }
    }

    private static bool IsInsideInteractiveControl(DependencyObject? source)
    {
        DependencyObject? current = source;
        while (current is not null)
        {
            if (current is ButtonBase or TextBox or PasswordBox or RichEditBox or
                Slider or ScrollBar or Selector or ToggleSwitch or DeskSwitch or
                ArcSegments or ComboBox or AutoSuggestBox)
            {
                return true;
            }
            current = VisualTreeHelper.GetParent(current);
        }
        return false;
    }

    // -------------------------------------------------------------------------
    // Win32 Subclass WndProc
    // -------------------------------------------------------------------------

    private IntPtr SubclassWindowProc(IntPtr hWnd, uint uMsg, IntPtr wParam, IntPtr lParam, nuint uIdSubclass, nuint dwRefData)
    {
        if (uMsg == WmMouseActivate && !_takesKeys)
        {
            return new IntPtr(MaNoActivate);
        }

        if (uMsg == WmActivate)
        {
            int state = (int)(wParam.ToInt64() & 0xFFFF);
            bool isActive = state != 0;
            ActivationChanged?.Invoke(this, isActive);
        }
        else if (uMsg == WmDpiChanged)
        {
            ApplyDwmAttributes();
        }
        else if (uMsg == WmNcDestroy)
        {
            DetachSubclass();
        }

        return DefSubclassProc(hWnd, uMsg, wParam, lParam);
    }

    private void DetachSubclass()
    {
        if (_isSubclassed && _hwnd != IntPtr.Zero)
        {
            _isSubclassed = false;
            RemoveWindowSubclass(_hwnd, _subclassProc, SubclassId);
        }
    }

    private void OnWindowClosed(object sender, WindowEventArgs args)
    {
        _isClosed = true;
        _isShown = false;
        CancelArrival();
        DetachSubclass();
        LiveWindows.TryRemove(_hwnd, out _);
    }

    // -------------------------------------------------------------------------
    // Math helpers
    // -------------------------------------------------------------------------

    private static double Lerp(double a, double b, double t) => a + (b - a) * t;

    /// <summary>Evaluates cubic-bezier(0.22, 1, 0.36, 1) matching ArcMotion.EaseStandard.</summary>
    private static double EaseOutCubicBezier(double t)
    {
        t = Math.Clamp(t, 0.0, 1.0);
        // Fast accurate cubic ease-out approximation close to (0.22, 1, 0.36, 1)
        double inv = 1.0 - t;
        return 1.0 - inv * inv * inv;
    }

    // -------------------------------------------------------------------------
    // P/Invoke declarations
    // -------------------------------------------------------------------------

    private delegate IntPtr SubclassProc(
        IntPtr hWnd, uint uMsg, IntPtr wParam, IntPtr lParam, nuint uIdSubclass, nuint dwRefData);

    private delegate bool MonitorEnumProc(
        IntPtr hMonitor, IntPtr hdcMonitor, IntPtr lprcMonitor, IntPtr dwData);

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
    private struct MONITORINFO
    {
        public uint cbSize;
        public RECT rcMonitor;
        public RECT rcWork;
        public uint dwFlags;
    }

    [DllImport("user32.dll", EntryPoint = "GetWindowLongPtrW", SetLastError = true)]
    private static extern nint GetWindowLongPtrW(IntPtr hWnd, int nIndex);

    [DllImport("user32.dll", EntryPoint = "SetWindowLongPtrW", SetLastError = true)]
    private static extern nint SetWindowLongPtrW(IntPtr hWnd, int nIndex, nint dwNewLong);

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool SetWindowPos(
        IntPtr hWnd, IntPtr hWndInsertAfter, int x, int y, int cx, int cy, uint uFlags);

    [DllImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);

    [DllImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool SetForegroundWindow(IntPtr hWnd);

    [DllImport("user32.dll")]
    private static extern IntPtr GetForegroundWindow();

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetWindowRect(IntPtr hWnd, out RECT lpRect);

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetClientRect(IntPtr hWnd, out RECT lpRect);

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool ClientToScreen(IntPtr hWnd, ref POINT lpPoint);

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetCursorPos(out POINT lpPoint);

    [DllImport("user32.dll")]
    private static extern uint GetDpiForWindow(IntPtr hwnd);

    [DllImport("user32.dll")]
    private static extern IntPtr MonitorFromPoint(POINT pt, uint dwFlags);

    [DllImport("user32.dll")]
    private static extern IntPtr MonitorFromRect(ref RECT lprc, uint dwFlags);

    [DllImport("user32.dll")]
    private static extern IntPtr MonitorFromWindow(IntPtr hwnd, uint dwFlags);

    [DllImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool EnumDisplayMonitors(
        IntPtr hdc, IntPtr lprcClip, MonitorEnumProc lpfnEnum, IntPtr dwData);

    [DllImport("user32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetMonitorInfoW(IntPtr hMonitor, ref MONITORINFO lpmi);

    [DllImport("shcore.dll")]
    private static extern int GetDpiForMonitor(IntPtr hmonitor, int dpiType, out uint dpiX, out uint dpiY);

    [DllImport("dwmapi.dll")]
    private static extern int DwmSetWindowAttribute(
        IntPtr hwnd, uint dwAttribute, ref uint pvAttribute, uint cbAttribute);

    [DllImport("comctl32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool SetWindowSubclass(
        IntPtr hWnd, SubclassProc pfnSubclass, nuint uIdSubclass, nuint dwRefData);

    [DllImport("comctl32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool RemoveWindowSubclass(
        IntPtr hWnd, SubclassProc pfnSubclass, nuint uIdSubclass);

    [DllImport("comctl32.dll")]
    private static extern IntPtr DefSubclassProc(
        IntPtr hWnd, uint uMsg, IntPtr wParam, IntPtr lParam);
}
