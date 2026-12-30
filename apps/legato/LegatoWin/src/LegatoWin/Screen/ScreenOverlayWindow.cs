#nullable enable

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.WindowsRuntime;
using System.Threading.Tasks;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoDesk;
using LegatoWin.AppState;
using LegatoWin.Design;
using LegatoWin.Menu;
using LegatoWin.Windows;
using Microsoft.UI;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Input;
using Microsoft.UI.Text;
using Microsoft.UI.Windowing;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Hosting;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Imaging;
using Microsoft.UI.Xaml.Shapes;
using Windows.Foundation;
using Windows.System;
using Windows.UI;
using Windows.UI.Core;
using WinRT.Interop;
using Path = Microsoft.UI.Xaml.Shapes.Path;

namespace LegatoWin.Screen;

/// <summary>
/// Coordinates fullscreen borderless capture overlays across every connected Windows monitor.
/// Captures displays before showing any overlay so open menus are preserved and overlays never appear in the shot.
/// Ported 1:1 from LegatoMac/Screen/ScreenOverlay.swift.
/// </summary>
public sealed class ScreenOverlayController : IDisposable
{
    private readonly DeskModel _app;
    private readonly Microsoft.UI.Dispatching.DispatcherQueue? _dispatcher;
    private readonly List<ScreenOverlayWindow> _windows = new();
    private bool _isStarting;
    private bool _disposed;

    public bool IsOpen => _isStarting || _windows.Count > 0;

    public ScreenOverlayController(DeskModel app, Microsoft.UI.Dispatching.DispatcherQueue? dispatcher = null)
    {
        _app = app;
        _dispatcher = dispatcher ?? Microsoft.UI.Dispatching.DispatcherQueue.GetForCurrentThread();
    }

    /// <summary>
    /// Captures all displays and displays the interactive selection overlay.
    /// <paramref name="onDone"/> receives the cropped <see cref="ScreenCaptureResult"/> and its DIP screen rectangle.
    /// </summary>
    public void Start(
        Action<ScreenCaptureResult, RectF> onDone,
        Action<PictureProblemKind> onFailed)
    {
        if (_disposed || IsOpen) return;
        _isStarting = true;

        _ = Task.Run(async () =>
        {
            try
            {
                IReadOnlyList<ScreenCaptureResult> captures = await _app.Desk.ScreenText
                    .CaptureAllDisplaysAsync()
                    .ConfigureAwait(false);

                RunOnUi(() =>
                {
                    _isStarting = false;
                    if (_disposed) return;
                    if (captures.Count == 0)
                    {
                        onFailed(PictureProblemKind.Failed);
                        return;
                    }
                    ShowOverlays(captures, onDone, onFailed);
                });
            }
            catch (PictureProblemException pex)
            {
                RunOnUi(() =>
                {
                    _isStarting = false;
                    if (!_disposed) onFailed(pex.Kind);
                });
            }
            catch
            {
                RunOnUi(() =>
                {
                    _isStarting = false;
                    if (!_disposed) onFailed(PictureProblemKind.Failed);
                });
            }
        });
    }

    /// <summary>Closes all active monitor overlays.</summary>
    public void Close()
    {
        if (_windows.Count == 0) return;
        var list = _windows.ToArray();
        _windows.Clear();
        foreach (ScreenOverlayWindow win in list)
        {
            try { win.CloseOverlay(); }
            catch { }
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Close();
    }

    private void ShowOverlays(
        IReadOnlyList<ScreenCaptureResult> captures,
        Action<ScreenCaptureResult, RectF> onDone,
        Action<PictureProblemKind> onFailed)
    {
        Close();
        GetCursorPos(out POINT cursorPhys);
        ScreenOverlayWindow? underCursor = null;

        foreach (ScreenCaptureResult capture in captures)
        {
            if (capture.Width <= 0 || capture.Height <= 0) continue;

            ScreenCaptureResult capturedItem = capture;
            var overlay = new ScreenOverlayWindow(
                capture: capturedItem,
                onRegionSelected: regionDip =>
                {
                    FinishSelection(capturedItem, regionDip, onDone);
                },
                onCancelAll: Close,
                onEnterPressed: () => CaptureMonitorUnderCursor(onDone));

            _windows.Add(overlay);
            overlay.ShowOverlay();

            RectF b = capturedItem.MonitorBounds;
            if (cursorPhys.X >= b.MinX && cursorPhys.X < b.MaxX &&
                cursorPhys.Y >= b.MinY && cursorPhys.Y < b.MaxY)
            {
                underCursor = overlay;
            }
        }

        if (_windows.Count == 0)
        {
            onFailed(PictureProblemKind.Failed);
            return;
        }

        (underCursor ?? _windows[0]).FocusOverlay();
    }

    private void CaptureMonitorUnderCursor(Action<ScreenCaptureResult, RectF> onDone)
    {
        if (_windows.Count == 0) return;

        GetCursorPos(out POINT cursorPhys);
        ScreenOverlayWindow target = _windows.FirstOrDefault(w =>
        {
            RectF b = w.Capture.MonitorBounds;
            return cursorPhys.X >= b.MinX && cursorPhys.X < b.MaxX &&
                   cursorPhys.Y >= b.MinY && cursorPhys.Y < b.MaxY;
        }) ?? _windows[0];

        SizeF logicalSize = target.LogicalSize;
        FinishSelection(target.Capture, new RectF(0, 0, logicalSize.Width, logicalSize.Height), onDone);
    }

    private void FinishSelection(
        ScreenCaptureResult capture,
        RectF? regionLocalDip,
        Action<ScreenCaptureResult, RectF> onDone)
    {
        Close();
        if (regionLocalDip is not { } local || local.IsEmpty) return;

        double scale = capture.DpiScale > 0 ? capture.DpiScale : 1.0;
        var screenDipSize = new SizeF(capture.MonitorBounds.Width / scale, capture.MonitorBounds.Height / scale);
        var imageSize = new SizeF(capture.Width, capture.Height);

        RectF pixelRect = DraggedFrame.Pixels(local, screenDipSize, imageSize);
        if (pixelRect.IsEmpty) return;

        ScreenCaptureResult cropped = _app.Desk.ScreenText.Crop(capture, pixelRect);
        if (cropped.Width <= 0 || cropped.Height <= 0) return;

        var screenDipBounds = new RectF(
            capture.MonitorBounds.MinX / scale,
            capture.MonitorBounds.MinY / scale,
            screenDipSize.Width,
            screenDipSize.Height);
        RectF placeDip = DraggedFrame.Place(local, screenDipBounds);

        onDone(cropped, placeDip);
    }

    private void RunOnUi(Action action)
    {
        if (_dispatcher is not null && !_dispatcher.HasThreadAccess)
            _dispatcher.TryEnqueue(() => action());
        else
            action();
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct POINT
    {
        public int X;
        public int Y;
    }

    [DllImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetCursorPos(out POINT lpPoint);
}

/// <summary>
/// Fullscreen borderless topmost overlay window for a single monitor showing a frozen screenshot,
/// 36% dark scrim with live transparent cutout while dragging, 1px white selection border,
/// and floating OverlayHint bar at 1/8 from top.
/// </summary>
public sealed class ScreenOverlayWindow : Window
{
    private const int GwlStyle = -16;
    private const int GwlExStyle = -20;
    private static readonly nint WsPopup = unchecked((nint)0x80000000);
    private const nint WsCaption = 0x00C00000;
    private const nint WsThickFrame = 0x00040000;
    private const nint WsBorder = 0x00800000;
    private const nint WsDlgFrame = 0x00400000;
    private const nint WsExToolWindow = 0x00000080;
    private const nint WsExTopMost = 0x00000008;
    private const nint WsExAppWindow = 0x00040000;

    private const uint SwpFrameChanged = 0x0020;
    private const uint SwpShowWindow = 0x0040;
    private const uint SwpNoActivate = 0x0010;
    private const uint SwpNoOwnerZOrder = 0x0200;

    private static readonly IntPtr HwndTopMost = new(-1);

    private readonly IntPtr _hwnd;
    private readonly AppWindow _appWindow;
    private readonly ScreenCaptureResult _capture;
    private readonly Action<RectF?> _onRegionSelected;
    private readonly Action _onCancelAll;
    private readonly Action _onEnterPressed;

    private readonly CrosshairGrid _root;
    private readonly Image _screenshotImage;
    private readonly Path _scrimPath;
    private readonly RectangleGeometry _fullGeometry;
    private readonly RectangleGeometry _holeGeometry;
    private readonly Border _selectionOuterShadow;
    private readonly Border _selectionBorder;
    private readonly OverlayHintBar _hintBar;

    private bool _isDragging;
    private uint _dragPointerId;
    private PointF _dragStart;
    private RectF? _dragRect;
    private bool _isClosed;

    public ScreenCaptureResult Capture => _capture;

    public SizeF LogicalSize
    {
        get
        {
            double scale = _capture.DpiScale > 0 ? _capture.DpiScale : 1.0;
            return new SizeF(_capture.MonitorBounds.Width / scale, _capture.MonitorBounds.Height / scale);
        }
    }

    public ScreenOverlayWindow(
        ScreenCaptureResult capture,
        Action<RectF?> onRegionSelected,
        Action onCancelAll,
        Action onEnterPressed)
    {
        _capture = capture;
        _onRegionSelected = onRegionSelected;
        _onCancelAll = onCancelAll;
        _onEnterPressed = onEnterPressed;

        _hwnd = WindowNative.GetWindowHandle(this);
        _appWindow = AppWindow.GetFromWindowId(Win32Interop.GetWindowIdFromWindow(_hwnd));
        Title = "Read text from the screen";

        ConfigureBorderlessFullscreen();

        _screenshotImage = new Image
        {
            Stretch = Stretch.Fill,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Stretch,
            IsHitTestVisible = false,
            Source = CreateBitmapFromCapture(capture),
        };

        _fullGeometry = new RectangleGeometry();
        _holeGeometry = new RectangleGeometry { Rect = new Rect(0, 0, 0, 0) };

        var scrimGroup = new GeometryGroup { FillRule = FillRule.EvenOdd };
        scrimGroup.Children.Add(_fullGeometry);
        scrimGroup.Children.Add(_holeGeometry);

        _scrimPath = new Path
        {
            Data = scrimGroup,
            Fill = new SolidColorBrush(Color.FromArgb(92, 0, 0, 0)), // ~36% black
            IsHitTestVisible = false,
            Opacity = 1,
        };
        ElementCompositionPreview.GetElementVisual(_scrimPath).Opacity = 0f;

        _selectionBorder = new Border
        {
            BorderThickness = new Thickness(1),
            BorderBrush = new SolidColorBrush(Microsoft.UI.Colors.White),
            Background = null,
            IsHitTestVisible = false,
        };

        _selectionOuterShadow = new Border
        {
            BorderThickness = new Thickness(1),
            BorderBrush = new SolidColorBrush(Color.FromArgb(128, 0, 0, 0)),
            Child = _selectionBorder,
            HorizontalAlignment = HorizontalAlignment.Left,
            VerticalAlignment = VerticalAlignment.Top,
            Visibility = Visibility.Collapsed,
            IsHitTestVisible = false,
        };

        _hintBar = new OverlayHintBar(
            onReadAll: () =>
            {
                SizeF sz = LogicalSize;
                _onRegionSelected(new RectF(0, 0, sz.Width, sz.Height));
            },
            onStop: () => _onCancelAll())
        {
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Top,
        };
        ElementCompositionPreview.GetElementVisual(_hintBar).Opacity = 0f;

        _root = new CrosshairGrid
        {
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Stretch,
            Background = new SolidColorBrush(Microsoft.UI.Colors.Transparent),
            IsTabStop = true,
        };
        AutomationProperties.SetName(_root, "A picture of the screen");

        _root.Children.Add(_screenshotImage);
        _root.Children.Add(_scrimPath);
        _root.Children.Add(_selectionOuterShadow);
        _root.Children.Add(_hintBar);

        _root.SizeChanged += OnRootSizeChanged;
        _root.Loaded += OnRootLoaded;
        _root.PointerPressed += OnRootPointerPressed;
        _root.PointerMoved += OnRootPointerMoved;
        _root.PointerReleased += OnRootPointerReleased;
        _root.PointerCaptureLost += OnRootPointerCaptureLost;
        _root.AddHandler(UIElement.PreviewKeyDownEvent, new KeyEventHandler(OnPreviewKeyDown), true);

        Content = _root;
        Closed += (_, _) =>
        {
            if (!_isClosed)
            {
                _isClosed = true;
                _onCancelAll();
            }
        };
    }

    public void ShowOverlay()
    {
        if (_isClosed) return;
        int x = (int)Math.Round(_capture.MonitorBounds.MinX);
        int y = (int)Math.Round(_capture.MonitorBounds.MinY);
        int w = Math.Max(1, (int)Math.Round(_capture.MonitorBounds.Width));
        int h = Math.Max(1, (int)Math.Round(_capture.MonitorBounds.Height));

        SetWindowPos(_hwnd, HwndTopMost, x, y, w, h, SwpNoActivate | SwpShowWindow | SwpNoOwnerZOrder | SwpFrameChanged);
        _appWindow.Show(activateWindow: false);
        SetWindowPos(_hwnd, HwndTopMost, x, y, w, h, SwpNoActivate | SwpShowWindow | SwpNoOwnerZOrder);
    }

    public void FocusOverlay()
    {
        if (_isClosed) return;
        _appWindow.Show(activateWindow: true);
        SetForegroundWindow(_hwnd);
        _root.Focus(FocusState.Programmatic);
    }

    public void CloseOverlay()
    {
        if (_isClosed) return;
        _isClosed = true;
        try { _appWindow.Hide(); }
        catch { }
        try { Close(); }
        catch { }
    }

    private void ConfigureBorderlessFullscreen()
    {
        _appWindow.IsShownInSwitchers = false;
        if (_appWindow.Presenter is OverlappedPresenter presenter)
        {
            presenter.IsResizable = false;
            presenter.IsMaximizable = false;
            presenter.IsMinimizable = false;
            presenter.SetBorderAndTitleBar(hasBorder: false, hasTitleBar: false);
            presenter.IsAlwaysOnTop = true;
        }

        nint style = GetWindowLongPtrW(_hwnd, GwlStyle);
        style &= ~(WsCaption | WsThickFrame | WsBorder | WsDlgFrame);
        style |= WsPopup;
        SetWindowLongPtrW(_hwnd, GwlStyle, style);

        nint exStyle = GetWindowLongPtrW(_hwnd, GwlExStyle);
        exStyle |= WsExToolWindow | WsExTopMost;
        exStyle &= ~WsExAppWindow;
        SetWindowLongPtrW(_hwnd, GwlExStyle, exStyle);
    }

    private void OnRootLoaded(object sender, RoutedEventArgs e)
    {
        UpdateScrimGeometry();
        UpdateHintPosition();
        ArcMotion.AnimateFade(_scrimPath, 1f, ArcMotion.Fast);
        ArcMotion.AnimateFade(_hintBar, 1f, ArcMotion.Fast);
    }

    private void OnRootSizeChanged(object sender, SizeChangedEventArgs e)
    {
        UpdateScrimGeometry();
        UpdateHintPosition();
    }

    private void UpdateHintPosition()
    {
        double h = _root.ActualHeight > 0 ? _root.ActualHeight : LogicalSize.Height;
        _hintBar.Margin = new Thickness(0, Math.Round(h / 8.0), 0, 0);
    }

    private void UpdateScrimGeometry()
    {
        double w = _root.ActualWidth > 0 ? _root.ActualWidth : LogicalSize.Width;
        double h = _root.ActualHeight > 0 ? _root.ActualHeight : LogicalSize.Height;
        _fullGeometry.Rect = new Rect(0, 0, w, h);

        if (_dragRect is { IsEmpty: false } r)
        {
            _holeGeometry.Rect = new Rect(r.MinX, r.MinY, r.Width, r.Height);
            _selectionOuterShadow.Margin = new Thickness(r.MinX - 2, r.MinY - 2, 0, 0);
            _selectionOuterShadow.Width = r.Width + 4;
            _selectionOuterShadow.Height = r.Height + 4;
            _selectionOuterShadow.Visibility = Visibility.Visible;
            _hintBar.Visibility = Visibility.Collapsed;
        }
        else
        {
            _holeGeometry.Rect = new Rect(0, 0, 0, 0);
            _selectionOuterShadow.Visibility = Visibility.Collapsed;
            _hintBar.Visibility = Visibility.Visible;
        }
    }

    private void OnRootPointerPressed(object sender, PointerRoutedEventArgs e)
    {
        if (IsInsideHintBar(e.OriginalSource as DependencyObject)) return;
        var pt = e.GetCurrentPoint(_root);
        if (!pt.Properties.IsLeftButtonPressed) return;

        _isDragging = true;
        _dragPointerId = e.Pointer.PointerId;
        _dragStart = new PointF(pt.Position.X, pt.Position.Y);
        _dragRect = null;
        _root.CapturePointer(e.Pointer);
        e.Handled = true;
    }

    private void OnRootPointerMoved(object sender, PointerRoutedEventArgs e)
    {
        if (!_isDragging || e.Pointer.PointerId != _dragPointerId) return;
        var pt = e.GetCurrentPoint(_root);
        var current = new PointF(pt.Position.X, pt.Position.Y);
        var size = new SizeF(
            _root.ActualWidth > 0 ? _root.ActualWidth : LogicalSize.Width,
            _root.ActualHeight > 0 ? _root.ActualHeight : LogicalSize.Height);

        _dragRect = DraggedFrame.Between(_dragStart, current, size);
        UpdateScrimGeometry();
        e.Handled = true;
    }

    private void OnRootPointerReleased(object sender, PointerRoutedEventArgs e)
    {
        if (!_isDragging || e.Pointer.PointerId != _dragPointerId) return;
        var pt = e.GetCurrentPoint(_root);
        var end = new PointF(pt.Position.X, pt.Position.Y);
        var size = new SizeF(
            _root.ActualWidth > 0 ? _root.ActualWidth : LogicalSize.Width,
            _root.ActualHeight > 0 ? _root.ActualHeight : LogicalSize.Height);

        _isDragging = false;
        _root.ReleasePointerCapture(e.Pointer);
        _dragRect = DraggedFrame.Between(_dragStart, end, size);
        UpdateScrimGeometry();
        e.Handled = true;

        if (_dragRect is { IsEmpty: false } selected)
        {
            _onRegionSelected(selected);
        }
    }

    private void OnRootPointerCaptureLost(object sender, PointerRoutedEventArgs e)
    {
        if (!_isDragging || e.Pointer.PointerId != _dragPointerId) return;
        _isDragging = false;
        _dragRect = null;
        UpdateScrimGeometry();
    }

    private void OnPreviewKeyDown(object sender, KeyRoutedEventArgs e)
    {
        bool ctrl = (InputKeyboardSource.GetKeyStateForCurrentThread(VirtualKey.Control) & CoreVirtualKeyStates.Down) == CoreVirtualKeyStates.Down;
        bool alt = (InputKeyboardSource.GetKeyStateForCurrentThread(VirtualKey.Menu) & CoreVirtualKeyStates.Down) == CoreVirtualKeyStates.Down;

        if (e.Key == VirtualKey.Escape || (ctrl && !alt && e.Key is VirtualKey.W or VirtualKey.Q or VirtualKey.H))
        {
            e.Handled = true;
            _onCancelAll();
            return;
        }

        if (e.Key == VirtualKey.Enter && !ctrl && !alt)
        {
            e.Handled = true;
            _onEnterPressed();
        }
    }

    private bool IsInsideHintBar(DependencyObject? source)
    {
        DependencyObject? current = source;
        while (current is not null)
        {
            if (ReferenceEquals(current, _hintBar)) return true;
            current = VisualTreeHelper.GetParent(current);
        }
        return false;
    }

    private static WriteableBitmap CreateBitmapFromCapture(ScreenCaptureResult capture)
    {
        var wb = new WriteableBitmap(capture.Width, capture.Height);
        using Stream stream = wb.PixelBuffer.AsStream();
        stream.Write(capture.BgraPixels, 0, Math.Min(capture.BgraPixels.Length, capture.Width * capture.Height * 4));
        wb.Invalidate();
        return wb;
    }

    private sealed class CrosshairGrid : Grid
    {
        public CrosshairGrid()
        {
            ProtectedCursor = InputSystemCursor.Create(InputSystemCursorShape.Cross);
        }
    }

    /// <summary>Floating hint bar shown 1/8 from the top of the screen capture overlay.</summary>
    private sealed class OverlayHintBar : UserControl
    {
        private readonly Border _card;
        private readonly LegatoIcon _icon;
        private readonly TextBlock _promptText;
        private readonly QuietKeys _enterKeys;
        private readonly QuietKeys _escKeys;

        public OverlayHintBar(Action onReadAll, Action onStop)
        {
            ProtectedCursor = InputSystemCursor.Create(InputSystemCursorShape.Arrow);

            _icon = new LegatoIcon("text.viewfinder", 16)
            {
                VerticalAlignment = VerticalAlignment.Center,
            };

            _promptText = new TextBlock
            {
                Text = "Drag a frame around the text",
                FontFamily = ArcFonts.UiMedium,
                FontWeight = FontWeights.Medium,
                FontSize = ArcFonts.Size(ArcTextStyle.Callout),
                VerticalAlignment = VerticalAlignment.Center,
            };

            var leftGroup = new StackPanel
            {
                Orientation = Orientation.Horizontal,
                Spacing = 8,
                VerticalAlignment = VerticalAlignment.Center,
            };
            leftGroup.Children.Add(_icon);
            leftGroup.Children.Add(_promptText);

            _enterKeys = new QuietKeys("↵");
            _escKeys = new QuietKeys("Esc");

            Button wholeBtn = CreateSecondaryButton("Whole screen", _enterKeys, "Read the whole screen", onReadAll);
            Button stopBtn = CreateSecondaryButton("Stop", _escKeys, "Stop", onStop);

            var rightGroup = new StackPanel
            {
                Orientation = Orientation.Horizontal,
                Spacing = 8,
                VerticalAlignment = VerticalAlignment.Center,
            };
            rightGroup.Children.Add(wholeBtn);
            rightGroup.Children.Add(stopBtn);

            var outer = new StackPanel
            {
                Orientation = Orientation.Horizontal,
                Spacing = 14,
                VerticalAlignment = VerticalAlignment.Center,
            };
            outer.Children.Add(leftGroup);
            outer.Children.Add(rightGroup);

            _card = new Border
            {
                CornerRadius = new CornerRadius(ArcTheme.CardRadius),
                BorderThickness = new Thickness(1),
                Padding = new Thickness(18, 8, 8, 8),
                Child = outer,
            };

            Content = _card;
            IsTabStop = false;
            ActualThemeChanged += (_, _) => ApplyTheme();
            ApplyTheme();
        }

        private static Button CreateSecondaryButton(string text, QuietKeys keys, string a11yName, Action onClick)
        {
            var stack = new StackPanel
            {
                Orientation = Orientation.Horizontal,
                Spacing = 8,
                VerticalAlignment = VerticalAlignment.Center,
            };
            stack.Children.Add(new TextBlock
            {
                Text = text,
                FontFamily = ArcFonts.UiMedium,
                FontWeight = FontWeights.Medium,
                FontSize = ArcFonts.Size(ArcTextStyle.Callout),
                VerticalAlignment = VerticalAlignment.Center,
            });
            stack.Children.Add(keys);

            var btn = new Button
            {
                Content = stack,
                CornerRadius = new CornerRadius(12),
                UseSystemFocusVisuals = false,
            };

            if (Application.Current?.Resources.TryGetValue("ArcSecondaryButtonStyle", out object? obj) == true &&
                obj is Style style)
            {
                btn.Style = style;
                btn.CornerRadius = new CornerRadius(12);
            }

            ArcFocusRing.SetRadius(btn, 12);
            AutomationProperties.SetName(btn, a11yName);
            btn.Click += (_, _) => onClick();
            return btn;
        }

        private void ApplyTheme()
        {
            ElementTheme theme = ActualTheme;
            _card.Background = ArcTheme.RaisedBrush(theme);
            _card.BorderBrush = ArcTheme.RaisedBorderBrush(theme);
            _icon.Foreground = ArcTheme.SecondaryBrush(theme);
            _promptText.Foreground = ArcTheme.ForegroundBrush(theme);
            _enterKeys.Foreground = ArcTheme.TertiaryBrush(theme);
            _escKeys.Foreground = ArcTheme.TertiaryBrush(theme);
        }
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
    private static extern bool SetForegroundWindow(IntPtr hWnd);
}
