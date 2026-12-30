#nullable enable

using System;
using System.Runtime.InteropServices;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoDesk;
using LegatoWin.AppState;
using LegatoWin.Design;
using LegatoWin.Settings;
using LegatoWin.Windows;
using Microsoft.UI;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Windows.Foundation;
using Windows.UI;

namespace LegatoWin.Setup;

/// <summary>
/// Onboarding Step 4 ("Try it here"): live selectable practice text emitting DeskModel.OwnSelection
/// so the real Pill & Panel work right inside onboarding, plus model warning HintCard and shortcut controls.
/// Ported 1:1 from LegatoMac/Setup/TryStep.swift.
/// </summary>
public sealed class TryStep : UserControl
{
    private const string PracticeText =
        "Liebe Ines, nimm bitte einen warmen Mantel mit. Auf dem Oberdeck weht ein starker Wind.\r\n\r\n" +
        "I have wrote to the captain yesterday, but he did not answered yet. We will cross that bridge when we come to it.";

    private readonly DeskModel _app;
    private readonly PortatoWatch _portato;
    private readonly Action _onOpenModel;
    private readonly ShortcutRecorder _recorder = new();

    private readonly SetupTitle _title;
    private readonly TextBox _practiceBox;
    private readonly StackPanel _warningHost;
    private readonly SwitchRow _doubleCopySwitch;
    private bool _suppressSwitch;
    private bool _isPointerDown;
    private uint? _activePointerId;
    private Microsoft.UI.Input.PointerDeviceType _activePointerDeviceType;

    public TryStep(DeskModel app, PortatoWatch portato, Action onOpenModel)
    {
        _app = app;
        _portato = portato;
        _onOpenModel = onOpenModel;

        _title = new SetupTitle("Try it here", ComputeSubtitle());

        _practiceBox = new TextBox
        {
            AcceptsReturn = true,
            TextWrapping = TextWrapping.Wrap,
            Text = PracticeText,
            IsReadOnly = true,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Body),
            BorderThickness = new Thickness(0),
            Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0)),
            Padding = new Thickness(16),
            HorizontalAlignment = HorizontalAlignment.Stretch,
            UseSystemFocusVisuals = false,
        };
        FieldBox.StripInputChrome(_practiceBox);
        AutomationProperties.SetName(_practiceBox, "A text to select");

        _practiceBox.AddHandler(PointerPressedEvent, new PointerEventHandler((_, e) =>
        {
            _isPointerDown = true;
            _activePointerId = e.Pointer.PointerId;
            _activePointerDeviceType = e.Pointer.PointerDeviceType;
            _recorder.Stop(_app);
        }), true);

        _practiceBox.AddHandler(PointerReleasedEvent, new PointerEventHandler((_, e) =>
        {
            if (_activePointerId is null || _activePointerId == e.Pointer.PointerId)
            {
                _isPointerDown = false;
                _activePointerId = null;
                EmitSelection();
            }
        }), true);

        _practiceBox.AddHandler(PointerCaptureLostEvent, new PointerEventHandler((_, e) =>
        {
            if (_activePointerId is null || _activePointerId == e.Pointer.PointerId)
            {
                _isPointerDown = false;
                _activePointerId = null;
                EmitSelection();
            }
        }), true);

        _practiceBox.AddHandler(PointerCanceledEvent, new PointerEventHandler((_, e) =>
        {
            if (_activePointerId is null || _activePointerId == e.Pointer.PointerId)
            {
                _isPointerDown = false;
                _activePointerId = null;
                EmitSelection();
            }
        }), true);

        _practiceBox.SelectionChanged += (_, _) =>
        {
            if (_isPointerDown && _activePointerDeviceType == Microsoft.UI.Input.PointerDeviceType.Mouse)
            {
                int primaryVk = GetSystemMetrics(SmSwapButton) != 0 ? VkRButton : VkLButton;
                if ((GetAsyncKeyState(primaryVk) & 0x8000) == 0)
                {
                    _isPointerDown = false;
                    _activePointerId = null;
                }
            }
            if (!_isPointerDown)
            {
                EmitSelection();
            }
        };

        var practiceCard = ArcUi.CreateCard(_practiceBox, ArcTheme.CardRadius);

        _warningHost = new StackPanel();

        var practiceSection = new StackPanel { Spacing = 8 };
        practiceSection.Children.Add(practiceCard);
        practiceSection.Children.Add(_warningHost);

        _doubleCopySwitch = new SwitchRow(
            "Copy twice",
            "Press Ctrl+C two times, and Legato opens with the text that you copied.",
            _app.Settings.Desk.OpensOnDoubleCopy,
            isOn =>
            {
                if (_suppressSwitch) return;
                _app.Store.Update(s => s with { Desk = s.Desk with { OpensOnDoubleCopy = isOn } });
            });

        var fromAnyApp = new RowGroup
        {
            Title = "From any app",
            Note = "Legato waits in the system tray. Click its icon there to write or paste a text.",
        };
        fromAnyApp.AddRow(new ShortcutRow(_app, ShortcutName.Open, _recorder));
        fromAnyApp.AddRow(new ShortcutRow(_app, ShortcutName.ScreenText, _recorder));
        fromAnyApp.AddRow(_doubleCopySwitch);

        var stack = new StackPanel { Spacing = 24 };
        stack.Children.Add(_title);
        stack.Children.Add(practiceSection);
        stack.Children.Add(fromAnyApp);

        Content = stack;

        Loaded += OnLoaded;
        Unloaded += OnUnloaded;
        ActualThemeChanged += (_, _) => ApplyTheme();

        ApplyTheme();
        SyncState();
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged += OnChanged;
        _portato.Changed += OnChanged;
        SyncState();
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged -= OnChanged;
        _portato.Changed -= OnChanged;
        _recorder.Stop(_app);
        _app.OwnSelection = null;
    }

    private void OnChanged()
    {
        DispatcherQueue?.TryEnqueue(SyncState);
    }

    private void ApplyTheme()
    {
        _practiceBox.Foreground = ArcTheme.ForegroundBrush(ActualTheme);
    }

    private void SyncState()
    {
        _title.Subtitle = ComputeSubtitle();

        _suppressSwitch = true;
        _doubleCopySwitch.IsOn = _app.Settings.Desk.OpensOnDoubleCopy;
        _suppressSwitch = false;

        _warningHost.Children.Clear();
        if (_app.ProblemOf(null, _portato) is { } problem)
        {
            _warningHost.Children.Add(new HintCard(
                $"{problem.Title()}. You can select the text, but an answer needs a model.",
                ArcUi.CreateButton("Pick a model", ArcButtonKind.Secondary, _onOpenModel)));
        }
    }

    private string ComputeSubtitle()
    {
        if (_app.Settings.Desk.ShowsPill)
        {
            return "Select a part of this text. The pill comes beside it.";
        }
        string? keys = _app.Settings.Desk.Shortcuts.Open?.Display();
        return keys is not null
            ? $"Select a part of this text, and press {keys}."
            : "Select a part of this text.";
    }

    private void EmitSelection()
    {
        string selected = _practiceBox.SelectedText?.Trim() ?? string.Empty;
        if (string.IsNullOrEmpty(selected))
        {
            _app.OwnSelection = null;
            return;
        }

        PointF pointer = DeskPanelWindow.GetCursorPositionDip();
        RectF? rect = ComputeSelectionScreenRectDip();

        var sourceApp = new SourceApp(
            Id: "legato.exe",
            Name: "Legato",
            ExecutablePath: Environment.ProcessPath ?? string.Empty,
            ProcessId: Environment.ProcessId,
            WindowHandle: GetHostHwnd());

        _app.OwnSelection = new DeskText(
            Text: selected,
            Source: sourceApp,
            SelectionRect: rect,
            Pointer: pointer,
            IsEditable: false,
            IsWeb: false,
            NeedsCompletion: false,
            SelectionId: $"setup-try-{_practiceBox.SelectionStart}-{_practiceBox.SelectionLength}",
            LacksClipboard: false,
            Way: DeskTextWay.Selection);
    }

    private IntPtr GetHostHwnd() => DeskPanelWindow.GetHwndForElement(this);

    private RectF? ComputeSelectionScreenRectDip()
    {
        IntPtr hwnd = GetHostHwnd();
        if (hwnd == IntPtr.Zero || XamlRoot?.Content is not UIElement root) return null;

        try
        {
            GeneralTransform toRoot = _practiceBox.TransformToVisual(root);
            Point boxTopLeft = toRoot.TransformPoint(new Point(0, 0));

            var clientOrigin = new POINT { X = 0, Y = 0 };
            if (!ClientToScreen(hwnd, ref clientOrigin)) return null;

            double scale = DeskPanelWindow.GetWindowDpiScale(hwnd);
            double originDipX = clientOrigin.X / scale;
            double originDipY = clientOrigin.Y / scale;

            int start = _practiceBox.SelectionStart;
            int end = Math.Max(start, start + _practiceBox.SelectionLength - 1);
            Rect rStart = _practiceBox.GetRectFromCharacterIndex(start, trailingEdge: false);
            Rect rEnd = _practiceBox.GetRectFromCharacterIndex(end, trailingEdge: true);

            double minX = Math.Min(rStart.Left, rEnd.Left);
            double minY = Math.Min(rStart.Top, rEnd.Top);
            double maxX = Math.Max(rStart.Right, rEnd.Right);
            double maxY = Math.Max(rStart.Bottom, rEnd.Bottom);

            double w = Math.Max(20, maxX - minX);
            double h = Math.Max(18, maxY - minY);

            return new RectF(
                originDipX + boxTopLeft.X + minX,
                originDipY + boxTopLeft.Y + minY,
                w,
                h);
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

    private const int VkLButton = 0x01;
    private const int VkRButton = 0x02;
    private const int SmSwapButton = 23;

    [DllImport("user32.dll")]
    private static extern int GetSystemMetrics(int nIndex);

    [DllImport("user32.dll")]
    private static extern short GetAsyncKeyState(int vKey);

    [DllImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool ClientToScreen(IntPtr hWnd, ref POINT lpPoint);
}
