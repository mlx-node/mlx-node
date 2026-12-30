#nullable enable

using System;
using System.Linq;
using System.Threading;
using LegatoCore.Model;
using LegatoWin.AppState;
using LegatoWin.Design;
using LegatoWin.Settings;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Windows.Media.Ocr;
using Windows.UI;

namespace LegatoWin.Setup;

public enum SetupStepKind
{
    Show = 0,
    Model = 1,
    Shortcuts = 2,
    Try = 3,
}

/// <summary>
/// First-run 660x660 (min 580x480) onboarding wizard window across 4 steps:
/// Show -> Model -> Shortcuts -> Try, with animated step transitions and bottom SetupBar.
/// Ported 1:1 from LegatoMac/Setup/SetupWindow.swift.
/// </summary>
public sealed class SetupWindow : Window
{
    private static readonly SetupStepKind[] AllSteps =
    [
        SetupStepKind.Show,
        SetupStepKind.Model,
        SetupStepKind.Shortcuts,
        SetupStepKind.Try,
    ];

    private readonly DeskModel _app;
    private readonly PortatoWatch _portato;
    private readonly CancellationTokenSource _watchCts = new();
    private readonly ShortcutRecorder _step3Recorder = new();

    private readonly Grid _root;
    private readonly Border _titleDragRegion;
    private readonly ScrollViewer _scrollViewer;
    private readonly ContentPresenter _stepHost;

    // Bottom SetupBar
    private readonly Border _barBorder;
    private readonly Button _backButton;
    private readonly Border[] _capsules = new Border[AllSteps.Length];
    private readonly Button _nextButton;

    private SetupStepKind _step = SetupStepKind.Show;

    public SetupWindow(DeskModel app)
    {
        _app = app;
        _portato = app.CreatePortatoWatch();
        Title = "Welcome to Legato";
        Windows.DeskPanelWindow.RegisterWindow(this);

        _titleDragRegion = new Border
        {
            Height = 32,
            Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0)),
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Top,
        };

        _stepHost = new ContentPresenter
        {
            MaxWidth = 660,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            Padding = new Thickness(40, 12, 40, 24),
        };

        var centerWrap = new Grid { HorizontalAlignment = HorizontalAlignment.Stretch };
        centerWrap.Children.Add(_stepHost);

        _scrollViewer = new ScrollViewer
        {
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled,
            Content = centerWrap,
        };

        // --- SetupBar ---
        _backButton = ArcUi.CreateButton("Back", ArcButtonKind.Plain, GoBack);
        _backButton.HorizontalAlignment = HorizontalAlignment.Left;

        var capsulesPanel = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 6,
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
        };
        for (int i = 0; i < AllSteps.Length; i++)
        {
            var cap = new Border
            {
                Height = 4,
                Width = i == 0 ? 28 : 14,
                CornerRadius = new CornerRadius(2),
            };
            _capsules[i] = cap;
            capsulesPanel.Children.Add(cap);
        }

        _nextButton = ArcUi.CreateButton("Continue", ArcButtonKind.Primary, GoNext);
        _nextButton.HorizontalAlignment = HorizontalAlignment.Right;

        var barGrid = new Grid
        {
            Padding = new Thickness(24, 16, 24, 16),
        };
        barGrid.Children.Add(capsulesPanel);
        barGrid.Children.Add(_backButton);
        barGrid.Children.Add(_nextButton);

        _barBorder = new Border
        {
            BorderThickness = new Thickness(0, 1, 0, 0),
            Child = barGrid,
        };

        _root = new Grid();
        _root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(32) });
        _root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        _root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });

        Grid.SetRow(_titleDragRegion, 0);
        Grid.SetRow(_scrollViewer, 1);
        Grid.SetRow(_barBorder, 2);
        _root.Children.Add(_titleDragRegion);
        _root.Children.Add(_scrollViewer);
        _root.Children.Add(_barBorder);

        Content = _root;

        ArcUi.ConfigureWindow(
            this,
            _root,
            _titleDragRegion,
            widthDip: 660,
            heightDip: 660,
            minWidthDip: 580,
            minHeightDip: 480,
            resizable: true,
            maximizable: false,
            minimizable: true);

        Closed += OnWindowClosed;
        _root.ActualThemeChanged += (_, _) => ApplyTheme();
        _app.StateChanged += OnStateChanged;
        _portato.Changed += OnStateChanged;

        _ = _portato.FollowAsync(_watchCts.Token);

        ApplyTheme();
        RenderStep(animate: false, isBack: false);
    }

    private bool IsCurrentStepDone => _step switch
    {
        SetupStepKind.Show or SetupStepKind.Shortcuts or SetupStepKind.Try => true,
        SetupStepKind.Model => _app.IsModelReady(_portato),
        _ => true,
    };

    private void OnWindowClosed(object sender, WindowEventArgs args)
    {
        _watchCts.Cancel();
        _watchCts.Dispose();
        _step3Recorder.Stop(_app);
        _app.StateChanged -= OnStateChanged;
        _portato.Changed -= OnStateChanged;

        _app.Store.Update(s => s with { Desk = s.Desk with { FinishedSetup = true } });
        _app.OwnSelection = null;
    }

    private void OnStateChanged()
    {
        DispatcherQueue?.TryEnqueue(SyncBar);
    }

    private void GoTo(SetupStepKind target)
    {
        if (target == _step) return;
        bool isBack = (int)target < (int)_step;
        _step3Recorder.Stop(_app);
        _app.OwnSelection = null;
        _step = target;
        RenderStep(animate: true, isBack: isBack);
    }

    private void GoBack()
    {
        int prev = (int)_step - 1;
        if (prev >= 0)
        {
            GoTo((SetupStepKind)prev);
        }
    }

    private void GoNext()
    {
        int next = (int)_step + 1;
        if (next < AllSteps.Length)
        {
            GoTo((SetupStepKind)next);
        }
        else
        {
            Close();
        }
    }

    private void RenderStep(bool animate, bool isBack)
    {
        UIElement view = _step switch
        {
            SetupStepKind.Show => new ShowStep(_app),
            SetupStepKind.Model => BuildModelStep(),
            SetupStepKind.Shortcuts => BuildShortcutsStep(),
            SetupStepKind.Try => new TryStep(_app, _portato, () => GoTo(SetupStepKind.Model)),
            _ => new ShowStep(_app),
        };

        _stepHost.Content = view;
        _scrollViewer.ChangeView(null, 0, null, disableAnimation: true);
        SyncBar();

        if (animate)
        {
            ArcMotion.AnimateEntrance(view, offsetY: 0, offsetX: isBack ? -24 : 24, duration: ArcMotion.Smooth);
        }
    }

    private UIElement BuildModelStep()
    {
        var stack = new StackPanel { Spacing = 24 };
        stack.Children.Add(new SetupTitle(
            "Where does the model run?",
            "A language model does the work. It can run on your own computer, or at a company with your own key."));
        stack.Children.Add(new ModelChooserView(_app, _portato, isMain: true));
        return stack;
    }

    private UIElement BuildShortcutsStep()
    {
        ElementTheme theme = _root.ActualTheme;

        var doubleCopy = new SwitchRow(
            "Copy twice",
            "Press Ctrl+C two times, and Legato opens with the text that you copied.",
            _app.Settings.Desk.OpensOnDoubleCopy,
            isOn => _app.Store.Update(s => s with { Desk = s.Desk with { OpensOnDoubleCopy = isOn } }));

        var shortcutsGroup = new RowGroup
        {
            Title = "Global shortcuts",
            Note = "They work in every app. Click any shortcut to change it.",
        };
        shortcutsGroup.AddRow(new ShortcutRow(_app, ShortcutName.Open, _step3Recorder));
        shortcutsGroup.AddRow(new ShortcutRow(_app, ShortcutName.ScreenText, _step3Recorder));
        shortcutsGroup.AddRow(doubleCopy);

        // Concise Windows readiness summary (no macOS Accessibility wall!)
        int ocrCount = 0;
        try { ocrCount = OcrEngine.AvailableRecognizerLanguages.Count; } catch { }

        var uiaRow = BuildReadinessRow(
            "hand.raised",
            "Reading selections in Windows apps",
            "Works automatically via Windows UI Automation. No extra permission needed.",
            "Ready",
            ArcTone.Success,
            theme);

        var ocrRow = BuildReadinessRow(
            "text.viewfinder",
            "Reading text from the screen",
            ocrCount > 0
                ? $"Windows OCR is ready with {ocrCount} installed language {(ocrCount == 1 ? "pack" : "packs")}. Captures never leave this PC."
                : "Install a Windows language pack in Settings to enable screen text OCR.",
            ocrCount > 0 ? "Ready" : "No pack",
            ocrCount > 0 ? ArcTone.Success : ArcTone.Warning,
            theme);

        var accessGroup = new RowGroup { Title = "System access on Windows" };
        accessGroup.AddRow(uiaRow);
        accessGroup.AddRow(ocrRow);

        var stack = new StackPanel { Spacing = 24 };
        stack.Children.Add(new SetupTitle(
            "Work from any app",
            "Select text anywhere to see the pill, or call Legato with a shortcut from any window."));
        stack.Children.Add(shortcutsGroup);
        stack.Children.Add(accessGroup);
        return stack;
    }

    private static UIElement BuildReadinessRow(
        string symbol,
        string title,
        string detail,
        string badgeText,
        ArcTone badgeTone,
        ElementTheme theme)
    {
        var tile = new IconTile(symbol) { VerticalAlignment = VerticalAlignment.Center };

        var words = new StackPanel { Spacing = 2, VerticalAlignment = VerticalAlignment.Center };
        words.Children.Add(new TextBlock
        {
            Text = title,
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            Foreground = ArcTheme.ForegroundBrush(theme),
            TextWrapping = TextWrapping.Wrap,
        });
        words.Children.Add(new TextBlock
        {
            Text = detail,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            Foreground = ArcTheme.SecondaryBrush(theme),
            TextWrapping = TextWrapping.Wrap,
        });

        var badge = new StateBadge
        {
            Text = badgeText,
            Tone = badgeTone,
            VerticalAlignment = VerticalAlignment.Center,
        };

        var grid = new Grid
        {
            Padding = new Thickness(14, 12, 14, 12),
            ColumnSpacing = 12,
        };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        Grid.SetColumn(tile, 0);
        Grid.SetColumn(words, 1);
        Grid.SetColumn(badge, 2);
        grid.Children.Add(tile);
        grid.Children.Add(words);
        grid.Children.Add(badge);
        return grid;
    }

    private void SyncBar()
    {
        ElementTheme theme = _root.ActualTheme;
        int currentIdx = (int)_step;
        bool isDone = IsCurrentStepDone;

        _backButton.Visibility = currentIdx > 0 ? Visibility.Visible : Visibility.Collapsed;

        for (int i = 0; i < _capsules.Length; i++)
        {
            _capsules[i].Width = i == currentIdx ? 28 : 14;
            _capsules[i].Background = i <= currentIdx
                ? ArcTheme.ForegroundBrush(theme)
                : ArcTheme.ControlTrackBrush(theme);
        }

        _nextButton.Content = _step == SetupStepKind.Try
            ? "Done"
            : (isDone ? "Continue" : "Skip");
        ArcUi.ApplyButtonStyle(_nextButton, isDone ? ArcButtonKind.Primary : ArcButtonKind.Secondary);
    }

    private void ApplyTheme()
    {
        ElementTheme theme = _root.ActualTheme;
        _root.Background = ArcTheme.BackgroundBrush(theme);
        _barBorder.BorderBrush = ArcTheme.BorderBrush(theme);
        SyncBar();
    }
}
