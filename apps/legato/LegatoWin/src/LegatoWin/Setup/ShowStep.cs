#nullable enable

using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Numerics;
using System.Threading;
using System.Threading.Tasks;
using LegatoCore.Engine;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoWin.AppState;
using LegatoWin.Design;
using LegatoWin.Settings;
using Microsoft.UI.Composition;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Automation.Peers;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Hosting;
using Microsoft.UI.Xaml.Media;
using Windows.UI;

namespace LegatoWin.Setup;

/// <summary>
/// Step title and subtitle block shared across all 4 onboarding steps.
/// Ported 1:1 from LegatoMac/Setup/SetupWindow.swift SetupTitle.
/// </summary>
public sealed class SetupTitle : UserControl
{
    private readonly TextBlock _title;
    private readonly TextBlock _subtitle;

    public string Title
    {
        get => _title.Text;
        set => _title.Text = value;
    }

    public string Subtitle
    {
        get => _subtitle.Text;
        set => _subtitle.Text = value;
    }

    public SetupTitle(string title, string subtitle)
    {
        _title = new TextBlock
        {
            Text = title,
            FontFamily = ArcFonts.DisplayMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Title),
            CharacterSpacing = ArcFonts.DisplayCharacterSpacing,
            TextWrapping = TextWrapping.Wrap,
        };
        AutomationProperties.SetHeadingLevel(_title, AutomationHeadingLevel.Level1);

        _subtitle = new TextBlock
        {
            Text = subtitle,
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Body),
            TextWrapping = TextWrapping.Wrap,
        };

        var stack = new StackPanel
        {
            Spacing = 6,
            Margin = new Thickness(4, 0, 4, 0),
        };
        stack.Children.Add(_title);
        stack.Children.Add(_subtitle);

        Content = stack;
        ActualThemeChanged += (_, _) => ApplyTheme();
        ApplyTheme();
    }

    private void ApplyTheme()
    {
        ElementTheme theme = ActualTheme;
        _title.Foreground = ArcTheme.ForegroundBrush(theme);
        _subtitle.Foreground = ArcTheme.SecondaryBrush(theme);
    }
}

/// <summary>
/// Onboarding Step 1: 356px animated stage auto-playing Translate -> Explain -> Improve
/// using ShowEngine + Design primitives + StandalonePillBar (100% independent of Pill\ and Panel\).
/// Ported 1:1 from LegatoMac/Setup/ShowStep.swift.
/// </summary>
public sealed class ShowStep : UserControl
{
    private enum DemoPhase
    {
        Text,
        Selected,
        Pill,
        Click,
        Panel,
    }

    private static readonly double[] SkeletonWidths = [0.92, 0.97, 0.60, 0.94, 0.88, 0.95, 0.40];

    private readonly DeskModel _app;
    private readonly bool _isGerman;

    private readonly Border _stageClip;
    private readonly Grid _stage;
    private readonly Border _selectionBg;
    private readonly TextBlock _docText;
    private readonly StackPanel _skeletonLines;
    private readonly Grid _overlayLayer;
    private readonly StandalonePillBar _pillBar;
    private readonly Border _panelCard;
    private readonly LegatoIcon _panelActionIcon;
    private readonly TextBlock _panelActionTitle;
    private readonly ContentPresenter _panelBodyHost;
    private readonly TextBlock _panelAnswerText;
    private readonly WaitLines _panelWaitLines;
    private readonly TextBlock _panelSourceText;
    private readonly Button _panelReplaceBtn;
    private readonly Border _cursorHost;
    private readonly LegatoIcon _cursorIcon;

    private readonly ArcSegments _pickerSegments;
    private readonly Button _playAgainBtn;

    private ShowExample _currentExample = ShowExample.Translate;
    private DemoPhase _phase = DemoPhase.Text;
    private CancellationTokenSource? _filmCts;
    private bool _suppressSegmentEvent;

    public ShowStep(DeskModel app)
    {
        _app = app;
        _isGerman = CultureInfo.CurrentUICulture.TwoLetterISOLanguageName.Equals("de", StringComparison.OrdinalIgnoreCase);

        var title = new SetupTitle(
            "Select text, and pick what you need",
            "Legato translates, explains and rewrites text in the apps that you use.");

        // --- Simulated document layer ---
        _selectionBg = new Border
        {
            CornerRadius = new CornerRadius(3),
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Stretch,
            IsHitTestVisible = false,
        };
        ElementCompositionPreview.SetIsTranslationEnabled(_selectionBg, true);

        _docText = new TextBlock
        {
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Body),
            TextWrapping = TextWrapping.Wrap,
            Padding = new Thickness(3, 1, 3, 1),
        };

        var textHost = new Grid
        {
            HorizontalAlignment = HorizontalAlignment.Left,
            MaxWidth = 510,
        };
        textHost.Children.Add(_selectionBg);
        textHost.Children.Add(_docText);

        _skeletonLines = new StackPanel
        {
            Spacing = 12,
            Margin = new Thickness(0, 14, 0, 0),
        };

        var documentStack = new StackPanel
        {
            Padding = new Thickness(28, 24, 28, 0),
            HorizontalAlignment = HorizontalAlignment.Stretch,
        };
        documentStack.Children.Add(textHost);
        documentStack.Children.Add(_skeletonLines);

        // --- Floating Pill preview ---
        _pillBar = new StandalonePillBar();
        _pillBar.Visibility = Visibility.Collapsed;
        _pillBar.HorizontalAlignment = HorizontalAlignment.Left;
        _pillBar.VerticalAlignment = VerticalAlignment.Top;
        _pillBar.Margin = new Thickness(28, 62, 0, 0);
        UpdatePillChoices();

        // --- Floating Panel preview ---
        _panelActionIcon = new LegatoIcon("translate", 16) { VerticalAlignment = VerticalAlignment.Center };
        _panelActionTitle = new TextBlock
        {
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Callout),
            VerticalAlignment = VerticalAlignment.Center,
        };
        var panelHeader = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 8,
            Padding = new Thickness(14, 11, 14, 10),
        };
        panelHeader.Children.Add(_panelActionIcon);
        panelHeader.Children.Add(_panelActionTitle);

        _panelWaitLines = new WaitLines();
        _panelAnswerText = new TextBlock
        {
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Body),
            TextWrapping = TextWrapping.Wrap,
            LineHeight = 21,
        };
        _panelBodyHost = new ContentPresenter
        {
            Padding = new Thickness(14, 12, 14, 12),
            MinHeight = 84,
            Content = _panelWaitLines,
        };

        _panelSourceText = new TextBlock
        {
            Text = "Portato, this PC",
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Caption),
            VerticalAlignment = VerticalAlignment.Center,
        };
        var panelCopyBtn = ArcUi.CreateButton("Copy", ArcButtonKind.Secondary);
        panelCopyBtn.MinHeight = 28;
        panelCopyBtn.Padding = new Thickness(10, 3, 10, 3);
        _panelReplaceBtn = ArcUi.CreateButton("Replace", ArcButtonKind.Primary);
        _panelReplaceBtn.MinHeight = 28;
        _panelReplaceBtn.Padding = new Thickness(12, 3, 12, 3);

        var panelButtons = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 6,
            VerticalAlignment = VerticalAlignment.Center,
        };
        panelButtons.Children.Add(panelCopyBtn);
        panelButtons.Children.Add(_panelReplaceBtn);

        var panelFooter = new Grid
        {
            Padding = new Thickness(14, 8, 14, 12),
            ColumnSpacing = 12,
        };
        panelFooter.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        panelFooter.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        Grid.SetColumn(_panelSourceText, 0);
        Grid.SetColumn(panelButtons, 1);
        panelFooter.Children.Add(_panelSourceText);
        panelFooter.Children.Add(panelButtons);

        var panelStack = new StackPanel { Spacing = 0 };
        panelStack.Children.Add(panelHeader);
        panelStack.Children.Add(RowGroup.CreateRowLine());
        panelStack.Children.Add(_panelBodyHost);
        panelStack.Children.Add(panelFooter);

        _panelCard = new Border
        {
            Width = 420,
            CornerRadius = new CornerRadius(ArcTheme.CardRadius),
            BorderThickness = new Thickness(1),
            HorizontalAlignment = HorizontalAlignment.Left,
            VerticalAlignment = VerticalAlignment.Top,
            Margin = new Thickness(28, 62, 0, 0),
            Visibility = Visibility.Collapsed,
            Child = panelStack,
        };

        // --- Animated pointer cursor ---
        _cursorIcon = new LegatoIcon("cursorarrow", 20);
        _cursorHost = new Border
        {
            HorizontalAlignment = HorizontalAlignment.Left,
            VerticalAlignment = VerticalAlignment.Top,
            Visibility = Visibility.Collapsed,
            Child = _cursorIcon,
        };
        ElementCompositionPreview.SetIsTranslationEnabled(_cursorHost, true);

        _overlayLayer = new Grid
        {
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Stretch,
        };
        _overlayLayer.Children.Add(_pillBar);
        _overlayLayer.Children.Add(_panelCard);
        _overlayLayer.Children.Add(_cursorHost);

        _stage = new Grid
        {
            Height = 356,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            IsHitTestVisible = false,
        };
        _stage.Children.Add(documentStack);
        _stage.Children.Add(_overlayLayer);

        _stageClip = new Border
        {
            Height = 356,
            CornerRadius = new CornerRadius(ArcTheme.CardRadius),
            Child = _stage,
        };

        // --- Bottom picker row ---
        _pickerSegments = new ArcSegments();
        _pickerSegments.SetItems(
            ShowExamples.All.Select(ex => new ArcSegmentItem(ex.ToString(), ex.Name())),
            ShowExample.Translate.ToString());
        _pickerSegments.SelectionChanged += (_, item) =>
        {
            if (_suppressSegmentEvent) return;
            if (Enum.TryParse(item.Id, out ShowExample chosen))
            {
                Play(chosen, goesOn: false);
            }
        };

        _playAgainBtn = ArcUi.CreateButton("Play again", ArcButtonKind.Plain, () => Play(_currentExample, goesOn: false));
        _playAgainBtn.IsEnabled = false;

        var pickerRow = new Grid
        {
            Padding = new Thickness(4, 0, 4, 0),
            ColumnSpacing = 12,
        };
        pickerRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        pickerRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        Grid.SetColumn(_pickerSegments, 0);
        Grid.SetColumn(_playAgainBtn, 1);
        pickerRow.Children.Add(_pickerSegments);
        pickerRow.Children.Add(_playAgainBtn);

        var root = new StackPanel { Spacing = 20 };
        root.Children.Add(title);
        root.Children.Add(_stageClip);
        root.Children.Add(pickerRow);

        Content = root;

        Loaded += OnLoaded;
        Unloaded += OnUnloaded;
        ActualThemeChanged += (_, _) => ApplyTheme();
        _stage.SizeChanged += (_, _) => RebuildSkeletonLines();

        ApplyTheme();
        RebuildSkeletonLines();
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        ApplyTheme();
        Play(ShowExample.Translate, goesOn: true);
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        StopFilm();
    }

    private void UpdatePillChoices()
    {
        List<ActionChoice> choices = ShowExamples.All
            .Select(ex => ActionChoice.ForAction(WritingAction.Standard(ex.Action())))
            .ToList();
        _pillBar.Update(choices, _app.Settings.Desk.PillStyle, _app.Settings.Desk.PillShowsNames);
    }

    private void RebuildSkeletonLines()
    {
        _skeletonLines.Children.Clear();
        ElementTheme theme = ActualTheme;
        double available = Math.Max(220, (_stage.ActualWidth > 0 ? _stage.ActualWidth : 540) - 56);

        foreach (double ratio in SkeletonWidths)
        {
            _skeletonLines.Children.Add(new Border
            {
                Height = 7,
                Width = available * ratio * 0.8,
                CornerRadius = new CornerRadius(3.5),
                HorizontalAlignment = HorizontalAlignment.Left,
                Background = ArcTheme.BorderBrush(theme),
            });
        }
    }

    private void ApplyTheme()
    {
        ElementTheme theme = ActualTheme;
        _stageClip.Background = ArcTheme.MutedBrush(theme);
        _docText.Foreground = ArcTheme.ForegroundBrush(theme);

        Color info = ArcTheme.Info(theme);
        _selectionBg.Background = new SolidColorBrush(Color.FromArgb(56, info.R, info.G, info.B));

        _panelCard.Background = ArcTheme.RaisedBrush(theme);
        _panelCard.BorderBrush = ArcTheme.RaisedBorderBrush(theme);
        _panelActionTitle.Foreground = ArcTheme.ForegroundBrush(theme);
        _panelAnswerText.Foreground = ArcTheme.ForegroundBrush(theme);
        _panelSourceText.Foreground = ArcTheme.TertiaryBrush(theme);
        _cursorIcon.Foreground = ArcTheme.ForegroundBrush(theme);

        WritingAction activeAction = WritingAction.Standard(_currentExample.Action());
        _panelActionIcon.Foreground = activeAction.Tone.ToArcTone().ColorBrush(theme);

        RebuildSkeletonLines();
    }

    private void Play(ShowExample example, bool goesOn)
    {
        StopFilm();
        _currentExample = example;
        _phase = DemoPhase.Text;

        _suppressSegmentEvent = true;
        _pickerSegments.SelectedId = example.ToString();
        _suppressSegmentEvent = false;

        _docText.Text = example.Text(_isGerman);
        SetSelectionSweep(selected: false, animate: false);

        _pillBar.Visibility = Visibility.Collapsed;
        _panelCard.Visibility = Visibility.Collapsed;
        _cursorHost.Visibility = Visibility.Collapsed;
        _playAgainBtn.IsEnabled = false;

        WritingAction action = WritingAction.Standard(example.Action());
        _panelActionIcon.Symbol = action.Symbol;
        _panelActionIcon.Foreground = action.Tone.ToArcTone().ColorBrush(ActualTheme);
        _panelActionTitle.Text = action.ShownName;
        _panelReplaceBtn.Visibility = action.Result == ActionResult.Replace ? Visibility.Visible : Visibility.Collapsed;
        _panelAnswerText.Text = string.Empty;
        _panelBodyHost.Content = _panelWaitLines;

        var cts = new CancellationTokenSource();
        _filmCts = cts;
        _ = RunFilmAsync(example, goesOn, cts.Token);
    }

    private async Task RunFilmAsync(ShowExample example, bool goesOn, CancellationToken ct)
    {
        bool calm = ArcMotion.ReduceMotion;
        (DemoPhase Phase, double WaitSec)[] steps =
        [
            (DemoPhase.Selected, 0.7),
            (DemoPhase.Pill, 0.5),
            (DemoPhase.Click, 1.0),
            (DemoPhase.Panel, 0.7),
        ];

        try
        {
            foreach (var (nextPhase, waitSec) in steps)
            {
                await Task.Delay(TimeSpan.FromSeconds(calm ? Math.Min(waitSec, 0.25) : waitSec), ct);
                ct.ThrowIfCancellationRequested();
                ApplyPhase(nextPhase, example, ct);
            }

            // Stream the canned answer from ShowEngine
            var engine = new ShowEngine(_isGerman, calm ? TimeSpan.Zero : TimeSpan.FromMilliseconds(55));
            WritingAction action = WritingAction.Standard(example.Action());
            await foreach (string partial in engine.RunAsync(action, example.Text(_isGerman), cancellationToken: ct))
            {
                ct.ThrowIfCancellationRequested();
                _panelAnswerText.Text = partial;
                if (!ReferenceEquals(_panelBodyHost.Content, _panelAnswerText))
                {
                    _panelBodyHost.Content = _panelAnswerText;
                }
            }

            if (!goesOn) return;

            int idx = ShowExamples.All.ToList().IndexOf(example);
            if (idx >= 0 && idx + 1 < ShowExamples.All.Count)
            {
                await Task.Delay(TimeSpan.FromSeconds(4.5), ct);
                ct.ThrowIfCancellationRequested();
                Play(ShowExamples.All[idx + 1], goesOn: true);
            }
        }
        catch (OperationCanceledException)
        {
        }
    }

    private void ApplyPhase(DemoPhase phase, ShowExample example, CancellationToken ct)
    {
        _phase = phase;
        double topOffset = ComputeOverlayTop();

        switch (phase)
        {
            case DemoPhase.Selected:
                SetSelectionSweep(selected: true, animate: true);
                break;

            case DemoPhase.Pill:
                _pillBar.Margin = new Thickness(28, topOffset, 0, 0);
                _pillBar.Visibility = Visibility.Visible;
                ArcMotion.AnimateEntrance(_pillBar, offsetY: 4, duration: ArcMotion.Fast);
                ArcMotion.AnimateScale(_pillBar, 1.0f, ArcMotion.Fast);

                MoveCursorToExample(example, topOffset, clicked: false);
                break;

            case DemoPhase.Click:
                ArcMotion.AnimateScale(_pillBar, 0.985f, ArcMotion.Instant);
                MoveCursorToExample(example, topOffset, clicked: true);
                break;

            case DemoPhase.Panel:
                _pillBar.Visibility = Visibility.Collapsed;
                _cursorHost.Visibility = Visibility.Collapsed;
                _panelCard.Margin = new Thickness(28, topOffset, 0, 0);
                _panelCard.Visibility = Visibility.Visible;
                ArcMotion.AnimateEntrance(_panelCard, offsetY: 5, duration: ArcMotion.Reveal);
                _playAgainBtn.IsEnabled = true;
                break;
        }
    }

    private double ComputeOverlayTop()
    {
        double textH = _docText.ActualHeight > 0 ? _docText.ActualHeight : 24;
        return 34 + textH;
    }

    private void MoveCursorToExample(ShowExample example, double topOffset, bool clicked)
    {
        int slot = Math.Max(0, ShowExamples.All.ToList().IndexOf(example));
        double pillW = _pillBar.ActualWidth > 0 ? _pillBar.ActualWidth : 280;
        double pillH = _pillBar.ActualHeight > 0 ? _pillBar.ActualHeight : 36;
        float targetX = (float)(28 + pillW * (0.17 + slot * 0.29));
        float targetY = (float)(topOffset + pillH * 0.55);

        bool wasHidden = _cursorHost.Visibility != Visibility.Visible;
        _cursorHost.Visibility = Visibility.Visible;

        Visual vis = ElementCompositionPreview.GetElementVisual(_cursorHost);
        if (wasHidden && !ArcMotion.ReduceMotion)
        {
            vis.Properties.InsertVector3("Translation", new Vector3(targetX + 70, targetY + 90, 0f));
            ArcMotion.AnimateTranslation(_cursorHost, targetX, targetY, ArcMotion.Smooth, useSpring: false);
            ArcMotion.AnimateFade(_cursorHost, 1f, ArcMotion.Fast);
        }
        else
        {
            ArcMotion.AnimateTranslation(_cursorHost, targetX, targetY, ArcMotion.Fast, useSpring: true);
        }

        ArcMotion.AnimateScale(_cursorHost, clicked ? 0.88f : 1.0f, ArcMotion.Instant);
    }

    private void SetSelectionSweep(bool selected, bool animate)
    {
        Visual vis = ElementCompositionPreview.GetElementVisual(_selectionBg);
        vis.CenterPoint = Vector3.Zero;
        Vector3 target = selected ? Vector3.One : new Vector3(0.001f, 1f, 1f);
        float opacity = selected ? 1f : 0f;

        if (!animate || ArcMotion.ReduceMotion)
        {
            vis.StopAnimation("Scale");
            vis.StopAnimation("Opacity");
            vis.Scale = target;
            vis.Opacity = opacity;
            return;
        }

        Compositor comp = vis.Compositor;
        var scaleAnim = comp.CreateVector3KeyFrameAnimation();
        scaleAnim.InsertKeyFrame(1f, target, ArcMotion.EaseStandard(comp));
        scaleAnim.Duration = ArcMotion.Sweep;
        vis.StartAnimation("Scale", scaleAnim);

        ArcMotion.AnimateFade(_selectionBg, opacity, ArcMotion.Fast);
    }

    private void StopFilm()
    {
        if (_filmCts is not null)
        {
            _filmCts.Cancel();
            _filmCts.Dispose();
            _filmCts = null;
        }
    }
}
