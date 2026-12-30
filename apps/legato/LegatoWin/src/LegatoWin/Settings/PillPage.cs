#nullable enable

using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoWin.AppState;
using LegatoWin.Design;
using LegatoWin.Menu;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Windows.UI;

namespace LegatoWin.Settings;

/// <summary>
/// Standalone floating pill surface rendered directly from Design primitives + ActionChoice
/// (100% independent of LegatoWin.Pill). Used by both PillPage preview and Setup ShowStep.
/// </summary>
public sealed class StandalonePillBar : UserControl
{
    private readonly Border _ground;
    private readonly GlideArea _glide;
    private readonly StackPanel _buttons;
    private readonly Action<ActionChoice?>? _onPick;

    private IReadOnlyList<ActionChoice> _choices = [];
    private PillStyle _style = PillStyle.Color;
    private bool _showsNames = true;

    public StandalonePillBar(Action<ActionChoice?>? onPick = null)
    {
        _onPick = onPick;

        _buttons = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 2,
            VerticalAlignment = VerticalAlignment.Center,
        };

        _glide = new GlideArea
        {
            Radius = ArcTheme.ControlRadius,
            Children = { _buttons },
        };

        _ground = new Border
        {
            CornerRadius = new CornerRadius(ArcTheme.PanelRadius),
            BorderThickness = new Thickness(1),
            Padding = new Thickness(4),
            Child = _glide,
        };

        Content = _ground;
        HorizontalAlignment = HorizontalAlignment.Left;
        ActualThemeChanged += (_, _) => Rebuild();
    }

    public void Update(IReadOnlyList<ActionChoice> choices, PillStyle style, bool showsNames)
    {
        _choices = choices;
        _style = style;
        _showsNames = showsNames;
        Rebuild();
    }

    private void Rebuild()
    {
        ElementTheme theme = ActualTheme;
        _ground.Background = ArcTheme.RaisedBrush(theme);
        _ground.BorderBrush = ArcTheme.RaisedBorderBrush(theme);

        _buttons.Children.Clear();

        foreach (ActionChoice choice in _choices)
        {
            ActionChoice captured = choice;
            _buttons.Children.Add(BuildActionButton(captured, theme));
        }

        // Trailing overflow dots button ("...")
        var moreIcon = new LegatoIcon("ellipsis", 15)
        {
            Foreground = ArcTheme.SecondaryBrush(theme),
        };
        var moreBtn = ArcUi.CreateButton(moreIcon, ArcButtonKind.Quiet, () => _onPick?.Invoke(null));
        moreBtn.Width = ArcTheme.Reach;
        moreBtn.Height = ArcTheme.Reach;
        moreBtn.CornerRadius = new CornerRadius(ArcTheme.ControlRadius);
        GlideArea.SetTrack(moreBtn, true);
        AutomationProperties.SetName(moreBtn, "More actions");
        _buttons.Children.Add(moreBtn);

        _glide.RefreshItems();
    }

    private Button BuildActionButton(ActionChoice choice, ElementTheme theme)
    {
        SolidColorBrush iconBrush = _style == PillStyle.Color
            ? choice.Tone.ToArcTone().ColorBrush(theme)
            : ArcTheme.ForegroundBrush(theme);

        var icon = new LegatoIcon(choice.Symbol, 15)
        {
            Foreground = iconBrush,
            VerticalAlignment = VerticalAlignment.Center,
        };

        UIElement content;
        if (_showsNames)
        {
            var stack = new StackPanel
            {
                Orientation = Orientation.Horizontal,
                Spacing = 6,
                Padding = new Thickness(9, 0, 10, 0),
                VerticalAlignment = VerticalAlignment.Center,
            };
            stack.Children.Add(icon);
            stack.Children.Add(new TextBlock
            {
                Text = choice.Name,
                FontFamily = ArcFonts.UiMedium,
                FontWeight = FontWeights.Medium,
                FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
                Foreground = ArcTheme.ForegroundBrush(theme),
                VerticalAlignment = VerticalAlignment.Center,
            });
            content = stack;
        }
        else
        {
            content = icon;
        }

        var button = ArcUi.CreateButton(content, ArcButtonKind.Quiet, () => _onPick?.Invoke(choice));
        button.MinHeight = ArcTheme.Reach;
        button.MinWidth = _showsNames ? 0 : ArcTheme.Reach;
        button.Height = ArcTheme.Reach;
        button.CornerRadius = new CornerRadius(ArcTheme.ControlRadius);
        GlideArea.SetTrack(button, true);
        AutomationProperties.SetName(button, choice.Name);
        return button;
    }
}

/// <summary>
/// Settings page for configuring the floating selection pill: live preview, visibility switch,
/// 3 action slots, arrival delay, symbol color mode, and label mode.
/// Ported 1:1 from LegatoMac/Settings/PillPage.swift.
/// </summary>
public sealed class PillPage : UserControl
{
    private static readonly string[] PlaceTitles = ["First", "Second", "Third"];

    private readonly DeskModel _app;

    // Live preview controls
    private readonly Border _previewWell;
    private readonly Border _sampleHighlight;
    private readonly TextBlock _sampleSelectedText;
    private readonly TextBlock _sampleTailText;
    private readonly Grid _pillSlot;
    private readonly StandalonePillBar _pillBar;
    private CancellationTokenSource? _playCts;

    // Settings controls
    private readonly SwitchRow _showSwitch;
    private readonly StackPanel _dependentStack;
    private readonly RowGroup _placesGroup;
    private readonly ArcSegments _delaySegments;
    private readonly ArcSegments _styleSegments;
    private readonly ArcSegments _namesSegments;

    private bool _suppressEvents;
    private bool _lastShowsPill;
    private double _lastPillDelay;

    public PillPage(DeskModel app)
    {
        _app = app;
        _lastShowsPill = _app.Settings.Desk.ShowsPill;
        _lastPillDelay = _app.Settings.Desk.PillDelay;

        // --- Live Pill Preview ---
        _sampleSelectedText = new TextBlock
        {
            Text = "Bring a warm coat, because the wind is strong",
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Body),
            TextWrapping = TextWrapping.NoWrap,
        };
        _sampleHighlight = new Border
        {
            CornerRadius = new CornerRadius(3),
            Padding = new Thickness(2, 0, 2, 0),
            Child = _sampleSelectedText,
        };
        _sampleTailText = new TextBlock
        {
            Text = " on the upper deck.",
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Body),
            VerticalAlignment = VerticalAlignment.Center,
        };

        var sentenceFlow = new FlowPanel
        {
            HorizontalSpacing = 0,
            VerticalSpacing = 2,
        };
        sentenceFlow.Children.Add(_sampleHighlight);
        sentenceFlow.Children.Add(_sampleTailText);

        _pillBar = new StandalonePillBar(_ => ReplayPreview());
        _pillSlot = new Grid
        {
            MinHeight = 44,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            Children = { _pillBar },
        };

        var previewStack = new StackPanel { Spacing = 10 };
        previewStack.Children.Add(sentenceFlow);
        previewStack.Children.Add(_pillSlot);

        _previewWell = new Border
        {
            CornerRadius = new CornerRadius(ArcTheme.CardRadius),
            BorderThickness = new Thickness(1),
            Padding = new Thickness(20),
            Child = previewStack,
        };
        AutomationProperties.SetName(_previewWell, "The pill, as it looks now");

        // --- Show switch ---
        _showSwitch = new SwitchRow(
            "Show pill on selection",
            detail: null,
            isOn: _app.Settings.Desk.ShowsPill,
            onToggled: isOn =>
            {
                if (_suppressEvents) return;
                _app.Store.Update(s => s with { Desk = s.Desk with { ShowsPill = isOn } });
            });

        var showGroup = new RowGroup();
        showGroup.AddRow(_showSwitch);

        // --- Slots ---
        _placesGroup = new RowGroup
        {
            Title = "Its places",
            Note = "All other actions are behind the dots at its end. For a single word, Explain becomes Define.",
        };

        // --- Look ---
        _delaySegments = new ArcSegments();
        _delaySegments.SetItems(
            ("0", "Now"),
            ("0.5", "0.5 s"),
            ("1", "1 s"));
        _delaySegments.SelectionChanged += (_, item) =>
        {
            if (_suppressEvents) return;
            double delay = item.Id switch
            {
                "0.5" => 0.5,
                "1" => 1.0,
                _ => 0.0,
            };
            _app.Store.Update(s => s with { Desk = s.Desk with { PillDelay = delay } });
        };

        _styleSegments = new ArcSegments();
        _styleSegments.SetItems(
            ("color", "Color"),
            ("plain", "One tone"));
        _styleSegments.SelectionChanged += (_, item) =>
        {
            if (_suppressEvents) return;
            PillStyle style = item.Id == "plain" ? PillStyle.Plain : PillStyle.Color;
            _app.Store.Update(s => s with { Desk = s.Desk with { PillStyle = style } });
        };

        _namesSegments = new ArcSegments();
        _namesSegments.SetItems(
            ("names", "With names"),
            ("icons", "Symbols only"));
        _namesSegments.SelectionChanged += (_, item) =>
        {
            if (_suppressEvents) return;
            bool showNames = item.Id != "icons";
            _app.Store.Update(s => s with { Desk = s.Desk with { PillShowsNames = showNames } });
        };

        var lookGroup = new RowGroup { Title = "Its look" };
        lookGroup.AddRow(new SettingRow("Comes", control: _delaySegments));
        lookGroup.AddRow(new SettingRow("Symbols", control: _styleSegments));
        lookGroup.AddRow(new SettingRow("Labels", control: _namesSegments));

        _dependentStack = new StackPanel { Spacing = 24 };
        _dependentStack.Children.Add(_placesGroup);
        _dependentStack.Children.Add(lookGroup);

        var body = new SettingsPageBody("Select text in an app, and the pill comes beside it.");
        body.Add(_previewWell);
        body.Add(showGroup);
        body.Add(_dependentStack);

        Content = body;

        Loaded += OnLoaded;
        Unloaded += OnUnloaded;
        ActualThemeChanged += (_, _) => ApplyTheme();

        ApplyTheme();
        SyncFromSettings(replay: false);
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged += OnStateChanged;
        ApplyTheme();
        SyncFromSettings(replay: true);
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged -= OnStateChanged;
        CancelPlay();
    }

    private void OnStateChanged()
    {
        DispatcherQueue?.TryEnqueue(() =>
        {
            DeskSettings desk = _app.Settings.Desk;
            bool timingChanged = desk.ShowsPill != _lastShowsPill || !desk.PillDelay.Equals(_lastPillDelay);
            _lastShowsPill = desk.ShowsPill;
            _lastPillDelay = desk.PillDelay;
            SyncFromSettings(replay: timingChanged);
        });
    }

    private void ApplyTheme()
    {
        ElementTheme theme = ActualTheme;
        _previewWell.Background = ArcTheme.MutedBrush(theme);
        _previewWell.BorderBrush = ArcTheme.BorderBrush(theme);
        _sampleSelectedText.Foreground = ArcTheme.ForegroundBrush(theme);
        _sampleTailText.Foreground = ArcTheme.SecondaryBrush(theme);

        Color info = ArcTheme.Info(theme);
        _sampleHighlight.Background = new SolidColorBrush(Color.FromArgb(51, info.R, info.G, info.B));
    }

    private void SyncFromSettings(bool replay)
    {
        DeskSettings desk = _app.Settings.Desk;
        _suppressEvents = true;
        try
        {
            _showSwitch.IsOn = desk.ShowsPill;
            _delaySegments.SelectedId = desk.PillDelay switch
            {
                >= 0.9 => "1",
                >= 0.4 => "0.5",
                _ => "0",
            };
            _styleSegments.SelectedId = desk.PillStyle == PillStyle.Plain ? "plain" : "color";
            _namesSegments.SelectedId = desk.PillShowsNames ? "names" : "icons";
        }
        finally
        {
            _suppressEvents = false;
        }

        _dependentStack.Opacity = desk.ShowsPill ? 1.0 : 0.5;
        _dependentStack.IsHitTestVisible = desk.ShowsPill;
        _delaySegments.IsEnabled = desk.ShowsPill;
        _styleSegments.IsEnabled = desk.ShowsPill;
        _namesSegments.IsEnabled = desk.ShowsPill;

        RebuildPlaceRows();

        // Update live pill bar contents immediately
        List<ActionChoice> choices = ActionChoice.Pill(_app.Settings, "Bring a warm coat, because the wind is strong");
        _pillBar.Update(choices, desk.PillStyle, desk.PillShowsNames);

        if (replay)
        {
            ReplayPreview();
        }
        else if (!desk.ShowsPill)
        {
            _pillBar.Visibility = Visibility.Collapsed;
        }
    }

    private void RebuildPlaceRows()
    {
        _placesGroup.ClearRows();
        WritingSettings settings = _app.Settings;
        List<string> pillIds = settings.PillPlaces();
        bool enabled = settings.Desk.ShowsPill;

        for (int place = 0; place < ActionEdits.MostInPill; place++)
        {
            int capturedPlace = place;
            string? id = place < pillIds.Count ? pillIds[place] : null;
            WritingAction? action = id is not null ? settings.Actions.FirstOrDefault(a => a.Id == id) : null;
            List<ActionChoice> choices = settings.Actions
                .Where(a => a.IsOffered || a.Id == id)
                .Select(ActionChoice.ForAction)
                .Append(ActionChoice.Check)
                .ToList();

            ActionChoice? picked = choices.FirstOrDefault(c => c.Id == id);
            string title = PlaceTitles[place];
            string? detail = action is not null && !action.IsOffered
                ? $"{action.ShownName} is off on the page Actions."
                : null;

            var select = new SelectField
            {
                Title = title,
                Value = picked?.Name ?? "Empty",
                Icon = picked?.Symbol,
                Tone = (picked?.Tone ?? Tone.Neutral).ToArcTone(),
                SearchPrompt = "Find an action",
                IsEnabled = enabled,
                GroupsProvider = () => BuildPlaceMenu(choices, id, picked is null, capturedPlace),
            };

            _placesGroup.AddRow(new SettingRow(title, detail, select));
        }
    }

    private IReadOnlyList<MenuGroup> BuildPlaceMenu(
        List<ActionChoice> choices,
        string? currentId,
        bool isEmpty,
        int place)
    {
        var actionRows = choices.Select(choice =>
            new MenuRow(choice.Id, choice.Name, () => _app.Store.Update(s => s.SetPill(choice.Id, place)))
            {
                Icon = choice.Symbol,
                Tone = choice.Tone,
                IsPicked = choice.Id == currentId,
            });

        var emptyRow = new MenuRow(string.Empty, "Empty", () => _app.Store.Update(s => s.SetPill(null, place)))
        {
            IsPicked = isEmpty,
        };

        return [new MenuGroup(actionRows), new MenuGroup([emptyRow])];
    }

    private void ReplayPreview()
    {
        CancelPlay();
        DeskSettings desk = _app.Settings.Desk;
        if (!desk.ShowsPill)
        {
            _pillBar.Visibility = Visibility.Collapsed;
            return;
        }

        _pillBar.Visibility = Visibility.Collapsed;
        var cts = new CancellationTokenSource();
        _playCts = cts;
        double waitSec = 0.25 + desk.PillDelay;

        _ = Task.Run(async () =>
        {
            try
            {
                await Task.Delay(TimeSpan.FromSeconds(waitSec), cts.Token);
                if (!cts.IsCancellationRequested)
                {
                    DispatcherQueue?.TryEnqueue(() =>
                    {
                        if (cts.IsCancellationRequested || !_app.Settings.Desk.ShowsPill) return;
                        _pillBar.Visibility = Visibility.Visible;
                        ArcMotion.AnimateEntrance(_pillBar, offsetY: 4, duration: ArcMotion.Fast);
                    });
                }
            }
            catch (OperationCanceledException)
            {
            }
        });
    }

    private void CancelPlay()
    {
        if (_playCts is not null)
        {
            _playCts.Cancel();
            _playCts.Dispose();
            _playCts = null;
        }
    }
}
