#nullable enable

using System;
using System.Collections.Generic;
using System.Linq;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoDesk;
using LegatoWin.AppState;
using LegatoWin.Design;
using LegatoWin.Menu;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Windows.Foundation;

namespace LegatoWin.Pill;

/// <summary>
/// Tracks each action label's position relative to the top-left of <see cref="PillView"/>
/// so the picked action can morph smoothly into the Panel header.
/// </summary>
public sealed class PillPlaces
{
    public Dictionary<string, RectF> Frames { get; } = new(StringComparer.Ordinal);
}

/// <summary>
/// Floating action pill displayed beside newly selected text.
/// Ported 1:1 from LegatoMac/Pill/PillView.swift.
/// </summary>
public sealed class PillView : UserControl
{
    public const double Radius = 14.0;

    private readonly DeskModel _app;
    private readonly IReadOnlyList<ActionChoice>? _explicitChoices;
    private readonly SourceApp? _source;
    private readonly string? _goneId;
    private readonly PillPlaces _places;
    private readonly Action _close;
    private readonly Action<ActionChoice> _pick;

    private readonly GlideArea _glideArea;
    private readonly StackPanel _row;
    private readonly Dictionary<string, FrameworkElement> _labelElements = new(StringComparer.Ordinal);
    private Border? _divider;
    private LegatoIcon? _moreIcon;

    public PillPlaces Places => _places;

    public PillView(
        DeskModel app,
        IReadOnlyList<ActionChoice>? choices,
        SourceApp? source,
        Action<ActionChoice> pick,
        Action? close = null,
        PillPlaces? places = null,
        string? goneId = null)
    {
        _app = app;
        _explicitChoices = choices;
        _source = source;
        _pick = pick;
        _close = close ?? (() => { });
        _places = places ?? new PillPlaces();
        _goneId = goneId;

        _row = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 2,
            Padding = new Thickness(4),
            VerticalAlignment = VerticalAlignment.Center,
        };

        _glideArea = new GlideArea
        {
            Radius = Radius - 4.0, // 10px
            HorizontalAlignment = HorizontalAlignment.Left,
            VerticalAlignment = VerticalAlignment.Center,
        };
        _glideArea.Children.Add(_row);

        Content = _glideArea;
        HorizontalAlignment = HorizontalAlignment.Left;
        VerticalAlignment = VerticalAlignment.Center;
        IsTabStop = false;

        Loaded += OnLoaded;
        Unloaded += OnUnloaded;
        ActualThemeChanged += (_, _) => Rebuild();
        LayoutUpdated += OnLayoutUpdated;

        Rebuild();
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged += OnAppStateChanged;
        Rebuild();
        UpdateLabelFrames();
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        _app.StateChanged -= OnAppStateChanged;
    }

    private void OnAppStateChanged()
    {
        if (DispatcherQueue is { } dq)
            dq.TryEnqueue(Rebuild);
        else
            Rebuild();
    }

    private void OnLayoutUpdated(object? sender, object e)
    {
        UpdateLabelFrames();
    }

    private IReadOnlyList<ActionChoice> ResolveChoices() =>
        _explicitChoices ?? ActionChoice.Pill(_app.Settings, "A sentence.");

    private void Rebuild()
    {
        ElementTheme theme = ActualTheme;
        DeskSettings desk = _app.Settings.Desk;
        IReadOnlyList<ActionChoice> choices = ResolveChoices();

        _row.Children.Clear();
        _labelElements.Clear();

        Style? quietStyle = Application.Current?.Resources.TryGetValue("ArcQuietButtonStyle", out object? obj) == true
            ? obj as Style
            : null;

        foreach (ActionChoice choice in choices)
        {
            ActionChoice captured = choice;
            Brush tint = desk.PillStyle == PillStyle.Color
                ? MapTone(choice.Tone).ColorBrush(theme)
                : ArcTheme.SecondaryBrush(theme);

            var labelPanel = new StackPanel
            {
                Orientation = Orientation.Horizontal,
                Spacing = 7,
                VerticalAlignment = VerticalAlignment.Center,
                HorizontalAlignment = HorizontalAlignment.Center,
                Opacity = string.Equals(choice.Id, _goneId, StringComparison.Ordinal) ? 0.0 : 1.0,
                IsHitTestVisible = false,
            };

            var icon = new LegatoIcon(choice.Symbol, 16)
            {
                Foreground = tint,
                VerticalAlignment = VerticalAlignment.Center,
            };
            labelPanel.Children.Add(icon);

            if (desk.PillShowsNames)
            {
                var nameText = new TextBlock
                {
                    Text = choice.Name,
                    FontFamily = ArcFonts.UiMedium,
                    FontWeight = FontWeights.Medium,
                    FontSize = ArcFonts.Size(ArcTextStyle.Callout), // 13pt
                    Foreground = ArcTheme.ForegroundBrush(theme),
                    VerticalAlignment = VerticalAlignment.Center,
                    MaxLines = 1,
                };
                labelPanel.Children.Add(nameText);
            }

            _labelElements[choice.Id] = labelPanel;

            var button = new Button
            {
                Content = labelPanel,
                MinWidth = 34,
                MinHeight = 30,
                Padding = new Thickness(desk.PillShowsNames ? 10 : 0, 0, desk.PillShowsNames ? 10 : 0, 0),
                HorizontalContentAlignment = HorizontalAlignment.Center,
                VerticalContentAlignment = VerticalAlignment.Center,
                CornerRadius = new CornerRadius(Radius - 4.0),
                UseSystemFocusVisuals = false,
            };

            if (quietStyle is not null)
            {
                button.Style = quietStyle;
                button.MinWidth = 34;
                button.MinHeight = 30;
                button.Padding = new Thickness(desk.PillShowsNames ? 10 : 0, 0, desk.PillShowsNames ? 10 : 0, 0);
                button.HorizontalContentAlignment = HorizontalAlignment.Center;
                button.VerticalContentAlignment = VerticalAlignment.Center;
                button.CornerRadius = new CornerRadius(Radius - 4.0);
            }

            ArcFocusRing.SetRadius(button, Radius - 4.0);
            GlideArea.SetTrack(button, true);
            GlideArea.SetSqueeze(button, 0.97);
            AutomationProperties.SetName(button, choice.Name);
            if (!desk.PillShowsNames)
            {
                ToolTipService.SetToolTip(button, choice.Name);
            }

            button.Click += (_, _) => _pick(captured);
            _row.Children.Add(button);
        }

        // 1px x 16px vertical RaisedBorder divider with 3px horizontal margin
        _divider = new Border
        {
            Width = 1,
            Height = 16,
            Margin = new Thickness(3, 0, 3, 0),
            Background = ArcTheme.RaisedBorderBrush(theme),
            VerticalAlignment = VerticalAlignment.Center,
            IsHitTestVisible = false,
        };
        AutomationProperties.SetAccessibilityView(_divider, Microsoft.UI.Xaml.Automation.Peers.AccessibilityView.Raw);
        _row.Children.Add(_divider);

        // Overflow "..." DeskMenu (Look = Part, 30x30)
        _moreIcon = new LegatoIcon("ellipsis", 16)
        {
            Foreground = ArcTheme.SecondaryBrush(theme),
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
        };

        var moreHost = new Grid
        {
            Width = 30,
            Height = 30,
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
            Children = { _moreIcon },
        };

        var moreMenu = new DeskMenu
        {
            Title = "More",
            Look = MenuLook.Part,
            Width = 30,
            Height = 30,
            TriggerContent = moreHost,
            GroupsProvider = () => BuildMoreGroups(choices),
        };
        _row.Children.Add(moreMenu);

        _glideArea.RefreshItems();
    }

    private IReadOnlyList<MenuGroup> BuildMoreGroups(IReadOnlyList<ActionChoice> shownChoices)
    {
        var shownIds = new HashSet<string>(shownChoices.Select(c => c.Id), StringComparer.Ordinal);
        List<MenuRow> otherRows = ActionChoice.All(_app.Settings)
            .Where(c => !shownIds.Contains(c.Id))
            .Select(choice => new MenuRow(choice.Id, choice.Name, () => _pick(choice))
            {
                Icon = choice.Symbol,
                Tone = choice.Tone,
            })
            .ToList();

        var footerRows = new List<MenuRow>();
        if (_source is not null && !string.IsNullOrWhiteSpace(_source.Id) && _source.ProcessId != Environment.ProcessId)
        {
            string appId = _source.Id;
            string appName = string.IsNullOrWhiteSpace(_source.Name) ? _source.Id : _source.Name;
            footerRows.Add(new MenuRow("exclude", $"Not in {appName}", () =>
            {
                _app.Store.Update(s =>
                {
                    if (s.Desk.ExcludedApps.Any(e => string.Equals(e.Id, appId, StringComparison.OrdinalIgnoreCase)))
                        return s;
                    return s with
                    {
                        Desk = s.Desk with
                        {
                            ExcludedApps = [.. s.Desk.ExcludedApps, new ExcludedApp(appId, appName)],
                        },
                    };
                });
                _close();
            })
            {
                Icon = "eye.slash",
            });
        }

        footerRows.Add(new MenuRow("settings", "Settings", () =>
        {
            _close();
            _app.ShowSettings(SettingsPage.Pill);
        })
        {
            Icon = "gearshape",
        });

        var groups = new List<MenuGroup>();
        if (otherRows.Count > 0) groups.Add(new MenuGroup(otherRows));
        groups.Add(new MenuGroup(footerRows));
        return groups;
    }

    private void UpdateLabelFrames()
    {
        if (!IsLoaded) return;
        foreach (var (id, element) in _labelElements)
        {
            if (element.ActualWidth <= 0 || element.ActualHeight <= 0) continue;
            try
            {
                GeneralTransform transform = element.TransformToVisual(this);
                Point origin = transform.TransformPoint(new Point(0, 0));
                _places.Frames[id] = new RectF(origin.X, origin.Y, element.ActualWidth, element.ActualHeight);
            }
            catch
            {
                // Visual not mounted yet.
            }
        }
    }

    private static ArcTone MapTone(Tone tone) => tone switch
    {
        Tone.Info => ArcTone.Info,
        Tone.Success => ArcTone.Success,
        Tone.Warning => ArcTone.Warning,
        Tone.Danger => ArcTone.Danger,
        Tone.Violet => ArcTone.Violet,
        _ => ArcTone.Neutral,
    };
}
