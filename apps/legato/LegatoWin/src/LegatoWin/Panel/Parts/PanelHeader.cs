#nullable enable

using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoWin.AppState;
using LegatoWin.Design;
using LegatoWin.Menu;
using Microsoft.UI.Composition;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Hosting;
using Microsoft.UI.Xaml.Media;
using Windows.UI;

namespace LegatoWin.Panel;

/// <summary>
/// Panel header bar:
/// - Left: Action DeskMenu (Look=Quiet, 17px LegatoIcon with DrawIn on action change + name + rotating MenuChevron,
///   morphing smoothly from the clicked pill label) OR "&lt;- Last texts" back button on the Recent page.
/// - Right: GlideArea with Last texts icon (when Recent is non-empty), animated Pin icon, and Close icon.
/// Ported 1:1 from LegatoMac/Panel/Parts/PanelHeader.swift.
/// </summary>
public sealed class PanelHeader : UserControl
{
    private const double HeadIconSize = 17.0;
    private const double MorphTargetX = 18.0;
    private const double MorphTargetY = 24.0;

    private readonly DeskModel _app;
    private readonly PanelModel _model;
    private readonly PanelBounds _bounds;
    private readonly PanelEntrance _entrance;
    private readonly Action _close;

    private readonly Grid _leftHost;
    private readonly Button _backButton;
    private readonly LegatoIcon _backIcon;
    private readonly TextBlock _backText;

    private readonly DeskMenu _actionMenu;
    private readonly StackPanel _actionTriggerRow;
    private readonly StackPanel _headLabelRow;
    private readonly LegatoIcon _actionIcon;
    private readonly TextBlock _actionName;
    private readonly MenuChevron _actionChevron;
    private readonly ScaleTransform _morphScale;
    private readonly TranslateTransform _morphTranslate;

    private readonly GlideArea _rightGlide;
    private readonly PanelIconButton _recentButton;
    private readonly PanelIconButton _pinButton;
    private readonly LegatoIcon _pinFillOverlay;
    private readonly PanelIconButton _closeButton;

    private string? _lastChoiceId;
    private bool _lastPinned;

    public PanelHeader(
        DeskModel app,
        PanelModel model,
        PanelBounds bounds,
        PanelEntrance entrance,
        Action close)
    {
        _app = app;
        _model = model;
        _bounds = bounds;
        _entrance = entrance;
        _close = close;

        // Back button for Recent page
        _backIcon = new LegatoIcon("chevron.backward", 15) { VerticalAlignment = VerticalAlignment.Center };
        _backText = new TextBlock
        {
            Text = "Last texts",
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Body),
            VerticalAlignment = VerticalAlignment.Center,
        };
        var backRow = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 8,
            Padding = new Thickness(10, 0, 10, 0),
            MinHeight = 32,
            VerticalAlignment = VerticalAlignment.Center,
        };
        backRow.Children.Add(_backIcon);
        backRow.Children.Add(_backText);

        _backButton = new Button
        {
            Content = backRow,
            CornerRadius = new CornerRadius(10),
            UseSystemFocusVisuals = false,
            Visibility = Visibility.Collapsed,
        };
        PanelUi.ApplyStyle(_backButton, "ArcPlainButtonStyle");
        _backButton.Padding = new Thickness(0);
        _backButton.MinHeight = 32;
        ArcFocusRing.SetRadius(_backButton, 10);
        AutomationProperties.SetName(_backButton, "Last texts");
        AutomationProperties.SetHelpText(_backButton, "Goes back");
        _backButton.Click += (_, _) => _model.Page = PanelPageKind.Work;

        // Action picker DeskMenu
        _actionIcon = new LegatoIcon("sparkles", HeadIconSize) { VerticalAlignment = VerticalAlignment.Center };
        _actionName = new TextBlock
        {
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Body),
            VerticalAlignment = VerticalAlignment.Center,
        };
        _headLabelRow = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 8,
            VerticalAlignment = VerticalAlignment.Center,
        };
        _headLabelRow.Children.Add(_actionIcon);
        _headLabelRow.Children.Add(_actionName);

        _actionChevron = new MenuChevron();

        _morphScale = new ScaleTransform { ScaleX = 1, ScaleY = 1 };
        _morphTranslate = new TranslateTransform { X = 0, Y = 0 };
        var morphGroup = new TransformGroup();
        morphGroup.Children.Add(_morphScale);
        morphGroup.Children.Add(_morphTranslate);

        _actionTriggerRow = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 8,
            Padding = new Thickness(10, 0, 10, 0),
            MinHeight = 32,
            VerticalAlignment = VerticalAlignment.Center,
            RenderTransform = morphGroup,
            RenderTransformOrigin = new global::Windows.Foundation.Point(0, 0.5),
        };
        _actionTriggerRow.Children.Add(_headLabelRow);
        _actionTriggerRow.Children.Add(_actionChevron);

        _actionMenu = new DeskMenu
        {
            Title = "Action",
            Look = MenuLook.Quiet,
            TriggerContent = _actionTriggerRow,
            GroupsProvider = BuildActionGroups,
        };
        _actionMenu.IsOpenChanged += (_, open) => _actionChevron.IsOpen = open;

        _leftHost = new Grid { HorizontalAlignment = HorizontalAlignment.Left, VerticalAlignment = VerticalAlignment.Center };
        _leftHost.Children.Add(_actionMenu);
        _leftHost.Children.Add(_backButton);

        // Right GlideArea: Recent, Pin, Close
        _recentButton = new PanelIconButton("Last texts", "clock.arrow.circlepath", () => _model.Page = PanelPageKind.Recent);

        _pinFillOverlay = new LegatoIcon("pin.fill", 16)
        {
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
        };
        Visual pinFillVis = ElementCompositionPreview.GetElementVisual(_pinFillOverlay);
        pinFillVis.CenterPoint = new Vector3(8f, 8f, 0f);
        pinFillVis.Opacity = 0f;
        pinFillVis.Scale = new Vector3(0.6f, 0.6f, 1f);

        _pinButton = new PanelIconButton("Keep open", "pin", () => _model.IsPinned = !_model.IsPinned)
        {
            OverlayContent = _pinFillOverlay,
        };

        _closeButton = new PanelIconButton("Close", "xmark", _close, keys: "Esc", hasKeys: _bounds.HasKeys);

        var rightStack = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 0,
            VerticalAlignment = VerticalAlignment.Center,
        };
        rightStack.Children.Add(_recentButton);
        rightStack.Children.Add(_pinButton);
        rightStack.Children.Add(_closeButton);

        _rightGlide = new GlideArea
        {
            Radius = 10,
            HorizontalAlignment = HorizontalAlignment.Right,
            VerticalAlignment = VerticalAlignment.Center,
        };
        _rightGlide.Children.Add(rightStack);

        var root = new Grid
        {
            Padding = new Thickness(8, 8, 8, 2),
            ColumnSpacing = 8,
        };
        root.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        root.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        Grid.SetColumn(_leftHost, 0);
        Grid.SetColumn(_rightGlide, 1);
        root.Children.Add(_leftHost);
        root.Children.Add(_rightGlide);

        Content = root;
        IsTabStop = false;

        Loaded += OnLoaded;
        Unloaded += OnUnloaded;
        ActualThemeChanged += (_, _) => Refresh();

        Refresh();
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        _entrance.Changed += OnEntranceChanged;
        _bounds.Changed += OnBoundsChanged;
        _rightGlide.RefreshItems();
        Refresh();
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        _entrance.Changed -= OnEntranceChanged;
        _bounds.Changed -= OnBoundsChanged;
    }

    private void OnEntranceChanged() => ApplyEntrance();
    private void OnBoundsChanged() => Refresh();

    public void Refresh()
    {
        ElementTheme theme = ActualTheme;
        bool isRecent = _model.Page == PanelPageKind.Recent;

        _backButton.Visibility = isRecent ? Visibility.Visible : Visibility.Collapsed;
        _backIcon.Foreground = ArcTheme.SecondaryBrush(theme);
        _backText.Foreground = ArcTheme.ForegroundBrush(theme);

        ActionChoice? choice = _model.Choice;
        _actionMenu.Visibility = !isRecent && choice is not null ? Visibility.Visible : Visibility.Collapsed;

        if (choice is not null)
        {
            bool changed = _lastChoiceId is not null && !string.Equals(_lastChoiceId, choice.Id, StringComparison.Ordinal);
            _lastChoiceId = choice.Id;

            _actionMenu.Value = choice.Name;
            _actionIcon.Symbol = choice.Symbol;
            if (changed && IsLoaded)
            {
                _actionIcon.DrawIn();
            }
            _actionName.Text = choice.Name;
            _actionName.Foreground = ArcTheme.ForegroundBrush(theme);
        }

        bool showRecent = !isRecent && _model.Recent.Count > 0;
        _recentButton.Visibility = showRecent ? Visibility.Visible : Visibility.Collapsed;

        bool isPinned = _model.IsPinned;
        _pinButton.UpdateMeta(isPinned ? "Unpin" : "Keep open", null, false);
        SolidColorBrush pinBrush = isPinned ? ArcTheme.ForegroundBrush(theme) : ArcTheme.SecondaryBrush(theme);
        _pinButton.Tint = pinBrush;
        _pinFillOverlay.Foreground = pinBrush;

        if (isPinned != _lastPinned || !IsLoaded)
        {
            bool animate = IsLoaded && isPinned != _lastPinned;
            _lastPinned = isPinned;
            AnimatePinFill(isPinned, animate);
        }

        _closeButton.UpdateMeta("Close", "Esc", _bounds.HasKeys);
        ApplyEntrance();
    }

    private void ApplyEntrance()
    {
        ElementTheme theme = ActualTheme;
        _rightGlide.Opacity = _entrance.Shown;
        _actionChevron.Opacity = _entrance.Shown;

        if (_model.Choice is not { } choice) return;

        RectF? pillLabel = _entrance.LabelOf(choice);
        bool isFromPill = pillLabel.HasValue;
        double left = isFromPill ? 1.0 - _entrance.Moved : 0.0;

        Color toneColor = choice.Tone.ToArcTone().Color(theme);
        if (_app.Settings.Desk.PillStyle == PillStyle.Color || left <= 0.001)
        {
            _actionIcon.Foreground = new SolidColorBrush(toneColor);
        }
        else
        {
            Color sec = ArcTheme.Secondary(theme);
            double t = 1.0 - left;
            _actionIcon.Foreground = new SolidColorBrush(LerpColor(sec, toneColor, t));
        }

        _actionName.Opacity = _app.Settings.Desk.PillShowsNames || left <= 0.001 ? 1.0 : _entrance.Shown;
        _headLabelRow.Opacity = isFromPill ? 1.0 : _entrance.Shown;

        double scale = 1.0 - 0.06 * left;
        _morphScale.ScaleX = scale;
        _morphScale.ScaleY = scale;

        if (pillLabel is { } old && left > 0.001)
        {
            bool rtl = FlowDirection == FlowDirection.RightToLeft;
            double dx = rtl ? old.MaxX - (PanelView.PanelWidth - MorphTargetX) : old.MinX - MorphTargetX;
            _morphTranslate.X = (rtl ? -dx : dx) * left;
            _morphTranslate.Y = (old.MidY - MorphTargetY) * left;
        }
        else
        {
            _morphTranslate.X = 0;
            _morphTranslate.Y = 0;
        }
    }

    private void AnimatePinFill(bool isPinned, bool animate)
    {
        Visual vis = ElementCompositionPreview.GetElementVisual(_pinFillOverlay);
        vis.CenterPoint = new Vector3(8f, 8f, 0f);
        float targetScale = isPinned ? 1f : 0.6f;
        float targetOpacity = isPinned ? 1f : 0f;

        if (!animate || ArcMotion.ReduceMotion)
        {
            vis.StopAnimation("Scale");
            vis.StopAnimation("Opacity");
            vis.Scale = new Vector3(targetScale, targetScale, 1f);
            vis.Opacity = targetOpacity;
            return;
        }

        var spring = ArcMotion.CreateVector3Spring(vis.Compositor, new Vector3(targetScale, targetScale, 1f), ArcMotion.Press);
        vis.StartAnimation("Scale", spring);
        ArcMotion.AnimateFade(_pinFillOverlay, targetOpacity, ArcMotion.Fast);
    }

    private IReadOnlyList<MenuGroup> BuildActionGroups()
    {
        IReadOnlyList<ActionChoice> all = _model.Choices;
        string? pickedId = _model.Choice?.Id;

        var rows = new List<MenuRow>(all.Count);
        for (int i = 0; i < all.Count; i++)
        {
            ActionChoice choice = all[i];
            rows.Add(new MenuRow(choice.Id, choice.Name, () => _model.Pick(choice))
            {
                Icon = choice.Symbol,
                Tone = choice.Tone,
                Keys = i < 9 ? $"Ctrl+{i + 1}" : null,
                IsPicked = string.Equals(choice.Id, pickedId, StringComparison.Ordinal),
            });
        }

        int checkIndex = -1;
        for (int i = 0; i < all.Count; i++)
        {
            if (all[i].IsCheck)
            {
                checkIndex = i;
                break;
            }
        }

        int firstCount = (checkIndex >= 0 ? checkIndex : 0) + 1;
        firstCount = Math.Min(firstCount, rows.Count);

        var groups = new List<MenuGroup>();
        if (firstCount > 0) groups.Add(new MenuGroup(rows.Take(firstCount)));
        if (firstCount < rows.Count) groups.Add(new MenuGroup(rows.Skip(firstCount)));
        groups.Add(new MenuGroup([
            new MenuRow("settings", "Change the actions", () => _app.ShowSettings(SettingsPage.Actions))
            {
                Icon = "slider.horizontal.3",
            },
        ]));

        return groups;
    }

    private static Color LerpColor(Color a, Color b, double t)
    {
        t = Math.Clamp(t, 0.0, 1.0);
        return Color.FromArgb(
            (byte)Math.Round(a.A + (b.A - a.A) * t),
            (byte)Math.Round(a.R + (b.R - a.R) * t),
            (byte)Math.Round(a.G + (b.G - a.G) * t),
            (byte)Math.Round(a.B + (b.B - a.B) * t));
    }
}
