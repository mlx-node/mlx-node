#nullable enable

using System;
using System.Collections.Generic;
using System.Numerics;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.UI.Composition;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Automation.Peers;
using Microsoft.UI.Xaml.Automation.Provider;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Hosting;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Animation;
using Microsoft.UI.Xaml.Shapes;
using Windows.ApplicationModel.DataTransfer;
using Windows.Foundation;
using Windows.System;
using Windows.UI;
using Path = Microsoft.UI.Xaml.Shapes.Path;

namespace LegatoWin.Design;

/// <summary>
/// 32x18 Arc desktop toggle switch with spring-animated thumb, exact ControlOn/ControlTrack/ControlThumb/ControlThumbOn
/// tokens, optional left-side Header/Description, and keyboard-only 2px Arc focus ring around the capsule.
/// Ported from LegatoMac/App/DeskSwitch.swift.
/// </summary>
public sealed class DeskSwitch : Control
{
    public static readonly DependencyProperty IsOnProperty = DependencyProperty.Register(
        nameof(IsOn),
        typeof(bool),
        typeof(DeskSwitch),
        new PropertyMetadata(false, OnIsOnChanged));

    public static readonly DependencyProperty HeaderProperty = DependencyProperty.Register(
        nameof(Header),
        typeof(string),
        typeof(DeskSwitch),
        new PropertyMetadata(null, OnHeaderChanged));

    public static readonly DependencyProperty DescriptionProperty = DependencyProperty.Register(
        nameof(Description),
        typeof(string),
        typeof(DeskSwitch),
        new PropertyMetadata(null, OnHeaderChanged));

    private const double TrackWidth = 32;
    private const double TrackHeight = 18;
    private const double ThumbSize = 14;
    private const double ThumbMargin = 2;
    private const float ThumbTravel = (float)(TrackWidth - ThumbSize - ThumbMargin * 2); // 14px

    private readonly Grid _root;
    private readonly StackPanel _labelPanel;
    private readonly TextBlock _headerText;
    private readonly TextBlock _descriptionText;
    private readonly Grid _trackHost;
    private readonly Border _offTrack;
    private readonly Border _onTrack;
    private readonly Border _thumb;

    private ShapeVisual? _focusVisual;
    private bool _isFocused;
    private bool _isKeyboardFocused;

    public bool IsOn
    {
        get => (bool)GetValue(IsOnProperty);
        set => SetValue(IsOnProperty, value);
    }

    public string? Header
    {
        get => (string?)GetValue(HeaderProperty);
        set => SetValue(HeaderProperty, value);
    }

    public string? Description
    {
        get => (string?)GetValue(DescriptionProperty);
        set => SetValue(DescriptionProperty, value);
    }

    public event EventHandler<bool>? Toggled;

    public DeskSwitch()
    {
        UseSystemFocusVisuals = false;
        IsTabStop = true;
        MinHeight = ArcTheme.Reach;
        HorizontalAlignment = HorizontalAlignment.Stretch;

        _headerText = new TextBlock
        {
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Subheadline),
            TextWrapping = TextWrapping.Wrap,
            Visibility = Visibility.Collapsed,
        };

        _descriptionText = new TextBlock
        {
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            TextWrapping = TextWrapping.Wrap,
            Visibility = Visibility.Collapsed,
        };

        _labelPanel = new StackPanel
        {
            Spacing = 2,
            VerticalAlignment = VerticalAlignment.Center,
            Visibility = Visibility.Collapsed,
        };
        _labelPanel.Children.Add(_headerText);
        _labelPanel.Children.Add(_descriptionText);

        _offTrack = new Border
        {
            Width = TrackWidth,
            Height = TrackHeight,
            CornerRadius = new CornerRadius(TrackHeight / 2.0),
        };

        _onTrack = new Border
        {
            Width = TrackWidth,
            Height = TrackHeight,
            CornerRadius = new CornerRadius(TrackHeight / 2.0),
            Opacity = 0,
        };

        _thumb = new Border
        {
            Width = ThumbSize,
            Height = ThumbSize,
            CornerRadius = new CornerRadius(ThumbSize / 2.0),
            Margin = new Thickness(ThumbMargin),
            HorizontalAlignment = HorizontalAlignment.Left,
            VerticalAlignment = VerticalAlignment.Center,
        };
        ElementCompositionPreview.SetIsTranslationEnabled(_thumb, true);

        _trackHost = new Grid
        {
            Width = TrackWidth,
            Height = TrackHeight,
            VerticalAlignment = VerticalAlignment.Center,
            HorizontalAlignment = HorizontalAlignment.Right,
        };
        _trackHost.Children.Add(_offTrack);
        _trackHost.Children.Add(_onTrack);
        _trackHost.Children.Add(_thumb);

        _root = new Grid
        {
            ColumnSpacing = 12,
            Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0)),
        };
        _root.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        _root.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        Grid.SetColumn(_labelPanel, 0);
        Grid.SetColumn(_trackHost, 1);
        _root.Children.Add(_labelPanel);
        _root.Children.Add(_trackHost);

        Template = CreateDirectTemplate();

        Tapped += OnTapped;
        KeyDown += OnKeyDown;
        GotFocus += OnGotFocus;
        LostFocus += OnLostFocus;
        Loaded += OnLoaded;
        Unloaded += OnUnloaded;
        ActualThemeChanged += (_, _) => ApplyTheme(animate: false);
        IsEnabledChanged += (_, _) => UpdateEnabledOpacity();
        KeyboardFocusTracker.Shared.KeyboardFocusChanged += OnKeyboardFocusChanged;
    }

    protected override void OnApplyTemplate()
    {
        base.OnApplyTemplate();
        if (GetTemplateChild("PART_Host") is ContentPresenter presenter)
        {
            presenter.Content = _root;
        }

        UpdateLabels();
        ApplyTheme(animate: false);
        UpdateThumbState(animate: false);
        UpdateEnabledOpacity();
    }

    protected override AutomationPeer OnCreateAutomationPeer() => new DeskSwitchAutomationPeer(this);

    public void Toggle()
    {
        if (!IsEnabled)
        {
            return;
        }

        IsOn = !IsOn;
    }

    private void OnTapped(object sender, TappedRoutedEventArgs e)
    {
        if (!IsEnabled)
        {
            return;
        }

        KeyboardFocusTracker.Shared.NotifyPointerInteraction();
        Toggle();
        e.Handled = true;
    }

    private void OnKeyDown(object sender, KeyRoutedEventArgs e)
    {
        if (!IsEnabled)
        {
            return;
        }

        if (e.Key is VirtualKey.Space or VirtualKey.Enter)
        {
            Toggle();
            e.Handled = true;
        }
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        if (XamlRoot?.Content is UIElement root)
        {
            KeyboardFocusTracker.Shared.Attach(root);
        }

        ApplyTheme(animate: false);
        UpdateThumbState(animate: false);
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        _isFocused = false;
        _isKeyboardFocused = false;
        if (_focusVisual is not null)
        {
            _focusVisual.IsVisible = false;
        }
    }

    private void OnGotFocus(object sender, RoutedEventArgs e)
    {
        _isFocused = true;
        if (FocusState == FocusState.Keyboard)
        {
            KeyboardFocusTracker.Shared.NotifyKeyboardNavigation();
            _isKeyboardFocused = true;
        }
        else if (FocusState == FocusState.Pointer)
        {
            KeyboardFocusTracker.Shared.NotifyPointerInteraction();
            _isKeyboardFocused = false;
        }
        else
        {
            _isKeyboardFocused = KeyboardFocusTracker.Shared.IsKeyboardFocusActive;
        }

        RefreshFocusRing();
    }

    private void OnLostFocus(object sender, RoutedEventArgs e)
    {
        _isFocused = false;
        _isKeyboardFocused = false;
        RefreshFocusRing();
    }

    private void OnKeyboardFocusChanged(object? sender, bool isKeyboard)
    {
        if (_isFocused)
        {
            _isKeyboardFocused = isKeyboard;
            RefreshFocusRing();
        }
    }

    private void RefreshFocusRing()
    {
        _focusVisual = ArcFocusRing.UpdateTargetVisual(
            _trackHost,
            _focusVisual,
            _isFocused && _isKeyboardFocused,
            TrackHeight / 2.0,
            ActualTheme);
    }

    private void UpdateLabels()
    {
        bool hasHeader = !string.IsNullOrEmpty(Header);
        bool hasDesc = !string.IsNullOrEmpty(Description);
        _headerText.Text = Header ?? string.Empty;
        _headerText.Visibility = hasHeader ? Visibility.Visible : Visibility.Collapsed;
        _descriptionText.Text = Description ?? string.Empty;
        _descriptionText.Visibility = hasDesc ? Visibility.Visible : Visibility.Collapsed;
        _labelPanel.Visibility = (hasHeader || hasDesc) ? Visibility.Visible : Visibility.Collapsed;
        _root.ColumnDefinitions[0].Width = (hasHeader || hasDesc)
            ? new GridLength(1, GridUnitType.Star)
            : new GridLength(0);
        _root.ColumnSpacing = (hasHeader || hasDesc) ? 12 : 0;

        if (hasHeader && string.IsNullOrEmpty(AutomationProperties.GetName(this)))
        {
            AutomationProperties.SetName(this, Header);
        }
    }

    private void ApplyTheme(bool animate)
    {
        ElementTheme theme = ActualTheme;
        _headerText.Foreground = ArcTheme.ForegroundBrush(theme);
        _descriptionText.Foreground = ArcTheme.SecondaryBrush(theme);
        _offTrack.Background = ArcTheme.ControlTrackBrush(theme);
        _onTrack.Background = ArcTheme.ControlOnBrush(theme);
        _thumb.Background = IsOn
            ? ArcTheme.ControlThumbOnBrush(theme)
            : ArcTheme.ControlThumbBrush(theme);

        if (_isFocused && _isKeyboardFocused)
        {
            RefreshFocusRing();
        }

        if (!animate)
        {
            Visual onVis = ElementCompositionPreview.GetElementVisual(_onTrack);
            onVis.StopAnimation("Opacity");
            onVis.Opacity = IsOn ? 1f : 0f;
            _onTrack.Opacity = 1;
        }
    }

    private void UpdateThumbState(bool animate)
    {
        float targetX = IsOn ? ThumbTravel : 0f;
        _thumb.Background = IsOn
            ? ArcTheme.ControlThumbOnBrush(ActualTheme)
            : ArcTheme.ControlThumbBrush(ActualTheme);

        _onTrack.Opacity = 1;
        if (animate && IsLoaded)
        {
            ArcMotion.AnimateTranslation(_thumb, targetX, 0f, ArcMotion.Thumb, useSpring: true);
            ArcMotion.AnimateFade(_onTrack, IsOn ? 1f : 0f, ArcMotion.Fast);
        }
        else
        {
            Visual thumbVis = ElementCompositionPreview.GetElementVisual(_thumb);
            thumbVis.StopAnimation("Translation");
            thumbVis.Properties.InsertVector3("Translation", new Vector3(targetX, 0f, 0f));

            Visual onVis = ElementCompositionPreview.GetElementVisual(_onTrack);
            onVis.StopAnimation("Opacity");
            onVis.Opacity = IsOn ? 1f : 0f;
        }
    }

    private void UpdateEnabledOpacity()
    {
        Opacity = IsEnabled ? 1.0 : 0.45;
    }

    private static void OnIsOnChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is DeskSwitch sw)
        {
            bool newValue = (bool)e.NewValue;
            sw.UpdateThumbState(animate: true);
            sw.Toggled?.Invoke(sw, newValue);

            if (FrameworkElementAutomationPeer.FromElement(sw) is DeskSwitchAutomationPeer peer)
            {
                peer.RaiseToggleStateChanged((bool)e.OldValue, newValue);
            }
        }
    }

    private static void OnHeaderChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is DeskSwitch sw)
        {
            sw.UpdateLabels();
        }
    }

    private static ControlTemplate CreateDirectTemplate() =>
        (ControlTemplate)Microsoft.UI.Xaml.Markup.XamlReader.Load(
            """
            <ControlTemplate xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation"
                             xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml"
                             TargetType="Control">
                <ContentPresenter x:Name="PART_Host" />
            </ControlTemplate>
            """);

    private sealed class DeskSwitchAutomationPeer : FrameworkElementAutomationPeer, IToggleProvider
    {
        private readonly DeskSwitch _owner;

        public DeskSwitchAutomationPeer(DeskSwitch owner)
            : base(owner)
        {
            _owner = owner;
        }

        public ToggleState ToggleState => _owner.IsOn ? ToggleState.On : ToggleState.Off;

        public void Toggle() => _owner.Toggle();

        protected override AutomationControlType GetAutomationControlTypeCore() => AutomationControlType.CheckBox;

        protected override object? GetPatternCore(PatternInterface patternInterface) =>
            patternInterface == PatternInterface.Toggle ? this : base.GetPatternCore(patternInterface);

        public void RaiseToggleStateChanged(bool oldValue, bool newValue)
        {
            RaisePropertyChangedEvent(
                TogglePatternIdentifiers.ToggleStateProperty,
                oldValue ? ToggleState.On : ToggleState.Off,
                newValue ? ToggleState.On : ToggleState.Off);
        }
    }
}

/// <summary>
/// 16x16 animated radio indicator with 1.5px ring and spring-scaled 8x8 center dot.
/// Ported from Shared/RadioMark.swift.
/// </summary>
public sealed class RadioMark : UserControl
{
    public static readonly DependencyProperty IsPickedProperty = DependencyProperty.Register(
        nameof(IsPicked),
        typeof(bool),
        typeof(RadioMark),
        new PropertyMetadata(false, OnIsPickedChanged));

    private readonly Ellipse _ring;
    private readonly Ellipse _dot;

    public bool IsPicked
    {
        get => (bool)GetValue(IsPickedProperty);
        set => SetValue(IsPickedProperty, value);
    }

    public RadioMark()
    {
        Width = 16;
        Height = 16;
        IsTabStop = false;
        IsHitTestVisible = false;
        AutomationProperties.SetAccessibilityView(this, AccessibilityView.Raw);

        _ring = new Ellipse
        {
            Width = 16,
            Height = 16,
            StrokeThickness = 1.5,
        };

        _dot = new Ellipse
        {
            Width = 8,
            Height = 8,
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
        };

        var grid = new Grid { Width = 16, Height = 16 };
        grid.Children.Add(_ring);
        grid.Children.Add(_dot);
        Content = grid;

        Loaded += (_, _) => ApplyVisualState(animate: false);
        ActualThemeChanged += (_, _) => ApplyColors();
        ApplyColors();
        ApplyVisualState(animate: false);
    }

    private static void OnIsPickedChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is RadioMark mark)
        {
            mark.ApplyVisualState(animate: mark.IsLoaded);
        }
    }

    private void ApplyColors()
    {
        ElementTheme theme = ActualTheme;
        _ring.Stroke = IsPicked ? ArcTheme.ControlOnBrush(theme) : ArcTheme.BorderStrongBrush(theme);
        _dot.Fill = ArcTheme.ControlOnBrush(theme);
    }

    private void ApplyVisualState(bool animate)
    {
        ApplyColors();

        Visual dotVis = ElementCompositionPreview.GetElementVisual(_dot);
        dotVis.CenterPoint = new Vector3(4f, 4f, 0f);
        float targetScale = IsPicked ? 1f : 0.3f;
        float targetOpacity = IsPicked ? 1f : 0f;

        if (!animate || ArcMotion.ReduceMotion)
        {
            dotVis.StopAnimation("Scale");
            dotVis.StopAnimation("Opacity");
            dotVis.Scale = new Vector3(targetScale, targetScale, 1f);
            dotVis.Opacity = targetOpacity;
            return;
        }

        Compositor compositor = dotVis.Compositor;
        var scaleSpring = ArcMotion.CreateVector3Spring(compositor, new Vector3(targetScale, targetScale, 1f), ArcMotion.Press);
        dotVis.StartAnimation("Scale", scaleSpring);
        ArcMotion.AnimateFade(_dot, targetOpacity, ArcMotion.Fast);
    }
}

/// <summary>
/// One option in an ArcSegments segmented control.
/// </summary>
public sealed record ArcSegmentItem(string Id, string Label);

/// <summary>
/// Sliding-thumb segmented control matching Shared/Segments.swift using a Composition spring.
/// </summary>
public sealed class ArcSegments : UserControl
{
    private const double Room = 3.0;
    private const double ThumbCorner = ArcTheme.ControlRadius - Room; // 7px

    public static readonly DependencyProperty SelectedIndexProperty = DependencyProperty.Register(
        nameof(SelectedIndex),
        typeof(int),
        typeof(ArcSegments),
        new PropertyMetadata(-1, OnSelectedIndexChanged));

    private readonly Border _track;
    private readonly Grid _innerGrid;
    private readonly Canvas _thumbCanvas;
    private readonly Border _thumb;
    private readonly StackPanel _buttonsPanel;
    private readonly List<ArcSegmentItem> _items = new();
    private readonly List<Button> _buttons = new();
    private readonly HashSet<int> _hoveredIndices = new();

    public IReadOnlyList<ArcSegmentItem> Items => _items;

    public int SelectedIndex
    {
        get => (int)GetValue(SelectedIndexProperty);
        set => SetValue(SelectedIndexProperty, value);
    }

    public string? SelectedId
    {
        get => SelectedIndex >= 0 && SelectedIndex < _items.Count ? _items[SelectedIndex].Id : null;
        set
        {
            int idx = _items.FindIndex(item => string.Equals(item.Id, value, StringComparison.Ordinal));
            if (idx >= 0)
            {
                SelectedIndex = idx;
            }
        }
    }

    public event EventHandler<ArcSegmentItem>? SelectionChanged;

    public ArcSegments()
    {
        _thumb = new Border
        {
            CornerRadius = new CornerRadius(ThumbCorner),
            BorderThickness = new Thickness(1),
            IsHitTestVisible = false,
            Opacity = 0,
        };
        ElementCompositionPreview.SetIsTranslationEnabled(_thumb, true);

        _thumbCanvas = new Canvas { IsHitTestVisible = false };
        _thumbCanvas.Children.Add(_thumb);

        _buttonsPanel = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 2,
        };

        _innerGrid = new Grid();
        _innerGrid.Children.Add(_thumbCanvas);
        _innerGrid.Children.Add(_buttonsPanel);

        _track = new Border
        {
            CornerRadius = new CornerRadius(ArcTheme.ControlRadius),
            BorderThickness = new Thickness(1),
            Padding = new Thickness(Room),
            Child = _innerGrid,
        };

        Content = _track;
        HorizontalAlignment = HorizontalAlignment.Left;
        Loaded += (_, _) =>
        {
            ApplyTheme();
            UpdateThumbPosition(animate: false);
        };
        SizeChanged += (_, _) => UpdateThumbPosition(animate: false);
        ActualThemeChanged += (_, _) => ApplyTheme();
        IsEnabledChanged += (_, _) => ApplyTheme();
    }

    public void SetItems(IEnumerable<ArcSegmentItem> items, string? selectedId = null)
    {
        _items.Clear();
        _buttons.Clear();
        _hoveredIndices.Clear();
        _buttonsPanel.Children.Clear();

        foreach (ArcSegmentItem item in items)
        {
            int index = _items.Count;
            _items.Add(item);

            var label = new TextBlock
            {
                Text = item.Label,
                FontFamily = ArcFonts.UiMedium,
                FontWeight = FontWeights.Medium,
                FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
                VerticalAlignment = VerticalAlignment.Center,
            };

            var button = new Button
            {
                Content = label,
                Padding = new Thickness(10, 0, 10, 0),
                MinHeight = 26,
                MinWidth = 0,
                Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0)),
                BorderThickness = new Thickness(0),
                CornerRadius = new CornerRadius(ThumbCorner),
                UseSystemFocusVisuals = false,
            };
            ArcFocusRing.SetRadius(button, ThumbCorner);

            if (Application.Current?.Resources.TryGetValue("ArcQuietButtonStyle", out object? styleObj) == true &&
                styleObj is Style quietStyle)
            {
                button.Style = quietStyle;
                button.Padding = new Thickness(10, 0, 10, 0);
                button.MinHeight = 26;
                ArcFocusRing.SetRadius(button, ThumbCorner);
            }

            button.Click += (_, _) =>
            {
                if (IsEnabled)
                {
                    SelectedIndex = index;
                }
            };
            button.PointerEntered += (_, _) =>
            {
                _hoveredIndices.Add(index);
                UpdateButtonForeground(index);
            };
            button.PointerExited += (_, _) =>
            {
                _hoveredIndices.Remove(index);
                UpdateButtonForeground(index);
            };
            button.KeyDown += (_, e) => OnSegmentKeyDown(index, e);

            _buttons.Add(button);
            _buttonsPanel.Children.Add(button);
        }

        if (selectedId is not null)
        {
            int match = _items.FindIndex(i => string.Equals(i.Id, selectedId, StringComparison.Ordinal));
            SelectedIndex = match >= 0 ? match : (_items.Count > 0 ? 0 : -1);
        }
        else if (_items.Count > 0 && (SelectedIndex < 0 || SelectedIndex >= _items.Count))
        {
            SelectedIndex = 0;
        }

        ApplyTheme();
        DispatcherQueue?.TryEnqueue(() => UpdateThumbPosition(animate: false));
    }

    public void SetItems(params (string Id, string Label)[] items)
    {
        var list = new List<ArcSegmentItem>(items.Length);
        foreach (var (id, label) in items)
        {
            list.Add(new ArcSegmentItem(id, label));
        }

        SetItems(list);
    }

    private void OnSegmentKeyDown(int index, KeyRoutedEventArgs e)
    {
        if (!IsEnabled || _buttons.Count == 0)
        {
            return;
        }

        if (e.Key == VirtualKey.Left && index > 0)
        {
            SelectedIndex = index - 1;
            _buttons[index - 1].Focus(FocusState.Keyboard);
            e.Handled = true;
        }
        else if (e.Key == VirtualKey.Right && index < _buttons.Count - 1)
        {
            SelectedIndex = index + 1;
            _buttons[index + 1].Focus(FocusState.Keyboard);
            e.Handled = true;
        }
    }

    private static void OnSelectedIndexChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is ArcSegments seg)
        {
            seg.UpdateAllButtonForegrounds();
            seg.UpdateThumbPosition(animate: seg.IsLoaded);
            int idx = seg.SelectedIndex;
            if (idx >= 0 && idx < seg._items.Count)
            {
                seg.SelectionChanged?.Invoke(seg, seg._items[idx]);
            }
        }
    }

    private void ApplyTheme()
    {
        ElementTheme theme = ActualTheme;
        _track.Background = ArcTheme.MutedBrush(theme);
        _track.BorderBrush = ArcTheme.BorderBrush(theme);
        _thumb.Background = ArcTheme.SurfaceBrush(theme);
        _thumb.BorderBrush = ArcTheme.BorderBrush(theme);
        UpdateAllButtonForegrounds();
    }

    private void UpdateAllButtonForegrounds()
    {
        for (int i = 0; i < _buttons.Count; i++)
        {
            UpdateButtonForeground(i);
        }
    }

    private void UpdateButtonForeground(int index)
    {
        if (index < 0 || index >= _buttons.Count)
        {
            return;
        }

        if (_buttons[index].Content is TextBlock tb)
        {
            bool picked = index == SelectedIndex && IsEnabled;
            bool hovered = _hoveredIndices.Contains(index) && IsEnabled;
            tb.Foreground = (picked || hovered)
                ? ArcTheme.ForegroundBrush(ActualTheme)
                : ArcTheme.SecondaryBrush(ActualTheme);
        }
    }

    private void UpdateThumbPosition(bool animate)
    {
        int idx = SelectedIndex;
        if (idx < 0 || idx >= _buttons.Count)
        {
            _thumb.Opacity = 0;
            return;
        }

        Button target = _buttons[idx];
        if (target.ActualWidth <= 0 || target.ActualHeight <= 0)
        {
            return;
        }

        try
        {
            Point origin = target.TransformToVisual(_innerGrid).TransformPoint(new Point(0, 0));
            _thumb.Width = target.ActualWidth;
            _thumb.Height = target.ActualHeight;
            _thumb.Opacity = 1;

            if (animate && !ArcMotion.ReduceMotion)
            {
                ArcMotion.AnimateTranslation(_thumb, (float)origin.X, (float)origin.Y, ArcMotion.Press, useSpring: true);
            }
            else
            {
                Visual visual = ElementCompositionPreview.GetElementVisual(_thumb);
                visual.StopAnimation("Translation");
                visual.Properties.InsertVector3("Translation", new Vector3((float)origin.X, (float)origin.Y, 0f));
            }
        }
        catch
        {
            // Element not yet in visual tree.
        }
    }
}

/// <summary>
/// Circular status indicator dot with optional breathing pulse animation.
/// Ported from Portato/Design/Parts.swift StatusDot.
/// </summary>
public sealed class StatusDot : UserControl
{
    public static readonly DependencyProperty ToneProperty = DependencyProperty.Register(
        nameof(Tone),
        typeof(ArcTone),
        typeof(StatusDot),
        new PropertyMetadata(ArcTone.Neutral, OnVisualChanged));

    public static readonly DependencyProperty DotBrushProperty = DependencyProperty.Register(
        nameof(DotBrush),
        typeof(Brush),
        typeof(StatusDot),
        new PropertyMetadata(null, OnVisualChanged));

    public static readonly DependencyProperty SizeProperty = DependencyProperty.Register(
        nameof(Size),
        typeof(double),
        typeof(StatusDot),
        new PropertyMetadata(8.0, OnVisualChanged));

    public static readonly DependencyProperty IsPulsingProperty = DependencyProperty.Register(
        nameof(IsPulsing),
        typeof(bool),
        typeof(StatusDot),
        new PropertyMetadata(false, OnPulseChanged));

    private readonly Ellipse _circle;

    public ArcTone Tone
    {
        get => (ArcTone)GetValue(ToneProperty);
        set => SetValue(ToneProperty, value);
    }

    public Brush? DotBrush
    {
        get => (Brush?)GetValue(DotBrushProperty);
        set => SetValue(DotBrushProperty, value);
    }

    public double Size
    {
        get => (double)GetValue(SizeProperty);
        set => SetValue(SizeProperty, value);
    }

    public bool IsPulsing
    {
        get => (bool)GetValue(IsPulsingProperty);
        set => SetValue(IsPulsingProperty, value);
    }

    public StatusDot()
    {
        _circle = new Ellipse { Width = Size, Height = Size };
        Content = _circle;
        IsTabStop = false;
        IsHitTestVisible = false;
        VerticalAlignment = VerticalAlignment.Center;
        AutomationProperties.SetAccessibilityView(this, AccessibilityView.Raw);

        Loaded += (_, _) =>
        {
            UpdateVisual();
            ArcMotion.AnimatePulse(_circle, IsPulsing);
        };
        Unloaded += (_, _) => ArcMotion.AnimatePulse(_circle, false);
        ActualThemeChanged += (_, _) => UpdateVisual();
        UpdateVisual();
    }

    private static void OnVisualChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is StatusDot dot)
        {
            dot.UpdateVisual();
        }
    }

    private static void OnPulseChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is StatusDot dot && dot.IsLoaded)
        {
            ArcMotion.AnimatePulse(dot._circle, dot.IsPulsing);
        }
    }

    private void UpdateVisual()
    {
        double size = Math.Max(4.0, Size);
        Width = size;
        Height = size;
        _circle.Width = size;
        _circle.Height = size;
        _circle.Fill = DotBrush ?? ArcTheme.ToneColorBrush(Tone, ActualTheme);
    }
}

/// <summary>
/// Short state or fact badge on its semantic tone fill (or outlined).
/// Ported from Portato/Design/Parts.swift Badge.
/// </summary>
public sealed class ArcBadge : UserControl
{
    public static readonly DependencyProperty TextProperty = DependencyProperty.Register(
        nameof(Text),
        typeof(string),
        typeof(ArcBadge),
        new PropertyMetadata(string.Empty, OnVisualChanged));

    public static readonly DependencyProperty ToneProperty = DependencyProperty.Register(
        nameof(Tone),
        typeof(ArcTone),
        typeof(ArcBadge),
        new PropertyMetadata(ArcTone.Neutral, OnVisualChanged));

    public static readonly DependencyProperty IsOutlinedProperty = DependencyProperty.Register(
        nameof(IsOutlined),
        typeof(bool),
        typeof(ArcBadge),
        new PropertyMetadata(false, OnVisualChanged));

    public static readonly DependencyProperty BadgeContentProperty = DependencyProperty.Register(
        nameof(BadgeContent),
        typeof(UIElement),
        typeof(ArcBadge),
        new PropertyMetadata(null, OnVisualChanged));

    private readonly Border _border;
    private readonly TextBlock _textBlock;

    public string Text
    {
        get => (string)GetValue(TextProperty);
        set => SetValue(TextProperty, value);
    }

    public ArcTone Tone
    {
        get => (ArcTone)GetValue(ToneProperty);
        set => SetValue(ToneProperty, value);
    }

    public bool IsOutlined
    {
        get => (bool)GetValue(IsOutlinedProperty);
        set => SetValue(IsOutlinedProperty, value);
    }

    public UIElement? BadgeContent
    {
        get => (UIElement?)GetValue(BadgeContentProperty);
        set => SetValue(BadgeContentProperty, value);
    }

    public ArcBadge()
    {
        _textBlock = new TextBlock
        {
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Caption),
            MaxLines = 1,
            TextTrimming = TextTrimming.CharacterEllipsis,
        };

        _border = new Border
        {
            CornerRadius = new CornerRadius(6),
            Padding = new Thickness(8, 4, 8, 4),
            Child = _textBlock,
        };

        Content = _border;
        IsTabStop = false;
        ActualThemeChanged += (_, _) => UpdateVisual();
        UpdateVisual();
    }

    private static void OnVisualChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is ArcBadge badge)
        {
            badge.UpdateVisual();
        }
    }

    private void UpdateVisual()
    {
        ElementTheme theme = ActualTheme;
        _border.Background = IsOutlined
            ? new SolidColorBrush(Color.FromArgb(0, 0, 0, 0))
            : ArcTheme.ToneFillBrush(Tone, theme);
        _border.BorderThickness = IsOutlined ? new Thickness(1) : new Thickness(0);
        _border.BorderBrush = IsOutlined ? ArcTheme.BorderBrush(theme) : null;

        if (BadgeContent is not null)
        {
            _border.Child = BadgeContent;
        }
        else
        {
            _textBlock.Text = Text;
            _textBlock.Foreground = ArcTheme.ToneInkBrush(Tone, theme);
            _border.Child = _textBlock;
        }
    }
}

/// <summary>
/// Semantic state badge with a 6px dot and optional live shimmer on its label.
/// Ported from Portato/Design/Parts.swift StateBadge.
/// </summary>
public sealed class StateBadge : UserControl
{
    public static readonly DependencyProperty TextProperty = DependencyProperty.Register(
        nameof(Text),
        typeof(string),
        typeof(StateBadge),
        new PropertyMetadata(string.Empty, OnVisualChanged));

    public static readonly DependencyProperty ToneProperty = DependencyProperty.Register(
        nameof(Tone),
        typeof(ArcTone),
        typeof(StateBadge),
        new PropertyMetadata(ArcTone.Neutral, OnVisualChanged));

    public static readonly DependencyProperty IsLiveProperty = DependencyProperty.Register(
        nameof(IsLive),
        typeof(bool),
        typeof(StateBadge),
        new PropertyMetadata(false, OnLiveChanged));

    public static readonly DependencyProperty IsOutlinedProperty = DependencyProperty.Register(
        nameof(IsOutlined),
        typeof(bool),
        typeof(StateBadge),
        new PropertyMetadata(false, OnVisualChanged));

    public static readonly DependencyProperty DotBrushProperty = DependencyProperty.Register(
        nameof(DotBrush),
        typeof(Brush),
        typeof(StateBadge),
        new PropertyMetadata(null, OnVisualChanged));

    private readonly ArcBadge _badge;
    private readonly Ellipse _dot;
    private readonly TextBlock _label;

    public string Text
    {
        get => (string)GetValue(TextProperty);
        set => SetValue(TextProperty, value);
    }

    public ArcTone Tone
    {
        get => (ArcTone)GetValue(ToneProperty);
        set => SetValue(ToneProperty, value);
    }

    public bool IsLive
    {
        get => (bool)GetValue(IsLiveProperty);
        set => SetValue(IsLiveProperty, value);
    }

    public bool IsOutlined
    {
        get => (bool)GetValue(IsOutlinedProperty);
        set => SetValue(IsOutlinedProperty, value);
    }

    public Brush? DotBrush
    {
        get => (Brush?)GetValue(DotBrushProperty);
        set => SetValue(DotBrushProperty, value);
    }

    public StateBadge()
    {
        _dot = new Ellipse
        {
            Width = 6,
            Height = 6,
            VerticalAlignment = VerticalAlignment.Center,
        };

        _label = new TextBlock
        {
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Caption),
            MaxLines = 1,
            VerticalAlignment = VerticalAlignment.Center,
        };

        var row = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 6,
            VerticalAlignment = VerticalAlignment.Center,
        };
        row.Children.Add(_dot);
        row.Children.Add(_label);

        _badge = new ArcBadge { BadgeContent = row };
        Content = _badge;
        IsTabStop = false;

        Loaded += (_, _) =>
        {
            UpdateVisual();
            ArcMotion.AnimateShimmer(_label, IsLive, lowOpacity: 0.72f);
        };
        Unloaded += (_, _) => ArcMotion.AnimateShimmer(_label, false);
        ActualThemeChanged += (_, _) => UpdateVisual();
        UpdateVisual();
    }

    private static void OnVisualChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is StateBadge badge)
        {
            badge.UpdateVisual();
        }
    }

    private static void OnLiveChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is StateBadge badge && badge.IsLoaded)
        {
            ArcMotion.AnimateShimmer(badge._label, badge.IsLive, lowOpacity: 0.72f);
        }
    }

    private void UpdateVisual()
    {
        ElementTheme theme = ActualTheme;
        _badge.Tone = Tone;
        _badge.IsOutlined = IsOutlined;
        _label.Text = Text;
        _label.Foreground = ArcTheme.ToneInkBrush(Tone, theme);
        _dot.Fill = DotBrush ?? (Tone == ArcTone.Neutral
            ? ArcTheme.TertiaryBrush(theme)
            : ArcTheme.ToneColorBrush(Tone, theme));
    }
}

/// <summary>
/// 72px (or custom size) success circle with a stroke-animated checkmark.
/// Ported from Portato/Design/Parts.swift DrawnCheck.
/// </summary>
public sealed class DrawnCheck : UserControl
{
    public static readonly DependencyProperty SizeProperty = DependencyProperty.Register(
        nameof(Size),
        typeof(double),
        typeof(DrawnCheck),
        new PropertyMetadata(72.0, OnVisualChanged));

    public static readonly DependencyProperty DrawsProperty = DependencyProperty.Register(
        nameof(Draws),
        typeof(bool),
        typeof(DrawnCheck),
        new PropertyMetadata(true));

    private readonly Ellipse _circle;
    private readonly Path _checkPath;
    private double _checkLength;
    private double _strokeWidth;
    private Storyboard? _storyboard;

    public double Size
    {
        get => (double)GetValue(SizeProperty);
        set => SetValue(SizeProperty, value);
    }

    public bool Draws
    {
        get => (bool)GetValue(DrawsProperty);
        set => SetValue(DrawsProperty, value);
    }

    public DrawnCheck()
    {
        _circle = new Ellipse();
        _checkPath = new Path
        {
            StrokeStartLineCap = PenLineCap.Round,
            StrokeEndLineCap = PenLineCap.Round,
            StrokeLineJoin = PenLineJoin.Round,
            StrokeDashCap = PenLineCap.Round,
        };

        var root = new Grid();
        root.Children.Add(_circle);
        root.Children.Add(_checkPath);
        Content = root;

        IsTabStop = false;
        IsHitTestVisible = false;
        AutomationProperties.SetAccessibilityView(this, AccessibilityView.Raw);

        Loaded += (_, _) =>
        {
            Rebuild();
            if (Draws)
            {
                DrawIn();
            }
        };
        ActualThemeChanged += (_, _) => ApplyColors();
        Rebuild();
    }

    public void DrawIn()
    {
        _storyboard?.Stop();
        _storyboard = null;

        if (ArcMotion.ReduceMotion || _strokeWidth <= 0)
        {
            _checkPath.StrokeDashArray = null;
            _checkPath.StrokeDashOffset = 0;
            return;
        }

        double dashLen = (_checkLength / _strokeWidth) + 1.0;
        _checkPath.StrokeDashArray = new DoubleCollection { dashLen, dashLen };
        _checkPath.StrokeDashOffset = dashLen;

        var anim = new DoubleAnimationUsingKeyFrames { EnableDependentAnimation = true };
        anim.KeyFrames.Add(new DiscreteDoubleKeyFrame
        {
            KeyTime = KeyTime.FromTimeSpan(TimeSpan.Zero),
            Value = dashLen,
        });
        anim.KeyFrames.Add(new SplineDoubleKeyFrame
        {
            KeyTime = KeyTime.FromTimeSpan(TimeSpan.FromMilliseconds(500)),
            Value = 0.0,
            KeySpline = new KeySpline
            {
                ControlPoint1 = new Point(0.22, 1.0),
                ControlPoint2 = new Point(0.36, 1.0),
            },
        });

        var sb = new Storyboard();
        Storyboard.SetTarget(anim, _checkPath);
        Storyboard.SetTargetProperty(anim, nameof(Shape.StrokeDashOffset));
        sb.Children.Add(anim);
        sb.Completed += (_, _) =>
        {
            _checkPath.StrokeDashArray = null;
            _checkPath.StrokeDashOffset = 0;
        };
        _storyboard = sb;
        sb.Begin();
    }

    private static void OnVisualChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is DrawnCheck check)
        {
            check.Rebuild();
        }
    }

    private void ApplyColors()
    {
        ElementTheme theme = ActualTheme;
        _circle.Fill = ArcTheme.ToneFillBrush(ArcTone.Success, theme);
        _checkPath.Stroke = ArcTheme.SuccessBrush(theme);
    }

    private void Rebuild()
    {
        double size = Math.Max(16.0, Size);
        Width = size;
        Height = size;
        _circle.Width = size;
        _circle.Height = size;

        double pad = size * 0.28;
        double inner = size - pad * 2.0;
        _strokeWidth = size / 18.0;

        Point p0 = new(pad, pad + inner * 0.55);
        Point p1 = new(pad + inner * 0.36, pad + inner * 0.88);
        Point p2 = new(pad + inner, pad + inner * 0.14);

        _checkLength = double.Hypot(p1.X - p0.X, p1.Y - p0.Y) + double.Hypot(p2.X - p1.X, p2.Y - p1.Y);

        var figure = new PathFigure { StartPoint = p0, IsClosed = false, IsFilled = false };
        figure.Segments.Add(new LineSegment { Point = p1 });
        figure.Segments.Add(new LineSegment { Point = p2 });
        var geometry = new PathGeometry();
        geometry.Figures.Add(figure);

        _checkPath.Data = geometry;
        _checkPath.StrokeThickness = _strokeWidth;
        ApplyColors();
    }
}

/// <summary>
/// Three shimmering skeleton bars (100%, 86%, 58% width) while a model streams its first words.
/// Ported from LegatoMac/Panel/Parts/WaitLines.swift.
/// </summary>
public sealed class WaitLines : UserControl
{
    private static readonly double[] Ratios = [1.0, 0.86, 0.58];

    public static readonly DependencyProperty LineHeightProperty = DependencyProperty.Register(
        nameof(LineHeight),
        typeof(double),
        typeof(WaitLines),
        new PropertyMetadata(20.0, OnLineHeightChanged));

    private readonly StackPanel _stack;
    private readonly Border[] _bars = new Border[3];
    private readonly Grid[] _rows = new Grid[3];

    public double LineHeight
    {
        get => (double)GetValue(LineHeightProperty);
        set => SetValue(LineHeightProperty, value);
    }

    public WaitLines()
    {
        _stack = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = 0,
            HorizontalAlignment = HorizontalAlignment.Stretch,
        };

        for (int i = 0; i < Ratios.Length; i++)
        {
            var bar = new Border
            {
                Height = 10,
                CornerRadius = new CornerRadius(5),
                HorizontalAlignment = HorizontalAlignment.Left,
                VerticalAlignment = VerticalAlignment.Center,
            };
            var row = new Grid
            {
                Height = LineHeight,
                HorizontalAlignment = HorizontalAlignment.Stretch,
            };
            row.Children.Add(bar);
            _bars[i] = bar;
            _rows[i] = row;
            _stack.Children.Add(row);
        }

        Content = _stack;
        IsTabStop = false;
        IsHitTestVisible = false;
        AutomationProperties.SetName(this, "The model writes");

        Loaded += (_, _) =>
        {
            ApplyBrush();
            UpdateBarWidths();
            ArcMotion.AnimateShimmer(_stack, true, lowOpacity: 0.6f);
        };
        Unloaded += (_, _) => ArcMotion.AnimateShimmer(_stack, false);
        SizeChanged += (_, _) => UpdateBarWidths();
        ActualThemeChanged += (_, _) => ApplyBrush();
        ApplyBrush();
    }

    private static void OnLineHeightChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is WaitLines lines)
        {
            double h = Math.Max(12.0, lines.LineHeight);
            foreach (Grid row in lines._rows)
            {
                row.Height = h;
            }
        }
    }

    private void ApplyBrush()
    {
        ElementTheme theme = ActualTheme;
        var brush = new LinearGradientBrush
        {
            StartPoint = new Point(0, 0.5),
            EndPoint = new Point(1, 0.5),
        };
        brush.GradientStops.Add(new GradientStop { Color = ArcTheme.RaisedBorder(theme), Offset = 0.0 });
        brush.GradientStops.Add(new GradientStop { Color = ArcTheme.RaisedWell(theme), Offset = 1.0 });

        foreach (Border bar in _bars)
        {
            bar.Background = brush;
        }
    }

    private void UpdateBarWidths()
    {
        double available = ActualWidth;
        if (available <= 0)
        {
            return;
        }

        for (int i = 0; i < Ratios.Length; i++)
        {
            _bars[i].Width = Math.Max(12.0, available * Ratios[i]);
        }
    }
}

/// <summary>
/// Wrapping layout Panel for keep-word chips and example chips, ported 1:1 from Portato FlowLayout.
/// </summary>
public sealed class FlowPanel : Microsoft.UI.Xaml.Controls.Panel
{
    public static readonly DependencyProperty HorizontalSpacingProperty = DependencyProperty.Register(
        nameof(HorizontalSpacing),
        typeof(double),
        typeof(FlowPanel),
        new PropertyMetadata(8.0, OnSpacingChanged));

    public static readonly DependencyProperty VerticalSpacingProperty = DependencyProperty.Register(
        nameof(VerticalSpacing),
        typeof(double),
        typeof(FlowPanel),
        new PropertyMetadata(8.0, OnSpacingChanged));

    public double HorizontalSpacing
    {
        get => (double)GetValue(HorizontalSpacingProperty);
        set => SetValue(HorizontalSpacingProperty, value);
    }

    public double VerticalSpacing
    {
        get => (double)GetValue(VerticalSpacingProperty);
        set => SetValue(VerticalSpacingProperty, value);
    }

    protected override Size MeasureOverride(Size availableSize)
    {
        double maxWidth = double.IsInfinity(availableSize.Width) ? double.PositiveInfinity : availableSize.Width;
        double hSpace = Math.Max(0, HorizontalSpacing);
        double vSpace = Math.Max(0, VerticalSpacing);

        double x = 0;
        double y = 0;
        double lineHeight = 0;
        double widest = 0;

        foreach (UIElement child in Children)
        {
            if (child.Visibility == Visibility.Collapsed)
            {
                continue;
            }

            child.Measure(new Size(maxWidth, double.PositiveInfinity));
            Size desired = child.DesiredSize;

            if (x > 0 && x + desired.Width > maxWidth)
            {
                widest = Math.Max(widest, x - hSpace);
                x = 0;
                y += lineHeight + vSpace;
                lineHeight = 0;
            }

            x += desired.Width + hSpace;
            lineHeight = Math.Max(lineHeight, desired.Height);
            widest = Math.Max(widest, x - hSpace);
        }

        return new Size(widest, y + lineHeight);
    }

    protected override Size ArrangeOverride(Size finalSize)
    {
        double maxWidth = finalSize.Width;
        double hSpace = Math.Max(0, HorizontalSpacing);
        double vSpace = Math.Max(0, VerticalSpacing);

        var frames = new List<(UIElement Element, double X, double Y, Size Size)>();
        double x = 0;
        double y = 0;
        double lineHeight = 0;
        int lineStart = 0;

        void CenterCurrentLine()
        {
            for (int i = lineStart; i < frames.Count; i++)
            {
                var item = frames[i];
                double centeredY = item.Y + (lineHeight - item.Size.Height) / 2.0;
                frames[i] = (item.Element, item.X, centeredY, item.Size);
            }
        }

        foreach (UIElement child in Children)
        {
            if (child.Visibility == Visibility.Collapsed)
            {
                continue;
            }

            Size size = child.DesiredSize;
            double clampedW = Math.Min(size.Width, maxWidth);
            Size itemSize = new(clampedW, size.Height);

            if (x > 0 && x + itemSize.Width > maxWidth)
            {
                CenterCurrentLine();
                lineStart = frames.Count;
                x = 0;
                y += lineHeight + vSpace;
                lineHeight = 0;
            }

            frames.Add((child, x, y, itemSize));
            x += itemSize.Width + hSpace;
            lineHeight = Math.Max(lineHeight, itemSize.Height);
        }

        CenterCurrentLine();

        foreach (var (element, fx, fy, fsize) in frames)
        {
            element.Arrange(new Rect(fx, fy, fsize.Width, fsize.Height));
        }

        return new Size(finalSize.Width, y + lineHeight);
    }

    private static void OnSpacingChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is FlowPanel panel)
        {
            panel.InvalidateMeasure();
        }
    }
}

/// <summary>
/// Hairline 1px bordered card with CardRadius (20px), optional quiet Title above, Note below,
/// and automatic 1px BorderSubtle hairline dividers between rows.
/// Ported from Shared/Rows.swift RowGroup.
/// </summary>
public sealed class RowGroup : UserControl
{
    public static readonly DependencyProperty TitleProperty = DependencyProperty.Register(
        nameof(Title),
        typeof(string),
        typeof(RowGroup),
        new PropertyMetadata(null, OnHeaderFooterChanged));

    public static readonly DependencyProperty NoteProperty = DependencyProperty.Register(
        nameof(Note),
        typeof(string),
        typeof(RowGroup),
        new PropertyMetadata(null, OnHeaderFooterChanged));

    private readonly StackPanel _outer;
    private readonly TextBlock _titleBlock;
    private readonly Border _card;
    private readonly StackPanel _rowsPanel;
    private readonly TextBlock _noteBlock;
    private readonly List<Border> _dividers = new();

    public string? Title
    {
        get => (string?)GetValue(TitleProperty);
        set => SetValue(TitleProperty, value);
    }

    public string? Note
    {
        get => (string?)GetValue(NoteProperty);
        set => SetValue(NoteProperty, value);
    }

    /// <summary>
    /// Direct access to the inner vertical row stack. Prefer AddRow() to automatically insert hairline dividers.
    /// </summary>
    public UIElementCollection RowChildren => _rowsPanel.Children;

    public RowGroup()
    {
        _titleBlock = new TextBlock
        {
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            Margin = new Thickness(4, 0, 4, 0),
            Visibility = Visibility.Collapsed,
        };
        AutomationProperties.SetHeadingLevel(_titleBlock, AutomationHeadingLevel.Level3);

        _rowsPanel = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = 0,
        };

        _card = new Border
        {
            CornerRadius = new CornerRadius(ArcTheme.CardRadius),
            BorderThickness = new Thickness(1),
            Child = _rowsPanel,
        };

        _noteBlock = new TextBlock
        {
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            TextWrapping = TextWrapping.Wrap,
            Margin = new Thickness(4, 0, 4, 0),
            Visibility = Visibility.Collapsed,
        };

        _outer = new StackPanel
        {
            Orientation = Orientation.Vertical,
            Spacing = 8,
        };
        _outer.Children.Add(_titleBlock);
        _outer.Children.Add(_card);
        _outer.Children.Add(_noteBlock);

        Content = _outer;
        HorizontalAlignment = HorizontalAlignment.Stretch;
        ActualThemeChanged += (_, _) => ApplyTheme();
        ApplyTheme();
    }

    /// <summary>
    /// Adds a row element to the card, automatically inserting a 1px hairline divider before non-first rows.
    /// </summary>
    public void AddRow(UIElement row, bool insertDivider = true)
    {
        if (insertDivider && _rowsPanel.Children.Count > 0)
        {
            Border divider = CreateRowLine(ActualTheme);
            _dividers.Add(divider);
            _rowsPanel.Children.Add(divider);
        }

        _rowsPanel.Children.Add(row);
    }

    public void ClearRows()
    {
        _dividers.Clear();
        _rowsPanel.Children.Clear();
    }

    public static Border CreateRowLine(ElementTheme theme = ElementTheme.Default) => new()
    {
        Height = 1,
        HorizontalAlignment = HorizontalAlignment.Stretch,
        Background = ArcTheme.BorderSubtleBrush(theme),
        IsHitTestVisible = false,
    };

    private static void OnHeaderFooterChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is RowGroup group)
        {
            group.UpdateHeaderFooter();
        }
    }

    private void UpdateHeaderFooter()
    {
        bool hasTitle = !string.IsNullOrEmpty(Title);
        _titleBlock.Text = Title ?? string.Empty;
        _titleBlock.Visibility = hasTitle ? Visibility.Visible : Visibility.Collapsed;

        bool hasNote = !string.IsNullOrEmpty(Note);
        _noteBlock.Text = Note ?? string.Empty;
        _noteBlock.Visibility = hasNote ? Visibility.Visible : Visibility.Collapsed;
    }

    private void ApplyTheme()
    {
        ElementTheme theme = ActualTheme;
        _titleBlock.Foreground = ArcTheme.SecondaryBrush(theme);
        _noteBlock.Foreground = ArcTheme.SecondaryBrush(theme);
        _card.Background = ArcTheme.SurfaceBrush(theme);
        _card.BorderBrush = ArcTheme.BorderBrush(theme);

        SolidColorBrush dividerBrush = ArcTheme.BorderSubtleBrush(theme);
        foreach (Border divider in _dividers)
        {
            divider.Background = dividerBrush;
        }
    }
}

/// <summary>
/// Icon button that copies Text to the Windows clipboard and morphs into a green checkmark for 1.6s.
/// Ported from Portato/Design/Parts.swift CopyButton.
/// </summary>
public sealed class CopyButton : UserControl
{
    public static readonly DependencyProperty TextProperty = DependencyProperty.Register(
        nameof(Text),
        typeof(string),
        typeof(CopyButton),
        new PropertyMetadata(string.Empty));

    public static readonly DependencyProperty LabelProperty = DependencyProperty.Register(
        nameof(Label),
        typeof(string),
        typeof(CopyButton),
        new PropertyMetadata("Copy", OnLabelChanged));

    private readonly Button _button;
    private readonly LegatoIcon _icon;
    private CancellationTokenSource? _resetCts;
    private bool _isCopied;

    public string Text
    {
        get => (string)GetValue(TextProperty);
        set => SetValue(TextProperty, value);
    }

    public string Label
    {
        get => (string)GetValue(LabelProperty);
        set => SetValue(LabelProperty, value);
    }

    public event EventHandler? Copied;

    public CopyButton()
    {
        _icon = new LegatoIcon("square.on.square", 14);
        _button = new Button
        {
            Width = ArcTheme.Reach,
            Height = ArcTheme.Reach,
            MinWidth = ArcTheme.Reach,
            MinHeight = ArcTheme.Reach,
            Padding = new Thickness(0),
            Content = _icon,
            CornerRadius = new CornerRadius(6),
            UseSystemFocusVisuals = false,
        };
        ArcFocusRing.SetRadius(_button, 6);

        if (Application.Current?.Resources.TryGetValue("ArcPlainButtonStyle", out object? styleObj) == true &&
            styleObj is Style plainStyle)
        {
            _button.Style = plainStyle;
            _button.Padding = new Thickness(0);
            _button.MinWidth = ArcTheme.Reach;
            _button.MinHeight = ArcTheme.Reach;
            _button.Width = ArcTheme.Reach;
            _button.Height = ArcTheme.Reach;
            ArcFocusRing.SetRadius(_button, 6);
        }

        _button.Click += OnClick;
        Content = _button;

        Unloaded += (_, _) => CancelTimer();
        ActualThemeChanged += (_, _) => UpdateVisual();
        UpdateVisual();
    }

    private static void OnLabelChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is CopyButton btn)
        {
            btn.UpdateAccessibility();
        }
    }

    private async void OnClick(object sender, RoutedEventArgs e)
    {
        try
        {
            var package = new DataPackage();
            package.SetText(Text ?? string.Empty);
            Clipboard.SetContent(package);
            Clipboard.Flush();
        }
        catch
        {
            // Ignore clipboard contention errors cleanly.
        }

        _isCopied = true;
        UpdateVisual();
        _icon.DrawIn();
        Copied?.Invoke(this, EventArgs.Empty);

        CancelTimer();
        var cts = new CancellationTokenSource();
        _resetCts = cts;

        try
        {
            await Task.Delay(TimeSpan.FromMilliseconds(1600), cts.Token);
            if (!cts.IsCancellationRequested)
            {
                _isCopied = false;
                UpdateVisual();
            }
        }
        catch (TaskCanceledException)
        {
        }
    }

    private void CancelTimer()
    {
        if (_resetCts is not null)
        {
            _resetCts.Cancel();
            _resetCts.Dispose();
            _resetCts = null;
        }
    }

    private void UpdateVisual()
    {
        ElementTheme theme = ActualTheme;
        _icon.Symbol = _isCopied ? "checkmark" : "square.on.square";
        _icon.Foreground = _isCopied
            ? ArcTheme.SuccessBrush(theme)
            : ArcTheme.SecondaryBrush(theme);
        UpdateAccessibility();
    }

    private void UpdateAccessibility()
    {
        string name = _isCopied ? "Copied" : (string.IsNullOrEmpty(Label) ? "Copy" : Label);
        AutomationProperties.SetName(_button, name);
        ToolTipService.SetToolTip(_button, name);
    }
}

/// <summary>
/// Inline error/warning sentence with exclamationmark.triangle icon.
/// Ported from Portato/Design/Parts.swift ProblemLine.
/// </summary>
public sealed class ProblemLine : UserControl
{
    public static readonly DependencyProperty TextProperty = DependencyProperty.Register(
        nameof(Text),
        typeof(string),
        typeof(ProblemLine),
        new PropertyMetadata(string.Empty, OnVisualChanged));

    public static readonly DependencyProperty ToneProperty = DependencyProperty.Register(
        nameof(Tone),
        typeof(ArcTone),
        typeof(ProblemLine),
        new PropertyMetadata(ArcTone.Danger, OnVisualChanged));

    private readonly LegatoIcon _icon;
    private readonly TextBlock _text;

    public string Text
    {
        get => (string)GetValue(TextProperty);
        set => SetValue(TextProperty, value);
    }

    public ArcTone Tone
    {
        get => (ArcTone)GetValue(ToneProperty);
        set => SetValue(ToneProperty, value);
    }

    public ProblemLine()
    {
        _icon = new LegatoIcon("exclamationmark.triangle", 14)
        {
            VerticalAlignment = VerticalAlignment.Top,
            Margin = new Thickness(0, 1, 0, 0),
        };

        _text = new TextBlock
        {
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            TextWrapping = TextWrapping.Wrap,
            VerticalAlignment = VerticalAlignment.Top,
        };

        var grid = new Grid { ColumnSpacing = 8 };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        Grid.SetColumn(_icon, 0);
        Grid.SetColumn(_text, 1);
        grid.Children.Add(_icon);
        grid.Children.Add(_text);

        Content = grid;
        IsTabStop = false;
        ActualThemeChanged += (_, _) => UpdateVisual();
        UpdateVisual();
    }

    private static void OnVisualChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is ProblemLine line)
        {
            line.UpdateVisual();
        }
    }

    private void UpdateVisual()
    {
        ElementTheme theme = ActualTheme;
        _icon.Foreground = ArcTheme.ToneColorBrush(Tone, theme);
        _text.Text = Text;
        _text.Foreground = Tone == ArcTone.Danger
            ? ArcTheme.DangerBrush(theme)
            : ArcTheme.ForegroundBrush(theme);
    }
}

/// <summary>
/// Rounded square icon tile (36px standard / 63px large) on its semantic tone fill.
/// Ported from Portato/Design/Parts.swift IconTile.
/// </summary>
public sealed class IconTile : UserControl
{
    public static readonly DependencyProperty SymbolProperty = DependencyProperty.Register(
        nameof(Symbol),
        typeof(string),
        typeof(IconTile),
        new PropertyMetadata(string.Empty, OnVisualChanged));

    public static readonly DependencyProperty ToneProperty = DependencyProperty.Register(
        nameof(Tone),
        typeof(ArcTone),
        typeof(IconTile),
        new PropertyMetadata(ArcTone.Neutral, OnVisualChanged));

    public static readonly DependencyProperty IsLargeProperty = DependencyProperty.Register(
        nameof(IsLarge),
        typeof(bool),
        typeof(IconTile),
        new PropertyMetadata(false, OnVisualChanged));

    private readonly Border _border;
    private readonly LegatoIcon _icon;

    public string Symbol
    {
        get => (string)GetValue(SymbolProperty);
        set => SetValue(SymbolProperty, value);
    }

    public ArcTone Tone
    {
        get => (ArcTone)GetValue(ToneProperty);
        set => SetValue(ToneProperty, value);
    }

    public bool IsLarge
    {
        get => (bool)GetValue(IsLargeProperty);
        set => SetValue(IsLargeProperty, value);
    }

    public IconTile()
    {
        _icon = new LegatoIcon();
        _border = new Border
        {
            Child = _icon,
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
        };

        Content = _border;
        IsTabStop = false;
        IsHitTestVisible = false;
        AutomationProperties.SetAccessibilityView(this, AccessibilityView.Raw);
        ActualThemeChanged += (_, _) => UpdateVisual();
        UpdateVisual();
    }

    public IconTile(string symbol, ArcTone tone = ArcTone.Neutral, bool isLarge = false)
        : this()
    {
        Symbol = symbol;
        Tone = tone;
        IsLarge = isLarge;
    }

    private static void OnVisualChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is IconTile tile)
        {
            tile.UpdateVisual();
        }
    }

    private void UpdateVisual()
    {
        ElementTheme theme = ActualTheme;
        double side = IsLarge ? 63.0 : 36.0; // 36 * 1.75
        double radius = IsLarge ? 18.0 : 10.0;
        double iconSize = IsLarge ? 30.0 : 18.0;

        Width = side;
        Height = side;
        _border.Width = side;
        _border.Height = side;
        _border.CornerRadius = new CornerRadius(radius);
        _border.Background = ArcTheme.ToneFillBrush(Tone, theme);

        _icon.Symbol = Symbol;
        _icon.Size = iconSize;
        _icon.Foreground = ArcTheme.ToneColorBrush(Tone, theme);
    }
}

/// <summary>
/// Two large IconTiles linked by a quiet link icon (used for pairing and permission flows).
/// Ported from Portato/Design/Parts.swift LinkedTiles.
/// </summary>
public sealed class LinkedTiles : UserControl
{
    public static readonly DependencyProperty FromSymbolProperty = DependencyProperty.Register(
        nameof(FromSymbol),
        typeof(string),
        typeof(LinkedTiles),
        new PropertyMetadata(string.Empty, OnVisualChanged));

    public static readonly DependencyProperty ToSymbolProperty = DependencyProperty.Register(
        nameof(ToSymbol),
        typeof(string),
        typeof(LinkedTiles),
        new PropertyMetadata(string.Empty, OnVisualChanged));

    private readonly IconTile _fromTile;
    private readonly LegatoIcon _linkIcon;
    private readonly IconTile _toTile;

    public string FromSymbol
    {
        get => (string)GetValue(FromSymbolProperty);
        set => SetValue(FromSymbolProperty, value);
    }

    public string ToSymbol
    {
        get => (string)GetValue(ToSymbolProperty);
        set => SetValue(ToSymbolProperty, value);
    }

    public LinkedTiles()
    {
        _fromTile = new IconTile { IsLarge = true };
        _linkIcon = new LegatoIcon("link", 16) { VerticalAlignment = VerticalAlignment.Center };
        _toTile = new IconTile { IsLarge = true };

        var stack = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 12,
            VerticalAlignment = VerticalAlignment.Center,
            HorizontalAlignment = HorizontalAlignment.Center,
        };
        stack.Children.Add(_fromTile);
        stack.Children.Add(_linkIcon);
        stack.Children.Add(_toTile);

        Content = stack;
        IsTabStop = false;
        ActualThemeChanged += (_, _) => UpdateVisual();
        UpdateVisual();
    }

    private static void OnVisualChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is LinkedTiles tiles)
        {
            tiles.UpdateVisual();
        }
    }

    private void UpdateVisual()
    {
        _fromTile.Symbol = FromSymbol;
        _toTile.Symbol = ToSymbol;
        _linkIcon.Foreground = ArcTheme.TertiaryBrush(ActualTheme);
    }
}

/// <summary>
/// Compact keyboard keycap chip matching LegatoMac/Settings/ShortcutsPage.swift KeyCap.
/// </summary>
public sealed class KeyCapChip : UserControl
{
    public static readonly DependencyProperty TextProperty = DependencyProperty.Register(
        nameof(Text),
        typeof(string),
        typeof(KeyCapChip),
        new PropertyMetadata(string.Empty, OnVisualChanged));

    private readonly Border _border;
    private readonly TextBlock _textBlock;

    public string Text
    {
        get => (string)GetValue(TextProperty);
        set => SetValue(TextProperty, value);
    }

    public KeyCapChip()
    {
        _textBlock = new TextBlock
        {
            FontFamily = ArcFonts.UiMedium,
            FontWeight = FontWeights.Medium,
            FontSize = ArcFonts.Size(ArcTextStyle.Footnote),
            HorizontalAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center,
        };

        _border = new Border
        {
            MinWidth = 22,
            MinHeight = 22,
            Padding = new Thickness(5, 2, 5, 2),
            CornerRadius = new CornerRadius(5),
            BorderThickness = new Thickness(1),
            Child = _textBlock,
        };

        Content = _border;
        IsTabStop = false;
        FlowDirection = FlowDirection.LeftToRight;
        ActualThemeChanged += (_, _) => UpdateVisual();
        UpdateVisual();
    }

    public KeyCapChip(string text)
        : this()
    {
        Text = text;
    }

    private static void OnVisualChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is KeyCapChip chip)
        {
            chip.UpdateVisual();
        }
    }

    private void UpdateVisual()
    {
        ElementTheme theme = ActualTheme;
        _textBlock.Text = Text;
        _textBlock.Foreground = ArcTheme.ForegroundBrush(theme);
        _border.Background = ArcTheme.MutedBrush(theme);
        _border.BorderBrush = ArcTheme.BorderBrush(theme);
    }
}
