#nullable enable

using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using LegatoCore.Model;
using LegatoCore.Shared;
using LegatoWin.Design;
using LegatoWin.Windows;
using Microsoft.UI.Composition;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Automation.Peers;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Hosting;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Windows.System;
using Windows.UI;

namespace LegatoWin.Menu;

/// <summary>
/// Visual style of a <see cref="DeskMenu"/> trigger button.
/// Ported 1:1 from LegatoMac/Menu/DeskMenu.swift.
/// </summary>
public enum MenuLook
{
    /// <summary>A quiet surface shown only under the pointer or while open.</summary>
    Quiet,
    /// <summary>A part inside a parent <see cref="GlideArea"/>, which renders and holds the highlight pill.</summary>
    Part,
    /// <summary>A setting field with a 1px hairline border; menu aligns to its trailing edge and caps height at 376px.</summary>
    Field,
    /// <summary>A primary Arc action button; menu aligns to its trailing edge.</summary>
    Main,
}

public static class MenuLookExtensions
{
    /// <summary>True when the menu aligns to the trailing edge of the trigger.</summary>
    public static bool IsAtEnd(this MenuLook look) => look is MenuLook.Field or MenuLook.Main;

    /// <summary>Maximum height for the menu (376px for Field so settings menus scroll instead of covering the page).</summary>
    public static double MostHeight(this MenuLook look) => look == MenuLook.Field ? 376.0 : double.PositiveInfinity;
}

/// <summary>
/// Rotating chevron.down indicator for menu triggers: smoothly rotates 180 degrees while open.
/// Ported 1:1 from LegatoMac/Menu/DeskMenu.swift MenuChevron.
/// </summary>
public sealed class MenuChevron : UserControl
{
    public static readonly DependencyProperty IsOpenProperty = DependencyProperty.Register(
        nameof(IsOpen),
        typeof(bool),
        typeof(MenuChevron),
        new PropertyMetadata(false, OnIsOpenChanged));

    private readonly LegatoIcon _icon;

    public bool IsOpen
    {
        get => (bool)GetValue(IsOpenProperty);
        set => SetValue(IsOpenProperty, value);
    }

    public MenuChevron()
    {
        _icon = new LegatoIcon("chevron.down", 13);
        Content = _icon;
        Width = 13;
        Height = 13;
        VerticalAlignment = VerticalAlignment.Center;
        HorizontalAlignment = HorizontalAlignment.Center;
        IsTabStop = false;
        IsHitTestVisible = false;
        AutomationProperties.SetAccessibilityView(this, AccessibilityView.Raw);

        Loaded += (_, _) => ApplyRotation(animate: false);
        ActualThemeChanged += (_, _) => ApplyTheme();
        ApplyTheme();
    }

    private static void OnIsOpenChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is MenuChevron chevron)
        {
            chevron.ApplyRotation(animate: chevron.IsLoaded);
        }
    }

    private void ApplyTheme()
    {
        _icon.Foreground = ArcTheme.TertiaryBrush(ActualTheme);
    }

    private void ApplyRotation(bool animate)
    {
        Visual visual = ElementCompositionPreview.GetElementVisual(_icon);
        visual.CenterPoint = new Vector3(6.5f, 6.5f, 0f);
        float angle = IsOpen ? 180f : 0f;

        if (!animate || ArcMotion.ReduceMotion)
        {
            visual.StopAnimation("RotationAngleInDegrees");
            visual.RotationAngleInDegrees = angle;
            return;
        }

        var spring = ArcMotion.CreateScalarSpring(visual.Compositor, angle, ArcMotion.Press);
        visual.StartAnimation("RotationAngleInDegrees", spring);
    }
}

/// <summary>
/// A Legato floating menu trigger styled by <see cref="MenuLook"/>. Opens <see cref="MenuCenter.Shared"/>
/// on pointer press (supporting press-drag-release) or keyboard Enter/Space (and Up/Down for <see cref="MenuLook.Field"/>).
/// Ported 1:1 from LegatoMac/Menu/DeskMenu.swift.
/// </summary>
public sealed class DeskMenu : UserControl
{
    public static readonly DependencyProperty TitleProperty = DependencyProperty.Register(
        nameof(Title),
        typeof(string),
        typeof(DeskMenu),
        new PropertyMetadata(string.Empty, OnAccessibilityChanged));

    public static readonly DependencyProperty ValueProperty = DependencyProperty.Register(
        nameof(Value),
        typeof(string),
        typeof(DeskMenu),
        new PropertyMetadata(string.Empty, OnAccessibilityChanged));

    public static readonly DependencyProperty SearchPromptProperty = DependencyProperty.Register(
        nameof(SearchPrompt),
        typeof(string),
        typeof(DeskMenu),
        new PropertyMetadata(null));

    public static readonly DependencyProperty LookingProperty = DependencyProperty.Register(
        nameof(Looking),
        typeof(string),
        typeof(DeskMenu),
        new PropertyMetadata(null, OnLookingChanged));

    public static readonly DependencyProperty LookProperty = DependencyProperty.Register(
        nameof(Look),
        typeof(MenuLook),
        typeof(DeskMenu),
        new PropertyMetadata(MenuLook.Quiet, OnLookChanged));

    public static readonly DependencyProperty TriggerContentProperty = DependencyProperty.Register(
        nameof(TriggerContent),
        typeof(object),
        typeof(DeskMenu),
        new PropertyMetadata(null, OnTriggerContentChanged));

    private readonly Button _button;
    private readonly Border _chromeBorder;
    private readonly ContentPresenter _presenter;
    private readonly MenuAnchor _anchor = new();

    private Func<IReadOnlyList<MenuGroup>>? _groupsProvider;
    private Func<bool, UIElement>? _labelBuilder;
    private GlideArea? _parentGlideArea;
    private bool _isHovered;
    private bool _isPressed;
    private bool _isOpen;

    // Press-drag-release state
    private PointF? _pressStartDip;
    private bool _isDraggingMenu;
    private uint _dragPointerId;
    private bool _suppressNextClick;

    public string Title
    {
        get => (string)GetValue(TitleProperty);
        set => SetValue(TitleProperty, value);
    }

    public string Value
    {
        get => (string)GetValue(ValueProperty);
        set => SetValue(ValueProperty, value);
    }

    public string? SearchPrompt
    {
        get => (string?)GetValue(SearchPromptProperty);
        set => SetValue(SearchPromptProperty, value);
    }

    public string? Looking
    {
        get => (string?)GetValue(LookingProperty);
        set => SetValue(LookingProperty, value);
    }

    public MenuLook Look
    {
        get => (MenuLook)GetValue(LookProperty);
        set => SetValue(LookProperty, value);
    }

    public object? TriggerContent
    {
        get => GetValue(TriggerContentProperty);
        set => SetValue(TriggerContentProperty, value);
    }

    /// <summary>Supplies the menu groups when the menu opens or finishes async loading.</summary>
    public Func<IReadOnlyList<MenuGroup>>? GroupsProvider
    {
        get => _groupsProvider;
        set => _groupsProvider = value;
    }

    /// <summary>Optional dynamic label builder receiving <c>isOpen</c> (mirrors SwiftUI DeskMenu label closure).</summary>
    public Func<bool, UIElement>? LabelBuilder
    {
        get => _labelBuilder;
        set
        {
            _labelBuilder = value;
            RebuildTriggerLabel();
        }
    }

    /// <summary>The underlying anchor tracked by <see cref="MenuCenter"/>.</summary>
    public MenuAnchor Anchor => _anchor;

    /// <summary>True while this trigger's menu is currently open.</summary>
    public bool IsOpen => _isOpen;

    /// <summary>Raised when <see cref="IsOpen"/> changes.</summary>
    public event EventHandler<bool>? IsOpenChanged;

    public DeskMenu()
    {
        _presenter = new ContentPresenter
        {
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Center,
        };

        _chromeBorder = new Border
        {
            CornerRadius = new CornerRadius(ArcTheme.ControlRadius),
            BorderThickness = new Thickness(0),
            Child = _presenter,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Stretch,
        };

        _button = new Button
        {
            Content = _chromeBorder,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Stretch,
            HorizontalContentAlignment = HorizontalAlignment.Stretch,
            VerticalContentAlignment = VerticalAlignment.Stretch,
            Padding = new Thickness(0),
            MinWidth = 0,
            MinHeight = 0,
            UseSystemFocusVisuals = false,
        };
        ArcFocusRing.SetRadius(_button, ArcTheme.ControlRadius);

        _button.AddHandler(PointerPressedEvent, new PointerEventHandler(OnTriggerPointerPressed), true);
        _button.AddHandler(PointerMovedEvent, new PointerEventHandler(OnTriggerPointerMoved), true);
        _button.AddHandler(PointerReleasedEvent, new PointerEventHandler(OnTriggerPointerReleased), true);
        _button.AddHandler(PointerCaptureLostEvent, new PointerEventHandler(OnTriggerPointerCaptureLost), true);
        _button.PointerEntered += (_, _) => { _isHovered = true; ApplyLookChrome(); };
        _button.PointerExited += (_, _) => { _isHovered = false; _isPressed = false; ApplyLookChrome(); };
        _button.KeyDown += OnTriggerKeyDown;
        _button.Click += OnTriggerClick;

        Content = _button;
        IsTabStop = false;

        Loaded += OnLoaded;
        Unloaded += OnUnloaded;
        ActualThemeChanged += (_, _) => ApplyLookChrome();
        IsEnabledChanged += (_, _) => ApplyLookChrome();
        RegisterPropertyChangedCallback(FlowDirectionProperty, (_, _) => SyncAnchorMetadata());

        ApplyButtonStyle();
        ApplyLookChrome();
    }

    /// <summary>Programmatically opens the menu.</summary>
    public void OpenMenu(bool isByKey = false, bool deferFocusUntilRelease = false)
    {
        if (!IsEnabled) return;
        SyncAnchorMetadata();
        IReadOnlyList<MenuGroup> groups = _groupsProvider?.Invoke() ?? [];
        MenuCenter.Shared.Open(Title, groups, SearchPrompt, Looking, _anchor, isByKey, deferFocusUntilRelease);
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        _anchor.Element = _button;
        SyncAnchorMetadata();
        _parentGlideArea = FindAncestorGlideArea(this);
        if (Look == MenuLook.Part)
        {
            _parentGlideArea?.RegisterItem(_button);
        }

        MenuCenter.Shared.OwnerChanged += OnMenuCenterOwnerChanged;
        UpdateOpenState(ReferenceEquals(MenuCenter.Shared.Owner, _anchor));
        ApplyLookChrome();
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        MenuCenter.Shared.OwnerChanged -= OnMenuCenterOwnerChanged;
        if (ReferenceEquals(MenuCenter.Shared.Owner, _anchor))
        {
            MenuCenter.Shared.Close();
        }
        _parentGlideArea?.Hold(null);
        _parentGlideArea = null;
    }

    private void OnMenuCenterOwnerChanged(object? sender, MenuAnchor? newOwner)
    {
        UpdateOpenState(ReferenceEquals(newOwner, _anchor));
    }

    private void UpdateOpenState(bool isOpen)
    {
        if (_isOpen == isOpen) return;
        _isOpen = isOpen;

        if (Look == MenuLook.Part && _parentGlideArea is not null)
        {
            _parentGlideArea.Hold(isOpen ? _button : null);
        }

        RebuildTriggerLabel();
        ApplyLookChrome();
        IsOpenChanged?.Invoke(this, isOpen);
    }

    private void SyncAnchorMetadata()
    {
        _anchor.Element = _button;
        _anchor.IsRightToLeft = FlowDirection == FlowDirection.RightToLeft;
        _anchor.IsFromRight = _anchor.IsRightToLeft != Look.IsAtEnd();
        _anchor.MostHeight = Look.MostHeight();
        _anchor.Spot = null;
    }

    private void OnTriggerPointerPressed(object sender, PointerRoutedEventArgs e)
    {
        if (!IsEnabled) return;
        var pt = e.GetCurrentPoint(_button);
        if (!pt.Properties.IsLeftButtonPressed) return;

        _isPressed = true;
        _suppressNextClick = true;
        ApplyLookChrome();

        // Clicking an already-open trigger (or one just closed by the mouse hook) only closes it.
        if (ReferenceEquals(MenuCenter.Shared.Owner, _anchor))
        {
            MenuCenter.Shared.Close();
            return;
        }
        if (MenuCenter.Shared.WasJustClosedOnTrigger(_anchor))
        {
            return;
        }

        _pressStartDip = DeskPanelWindow.GetCursorPositionDip();
        _isDraggingMenu = false;
        _dragPointerId = e.Pointer.PointerId;
        _button.CapturePointer(e.Pointer);

        OpenMenu(isByKey: false, deferFocusUntilRelease: true);
    }

    private void OnTriggerPointerMoved(object sender, PointerRoutedEventArgs e)
    {
        if (_pressStartDip is not { } start || e.Pointer.PointerId != _dragPointerId) return;
        if (!ReferenceEquals(MenuCenter.Shared.Owner, _anchor)) return;

        PointF current = DeskPanelWindow.GetCursorPositionDip();
        if (!_isDraggingMenu && double.Hypot(current.X - start.X, current.Y - start.Y) > 4.0)
        {
            _isDraggingMenu = true;
        }
        if (_isDraggingMenu)
        {
            MenuCenter.Shared.Drag(current);
        }
    }

    private void OnTriggerPointerReleased(object sender, PointerRoutedEventArgs e)
    {
        _isPressed = false;
        ApplyLookChrome();

        if (_pressStartDip is null || e.Pointer.PointerId != _dragPointerId) return;
        bool wasDragging = _isDraggingMenu;
        _pressStartDip = null;
        _isDraggingMenu = false;
        _button.ReleasePointerCapture(e.Pointer);

        if (ReferenceEquals(MenuCenter.Shared.Owner, _anchor))
        {
            if (wasDragging)
                MenuCenter.Shared.Drop(DeskPanelWindow.GetCursorPositionDip());
            else
                MenuCenter.Shared.FinishTriggerClick();
        }
    }

    private void OnTriggerPointerCaptureLost(object sender, PointerRoutedEventArgs e)
    {
        _isPressed = false;
        _pressStartDip = null;
        _isDraggingMenu = false;
        ApplyLookChrome();
    }

    private void OnTriggerKeyDown(object sender, KeyRoutedEventArgs e)
    {
        if (!IsEnabled) return;

        if (e.Key is VirtualKey.Enter or VirtualKey.Space)
        {
            _suppressNextClick = true;
            OpenMenu(isByKey: true);
            e.Handled = true;
        }
        else if (Look == MenuLook.Field && e.Key is VirtualKey.Up or VirtualKey.Down)
        {
            OpenMenu(isByKey: true);
            e.Handled = true;
        }
    }

    private void OnTriggerClick(object sender, RoutedEventArgs e)
    {
        if (_suppressNextClick)
        {
            _suppressNextClick = false;
            return;
        }
        // UI Automation / programmatic Invoke fallback
        OpenMenu(isByKey: true);
    }

    private void RebuildTriggerLabel()
    {
        if (_labelBuilder is not null)
        {
            _presenter.Content = _labelBuilder(_isOpen);
        }
        else
        {
            _presenter.Content = TriggerContent;
        }
    }

    private void ApplyButtonStyle()
    {
        string styleKey = Look == MenuLook.Main ? "ArcPrimaryButtonStyle" : "ArcQuietButtonStyle";
        if (Application.Current?.Resources.TryGetValue(styleKey, out object? obj) == true && obj is Style style)
        {
            _button.Style = style;
        }

        if (Look == MenuLook.Main)
        {
            _button.Padding = new Thickness(14, 5, 14, 5);
            _button.MinHeight = 32;
            _chromeBorder.BorderThickness = new Thickness(0);
            _chromeBorder.Background = null;
        }
        else
        {
            _button.Padding = new Thickness(0);
            _button.MinHeight = 0;
        }

        if (Look == MenuLook.Part)
        {
            GlideArea.SetTrack(_button, true);
            GlideArea.SetSqueeze(_button, 1.0);
        }

        ArcFocusRing.SetRadius(_button, ArcTheme.ControlRadius);
    }

    private void ApplyLookChrome()
    {
        ElementTheme theme = ActualTheme;

        switch (Look)
        {
            case MenuLook.Quiet:
                _chromeBorder.BorderThickness = new Thickness(0);
                _chromeBorder.BorderBrush = null;
                _chromeBorder.Opacity = IsEnabled ? 1.0 : 0.45;
                if (_isPressed && IsEnabled)
                    _chromeBorder.Background = ArcTheme.PressedBrush(theme);
                else if (_isOpen || (_isHovered && IsEnabled))
                    _chromeBorder.Background = ArcTheme.HoverBrush(theme);
                else
                    _chromeBorder.Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0));
                break;

            case MenuLook.Part:
                _chromeBorder.BorderThickness = new Thickness(0);
                _chromeBorder.BorderBrush = null;
                _chromeBorder.Background = new SolidColorBrush(Color.FromArgb(0, 0, 0, 0));
                _chromeBorder.Opacity = IsEnabled ? 1.0 : 0.45;
                break;

            case MenuLook.Field:
                bool isLit = _isOpen || _isPressed || (_isHovered && IsEnabled);
                _chromeBorder.BorderThickness = new Thickness(1);
                _chromeBorder.Background = isLit ? ArcTheme.MutedBrush(theme) : ArcTheme.SurfaceBrush(theme);
                _chromeBorder.BorderBrush = isLit ? ArcTheme.BorderStrongBrush(theme) : ArcTheme.BorderBrush(theme);
                _chromeBorder.Opacity = IsEnabled ? 1.0 : 0.5;
                break;

            case MenuLook.Main:
                _chromeBorder.BorderThickness = new Thickness(0);
                _chromeBorder.BorderBrush = null;
                _chromeBorder.Background = null;
                _chromeBorder.Opacity = 1.0;
                break;
        }
    }

    private void UpdateAccessibility()
    {
        AutomationProperties.SetName(_button, string.IsNullOrEmpty(Title) ? Value : Title);
        AutomationProperties.SetHelpText(_button, string.IsNullOrEmpty(Value) ? "Opens a menu" : $"{Value}. Opens a menu");
    }

    private static GlideArea? FindAncestorGlideArea(DependencyObject element)
    {
        DependencyObject? current = VisualTreeHelper.GetParent(element);
        while (current is not null)
        {
            if (current is GlideArea area) return area;
            current = VisualTreeHelper.GetParent(current);
        }
        return null;
    }

    private static void OnAccessibilityChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is DeskMenu menu) menu.UpdateAccessibility();
    }

    private static void OnLookingChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is DeskMenu menu && e.NewValue is null && menu._groupsProvider is not null)
        {
            MenuCenter.Shared.Add(menu._groupsProvider(), menu._anchor);
        }
    }

    private static void OnLookChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is DeskMenu menu)
        {
            menu.SyncAnchorMetadata();
            menu.ApplyButtonStyle();
            menu.ApplyLookChrome();
        }
    }

    private static void OnTriggerContentChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is DeskMenu menu) menu.RebuildTriggerLabel();
    }
}

/// <summary>
/// Setting picker field: minWidth 168, minHeight 32, optional leading icon + value text + rotating chevron.
/// Ported 1:1 from LegatoMac/Menu/DeskMenu.swift SelectField.
/// </summary>
public sealed class SelectField : UserControl
{
    public static readonly DependencyProperty TitleProperty = DependencyProperty.Register(
        nameof(Title),
        typeof(string),
        typeof(SelectField),
        new PropertyMetadata(string.Empty, OnVisualChanged));

    public static readonly DependencyProperty ValueProperty = DependencyProperty.Register(
        nameof(Value),
        typeof(string),
        typeof(SelectField),
        new PropertyMetadata(string.Empty, OnVisualChanged));

    public static readonly DependencyProperty IconProperty = DependencyProperty.Register(
        nameof(Icon),
        typeof(string),
        typeof(SelectField),
        new PropertyMetadata(null, OnVisualChanged));

    public static readonly DependencyProperty ToneProperty = DependencyProperty.Register(
        nameof(Tone),
        typeof(ArcTone),
        typeof(SelectField),
        new PropertyMetadata(ArcTone.Neutral, OnVisualChanged));

    public static readonly DependencyProperty SearchPromptProperty = DependencyProperty.Register(
        nameof(SearchPrompt),
        typeof(string),
        typeof(SelectField),
        new PropertyMetadata(null, OnVisualChanged));

    public static readonly DependencyProperty LookingProperty = DependencyProperty.Register(
        nameof(Looking),
        typeof(string),
        typeof(SelectField),
        new PropertyMetadata(null, OnVisualChanged));

    private readonly DeskMenu _menu;
    private readonly Grid _contentGrid;
    private readonly LegatoIcon _icon;
    private readonly TextBlock _valueText;
    private readonly MenuChevron _chevron;

    public string Title
    {
        get => (string)GetValue(TitleProperty);
        set => SetValue(TitleProperty, value);
    }

    public string Value
    {
        get => (string)GetValue(ValueProperty);
        set => SetValue(ValueProperty, value);
    }

    public string? Icon
    {
        get => (string?)GetValue(IconProperty);
        set => SetValue(IconProperty, value);
    }

    public ArcTone Tone
    {
        get => (ArcTone)GetValue(ToneProperty);
        set => SetValue(ToneProperty, value);
    }

    public string? SearchPrompt
    {
        get => (string?)GetValue(SearchPromptProperty);
        set => SetValue(SearchPromptProperty, value);
    }

    public string? Looking
    {
        get => (string?)GetValue(LookingProperty);
        set => SetValue(LookingProperty, value);
    }

    public Func<IReadOnlyList<MenuGroup>>? GroupsProvider
    {
        get => _menu.GroupsProvider;
        set => _menu.GroupsProvider = value;
    }

    public SelectField()
    {
        _icon = new LegatoIcon(string.Empty, 16)
        {
            Visibility = Visibility.Collapsed,
            VerticalAlignment = VerticalAlignment.Center,
        };

        _valueText = new TextBlock
        {
            FontFamily = ArcFonts.UiRegular,
            FontSize = ArcFonts.Size(ArcTextStyle.Subheadline),
            TextWrapping = TextWrapping.Wrap,
            VerticalAlignment = VerticalAlignment.Center,
            HorizontalAlignment = HorizontalAlignment.Left,
        };

        _chevron = new MenuChevron();

        _contentGrid = new Grid
        {
            MinWidth = 168,
            MinHeight = 32,
            Padding = new Thickness(12, 6, 10, 6),
            ColumnSpacing = 8,
        };
        _contentGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        _contentGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        _contentGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        Grid.SetColumn(_icon, 0);
        Grid.SetColumn(_valueText, 1);
        Grid.SetColumn(_chevron, 2);
        _contentGrid.Children.Add(_icon);
        _contentGrid.Children.Add(_valueText);
        _contentGrid.Children.Add(_chevron);

        _menu = new DeskMenu
        {
            Look = MenuLook.Field,
            TriggerContent = _contentGrid,
        };
        _menu.IsOpenChanged += (_, open) => _chevron.IsOpen = open;

        Content = _menu;
        IsTabStop = false;

        ActualThemeChanged += (_, _) => UpdateVisual();
        UpdateVisual();
    }

    private static void OnVisualChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is SelectField field) field.UpdateVisual();
    }

    private void UpdateVisual()
    {
        ElementTheme theme = ActualTheme;
        bool hasIcon = !string.IsNullOrEmpty(Icon);

        _menu.Title = Title;
        _menu.Value = Value;
        _menu.SearchPrompt = SearchPrompt;
        _menu.Looking = Looking;

        _icon.Symbol = Icon ?? string.Empty;
        _icon.Visibility = hasIcon ? Visibility.Visible : Visibility.Collapsed;
        _icon.Foreground = Tone.ColorBrush(theme);

        _valueText.Text = Value ?? string.Empty;
        _valueText.Foreground = ArcTheme.ForegroundBrush(theme);

        _contentGrid.Padding = new Thickness(hasIcon ? 10 : 12, 6, 10, 6);
    }
}

/// <summary>
/// Helper to attach a Legato right-click floating <see cref="MenuCenter"/> menu to any <see cref="FrameworkElement"/>.
/// Supports right-click press-drag-release as well as Shift+F10 / Apps keyboard invocation.
/// Ported 1:1 from LegatoMac/Menu/DeskMenu.swift deskContextMenu.
/// </summary>
public static class DeskContextMenu
{
    private static readonly ConditionalWeakTable<FrameworkElement, ContextMenuBinding> Bindings = new();

    /// <summary>Attaches (or replaces) a right-click context menu on <paramref name="target"/>.</summary>
    public static void Attach(FrameworkElement target, string title, Func<IReadOnlyList<MenuGroup>> groupsProvider)
    {
        Detach(target);
        var binding = new ContextMenuBinding(target, title, groupsProvider);
        Bindings.Add(target, binding);
    }

    /// <summary>Detaches any context menu attached to <paramref name="target"/>.</summary>
    public static void Detach(FrameworkElement target)
    {
        if (Bindings.TryGetValue(target, out ContextMenuBinding? existing))
        {
            existing.Detach();
            Bindings.Remove(target);
        }
    }

    private sealed class ContextMenuBinding
    {
        private readonly FrameworkElement _target;
        private readonly string _title;
        private readonly Func<IReadOnlyList<MenuGroup>> _groupsProvider;
        private readonly MenuAnchor _anchor = new();
        private readonly PointerEventHandler _pressedHandler;
        private readonly PointerEventHandler _movedHandler;
        private readonly PointerEventHandler _releasedHandler;
        private readonly PointerEventHandler _captureLostHandler;

        private PointF? _pressStartDip;
        private bool _isDragging;
        private uint _pointerId;

        public ContextMenuBinding(FrameworkElement target, string title, Func<IReadOnlyList<MenuGroup>> groupsProvider)
        {
            _target = target;
            _title = title;
            _groupsProvider = groupsProvider;
            _anchor.Element = target;

            _pressedHandler = OnPointerPressed;
            _movedHandler = OnPointerMoved;
            _releasedHandler = OnPointerReleased;
            _captureLostHandler = OnPointerCaptureLost;

            _target.AddHandler(UIElement.PointerPressedEvent, _pressedHandler, true);
            _target.AddHandler(UIElement.PointerMovedEvent, _movedHandler, true);
            _target.AddHandler(UIElement.PointerReleasedEvent, _releasedHandler, true);
            _target.AddHandler(UIElement.PointerCaptureLostEvent, _captureLostHandler, true);
            _target.ContextRequested += OnContextRequested;
            _target.Unloaded += OnUnloaded;
        }

        public void Detach()
        {
            _target.RemoveHandler(UIElement.PointerPressedEvent, _pressedHandler);
            _target.RemoveHandler(UIElement.PointerMovedEvent, _movedHandler);
            _target.RemoveHandler(UIElement.PointerReleasedEvent, _releasedHandler);
            _target.RemoveHandler(UIElement.PointerCaptureLostEvent, _captureLostHandler);
            _target.ContextRequested -= OnContextRequested;
            _target.Unloaded -= OnUnloaded;

            if (ReferenceEquals(MenuCenter.Shared.Owner, _anchor))
            {
                MenuCenter.Shared.Close();
            }
        }

        private void OnPointerPressed(object sender, PointerRoutedEventArgs e)
        {
            var pt = e.GetCurrentPoint(_target);
            if (!pt.Properties.IsRightButtonPressed) return;

            PointF spot = DeskPanelWindow.GetCursorPositionDip();
            _pressStartDip = spot;
            _isDragging = false;
            _pointerId = e.Pointer.PointerId;
            _target.CapturePointer(e.Pointer);

            OpenAt(spot, isByKey: false, deferFocusUntilRelease: true);
            e.Handled = true;
        }

        private void OnPointerMoved(object sender, PointerRoutedEventArgs e)
        {
            if (_pressStartDip is not { } start || e.Pointer.PointerId != _pointerId) return;
            if (!ReferenceEquals(MenuCenter.Shared.Owner, _anchor)) return;

            PointF current = DeskPanelWindow.GetCursorPositionDip();
            if (!_isDragging && double.Hypot(current.X - start.X, current.Y - start.Y) > 4.0)
            {
                _isDragging = true;
            }
            if (_isDragging)
            {
                MenuCenter.Shared.Drag(current);
            }
        }

        private void OnPointerReleased(object sender, PointerRoutedEventArgs e)
        {
            if (_pressStartDip is null || e.Pointer.PointerId != _pointerId) return;
            bool wasDragging = _isDragging;
            _pressStartDip = null;
            _isDragging = false;
            _target.ReleasePointerCapture(e.Pointer);

            if (ReferenceEquals(MenuCenter.Shared.Owner, _anchor))
            {
                if (wasDragging)
                    MenuCenter.Shared.Drop(DeskPanelWindow.GetCursorPositionDip());
                else
                    MenuCenter.Shared.FinishTriggerClick();
            }
        }

        private void OnPointerCaptureLost(object sender, PointerRoutedEventArgs e)
        {
            _pressStartDip = null;
            _isDragging = false;
        }

        private void OnContextRequested(UIElement sender, ContextRequestedEventArgs args)
        {
            // Prevent WinUI default context menu; if invoked via keyboard (Shift+F10/Apps), open at element center.
            if (!args.TryGetPosition(_target, out _))
            {
                _anchor.Spot = null;
                if (_anchor.GetScreenFrameDip() is { } frame)
                {
                    OpenAt(new PointF(frame.MidX, frame.MidY), isByKey: true);
                }
            }
            args.Handled = true;
        }

        private void OpenAt(PointF spot, bool isByKey, bool deferFocusUntilRelease = false)
        {
            _anchor.Element = _target;
            _anchor.IsRightToLeft = _target.FlowDirection == FlowDirection.RightToLeft;
            _anchor.IsFromRight = _anchor.IsRightToLeft;
            _anchor.MostHeight = double.PositiveInfinity;
            _anchor.Spot = spot;

            MenuCenter.Shared.Open(
                _title, _groupsProvider(), searchPrompt: null, looking: null, _anchor, isByKey, deferFocusUntilRelease);
        }

        private void OnUnloaded(object sender, RoutedEventArgs e)
        {
            if (ReferenceEquals(MenuCenter.Shared.Owner, _anchor))
            {
                MenuCenter.Shared.Close();
            }
        }
    }
}
