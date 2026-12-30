#nullable enable

using System;
using System.Collections.Generic;
using System.Numerics;
using Microsoft.UI.Composition;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Controls.Primitives;
using Microsoft.UI.Xaml.Hosting;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Windows.Foundation;

namespace LegatoWin.Design;

/// <summary>
/// LegatoMac's signature GlideArea ported to WinUI 3:
/// A container that renders a single shared rounded highlight pill behind its child buttons/items
/// and smoothly glides it with a Composition spring to track whichever child is hovered or pressed.
/// </summary>
public sealed class GlideArea : Grid
{
    public static readonly DependencyProperty RadiusProperty = DependencyProperty.Register(
        nameof(Radius),
        typeof(double),
        typeof(GlideArea),
        new PropertyMetadata(ArcTheme.ControlRadius, OnRadiusChanged));

    public static readonly DependencyProperty TracksPointerProperty = DependencyProperty.Register(
        nameof(TracksPointer),
        typeof(bool),
        typeof(GlideArea),
        new PropertyMetadata(true));

    public static readonly DependencyProperty TrackProperty = DependencyProperty.RegisterAttached(
        "Track",
        typeof(bool),
        typeof(GlideArea),
        new PropertyMetadata(false));

    public static readonly DependencyProperty SqueezeProperty = DependencyProperty.RegisterAttached(
        "Squeeze",
        typeof(double),
        typeof(GlideArea),
        new PropertyMetadata(0.94));

    public static bool GetTrack(DependencyObject obj) => (bool)obj.GetValue(TrackProperty);
    public static void SetTrack(DependencyObject obj, bool value) => obj.SetValue(TrackProperty, value);

    public static double GetSqueeze(DependencyObject obj) => (double)obj.GetValue(SqueezeProperty);
    public static void SetSqueeze(DependencyObject obj, double value) => obj.SetValue(SqueezeProperty, value);

    public double Radius
    {
        get => (double)GetValue(RadiusProperty);
        set => SetValue(RadiusProperty, value);
    }

    /// <summary>
    /// When true (default), pointer hover and press automatically move the pill.
    /// Set false for keyboard-driven menus that call MoveTo() and Leave() directly.
    /// </summary>
    public bool TracksPointer
    {
        get => (bool)GetValue(TracksPointerProperty);
        set => SetValue(TracksPointerProperty, value);
    }

    private readonly Canvas _pillCanvas;
    private readonly Border _pill;
    private readonly HashSet<FrameworkElement> _tracked = new();

    private FrameworkElement? _activeItem;
    private FrameworkElement? _heldItem;
    private FrameworkElement? _pressedItem;
    private bool _isPillVisible;
    private bool _isPointerAway = true;

    public GlideArea()
    {
        _pill = new Border
        {
            CornerRadius = new CornerRadius(ArcTheme.ControlRadius),
            IsHitTestVisible = false,
            HorizontalAlignment = HorizontalAlignment.Left,
            VerticalAlignment = VerticalAlignment.Top,
        };

        _pillCanvas = new Canvas
        {
            IsHitTestVisible = false,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Stretch,
        };
        _pillCanvas.Children.Add(_pill);
        Canvas.SetZIndex(_pillCanvas, -100);
        Children.Add(_pillCanvas);

        ElementCompositionPreview.SetIsTranslationEnabled(_pill, true);
        ElementCompositionPreview.GetElementVisual(_pill).Opacity = 0f;

        Loaded += OnLoaded;
        Unloaded += OnUnloaded;
        ActualThemeChanged += (_, _) => UpdatePillBrush();
        PointerExited += OnAreaPointerExited;
        SizeChanged += OnAreaSizeChanged;
    }

    /// <summary>
    /// Discovers child buttons / explicitly tracked items inside this GlideArea.
    /// Call after dynamically adding or removing children.
    /// </summary>
    public void RefreshItems()
    {
        EnsurePillCanvasAtBottom();
        var discovered = new HashSet<FrameworkElement>();
        CollectTrackable(this, discovered);

        // Detach removed elements
        var toRemove = new List<FrameworkElement>();
        foreach (FrameworkElement existing in _tracked)
        {
            if (!discovered.Contains(existing))
            {
                toRemove.Add(existing);
            }
        }

        foreach (FrameworkElement item in toRemove)
        {
            UnregisterItem(item);
        }

        // Attach new elements
        foreach (FrameworkElement item in discovered)
        {
            RegisterItem(item);
        }
    }

    /// <summary>
    /// Explicitly registers an element to be tracked by the gliding highlight pill.
    /// </summary>
    public void RegisterItem(FrameworkElement item)
    {
        if (!_tracked.Add(item))
        {
            return;
        }

        item.PointerEntered += OnItemPointerEntered;
        item.PointerPressed += OnItemPointerPressed;
        item.PointerReleased += OnItemPointerReleased;
        item.PointerCanceled += OnItemPointerReleased;
        item.PointerCaptureLost += OnItemPointerReleased;
        item.Unloaded += OnItemUnloaded;
    }

    /// <summary>
    /// Unregisters a tracked element and hides the pill if it was active.
    /// </summary>
    public void UnregisterItem(FrameworkElement item)
    {
        if (!_tracked.Remove(item))
        {
            return;
        }

        item.PointerEntered -= OnItemPointerEntered;
        item.PointerPressed -= OnItemPointerPressed;
        item.PointerReleased -= OnItemPointerReleased;
        item.PointerCanceled -= OnItemPointerReleased;
        item.PointerCaptureLost -= OnItemPointerReleased;
        item.Unloaded -= OnItemUnloaded;

        if (_activeItem == item)
        {
            _activeItem = null;
            _pressedItem = null;
            HidePill();
        }

        if (_heldItem == item)
        {
            _heldItem = null;
        }
    }

    /// <summary>
    /// Moves the highlight pill to the specified child element.
    /// If the pill is currently hidden, it snaps into place immediately and fades in;
    /// if already visible, it springs smoothly to the new item.
    /// </summary>
    public void MoveTo(FrameworkElement item, bool animate = true)
    {
        if (item.ActualWidth <= 0 || item.ActualHeight <= 0)
        {
            return;
        }

        if (!TryGetBoundsRelativeToArea(item, out Rect bounds))
        {
            return;
        }

        bool wasVisible = _isPillVisible;
        bool sameItem = ReferenceEquals(_activeItem, item);
        _activeItem = item;
        _isPointerAway = false;

        _pill.Width = bounds.Width;
        _pill.Height = bounds.Height;
        UpdatePillBrush();

        if (!wasVisible || !animate || ArcMotion.ReduceMotion)
        {
            Visual visual = ElementCompositionPreview.GetElementVisual(_pill);
            visual.StopAnimation("Translation");
            visual.Properties.InsertVector3("Translation", new Vector3((float)bounds.X, (float)bounds.Y, 0f));
        }
        else if (!sameItem)
        {
            ArcMotion.AnimateTranslation(_pill, (float)bounds.X, (float)bounds.Y, ArcMotion.Press, useSpring: true);
        }

        if (!wasVisible)
        {
            _isPillVisible = true;
            ArcMotion.AnimateFade(_pill, 1f, ArcMotion.Instant);
        }
    }

    /// <summary>
    /// Holds the highlight on a trigger item (e.g. while its flyout menu is open)
    /// so leaving the GlideArea glides the pill back to the held item instead of hiding.
    /// </summary>
    public void Hold(FrameworkElement? item)
    {
        _heldItem = item;
        if (_isPointerAway)
        {
            Leave();
        }
    }

    /// <summary>
    /// Updates the pressed highlight shade (Pressed vs Hover).
    /// </summary>
    public void SetPressed(bool isPressed)
    {
        if (!isPressed && _pressedItem is not null)
        {
            ArcMotion.AnimateScale(_pressedItem, 1f, ArcMotion.Press, useSpring: true);
            _pressedItem = null;
        }

        UpdatePillBrush(isPressed);
    }

    /// <summary>
    /// Leaves the area: returns to the held item if one is held, otherwise fades out in place.
    /// </summary>
    public void Leave()
    {
        _isPointerAway = true;
        if (_pressedItem is not null)
        {
            ArcMotion.AnimateScale(_pressedItem, 1f, ArcMotion.Press, useSpring: true);
            _pressedItem = null;
        }

        if (_heldItem is not null)
        {
            MoveTo(_heldItem, animate: true);
            UpdatePillBrush(false);
        }
        else
        {
            HidePill();
        }
    }

    private void HidePill()
    {
        if (!_isPillVisible)
        {
            return;
        }

        _isPillVisible = false;
        ArcMotion.AnimateFade(_pill, 0f, ArcMotion.Instant);
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        UpdatePillBrush();
        RefreshItems();
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        foreach (FrameworkElement item in new List<FrameworkElement>(_tracked))
        {
            UnregisterItem(item);
        }

        _activeItem = null;
        _heldItem = null;
        _pressedItem = null;
        _isPillVisible = false;
    }

    private void OnAreaPointerExited(object sender, PointerRoutedEventArgs e)
    {
        if (TracksPointer)
        {
            Leave();
        }
    }

    private void OnAreaSizeChanged(object sender, SizeChangedEventArgs e)
    {
        if (_isPillVisible && _activeItem is not null && TryGetBoundsRelativeToArea(_activeItem, out Rect bounds))
        {
            _pill.Width = bounds.Width;
            _pill.Height = bounds.Height;
            Visual visual = ElementCompositionPreview.GetElementVisual(_pill);
            visual.StopAnimation("Translation");
            visual.Properties.InsertVector3("Translation", new Vector3((float)bounds.X, (float)bounds.Y, 0f));
        }
    }

    private void OnItemPointerEntered(object sender, PointerRoutedEventArgs e)
    {
        if (!TracksPointer || sender is not FrameworkElement item)
        {
            return;
        }

        if (item is Control control && !control.IsEnabled)
        {
            return;
        }

        MoveTo(item, animate: true);
    }

    private void OnItemPointerPressed(object sender, PointerRoutedEventArgs e)
    {
        if (!TracksPointer || sender is not FrameworkElement item)
        {
            return;
        }

        if (item is Control control && !control.IsEnabled)
        {
            return;
        }

        _pressedItem = item;
        MoveTo(item, animate: true);
        UpdatePillBrush(isPressed: true);

        double squeeze = GetSqueeze(item);
        if (squeeze is > 0.5 and < 1.0)
        {
            ArcMotion.AnimateScale(item, (float)squeeze, ArcMotion.Press, useSpring: true);
        }
    }

    private void OnItemPointerReleased(object sender, PointerRoutedEventArgs e)
    {
        if (sender is FrameworkElement item && ReferenceEquals(_pressedItem, item))
        {
            ArcMotion.AnimateScale(item, 1f, ArcMotion.Press, useSpring: true);
            _pressedItem = null;
            UpdatePillBrush(isPressed: false);
        }
    }

    private void OnItemUnloaded(object sender, RoutedEventArgs e)
    {
        if (sender is FrameworkElement item)
        {
            UnregisterItem(item);
        }
    }

    private void UpdatePillBrush(bool? isPressed = null)
    {
        bool pressed = isPressed ?? (_pressedItem is not null);
        _pill.Background = pressed
            ? ArcTheme.PressedBrush(ActualTheme)
            : ArcTheme.HoverBrush(ActualTheme);
    }

    private bool TryGetBoundsRelativeToArea(FrameworkElement item, out Rect bounds)
    {
        try
        {
            GeneralTransform transform = item.TransformToVisual(this);
            Point origin = transform.TransformPoint(new Point(0, 0));
            bounds = new Rect(origin.X, origin.Y, item.ActualWidth, item.ActualHeight);
            return true;
        }
        catch
        {
            bounds = default;
            return false;
        }
    }

    private void EnsurePillCanvasAtBottom()
    {
        int index = Children.IndexOf(_pillCanvas);
        if (index < 0)
        {
            Children.Insert(0, _pillCanvas);
        }
        else if (index > 0)
        {
            Children.RemoveAt(index);
            Children.Insert(0, _pillCanvas);
        }
    }

    private void CollectTrackable(DependencyObject parent, HashSet<FrameworkElement> results)
    {
        int count = VisualTreeHelper.GetChildrenCount(parent);
        for (int i = 0; i < count; i++)
        {
            DependencyObject child = VisualTreeHelper.GetChild(parent, i);
            if (ReferenceEquals(child, _pillCanvas))
            {
                continue;
            }

            if (child is GlideArea)
            {
                continue;
            }

            if (child is FrameworkElement fe && (fe is ButtonBase || GetTrack(fe)))
            {
                results.Add(fe);
                continue;
            }

            CollectTrackable(child, results);
        }
    }

    private static void OnRadiusChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is GlideArea area)
        {
            area._pill.CornerRadius = new CornerRadius(Math.Max(0, (double)e.NewValue));
        }
    }
}
