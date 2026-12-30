#nullable enable

using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using Microsoft.UI.Composition;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Hosting;
using Microsoft.UI.Xaml.Input;
using Windows.System;

namespace LegatoWin.Design;

/// <summary>
/// Tracks whether the user is navigating with the keyboard (Tab / Arrow keys) versus pointer input.
/// Mirrors FocusRing.swift's KeyboardFocus so pointer focus never draws a focus ring.
/// </summary>
public sealed class KeyboardFocusTracker
{
    public static KeyboardFocusTracker Shared { get; } = new();

    private static readonly HashSet<VirtualKey> NavigationKeys =
    [
        VirtualKey.Tab,
        VirtualKey.Left,
        VirtualKey.Right,
        VirtualKey.Up,
        VirtualKey.Down,
    ];

    private readonly ConditionalWeakTable<UIElement, object> _attachedRoots = new();

    public bool IsKeyboardFocusActive { get; private set; }

    public event EventHandler<bool>? KeyboardFocusChanged;

    private KeyboardFocusTracker()
    {
    }

    /// <summary>
    /// Attaches global keyboard/pointer observers to a window's root UIElement.
    /// Safe to call multiple times for the same root.
    /// </summary>
    public void Attach(UIElement root)
    {
        if (_attachedRoots.TryGetValue(root, out _))
        {
            return;
        }

        _attachedRoots.Add(root, new object());
        root.AddHandler(UIElement.PreviewKeyDownEvent, new KeyEventHandler(OnPreviewKeyDown), true);
        root.AddHandler(UIElement.PointerPressedEvent, new PointerEventHandler(OnPointerPressed), true);
    }

    public void NotifyKeyboardNavigation() => SetActive(true);

    public void NotifyPointerInteraction() => SetActive(false);

    private void OnPreviewKeyDown(object sender, KeyRoutedEventArgs e)
    {
        if (NavigationKeys.Contains(e.Key))
        {
            SetActive(true);
        }
    }

    private void OnPointerPressed(object sender, PointerRoutedEventArgs e)
    {
        SetActive(false);
    }

    private void SetActive(bool value)
    {
        if (IsKeyboardFocusActive == value)
        {
            return;
        }

        IsKeyboardFocusActive = value;
        KeyboardFocusChanged?.Invoke(this, value);
    }
}

/// <summary>
/// Attached property that disables WinUI's default system focus visuals and draws Arc's crisp 2px focus ring
/// 3px outside the control ONLY on keyboard focus (Tab / Arrow navigation).
/// </summary>
public sealed class ArcFocusRing : DependencyObject
{
    private const float RingThickness = 2f;
    private const float RingOutset = 3f;

    private ArcFocusRing()
    {
    }

    private static readonly ConditionalWeakTable<FrameworkElement, FocusRingController> Controllers = new();

    public static readonly DependencyProperty RadiusProperty = DependencyProperty.RegisterAttached(
        "Radius",
        typeof(double),
        typeof(ArcFocusRing),
        new PropertyMetadata(-1.0, OnRadiusChanged));

    public static double GetRadius(DependencyObject obj) => (double)obj.GetValue(RadiusProperty);

    public static void SetRadius(DependencyObject obj, double value) => obj.SetValue(RadiusProperty, value);

    /// <summary>
    /// Enables a focus ring with ArcTheme.ControlRadius (10px) when set to true.
    /// </summary>
    public static readonly DependencyProperty EnabledProperty = DependencyProperty.RegisterAttached(
        "Enabled",
        typeof(bool),
        typeof(ArcFocusRing),
        new PropertyMetadata(false, OnEnabledChanged));

    public static bool GetEnabled(DependencyObject obj) => (bool)obj.GetValue(EnabledProperty);

    public static void SetEnabled(DependencyObject obj, bool value) => obj.SetValue(EnabledProperty, value);

    private static void OnEnabledChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (e.NewValue is true && GetRadius(d) < 0)
        {
            SetRadius(d, ArcTheme.ControlRadius);
        }
        else if (e.NewValue is false)
        {
            SetRadius(d, -1.0);
        }
    }

    private static void OnRadiusChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is not FrameworkElement element)
        {
            return;
        }

        double radius = (double)e.NewValue;
        if (radius < 0)
        {
            if (Controllers.TryGetValue(element, out var existing))
            {
                existing.Detach();
                Controllers.Remove(element);
            }

            return;
        }

        if (Controllers.TryGetValue(element, out var controller))
        {
            controller.UpdateRadius(radius);
        }
        else
        {
            var created = new FocusRingController(element, radius);
            Controllers.Add(element, created);
        }
    }

    /// <summary>
    /// Draws or hides a 2px Arc focus ring 3px outside an arbitrary visual target element
    /// (used by composite controls like DeskSwitch where the ring hugs the 32x18 track).
    /// </summary>
    internal static ShapeVisual? UpdateTargetVisual(
        FrameworkElement target,
        ShapeVisual? existingVisual,
        bool isVisible,
        double radius,
        ElementTheme theme)
    {
        if (!isVisible)
        {
            if (existingVisual is not null)
            {
                existingVisual.IsVisible = false;
            }

            return existingVisual;
        }

        float w = (float)target.ActualWidth;
        float h = (float)target.ActualHeight;
        if (w <= 0 || h <= 0)
        {
            return existingVisual;
        }

        Visual hostVisual = ElementCompositionPreview.GetElementVisual(target);
        Compositor compositor = hostVisual.Compositor;

        ShapeVisual shapeVisual = existingVisual ?? compositor.CreateShapeVisual();
        if (existingVisual is null)
        {
            ElementCompositionPreview.SetElementChildVisual(target, shapeVisual);
        }

        float outerW = w + RingOutset * 2f;
        float outerH = h + RingOutset * 2f;
        float strokeInset = RingThickness / 2f;
        float corner = (float)(radius + RingOutset);

        shapeVisual.Offset = new Vector3(-RingOutset, -RingOutset, 0f);
        shapeVisual.Size = new Vector2(outerW, outerH);
        shapeVisual.IsVisible = true;

        CompositionSpriteShape spriteShape;
        CompositionRoundedRectangleGeometry geometry;

        if (shapeVisual.Shapes.Count == 1 && shapeVisual.Shapes[0] is CompositionSpriteShape existingShape &&
            existingShape.Geometry is CompositionRoundedRectangleGeometry existingGeometry)
        {
            spriteShape = existingShape;
            geometry = existingGeometry;
        }
        else
        {
            shapeVisual.Shapes.Clear();
            geometry = compositor.CreateRoundedRectangleGeometry();
            spriteShape = compositor.CreateSpriteShape(geometry);
            shapeVisual.Shapes.Add(spriteShape);
        }

        geometry.Offset = new Vector2(strokeInset, strokeInset);
        geometry.Size = new Vector2(Math.Max(0, outerW - RingThickness), Math.Max(0, outerH - RingThickness));
        geometry.CornerRadius = new Vector2(corner, corner);
        spriteShape.StrokeThickness = RingThickness;
        spriteShape.StrokeBrush = compositor.CreateColorBrush(ArcTheme.Focus(theme));

        return shapeVisual;
    }

    private sealed class FocusRingController
    {
        private readonly FrameworkElement _element;
        private double _radius;
        private ShapeVisual? _ringVisual;
        private bool _isFocused;
        private bool _isKeyboardFocused;

        public FocusRingController(FrameworkElement element, double radius)
        {
            _element = element;
            _radius = radius;

            _element.UseSystemFocusVisuals = false;
            _element.GotFocus += OnGotFocus;
            _element.LostFocus += OnLostFocus;
            _element.SizeChanged += OnSizeChanged;
            _element.ActualThemeChanged += OnThemeChanged;
            _element.Loaded += OnLoaded;
            _element.Unloaded += OnUnloaded;
            KeyboardFocusTracker.Shared.KeyboardFocusChanged += OnKeyboardFocusChanged;
        }

        public void UpdateRadius(double radius)
        {
            _radius = radius;
            Refresh();
        }

        public void Detach()
        {
            _element.GotFocus -= OnGotFocus;
            _element.LostFocus -= OnLostFocus;
            _element.SizeChanged -= OnSizeChanged;
            _element.ActualThemeChanged -= OnThemeChanged;
            _element.Loaded -= OnLoaded;
            _element.Unloaded -= OnUnloaded;
            KeyboardFocusTracker.Shared.KeyboardFocusChanged -= OnKeyboardFocusChanged;

            if (_ringVisual is not null)
            {
                _ringVisual.IsVisible = false;
                ElementCompositionPreview.SetElementChildVisual(_element, null);
                _ringVisual = null;
            }
        }

        private void OnLoaded(object sender, RoutedEventArgs e)
        {
            if (_element.XamlRoot?.Content is UIElement root)
            {
                KeyboardFocusTracker.Shared.Attach(root);
            }

            Refresh();
        }

        private void OnUnloaded(object sender, RoutedEventArgs e)
        {
            _isFocused = false;
            _isKeyboardFocused = false;
            if (_ringVisual is not null)
            {
                _ringVisual.IsVisible = false;
            }
        }

        private void OnGotFocus(object sender, RoutedEventArgs e)
        {
            _isFocused = true;
            FocusState state = _element is Control c ? c.FocusState : _element.FocusState;

            if (state == FocusState.Keyboard)
            {
                KeyboardFocusTracker.Shared.NotifyKeyboardNavigation();
                _isKeyboardFocused = true;
            }
            else if (state == FocusState.Pointer)
            {
                KeyboardFocusTracker.Shared.NotifyPointerInteraction();
                _isKeyboardFocused = false;
            }
            else
            {
                _isKeyboardFocused = KeyboardFocusTracker.Shared.IsKeyboardFocusActive;
            }

            Refresh();
        }

        private void OnLostFocus(object sender, RoutedEventArgs e)
        {
            _isFocused = false;
            _isKeyboardFocused = false;
            Refresh();
        }

        private void OnKeyboardFocusChanged(object? sender, bool isKeyboard)
        {
            if (!_isFocused)
            {
                return;
            }

            _isKeyboardFocused = isKeyboard;
            Refresh();
        }

        private void OnSizeChanged(object sender, SizeChangedEventArgs e)
        {
            if (_isFocused && _isKeyboardFocused)
            {
                Refresh();
            }
        }

        private void OnThemeChanged(FrameworkElement sender, object args)
        {
            if (_isFocused && _isKeyboardFocused)
            {
                Refresh();
            }
        }

        private void Refresh()
        {
            bool show = _isFocused && _isKeyboardFocused;
            _ringVisual = UpdateTargetVisual(_element, _ringVisual, show, _radius, _element.ActualTheme);
        }
    }
}
