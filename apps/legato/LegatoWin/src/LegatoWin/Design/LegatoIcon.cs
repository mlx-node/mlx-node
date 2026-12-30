#nullable enable

using System;
using System.Collections.Generic;
using System.Numerics;
using Microsoft.UI.Composition;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Automation.Peers;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Hosting;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Animation;
using Microsoft.UI.Xaml.Shapes;
using Windows.Foundation;
using Path = Microsoft.UI.Xaml.Shapes.Path;

namespace LegatoWin.Design;

/// <summary>
/// Renders any symbol from IconTable on a 24x24 grid with crisp round stroke caps/joins,
/// customizable Size, Foreground, StrokeWidth, RTL mirroring, and DrawIn() trace animation.
/// </summary>
public sealed class LegatoIcon : UserControl
{
    public static readonly DependencyProperty SymbolProperty = DependencyProperty.Register(
        nameof(Symbol),
        typeof(string),
        typeof(LegatoIcon),
        new PropertyMetadata(string.Empty, OnVisualPropertyChanged));

    public static readonly DependencyProperty SizeProperty = DependencyProperty.Register(
        nameof(Size),
        typeof(double),
        typeof(LegatoIcon),
        new PropertyMetadata(16.0, OnVisualPropertyChanged));

    public static readonly DependencyProperty StrokeWidthProperty = DependencyProperty.Register(
        nameof(StrokeWidth),
        typeof(double),
        typeof(LegatoIcon),
        new PropertyMetadata(IconTable.DefaultStrokeWidth, OnVisualPropertyChanged));

    public static readonly DependencyProperty AutoDrawProperty = DependencyProperty.Register(
        nameof(AutoDraw),
        typeof(bool),
        typeof(LegatoIcon),
        new PropertyMetadata(false));

    private readonly Grid _root;
    private readonly List<(Path Path, double Length, double Thickness)> _linePaths = new();
    private readonly List<Path> _solidPaths = new();
    private Storyboard? _drawStoryboard;

    public string Symbol
    {
        get => (string)GetValue(SymbolProperty);
        set => SetValue(SymbolProperty, value);
    }

    public double Size
    {
        get => (double)GetValue(SizeProperty);
        set => SetValue(SizeProperty, value);
    }

    public double StrokeWidth
    {
        get => (double)GetValue(StrokeWidthProperty);
        set => SetValue(StrokeWidthProperty, value);
    }

    public bool AutoDraw
    {
        get => (bool)GetValue(AutoDrawProperty);
        set => SetValue(AutoDrawProperty, value);
    }

    public LegatoIcon()
    {
        _root = new Grid
        {
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Stretch,
            IsHitTestVisible = false,
        };

        Content = _root;
        Width = Size;
        Height = Size;
        HorizontalAlignment = HorizontalAlignment.Center;
        VerticalAlignment = VerticalAlignment.Center;
        IsTabStop = false;
        IsHitTestVisible = false;
        AutomationProperties.SetAccessibilityView(this, AccessibilityView.Raw);

        RegisterPropertyChangedCallback(ForegroundProperty, OnForegroundChanged);
        RegisterPropertyChangedCallback(FlowDirectionProperty, (_, _) => UpdateMirror());
        Loaded += OnLoaded;
    }

    public LegatoIcon(string symbol, double size = 16.0)
        : this()
    {
        Size = size;
        Symbol = symbol;
    }

    /// <summary>
    /// Plays the 240ms stroke-trace & solid pop-in animation matching LegatoIcon.swift.
    /// Respects ArcMotion.ReduceMotion.
    /// </summary>
    public void DrawIn()
    {
        StopDrawAnimation();

        if (ArcMotion.ReduceMotion || (_linePaths.Count == 0 && _solidPaths.Count == 0))
        {
            ResetDrawnState();
            return;
        }

        var storyboard = new Storyboard();
        foreach (var (path, length, thickness) in _linePaths)
        {
            double safeThickness = Math.Max(0.25, thickness);
            double dashLength = Math.Max(1.0, (length / safeThickness) + 1.0);
            path.StrokeDashArray = new DoubleCollection { dashLength, dashLength };
            path.StrokeDashOffset = dashLength;

            var anim = new DoubleAnimationUsingKeyFrames { EnableDependentAnimation = true };
            anim.KeyFrames.Add(new DiscreteDoubleKeyFrame
            {
                KeyTime = KeyTime.FromTimeSpan(TimeSpan.Zero),
                Value = dashLength,
            });
            anim.KeyFrames.Add(new SplineDoubleKeyFrame
            {
                KeyTime = KeyTime.FromTimeSpan(ArcMotion.Draw),
                Value = 0.0,
                KeySpline = new KeySpline
                {
                    ControlPoint1 = new Point(0.65, 0.0),
                    ControlPoint2 = new Point(0.35, 1.0),
                },
            });

            Storyboard.SetTarget(anim, path);
            Storyboard.SetTargetProperty(anim, nameof(Shape.StrokeDashOffset));
            storyboard.Children.Add(anim);
        }

        storyboard.Completed += (_, _) =>
        {
            foreach (var (path, _, _) in _linePaths)
            {
                path.StrokeDashArray = null;
                path.StrokeDashOffset = 0.0;
            }
        };

        _drawStoryboard = storyboard;
        storyboard.Begin();

        // Solids scale from 0.6 -> 1.0 around their center and fade in over the first half (120ms).
        float halfSize = (float)(Size / 2.0);
        foreach (Path solid in _solidPaths)
        {
            Visual visual = ElementCompositionPreview.GetElementVisual(solid);
            Compositor compositor = visual.Compositor;
            visual.CenterPoint = new Vector3(halfSize, halfSize, 0f);

            var scaleAnim = compositor.CreateVector3KeyFrameAnimation();
            scaleAnim.InsertKeyFrame(0f, new Vector3(0.6f, 0.6f, 1f));
            scaleAnim.InsertKeyFrame(1f, Vector3.One, ArcMotion.EaseInOut(compositor));
            scaleAnim.Duration = ArcMotion.Draw;
            visual.StartAnimation("Scale", scaleAnim);

            var fadeAnim = compositor.CreateScalarKeyFrameAnimation();
            fadeAnim.InsertKeyFrame(0f, 0f);
            fadeAnim.InsertKeyFrame(1f, 1f, ArcMotion.EaseStandard(compositor));
            fadeAnim.Duration = ArcMotion.Instant;
            visual.StartAnimation("Opacity", fadeAnim);
        }
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        if (AutoDraw)
        {
            DrawIn();
        }
    }

    private static void OnVisualPropertyChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is LegatoIcon icon)
        {
            icon.Rebuild();
        }
    }

    private void OnForegroundChanged(DependencyObject sender, DependencyProperty dp)
    {
        Brush? brush = Foreground;
        foreach (var (path, _, _) in _linePaths)
        {
            path.Stroke = brush;
        }

        foreach (Path solid in _solidPaths)
        {
            solid.Fill = brush;
            solid.Stroke = brush;
        }
    }

    private void Rebuild()
    {
        StopDrawAnimation();
        _root.Children.Clear();
        _linePaths.Clear();
        _solidPaths.Clear();

        double size = Math.Max(4.0, Size);
        Width = size;
        Height = size;

        IconArt? art = IconTable.Find(Symbol);
        if (art is null)
        {
            return;
        }

        double unit = size / IconTable.Grid;
        double lineThickness = Math.Clamp(StrokeWidth, 0.5, 4.0) * unit;
        double solidEdgeThickness = IconTable.SolidEdgeStrokeWidth * unit;
        Brush? brush = Foreground;

        foreach (string solidDef in art.Solids)
        {
            var path = new Path
            {
                Data = IconTable.BuildGeometry(solidDef, unit),
                Fill = brush,
                Stroke = brush,
                StrokeThickness = solidEdgeThickness,
                StrokeStartLineCap = PenLineCap.Round,
                StrokeEndLineCap = PenLineCap.Round,
                StrokeLineJoin = PenLineJoin.Round,
                IsHitTestVisible = false,
            };
            _solidPaths.Add(path);
            _root.Children.Add(path);
        }

        foreach (string lineDef in art.Lines)
        {
            PathGeometry geometry = IconTable.BuildGeometry(lineDef, unit, out double estimatedLength);
            var path = new Path
            {
                Data = geometry,
                Stroke = brush,
                StrokeThickness = lineThickness,
                StrokeStartLineCap = PenLineCap.Round,
                StrokeEndLineCap = PenLineCap.Round,
                StrokeLineJoin = PenLineJoin.Round,
                StrokeDashCap = PenLineCap.Round,
                IsHitTestVisible = false,
            };
            _linePaths.Add((path, estimatedLength, lineThickness));
            _root.Children.Add(path);
        }

        UpdateMirror();
    }

    private void UpdateMirror()
    {
        bool mirror = FlowDirection == FlowDirection.RightToLeft && IconTable.IsMirrored(Symbol);
        if (mirror)
        {
            _root.RenderTransformOrigin = new Point(0.5, 0.5);
            _root.RenderTransform = new ScaleTransform { ScaleX = -1.0, ScaleY = 1.0 };
        }
        else
        {
            _root.RenderTransform = null;
        }
    }

    private void StopDrawAnimation()
    {
        if (_drawStoryboard is not null)
        {
            _drawStoryboard.Stop();
            _drawStoryboard = null;
        }
    }

    private void ResetDrawnState()
    {
        foreach (var (path, _, _) in _linePaths)
        {
            path.StrokeDashArray = null;
            path.StrokeDashOffset = 0.0;
        }

        foreach (Path solid in _solidPaths)
        {
            Visual visual = ElementCompositionPreview.GetElementVisual(solid);
            visual.StopAnimation("Scale");
            visual.StopAnimation("Opacity");
            visual.Scale = Vector3.One;
            visual.Opacity = 1f;
        }
    }
}

/// <summary>
/// The Legato app mark: two musical notes with the slur underneath, ported 1:1 from Shared/LegatoMark.swift.
/// </summary>
public sealed class LegatoMark : UserControl
{
    private const string SlurPath = "M2.6 12.6Q12 25.4 21.4 12.6Q12 20.2 2.6 12.6Z";
    private const string LeftNotePath = "o 7 7.1 2.5";
    private const string RightNotePath = "o 17 7.1 2.5";

    public static readonly DependencyProperty SizeProperty = DependencyProperty.Register(
        nameof(Size),
        typeof(double),
        typeof(LegatoMark),
        new PropertyMetadata(24.0, OnSizeChanged));

    private readonly Grid _root;
    private readonly List<Path> _paths = new();

    public double Size
    {
        get => (double)GetValue(SizeProperty);
        set => SetValue(SizeProperty, value);
    }

    public LegatoMark()
    {
        _root = new Grid
        {
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Stretch,
            IsHitTestVisible = false,
        };

        Content = _root;
        IsTabStop = false;
        IsHitTestVisible = false;
        AutomationProperties.SetAccessibilityView(this, AccessibilityView.Raw);
        RegisterPropertyChangedCallback(ForegroundProperty, OnForegroundChanged);
        Rebuild();
    }

    public LegatoMark(double size)
        : this()
    {
        Size = size;
    }

    private static void OnSizeChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is LegatoMark mark)
        {
            mark.Rebuild();
        }
    }

    private void OnForegroundChanged(DependencyObject sender, DependencyProperty dp)
    {
        Brush? brush = Foreground;
        foreach (Path path in _paths)
        {
            path.Fill = brush;
            if (path.StrokeThickness > 0)
            {
                path.Stroke = brush;
            }
        }
    }

    private void Rebuild()
    {
        _root.Children.Clear();
        _paths.Clear();

        double size = Math.Max(8.0, Size);
        Width = size;
        Height = size;

        double unit = size / 24.0;
        Brush? brush = Foreground;

        var leftNote = new Path
        {
            Data = IconTable.BuildGeometry(LeftNotePath, unit),
            Fill = brush,
            IsHitTestVisible = false,
        };
        var rightNote = new Path
        {
            Data = IconTable.BuildGeometry(RightNotePath, unit),
            Fill = brush,
            IsHitTestVisible = false,
        };
        var slur = new Path
        {
            Data = IconTable.BuildGeometry(SlurPath, unit),
            Fill = brush,
            Stroke = brush,
            StrokeThickness = size / 22.0,
            StrokeStartLineCap = PenLineCap.Round,
            StrokeEndLineCap = PenLineCap.Round,
            StrokeLineJoin = PenLineJoin.Round,
            IsHitTestVisible = false,
        };

        _paths.Add(leftNote);
        _paths.Add(rightNote);
        _paths.Add(slur);

        _root.Children.Add(leftNote);
        _root.Children.Add(rightNote);
        _root.Children.Add(slur);
    }
}
