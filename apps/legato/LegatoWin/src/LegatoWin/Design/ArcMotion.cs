#nullable enable

using System;
using System.Numerics;
using Microsoft.UI.Composition;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Hosting;
using Windows.UI.ViewManagement;

namespace LegatoWin.Design;

/// <summary>
/// Arc motion grammar implemented on Microsoft.UI.Composition.
/// Every animation respects Windows Settings -> Accessibility -> Visual effects -> Animation effects (Reduce Motion).
/// </summary>
public static class ArcMotion
{
    // Exact timings from Motion.swift and Arc foundation.css
    public static readonly TimeSpan Instant = TimeSpan.FromMilliseconds(120);
    public static readonly TimeSpan Fast = TimeSpan.FromMilliseconds(160);
    public static readonly TimeSpan Reveal = TimeSpan.FromMilliseconds(240);
    public static readonly TimeSpan Standard = TimeSpan.FromMilliseconds(240);
    public static readonly TimeSpan Morph = TimeSpan.FromMilliseconds(420);
    public static readonly TimeSpan Press = TimeSpan.FromMilliseconds(260);
    public static readonly TimeSpan Thumb = TimeSpan.FromMilliseconds(300);
    public static readonly TimeSpan Exit = TimeSpan.FromMilliseconds(180);
    public static readonly TimeSpan Reduced = TimeSpan.FromMilliseconds(150);
    public static readonly TimeSpan Smooth = TimeSpan.FromMilliseconds(400);
    public static readonly TimeSpan Sweep = TimeSpan.FromMilliseconds(480);
    public static readonly TimeSpan Trace = TimeSpan.FromMilliseconds(480);
    public static readonly TimeSpan Draw = TimeSpan.FromMilliseconds(240);
    public static readonly TimeSpan Stagger = TimeSpan.FromMilliseconds(35);

    private static readonly UISettings UiSettings = new();

    /// <summary>
    /// True when Windows AnimationsEnabled is false (user prefers reduced motion).
    /// </summary>
    public static bool ReduceMotion
    {
        get
        {
            try
            {
                return !UiSettings.AnimationsEnabled;
            }
            catch
            {
                return false;
            }
        }
    }

    public static TimeSpan PickDuration(TimeSpan normal) => ReduceMotion ? Reduced : normal;

    // Cubic-bezier easing curves from Arc foundation.css / Motion.swift
    public static CubicBezierEasingFunction EaseStandard(Compositor compositor) =>
        compositor.CreateCubicBezierEasingFunction(new Vector2(0.22f, 1f), new Vector2(0.36f, 1f));

    public static CubicBezierEasingFunction EaseEnter(Compositor compositor) =>
        compositor.CreateCubicBezierEasingFunction(new Vector2(0.16f, 1f), new Vector2(0.30f, 1f));

    public static CubicBezierEasingFunction EaseInOut(Compositor compositor) =>
        compositor.CreateCubicBezierEasingFunction(new Vector2(0.65f, 0f), new Vector2(0.35f, 1f));

    public static CubicBezierEasingFunction EaseExit(Compositor compositor) =>
        compositor.CreateCubicBezierEasingFunction(new Vector2(0.70f, 0f), new Vector2(0.84f, 0f));

    /// <summary>
    /// Creates a critically damped Composition scalar spring tuned to the approximate settle duration.
    /// </summary>
    public static SpringScalarNaturalMotionAnimation CreateScalarSpring(
        Compositor compositor,
        float finalValue,
        TimeSpan? settleDuration = null,
        float dampingRatio = 0.96f)
    {
        var spring = compositor.CreateSpringScalarAnimation();
        spring.FinalValue = finalValue;
        spring.DampingRatio = Math.Clamp(dampingRatio, 0.1f, 1.0f);
        // A critically damped spring settles in ~5.5x Period.
        double ms = (settleDuration ?? Press).TotalMilliseconds;
        spring.Period = TimeSpan.FromMilliseconds(Math.Max(16, ms / 5.5));
        return spring;
    }

    /// <summary>
    /// Creates a critically damped Composition Vector3 spring tuned to the approximate settle duration.
    /// </summary>
    public static SpringVector3NaturalMotionAnimation CreateVector3Spring(
        Compositor compositor,
        Vector3 finalValue,
        TimeSpan? settleDuration = null,
        float dampingRatio = 0.96f)
    {
        var spring = compositor.CreateSpringVector3Animation();
        spring.FinalValue = finalValue;
        spring.DampingRatio = Math.Clamp(dampingRatio, 0.1f, 1.0f);
        double ms = (settleDuration ?? Press).TotalMilliseconds;
        spring.Period = TimeSpan.FromMilliseconds(Math.Max(16, ms / 5.5));
        return spring;
    }

    /// <summary>
    /// Fades an element in and glides it from (offsetX, offsetY) to (0, 0).
    /// Under Reduce Motion, performs a 150ms crossfade with no translation.
    /// </summary>
    public static void AnimateEntrance(
        UIElement element,
        double offsetY = 8,
        double offsetX = 0,
        TimeSpan? delay = null,
        TimeSpan? duration = null)
    {
        ElementCompositionPreview.SetIsTranslationEnabled(element, true);
        Visual visual = ElementCompositionPreview.GetElementVisual(element);
        Compositor compositor = visual.Compositor;

        bool reduce = ReduceMotion;
        TimeSpan actualDuration = reduce ? Reduced : (duration ?? Reveal);
        TimeSpan actualDelay = reduce ? TimeSpan.Zero : (delay ?? TimeSpan.Zero);

        var fade = compositor.CreateScalarKeyFrameAnimation();
        fade.InsertKeyFrame(0f, 0f);
        fade.InsertKeyFrame(1f, 1f, reduce ? compositor.CreateLinearEasingFunction() : EaseEnter(compositor));
        fade.Duration = actualDuration;
        fade.DelayTime = actualDelay;
        fade.DelayBehavior = AnimationDelayBehavior.SetInitialValueBeforeDelay;
        visual.StartAnimation("Opacity", fade);

        if (reduce || (Math.Abs(offsetX) < 0.01 && Math.Abs(offsetY) < 0.01))
        {
            visual.Properties.InsertVector3("Translation", Vector3.Zero);
            return;
        }

        var move = compositor.CreateVector3KeyFrameAnimation();
        move.InsertKeyFrame(0f, new Vector3((float)offsetX, (float)offsetY, 0f));
        move.InsertKeyFrame(1f, Vector3.Zero, EaseEnter(compositor));
        move.Duration = actualDuration;
        move.DelayTime = actualDelay;
        move.DelayBehavior = AnimationDelayBehavior.SetInitialValueBeforeDelay;
        visual.StartAnimation("Translation", move);
    }

    /// <summary>
    /// Animates a Composition Opacity transition.
    /// </summary>
    public static void AnimateFade(
        UIElement element,
        float toOpacity,
        TimeSpan? duration = null,
        TimeSpan? delay = null,
        Action? onCompleted = null)
    {
        Visual visual = ElementCompositionPreview.GetElementVisual(element);
        Compositor compositor = visual.Compositor;

        float clamped = Math.Clamp(toOpacity, 0f, 1f);
        TimeSpan actualDuration = ReduceMotion ? Reduced : (duration ?? Fast);

        CompositionScopedBatch? batch = onCompleted is not null
            ? compositor.CreateScopedBatch(CompositionBatchTypes.Animation)
            : null;

        var fade = compositor.CreateScalarKeyFrameAnimation();
        fade.InsertKeyFrame(1f, clamped, ReduceMotion ? compositor.CreateLinearEasingFunction() : EaseStandard(compositor));
        fade.Duration = actualDuration;
        if (delay is { } d && d > TimeSpan.Zero && !ReduceMotion)
        {
            fade.DelayTime = d;
        }

        visual.StartAnimation("Opacity", fade);

        if (batch is not null && onCompleted is not null)
        {
            batch.Completed += (_, _) => onCompleted();
            batch.End();
        }
    }

    /// <summary>
    /// Animates uniform XY scale around the element's center.
    /// Under Reduce Motion, skips scaling and resets to 1.0.
    /// </summary>
    public static void AnimateScale(
        UIElement element,
        float toScale,
        TimeSpan? duration = null,
        bool useSpring = true)
    {
        Visual visual = ElementCompositionPreview.GetElementVisual(element);
        Compositor compositor = visual.Compositor;

        if (element is FrameworkElement fe && fe.ActualWidth > 0 && fe.ActualHeight > 0)
        {
            visual.CenterPoint = new Vector3((float)(fe.ActualWidth / 2.0), (float)(fe.ActualHeight / 2.0), 0f);
        }

        if (ReduceMotion)
        {
            visual.StopAnimation("Scale");
            visual.Scale = Vector3.One;
            return;
        }

        Vector3 target = new(toScale, toScale, 1f);
        if (useSpring)
        {
            var spring = CreateVector3Spring(compositor, target, duration ?? Press);
            visual.StartAnimation("Scale", spring);
        }
        else
        {
            var anim = compositor.CreateVector3KeyFrameAnimation();
            anim.InsertKeyFrame(1f, target, EaseStandard(compositor));
            anim.Duration = duration ?? Fast;
            visual.StartAnimation("Scale", anim);
        }
    }

    /// <summary>
    /// Animates element Translation (X, Y) using a Composition spring or cubic-bezier curve.
    /// Under Reduce Motion, updates Translation immediately.
    /// </summary>
    public static void AnimateTranslation(
        UIElement element,
        float toX,
        float toY,
        TimeSpan? duration = null,
        bool useSpring = true)
    {
        ElementCompositionPreview.SetIsTranslationEnabled(element, true);
        Visual visual = ElementCompositionPreview.GetElementVisual(element);
        Compositor compositor = visual.Compositor;
        Vector3 target = new(toX, toY, 0f);

        if (ReduceMotion)
        {
            visual.StopAnimation("Translation");
            visual.Properties.InsertVector3("Translation", target);
            return;
        }

        if (useSpring)
        {
            var spring = CreateVector3Spring(compositor, target, duration ?? Press);
            visual.StartAnimation("Translation", spring);
        }
        else
        {
            var anim = compositor.CreateVector3KeyFrameAnimation();
            anim.InsertKeyFrame(1f, target, EaseStandard(compositor));
            anim.Duration = duration ?? Standard;
            visual.StartAnimation("Translation", anim);
        }
    }

    /// <summary>
    /// Short horizontal shake (-8, +8, -5, 0 px over 300ms) matching Motion.swift Shake.
    /// No-op under Reduce Motion.
    /// </summary>
    public static void AnimateShake(UIElement element)
    {
        if (ReduceMotion)
        {
            return;
        }

        ElementCompositionPreview.SetIsTranslationEnabled(element, true);
        Visual visual = ElementCompositionPreview.GetElementVisual(element);
        Compositor compositor = visual.Compositor;

        var linear = compositor.CreateLinearEasingFunction();
        var shake = compositor.CreateScalarKeyFrameAnimation();
        // Durations from Motion.swift: 0.06, 0.09, 0.08, 0.07 (total 0.30s)
        shake.InsertKeyFrame(0.00f, 0f, linear);
        shake.InsertKeyFrame(0.20f, -8f, linear);
        shake.InsertKeyFrame(0.50f, 8f, linear);
        shake.InsertKeyFrame(0.77f, -5f, linear);
        shake.InsertKeyFrame(1.00f, 0f, linear);
        shake.Duration = TimeSpan.FromMilliseconds(300);

        visual.StartAnimation("Translation.X", shake);
    }

    /// <summary>
    /// Soft breathing opacity pulse (1.0 -> 0.35 -> 1.0 over 1.6s) matching Motion.swift Pulse.
    /// Stops and restores full opacity when isOn is false or Reduce Motion is enabled.
    /// </summary>
    public static void AnimatePulse(UIElement element, bool isOn)
    {
        Visual visual = ElementCompositionPreview.GetElementVisual(element);
        if (!isOn || ReduceMotion)
        {
            visual.StopAnimation("Opacity");
            visual.Opacity = 1f;
            return;
        }

        Compositor compositor = visual.Compositor;
        var ease = EaseInOut(compositor);
        var pulse = compositor.CreateScalarKeyFrameAnimation();
        pulse.InsertKeyFrame(0.0f, 1.0f, ease);
        pulse.InsertKeyFrame(0.5f, 0.35f, ease);
        pulse.InsertKeyFrame(1.0f, 1.0f, ease);
        pulse.Duration = TimeSpan.FromMilliseconds(1600);
        pulse.IterationBehavior = AnimationIterationBehavior.Forever;

        visual.StartAnimation("Opacity", pulse);
    }

    /// <summary>
    /// Gentle repeating shimmer (1.6s cycle) matching Motion.swift Shimmer.
    /// Stops and restores full opacity when isOn is false or Reduce Motion is enabled.
    /// </summary>
    public static void AnimateShimmer(UIElement element, bool isOn, float lowOpacity = 0.4f)
    {
        Visual visual = ElementCompositionPreview.GetElementVisual(element);
        if (!isOn || ReduceMotion)
        {
            visual.StopAnimation("Opacity");
            visual.Opacity = 1f;
            return;
        }

        float low = Math.Clamp(lowOpacity, 0.1f, 0.95f);
        Compositor compositor = visual.Compositor;
        var ease = EaseInOut(compositor);
        var shimmer = compositor.CreateScalarKeyFrameAnimation();
        shimmer.InsertKeyFrame(0.00f, low, ease);
        shimmer.InsertKeyFrame(0.45f, 1.0f, ease);
        shimmer.InsertKeyFrame(0.90f, low, ease);
        shimmer.InsertKeyFrame(1.00f, low, ease);
        shimmer.Duration = TimeSpan.FromMilliseconds(1600);
        shimmer.IterationBehavior = AnimationIterationBehavior.Forever;

        visual.StartAnimation("Opacity", shimmer);
    }
}
