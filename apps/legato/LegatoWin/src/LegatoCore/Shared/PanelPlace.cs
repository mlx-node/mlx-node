using LegatoCore.Model;

namespace LegatoCore.Shared;

/// <summary>
/// Where the panel opens, and how far it can grow from there.
/// Uses Y-down Windows desktop coordinates (Y increases downward from the top of the work area).
/// </summary>
public readonly record struct PanelPlace(VerticalEdge Edge, double X, double Y, double Most)
{
    /// <summary>Less is no use for an answer. Then the panel covers a part of the text beside it.</summary>
    public const double Useful = 340;
    public const double Gap = 8;

    public RectF Frame(SizeF size)
    {
        var height = Math.Min(size.Height, Most);
        return new RectF(X, Edge == VerticalEdge.Top ? Y : Y - height, size.Width, height);
    }

    /// <summary>Under <paramref name="anchor"/>, or over it when more room is there.</summary>
    public static PanelPlace Beside(RectF anchor, double width, RectF area, double gap = Gap)
    {
        var limit = Limit(area);
        var under = area.MaxY - anchor.MaxY - gap;
        var over = anchor.MinY - gap - area.MinY;
        var isUnder = under >= Math.Min(limit, Useful) || under >= over;
        var most = Math.Min(limit, Math.Max(isUnder ? under : over, Useful));
        var y = isUnder
            ? Math.Max(Math.Min(anchor.MaxY + gap, area.MaxY - most), area.MinY)
            : Math.Min(Math.Max(anchor.MinY - gap, area.MinY + most), area.MaxY);
        return new PanelPlace(isUnder ? VerticalEdge.Top : VerticalEdge.Bottom, Fit(anchor.MinX, width, area), y, most);
    }

    /// <summary>In the place of the pill, and growing away from the selection.</summary>
    public static PanelPlace Over(RectF pill, RectF? selection, double width, RectF area)
    {
        if (selection is not { } sel) return Beside(pill, width, area, gap: -pill.Height);
        var isUnder = pill.MidY > sel.MidY;
        var room = isUnder ? area.MaxY - pill.MinY : pill.MaxY - area.MinY;
        if (room < Math.Min(Limit(area), Useful))
        {
            var place = Beside(sel, width, area);
            return place with { X = Fit(pill.MinX, width, area) };
        }
        return new PanelPlace(
            isUnder ? VerticalEdge.Top : VerticalEdge.Bottom,
            Fit(pill.MinX, width, area),
            isUnder ? pill.MinY : pill.MaxY,
            Math.Min(Limit(area), room));
    }

    /// <summary>Above the taskbar/tray icon on Windows (or below top mark).</summary>
    public static PanelPlace Under(RectF mark, double width, RectF area)
    {
        var isNearBottom = mark.MidY > area.MidY;
        if (isNearBottom)
        {
            return new PanelPlace(
                VerticalEdge.Bottom,
                Fit(mark.MidX - width / 2.0, width, area),
                Math.Min(mark.MinY, area.MaxY) - 6,
                Limit(area));
        }
        return new PanelPlace(
            VerticalEdge.Top,
            Fit(mark.MidX - width / 2.0, width, area),
            Math.Max(mark.MaxY, area.MinY) + 6,
            Limit(area));
    }

    public static PanelPlace Middle(double width, RectF area) =>
        new(VerticalEdge.Top, Fit(area.MidX - width / 2.0, width, area), area.MinY + area.Height / 6.0, Limit(area));

    /// <summary>Where a person moved it to.</summary>
    public static PanelPlace Moved(RectF frame, RectF area)
    {
        var limit = Limit(area);
        var under = area.MaxY - frame.MinY;
        var over = frame.MaxY - area.MinY;
        var isUnder = under >= Math.Min(limit, Useful) || under >= over;
        return new PanelPlace(
            isUnder ? VerticalEdge.Top : VerticalEdge.Bottom,
            frame.MinX,
            isUnder ? frame.MinY : frame.MaxY,
            Math.Max(Math.Min(limit, isUnder ? under : over), Math.Min(frame.Height, area.Height)));
    }

    /// <summary>Two thirds of the screen height.</summary>
    public static double Limit(RectF area) => Math.Round(area.Height * 2.0 / 3.0);

    private static double Fit(double x, double width, RectF area) =>
        Math.Max(area.MinX, Math.Min(x, area.MaxX - width));
}

public static class PillPlace
{
    /// <summary>Under the end of the selection, or over it when there is no room (Y-down screen coordinates).</summary>
    public static RectF Frame(SizeF size, RectF? selection, PointF pointer, RectF area)
    {
        var seen = selection?.Intersect(area);
        var line = new RectF(pointer.X, pointer.Y - 12, 0, 24);
        var isSeen = seen.HasValue && !seen.Value.IsEmpty;

        var anchors = isSeen ? new[] { seen!.Value, line } : [line];
        var candidates = new List<double>();
        foreach (var a in anchors)
        {
            candidates.Add(Under(a));
            candidates.Add(Over(a, size));
        }

        var y = candidates.FirstOrDefault(cand => cand >= area.MinY && cand + size.Height <= area.MaxY);
        if (!candidates.Any(cand => cand >= area.MinY && cand + size.Height <= area.MaxY))
            y = area.MaxY - size.Height;

        var isLong = isSeen && seen!.Value.Height > 40;
        var isNear = isSeen && pointer.X >= seen!.Value.MinX && pointer.X <= seen.Value.MaxX;
        var end = !isSeen || (isLong && isNear) ? pointer.X : seen!.Value.MaxX;
        var x = Math.Max(area.MinX, Math.Min(end - size.Width / 2.0, area.MaxX - size.Width));
        return new RectF(x, y, size.Width, size.Height);
    }

    private static double Under(RectF text) => text.MaxY + PanelPlace.Gap;
    private static double Over(RectF text, SizeF size) => text.MinY - PanelPlace.Gap - size.Height;
}

/// <summary>The frame that a person drags on a screen overlay capture (Y-down coordinates).</summary>
public static class DraggedFrame
{
    /// <summary>Less is a click.</summary>
    public const double Least = 6;

    public static RectF? Between(PointF one, PointF other, SizeF size)
    {
        var raw = new RectF(
            Math.Min(one.X, other.X),
            Math.Min(one.Y, other.Y),
            Math.Abs(one.X - other.X),
            Math.Abs(one.Y - other.Y));
        var clipped = raw.Intersect(new RectF(0, 0, size.Width, size.Height));
        if (!clipped.HasValue || clipped.Value.Width < Least || clipped.Value.Height < Least)
            return null;
        return clipped.Value;
    }

    public static RectF Pixels(RectF frame, SizeF screen, SizeF image)
    {
        var sx = image.Width / screen.Width;
        var sy = image.Height / screen.Height;
        var scaled = new RectF(frame.MinX * sx, frame.MinY * sy, frame.Width * sx, frame.Height * sy).Integral();
        return scaled.Intersect(new RectF(0, 0, image.Width, image.Height)) ?? new RectF(0, 0, 0, 0);
    }

    public static RectF Place(RectF frame, RectF screen) =>
        new(screen.MinX + frame.MinX, screen.MinY + frame.MinY, frame.Width, frame.Height);
}
