namespace LegatoCore.Model;

public enum Tone
{
    Neutral,
    Info,
    Success,
    Warning,
    Danger,
    Violet
}

public enum ShortcutName
{
    Open,
    ScreenText
}

public enum ShortcutProblemKind
{
    UsedBySystem,
    UsedByLegato,
    NeedsModifier,
    Failed
}

public sealed record ShortcutProblem(ShortcutProblemKind Kind, ShortcutName? Other = null)
{
    public static ShortcutProblem UsedBySystem() => new(ShortcutProblemKind.UsedBySystem);
    public static ShortcutProblem UsedByLegato(ShortcutName other) => new(ShortcutProblemKind.UsedByLegato, other);
    public static ShortcutProblem NeedsModifier() => new(ShortcutProblemKind.NeedsModifier);
    public static ShortcutProblem Failed() => new(ShortcutProblemKind.Failed);
}

public enum SelectionProblemKind
{
    NoAccess,
    Excluded,
    Secure,
    NothingSelected,
    TooLong,
    NoAnswer,
    ClipboardNotSaved
}

public enum ReplaceOutcome
{
    Replaced,
    Pasted,
    Changed,
    Refused,
    ClipboardNotSaved
}

public enum VerticalEdge
{
    Top,
    Bottom
}

public readonly record struct PointF(double X, double Y);

public readonly record struct SizeF(double Width, double Height);

public readonly record struct RectF(double X, double Y, double Width, double Height)
{
    public double MinX => X;
    public double MaxX => X + Width;
    public double MidX => X + Width / 2.0;
    public double MinY => Y;
    public double MaxY => Y + Height;
    public double MidY => Y + Height / 2.0;
    public bool IsEmpty => Width <= 0 || Height <= 0;

    public bool Contains(PointF point) =>
        point.X >= MinX && point.X <= MaxX && point.Y >= MinY && point.Y <= MaxY;

    public RectF? Intersect(RectF other)
    {
        var minX = Math.Max(MinX, other.MinX);
        var minY = Math.Max(MinY, other.MinY);
        var maxX = Math.Min(MaxX, other.MaxX);
        var maxY = Math.Min(MaxY, other.MaxY);
        if (maxX < minX || maxY < minY) return null;
        return new RectF(minX, minY, maxX - minX, maxY - minY);
    }

    public RectF Integral()
    {
        var x = Math.Floor(MinX);
        var y = Math.Floor(MinY);
        var maxX = Math.Ceiling(MaxX);
        var maxY = Math.Ceiling(MaxY);
        return new RectF(x, y, maxX - x, maxY - y);
    }
}
