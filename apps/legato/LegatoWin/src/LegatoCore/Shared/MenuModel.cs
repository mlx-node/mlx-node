using System.Globalization;
using System.Text;
using LegatoCore.Model;

namespace LegatoCore.Shared;

/// <summary>One row of a desk menu.</summary>
public sealed class MenuRow
{
    public object Id { get; }
    public string Title { get; }
    public string? Note { get; init; }
    public string? Icon { get; init; }
    public string? App { get; init; }
    public Tone Tone { get; init; } = Tone.Neutral;
    public string? Keys { get; init; }
    public bool IsPicked { get; init; }
    public bool IsOn { get; init; } = true;
    public string Also { get; init; } = "";
    public Action Pick { get; }

    public MenuRow(object id, string title, Action pick)
    {
        Id = id;
        Title = title;
        Pick = pick;
    }

    public static MenuRow Language(string tag, string name, bool isPicked, Action pick)
    {
        string own;
        try { own = CultureInfo.GetCultureInfo(tag).NativeName; }
        catch { own = ""; }
        return new MenuRow(tag, name, pick) { IsPicked = isPicked, Also = own };
    }
}

/// <summary>Rows that belong together. A separator parts them from other groups.</summary>
public sealed class MenuGroup
{
    public string? Title { get; }
    public List<MenuRow> Rows { get; }

    public MenuGroup(string? title, IEnumerable<MenuRow> rows)
    {
        Title = title;
        Rows = rows.ToList();
    }

    public MenuGroup(IEnumerable<MenuRow> rows) : this(null, rows) { }
}

/// <summary>The rows of an open menu, and the one that has the highlight.</summary>
public sealed class MenuModel
{
    public const int ManyRows = 9;

    public string Title { get; }
    public IReadOnlyList<MenuGroup> Groups => _groups;
    public string? Prompt { get; }
    public string? Looking { get; private set; }
    public bool KeepsRoom { get; }

    private string _query = "";
    public string Query
    {
        get => _query;
        set
        {
            if (_query == value) return;
            _query = value;
            Found();
        }
    }

    public object? Highlighted { get; private set; }
    public bool IsByKey { get; private set; }
    public Dictionary<object, RectF> Frames { get; } = [];
    public double Top { get; set; }
    public Action? OnMove { get; set; }

    private readonly List<MenuGroup> _groups;
    private int _way = 1;
    private TypedLetters _typed = new();

    public MenuModel(string title, IEnumerable<MenuGroup> groups, string? prompt = null, string? looking = null)
    {
        Title = title;
        _groups = groups.Where(g => g.Rows.Count > 0).ToList();
        Looking = looking;
        KeepsRoom = looking is not null;
        Prompt = KeepsRoom || _groups.Sum(g => g.Rows.Count) >= ManyRows ? prompt : null;
    }

    public void Add(IEnumerable<MenuGroup> added)
    {
        Looking = null;
        var known = new HashSet<object>(_groups.SelectMany(g => g.Rows).Select(r => r.Id));
        foreach (var group in added)
        {
            var fresh = group.Rows.Where(r => !known.Contains(r.Id)).ToList();
            if (fresh.Count == 0) continue;
            if (_groups.Count > 0 && _groups[^1].Title == group.Title)
                _groups[^1].Rows.AddRange(fresh);
            else
                _groups.Add(new MenuGroup(group.Title, fresh));
        }
        if (!string.IsNullOrEmpty(Query) && Row is null) Found();
    }

    public List<MenuGroup> Shown => MenuFinder.Filter(_groups, Query);
    public MenuRow? Row => ActiveRows.FirstOrDefault(r => Equals(r.Id, Highlighted));
    private List<MenuRow> ActiveRows => Shown.SelectMany(g => g.Rows).Where(r => r.IsOn).ToList();

    public void HighlightFirst()
    {
        var rows = ActiveRows;
        Highlight((rows.FirstOrDefault(r => r.IsPicked) ?? rows.FirstOrDefault())?.Id, isByKey: true);
    }

    public void Point(object? id) => Highlight(id, isByKey: false);

    public MenuRow? RowAt(PointF point)
    {
        if (point.Y < Top) return null;
        return ActiveRows.FirstOrDefault(r => Frames.TryGetValue(r.Id, out var frame) && frame.Contains(point));
    }

    public object? Start => Highlighted ?? ActiveRows.FirstOrDefault(r => r.IsPicked)?.Id;

    public object? Beyond
    {
        get
        {
            var ids = Shown.SelectMany(g => g.Rows).Select(r => r.Id).ToList();
            if (!IsByKey || Highlighted is null) return null;
            var place = ids.FindIndex(id => Equals(id, Highlighted));
            if (place < 0) return null;
            return ids[Math.Clamp(place + _way, 0, ids.Count - 1)];
        }
    }

    public void Move(int steps)
    {
        var rows = ActiveRows;
        if (rows.Count == 0) return;
        var ids = rows.Select(r => r.Id).ToList();
        var place = Highlighted is null ? -1 : ids.FindIndex(id => Equals(id, Highlighted));
        if (place < 0)
        {
            var picked = rows.FindIndex(r => r.IsPicked);
            Highlight(ids[picked >= 0 ? picked : (steps > 0 ? 0 : ids.Count - 1)], isByKey: true);
            return;
        }
        var next = ((place + steps) % ids.Count + ids.Count) % ids.Count;
        Highlight(ids[next], isByKey: true);
    }

    public void MoveToEnd(VerticalEdge edge)
    {
        var rows = ActiveRows;
        Highlight(rows.Count == 0 ? null : (edge == VerticalEdge.Top ? rows[0] : rows[^1]).Id, isByKey: true);
    }

    public void Find(string letters, double timeSeconds)
    {
        var word = _typed.Add(letters, timeSeconds);
        var rows = ActiveRows;
        var current = Highlighted is null ? (int?)null : rows.FindIndex(r => Equals(r.Id, Highlighted));
        if (current < 0) current = null;
        var place = MenuFinder.Next(word, rows.Select(r => r.Title).ToList(), current);
        if (place.HasValue) Highlight(rows[place.Value].Id, isByKey: true);
    }

    private void Found() => Highlight(string.IsNullOrEmpty(Query) ? null : ActiveRows.FirstOrDefault()?.Id, isByKey: true);

    private void Highlight(object? id, bool isByKey)
    {
        var ids = ActiveRows.Select(r => r.Id).ToList();
        var oldIdx = Highlighted is null ? -1 : ids.FindIndex(x => Equals(x, Highlighted));
        var newIdx = id is null ? -1 : ids.FindIndex(x => Equals(x, id));
        if (oldIdx >= 0 && newIdx >= 0) _way = newIdx < oldIdx ? -1 : 1;
        Highlighted = id;
        IsByKey = isByKey;
        if (isByKey) OnMove?.Invoke();
    }
}

public struct TypedLetters
{
    public const double PauseSeconds = 1.0;
    private string _word = "";
    private double _last;

    public TypedLetters() { }

    public string Add(string letters, double timeSeconds)
    {
        _word = timeSeconds - _last < PauseSeconds ? _word + letters : letters;
        _last = timeSeconds;
        return _word;
    }
}

public static class MenuFinder
{
    public static List<MenuGroup> Filter(IReadOnlyList<MenuGroup> groups, string query)
    {
        var q = Plain(query.Trim());
        if (q.Length == 0) return groups.ToList();
        var ranked = groups.SelectMany(g => g.Rows)
            .Select(r => (Row: r, Rank: Rank(q, r)))
            .Where(x => x.Rank.HasValue)
            .OrderBy(x => x.Rank!.Value)
            .Select(x => x.Row)
            .ToList();
        return [new MenuGroup(ranked)];
    }

    private static int? Rank(string query, MenuRow row)
    {
        var title = Plain(row.Title);
        var also = Plain(row.Also);
        if (title.StartsWith(query, StringComparison.Ordinal)) return 0;
        var words = SplitAlphaNumeric(title);
        if (words.Any(w => w.StartsWith(query, StringComparison.Ordinal))) return 1;
        if (also.StartsWith(query, StringComparison.Ordinal)) return 2;
        if (title.Contains(query, StringComparison.Ordinal) || also.Contains(query, StringComparison.Ordinal)) return 3;
        return null;
    }

    public static int? Next(string word, IReadOnlyList<string> titles, int? after)
    {
        var q = Plain(word);
        if (q.Length == 0 || titles.Count == 0) return null;
        var first = q[0];
        var isOneLetter = q.All(c => c == first);
        var start = isOneLetter ? first.ToString() : q;
        var from = after.HasValue ? (isOneLetter ? after.Value + 1 : after.Value) : 0;
        for (var i = 0; i < titles.Count; i++)
        {
            var idx = (i + from) % titles.Count;
            if (Plain(titles[idx]).StartsWith(start, StringComparison.Ordinal)) return idx;
        }
        return null;
    }

    private static List<string> SplitAlphaNumeric(string s)
    {
        var result = new List<string>();
        var start = -1;
        for (var i = 0; i < s.Length; i++)
        {
            if (char.IsLetterOrDigit(s[i]))
            {
                if (start < 0) start = i;
            }
            else if (start >= 0)
            {
                result.Add(s[start..i]);
                start = -1;
            }
        }
        if (start >= 0) result.Add(s[start..]);
        return result;
    }

    private static string Plain(string text)
    {
        var formD = text.Normalize(NormalizationForm.FormKD);
        var sb = new StringBuilder(formD.Length);
        foreach (var c in formD)
        {
            if (CharUnicodeInfo.GetUnicodeCategory(c) != UnicodeCategory.NonSpacingMark)
                sb.Append(char.ToLowerInvariant(c));
        }
        return sb.ToString();
    }
}

/// <summary>Where a menu stands beside what opened it (Y-down coordinates).</summary>
public readonly record struct MenuPlace(RectF Frame, VerticalEdge Edge)
{
    public const double Gap = 4;

    public static MenuPlace Beside(RectF trigger, SizeF size, RectF area, bool isFromRight = false)
    {
        var under = area.MaxY - trigger.MaxY - Gap;
        var over = trigger.MinY - Gap - area.MinY;
        var isUnder = size.Height <= under || (size.Height > over && under >= over);
        var height = Math.Min(size.Height, Math.Max(isUnder ? under : over, 0));
        var start = isFromRight ? trigger.MaxX - size.Width : trigger.MinX;
        var x = Math.Max(area.MinX, Math.Min(start, area.MaxX - size.Width));
        var y = isUnder ? trigger.MaxY + Gap : trigger.MinY - Gap - height;
        return new MenuPlace(new RectF(x, y, size.Width, height), isUnder ? VerticalEdge.Top : VerticalEdge.Bottom);
    }

    public double Most(RectF area) =>
        Edge == VerticalEdge.Top ? area.MaxY - Frame.MinY : Frame.MaxY - area.MinY;
}

public enum MenuKeyKind
{
    Up,
    Down,
    Top,
    Bottom,
    Pick,
    Close,
    Tab,
    Letters
}

/// <summary>What keys do while a menu is open (mapped from Win32 virtual keys).</summary>
public readonly record struct MenuKey(MenuKeyKind Kind, string? Letters = null)
{
    public static MenuKey? FromVirtualKey(int vk, string letters, KeyModifiers held)
    {
        var blocking = held & (KeyModifiers.Control | KeyModifiers.Alt | KeyModifiers.Win);
        if (blocking != KeyModifiers.None) return null;
        return vk switch
        {
            0x26 => new MenuKey(MenuKeyKind.Up),         // VK_UP
            0x28 => new MenuKey(MenuKeyKind.Down),       // VK_DOWN
            0x24 or 0x21 => new MenuKey(MenuKeyKind.Top),    // VK_HOME, VK_PRIOR (PageUp)
            0x23 or 0x22 => new MenuKey(MenuKeyKind.Bottom), // VK_END, VK_NEXT (PageDown)
            0x0D or 0x20 => new MenuKey(MenuKeyKind.Pick),   // VK_RETURN, VK_SPACE
            0x1B => new MenuKey(MenuKeyKind.Close),      // VK_ESCAPE
            0x09 => new MenuKey(MenuKeyKind.Tab),        // VK_TAB
            _ => letters.Length > 0 && char.IsLetterOrDigit(letters[0])
                ? new MenuKey(MenuKeyKind.Letters, letters)
                : null
        };
    }
}

public enum MenuWindowKind
{
    Menu,
    Parent,
    Other
}

public enum MenuKeyboardMove
{
    Stays,
    TakesAgain,
    Ends
}

/// <summary>Who has the keys while a menu is open.</summary>
public struct MenuKeyboard : IEquatable<MenuKeyboard>
{
    public bool HasField { get; }
    public bool ParentHasKeys { get; set; }

    public MenuKeyboard(bool hasField, bool parentHasKeys)
    {
        HasField = hasField;
        ParentHasKeys = parentHasKeys;
    }

    public bool IsTaken => HasField || !ParentHasKeys;

    public bool Hears(MenuWindowKind window) =>
        window == (IsTaken ? MenuWindowKind.Menu : MenuWindowKind.Parent);

    public bool GoesBackToParent => IsTaken && ParentHasKeys;

    public MenuKeyboardMove Moved(MenuWindowKind? window)
    {
        switch (window)
        {
            case MenuWindowKind.Menu:
                return MenuKeyboardMove.Stays;
            case MenuWindowKind.Parent:
                ParentHasKeys = true;
                return HasField ? MenuKeyboardMove.TakesAgain : MenuKeyboardMove.Stays;
            default:
                return MenuKeyboardMove.Ends;
        }
    }

    public bool Equals(MenuKeyboard other) => HasField == other.HasField && ParentHasKeys == other.ParentHasKeys;
    public override bool Equals(object? obj) => obj is MenuKeyboard other && Equals(other);
    public override int GetHashCode() => HashCode.Combine(HasField, ParentHasKeys);
}
