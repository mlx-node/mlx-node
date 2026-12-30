using System.Text;
using LegatoCore.Model;

namespace LegatoCore.Shared;

/// <summary>Puts corrections into a text, and shows a sentence before and after them.</summary>
public static class TextFixes
{
    /// <summary>Null when an edit does not find its old words where it expects them.</summary>
    public static string? Apply(IEnumerable<TextEdit> edits, string text)
    {
        var sb = new StringBuilder(text);
        foreach (var edit in edits.OrderByDescending(e => e.Range.Location))
        {
            if (!Fits(edit, sb)) return null;
            sb.Remove(edit.Range.Location, edit.Range.Length);
            sb.Insert(edit.Range.Location, edit.Replacement);
        }
        return sb.ToString();
    }

    /// <summary><paramref name="answer"/> between the spaces and line breaks at the ends of <paramref name="text"/>.</summary>
    public static string Edged(string answer, string text)
    {
        var startLen = 0;
        while (startLen < text.Length && char.IsWhiteSpace(text[startLen])) startLen++;
        var endStart = text.Length;
        while (endStart > startLen && char.IsWhiteSpace(text[endStart - 1])) endStart--;
        return text[..startLen] + answer + text[endStart..];
    }

    public static bool Fits(TextEdit edit, string text) =>
        edit.Range.FitsIn(text) && edit.Range.SubstringOf(text) == edit.Original;

    private static bool Fits(TextEdit edit, StringBuilder sb)
    {
        if (edit.Range.Location < 0 || edit.Range.Length < 0 || edit.Range.End > sb.Length) return false;
        return sb.ToString(edit.Range.Location, edit.Range.Length) == edit.Original;
    }

    /// <summary>The words of <paramref name="range"/>, with each edit as removed and added words.</summary>
    public static List<DiffPiece> Pieces(string text, TextRange range, IEnumerable<TextEdit> edits)
    {
        if (!range.FitsIn(text)) return [];
        var pieces = new List<DiffPiece>();
        var place = range.Location;

        void Add(DiffChange change, string words)
        {
            if (words.Length > 0) pieces.Add(new DiffPiece(change, words));
        }

        foreach (var edit in edits.OrderBy(e => e.Range.Location))
        {
            if (edit.Range.Location < place || edit.Range.End > range.End) continue;
            Add(DiffChange.Same, text.Substring(place, edit.Range.Location - place));
            Add(DiffChange.Removed, edit.Original);
            Add(DiffChange.Added, edit.Replacement);
            place = edit.Range.End;
        }
        Add(DiffChange.Same, text.Substring(place, range.End - place));
        return pieces;
    }
}
